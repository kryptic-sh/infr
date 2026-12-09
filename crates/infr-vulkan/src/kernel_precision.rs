//! The per-kernel GPU precision harness of plan 23 S5, for the float GEMV and GEMM families (S5d):
//! each case runs a kernel on inputs of its own through the backend, reads back the dispatch tags
//! the run recorded, and holds the output to an f64 reference over the operands rounded as the
//! tag's descriptor says.
//!
//! **Why it lives in the crate and not in `tests/`.** [`crate::precision_table`] is test-only
//! (`#[cfg(test)]`), so an integration test cannot call [`check_tag`], and exposing the table
//! through a feature would make it public API only for this. The GPU cases are `#[ignore]`d like
//! every GPU test: `INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --lib --run-ignored all -E
//! 'test(kernel_precision)' --test-threads 1 --no-capture`.
//!
//! **A case** is one `Op::Linear` of `m` rows over an `n × k` weight of one dtype. Which kernel it
//! runs depends on the device, so [`expected_stem`] names it from the case and whether the device
//! runs cooperative matrices; the case fails if the run dispatched another kernel, if any tag the
//! run recorded fails [`check_tag`], or if the run left an op untagged or inconsistent. The
//! expected stem's row names the case id (`float_gemv`, `float_gemm_fma`, `float_gemm_coopmat`)
//! that holds it, and [`the_table_and_the_harness_name_the_same_cases`] keeps the two lists equal.
//!
//! **The bound** is [`infr_testkit::bound`]: `2·γ(k)·Σ|t_i|` per output, plus one ulp of the
//! stored type where the row says the kernel stores narrow, and the RMS of `err / (u·Σ|t_i|)` at
//! or under [`bound::RMS_MULTIPLE`] times the case's noise floor. The reference is the exact sum
//! of the products of the operands the descriptor rounds (an f16 activation and weight for the
//! coopmat tile), so what is left is the f32 accumulation in the kernel's own order.
//!
//! **The floor** is the RMS of a host f32 sum over the same operands, taken in the reduction
//! order of the kernel's [`Order`] class (read from its shader: [`order_of`]), because the floor
//! depends on the order: a sequential sum of these inputs sits several times above a lane-parallel
//! tree. The coopmat tiles are filed as sequential, which is not what their matrix unit does;
//! modelling its accumulate is a later slice, and until then those cases fail.
//!
//! **When a floor looks off** (a case's RMS far from its floor), run `measure_reduction_orders` on
//! that device: it prints, per reduction order class, whether the GPU adds in the order the floor
//! models, bit for bit. It is a measurement and gates nothing (some orders are a compiler's
//! choice, and a correct driver may differ); a class that differs says which `Order` to add or fix.
//!
//! **Planted faults** keep the checker honest ([`a_planted_f16_store_exceeds_the_bound`],
//! [`a_planted_dropped_k_slice_exceeds_the_bound`]); neither edits a shader.

/// Print a line of the harness's report. Only a `#[test]` reaches this module and no `tracing`
/// subscriber is installed under one, so a `tracing` line would never show; `cargo nextest ...
/// --no-capture` shows these. The one print site of the file, so the marker is stated once.
macro_rules! say {
    ($($arg:tt)*) => {
        // print-ok: test-harness diagnostics, reached only by `#[test]`s (HARNESS_FILES)
        println!($($arg)*)
    };
}

use crate::precision_table::{check_tag, row_of, Row, Store, TABLE};
use crate::VulkanBackend;
use half::{bf16, f16};
use infr_core::backend::Backend;
use infr_core::emulate;
use infr_core::graph::{Graph, Op};
use infr_core::precision::{Act, DispatchTag, Phase, Precision, Round, Weight};
use infr_core::tensor::{DType, TensorDesc};
use infr_testkit::bound::{self, Score};
use std::sync::Arc;

/// Output columns of every case: a multiple of 64 and 128, so the GEMM tiers take it.
const N: usize = 128;

/// The case ids the table's rows may name for the kernels this harness runs.
const CASE_IDS: [&str; 3] = ["float_gemv", "float_gemm_fma", "float_gemm_coopmat"];

/// `gemv.kq_fma`: on, the one-row f32 and bf16 Linears take their fp32 decode kernels
/// (`linear_f32_mo`, `linear_bf16`). `linear_f32_mo`'s threads per output are tunable per device
/// (`gemv_f32.mo_tpo_log2`), and its order model ([`Order::LaneTree`], 64 lanes) assumes 6, so the
/// case pins it.
const KQ_FMA: &[(&str, &str)] = &[("gemv.kq_fma", "true"), ("gemv_f32.mo_tpo_log2", "6")];

/// One Linear to run.
#[derive(Clone, Copy, Debug)]
struct Case {
    dtype: DType,
    /// Activation rows.
    m: usize,
    /// The dot product's length.
    k: usize,
    /// Run with cooperative matrices masked off, so a coopmat device takes the fma tier.
    no_coopmat: bool,
    /// Tuning parameters pinned for the run.
    tune: &'static [(&'static str, &'static str)],
}

impl Case {
    const fn new(dtype: DType, m: usize, k: usize) -> Self {
        Self {
            dtype,
            m,
            k,
            no_coopmat: false,
            tune: &[],
        }
    }

    const fn without_coopmat(self) -> Self {
        Self {
            no_coopmat: true,
            ..self
        }
    }

    const fn tuned(self, tune: &'static [(&'static str, &'static str)]) -> Self {
        Self { tune, ..self }
    }

    fn label(&self) -> String {
        format!(
            "{:?} m={} k={}{}{}",
            self.dtype,
            self.m,
            self.k,
            if self.no_coopmat { " no-coopmat" } else { "" },
            if self.tune.is_empty() { "" } else { " kq_fma" }
        )
    }
}

/// The long dot product of the set, beside `k = 512`. At 4096 `γ(k)` is still far under one f16
/// ulp, so the bound keeps its meaning.
const LONG_K: usize = 4096;

/// Every case for a device that runs cooperative matrices (`coopmat`) or not. A coopmat device
/// runs the GEMMs twice, once on its coopmat tier and once masked onto the fma tier.
fn cases(coopmat: bool) -> Vec<Case> {
    let mut out = Vec::new();
    let dtypes = [DType::F32, DType::F16, DType::Bf16];
    // 1 row is the decode GEMV, 4 the multi-row GEMV (or the GEMM where the device has no
    // multi-row kernel), 64 a whole tile and 130 a ragged one.
    let shapes = [
        (1, 512),
        (4, 512),
        (64, 512),
        (130, 512),
        (1, LONG_K),
        (64, LONG_K),
    ];
    for dtype in dtypes {
        for (m, k) in shapes {
            out.push(Case::new(dtype, m, k));
            if coopmat {
                out.push(Case::new(dtype, m, k).without_coopmat());
            }
        }
    }
    out.push(Case::new(DType::F32, 1, 512).tuned(KQ_FMA));
    out.push(Case::new(DType::Bf16, 1, 512).tuned(KQ_FMA));
    out
}

/// The kernel a case dispatches on a device that runs cooperative matrices (`coopmat`, after the
/// case's own masking) or not: the one tagged kernel of its Linear. Read off the adapter's routing
/// (`float_linear`, `nc_gemm_choice`, the multi-row bands) and confirmed on the RX 7900 XTX and
/// the Raphael iGPU; a device that routes differently fails the case, and is told which kernel it
/// ran.
fn expected_stem(case: &Case, coopmat: bool) -> &'static str {
    let coopmat = coopmat && !case.no_coopmat;
    let kq = !case.tune.is_empty();
    match (case.dtype, case.m, case.k) {
        (DType::F32, 1, _) if kq => "linear_f32_mo",
        (DType::F32, 1, _) => "linear_f32r_v4",
        (DType::F16, 1, _) => "linear_f16",
        (DType::Bf16, 1, _) if kq => "linear_bf16",
        (DType::Bf16, 1, _) => "native_bf16",
        (DType::F32, 4, _) if coopmat => "linear_f32r_mrow4_v4",
        (DType::F32, ..) if coopmat => "linear_f32r_mrow8_v4",
        (DType::F32, ..) => "native_gemm_fma_f32",
        (DType::F16, _, LONG_K) if coopmat => "native_gemm_warp_f16_sk",
        (DType::F16, ..) if coopmat => "gemm_proj",
        (DType::F16, ..) => "native_gemm_fma_f16",
        (DType::Bf16, 4, _) => "native_mrow_bf16",
        (DType::Bf16, ..) if coopmat => "native_gemm_warp_bf16_n128",
        (DType::Bf16, ..) => "native_gemm_fma_bf16",
        (dt, ..) => panic!("no float case over {dt:?} weights"),
    }
}

/// The table's case id for the row of `stem`.
fn family_of(stem: &str) -> Result<&'static str, String> {
    let row = row_of(TABLE, stem)?;
    row.case
        .ok_or_else(|| format!("the row of `{stem}` names no case"))
}

// ─── inputs and the reference ─────────────────────────────────────────────────────────────────

/// A seeded generator of values spread over several decades.
struct Lcg(u64);

impl Lcg {
    fn bits(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 24
    }

    /// A value of `decades` decades of magnitude centred on 1, with a random sign, or the
    /// magnitude alone for `same_sign`.
    fn value(&mut self, same_sign: bool, decades: f32) -> f32 {
        let u = (self.bits() & 0xFF_FFFF) as f32 / (1u64 << 24) as f32;
        let mag = 10f32.powf((u - 0.5) * decades);
        if same_sign || self.bits() & 1 == 0 {
            mag
        } else {
            -mag
        }
    }
}

/// The decades the activations span, `[1e-2, 1e2)`: what a model's activations do between and
/// within layers.
const X_DECADES: f32 = 4.0;

/// The decades the weights span.
const W_DECADES: f32 = 4.0;

/// A case's operands: the activations and the weight as the dtype stores it.
struct Inputs {
    x: Vec<f32>,
    /// The weight's values after the dtype's rounding, which is what the GPU reads.
    w: Vec<f32>,
    w_bytes: Vec<u8>,
}

/// The weight `w` as `dtype` stores it: its values after the rounding, and the bytes.
fn pack_weight(dtype: DType, w: &[f32]) -> (Vec<f32>, Vec<u8>) {
    match dtype {
        DType::F32 => (w.to_vec(), infr_testkit::f32_bytes(w)),
        DType::F16 => {
            let w: Vec<f32> = w.iter().map(|&v| emulate::round(Round::F16, v)).collect();
            let bytes = infr_testkit::f16_bytes(&w);
            (w, bytes)
        }
        DType::Bf16 => {
            let w: Vec<f32> = w.iter().map(|&v| emulate::round(Round::Bf16, v)).collect();
            let bytes = w
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            (w, bytes)
        }
        dt => panic!("no float case over {dt:?} weights"),
    }
}

/// Seeded operands. The activations carry an all-zero block of 32 (row 1, or row 0 for one row)
/// and one outlier 40 times the largest ordinary value; the weight an all-zero block and an
/// outlier of its own. `same_sign` makes every product positive and leaves the blocks and
/// outliers out, so an output is its own `Σ|t|` and a rounding of the output shows against the
/// bound.
fn inputs(dtype: DType, m: usize, k: usize, same_sign: bool) -> Inputs {
    let mut rng = Lcg(0x5eed ^ (m * 131 + k) as u64 ^ dtype as u64);
    // Positive products sum to `k` times their mean, which an f16 store must not overflow: the
    // activations are scaled down, and the outliers left out.
    let scale = if same_sign { 1e-2 } else { 1.0 };
    let mut x: Vec<f32> = (0..m * k)
        .map(|_| rng.value(same_sign, X_DECADES) * scale)
        .collect();
    let mut w: Vec<f32> = (0..N * k)
        .map(|_| rng.value(same_sign, W_DECADES))
        .collect();
    if !same_sign {
        let zero_row = m.min(2) - 1;
        x[zero_row * k + 32..zero_row * k + 64].fill(0.0);
        x[7] = 4096.0;
        w[k + 64..k + 96].fill(0.0);
        w[2 * k + 5] = 2048.0;
    }
    let (w, w_bytes) = pack_weight(dtype, &w);
    Inputs { x, w, w_bytes }
}

/// The roundings a Linear's descriptor puts on its operands: `(activation, weight)`.
fn operand_roundings(prec: &Precision) -> Result<(Round, Round), String> {
    let Precision::Linear { act, weight, .. } = *prec else {
        return Err(format!("{prec:?} is not a Linear's precision"));
    };
    let act = match act {
        Act::F32 => Round::None,
        Act::F16 => Round::F16,
        Act::Bf16 => Round::Bf16,
        Act::Int8 { .. } | Act::Fp8 => {
            return Err(format!(
                "{act:?} activations are not a float case (plan 23 S5e)"
            ));
        }
    };
    let weight = match weight {
        Weight::Widened => Round::None,
        Weight::F16 { .. } => Round::F16,
        Weight::Bf16 { .. } => Round::Bf16,
        Weight::Int8Codes { .. } | Weight::Fp8 => {
            return Err(format!("{weight:?} is not a float weight (plan 23 S5e)"));
        }
    };
    Ok((act, weight))
}

/// The f64 reference of `x · wᵀ` over the operands `prec` rounds, and each output's `Σ|t_i|`.
fn reference(
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k): (usize, usize),
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (ra, rw) = operand_roundings(prec)?;
    let x: Vec<f64> = x
        .iter()
        .map(|&v| f64::from(emulate::round(ra, v)))
        .collect();
    let w: Vec<f64> = w
        .iter()
        .map(|&v| f64::from(emulate::round(rw, v)))
        .collect();
    let (mut want, mut mag) = (Vec::with_capacity(m * N), Vec::with_capacity(m * N));
    for r in 0..m {
        for o in 0..N {
            let (mut sum, mut abs) = (0.0f64, 0.0f64);
            for (a, b) in x[r * k..(r + 1) * k].iter().zip(&w[o * k..(o + 1) * k]) {
                sum += a * b;
                abs += (a * b).abs();
            }
            want.push(sum);
            mag.push(abs);
        }
    }
    Ok((want, mag))
}

/// The reduction order of a kernel, which sets the floor its RMS is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    /// One accumulator over the terms in element order (`native_gemm_fma.comp`'s k loop).
    Sequential,
    /// `lanes` threads, each with `vec` accumulators: element `e` is in chunk `e / vec`, which
    /// lane `chunk % lanes` takes, into accumulator `e % vec`; with `split2`, a lane's
    /// alternate chunks go to a second set of accumulators added to the first at the end
    /// (`linear_f32_mo.comp`'s `a0`/`a1`). A lane's accumulators combine as `(x + y) + (z + w)`,
    /// and the lanes by a halving tree (`red[t] += red[t + stride]`).
    LaneTree {
        lanes: usize,
        vec: usize,
        split2: bool,
    },
    /// `native_gemv_bf16.comp`: 64 lanes, each taking chunks of 8 elements added in
    /// [`DOT8_CHUNK_ORDER`], two chunks 512 elements apart per step (`acc += dot(A) + dot(B)`)
    /// while a second exists and one otherwise, the lanes then summed by [`adjacent_tree`]. The
    /// chunk and lane orders are what RADV's compiler produces, not what the source writes.
    /// `linear_bf16.comp` and `native_mrow_bf16` sum the four products of a vec4 component in one chain per step
    /// (`wA0*xA0 + wA1*xA1 + wB0*xB0 + wB1*xB1`), which this model stands for only at one chunk per
    /// lane, as at k = 512 (every case of them is there), and as a floor, not bit for bit: the
    /// order test runs `native_bf16` alone. A case of theirs at k >= 1024 needs a class of its own.
    Dot8,
}

/// The order of the kernel `stem`, from its shader. A stem with no entry panics, so a case for a
/// new kernel cannot run with a guessed class.
fn order_of(stem: &str) -> Order {
    let lane_tree = |lanes, vec, split2| Order::LaneTree { lanes, vec, split2 };
    match stem {
        "native_gemm_fma_f32" | "native_gemm_fma_f16" | "native_gemm_fma_bf16" => Order::Sequential,
        // The coopmat tiles accumulate on a matrix unit; filed as sequential until its rounding
        // is modelled.
        "gemm_proj" | "native_gemm_warp_f16_sk" | "native_gemm_warp_bf16_n128" => Order::Sequential,
        "linear_f16" => lane_tree(64, 1, false),
        "linear_f32r_v4" | "linear_f32r_mrow4_v4" | "linear_f32r_mrow8_v4" => {
            lane_tree(64, 4, false)
        }
        // 2^6 threads per output for rows of 512 and more (`gemv_f32.mo_tpo_log2`).
        "linear_f32_mo" => lane_tree(64, 4, true),
        "linear_bf16" | "native_bf16" | "native_mrow_bf16" => Order::Dot8,
        other => panic!("no reduction order for `{other}`: read its shader and add it"),
    }
}

/// The halving tree over lane values: `red[t] += red[t + stride]` for `stride = n/2 .. 1`.
fn halving_tree(mut red: Vec<f32>) -> f32 {
    let mut stride = red.len() / 2;
    while stride > 0 {
        for t in 0..stride {
            red[t] += red[t + stride];
        }
        stride /= 2;
    }
    red[0]
}

/// The order the elements of one `Dot8` chunk are added in, from the first to the last: the
/// source writes `((p0 + p4) + (p1 + p5)) + ((p2 + p6) + (p3 + p7))`, but GLSL lets a compiler
/// reassociate a sum that is not `precise`, and RADV's turns it into this chain (measured on both
/// devices tested, with Mesa 26.3.1, by which pairs of single-element terms meet before a 2^24
/// one does). It is the order the floor of every `Dot8` case uses, on any device: the floor needs
/// the right class statistically, not this driver's exact choice. `measure_reduction_orders`
/// re-checks it on whatever device it runs on, and prints where it differs.
const DOT8_CHUNK_ORDER: [usize; 8] = [3, 7, 2, 6, 5, 1, 0, 4];

/// The sum over lane values `v` as a subgroup add on RADV combines them: neighbours first, then
/// pairs of pairs (`v[i] += v[i + stride]` for `stride = 1, 2, 4 ..`), measured by the same
/// method (RADV, Mesa 26.3.1). Used as the floor's lane order everywhere; another driver's
/// subgroup add may differ, which `measure_reduction_orders` reports.
fn adjacent_tree(mut v: Vec<f32>) -> f32 {
    let mut stride = 1;
    while stride < v.len() {
        for i in (0..v.len()).step_by(2 * stride) {
            v[i] += v[i + stride];
        }
        stride *= 2;
    }
    v[0]
}

/// The f32 sum of `terms` (already rounded products, in element order) in `order`.
fn sum_in_order(order: Order, terms: &[f32]) -> f32 {
    match order {
        Order::Sequential => terms.iter().fold(0.0, |acc, &t| acc + t),
        Order::LaneTree { lanes, vec, split2 } => {
            let sets = if split2 { 2 } else { 1 };
            let mut acc = vec![0.0f32; lanes * sets * vec];
            for (e, &t) in terms.iter().enumerate() {
                let chunk = e / vec;
                let (lane, set) = (chunk % lanes, (chunk / lanes) % sets);
                acc[(lane * sets + set) * vec + e % vec] += t;
            }
            let lane_value = |lane: usize| {
                let v: Vec<f32> = (0..vec)
                    .map(|c| (0..sets).fold(0.0, |a, set| a + acc[(lane * sets + set) * vec + c]))
                    .collect();
                match v.as_slice() {
                    [x] => *x,
                    [x, y, z, w] => (x + y) + (z + w),
                    other => panic!("no lane combine for {} accumulators", other.len()),
                }
            };
            halving_tree((0..lanes).map(lane_value).collect())
        }
        Order::Dot8 => {
            const LANES: usize = 64;
            let chunks = terms.len() / 8;
            let dot = |c: usize| {
                let p = &terms[c * 8..c * 8 + 8];
                DOT8_CHUNK_ORDER.iter().fold(0.0f32, |acc, &e| acc + p[e])
            };
            let lanes: Vec<f32> = (0..LANES)
                .map(|t| {
                    let mut acc = 0.0f32;
                    let mut c = t;
                    while c < chunks {
                        acc += if c + LANES < chunks {
                            dot(c) + dot(c + LANES)
                        } else {
                            dot(c)
                        };
                        c += 2 * LANES;
                    }
                    acc
                })
                .collect();
            adjacent_tree(lanes)
        }
    }
}

/// The case's noise floor: the RMS ratio, against `want` and `mag`, of a host f32 sum in `order`
/// over the operands `prec` rounds, each product rounded to f32 before it is added. The kernel's
/// rounding is another draw from the same distribution, so the check allows it a multiple of it
/// ([`bound::RMS_MULTIPLE`]).
fn host_floor(
    order: Order,
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k): (usize, usize),
    want: &[f64],
    mag: &[f64],
) -> Result<f64, String> {
    let (ra, rw) = operand_roundings(prec)?;
    let x: Vec<f32> = x.iter().map(|&v| emulate::round(ra, v)).collect();
    let w: Vec<f32> = w.iter().map(|&v| emulate::round(rw, v)).collect();
    let mut got = Vec::with_capacity(m * N);
    let mut terms = vec![0.0f32; k];
    for r in 0..m {
        for o in 0..N {
            for (t, (a, b)) in terms
                .iter_mut()
                .zip(x[r * k..(r + 1) * k].iter().zip(&w[o * k..(o + 1) * k]))
            {
                *t = a * b;
            }
            got.push(sum_in_order(order, &terms));
        }
    }
    Ok(bound::score(&got, want, mag, k, &|_| 0.0).rms_ratio)
}

/// One ulp of `v` in the narrow store `s`. A store this harness has no float spacing for
/// (int8 codes, fp8) is not a float case.
fn store_ulp(s: Store, v: f64) -> f64 {
    fn spacing(at: f64, up: f64, down: f64) -> f64 {
        if up.is_finite() {
            up - at
        } else {
            at - down
        }
    }
    match s {
        Store::F16 => {
            let h = f16::from_f64(v.abs());
            let step = |bits: u16| f16::from_bits(bits).to_f64();
            spacing(
                h.to_f64(),
                step(h.to_bits() + 1),
                step(h.to_bits().saturating_sub(1)),
            )
        }
        Store::Bf16 => {
            let h = bf16::from_f64(v.abs());
            let step = |bits: u16| bf16::from_bits(bits).to_f64();
            spacing(
                h.to_f64(),
                step(h.to_bits() + 1),
                step(h.to_bits().saturating_sub(1)),
            )
        }
        Store::Int8 | Store::Fp8 => {
            panic!("{s:?} stores are not a float case: their bound is plan 23 S5e's")
        }
    }
}

/// What the narrow stores of `row` add to an output's bound: one ulp of the widest.
fn slack(row: &Row, v: f64) -> f64 {
    row.narrow
        .iter()
        .map(|&s| store_ulp(s, v))
        .fold(0.0, f64::max)
}

// ─── checking a run ───────────────────────────────────────────────────────────────────────────

/// The one tagged kernel of a run that dispatched `expect`, and its row, or what is wrong: a tag
/// the table refuses, another kernel, or none or several.
fn check_dispatch(tags: &[DispatchTag], expect: &str) -> Result<(Precision, &'static Row), String> {
    let refused: Vec<String> = tags.iter().filter_map(|t| check_tag(t).err()).collect();
    if !refused.is_empty() {
        return Err(refused.join("; "));
    }
    let math: Vec<&DispatchTag> = tags.iter().filter(|t| t.prec.is_some()).collect();
    match math.as_slice() {
        [one] if one.kernel == expect => Ok((
            one.prec.expect("filtered on it"),
            row_of(TABLE, one.kernel)?,
        )),
        [one] => Err(format!("dispatched `{}`, expected `{expect}`", one.kernel)),
        other => Err(format!(
            "{} tagged dispatches ({:?}), expected the one `{expect}`",
            other.len(),
            other.iter().map(|t| t.kernel).collect::<Vec<_>>()
        )),
    }
}

/// What one run produced.
struct Run {
    got: Vec<f32>,
    tags: Vec<DispatchTag>,
    /// Whether the device ran cooperative matrices for this run.
    coopmat: bool,
    device: String,
}

/// Run `case` once on `x` and the weight bytes, on a fresh backend with recording on, or `None`
/// where no device opens.
fn run(case: &Case, x: &[f32], w_bytes: &[u8]) -> Option<Run> {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.coopmat &= !case.no_coopmat;
    for (key, value) in case.tune {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
    be.record_precision();
    be.op_phase(Phase::Decode);
    let (m, k) = (case.m, case.k);
    let mut g = Graph::new();
    let xid = g.input(TensorDesc::new(vec![m, k], DType::F32));
    let wid = g.weight(TensorDesc::new(vec![N, k], case.dtype));
    let dst = g.output(TensorDesc::new(vec![m, N], DType::F32));
    g.push(Op::Linear {
        x: xid,
        weight: wid,
        dst,
        m: m as u32,
        in_f: k as u32,
        out_f: N as u32,
        w_off: 0,
    });
    let got = infr_testkit::run_graph(
        &be,
        &g,
        &[(xid, infr_testkit::f32_bytes(x)), (wid, w_bytes.to_vec())],
        dst,
        m * N,
    );
    let report = be.precision();
    let phase = report.phase(Phase::Decode);
    assert!(phase.untagged.is_empty(), "untagged dispatches: {phase}");
    assert!(
        phase.inconsistent.is_empty(),
        "inconsistent dispatches: {phase}"
    );
    Some(Run {
        got,
        tags: be.precision_log().tags(),
        coopmat: be.caps().f16_coopmat(),
        device: be.caps().name.clone(),
    })
}

/// A run's output against the reference its tag's descriptor defines: the dispatch, the bound and
/// the RMS against the case's floor, unjudged. `got` is the output to score, which a planted fault
/// replaces.
fn score_run(
    case: &Case,
    run: &Run,
    got: &[f32],
    inp: &Inputs,
    expect: &str,
) -> Result<Score, String> {
    let (prec, row) = check_dispatch(&run.tags, expect)?;
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (case.m, case.k))?;
    let floor = host_floor(
        order_of(expect),
        &prec,
        &inp.x,
        &inp.w,
        (case.m, case.k),
        &want,
        &mag,
    )?;
    Ok(bound::score(got, &want, &mag, case.k, &|v| slack(row, v)).with_floor(floor))
}

/// [`score_run`], and its verdict.
fn judge(case: &Case, run: &Run, got: &[f32], inp: &Inputs, expect: &str) -> Result<Score, String> {
    let score = score_run(case, run, got, inp, expect)?;
    score.verdict()?;
    Ok(score)
}

/// Run every case of the family `id` on this device and hold each to its bound. A family the
/// device cannot run is printed as skipped, with why.
fn run_family(id: &str) {
    assert!(CASE_IDS.contains(&id), "{id} is not a case id");
    let Some(probe) = run(
        &Case::new(DType::F32, 1, 512),
        &infr_testkit::gen_f32(512, 1),
        &infr_testkit::f32_bytes(&infr_testkit::gen_f32(N * 512, 2)),
    ) else {
        say!("SKIPPED {id}: no Vulkan device");
        return;
    };
    let coopmat = probe.coopmat;
    let mut ran = 0;
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    for case in cases(coopmat) {
        let expect = expected_stem(&case, coopmat);
        match family_of(expect) {
            Ok(f) if f == id => {}
            Ok(_) => continue,
            Err(why) => {
                failures.push(format!("{}: {why}", case.label()));
                continue;
            }
        }
        let inp = inputs(case.dtype, case.m, case.k, false);
        let Some(r) = run(&case, &inp.x, &inp.w_bytes) else {
            panic!(
                "{id}: no device opened for `{}` after {ran} cases ran",
                case.label()
            );
        };
        ran += 1;
        match score_run(&case, &r, &r.got, &inp, expect) {
            Ok(score) => {
                let verdict = score.verdict();
                say!(
                    "{id} {:<28} {expect:<28} {} {score}",
                    case.label(),
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                worst = worst.max(score.worst_ratio);
                worst_rms = worst_rms.max(score.rms_over_floor());
                if let Err(why) = verdict {
                    failures.push(format!("{}: {why}", case.label()));
                }
            }
            Err(why) => failures.push(format!("{}: {why}", case.label())),
        }
    }
    if ran == 0 {
        say!(
            "SKIPPED {id} on {}: the device routes none of its cases there (cooperative matrices: {coopmat})",
            probe.device
        );
        return;
    }
    say!(
        "RAN {id} on {}: {ran} cases, worst ratio to the bound {worst:.4}, worst RMS over its floor {worst_rms:.3}",
        probe.device
    );
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemv_matches_its_emulation() {
    run_family("float_gemv");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemm_fma_matches_its_emulation() {
    run_family("float_gemm_fma");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemm_coopmat_matches_its_emulation() {
    run_family("float_gemm_coopmat");
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The fma GEMM case the planted faults corrupt: f32 weights on a device with cooperative
/// matrices masked, so every device takes `native_gemm_fma_f32`.
const PLANTED: Case = Case::new(DType::F32, 64, 512).without_coopmat();

/// The unperturbed run of [`PLANTED`] on positive operands, where an output is its own `Σ|t|`:
/// the run and its inputs, after checking the dispatch and that every output is inside its bound.
/// The RMS is not checked here: a sequential f32 sum of same-sign terms rounds at the size of the
/// running total, so its error in units of `u·Σ|t|` is several times that of mixed signs, and the
/// bound is what the fault is measured against.
fn planted_baseline() -> Option<(Run, Inputs)> {
    let inp = inputs(PLANTED.dtype, PLANTED.m, PLANTED.k, true);
    let r = run(&PLANTED, &inp.x, &inp.w_bytes)?;
    let (prec, row) = check_dispatch(&r.tags, "native_gemm_fma_f32")
        .unwrap_or_else(|why| panic!("the unperturbed {} run: {why}", PLANTED.label()));
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (PLANTED.m, PLANTED.k)).unwrap();
    let s = bound::score(&r.got, &want, &mag, PLANTED.k, &|v| slack(row, v));
    assert!(
        s.worst_ratio <= 1.0,
        "the unperturbed {} run is over its bound: {s}",
        PLANTED.label()
    );
    Some((r, inp))
}

/// A kernel that stores its f32 result through an f16 (a copy of `native_gemm_fma_f32` with a
/// `float16_t` store) writes each output rounded to f16, whatever it accumulated in: so the
/// planted fault is the real kernel's output rounded to f16. The row of an f32 kernel names no
/// narrow store, so the output is over its bound; the same output passes where the row says the
/// kernel stores f16, which shows the ulp term is the only thing that admits it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_store_exceeds_the_bound() {
    let Some((r, inp)) = planted_baseline() else {
        say!("SKIPPED the planted f16 store: no Vulkan device");
        return;
    };
    let stored: Vec<f32> = r
        .got
        .iter()
        .map(|&v| emulate::round(Round::F16, v))
        .collect();
    let err = judge(&PLANTED, &r, &stored, &inp, "native_gemm_fma_f32")
        .expect_err("an f16 store must exceed the bound of an f32 kernel");
    say!("planted f16 store, caught: {err}");
    assert!(
        err.contains("its bound"),
        "caught by the bound itself: {err}"
    );
    // The checker's own measurement of the fault, for the report.
    let (prec, row) = check_dispatch(&r.tags, "native_gemm_fma_f32").unwrap();
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (PLANTED.m, PLANTED.k)).unwrap();
    let s = bound::score(&stored, &want, &mag, PLANTED.k, &|v| slack(row, v));
    assert!(s.worst_ratio > 1.0, "{s}");
    let f16_row = Row {
        narrow: &[Store::F16],
        ..*row
    };
    let admitted = bound::score(&stored, &want, &mag, PLANTED.k, &|v| slack(&f16_row, v));
    say!("planted f16 store: {s}; with the f16 store declared: {admitted}");
    assert!(
        admitted.worst_ratio <= 1.0,
        "one f16 ulp must admit an f16 store: {admitted}"
    );
}

/// A kernel that drops a K slice (a split-K partial never added, a loop one tile short) returns
/// the output without that slice's partial sum, which is exactly what the unmodified kernel
/// returns on activations whose columns of the slice are zero. So the fault is that run, scored
/// against the reference of the activations as they were.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_k_slice_exceeds_the_bound() {
    let (m, k) = (PLANTED.m, PLANTED.k);
    let inp = inputs(PLANTED.dtype, m, k, false);
    let mut dropped = inp.x.clone();
    for row in dropped.chunks_mut(k) {
        row[k / 4..k / 2].fill(0.0);
    }
    let Some(r) = run(&PLANTED, &dropped, &inp.w_bytes) else {
        say!("SKIPPED the planted dropped K slice: no Vulkan device");
        return;
    };
    let err = judge(&PLANTED, &r, &r.got, &inp, "native_gemm_fma_f32")
        .expect_err("a dropped K slice must exceed the bound");
    say!("planted dropped K slice, caught: {err}");
    let clean = Inputs {
        x: dropped,
        w: inp.w.clone(),
        w_bytes: inp.w_bytes.clone(),
    };
    judge(&PLANTED, &r, &r.got, &clean, "native_gemm_fma_f32")
        .expect("the same output is right for the activations it ran on");
}

// ─── the order model against the GPU ──────────────────────────────────────────────────────────

/// Operands whose products are exact in f32 (small integers, and two terms of plus and minus 2^24
/// in the first chunk and the 37th element) and whose sums round, so a fused multiply-add cannot
/// change a result and a kernel's output is determined by the order it adds in alone.
fn exact_inputs(dtype: DType, m: usize, k: usize) -> Inputs {
    let mut rng = Lcg(0x0dd ^ (m * 131 + k) as u64 ^ dtype as u64);
    let mut small = || (rng.bits() % 7) as f32 - 3.0;
    let mut x: Vec<f32> = (0..m * k).map(|_| small()).collect();
    let mut w: Vec<f32> = (0..N * k).map(|_| small()).collect();
    for r in 0..m {
        x[r * k] = 4096.0;
        x[r * k + 37] = 4096.0;
    }
    for o in 0..N {
        w[o * k] = 4096.0;
        w[o * k + 37] = -4096.0;
    }
    let (w, w_bytes) = pack_weight(dtype, &w);
    Inputs { x, w, w_bytes }
}

/// Run `case` on [`exact_inputs`], check it dispatched `expect`, and count the outputs that differ
/// bit for bit from the host sum in `model`'s order, and the outputs where that sum is not the
/// exact one (so the inputs did make the order matter), with the device's name. `None` where no
/// device opens; `Some(Err(why))` where the case did not dispatch `expect` there.
fn order_disagreements(
    case: Case,
    expect: &str,
    model: Order,
) -> Option<Result<(usize, usize, usize, String), String>> {
    let inp = exact_inputs(case.dtype, case.m, case.k);
    let r = run(&case, &inp.x, &inp.w_bytes)?;
    if let Err(why) = check_dispatch(&r.tags, expect) {
        return Some(Err(why));
    }
    let k = case.k;
    let (mut differ, mut rounded) = (0, 0);
    for row in 0..case.m {
        for o in 0..N {
            let terms: Vec<f32> = (0..k)
                .map(|i| inp.x[row * k + i] * inp.w[o * k + i])
                .collect();
            let exact: f64 = terms.iter().map(|&t| f64::from(t)).sum();
            let host = sum_in_order(model, &terms);
            rounded += usize::from(f64::from(host) != exact);
            differ += usize::from(host.to_bits() != r.got[row * N + o].to_bits());
        }
    }
    Some(Ok((differ, rounded, case.m * N, r.device)))
}

/// One kernel per reduction order class, with the case that dispatches it on any device that has
/// it: `(class, stem, case)`.
fn order_classes() -> [(&'static str, &'static str, Case); 5] {
    [
        (
            "sequential",
            "native_gemm_fma_f32",
            Case::new(DType::F32, 64, 512).without_coopmat(),
        ),
        (
            "lane tree 64x1",
            "linear_f16",
            Case::new(DType::F16, 1, 512),
        ),
        (
            "lane tree 64x4",
            "linear_f32r_v4",
            Case::new(DType::F32, 1, 512),
        ),
        (
            "lane tree 64x4, split",
            "linear_f32_mo",
            Case::new(DType::F32, 1, 512).tuned(KQ_FMA),
        ),
        ("dot8", "native_bf16", Case::new(DType::Bf16, 1, 512)),
    ]
}

/// MEASUREMENT, not a gate: for each reduction order class, whether the GPU's output equals the
/// host sum in the class's modelled order bit for bit, on this device, at k = 512 and
/// `LONG_K`. It is a measurement because some of these orders are a compiler's choice (the
/// `Dot8` chunk and lane orders are RADV's, see [`DOT8_CHUNK_ORDER`]); a correct driver may add in
/// another order, and a test that failed there would be failing hardware that is right. The
/// floors only need the order's class right statistically (`RMS_MULTIPLE` absorbs the rest).
///
/// When a case's RMS looks off against its floor, run this on that device
/// (`INFR_DEV=<dev> cargo nextest run -p infr-vulkan --lib --run-ignored all -E
/// 'test(measure_reduction_orders)' --no-capture`): a class printed as differing says that
/// device's kernel adds in another order than the floor models, and the floor of that class is
/// the thing to fix (a new `Order`), not the bound.
///
/// What it asserts: the inputs made most sums round (so a match says something), and every class
/// either ran or was printed as skipped with why.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_reduction_orders() {
    let classes = order_classes();
    let (mut ran, mut skipped) = (0, 0);
    for (class, expect, case) in classes {
        for k in [512, LONG_K] {
            let case = Case { k, ..case };
            let model = order_of(expect);
            match order_disagreements(case, expect, model) {
                None => {
                    skipped += 1;
                    say!("SKIPPED order {class} (`{expect}` k={k}): no Vulkan device");
                }
                Some(Err(why)) => {
                    skipped += 1;
                    say!("SKIPPED order {class} (`{expect}` k={k}): {why}");
                }
                Some(Ok((differ, rounded, n, device))) => {
                    ran += 1;
                    let verdict = if differ == 0 {
                        "matches bit for bit".to_string()
                    } else {
                        format!("{differ} of {n} outputs differ")
                    };
                    say!(
                        "order {class} (`{expect}` k={k}) on {device}: {verdict}; {rounded} of {n} sums round"
                    );
                    assert!(
                        rounded > n / 2,
                        "`{expect}` k={k}: only {rounded} of {n} sums round, so the inputs say nothing of order"
                    );
                }
            }
        }
    }
    assert_eq!(
        ran + skipped,
        classes.len() * 2,
        "every class ran or was listed as skipped"
    );
}

/// The share of outputs, in percent, on which modelling `linear_f16` as sequential must disagree
/// with the GPU: the host-side share of the same inputs is
/// `the_sequential_and_lane_tree_sums_of_the_exact_inputs_disagree_on_most_outputs`.
const MIN_ORDER_DISAGREEMENT_PERCENT: usize = 80;

/// The one order check that is a gate: `linear_f16` is 64 lanes each adding every 64th element,
/// then a tree over the lanes, with a barrier between the two. No compiler can turn that into an
/// element-order sum, so modelling it as `Sequential` must disagree with the GPU on most outputs
/// of [`exact_inputs`], whatever the driver. It shows [`measure_reduction_orders`] can tell an
/// order from another.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_wrongly_modelled_order_disagrees_with_the_gpu() {
    let Some(measured) = order_disagreements(
        Case::new(DType::F16, 1, 512),
        "linear_f16",
        Order::Sequential,
    ) else {
        say!("SKIPPED the wrong order model: no Vulkan device");
        return;
    };
    let (differ, _, n, device) = match measured {
        Ok(m) => m,
        Err(why) => {
            say!("SKIPPED the wrong order model: this device does not run `linear_f16` ({why})");
            return;
        }
    };
    say!("linear_f16 modelled as Sequential on {device}: {differ} of {n} outputs differ");
    assert!(
        differ * 100 >= n * MIN_ORDER_DISAGREEMENT_PERCENT,
        "{differ} of {n}"
    );
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// The margin of [`a_wrongly_modelled_order_disagrees_with_the_gpu`], on the host: the sequential
/// and the 64-lane tree sums of its inputs differ bit for bit on most outputs, so a GPU that adds
/// as the lane tree (whatever its compiler does within it) disagrees with the sequential model on
/// as many. Independent of any driver.
#[test]
fn the_sequential_and_lane_tree_sums_of_the_exact_inputs_disagree_on_most_outputs() {
    let (m, k) = (1, 512);
    let inp = exact_inputs(DType::F16, m, k);
    let tree = Order::LaneTree {
        lanes: 64,
        vec: 1,
        split2: false,
    };
    let differ = (0..N)
        .filter(|&o| {
            let terms: Vec<f32> = (0..k).map(|i| inp.x[i] * inp.w[o * k + i]).collect();
            sum_in_order(Order::Sequential, &terms).to_bits()
                != sum_in_order(tree, &terms).to_bits()
        })
        .count();
    say!("sequential and lane tree differ on {differ} of {N} outputs");
    assert!(
        differ * 100 >= N * MIN_ORDER_DISAGREEMENT_PERCENT,
        "{differ} of {N}"
    );
}

/// The tag a dispatch of `kernel` with `prec` leaves.
fn tag(kernel: &'static str, prec: Option<Precision>) -> DispatchTag {
    DispatchTag {
        phase: Phase::Decode,
        role: infr_core::precision::OpRole::Linear,
        op: "linear",
        graph: 0,
        index: 0,
        part: infr_core::precision::Part::Whole,
        prec,
        rounds: None,
        kv: None,
        kernel,
    }
}

#[test]
fn the_table_and_the_harness_name_the_same_cases() {
    // Every kernel a case may dispatch has a row naming one of the harness's case ids.
    for coopmat in [false, true] {
        for case in cases(coopmat) {
            let stem = expected_stem(&case, coopmat);
            let family = family_of(stem).unwrap_or_else(|why| panic!("{}: {why}", case.label()));
            assert!(
                CASE_IDS.contains(&family),
                "{}: `{stem}` names the case `{family}`, which this harness does not run",
                case.label()
            );
        }
    }
    // Every case id a row names is one the harness runs, and each of the harness's has a row.
    for row in TABLE {
        if let Some(id) = row.case {
            assert!(
                CASE_IDS.contains(&id),
                "a row names the unknown case `{id}`"
            );
        }
    }
    for id in CASE_IDS {
        assert!(
            TABLE.iter().any(|r| r.case == Some(id)),
            "no row names the case `{id}`"
        );
    }
}

#[test]
fn every_case_expects_a_stem_that_is_built_and_declares_a_linear() {
    for coopmat in [false, true] {
        for case in cases(coopmat) {
            let stem = expected_stem(&case, coopmat);
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&stem),
                "{}: `{stem}` is not a built stem",
                case.label()
            );
            let row = row_of(TABLE, stem).unwrap();
            assert!(
                row.allowed
                    .iter()
                    .all(|p| matches!(p, Precision::Linear { .. })),
                "{}: `{stem}`'s row allows an attention precision",
                case.label()
            );
            assert!(
                !row.allowed.is_empty(),
                "{}: `{stem}` declares none",
                case.label()
            );
        }
    }
}

#[test]
fn the_dispatch_check_names_the_wrong_kernel_and_the_wrong_count() {
    let f32_linear = crate::precision::F32_LINEAR;
    let ok = [
        tag("native_gemm_fma_f32", Some(f32_linear)),
        tag("copy_buffer", None),
    ];
    assert!(check_dispatch(&ok, "native_gemm_fma_f32").is_ok());
    let wrong = check_dispatch(&ok, "gemm_proj").unwrap_err();
    assert!(
        wrong.contains("dispatched `native_gemm_fma_f32`, expected `gemm_proj`"),
        "{wrong}"
    );
    let none = check_dispatch(&[tag("copy_buffer", None)], "gemm_proj").unwrap_err();
    assert!(none.contains("0 tagged dispatches"), "{none}");
    let two = [
        tag("native_gemm_fma_f32", Some(f32_linear)),
        tag("native_gemm_fma_f16", Some(f32_linear)),
    ];
    assert!(check_dispatch(&two, "native_gemm_fma_f32")
        .unwrap_err()
        .contains("2 tagged"));
    // A descriptor the kernel's row does not allow is the table's refusal.
    let f16_on_fma = crate::precision_table::TABLE
        .iter()
        .flat_map(|r| r.allowed.iter().copied())
        .find(|p| matches!(p, Precision::Linear { act: Act::F16, .. }))
        .expect("the table has an f16-activation descriptor");
    let refused = check_dispatch(
        &[tag("native_gemm_fma_f32", Some(f16_on_fma))],
        "native_gemm_fma_f32",
    );
    assert!(refused.is_err(), "{refused:?}");
}

#[test]
fn the_reference_rounds_the_operands_its_descriptor_says() {
    let f32_linear = crate::precision::F32_LINEAR;
    let f16_staged = TABLE
        .iter()
        .flat_map(|r| r.allowed.iter().copied())
        .find(|p| {
            matches!(
                p,
                Precision::Linear {
                    act: Act::F16,
                    weight: Weight::F16 { exact: false },
                    ..
                }
            )
        })
        .expect("the table has the staged f16 descriptor");
    // One output, k = 1, N outputs of the same weight value: 1 + 2^-12 is not an f16.
    let x = [1.0f32 + 2f32.powi(-12)];
    let w = vec![1.0f32; N];
    let (exact, _) = reference(&f32_linear, &x, &w, (1, 1)).unwrap();
    assert_eq!(exact[0], f64::from(x[0]), "f32 operands are not rounded");
    let (staged, mag) = reference(&f16_staged, &x, &w, (1, 1)).unwrap();
    assert_eq!(staged[0], 1.0, "an f16 activation is rounded to f16");
    assert_eq!(mag[0], 1.0);
}

#[test]
fn a_narrow_store_adds_one_ulp_of_its_type() {
    // f16 spacing at 1.0 is 2^-10, at 2048 it is 2; bf16 at 1.0 is 2^-7.
    assert_eq!(store_ulp(Store::F16, 1.0), 2f64.powi(-10));
    assert_eq!(store_ulp(Store::F16, 2048.0), 2.0);
    assert_eq!(store_ulp(Store::Bf16, 1.0), 2f64.powi(-7));
    assert_eq!(
        store_ulp(Store::F16, -1.0),
        2f64.powi(-10),
        "the sign is not the spacing"
    );
    // Past f16's largest value the spacing is the one below it, not infinity.
    assert!(store_ulp(Store::F16, 65504.0).is_finite());
    let f32_row = row_of(TABLE, "native_gemm_fma_f32").unwrap();
    assert_eq!(
        slack(f32_row, 100.0),
        0.0,
        "an f32 kernel stores no narrow type"
    );
    let f16_row = Row {
        narrow: &[Store::F16],
        ..*f32_row
    };
    assert_eq!(slack(&f16_row, 100.0), 2f64.powi(-4));
}

/// A host sum of `x · wᵀ` over `inp` in f32, one lane, each partial sum rounded by `acc` (the
/// identity for f32).
fn host_sum(inp: &Inputs, (m, k): (usize, usize), acc: fn(f32) -> f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(m * N);
    for r in 0..m {
        for o in 0..N {
            let mut sum = 0.0f32;
            for (a, b) in inp.x[r * k..(r + 1) * k]
                .iter()
                .zip(&inp.w[o * k..(o + 1) * k])
            {
                sum = acc(sum + a * b);
            }
            out.push(sum);
        }
    }
    out
}

/// The floor is what a sequential f32 host sum measures: the one `host_floor` returns equals the
/// RMS ratio of a plain element-order sum scored on its own, and sits well under the f16 case's.
#[test]
fn the_floor_is_what_the_sequential_host_f32_sum_measures() {
    for (m, k) in [(64, 512), (4, 512), (64, LONG_K)] {
        let inp = inputs(DType::F32, m, k, false);
        let prec = crate::precision::F32_LINEAR;
        let (want, mag) = reference(&prec, &inp.x, &inp.w, (m, k)).unwrap();
        let floor = host_floor(
            Order::Sequential,
            &prec,
            &inp.x,
            &inp.w,
            (m, k),
            &want,
            &mag,
        )
        .unwrap();
        let measured = bound::score(&host_sum(&inp, (m, k), |v| v), &want, &mag, k, &|_| 0.0);
        assert_eq!(floor, measured.rms_ratio, "m={m} k={k}");
        assert!(floor > 0.0, "m={m} k={k}: a sum of this length rounds");
        measured
            .with_floor(floor)
            .verdict()
            .unwrap_or_else(|why| panic!("m={m} k={k}: {why}"));
    }
}

/// And the check has teeth on the same inputs: the same sum with every partial sum rounded to f16
/// (an accumulator one precision down) is far over the floor's multiple.
#[test]
fn an_f16_accumulation_fails_the_check_on_the_same_inputs() {
    let (m, k) = (64, 512);
    let mut inp = inputs(DType::F32, m, k, false);
    // Scaled down so the partial sums stay inside f16's range: an overflow to inf would pass any
    // check and say nothing about rounding.
    inp.x.iter_mut().for_each(|v| *v *= 1e-3);
    let prec = crate::precision::F32_LINEAR;
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (m, k)).unwrap();
    let floor = host_floor(
        Order::Sequential,
        &prec,
        &inp.x,
        &inp.w,
        (m, k),
        &want,
        &mag,
    )
    .unwrap();
    let got = host_sum(&inp, (m, k), |v| emulate::round(Round::F16, v));
    assert!(got.iter().all(|v| v.is_finite()), "the f16 sum overflowed");
    let score = bound::score(&got, &want, &mag, k, &|_| 0.0).with_floor(floor);
    assert!(score.verdict().is_err(), "{score}");
    let over = score.rms_ratio / score.rms_limit();
    say!(
        "f16 accumulation: RMS {:.2} is {over:.1}x the limit ({score})",
        score.rms_ratio
    );
    // Far above the limit, not just over it: the multiple of 2 must tell a correct kernel from
    // an f16 accumulator by orders of magnitude.
    assert!(over >= 100.0, "{score}");
}

/// Every kernel a case expects has a reduction order, and the orders sum exactly where the sum is
/// exact (small integers) and differ from one another where rounding shows.
#[test]
fn every_expected_stem_has_a_reduction_order_and_the_orders_are_sums() {
    for coopmat in [false, true] {
        for case in cases(coopmat) {
            order_of(expected_stem(&case, coopmat));
        }
    }
    let orders = [
        Order::Sequential,
        Order::LaneTree {
            lanes: 64,
            vec: 1,
            split2: false,
        },
        Order::LaneTree {
            lanes: 64,
            vec: 4,
            split2: false,
        },
        Order::LaneTree {
            lanes: 64,
            vec: 4,
            split2: true,
        },
        Order::Dot8,
    ];
    for k in [512usize, LONG_K] {
        let ints: Vec<f32> = (0..k).map(|i| (i % 7) as f32 - 3.0).collect();
        let exact: f32 = ints.iter().sum();
        for order in orders {
            assert_eq!(sum_in_order(order, &ints), exact, "{order:?} k={k}");
        }
        // A big term in the first lane and small ones after it: the orders round differently.
        let mut hard: Vec<f32> = (0..k).map(|i| 1.0 + (i % 13) as f32 * 1e-3).collect();
        hard[0] = 1.0e7;
        let sums: Vec<u32> = orders
            .iter()
            .map(|&o| sum_in_order(o, &hard).to_bits())
            .collect();
        assert!(
            sums.iter().any(|&b| b != sums[0]),
            "k={k}: every order summed the hard case alike"
        );
    }
}
