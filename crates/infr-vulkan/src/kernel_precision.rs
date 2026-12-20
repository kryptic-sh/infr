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
//! runs depends on the device, so [`expected_stem`] names it for the float cases (and
//! [`KqFmaCase::stem`] for the fp32 K-quant prefill GEMM cases); the case fails if the run
//! dispatched another kernel, if any tag the run recorded fails [`check_tag`], or if the run left
//! an op untagged or inconsistent. The expected stem's row names the case id (`float_gemv`,
//! `float_gemm_fma`, `float_gemm_coopmat`, `kq_fma_gemm`) that holds it, and
//! [`the_table_and_the_harness_name_the_same_cases`] keeps the two lists equal.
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
//! tree. A coopmat tile's floor is its matrix unit's accumulate where the harness models that
//! unit: RDNA3's WMMA ([`Order::CoopmatRdna3`], [`coopmat_rdna3_dot`]), fitted bit for bit on the
//! RX 7900 XTX, and RDNA4's ([`Order::CoopmatRdna4`], [`coopmat_rdna4_dot`]), fitted bit for bit
//! on the RX 9060 XT, each of which rounds coarser than an f32 add. On any other coopmat device the
//! floor is the sequential placeholder and each case's line says the unit is unmodelled there
//! ([`CoopmatUnit`]); the same [`bound::RMS_MULTIPLE`] applies either way.
//!
//! **When a floor looks off** (a case's RMS far from its floor), run `measure_reduction_orders` on
//! that device: it prints, per reduction order class, whether the GPU adds in the order the floor
//! models, bit for bit. It is a measurement and gates nothing (some orders are a compiler's
//! choice, and a correct driver may differ); a class that differs says which `Order` to add or fix.
//!
//! **Planted faults** keep the checker honest ([`a_planted_f16_store_exceeds_the_bound`],
//! [`a_planted_dropped_k_slice_exceeds_the_bound`],
//! [`a_planted_dropped_kq_fma_k_slice_exceeds_the_bound`]); none edits a shader.
//!
//! **The int8 kernels** (S5e: the dp4a GEMVs, the dense `mmq` GEMM, the dp4a K-quant GEMM and the
//! int8 cooperative-matrix GEMM) are the families of [`int8`], which share this module's runner,
//! dispatch check and lane trees and say how their bound and floor differ.
//!
//! **The attention kernels** (S5f: the decode split and its combine, the rows-batched split-K
//! `attn_partial_mrows` at 32 and 16 lanes, the flash kernels and their combine, `attn_nc_fa`,
//! MLA and `attn.comp`) are the families of [`attention`], whose bound is derived per kernel from
//! the softmax's steps rather than one dot product's `γ(k)`.
//!
//! **The norms, activations, rope, softcap, the row softmax, argmax and the plumbing ops** (S5g)
//! are the families of [`elementwise`]. They declare no precision and file no dispatch tag, so a
//! case checks the kernels it dispatched from the recorded grids, and its bound comes from the
//! Vulkan spec's precision for each operation its shader writes.
//!
//! **The MoE router, the accumulate across experts and the int8 quantizers** (S5h) are the
//! families of [`moe`], **the expert GEMMs** [`moe_mmq`]'s; **the EXL3 trellis dequant, its
//! decode GEMV and the Hadamard transforms**, with the prefill GEMM's S10 measurement, are
//! [`exl3`]'s; **the convolutions and the DeltaNet recurrence** are [`recurrent`]'s. They drive
//! the recorder directly ([`direct`]), so each stage is judged on the inputs it reads, and record
//! precision tags under an open op, held to the table.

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

pub(crate) mod attention;
mod direct;
mod elementwise;
mod exl3;
mod int8;
mod moe;
mod moe_mmq;
mod recurrent;

/// Output columns of every case: a multiple of 64 and 128, so the GEMM tiers take it.
const N: usize = 128;

/// The case ids the table's rows may name for the kernels this harness runs.
const CASE_IDS: [&str; 4] = [
    "float_gemv",
    "float_gemm_fma",
    "float_gemm_coopmat",
    "kq_fma_gemm",
];

/// `gemv.kq_fma`: on, the one-row f32 and bf16 Linears take their fp32 decode kernels
/// (`linear_f32_mo`, `linear_bf16`). `linear_f32_mo`'s threads per output are tunable per device
/// (`gemv_f32.mo_tpo_log2`), and its order model ([`Order::LaneTree`], 64 lanes) assumes 6, so the
/// case pins it. The opt-in GEMV variants (`gemv.bf16_dot` and `gemv.subgroup_rotate` for bf16,
/// `gemv.coopvec` for one-row f16) take their Linear ahead of the default decode kernels, so both
/// sets pin them off.
const KQ_FMA: &[(&str, &str)] = &[
    ("gemv.kq_fma", "true"),
    ("gemv_f32.mo_tpo_log2", "6"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
];

/// `gemv.kq_fma` off, which every case that does not pin [`KQ_FMA`] pins: the one-row f32 and
/// bf16 Linears then take `linear_f32r_v4` and `native_bf16` on every device. The parameter's
/// default and tuning rows differ by device, so an unpinned case's route would depend on the
/// device it runs on.
const NO_KQ_FMA: &[(&str, &str)] = &[
    ("gemv.kq_fma", "false"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
];

/// `gemm.coopmat_fresh_acc` on, with the pins every float case holds ([`NO_KQ_FMA`]) and
/// `gemm.float_coopmat` on, which RDNA3 under RADV (`radv-rdna3-float-coopmat-off`) and RDNA4
/// under RADV and the AMD Windows driver (`radv-rdna4-float-coopmat-off`,
/// `amd-proprietary-rdna4-float-coopmat-off`) turn off by default: the case then reaches the
/// coopmat `_fa` tile on every coopmat device, not the fma GEMM.
const FRESH_ACC: &[(&str, &str)] = &[
    ("gemv.kq_fma", "false"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
    ("gemm.float_coopmat", "true"),
    (FRESH_ACC_KEY, "true"),
];

/// [`FRESH_ACC`] is [`NO_KQ_FMA`] and the two pins the fresh-accumulator cases add, so the
/// float-case pins cannot drift apart from it.
#[test]
fn the_fresh_accumulator_pins_extend_the_float_case_pins() {
    assert!(FRESH_ACC.starts_with(NO_KQ_FMA));
    assert_eq!(
        &FRESH_ACC[NO_KQ_FMA.len()..],
        [("gemm.float_coopmat", "true"), (FRESH_ACC_KEY, "true")]
    );
}

/// The tuning key of the fresh-accumulator twins.
const FRESH_ACC_KEY: &str = "gemm.coopmat_fresh_acc";

/// Whether a run with the tuning `tune` pinned takes the fresh-accumulator twins: its own pin of
/// [`FRESH_ACC_KEY`], else the test environment's (`INFR_TUNE=gemm.coopmat_fresh_acc=true`), else
/// off, the parameter's default.
fn fresh_acc_of(tune: &[(&str, &str)]) -> bool {
    let env = infr_testkit::env_config();
    let value = tune
        .iter()
        .rev()
        .find(|(key, _)| *key == FRESH_ACC_KEY)
        .map(|&(_, value)| value)
        .or_else(|| env.kernels.vulkan.tune.value_for(FRESH_ACC_KEY));
    value.is_some_and(|v| crate::tuning::parse_bool(v).expect("a boolean tuning value"))
}

/// The fresh-accumulator twin of the coopmat GEMM `stem` that has a case, or `stem` itself for any
/// other kernel (which has none).
fn fresh_acc_twin(stem: &'static str) -> &'static str {
    match stem {
        "gemm_proj" => "gemm_proj_fa",
        "native_gemm_warp_bf16_n128" => "native_gemm_warp_bf16_n128_fa",
        "native_gemm_warp_f16_sk" => "native_gemm_warp_f16_sk_fa",
        other => other,
    }
}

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
    /// Tuning parameters pinned for the run: [`NO_KQ_FMA`] unless the case pins [`KQ_FMA`].
    tune: &'static [(&'static str, &'static str)],
}

impl Case {
    const fn new(dtype: DType, m: usize, k: usize) -> Self {
        Self {
            dtype,
            m,
            k,
            no_coopmat: false,
            tune: NO_KQ_FMA,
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

    /// Whether the case pins `gemv.kq_fma` on.
    fn kq_fma(&self) -> bool {
        self.tune.contains(&("gemv.kq_fma", "true"))
    }

    /// Whether the run takes the fresh-accumulator twins of the coopmat GEMMs ([`fresh_acc_of`]).
    fn fresh_acc(&self) -> bool {
        fresh_acc_of(self.tune)
    }

    fn label(&self) -> String {
        format!(
            "{:?} m={} k={}{}{}{}",
            self.dtype,
            self.m,
            self.k,
            if self.no_coopmat { " no-coopmat" } else { "" },
            if self.kq_fma() { " kq_fma" } else { "" },
            if self.fresh_acc() { " fresh-acc" } else { "" }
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
    // The fresh-accumulator twins of the coopmat GEMMs, on the shapes that reach one: a whole
    // tile, a ragged one and the long dot product (F16's split-K tile).
    if coopmat {
        for dtype in [DType::F16, DType::Bf16] {
            for (m, k) in [(64, 512), (130, 512), (64, LONG_K)] {
                out.push(Case::new(dtype, m, k).tuned(FRESH_ACC));
            }
        }
    }
    out
}

/// The kernel a case dispatches on a device that runs cooperative matrices (`coopmat`, after the
/// case's own masking) or not: the one tagged kernel of its Linear. Read off the adapter's routing
/// (`float_linear`, `nc_gemm_choice`, the multi-row bands, `Recorder::linear_f32_kernel` and
/// `Recorder::linear_native_routed_at` for one row, which `gemv.kq_fma` steers and every case
/// pins) and confirmed on the RX 7900 XTX and the Raphael iGPU; a device that routes differently
/// fails the case, and is told which kernel it ran. With `gemm.coopmat_fresh_acc` on for the case
/// ([`Case::fresh_acc`]) a coopmat GEMM is its `_fa` twin.
fn expected_stem(case: &Case, coopmat: bool) -> &'static str {
    let coopmat = coopmat && !case.no_coopmat;
    let stem = plain_expected_stem(case, coopmat);
    if coopmat && case.fresh_acc() {
        fresh_acc_twin(stem)
    } else {
        stem
    }
}

/// [`expected_stem`] before `gemm.coopmat_fresh_acc` picks the twin of a coopmat GEMM; `coopmat`
/// is after the case's own masking.
fn plain_expected_stem(case: &Case, coopmat: bool) -> &'static str {
    let kq = case.kq_fma();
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
struct Lcg(rngr::Lcg64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(rngr::Lcg64::new(seed))
    }

    fn bits(&mut self) -> u64 {
        self.0.next_u64() >> 24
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
    let mut rng = Lcg::new(0x5eed ^ (m * 131 + k) as u64 ^ dtype as u64);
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
        Weight::F32 | Weight::Widened => Round::None,
        Weight::F16 { .. } => Round::F16,
        Weight::Bf16 { .. } => Round::Bf16,
        Weight::Int8Codes { .. } | Weight::Fp8 => {
            return Err(format!("{weight:?} is not a float weight (plan 23 S5e)"));
        }
    };
    Ok((act, weight))
}

/// The f64 reference of `x · wᵀ` over the operands `prec` rounds, and each output's `Σ|t_i|`, for
/// `m × k` activations against an `n × k` weight.
fn reference_n(
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k, n): (usize, usize, usize),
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
    let (mut want, mut mag) = (Vec::with_capacity(m * n), Vec::with_capacity(m * n));
    for r in 0..m {
        for o in 0..n {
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

/// [`reference_n`] for the default width [`N`].
fn reference(
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k): (usize, usize),
) -> Result<(Vec<f64>, Vec<f64>), String> {
    reference_n(prec, x, w, (m, k, N))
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
    /// One f32 FMA accumulator per K slice in element order (`native_gemm_kq_fma.comp`), with the
    /// `splits` slice partials then added in f32 first to last (`splitk_reduce.comp`). `splits = 1`
    /// is the direct tile. Needs the operands, not pre-rounded products, so it is summed by
    /// [`dot_in_order`].
    SequentialFma { splits: usize },
    /// RDNA3's WMMA accumulate over f16 operands, [`coopmat_rdna3_dot`]: K cut into `splits`
    /// ranges as the split-K tile cuts it (1 for a tile without split-K), each accumulated from
    /// zero, then the partials added in f32 first to last. It needs the operands, not the
    /// products, so it is summed by [`dot_in_order`]. A fresh-accumulator tile (`fresh_bk`,
    /// `gemm.coopmat_fresh_acc`) cuts each range further into runs of that many K, each
    /// accumulated from zero and added into the range's running sum in f32 first to last
    /// ([`coopmat_fresh_acc_dot`]); `None` is one run per range.
    CoopmatRdna3 {
        splits: usize,
        fresh_bk: Option<usize>,
    },
    /// RDNA4's WMMA accumulate over f16 operands, [`coopmat_rdna4_dot`], split and cut into
    /// fresh-accumulator runs as [`Order::CoopmatRdna3`] is.
    CoopmatRdna4 {
        splits: usize,
        fresh_bk: Option<usize>,
    },
}

/// The cooperative-matrix unit of the device that ran a case, which decides the floor of a coopmat
/// tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoopmatUnit {
    /// RDNA3's WMMA (the device's architecture bucket is `AmdRdna3`): its accumulate is
    /// [`coopmat_rdna3_dot`]. Fitted on the RX 7900 XTX under RADV only. Keyed on the
    /// architecture, not the driver, on the assumption that the rounding is the WMMA
    /// instruction's and any driver issues it; that is untested off RADV
    /// (`B-XTX-COOPMAT-ACCUM-NOISE`).
    Rdna3,
    /// RDNA4's WMMA (the architecture bucket is `AmdRdna4`): its accumulate is
    /// [`coopmat_rdna4_dot`]. Fitted on the RX 9060 XT under RADV only, and keyed on the
    /// architecture as [`CoopmatUnit::Rdna3`] is (`B-RDNA4-COOPMAT-ACCUM`).
    Rdna4,
    /// Any other unit, or no unit: unmodelled, so a coopmat tile's floor is the sequential
    /// placeholder.
    Unmodelled,
}

impl CoopmatUnit {
    /// The unit of a device whose architecture bucket is named `arch` (`DeviceFacts::arch`).
    pub(crate) fn of(arch: &str) -> Self {
        if arch == crate::tuning::arch_name(crate::caps::DeviceArch::AmdRdna3) {
            CoopmatUnit::Rdna3
        } else if arch == crate::tuning::arch_name(crate::caps::DeviceArch::AmdRdna4) {
            CoopmatUnit::Rdna4
        } else {
            CoopmatUnit::Unmodelled
        }
    }
}

/// The order of the kernel `stem`, from its shader, on a device with the coopmat unit `unit`;
/// `splits` is the split-K count the device takes for the case (`split_k_splits` for
/// `native_gemm_warp_f16_sk`, or [`KqFmaCase::splits`] for `native_gemm_kq_fma_*`), read only by
/// the split-K tiles. A stem with no entry panics, so a case for a new kernel cannot run with a
/// guessed class.
fn order_of(stem: &str, unit: CoopmatUnit, splits: usize) -> Order {
    let lane_tree = |lanes, vec, split2| Order::LaneTree { lanes, vec, split2 };
    // A fresh-accumulator twin is its plain tile with each k-tile accumulated from zero
    // (`gemm.coopmat_fresh_acc`): the plain tile's order, in runs of the tile's BK.
    let (stem, fresh) = match stem.strip_suffix(FRESH_ACC_SUFFIX) {
        Some(plain) => (plain, true),
        None => (stem, false),
    };
    let fresh_bk = fresh.then(|| fresh_acc_bk(stem));
    let coopmat = |splits| match unit {
        CoopmatUnit::Rdna3 => Order::CoopmatRdna3 { splits, fresh_bk },
        CoopmatUnit::Rdna4 => Order::CoopmatRdna4 { splits, fresh_bk },
        CoopmatUnit::Unmodelled => Order::Sequential,
    };
    match stem {
        "native_gemm_fma_f32" | "native_gemm_fma_f16" | "native_gemm_fma_bf16" => Order::Sequential,
        s if s.starts_with("native_gemm_kq_fma_") => Order::SequentialFma { splits },
        "gemm_proj" | "native_gemm_warp_bf16_n128" => coopmat(1),
        "native_gemm_warp_f16_sk" => coopmat(splits),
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

/// The suffix of a kernel's fresh-accumulator twin (`gemm.coopmat_fresh_acc`).
const FRESH_ACC_SUFFIX: &str = "_fa";

/// The K one fresh accumulator run covers in each coopmat tile that has a case: the tile's `BK`,
/// which [`the_fresh_accumulator_runs_are_the_built_kernels_bk`] reads back from the preprocessed
/// source of each twin.
const FRESH_ACC_BK: &[(&str, usize)] = &[
    ("gemm_proj", 32),
    ("native_gemm_warp_bf16_n128", 64),
    ("native_gemm_warp_f16_sk", SPLIT_K_TILE_BK),
];

/// The K of one fresh-accumulator run of the plain tile `stem`; a tile with no entry panics, so a
/// case for another twin cannot run with a guessed run length.
fn fresh_acc_bk(stem: &str) -> usize {
    FRESH_ACC_BK
        .iter()
        .find(|(s, _)| *s == stem)
        .unwrap_or_else(|| {
            panic!("no fresh-accumulator run length for `{stem}`: read its BK and add it")
        })
        .1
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
        Order::SequentialFma { .. } | Order::CoopmatRdna3 { .. } | Order::CoopmatRdna4 { .. } => {
            panic!("this accumulate reads the operands, not the products: use dot_in_order")
        }
    }
}

/// The f32 dot product of `x` and `w` in `order`: the products rounded to f32 and summed by
/// [`sum_in_order`], or the coopmat unit's accumulate over the operands.
fn dot_in_order(order: Order, x: &[f32], w: &[f32]) -> f32 {
    match order {
        Order::SequentialFma { splits } => {
            assert_eq!(x.len(), w.len());
            assert!(splits >= 1, "a dot product has at least one K range");
            assert!(
                x.len().is_multiple_of(splits),
                "K ({}) must divide evenly across {splits} slices",
                x.len()
            );
            let chunk = x.len() / splits;
            x.chunks(chunk)
                .zip(w.chunks(chunk))
                .fold(0.0f32, |total, (xs, ws)| {
                    let partial = xs
                        .iter()
                        .zip(ws)
                        .fold(0.0f32, |acc, (&a, &b)| a.mul_add(b, acc));
                    total + partial
                })
        }
        Order::CoopmatRdna3 { splits, fresh_bk } => match fresh_bk {
            None => coopmat_rdna3_dot(x, w, splits),
            Some(bk) => coopmat_fresh_acc_dot(coopmat_rdna3_dot, x, w, splits, bk),
        },
        Order::CoopmatRdna4 { splits, fresh_bk } => match fresh_bk {
            None => coopmat_rdna4_dot(x, w, splits),
            Some(bk) => coopmat_fresh_acc_dot(coopmat_rdna4_dot, x, w, splits, bk),
        },
        other => {
            let terms: Vec<f32> = x.iter().zip(w).map(|(a, b)| a * b).collect();
            sum_in_order(other, &terms)
        }
    }
}

/// How far above a product's operand-exponent sum ([`coopmat_exponent`]) RDNA3's WMMA puts the
/// alignment exponent `E`, and RDNA4's puts a pair's: a product of two mantissas in `[1, 2)` is
/// under 4, so `E` is at or above every product's leading bit.
const COOPMAT_PRODUCT_HEADROOM: i32 = 2;

/// The bits a WMMA unit keeps below its alignment exponent `E` (RDNA4's, a pair's or a group's):
/// every addend is cut to a multiple of `2^(E - COOPMAT_ALIGN_BITS)`, the same on RDNA3 and RDNA4
/// as fitted.
const COOPMAT_ALIGN_BITS: i32 = 26;

/// The K the split-K tile stages at a time, to which each split's K range is rounded up: the `BK`
/// of `native_gemm_warp_f16_sk` as built, which
/// [`the_split_k_tile_bk_is_the_built_kernels`] reads back from its preprocessed source.
const SPLIT_K_TILE_BK: usize = 64;

/// The exponent of a normal f32 `v`, `floor(log2 |v|)`.
fn exponent_of(v: f32) -> i32 {
    assert!(v.is_normal(), "{v} has no normal exponent");
    ((v.to_bits() >> 23) & 0xff) as i32 - 127
}

/// The exponent RDNA3's and RDNA4's WMMA read off a nonzero f16 operand: its own, with a subnormal
/// taken at f16's least normal exponent.
fn coopmat_exponent(v: f16) -> i32 {
    exponent_of(v.to_f32().abs().max(f16::MIN_POSITIVE.to_f32()))
}

/// The alignment exponent of a pair of products of operand pairs `(x, w)`: the largest of the
/// nonzero products' operand-exponent sums ([`coopmat_exponent`]) plus
/// [`COOPMAT_PRODUCT_HEADROOM`], or `None` where both products are zero. RDNA3's `E` is this over
/// its step's pair; RDNA4's `Ep` is this over each pair of a group.
fn coopmat_alignment_exponent(pair: [(f16, f16); 2]) -> Option<i32> {
    pair.iter()
        .filter(|&&(x, w)| x.to_f32() * w.to_f32() != 0.0)
        .map(|&(x, w)| coopmat_exponent(x) + coopmat_exponent(w) + COOPMAT_PRODUCT_HEADROOM)
        .max()
}

/// One step of RDNA3's WMMA accumulate: the accumulator `acc` and the products of the operand
/// pairs `(x, w)` at K = 2i and 2i + 1. The rule as fitted (docs/testing/gpu-tolerance.md, "The
/// RDNA3 cooperative-matrix accumulate", has what it was fitted on, `B-XTX-COOPMAT-ACCUM-NOISE` in
/// docs/backlog.md what it was not):
///
/// - `E` is the largest of each nonzero product's operand-exponent sum plus
///   [`COOPMAT_PRODUCT_HEADROOM`] and, when `acc` is not zero, `acc`'s own exponent; the quantum is
///   `Q = 2^(E - COOPMAT_ALIGN_BITS)`, and `m(v)` is `|v|` truncated to a multiple of `Q`.
/// - A product enters as `m(p)` when positive and `-(m(p) + Q)` when negative; a zero product
///   whose operands' signs differ (a negative zero) enters as `-Q`.
/// - The accumulator enters as `m(acc)` when positive and `-m(acc) + 2Q` when negative.
/// - The exact sum of those terms is rounded to f32, to nearest even. Where both products are
///   zero the accumulator is unchanged.
///
/// The zero-product parts are the least determined. Zero products were in the fitted inputs (a
/// `+0` operand times either sign), but no `-0` operand was, so its sign is inferred. Whether a
/// zero product's operand-exponent sum (a zero read at -14) counts toward `E` is unknown too: it
/// would only show for a zero beside a large partner with a small accumulator, and no input
/// measured so far is known to separate the two (in [`exact_inputs`] such a zero gives
/// `-14 + 12 + 2 = 0`, under the `E` of 2 every nonzero product sets, and the harness's zero
/// blocks come after the accumulator is already large). A pair of zero products that re-rounded
/// the accumulator at its own exponent would land on the same value (a positive one truncates
/// nothing; a negative one moves `2Q`, a quarter of its ulp), so "unchanged" is one of the rules
/// the measurement cannot tell apart, not a measured fact.
///
/// Every term is a multiple of `Q` under `2^(E + 1) + 2Q`, so their sum has under 30 significant
/// bits and is exact in f64; the one rounding is the cast to f32.
fn coopmat_rdna3_step(acc: f32, pair: [(f16, f16); 2]) -> f32 {
    let products = pair.map(|(x, w)| x.to_f32() * w.to_f32());
    let Some(mut e) = coopmat_alignment_exponent(pair) else {
        return acc;
    };
    if acc != 0.0 {
        e = e.max(exponent_of(acc));
    }
    let q = 2f64.powi(e - COOPMAT_ALIGN_BITS);
    let m = |v: f32| (f64::from(v).abs() / q).trunc() * q;
    let mut sum = 0.0f64;
    for p in products {
        sum += if p > 0.0 {
            m(p)
        } else if p < 0.0 {
            -(m(p) + q)
        } else if p.is_sign_negative() {
            -q
        } else {
            0.0
        };
    }
    if acc > 0.0 {
        sum += m(acc);
    } else if acc < 0.0 {
        sum += -m(acc) + 2.0 * q;
    }
    sum as f32
}

/// RDNA3's WMMA dot product of `x` and `w` (equal lengths, a multiple of `SPLIT_K_TILE_BK` when
/// `splits > 1`), the floor of a coopmat tile on that unit. The operands are rounded to f16 first,
/// as the unit reads them (a bf16 weight is converted to f16 before it). K is cut as the split-K
/// tile cuts it ([`coopmat_split_k_sum`]); each range runs [`coopmat_rdna3_step`] over its pairs
/// from a zero accumulator. `splits = 1` is a tile without split-K.
fn coopmat_rdna3_dot(x: &[f32], w: &[f32], splits: usize) -> f32 {
    assert!(
        x.len().is_multiple_of(2),
        "the unit takes K in pairs; got {}",
        x.len()
    );
    coopmat_split_k_sum(x, w, splits, |x, w| {
        let (xp, wp) = (x.as_chunks::<2>().0, w.as_chunks::<2>().0);
        xp.iter().zip(wp).fold(0.0f32, |acc, (x, w)| {
            let pair = [0, 1].map(|i| (f16::from_f32(x[i]), f16::from_f32(w[i])));
            coopmat_rdna3_step(acc, pair)
        })
    })
}

/// The K of one group of RDNA4's WMMA step, the products it aligns and sums at once.
const COOPMAT_RDNA4_GROUP_K: usize = 4;

/// The order RDNA4's WMMA takes a step's four groups in, as K offsets (in units of
/// [`COOPMAT_RDNA4_GROUP_K`]) from the step's start, not K order.
const COOPMAT_RDNA4_GROUP_ORDER: [usize; 4] = [0, 2, 1, 3];

/// The K a RDNA4 WMMA step takes: each of its groups, once.
const COOPMAT_RDNA4_STEP_K: usize = COOPMAT_RDNA4_GROUP_ORDER.len() * COOPMAT_RDNA4_GROUP_K;

// A split-K range is a whole number of steps, so `as_chunks` in `coopmat_rdna4_dot` drops nothing.
const _: () = assert!(SPLIT_K_TILE_BK.is_multiple_of(COOPMAT_RDNA4_STEP_K));

/// `v` floored toward negative infinity to a multiple of `q`, a power of two: two's complement
/// truncation, so a negative value that is not a multiple moves down. `v / q` and the product back
/// are exact scalings by a power of two.
fn floor_to_multiple(v: f64, q: f64) -> f64 {
    (v / q).floor() * q
}

/// One group of RDNA4's WMMA accumulate: the accumulator `acc` and the products of four operand
/// pairs `(x, w)` at consecutive K. The rule as fitted (docs/testing/gpu-tolerance.md, "The RDNA4
/// cooperative-matrix accumulate", has what it was fitted on; `B-RDNA4-COOPMAT-ACCUM` what it was
/// not), with `h` = [`COOPMAT_PRODUCT_HEADROOM`] and `A` = [`COOPMAT_ALIGN_BITS`]:
///
/// - The group is two pairs, K and K + 1, K + 2 and K + 3. A pair's `Ep` is the largest of its
///   nonzero products' operand-exponent sums ([`coopmat_exponent`]) plus `h`; its sum is the exact
///   sum of its products, each floored toward negative infinity to a multiple of `2^(Ep - A)`
///   (a pair with no nonzero product takes no part).
/// - `E` is the largest `Ep` and, when `acc` is not zero, `acc`'s own exponent. With
///   `Q = 2^(E - A)`, the two pair sums and `acc` are each floored to a multiple of `Q`, and the
///   exact sum of those three is rounded once to f32, to nearest even.
/// - Where no product is nonzero the accumulator is unchanged.
///
/// Unlike [`coopmat_rdna3_step`] there is no offset on negative addends: every cut is a plain
/// floor, so the error is one-signed (down). Every pair product is under `2^Ep`, so a pair sum is
/// under `2^(Ep + 1)` in magnitude and a multiple of `2^(Ep - A)`; the three terms of the second
/// level are multiples of `Q` under `2^(E + 1)` each. Their sum has under 30 significant bits, so
/// it is exact in f64; the one rounding is the cast to f32.
fn coopmat_rdna4_group(acc: f32, group: [(f16, f16); COOPMAT_RDNA4_GROUP_K]) -> f32 {
    let pair_sums = [[group[0], group[1]], [group[2], group[3]]].map(|pair| {
        let products = pair.map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()));
        let ep = coopmat_alignment_exponent(pair)?;
        let q = 2f64.powi(ep - COOPMAT_ALIGN_BITS);
        Some((
            ep,
            products
                .map(|p| floor_to_multiple(p, q))
                .iter()
                .sum::<f64>(),
        ))
    });
    let Some(mut e) = pair_sums.iter().flatten().map(|&(ep, _)| ep).max() else {
        return acc;
    };
    if acc != 0.0 {
        e = e.max(exponent_of(acc));
    }
    let q = 2f64.powi(e - COOPMAT_ALIGN_BITS);
    let sums: f64 = pair_sums
        .iter()
        .flatten()
        .map(|&(_, sum)| floor_to_multiple(sum, q))
        .sum();
    (sums + floor_to_multiple(f64::from(acc), q)) as f32
}

/// One WMMA step of RDNA4's accumulate: the accumulator `acc` and the products of
/// [`COOPMAT_RDNA4_STEP_K`] operand pairs `(x, w)` at consecutive K, taken as four groups of
/// [`coopmat_rdna4_group`] in [`COOPMAT_RDNA4_GROUP_ORDER`], each from the accumulator the last
/// left.
fn coopmat_rdna4_step(acc: f32, step: [(f16, f16); COOPMAT_RDNA4_STEP_K]) -> f32 {
    COOPMAT_RDNA4_GROUP_ORDER.iter().fold(acc, |acc, &g| {
        let at = g * COOPMAT_RDNA4_GROUP_K;
        coopmat_rdna4_group(acc, [0, 1, 2, 3].map(|i| step[at + i]))
    })
}

/// RDNA4's WMMA dot product of `x` and `w`, as [`coopmat_rdna3_dot`] is RDNA3's (the operands
/// rounded to f16, K cut as the split-K tile cuts it, partials added in f32 first to last), with
/// each range running [`coopmat_rdna4_step`] over its K steps. K is a multiple of
/// [`COOPMAT_RDNA4_STEP_K`].
fn coopmat_rdna4_dot(x: &[f32], w: &[f32], splits: usize) -> f32 {
    assert!(
        x.len().is_multiple_of(COOPMAT_RDNA4_STEP_K),
        "the unit takes K in steps of {COOPMAT_RDNA4_STEP_K}; got {}",
        x.len()
    );
    coopmat_split_k_sum(x, w, splits, |x, w| {
        let ((xs, rest), (ws, _)) = (
            x.as_chunks::<COOPMAT_RDNA4_STEP_K>(),
            w.as_chunks::<COOPMAT_RDNA4_STEP_K>(),
        );
        assert!(
            rest.is_empty(),
            "a K range of {} is not whole steps",
            x.len()
        );
        xs.iter().zip(ws).fold(0.0f32, |acc, (x, w)| {
            let step = std::array::from_fn(|i| (f16::from_f32(x[i]), f16::from_f32(w[i])));
            coopmat_rdna4_step(acc, step)
        })
    })
}

/// A coopmat unit's dot product of `x` and `w` (equal lengths, a multiple of `SPLIT_K_TILE_BK` when
/// `splits > 1`) cut into `splits` K ranges as the split-K tile cuts them (`kchunk` in
/// `native_gemm_warp.comp`, each rounded up to `SPLIT_K_TILE_BK`): `partial` is the unit's
/// accumulate of one range from a zero accumulator, and the partials are added in f32 first to
/// last, as `splitk_reduce.comp` adds its planes.
fn coopmat_split_k_sum(
    x: &[f32],
    w: &[f32],
    splits: usize,
    partial: impl Fn(&[f32], &[f32]) -> f32,
) -> f32 {
    assert_eq!(x.len(), w.len());
    assert!(splits >= 1, "a dot product has at least one K range");
    assert!(
        splits == 1 || x.len().is_multiple_of(SPLIT_K_TILE_BK),
        "the split-K tile takes K in multiples of {SPLIT_K_TILE_BK}; got {}",
        x.len()
    );
    let chunk = (x.len() / splits).div_ceil(SPLIT_K_TILE_BK) * SPLIT_K_TILE_BK;
    x.chunks(chunk)
        .zip(w.chunks(chunk))
        .fold(0.0f32, |total, (x, w)| total + partial(x, w))
}

/// The dot product of a fresh-accumulator coopmat tile (`gemm.coopmat_fresh_acc`): each of the
/// `splits` K ranges, cut as [`coopmat_split_k_sum`] cuts them, is accumulated in runs of `bk` K
/// (the tile's `BK`), every run from a zero accumulator by the unit's own accumulate (`unit_dot`:
/// [`coopmat_rdna3_dot`] or [`coopmat_rdna4_dot`], one range), and the runs' results are added into
/// the range's running sum in f32, to nearest even, first to last (`acc = acc + t` after each
/// tile). The unit's bias therefore grows over `bk` K at a time, not over the range.
fn coopmat_fresh_acc_dot(
    unit_dot: fn(&[f32], &[f32], usize) -> f32,
    x: &[f32],
    w: &[f32],
    splits: usize,
    bk: usize,
) -> f32 {
    coopmat_split_k_sum(x, w, splits, |x, w| {
        assert!(
            x.len().is_multiple_of(bk),
            "a K range of {} is not whole runs of {bk}",
            x.len()
        );
        x.chunks(bk)
            .zip(w.chunks(bk))
            .fold(0.0f32, |acc, (x, w)| acc + unit_dot(x, w, 1))
    })
}

/// The case's noise floor for an `n`-column output: the RMS ratio, against `want` and `mag`, of a
/// host f32 sum in `order` over the operands `prec` rounds ([`dot_in_order`]: each product rounded
/// to f32 before it is added, the f32 FMA slice sum, or the coopmat unit's own accumulate). The
/// kernel's rounding is another draw from the same distribution, so the check allows it a multiple
/// of it ([`bound::RMS_MULTIPLE`]).
fn host_floor_n(
    order: Order,
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k, n): (usize, usize, usize),
    want: &[f64],
    mag: &[f64],
) -> Result<f64, String> {
    let (ra, rw) = operand_roundings(prec)?;
    let x: Vec<f32> = x.iter().map(|&v| emulate::round(ra, v)).collect();
    let w: Vec<f32> = w.iter().map(|&v| emulate::round(rw, v)).collect();
    let mut got = Vec::with_capacity(m * n);
    for r in 0..m {
        for o in 0..n {
            got.push(dot_in_order(
                order,
                &x[r * k..(r + 1) * k],
                &w[o * k..(o + 1) * k],
            ));
        }
    }
    Ok(bound::score(&got, want, mag, k, &|_| 0.0).rms_ratio)
}

/// [`host_floor_n`] for the default width [`N`].
fn host_floor(
    order: Order,
    prec: &Precision,
    x: &[f32],
    w: &[f32],
    (m, k): (usize, usize),
    want: &[f64],
    mag: &[f64],
) -> Result<f64, String> {
    host_floor_n(order, prec, x, w, (m, k, N), want, mag)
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
    /// The `(kernel, [gx, gy, gz])` grids dispatched during the run.
    grids: crate::recorder::TestGrids,
    /// Whether the device ran cooperative matrices for this run.
    coopmat: bool,
    /// Whether the device has an accelerated packed int8 dot.
    i8_dot: bool,
    /// Whether the run could dispatch the int8 cooperative-matrix K-quant GEMM: its tuning
    /// parameter on and the accumulator-layout probe recognising the device's layout.
    i8cm_kq: bool,
    /// The device's coopmat unit, as far as a floor models it.
    unit: CoopmatUnit,
    /// The split-K count the device takes for the case's shape (`split_k_splits`).
    splits: usize,
    /// `maxComputeSharedMemorySize` reported by the device.
    max_shared: u32,
    /// The device's name, architecture bucket and driver, for the report.
    device: String,
}

/// Run `case` once on `x` and the weight bytes, on a fresh backend with recording on, or `None`
/// where no device opens.
fn run(case: &Case, x: &[f32], w_bytes: &[u8]) -> Option<Run> {
    run_linear(
        &LinearRun {
            dtype: case.dtype,
            m: case.m,
            k: case.k,
            n: N,
            w_off: 0,
            no_coopmat: case.no_coopmat,
            tune: case.tune,
        },
        x,
        w_bytes,
    )
}

/// One `Op::Linear` for [`run_linear`]: `m` rows over the `n × k` weight of `dtype` that starts at
/// element `w_off` of its tensor, with cooperative matrices masked off where `no_coopmat` and the
/// tuning parameters `tune` pinned.
#[derive(Clone, Copy, Debug)]
struct LinearRun {
    dtype: DType,
    m: usize,
    k: usize,
    n: usize,
    w_off: usize,
    no_coopmat: bool,
    tune: &'static [(&'static str, &'static str)],
}

/// Run `op` once on `x` and the weight tensor's bytes (the `w_off` elements ahead of the weight
/// included), on a fresh backend with recording on, or `None` where no device opens. A weight with
/// no offset is the `[n, k]` tensor; one with an offset is a flat tensor of `w_off + n·k` elements,
/// as a slice of a larger weight is.
fn run_linear(op: &LinearRun, x: &[f32], w_bytes: &[u8]) -> Option<Run> {
    run_linear_with(op, false, x, w_bytes)
}

/// Build the backend config for [`run_linear_with`]: mask cooperative matrices and int8 dot as
/// requested, pin the plain float-coopmat route (`gemm.float_coopmat = true`, and
/// `gemm.coopmat_fresh_acc = false` when the test environment does not set it, matching
/// [`fresh_acc_of`]) before `op.tune` whenever `!op.no_coopmat` so device rows such as
/// `radv-rdna3-float-coopmat-off`, `radv-rdna4-float-coopmat-off`,
/// `amd-proprietary-rdna4-float-coopmat-off` and `radv-rdna4-coopmat-fresh-acc` do not route
/// coopmat cases away from their expected kernel, then apply `op.tune` so explicit case pins
/// (such as [`FRESH_ACC`]) override it.
fn linear_run_config(
    mut cfg: infr_core::config::Config,
    op: &LinearRun,
    no_i8_dot: bool,
) -> infr_core::config::Config {
    cfg.kernels.vulkan.coopmat &= !op.no_coopmat;
    cfg.kernels.vulkan.i8_dot &= !no_i8_dot;
    if !op.no_coopmat {
        cfg.kernels.vulkan.tune.pin("gemm.float_coopmat", "true");
        if cfg.kernels.vulkan.tune.value_for(FRESH_ACC_KEY).is_none() {
            cfg.kernels.vulkan.tune.pin(FRESH_ACC_KEY, "false");
        }
    }
    for (key, value) in op.tune {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    cfg
}

/// [`run_linear`] with an option to mask `i8_dot` off (`no_i8_dot`), forcing float mode on every
/// device.
fn run_linear_with(op: &LinearRun, no_i8_dot: bool, x: &[f32], w_bytes: &[u8]) -> Option<Run> {
    let cfg = linear_run_config(infr_testkit::env_config(), op, no_i8_dot);
    let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))?;
    be.record_precision();
    be.op_phase(Phase::Decode);
    let (m, k, n) = (op.m, op.k, op.n);
    let mut g = Graph::new();
    let xid = g.input(TensorDesc::new(vec![m, k], DType::F32));
    let w_shape = if op.w_off == 0 {
        vec![n, k]
    } else {
        vec![op.w_off + n * k]
    };
    let wid = g.weight(TensorDesc::new(w_shape, op.dtype));
    let dst = g.output(TensorDesc::new(vec![m, n], DType::F32));
    g.push(Op::Linear {
        x: xid,
        weight: wid,
        dst,
        m: m as u32,
        in_f: k as u32,
        out_f: n as u32,
        w_off: op.w_off as u32,
    });
    let (got, grids) = crate::recorder::capture_test_grids(|| {
        infr_testkit::run_graph(
            &be,
            &g,
            &[(xid, infr_testkit::f32_bytes(x)), (wid, w_bytes.to_vec())],
            dst,
            m * n,
        )
    });
    let report = be.precision();
    let phase = report.phase(Phase::Decode);
    assert!(phase.untagged.is_empty(), "untagged dispatches: {phase}");
    assert!(
        phase.inconsistent.is_empty(),
        "inconsistent dispatches: {phase}"
    );
    let facts = &be.tuning_report().device;
    Some(Run {
        got,
        tags: be.precision_log().tags(),
        grids,
        coopmat: be.caps().f16_coopmat(),
        i8_dot: be.caps().i8_dot,
        i8cm_kq: be.i8cm_kq_ready(),
        unit: CoopmatUnit::of(facts.arch),
        splits: be.split_k_splits(m, k, n),
        max_shared: be.caps().max_shared_memory_bytes,
        device: format!(
            "{} ({}, {})",
            facts.name,
            facts.arch,
            facts.driver.as_deref().unwrap_or("no driver id")
        ),
    })
}

/// A run's output against the reference its tag's descriptor defines: the dispatch, the bound and
/// the RMS against the case's floor, unjudged, with the order the floor was taken in. `got` is the
/// output to score, which a planted fault replaces.
fn score_run(
    case: &Case,
    run: &Run,
    got: &[f32],
    inp: &Inputs,
    expect: &str,
) -> Result<(Score, Order), String> {
    let (prec, row) = check_dispatch(&run.tags, expect)?;
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (case.m, case.k))?;
    let order = order_of(expect, run.unit, run.splits);
    let floor = host_floor(order, &prec, &inp.x, &inp.w, (case.m, case.k), &want, &mag)?;
    let score = bound::score(got, &want, &mag, case.k, &|v| slack(row, v)).with_floor(floor);
    Ok((score, order))
}

/// [`score_run`], and its verdict.
fn judge(case: &Case, run: &Run, got: &[f32], inp: &Inputs, expect: &str) -> Result<Score, String> {
    let (score, _) = score_run(case, run, got, inp, expect)?;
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
            Ok((score, order)) => {
                let verdict = score.verdict();
                // A coopmat tile whose unit has no model is held to the sequential placeholder,
                // which says nothing of that unit: the line says so rather than pass quietly.
                let floor = match (id, r.unit) {
                    ("float_gemm_coopmat", CoopmatUnit::Unmodelled) => {
                        "Sequential placeholder, this coopmat unit is unmodelled".to_string()
                    }
                    _ => format!("{order:?}"),
                };
                say!(
                    "{id} {:<28} {expect:<28} {} {score}; floor order {floor}",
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

// ─── fp32 K-quant prefill GEMM (`native_gemm_kq_fma` + `splitk_reduce`) ───────────────────────

/// One fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`) case: `dtype` in {Q4_0, Q4K, Q6K},
/// tile width `bn` in {64, 128}, `m` activation rows, `k` inner dimension, `n` output columns,
/// `w_off` element base (0 or 256, exercising Q6_K's 2-mod-4 byte alignment), and `splits` k
/// slices (1 for the direct tile, > 1 for split-K summed by `splitk_reduce`).
#[derive(Clone, Copy, Debug)]
struct KqFmaCase {
    dtype: DType,
    bn: usize,
    m: usize,
    k: usize,
    n: usize,
    w_off: usize,
    splits: usize,
}

impl KqFmaCase {
    fn stem(&self) -> &'static str {
        match (self.dtype, self.bn) {
            (DType::Q4_0, 64) => "native_gemm_kq_fma_q4_0_t64",
            (DType::Q4_0, 128) => "native_gemm_kq_fma_q4_0_t128",
            (DType::Q4K, 64) => "native_gemm_kq_fma_q4k_t64",
            (DType::Q4K, 128) => "native_gemm_kq_fma_q4k_t128",
            (DType::Q6K, 64) => "native_gemm_kq_fma_q6k_t64",
            (DType::Q6K, 128) => "native_gemm_kq_fma_q6k_t128",
            (dt, bn) => panic!("no native_gemm_kq_fma build for ({dt:?}, t{bn})"),
        }
    }

    /// Tuning parameters that force the adapter onto this exact tile width and split-K mode on
    /// every device regardless of compute-unit count: `wide_fill_per_cu = 64` keeps `n = 128` on
    /// `t64` (`m.div_ceil(128) <= 2 < cu * 64`); `0` takes `t128`; `split_k_per_cu = 64` fills
    /// `splits` up to the kernel's power-of-two cap (`KQ_FMA_MAX_SPLITS = 8`, bounded by the
    /// largest power of two dividing `k / 256`).
    fn tune(&self) -> &'static [(&'static str, &'static str)] {
        const DIRECT_T64: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "false"),
            ("gemm_kq_fma.wide_fill_per_cu", "64"),
        ];
        const DIRECT_T128: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "false"),
            ("gemm_kq_fma.wide_fill_per_cu", "0"),
        ];
        const SPLIT_T64: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "true"),
            ("gemm_kq_fma.wide_fill_per_cu", "64"),
            ("gemm_kq_fma.split_k_per_cu", "64"),
        ];
        const SPLIT_T128: &[(&str, &str)] = &[
            ("gemm.kq_fma", "true"),
            ("gemm.kq_fma_split_k", "true"),
            ("gemm_kq_fma.wide_fill_per_cu", "0"),
            ("gemm_kq_fma.split_k_per_cu", "64"),
        ];
        match (self.bn, self.splits > 1) {
            (64, false) => DIRECT_T64,
            (128, false) => DIRECT_T128,
            (64, true) => SPLIT_T64,
            (128, true) => SPLIT_T128,
            (bn, _) => panic!("unexpected bn {bn}"),
        }
    }

    fn label(&self) -> String {
        format!(
            "{:?} t{} m={} k={} n={} s={}{}",
            self.dtype,
            self.bn,
            self.m,
            self.k,
            self.n,
            self.splits,
            if self.w_off > 0 { " off" } else { "" }
        )
    }
}

/// Every case of the `kq_fma_gemm` family: all three quantized formats across both tile widths,
/// direct (short, ragged `m > BM` with non-zero `w_off`, `LONG_K`, and gemma-3's `k = 6912`
/// odd-superblock `ffn_down` across two `t128` column tiles) and split-K (`2`, `4`, and `8`
/// slices summed by `splitk_reduce`).
fn kq_fma_cases() -> Vec<KqFmaCase> {
    let mut out = Vec::new();
    let shapes = [
        (64, 64, 512, N, 0, 1),
        (128, 130, 512, N, 256, 1),
        (128, 64, LONG_K, N, 0, 1),
        // gemma-3-1b's ffn_down k (27 superblocks, unsplittable) across 2 t128 column tiles.
        (128, 20, 6912, 256, 0, 1),
        // k = 1536 = 6 * 256: divisible by 2 * 256 and not 4 * 256 -> splits = 2 on every GPU.
        (128, 64, 1536, N, 0, 2),
        (64, 64, 1024, N, 0, 4),
        (128, 64, LONG_K, N, 0, 8),
        // A 12-token prompt, a partial 64-row tile: `gemm.kq_fma` takes these rows off the
        // int8 multi-row GEMV and the `mmq` tile.
        (64, 12, 512, N, 0, 1),
        (128, 12, 1536, N, 0, 2),
    ];
    for dtype in [DType::Q4_0, DType::Q4K, DType::Q6K] {
        for (bn, m, k, n, w_off, splits) in shapes {
            out.push(KqFmaCase {
                dtype,
                bn,
                m,
                k,
                n,
                w_off,
                splits,
            });
        }
    }
    out
}

/// Seeded activations (same multi-decade distribution, zero block and outlier as [`inputs`]) and
/// quantized weights (dequantized with `infr_gguf::dequant::dequant_block` for the host reference)
/// for one [`KqFmaCase`].
fn kq_fma_inputs(case: &KqFmaCase) -> Inputs {
    let seed = 0x5eed_c0de_u64
        ^ (case.m * 131 + case.k * 7 + case.n * 3 + case.bn + case.splits) as u64
        ^ ((case.dtype as u64) << 32);
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f32> = (0..case.m * case.k)
        .map(|_| rng.value(false, X_DECADES))
        .collect();
    let zero_row = case.m.min(2) - 1;
    x[zero_row * case.k + 32..zero_row * case.k + 64].fill(0.0);
    x[7] = 4096.0;
    let prefix = if case.w_off > 0 {
        int8::weight_bytes(case.dtype, case.w_off, seed as u32 ^ 0xbad0)
    } else {
        Vec::new()
    };
    let rows = int8::weight_bytes(case.dtype, case.n * case.k, seed as u32 ^ 0x5eed);
    let w = infr_gguf::dequant::dequant_block(case.dtype, &rows)
        .expect("valid synthetic weight blocks");
    let w_bytes = int8::tensor_bytes(&prefix, &rows);
    Inputs { x, w, w_bytes }
}

/// Score one `KqFmaCase` run: verify the exact dispatched stem, exact GEMM grid width
/// (`tiles * splits`), `splitk_reduce` presence matching `splits > 1`, and the f64 bound +
/// [`Order::SequentialFma`] host floor.
fn score_kq_fma_run(case: &KqFmaCase, r: &Run, inp: &Inputs) -> Result<(Score, Order), String> {
    let expect = case.stem();
    let (prec, row) = check_dispatch(&r.tags, expect)?;
    let want_gx = crate::recorder::kq_fma_grid_x(case.m, case.n, case.bn, case.splits, u32::MAX)
        .expect("KqFmaCase grid fits in u32");
    let gemm_grids: Vec<[u32; 3]> = r
        .grids
        .iter()
        .filter(|(k, _)| *k == expect)
        .map(|(_, g)| *g)
        .collect();
    if gemm_grids != [[want_gx, 1, 1]] {
        return Err(format!(
            "`{expect}` dispatched grids {gemm_grids:?}, expected [[{want_gx}, 1, 1]] (bn={} splits={})",
            case.bn, case.splits
        ));
    }
    let has_reduce_tag = r.tags.iter().any(|t| t.kernel == "splitk_reduce");
    let has_reduce_grid = r.grids.iter().any(|(k, _)| *k == "splitk_reduce");
    let want_reduce = case.splits > 1;
    if has_reduce_tag != want_reduce || has_reduce_grid != want_reduce {
        return Err(format!(
            "splitk_reduce tag={has_reduce_tag} grid={has_reduce_grid}, expected {want_reduce} (splits={})",
            case.splits
        ));
    }
    let (want, mag) = reference_n(&prec, &inp.x, &inp.w, (case.m, case.k, case.n))?;
    let order = order_of(expect, r.unit, case.splits);
    let floor = host_floor_n(
        order,
        &prec,
        &inp.x,
        &inp.w,
        (case.m, case.k, case.n),
        &want,
        &mag,
    )?;
    let score = bound::score(&r.got, &want, &mag, case.k, &|v| slack(row, v)).with_floor(floor);
    Ok((score, order))
}

/// Plan 23 S5d per-kernel precision check for `native_gemm_kq_fma` (and `splitk_reduce` on the
/// split-K cases): plain f32 FMA accumulation over Q4_0, Q4_K and Q6_K weights, held to its exact
/// f64 reference and its [`Order::SequentialFma`] host f32 FMA floor on every GPU.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_gemm_matches_its_emulation() {
    const ID: &str = "kq_fma_gemm";
    let Some(probe) = run(
        &Case::new(DType::F32, 1, 512),
        &infr_testkit::gen_f32(512, 1),
        &infr_testkit::f32_bytes(&infr_testkit::gen_f32(N * 512, 2)),
    ) else {
        say!("SKIPPED {ID}: no Vulkan device");
        return;
    };
    let mut ran = 0;
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    for case in kq_fma_cases() {
        let need_shared = crate::gemm::native_gemm_kq_fma_shared_bytes(case.bn);
        if need_shared > probe.max_shared {
            say!(
                "SKIPPED {ID} {}: needs {need_shared} B shared, device has {} B",
                case.label(),
                probe.max_shared
            );
            continue;
        }
        let expect = case.stem();
        match family_of(expect) {
            Ok(f) if f == ID => {}
            Ok(other) => {
                failures.push(format!("{}: `{expect}` names `{other}`", case.label()));
                continue;
            }
            Err(why) => {
                failures.push(format!("{}: {why}", case.label()));
                continue;
            }
        }
        let inp = kq_fma_inputs(&case);
        let op = LinearRun {
            dtype: case.dtype,
            m: case.m,
            k: case.k,
            n: case.n,
            w_off: case.w_off,
            no_coopmat: true,
            tune: case.tune(),
        };
        let Some(r) = run_linear_with(&op, true, &inp.x, &inp.w_bytes) else {
            panic!(
                "{ID}: no device opened for `{}` after {ran} cases ran",
                case.label()
            );
        };
        ran += 1;
        match score_kq_fma_run(&case, &r, &inp) {
            Ok((score, order)) => {
                let verdict = score.verdict();
                say!(
                    "{ID} {:<36} {expect:<30} {} {score}; floor order {order:?}",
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
            "SKIPPED {ID} on {}: device shared memory ({} B) cannot hold any tile",
            probe.device,
            probe.max_shared
        );
        return;
    }
    say!(
        "RAN {ID} on {}: {ran} cases, worst ratio to the bound {worst:.4}, worst RMS over its floor {worst_rms:.3}",
        probe.device
    );
    assert!(failures.is_empty(), "{ID}:\n{}", failures.join("\n"));
}

/// Planted fault for `kq_fma_gemm` + `splitk_reduce`: zeroing one K slice's activations models a
/// split-K reduce dropping a plane (or the GEMM dropping a K range) without editing a shader. The
/// unmodified split-K Q4_K kernel's output exceeds the bound against the original activations, and
/// passes against the activations it actually ran on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_kq_fma_k_slice_exceeds_the_bound() {
    let case = KqFmaCase {
        dtype: DType::Q4K,
        bn: 64,
        m: 64,
        k: 1024,
        n: N,
        w_off: 0,
        splits: 4,
    };
    let inp = kq_fma_inputs(&case);
    let mut dropped = inp.x.clone();
    for row in dropped.chunks_mut(case.k) {
        row[case.k / 4..case.k / 2].fill(0.0);
    }
    let op = LinearRun {
        dtype: case.dtype,
        m: case.m,
        k: case.k,
        n: case.n,
        w_off: case.w_off,
        no_coopmat: true,
        tune: case.tune(),
    };
    let Some(r) = run_linear_with(&op, true, &dropped, &inp.w_bytes) else {
        say!("SKIPPED the planted dropped kq_fma K slice: no Vulkan device");
        return;
    };
    let (bad_score, _) = score_kq_fma_run(&case, &r, &inp)
        .expect("dispatch and grid checks succeed on the real split-K run");
    let err = bad_score
        .verdict()
        .expect_err("a dropped split-K slice must exceed the kq_fma_gemm bound");
    say!("planted dropped kq_fma K slice, caught: {err}");
    assert!(
        err.contains("its bound"),
        "caught by the bound itself: {err}"
    );
    assert!(bad_score.worst_ratio > 1.0, "{bad_score}");
    let clean = Inputs {
        x: dropped,
        w: inp.w,
        w_bytes: inp.w_bytes,
    };
    let (ok_score, _) = score_kq_fma_run(&case, &r, &clean).unwrap();
    ok_score
        .verdict()
        .expect("the same output is right for the activations it ran on");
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
    let mut rng = Lcg::new(0x0dd ^ (m * 131 + k) as u64 ^ dtype as u64);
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

/// How a host order model compares with one GPU run, bit for bit.
struct Disagreement {
    /// Outputs where the model and the GPU differ.
    differ: usize,
    /// Outputs where the model's sum is not the exact one, so the inputs made the order matter.
    rounded: usize,
    /// Outputs compared.
    n: usize,
    /// The device's name, architecture bucket and driver, as [`Run::device`] has them.
    device: String,
    /// The device's coopmat unit, as [`Run::unit`] has it.
    unit: CoopmatUnit,
}

/// Run `case` on [`exact_inputs`], check it dispatched `expect`, and compare its outputs with the
/// host sum in the order `model` gives for the run. `None` where no device opens;
/// `Some(Err(why))` where the case did not dispatch `expect` there.
fn order_disagreements(
    case: Case,
    expect: &str,
    model: &dyn Fn(&Run) -> Order,
) -> Option<Result<Disagreement, String>> {
    let inp = exact_inputs(case.dtype, case.m, case.k);
    let r = run(&case, &inp.x, &inp.w_bytes)?;
    if let Err(why) = check_dispatch(&r.tags, expect) {
        return Some(Err(why));
    }
    let model = model(&r);
    let k = case.k;
    let (mut differ, mut rounded) = (0, 0);
    for row in 0..case.m {
        for o in 0..N {
            let (x, w) = (&inp.x[row * k..(row + 1) * k], &inp.w[o * k..(o + 1) * k]);
            let exact: f64 = x.iter().zip(w).map(|(&a, &b)| f64::from(a * b)).sum();
            let host = dot_in_order(model, x, w);
            rounded += usize::from(f64::from(host) != exact);
            differ += usize::from(host.to_bits() != r.got[row * N + o].to_bits());
        }
    }
    Some(Ok(Disagreement {
        differ,
        rounded,
        n: case.m * N,
        device: r.device,
        unit: r.unit,
    }))
}

/// The K lengths an order class is measured at, where its kernel takes both.
const ORDER_KS: &[usize] = &[512, LONG_K];

/// One kernel per reduction order class, with the case that dispatches it on any device that has
/// it and the K lengths it is measured at (a coopmat stem's own: another K routes to another
/// tile): `(class, stem, case, ks)`.
fn order_classes() -> [(&'static str, &'static str, Case, &'static [usize]); 11] {
    [
        (
            "sequential",
            "native_gemm_fma_f32",
            Case::new(DType::F32, 64, 512).without_coopmat(),
            ORDER_KS,
        ),
        (
            "lane tree 64x1",
            "linear_f16",
            Case::new(DType::F16, 1, 512),
            ORDER_KS,
        ),
        (
            "lane tree 64x4",
            "linear_f32r_v4",
            Case::new(DType::F32, 1, 512),
            ORDER_KS,
        ),
        (
            "lane tree 64x4, split",
            "linear_f32_mo",
            Case::new(DType::F32, 1, 512).tuned(KQ_FMA),
            ORDER_KS,
        ),
        (
            "dot8",
            "native_bf16",
            Case::new(DType::Bf16, 1, 512),
            ORDER_KS,
        ),
        (
            "coopmat",
            "gemm_proj",
            Case::new(DType::F16, 64, 512),
            &[512],
        ),
        (
            "coopmat",
            "native_gemm_warp_bf16_n128",
            Case::new(DType::Bf16, 64, 512),
            ORDER_KS,
        ),
        (
            "coopmat, split-K",
            "native_gemm_warp_f16_sk",
            Case::new(DType::F16, 64, LONG_K),
            &[LONG_K],
        ),
        (
            "coopmat, fresh accumulators",
            "gemm_proj",
            Case::new(DType::F16, 64, 512).tuned(FRESH_ACC),
            &[512],
        ),
        (
            "coopmat, fresh accumulators",
            "native_gemm_warp_bf16_n128",
            Case::new(DType::Bf16, 64, 512).tuned(FRESH_ACC),
            ORDER_KS,
        ),
        (
            "coopmat, split-K, fresh accumulators",
            "native_gemm_warp_f16_sk",
            Case::new(DType::F16, 64, LONG_K).tuned(FRESH_ACC),
            &[LONG_K],
        ),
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
/// The coopmat classes run the device's own unit model where there is one ([`Order::CoopmatRdna3`],
/// [`Order::CoopmatRdna4`]) and RDNA3's on any unmodelled unit, so there they say whether that
/// model carries over; a device without cooperative matrices dispatches another kernel and prints
/// them as skipped.
///
/// It then measures the int8 kernels' classes ([`int8::measure_int8_orders`]: the GEMV's 16- and
/// 64-lane trees, the sequential `mmq` term, and the fma terms of the dp4a and int8 coopmat GEMMs)
/// the same way, on inputs whose every per-block term is exact in f32, so only how the kernel
/// accumulates the blocks can round. Last come the norms' and the softmax's row sums
/// ([`elementwise::measure_elementwise_orders`]), through copies that write each row's sum out,
/// then the S5h kernels' host floors bit for bit, in each candidate model of their order (the
/// MoE accumulates, [`moe::measure_moe_orders`]; the expert GEMMs,
/// [`moe_mmq::measure_mmq_orders`]; the EXL3 trellis GEMV and the Hadamard kernels,
/// [`exl3::measure_exl3_orders`]; the convolutions and DeltaNet,
/// [`recurrent::measure_recurrent_orders`]).
///
/// What it asserts: the inputs made most sums round (so a match says something), and every class
/// either ran or was printed as skipped with why.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_reduction_orders() {
    let classes = order_classes();
    let (mut ran, mut skipped) = (0, 0);
    for (class, plain, case, ks) in classes {
        // The twin of a coopmat GEMM where the case, or the environment, turns
        // `gemm.coopmat_fresh_acc` on.
        let expect = if case.fresh_acc() {
            fresh_acc_twin(plain)
        } else {
            plain
        };
        for &k in ks {
            let case = Case { k, ..case };
            // The unit only steers the coopmat stems; an unmodelled one is measured as RDNA3's.
            let model = |r: &Run| {
                let unit = match r.unit {
                    CoopmatUnit::Unmodelled => CoopmatUnit::Rdna3,
                    modelled => modelled,
                };
                order_of(expect, unit, r.splits)
            };
            match order_disagreements(case, expect, &model) {
                None => {
                    skipped += 1;
                    say!("SKIPPED order {class} (`{expect}` k={k}): no Vulkan device");
                }
                Some(Err(why)) => {
                    skipped += 1;
                    say!("SKIPPED order {class} (`{expect}` k={k}): {why}");
                }
                Some(Ok(Disagreement {
                    differ,
                    rounded,
                    n,
                    device,
                    ..
                })) => {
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
    let measured: usize = classes.iter().map(|c| c.3.len()).sum();
    assert_eq!(
        ran + skipped,
        measured,
        "every class ran or was listed as skipped"
    );
    int8::measure_int8_orders();
    attention::measure_attention_orders();
    elementwise::measure_elementwise_orders();
    moe::measure_moe_orders();
    moe_mmq::measure_mmq_orders();
    exl3::measure_exl3_orders();
    recurrent::measure_recurrent_orders();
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
    let Some(measured) = order_disagreements(Case::new(DType::F16, 1, 512), "linear_f16", &|_| {
        Order::Sequential
    }) else {
        say!("SKIPPED the wrong order model: no Vulkan device");
        return;
    };
    let Disagreement {
        differ, n, device, ..
    } = match measured {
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

/// The share of outputs, in percent, on which modelling `gemm_proj` as a plain f32 sum must
/// disagree with a GPU whose coopmat unit is `unit` (`None` for an unmodelled unit), on
/// [`exact_inputs`] at m = 64 and k = 512. Each is set under what that unit's rule measures against
/// a plain sum on the host (`plain_f32_and_the_coopmat_accumulates_disagree_on_most_exact_inputs`);
/// the measured shares of both are in docs/testing/gpu-tolerance.md, "The RDNA4 cooperative-matrix
/// accumulate" (RDNA3's unit is in "The RDNA3 cooperative-matrix accumulate" there).
fn min_coopmat_rne_disagreement_percent(unit: CoopmatUnit) -> Option<usize> {
    match unit {
        CoopmatUnit::Rdna3 => Some(90),
        CoopmatUnit::Rdna4 => Some(60),
        CoopmatUnit::Unmodelled => None,
    }
}

/// The planted round-to-nearest model: on a device whose coopmat unit is modelled (RDNA3's or
/// RDNA4's WMMA), `gemm_proj` modelled as a plain f32 sum (each product rounded, added in order to
/// nearest even) disagrees with the GPU on most outputs of [`exact_inputs`], where the unit's own
/// [`Order`] matches. It shows the floor's model is the unit's, not an f32 accumulate that happens
/// to land near it. Elsewhere it prints SKIPPED: another unit has no model to tell apart.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_round_to_nearest_model_disagrees_with_a_modelled_coopmat_unit() {
    let case = Case::new(DType::F16, 64, 512);
    let stem = expected_stem(&case, true);
    let Some(measured) = order_disagreements(case, stem, &|_| Order::Sequential) else {
        say!("SKIPPED the planted round-to-nearest model: no Vulkan device");
        return;
    };
    let d = match measured {
        Ok(d) => d,
        Err(why) => {
            say!("SKIPPED the planted round-to-nearest model: this device does not run `{stem}` ({why})");
            return;
        }
    };
    if d.unit == CoopmatUnit::Unmodelled {
        say!(
            "SKIPPED the planted round-to-nearest model on {}: its coopmat unit is unmodelled",
            d.device
        );
        return;
    }
    say!(
        "{stem} modelled as a plain f32 sum on {}: {} of {} outputs differ",
        d.device,
        d.differ,
        d.n
    );
    let min = min_coopmat_rne_disagreement_percent(d.unit).expect("a modelled unit");
    assert!(d.differ * 100 >= d.n * min, "{} of {}", d.differ, d.n);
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

/// The margin of [`a_planted_round_to_nearest_model_disagrees_with_a_modelled_coopmat_unit`], on
/// the host: a plain f32 sum and each modelled WMMA accumulate (RDNA3's, RDNA4's) of its inputs
/// differ bit for bit on most outputs, so a GPU that accumulates as the unit does disagrees with
/// the plain model on as many.
#[test]
fn plain_f32_and_the_coopmat_accumulates_disagree_on_most_exact_inputs() {
    let (m, k) = (64, 512);
    let inp = exact_inputs(DType::F16, m, k);
    for (name, unit, unit_order) in [
        (
            "RDNA3",
            CoopmatUnit::Rdna3,
            Order::CoopmatRdna3 {
                splits: 1,
                fresh_bk: None,
            },
        ),
        (
            "RDNA4",
            CoopmatUnit::Rdna4,
            Order::CoopmatRdna4 {
                splits: 1,
                fresh_bk: None,
            },
        ),
    ] {
        let mut differ = 0;
        for r in 0..m {
            for o in 0..N {
                let (x, w) = (&inp.x[r * k..(r + 1) * k], &inp.w[o * k..(o + 1) * k]);
                let plain = dot_in_order(Order::Sequential, x, w);
                let modelled = dot_in_order(unit_order, x, w);
                differ += usize::from(plain.to_bits() != modelled.to_bits());
            }
        }
        say!(
            "plain f32 and the {name} coopmat accumulate differ on {differ} of {} outputs",
            m * N
        );
        let min = min_coopmat_rne_disagreement_percent(unit).expect("a modelled unit");
        assert!(differ * 100 >= m * N * min, "{name}: {differ} of {}", m * N);
    }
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
        router_row: crate::precision_table::is_f32_router_kernel(kernel),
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
    for case in kq_fma_cases() {
        let stem = case.stem();
        let family = family_of(stem).unwrap_or_else(|why| panic!("{}: {why}", case.label()));
        assert_eq!(
            family,
            "kq_fma_gemm",
            "{}: `{stem}` names `{family}`",
            case.label()
        );
    }
    assert_eq!(
        family_of("splitk_reduce").unwrap(),
        "kq_fma_gemm",
        "splitk_reduce names kq_fma_gemm"
    );
    // Every case id a row names is one the harness runs, and each of the harness's has a row.
    let ids = || {
        CASE_IDS
            .iter()
            .chain(&int8::CASE_IDS)
            .chain(&attention::CASE_IDS)
            .chain(&elementwise::CASE_IDS)
            .chain(&moe::CASE_IDS)
            .chain(&moe_mmq::CASE_IDS)
            .chain(&exl3::CASE_IDS)
            .chain(&recurrent::CASE_IDS)
    };
    for row in TABLE {
        if let Some(id) = row.case {
            assert!(
                ids().any(|&known| known == id),
                "a row names the unknown case `{id}`"
            );
        }
    }
    for &id in ids() {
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
    for case in kq_fma_cases() {
        let stem = case.stem();
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&stem),
            "{}: `{stem}` is not a built stem",
            case.label()
        );
        let row = row_of(TABLE, stem).unwrap();
        assert_eq!(
            row.allowed,
            &[crate::precision::F32_LINEAR],
            "{}: `{stem}` must allow F32_LINEAR",
            case.label()
        );
    }
    assert!(
        crate::precision_table::BUILT_STEMS.contains(&"splitk_reduce"),
        "splitk_reduce is not a built stem"
    );
}

#[test]
fn the_dispatch_check_names_the_wrong_kernel_and_the_wrong_count() {
    let f32_weight = crate::precision::F32_WEIGHT_LINEAR;
    let f32_linear = crate::precision::F32_LINEAR;
    let ok = [
        tag("native_gemm_fma_f32", Some(f32_weight)),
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
        tag("native_gemm_fma_f32", Some(f32_weight)),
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
/// exact (small integers) and differ from one another where rounding shows. The coopmat
/// accumulates are held to the exact sum of non-negative integers only: RDNA3's puts a fixed offset
/// on each negative addend and RDNA4's floors them, so each sums signed ones inexactly by design,
/// and their operands are f16, so the hard case's `1e7` is out of their range. How they differ
/// from a plain f32 sum is
/// `plain_f32_and_the_coopmat_accumulates_disagree_on_most_exact_inputs`.
#[test]
fn every_expected_stem_has_a_reduction_order_and_the_orders_are_sums() {
    for coopmat in [false, true] {
        for case in cases(coopmat) {
            for unit in [
                CoopmatUnit::Rdna3,
                CoopmatUnit::Rdna4,
                CoopmatUnit::Unmodelled,
            ] {
                order_of(expected_stem(&case, coopmat), unit, 1);
            }
        }
    }
    for case in kq_fma_cases() {
        assert_eq!(
            order_of(case.stem(), CoopmatUnit::Unmodelled, case.splits),
            Order::SequentialFma {
                splits: case.splits
            }
        );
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
        let naturals: Vec<f32> = (0..k).map(|i| (i % 7) as f32).collect();
        let ones = vec![1.0f32; k];
        for splits in [1, 8] {
            for fresh_bk in [None, Some(16), Some(SPLIT_K_TILE_BK)] {
                for order in [
                    Order::CoopmatRdna3 { splits, fresh_bk },
                    Order::CoopmatRdna4 { splits, fresh_bk },
                ] {
                    assert_eq!(
                        dot_in_order(order, &naturals, &ones),
                        naturals.iter().sum::<f32>(),
                        "{order:?} k={k}"
                    );
                }
            }
            let fma_order = Order::SequentialFma { splits };
            assert_eq!(
                dot_in_order(fma_order, &ints, &ones),
                exact,
                "{fma_order:?} k={k}"
            );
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

/// RDNA3's WMMA accumulate on hand-worked pairs, each value derived from the rule in
/// [`coopmat_rdna3_step`]'s doc. With `p0 = ±1` (exponent sum 0) and `p1 = ±1.5·2^-24` (sum
/// -24), `E = 2` and `Q = 2^-24`, so `m(p1) = 2^-24`: a positive pair truncates `p1`, and each
/// negative product lands one more `Q` down. Each case also says whether a plain f32 sum of the
/// same products (in order, to nearest even) lands elsewhere, so the cases show which parts of the
/// rule tell the unit from an f32 accumulate.
#[test]
fn the_rdna3_coopmat_accumulate_follows_its_rule_on_hand_worked_pairs() {
    let u = 2f32.powi(-24);
    let check = |x: &[f32], w: &[f32], want: f32, plain_differs: bool| {
        let got = coopmat_rdna3_dot(x, w, 1);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{x:?} · {w:?}: {got} != {want}"
        );
        let plain = dot_in_order(Order::Sequential, x, w);
        assert_eq!(
            plain.to_bits() != want.to_bits(),
            plain_differs,
            "{x:?} · {w:?}: the plain f32 sum is {plain}, the unit's {want}"
        );
    };
    let p1 = (2f32.powi(-12), 1.5 * 2f32.powi(-12));
    // (+, +): 1 + m(p1) = 1 + 2^-24, a tie that rounds to even, 1. (f32: 1 + 2^-23.)
    check(&[1.0, p1.0], &[1.0, p1.1], 1.0, true);
    // (+, -): 1 - (m(p1) + Q) = 1 - 2^-23, exact.
    check(&[1.0, p1.0], &[1.0, -p1.1], 1.0 - 2.0 * u, false);
    // (-, +): -(1 + Q) + m(p1) = -1, exact. (f32: -(1 - 2^-23).)
    check(&[1.0, p1.0], &[-1.0, p1.1], -1.0, true);
    // (-, -): -(1 + Q) - (m(p1) + Q) = -(1 + 3·2^-24), a tie that rounds to even, -(1 + 2^-22).
    // (f32: -(1 + 1.5·2^-24) rounds to -(1 + 2^-23).)
    check(&[1.0, p1.0], &[-1.0, -p1.1], -(1.0 + 4.0 * u), true);
    // A negative zero product (+0 · -1) enters as -Q: 1 - 2^-24, exact. (f32: 1.)
    check(&[1.0, 0.0], &[1.0, -1.0], 1.0 - u, true);
    // A positive zero product enters as nothing.
    check(&[1.0, 0.0], &[1.0, 1.0], 1.0, false);
    // A negative accumulator. The first pair, -1.5 and +0: -(1.5 + 2^-24), a tie that rounds to
    // even, -1.5. The second, p = 1.5·2^-25 (exponent sum -25) and +0: E = max(-23, exponent of
    // -1.5 = 0) = 0, so Q = 2^-26 and m(p) = 3Q; the accumulator enters as -1.5 + 2Q, so the sum is
    // -1.5 + 5·2^-26, which rounds up to -(1.5 - 2^-23). (f32, or a +Q offset: -1.5.)
    check(
        &[-1.5, 0.0, 2f32.powi(-12), 0.0],
        &[1.0, 1.0, 1.5 * 2f32.powi(-13), 1.0],
        -(1.5 - 2f32.powi(-23)),
        true,
    );
    // A pair of zero products leaves the accumulator as it was, even a negative one.
    check(&[-1.5, 0.0, 0.0, 0.0], &[1.0, 1.0, 1.0, -1.0], -1.5, false);
    // A subnormal f16 operand is read at f16's least normal exponent; a normal one at its own.
    assert_eq!(coopmat_exponent(f16::from_bits(1)), -14);
    assert_eq!(coopmat_exponent(f16::MIN_POSITIVE), -14);
    assert_eq!(coopmat_exponent(f16::from_f32(-1.5)), 0);
}

/// The split-K form of a coopmat unit's dot product `dot` is each K range's accumulate from zero,
/// the partials then added in f32 in order. Two splits of 128 are the two 64-long halves; two
/// splits of 192 are 128 and 64, since a range is rounded up to the tile's K (`SPLIT_K_TILE_BK`),
/// not 96 and 96.
fn assert_split_k_sums_its_ranges_partials_in_order(dot: fn(&[f32], &[f32], usize) -> f32) {
    let inp = inputs(DType::F16, 1, 192, false);
    let split_at = |x: &[f32], w: &[f32], at: usize| {
        (dot(&x[..at], &w[..at], 1) + dot(&x[at..], &w[at..], 1)).to_bits()
    };
    let (x, w) = (&inp.x[..128], &inp.w[..128]);
    assert_eq!(dot(x, w, 2).to_bits(), split_at(x, w, 64));
    assert_ne!(
        dot(x, w, 1).to_bits(),
        split_at(x, w, 64),
        "one range accumulates otherwise than two, on these inputs"
    );
    let (x, w) = (&inp.x[..192], &inp.w[..192]);
    assert_eq!(dot(x, w, 2).to_bits(), split_at(x, w, 128));
    assert_ne!(
        split_at(x, w, 128),
        split_at(x, w, 96),
        "a split at 96 sums otherwise, on these inputs"
    );
}

#[test]
fn the_rdna3_coopmat_split_k_sums_its_ranges_partials_in_order() {
    assert_split_k_sums_its_ranges_partials_in_order(coopmat_rdna3_dot);
}

#[test]
fn the_rdna4_coopmat_split_k_sums_its_ranges_partials_in_order() {
    assert_split_k_sums_its_ranges_partials_in_order(coopmat_rdna4_dot);
}

/// The coopmat unit of each architecture bucket: `AmdRdna3` and `AmdRdna4` each have their own
/// model, every other bucket is unmodelled.
#[test]
fn the_coopmat_unit_follows_the_architecture_bucket() {
    use crate::tuning::{arch_from_name, arch_name};
    assert_eq!(CoopmatUnit::of("AmdRdna3"), CoopmatUnit::Rdna3);
    assert_eq!(CoopmatUnit::of("AmdRdna4"), CoopmatUnit::Rdna4);
    for name in ["Other", "AmdGcn", "AmdRdna2", "IntelXe2", "NvidiaAda"] {
        let arch = arch_from_name(name).expect("a real bucket name");
        assert_eq!(
            CoopmatUnit::of(arch_name(arch)),
            CoopmatUnit::Unmodelled,
            "{name}"
        );
    }
}

/// RDNA4's WMMA accumulate on hand-worked steps, each value derived from the rule in
/// [`coopmat_rdna4_group`]'s doc and run through the fitted reference model
/// (`B-RDNA4-COOPMAT-ACCUM`). Each case says whether a plain f32 sum in K order lands elsewhere.
#[test]
fn the_rdna4_coopmat_accumulate_follows_its_rule_on_hand_worked_steps() {
    // `at` places the products `(x, w)` at those K offsets of one K = 16 step.
    let check = |at: &[(usize, f32, f32)], want: f32, plain_differs: bool| {
        let (mut x, mut w) = ([0.0f32; 16], [0.0f32; 16]);
        for &(k, a, b) in at {
            (x[k], w[k]) = (a, b);
        }
        let got = coopmat_rdna4_dot(&x, &w, 1);
        assert_eq!(got.to_bits(), want.to_bits(), "{at:?}: {got} != {want}");
        let plain = dot_in_order(Order::Sequential, &x, &w);
        assert_eq!(
            plain.to_bits() != want.to_bits(),
            plain_differs,
            "{at:?}: the plain f32 sum is {plain}, the unit's {want}"
        );
    };
    let u = 2f32.powi(-24);
    // A small negative product floors to -Q, not to zero: p0 = 1 (exponent sum 0, so Ep = 2 and
    // Q = 2^-24) and p1 = -2^-26 give 1 - 2^-24, exact. (Truncation: 1; f32: 1.)
    check(
        &[(0, 1.0, 1.0), (1, 2f32.powi(-13), -(2f32.powi(-13)))],
        1.0 - u,
        true,
    );
    // The pairs are summed before the group's cut: p0 = 1 alone in one pair, and 1.5·2^-24 twice
    // in the other (Ep = -22, so its sum 3·2^-24 is exact there). The group's Q is 2^-24: the sum
    // floors to 3Q, and 1 + 3Q is a tie that rounds to even, 1 + 2^-22. (Each product floored at
    // Q on its own gives Q + Q: 1 + 2^-23. A plain f32 sum also lands on 1 + 2^-22.)
    let b = (2f32.powi(-12), 1.5 * 2f32.powi(-12));
    check(
        &[(0, 1.0, 1.0), (2, b.0, b.1), (3, b.0, b.1)],
        1.0 + 4.0 * u,
        false,
    );
    // A pair's sum is floored at the group's Q as a whole, so a negative one that is not a multiple
    // moves down: -0.75Q twice (Ep = -23) is -1.5Q, which floors to -2Q, and 1 - 2Q is 1 - 2^-23,
    // exact. (Truncating the pair sum: 1 - 2^-24. A plain f32 sum also lands on 1 - 2^-23.)
    let n = (2f32.powi(-12), -1.5 * 2f32.powi(-13));
    check(
        &[(0, 1.0, 1.0), (2, n.0, n.1), (3, n.0, n.1)],
        1.0 - 2.0 * u,
        false,
    );
    // The groups run in K offsets 0, 8, 4, 12: with products 1, -1, 2^-24 and -1 at K = 0, 4, 8,
    // 12, the 2^-24 lands on the accumulator 1 (a tie, kept as 1) before the first -1 cancels it,
    // so the sum is -1. In K order the 2^-24 would survive the cancellation: -1 + 2^-24.
    check(
        &[(0, 1.0, 1.0), (4, -1.0, 1.0), (8, u, 1.0), (12, -1.0, 1.0)],
        -1.0,
        true,
    );
    // The same products with the K = 4 and K = 8 ones exchanged are the K-order sum of those.
    check(
        &[(0, 1.0, 1.0), (8, -1.0, 1.0), (4, u, 1.0), (12, -1.0, 1.0)],
        -1.0 + u,
        true,
    );
    // The accumulator is floored to the group's Q too: group 0 leaves -2^-10, group 8 adds
    // -2^-33 (-2^-10 - 2^-33, exact in f32), and group 4's product of 1 sets Q = 2^-24, so the
    // accumulator floors to -(2^-10 + 2^-24) and the sum is 1 - 2^-10 - 2^-24. (Truncating the
    // accumulator, or a plain f32 sum: 1 - 2^-10.)
    check(
        &[
            (0, -(2f32.powi(-10)), 1.0),
            (8, 2f32.powi(-24), -(2f32.powi(-9))),
            (4, 1.0, 1.0),
        ],
        1.0 - 2f32.powi(-10) - u,
        true,
    );
    // The accumulator takes part in E: group 0 leaves 1, and group 8's pair is -1.5·2^-24 and
    // 2^-40 (Ep = -22). With the accumulator's exponent, 0, Q = 2^-26: the pair sum floors to
    // -6Q, and 1 - 6Q = 1 - 1.5·2^-24 is a tie that rounds to even, 1 - 2^-23. With E = Ep alone,
    // Q = 2^-48 keeps the 2^-40 and the sum, just over that tie, rounds to 1 - 2^-24. (A plain f32
    // sum also lands on 1 - 2^-23.)
    check(
        &[
            (0, 1.0, 1.0),
            (8, 1.5 * 2f32.powi(-12), -(2f32.powi(-12))),
            (9, 2f32.powi(-20), 2f32.powi(-20)),
        ],
        1.0 - 2.0 * u,
        false,
    );
    // A step with no nonzero product returns the accumulator unchanged. That is the early return
    // only: flooring an f32 accumulator at its own exponent is exact, so this cannot tell "left
    // alone" from "re-aligned"; here the first step leaves -1.5 and the second has no products.
    let mut x = [0.0f32; 32];
    let mut w = [1.0f32; 32];
    (x[0], w[0]) = (-1.5, 1.0);
    assert_eq!(coopmat_rdna4_dot(&x, &w, 1), -1.5);
    // A subnormal f16 operand is read at f16's least normal exponent, as on RDNA3.
    assert_eq!(coopmat_exponent(f16::from_bits(1)), -14);
}

/// The `BK` declarations of the built stem `stem`: its source preprocessed with the arguments
/// `build.rs` builds it with, so the defines that pick the tile are the build's.
fn built_bk_decls(stem: &str) -> Vec<String> {
    let args = crate::precision_table::BUILT_ARGS
        .iter()
        .find(|(s, _)| *s == stem)
        .unwrap_or_else(|| panic!("no built stem {stem}"))
        .1;
    let text = crate::shader_scan::preprocess(args);
    let code = text.split_whitespace().collect::<Vec<_>>().join(" ");
    code.match_indices("const uint BK =")
        .map(|(at, decl)| {
            let value = &code[at + decl.len()..];
            value[..value.find(';').expect("a declaration ends")]
                .trim()
                .to_string()
        })
        .collect()
}

/// [`SPLIT_K_TILE_BK`] is the `BK` the split-K stem is compiled with.
#[test]
fn the_split_k_tile_bk_is_the_built_kernels() {
    const STEM: &str = "native_gemm_warp_f16_sk";
    assert_eq!(
        built_bk_decls(STEM),
        [format!("{SPLIT_K_TILE_BK}u")],
        "`{STEM}` declares another BK"
    );
}

/// Each [`FRESH_ACC_BK`] entry is the `BK` its `_fa` twin is compiled with (and the plain tile's
/// own): the run length the fresh-accumulator model cuts K by is the built kernel's tile.
#[test]
fn the_fresh_accumulator_runs_are_the_built_kernels_bk() {
    for &(stem, bk) in FRESH_ACC_BK {
        for built in [stem.to_string(), format!("{stem}{FRESH_ACC_SUFFIX}")] {
            assert_eq!(
                built_bk_decls(&built),
                [format!("{bk}u")],
                "`{built}` declares another BK than the model's {bk}"
            );
        }
    }
}

/// RDNA4's fresh-accumulator run on hand-worked steps (K = 32, runs of 16): step 0 leaves the
/// accumulator at 1 (one product, `Ep = 2`, so `Q = 2^-24` and 1 is exact), and step 1's group
/// holds `-1.125Q'` and `-0.75Q'` in two pairs, `Q' = 2^-26` (operand exponents sum to -26 and
/// -27). One run over both steps aligns to the accumulator's exponent, so `Q = Q'` and the pair
/// sums floor to `-2Q'` and `-Q'`: 1 - 3Q' = 1 - 0.75 ulp, which rounds to 1 - 2^-24. A fresh
/// run takes step 1 from zero, where `Ep` is -24, `Q = 2^-50` keeps both products and their sum
/// `-1.875Q'` is exact; added to 1 in f32 it is under half an ulp below 1, so the total is 1. A
/// plain f32 sum also lands on 1; the run over the whole K is the plain unit's.
#[test]
fn the_fresh_accumulator_run_follows_its_rule_on_hand_worked_steps() {
    let (mut x, mut w) = ([0.0f32; 32], [0.0f32; 32]);
    (x[0], w[0]) = (1.0, 1.0);
    (x[16], w[16]) = (-1.125 * 2f32.powi(-13), 2f32.powi(-13));
    (x[18], w[18]) = (-1.5 * 2f32.powi(-14), 2f32.powi(-13));
    let u = 2f32.powi(-24);
    assert_eq!(coopmat_rdna4_dot(&x, &w, 1), 1.0 - u);
    let fresh = |bk| coopmat_fresh_acc_dot(coopmat_rdna4_dot, &x, &w, 1, bk);
    assert_eq!(fresh(16), 1.0);
    assert_eq!(
        fresh(32),
        1.0 - u,
        "one run over the whole K is the unit's plain dot"
    );
    assert_eq!(dot_in_order(Order::Sequential, &x, &w), 1.0);
    let order = |fresh_bk| Order::CoopmatRdna4 {
        splits: 1,
        fresh_bk,
    };
    assert_eq!(dot_in_order(order(Some(16)), &x, &w), 1.0);
    assert_eq!(dot_in_order(order(None), &x, &w), 1.0 - u);
}

/// A fresh-accumulator dot product is each run's plain dot from zero, the runs added in f32 first
/// to last within a split-K range and the ranges' sums added in order, on both units: checked
/// against that sum written out over slices, on inputs whose runs differ.
#[test]
fn the_fresh_accumulator_dot_sums_its_runs_in_order() {
    let k = 4 * SPLIT_K_TILE_BK;
    let mut rng = Lcg::new(0xfa);
    let x: Vec<f32> = (0..k).map(|_| rng.value(false, 3.0)).collect();
    let w: Vec<f32> = (0..k).map(|_| rng.value(false, 3.0)).collect();
    for (unit, dot) in [
        (
            "RDNA3",
            coopmat_rdna3_dot as fn(&[f32], &[f32], usize) -> f32,
        ),
        ("RDNA4", coopmat_rdna4_dot),
    ] {
        for (splits, bk) in [(1, 16), (1, 32), (2, 32), (4, 64)] {
            let range = k / splits;
            let by_hand = (0..splits).fold(0.0f32, |total, s| {
                let runs = (s * range..(s + 1) * range)
                    .step_by(bk)
                    .fold(0.0f32, |acc, at| {
                        acc + dot(&x[at..at + bk], &w[at..at + bk], 1)
                    });
                total + runs
            });
            assert_eq!(
                coopmat_fresh_acc_dot(dot, &x, &w, splits, bk).to_bits(),
                by_hand.to_bits(),
                "{unit} splits={splits} bk={bk}"
            );
        }
        // Runs of 16 differ from the unit's plain dot on these inputs, so the cut is not a no-op.
        assert_ne!(
            coopmat_fresh_acc_dot(dot, &x, &w, 1, 16).to_bits(),
            dot(&x, &w, 1).to_bits(),
            "{unit}"
        );
    }
}

/// A fresh-accumulator twin of a coopmat GEMM takes the order of its plain tile in runs of the
/// tile's BK, on each modelled unit, and a unit with no model stays sequential; a twin of a kernel
/// with no run length is refused.
#[test]
fn a_fresh_accumulator_twin_takes_its_plain_tiles_order_in_runs_of_its_bk() {
    for &(stem, bk) in FRESH_ACC_BK {
        let twin = format!("{stem}{FRESH_ACC_SUFFIX}");
        for device_splits in [1, 8] {
            // Only the split-K tile reads the device's split count.
            let splits = if stem.ends_with("_sk") {
                device_splits
            } else {
                1
            };
            assert_eq!(
                order_of(&twin, CoopmatUnit::Rdna3, device_splits),
                Order::CoopmatRdna3 {
                    splits,
                    fresh_bk: Some(bk)
                }
            );
            assert_eq!(
                order_of(&twin, CoopmatUnit::Rdna4, device_splits),
                Order::CoopmatRdna4 {
                    splits,
                    fresh_bk: Some(bk)
                }
            );
            assert_eq!(
                order_of(stem, CoopmatUnit::Rdna4, device_splits),
                Order::CoopmatRdna4 {
                    splits,
                    fresh_bk: None
                },
                "{stem}"
            );
        }
        assert_eq!(
            order_of(&twin, CoopmatUnit::Unmodelled, 1),
            Order::Sequential
        );
    }
    assert!(std::panic::catch_unwind(|| order_of("linear_f16_fa", CoopmatUnit::Rdna4, 1)).is_err());
}

/// [`linear_run_config`] pins `gemm.float_coopmat = true` (and plain `gemm.coopmat_fresh_acc =
/// false` unless the case or env asks for `_fa`) when `!op.no_coopmat`, overriding the RDNA3 and
/// RDNA4 device rows that turn float coopmat off or fresh-acc on, while [`FRESH_ACC`] still flips
/// `gemm.coopmat_fresh_acc = true` and `without_coopmat()` still masks `coopmat` off.
#[test]
fn linear_run_config_pins_float_coopmat_on_rdna3_and_rdna4_fixtures() {
    let to_op = |case: Case| LinearRun {
        dtype: case.dtype,
        m: case.m,
        k: case.k,
        n: N,
        w_off: 0,
        no_coopmat: case.no_coopmat,
        tune: case.tune,
    };
    for id in ["rx7900xtx-radv", "rx9060xt-radv", "rx9060xt-amdwin"] {
        let facts = crate::tuning::tests::fixture(id);
        let plain_cfg = linear_run_config(
            infr_core::config::Config::default(),
            &to_op(Case::new(DType::F16, 64, 512)),
            false,
        );
        let plain = crate::tuning::resolve::resolve(&facts, &plain_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            plain.gemm_float_coopmat,
            "{id}: plain coopmat case must pin gemm.float_coopmat = true"
        );
        assert!(
            !plain.gemm_coopmat_fresh_acc,
            "{id}: plain coopmat case must pin gemm.coopmat_fresh_acc = false"
        );

        let fa_cfg = linear_run_config(
            infr_core::config::Config::default(),
            &to_op(Case::new(DType::F16, 64, 512).tuned(FRESH_ACC)),
            false,
        );
        let fa = crate::tuning::resolve::resolve(&facts, &fa_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            fa.gemm_float_coopmat,
            "{id}: FRESH_ACC case must pin gemm.float_coopmat = true"
        );
        assert!(
            fa.gemm_coopmat_fresh_acc,
            "{id}: FRESH_ACC case must override gemm.coopmat_fresh_acc = true"
        );

        let fma_cfg = linear_run_config(
            infr_core::config::Config::default(),
            &to_op(Case::new(DType::F16, 64, 512).without_coopmat()),
            false,
        );
        assert!(
            !fma_cfg.kernels.vulkan.coopmat,
            "{id}: without_coopmat must mask coopmat off"
        );

        let mut env_true = infr_core::config::Config::default();
        env_true
            .kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: FRESH_ACC_KEY.into(),
                value: "true".into(),
                level: infr_core::config::TuneLevel::Env,
            });
        let plain_env_true_cfg =
            linear_run_config(env_true, &to_op(Case::new(DType::F16, 64, 512)), false);
        let plain_env_true = crate::tuning::resolve::resolve(&facts, &plain_env_true_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            plain_env_true.gemm_coopmat_fresh_acc,
            "{id}: Env gemm.coopmat_fresh_acc=true on a plain case must resolve true"
        );

        let mut env_false = infr_core::config::Config::default();
        env_false
            .kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: FRESH_ACC_KEY.into(),
                value: "false".into(),
                level: infr_core::config::TuneLevel::Env,
            });
        let fa_env_false_cfg = linear_run_config(
            env_false,
            &to_op(Case::new(DType::F16, 64, 512).tuned(FRESH_ACC)),
            false,
        );
        let fa_env_false = crate::tuning::resolve::resolve(&facts, &fa_env_false_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            fa_env_false.gemm_coopmat_fresh_acc,
            "{id}: FRESH_ACC Code pin must override Env gemm.coopmat_fresh_acc=false"
        );
    }
}
