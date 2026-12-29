//! Expert activations near 1e5 through the down projection, past f16's largest finite value
//! (65504): llama.cpp's commit 0a8b29a6 reports a Mistral Small 4 layer reaching them.

use super::*;
use infr_core::precision::{Act, Phase, Precision, PrecisionReport};
use infr_gguf::dequant::dequant_block;
use infr_testkit::bound::gamma;

const NE: usize = 256;
const NFF: usize = 256;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
/// The activation the loud outputs reach, about.
const LARGE: f32 = 1e5;
/// The flat limit on an output's error, relative to the largest output, held beside the computed
/// bound, which is wider than this for some outputs.
const MAX_REL: f64 = 2e-2;
/// The relative error of activations and weights cast to f16 for a cooperative matrix, half a
/// step each.
const F16_CASTS: f64 = 1.0 / 1024.0;
/// How far the MoE's down activations may be from the reference's, relative: its gate and up
/// projections each read `x` = 1 on the block scale `1/127`, stored as one of the two f16 values
/// around it, within a step (2^-10) of it.
const PROJECTION_DRIFT: f64 = 1.0 / 512.0;

/// A tensor's handle, bytes and buffer usage, as `exec_bytes` takes them.
type Binding = (TensorId, Vec<u8>, BufferUsage);

/// Which of an expert's activations reach [`LARGE`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pattern {
    /// All of them, so no element stands out in its 32-element block and the block sum is far past
    /// f16's range.
    Dense,
    /// One in each 32-element block, over quiet ones.
    Lone,
}

/// A `Q8_0` bank of rows of [`NE`] equal values, `value(row)` each: every block holds one f16
/// scale and the code 127.
fn q8_0_rows(rows: usize, value: impl Fn(usize) -> f32) -> Vec<u8> {
    let mut out = Vec::new();
    for row in 0..rows {
        let scale = half::f16::from_f32(value(row) / 127.0).to_le_bytes();
        for _ in 0..NE / 32 {
            out.extend_from_slice(&scale);
            out.extend_from_slice(&[127u8; 32]);
        }
    }
    out
}

/// A `rows`-row `Op::MoeFfn` with a `down` bank of `down_dtype`, its inputs and weights as bytes.
/// Every input element is 1, so a gate row of `g / NE` projects to `g` and an up row of `u / NE`
/// to `u`: `silu(10) · u` is the activation.
fn large_case(rows: usize, pattern: Pattern, down_dtype: DType) -> (Graph, Vec<Binding>, TensorId) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::Q8_0));
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q8_0));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q8_0));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], down_dtype));
    let dst = g.output(TensorDesc::new(vec![rows, NE], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let loud = |row: usize| match pattern {
        Pattern::Dense => true,
        Pattern::Lone => (row % NFF).is_multiple_of(32),
    };
    let ff_rows = N_EXPERT * NFF;
    let weights = |id, bytes| (id, bytes, BufferUsage::Weights);
    let binds = vec![
        (
            x,
            bytemuck::cast_slice(&vec![1.0f32; rows * NE]).to_vec(),
            BufferUsage::Activations,
        ),
        weights(router, q8_0_rows(N_EXPERT, |e| 0.01 * (e + 1) as f32 / 4.0)),
        weights(gate, q8_0_rows(ff_rows, |_| 10.0 / NE as f32)),
        weights(
            up,
            q8_0_rows(ff_rows, |r| {
                let u = if loud(r) { LARGE / 10.0 } else { 1.0 };
                u / NE as f32
            }),
        ),
        weights(
            down,
            infr_testkit::synth_weight(down_dtype, N_EXPERT * NE * NFF, 7),
        ),
    ];
    (g, binds, dst)
}

/// The down banks whose kernels read the block sum (`MOE_MMQ_SACT_DTYPES`), and `Q8_0`, which
/// does not.
const DOWN_DTYPES: [DType; 5] = [
    DType::Q4K,
    DType::Q5K,
    DType::Q4_1,
    DType::Q5_1,
    DType::Q8_0,
];

/// The two f16 values around the positive `x`: whichever way a driver rounds a scale, it stores
/// one of them.
fn f16_around(x: f32) -> [f64; 2] {
    let near = half::f16::from_f32(x);
    let below = if near.to_f32() > x {
        half::f16::from_bits(near.to_bits() - 1)
    } else {
        near
    };
    [below, half::f16::from_bits(below.to_bits() + 1)].map(half::f16::to_f64)
}

/// How far a GPU output may be from the f32 dot of `acts` with the weight row `w`: each element's
/// error as an int8 code on its 32-element block's f16 scale `amax / 127`, plus `drift` of the
/// element, each times its weight; plus the f32 rounding of the two sums.
fn dot_bound(acts: &[f32], w: &[f32], drift: f64) -> f64 {
    let (mut bound, mut mag) = (0f64, 0f64);
    for (block, weights) in acts.chunks(32).zip(w.chunks(32)) {
        let amax = block.iter().fold(0f32, |m, a| m.max(a.abs()));
        let scales = f16_around(amax / 127.0);
        for (&a, &w) in block.iter().zip(weights) {
            let (a, w) = (f64::from(a), f64::from(w).abs());
            let code = |d: f64| (a / d).round_ties_even().clamp(-127.0, 127.0);
            let rep = scales
                .iter()
                .fold(0f64, |m, &d| m.max((a - d * code(d)).abs()));
            bound += (rep + drift * a.abs()) * w;
            mag += a.abs() * w;
        }
    }
    bound + 2.0 * gamma(acts.len()) * mag
}

/// How far a case's outputs are from the reference's, against the two limits each is held to.
struct Errors {
    /// The largest error as a multiple of its output's computed bound, NaN where an output is.
    of_bound: f64,
    /// The largest error relative to the largest output, NaN where an output is.
    of_top: f64,
    /// The largest computed bound relative to the largest output.
    widest: f64,
}

impl Errors {
    /// The limits broken, by name; `None` within both.
    fn broken(&self) -> Option<String> {
        let over = |x: f64, limit: f64| x.is_nan() || x > limit;
        let mut broken = Vec::new();
        if over(self.of_bound, 1.0) {
            broken.push(format!(
                "past its computed bound ({:e} of it)",
                self.of_bound
            ));
        }
        if over(self.of_top, MAX_REL) {
            broken.push(format!(
                "past MAX_REL of the largest output ({:e} of it)",
                self.of_top
            ));
        }
        (!broken.is_empty()).then(|| broken.join(", "))
    }
}

fn against_bounds(got: &[f32], want: &[f32], bounds: &[f64]) -> Errors {
    let top = f64::from(want.iter().fold(0f32, |m, v| m.max(v.abs())));
    let of_bound = got
        .iter()
        .zip(want)
        .zip(bounds)
        .fold(0.0, |m, ((&g, &w), &b)| {
            nan_max64(m, f64::from((g - w).abs()) / b)
        });
    let widest = bounds.iter().fold(0f64, |m, &b| m.max(b));
    Errors {
        of_bound,
        of_top: f64::from(maxerr(got, want)) / top,
        widest: widest / top,
    }
}

/// Each limit fails on its own, and a NaN output fails both.
#[test]
fn an_output_past_either_limit_is_a_miss() {
    let (want, bounds) = ([100.0, 1.0], [10.0, 0.1]);
    let broken = |got: [f32; 2]| {
        against_bounds(&got, &want, &bounds)
            .broken()
            .unwrap_or_default()
    };
    assert_eq!(broken([101.0, 1.0]), "");
    let flat = broken([103.0, 1.0]);
    assert!(
        flat.contains("MAX_REL") && !flat.contains("computed bound"),
        "{flat}"
    );
    let computed = broken([100.0, 1.5]);
    assert!(
        computed.contains("computed bound") && !computed.contains("MAX_REL"),
        "{computed}"
    );
    let nan = broken([f32::NAN, 1.0]);
    assert!(
        nan.contains("computed bound") && nan.contains("MAX_REL"),
        "{nan}"
    );
}

/// The bound of every output of the MoE case: the worst expert's, plus `drift` of its output for
/// the router's probabilities, which mix the experts.
fn moe_bounds(rows: usize, binds: &[Binding], down_dtype: DType) -> Vec<f64> {
    let decode = |dtype, at: usize| dequant_block(dtype, &binds[at].1).expect("dequant");
    let (gate, up) = (decode(DType::Q8_0, 2), decode(DType::Q8_0, 3));
    let down = decode(down_dtype, 4);
    let silu = |g: f32| g / (1.0 + (-g).exp());
    // Every input element is 1, so a projection is its weight row's sum.
    let acts: Vec<f32> = gate
        .chunks(NE)
        .zip(up.chunks(NE))
        .map(|(g, u)| silu(g.iter().sum()) * u.iter().sum::<f32>())
        .collect();
    let row: Vec<f64> = (0..NE)
        .map(|o| {
            (0..N_EXPERT).fold(0f64, |m, e| {
                let a = &acts[e * NFF..(e + 1) * NFF];
                let w = &down[(e * NE + o) * NFF..(e * NE + o + 1) * NFF];
                let out: f64 = a.iter().zip(w).map(|(&a, &w)| f64::from(a * w)).sum();
                m.max(dot_bound(a, w, PROJECTION_DRIFT + F16_CASTS) + F16_CASTS * out.abs())
            })
        })
        .collect();
    row.repeat(rows)
}

/// The f32 reference's output for a case, checked to be finite and large.
fn reference(rows: usize, pattern: Pattern, down_dtype: DType) -> Vec<f32> {
    let (g, binds, dst) = large_case(rows, pattern, down_dtype);
    let cpu = infr_cpu::CpuBackend::reference();
    let out = exec_bytes(&cpu, &g, &binds, dst, rows * NE);
    assert!(
        out.iter().all(|v| v.is_finite()) && out.iter().any(|v| v.abs() > 1e3),
        "{down_dtype:?} {pattern:?}: the reference does not carry the large activations"
    );
    out
}

/// What `be` misses the reference by, past the bound of [`moe_bounds`] or [`MAX_REL`]; `None`
/// within both.
fn miss(be: &dyn Backend, rows: usize, pattern: Pattern, down_dtype: DType) -> Option<String> {
    let want = reference(rows, pattern, down_dtype);
    let (g, binds, dst) = large_case(rows, pattern, down_dtype);
    let got = exec_bytes(be, &g, &binds, dst, rows * NE);
    let errors = against_bounds(&got, &want, &moe_bounds(rows, &binds, down_dtype));
    let non_finite = got.iter().filter(|v| !v.is_finite()).count();
    println!(
        "large acts {down_dtype:?} {pattern:?} rows={rows}: error {:e} of its bound (up to {:e} \
         of the largest output), {:e} of the largest output, {non_finite} non-finite",
        errors.of_bound, errors.widest, errors.of_top
    );
    errors.broken().map(|broken| {
        format!("{down_dtype:?} {pattern:?} rows={rows}: {broken}, {non_finite} non-finite")
    })
}

/// The production CPU path (int8 activations with f32 scales and integer block sums) carries them.
#[test]
fn moe_large_activations_on_the_cpu() {
    let cpu = infr_cpu::CpuBackend::new();
    let misses: Vec<String> = DOWN_DTYPES
        .iter()
        .flat_map(|&dt| {
            [Pattern::Dense, Pattern::Lone]
                .into_iter()
                .filter_map(|p| miss(&cpu, 16, p, dt))
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(misses.is_empty(), "{misses:#?}");
}

/// Every expert and down bank, on Vulkan: one token (a decode step), a few, and enough for the
/// batched expert GEMMs.
#[test]
#[ignore = "needs a Vulkan device"]
fn moe_large_activations_on_vulkan() {
    let Some(vk) = gpu() else { return };
    let misses: Vec<String> = DOWN_DTYPES
        .iter()
        .flat_map(|&dt| {
            [Pattern::Dense, Pattern::Lone]
                .into_iter()
                .flat_map(move |p| [1, 4, 16, 70].map(|rows| (p, rows)))
                .map(move |(p, rows)| (dt, p, rows))
        })
        .filter_map(|(dt, p, rows)| miss(&vk, rows, p, dt))
        .collect();
    assert!(misses.is_empty(), "{misses:#?}");
}

/// The width of the dense cases' activation rows, and their output counts: the second is a
/// multiple of 128, where `Q4_K` takes a cooperative-matrix GEMM too.
const DENSE_IN: usize = 256;
const DENSE_OUTS: [usize; 2] = [64, 128];
/// Each element of a dense case's same-signed rows: a 32-element block of them sums far past
/// f16's range, while each value is well inside it.
const DENSE_VALUE: f32 = 3000.0;

/// A `rows`-row `Op::Linear` over a `dtype` weight whose activations are large as `pattern` says,
/// and those activations.
fn linear_case(
    rows: usize,
    out_f: usize,
    pattern: Pattern,
    dtype: DType,
) -> (Graph, Vec<Binding>, TensorId, Vec<f32>) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, DENSE_IN], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, DENSE_IN], dtype));
    let dst = g.output(TensorDesc::new(vec![rows, out_f], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: rows as u32,
        in_f: DENSE_IN as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let acts: Vec<f32> = (0..rows * DENSE_IN)
        .map(|i| match pattern {
            Pattern::Dense => DENSE_VALUE,
            Pattern::Lone if i.is_multiple_of(32) => LARGE,
            Pattern::Lone => 1.0,
        })
        .collect();
    let binds = vec![
        (
            x,
            bytemuck::cast_slice(&acts).to_vec(),
            BufferUsage::Activations,
        ),
        (
            w,
            infr_testkit::synth_weight(dtype, out_f * DENSE_IN, 7),
            BufferUsage::Weights,
        ),
    ];
    (g, binds, dst, acts)
}

/// Whether the recorded `Linear` dispatched a cooperative-matrix GEMM (`native_gemm` or
/// `native_gemm_warp`) that reads its activations as f16, cast by a `store_f16` pass before it or
/// in its own staging. Which GEMM a shape takes depends on the device, the driver and the tuning,
/// so this reads the kernels that ran.
fn ran_f16_gemm(report: &PrecisionReport) -> bool {
    let math: Vec<_> = report.prefill.ops.values().flat_map(|e| &e.math).collect();
    assert!(!math.is_empty(), "the run recorded no kernel of the Linear");
    math.iter().any(|&&(_, precision, kernel)| {
        kernel.starts_with("native_gemm")
            && matches!(precision, Precision::Linear { act: Act::F16, .. })
    })
}

/// The dense int8 GEMV and GEMM of the formats whose weights have a block minimum, and `Q8_0`,
/// which has none. Where a cell dispatched a GEMM that reads its activations as f16, the
/// [`LARGE`] element of [`Pattern::Lone`] is past that type: those cells are asserted to come out
/// non-finite, so that the exemption goes when the defect does (the backlog's large-activation
/// item).
#[test]
#[ignore = "needs a Vulkan device"]
fn linear_large_activations_on_vulkan() {
    let Some(probe) = gpu() else { return };
    drop(probe);
    let cpu = infr_cpu::CpuBackend::reference();
    let mut misses = Vec::new();
    for dtype in DOWN_DTYPES {
        for (pattern, out_f) in [Pattern::Dense, Pattern::Lone]
            .into_iter()
            .flat_map(|p| DENSE_OUTS.map(|out_f| (p, out_f)))
        {
            for rows in [1, 4, 64, 512] {
                let n = rows * out_f;
                let (g, binds, dst, acts) = linear_case(rows, out_f, pattern, dtype);
                let want = exec_bytes(&cpu, &g, &binds, dst, n);
                // A backend of its own per cell, so its report holds this one op.
                let vk = gpu().expect("the device opened above");
                vk.record_precision();
                vk.op_phase(Phase::Prefill);
                let got = exec_bytes(&vk, &g, &binds, dst, n);
                let f16_gemm = ran_f16_gemm(&vk.precision());
                let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(top > 1e3, "{dtype:?} {pattern:?}: the case is not large");
                let w = dequant_block(dtype, &binds[1].1).expect("dequant");
                let bounds: Vec<f64> = acts
                    .chunks(DENSE_IN)
                    .flat_map(|a| w.chunks(DENSE_IN).map(|w| dot_bound(a, w, F16_CASTS)))
                    .collect();
                let errors = against_bounds(&got, &want, &bounds);
                let non_finite = got.iter().filter(|v| !v.is_finite()).count();
                let cell = format!("{dtype:?} {pattern:?} rows={rows} out_f={out_f}");
                println!(
                    "large acts dense {cell}: error {:e} of its bound (up to {:e} of the largest \
                     output), {:e} of the largest output, {non_finite} non-finite",
                    errors.of_bound, errors.widest, errors.of_top
                );
                if pattern == Pattern::Lone && f16_gemm {
                    if non_finite == 0 {
                        misses.push(format!("{cell}: exempt as an f16 GEMM, yet finite"));
                    }
                } else if let Some(broken) = errors.broken() {
                    misses.push(format!("{cell}: {broken}, {non_finite} non-finite"));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{misses:#?}");
}
