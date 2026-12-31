//! Expert activations near 1e5 through the down projection, past f16's largest finite value
//! (65504): llama.cpp's commit 0a8b29a6 reports a Mistral Small 4 layer reaching them.

use super::*;
#[cfg(vulkan_backend)]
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
        in_scale: None,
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
#[cfg(vulkan_backend)]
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
#[cfg(vulkan_backend)]
const DENSE_IN: usize = 256;
#[cfg(vulkan_backend)]
const DENSE_OUTS: [usize; 2] = [64, 128];
/// Each element of a dense case's same-signed rows: a 32-element block of them sums far past
/// f16's range, while each value is well inside it.
#[cfg(vulkan_backend)]
const DENSE_VALUE: f32 = 3000.0;

/// A `rows`-row `Op::Linear` over a `dtype` weight whose activations are large as `pattern` says,
/// and those activations.
#[cfg(vulkan_backend)]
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
#[cfg(vulkan_backend)]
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
#[cfg(vulkan_backend)]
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

/// Open a Vulkan backend with the given tuning pins, skipping if no device is present.
#[cfg(vulkan_backend)]
fn gpu_pinned(pins: &[(&str, &str)]) -> Option<infr_vulkan::VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    for &(k, v) in pins {
        cfg.kernels.vulkan.tune.pin(k, v);
    }
    infr_testkit::gpu_or_skip(infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(
        cfg,
    )))
}

/// Finite weight bytes for `dtype`: `synth_weight` for quantized formats, and bounded `[-0.5, 0.5]`
/// values for `F16` / `Bf16` (whose raw random bytes from `synth_weight` would contain NaN/Inf).
#[cfg(vulkan_backend)]
fn weight_bytes(dtype: DType, n: usize, seed: u32) -> Vec<u8> {
    let vals = || {
        (0..n).map(|i| {
            let h = ((i as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(1013904223)))
                >> 16;
            ((h % 200) as f32 - 100.0) * 0.005
        })
    };
    match dtype {
        DType::F16 => vals()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        DType::Bf16 => vals()
            .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
        _ => infr_testkit::synth_weight(dtype, n, seed),
    }
}

/// A `rows`-row `Op::Linear` (and optional trailing `Op::Add` residual) with explicit activations
/// and shape `(rows, in_f, out_f)`.
#[cfg(vulkan_backend)]
fn linear_shape_case(
    rows: usize,
    in_f: usize,
    out_f: usize,
    dtype: DType,
    acts: Vec<f32>,
    residual: Option<Vec<f32>>,
) -> (Graph, Vec<Binding>, TensorId) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
    let lin_dst = if residual.is_some() {
        g.internal(TensorDesc::new(vec![rows, out_f], DType::F32))
    } else {
        g.output(TensorDesc::new(vec![rows, out_f], DType::F32))
    };
    g.push(Op::Linear {
        x,
        weight: w,
        dst: lin_dst,
        m: rows as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let mut binds = vec![
        (
            x,
            bytemuck::cast_slice(&acts).to_vec(),
            BufferUsage::Activations,
        ),
        (
            w,
            weight_bytes(dtype, out_f * in_f, 7),
            BufferUsage::Weights,
        ),
    ];
    let dst = if let Some(res_vals) = residual {
        let r = g.input(TensorDesc::new(vec![rows, out_f], DType::F32));
        let out = g.output(TensorDesc::new(vec![rows, out_f], DType::F32));
        g.push(Op::Add {
            a: lin_dst,
            b: r,
            dst: out,
            n: (rows * out_f) as u32,
        });
        binds.push((
            r,
            bytemuck::cast_slice(&res_vals).to_vec(),
            BufferUsage::Activations,
        ));
        out
    } else {
        lin_dst
    };
    (g, binds, dst)
}

/// Whether the recorded `Linear` reported `Act::F16RowScaled` on a `native_gemm_warp` kernel.
#[cfg(vulkan_backend)]
fn ran_f16_row_scaled_warp(report: &PrecisionReport) -> bool {
    report
        .prefill
        .ops
        .values()
        .flat_map(|e| &e.math)
        .any(|&(_, precision, kernel)| {
            kernel.starts_with("native_gemm_warp")
                && matches!(
                    precision,
                    Precision::Linear {
                        act: Act::F16RowScaled,
                        ..
                    }
                )
        })
}

/// All math kernels dispatched in prefill on `report`.
#[cfg(vulkan_backend)]
fn prefill_kernels(report: &PrecisionReport) -> Vec<&'static str> {
    report
        .prefill
        .ops
        .values()
        .flat_map(|e| e.math.iter().map(|&(_, _, k)| k))
        .collect()
}

/// Pre-cast cooperative-matrix `native_gemm_warp_*_ag` under `gemm.act_scale = row` (Q5_0's
/// A_GLOBAL family is pinned on with `gemm_warp.q5_0_ag = true`; its staged twins are covered by
/// `linear_large_activations_act_scale_row_staged_on_vulkan`):
///
/// - Loud `1e5` rows on plain BM=64, small-m BM=32 (17–24 rows), split-K (`splitk_reduce_srow`),
///   and fused residual (`_res_srow`) produce finite outputs matching the CPU reference within
///   bounds and report `Act::F16RowScaled`.
/// - A single loud row mixed among quiet rows produces a finite, in-bounds loud row while every
///   quiet row stays bit-identical to `gemm.act_scale = off`.
/// - Normal quiet inputs (`amax <= 65504.0`) produce bit-identical outputs with
///   `gemm.act_scale = row` vs `gemm.act_scale = off` across plain, BM=32, split-K, and residual.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "needs a Vulkan device"]
fn linear_large_activations_act_scale_row_on_vulkan() {
    let base_pins: &[(&str, &str)] = &[
        ("gemm_i8cm_kq.enabled", "false"),
        ("gemm.quant_coopmat", "true"),
        ("gemm_warp.direct_a", "false"),
    ];
    let Some(probe) = gpu_pinned(base_pins) else {
        return;
    };
    if !probe.capabilities().f16_coopmat() {
        println!("skip: device has no 16x16x16 f16 cooperative matrix");
        return;
    }
    drop(probe);

    let cpu = infr_cpu::CpuBackend::reference();
    let row_pins = |extra: &[(&'static str, &'static str)]| -> Vec<(&'static str, &'static str)> {
        let mut p = base_pins.to_vec();
        p.push(("gemm.act_scale", "row"));
        p.extend_from_slice(extra);
        p
    };
    let off_pins = |extra: &[(&'static str, &'static str)]| -> Vec<(&'static str, &'static str)> {
        let mut p = base_pins.to_vec();
        p.push(("gemm.act_scale", "off"));
        p.extend_from_slice(extra);
        p
    };

    let loud_acts = |rows: usize, in_f: usize| -> Vec<f32> {
        (0..rows * in_f)
            .map(|i| if i.is_multiple_of(32) { LARGE } else { 1.0 })
            .collect()
    };
    let quiet_acts = |rows: usize, in_f: usize| -> Vec<f32> {
        (0..rows * in_f)
            .map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.1)
            .collect()
    };
    let res_vals = |rows: usize, out_f: usize| -> Vec<f32> {
        (0..rows * out_f)
            .map(|i| (((i * 19 + 5) % 100) as f32 - 50.0) * 0.25)
            .collect()
    };

    struct ActScaleCase {
        label: &'static str,
        dtype: DType,
        rows: usize,
        in_f: usize,
        out_f: usize,
        with_res: bool,
        extra: &'static [(&'static str, &'static str)],
    }

    const SPLITK_PINS: &[(&str, &str)] = &[
        ("split_k.min_k", "1024"),
        ("split_k.max_splits", "8"),
        ("split_k.fixed_grid", "128"),
    ];
    // Q5_0's A_GLOBAL family is opt-in per device row; pin it on so these cases cover its
    // `_ag_srow` / `_ag_res_srow` twins on every GPU.
    const Q5_0_AG_PINS: &[(&str, &str)] = &[("gemm_warp.q5_0_ag", "true")];

    // 1. Loud 1e5 rows across plain BM=64, small-m BM=32 (20 rows), split-K, and fused residual.
    let loud_cases: &[ActScaleCase] = &[
        ActScaleCase {
            label: "plain_q4k_m64",
            dtype: DType::Q4K,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "plain_q6k_m64",
            dtype: DType::Q6K,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "plain_q8_0_m64",
            dtype: DType::Q8_0,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "plain_q4_0_m64",
            dtype: DType::Q4_0,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "plain_iq4nl_m64",
            dtype: DType::Iq4Nl,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "bm32_q4k_m20",
            dtype: DType::Q4K,
            rows: 20,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "bm32_q8_0_m20",
            dtype: DType::Q8_0,
            rows: 20,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "splitk_q4k_m64",
            dtype: DType::Q4K,
            rows: 64,
            in_f: 1024,
            out_f: 128,
            with_res: false,
            extra: SPLITK_PINS,
        },
        ActScaleCase {
            label: "res_q4k_m64",
            dtype: DType::Q4K,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: true,
            extra: &[],
        },
        ActScaleCase {
            label: "res_q4k_m20",
            dtype: DType::Q4K,
            rows: 20,
            in_f: 256,
            out_f: 128,
            with_res: true,
            extra: &[],
        },
        ActScaleCase {
            label: "plain_q5_0_ag_m64",
            dtype: DType::Q5_0,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: Q5_0_AG_PINS,
        },
        ActScaleCase {
            label: "res_q5_0_ag_m64",
            dtype: DType::Q5_0,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: true,
            extra: Q5_0_AG_PINS,
        },
    ];

    let mut misses = Vec::new();
    for c in loud_cases {
        let &ActScaleCase {
            label,
            dtype,
            rows,
            in_f,
            out_f,
            with_res,
            extra,
        } = c;
        let acts = loud_acts(rows, in_f);
        let res = with_res.then(|| res_vals(rows, out_f));
        let (g, binds, dst) = linear_shape_case(rows, in_f, out_f, dtype, acts.clone(), res);
        let want = exec_bytes(&cpu, &g, &binds, dst, rows * out_f);
        let vk = gpu_pinned(&row_pins(extra)).expect("device opened above");
        vk.record_precision();
        vk.op_phase(Phase::Prefill);
        let got = exec_bytes(&vk, &g, &binds, dst, rows * out_f);
        let report = vk.precision();
        let kernels = prefill_kernels(&report);
        if !ran_f16_row_scaled_warp(&report) {
            misses.push(format!(
                "{label}: did not report Act::F16RowScaled on native_gemm_warp (kernels: {kernels:?})"
            ));
        }
        if label.starts_with("splitk_") && !kernels.iter().any(|k| k.contains("_sk_ag")) {
            misses.push(format!(
                "{label}: expected *_sk_ag split-K kernel (kernels: {kernels:?})"
            ));
        }
        if with_res && !kernels.iter().any(|k| k.ends_with("_res_srow")) {
            misses.push(format!(
                "{label}: expected *_res_srow fused kernel (kernels: {kernels:?})"
            ));
        }
        // The Q5_0 A_GLOBAL cases pin `gemm_warp.q5_0_ag = true`: assert the `_ag` twin itself
        // ran, which the staged `native_gemm_warp_q5_0_n128(_res)_srow` would not satisfy.
        if label.contains("q5_0_ag") {
            let want = if with_res {
                "native_gemm_warp_q5_0_n128_ag_res_srow"
            } else {
                "native_gemm_warp_q5_0_n128_ag_srow"
            };
            if !kernels.iter().any(|k| *k == want) {
                misses.push(format!("{label}: expected `{want}` (kernels: {kernels:?})"));
            }
        }
        let w = dequant_block(dtype, &binds[1].1).expect("dequant");
        let bounds: Vec<f64> = acts
            .chunks(in_f)
            .flat_map(|a| w.chunks(in_f).map(|w| dot_bound(a, w, F16_CASTS)))
            .collect();
        let errors = against_bounds(&got, &want, &bounds);
        let non_finite = got.iter().filter(|v| !v.is_finite()).count();
        println!(
            "act_scale=row {label}: error {:e} of bound, {:e} of top, {non_finite} non-finite, kernels={kernels:?}",
            errors.of_bound, errors.of_top
        );
        if non_finite > 0 {
            misses.push(format!("{label}: {non_finite} non-finite outputs"));
        } else if let Some(broken) = errors.broken() {
            misses.push(format!("{label}: {broken}"));
        }
    }

    // 2. One loud row mixed among quiet rows: loud row finite & within bounds, every quiet row
    //    bit-identical to gemm.act_scale = off.
    {
        let (rows, in_f, out_f, loud_row) = (64, 256, 128, 17);
        let mut acts = quiet_acts(rows, in_f);
        for c in (0..in_f).step_by(32) {
            acts[loud_row * in_f + c] = LARGE;
        }
        let (g, binds, dst) = linear_shape_case(rows, in_f, out_f, DType::Q4K, acts.clone(), None);
        let want = exec_bytes(&cpu, &g, &binds, dst, rows * out_f);
        let vk_row = gpu_pinned(&row_pins(&[])).expect("device opened above");
        let got_row = exec_bytes(&vk_row, &g, &binds, dst, rows * out_f);
        let vk_off = gpu_pinned(&off_pins(&[])).expect("device opened above");
        let got_off = exec_bytes(&vk_off, &g, &binds, dst, rows * out_f);

        let w = dequant_block(DType::Q4K, &binds[1].1).expect("dequant");
        let loud_bounds: Vec<f64> = w
            .chunks(in_f)
            .map(|w| dot_bound(&acts[loud_row * in_f..(loud_row + 1) * in_f], w, F16_CASTS))
            .collect();
        let loud_got = &got_row[loud_row * out_f..(loud_row + 1) * out_f];
        let loud_want = &want[loud_row * out_f..(loud_row + 1) * out_f];
        let loud_errors = against_bounds(loud_got, loud_want, &loud_bounds);
        if loud_got.iter().any(|v| !v.is_finite()) {
            misses.push("mixed_row: loud row had non-finite outputs".to_string());
        } else if let Some(broken) = loud_errors.broken() {
            misses.push(format!("mixed_row loud row: {broken}"));
        }
        let quiet_diffs: usize = (0..rows)
            .filter(|&r| r != loud_row)
            .flat_map(|r| {
                let s = r * out_f;
                got_row[s..s + out_f]
                    .iter()
                    .zip(&got_off[s..s + out_f])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
            })
            .count();
        if quiet_diffs > 0 {
            misses.push(format!(
                "mixed_row: {quiet_diffs} quiet elements differed from act_scale=off"
            ));
        }
    }

    // 3. Normal quiet inputs (amax <= 65504.0): bit-identical between act_scale=row and off.
    let quiet_cases: &[ActScaleCase] = &[
        ActScaleCase {
            label: "quiet_plain_m64",
            dtype: DType::Q4K,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "quiet_bm32_m20",
            dtype: DType::Q4K,
            rows: 20,
            in_f: 256,
            out_f: 128,
            with_res: false,
            extra: &[],
        },
        ActScaleCase {
            label: "quiet_splitk_m64",
            dtype: DType::Q4K,
            rows: 64,
            in_f: 1024,
            out_f: 128,
            with_res: false,
            extra: SPLITK_PINS,
        },
        ActScaleCase {
            label: "quiet_res_m64",
            dtype: DType::Q4K,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: true,
            extra: &[],
        },
    ];
    for c in quiet_cases {
        let &ActScaleCase {
            label,
            dtype,
            rows,
            in_f,
            out_f,
            with_res,
            extra,
        } = c;
        let acts = quiet_acts(rows, in_f);
        let res = with_res.then(|| res_vals(rows, out_f));
        let (g, binds, dst) = linear_shape_case(rows, in_f, out_f, dtype, acts, res);
        let vk_row = gpu_pinned(&row_pins(extra)).expect("device opened above");
        let got_row = exec_bytes(&vk_row, &g, &binds, dst, rows * out_f);
        let vk_off = gpu_pinned(&off_pins(extra)).expect("device opened above");
        let got_off = exec_bytes(&vk_off, &g, &binds, dst, rows * out_f);
        let diffs = got_row
            .iter()
            .zip(&got_off)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if diffs > 0 {
            misses.push(format!(
                "{label}: {diffs} elements differed between act_scale=row and act_scale=off"
            ));
        }
    }

    assert!(misses.is_empty(), "{misses:#?}");
}

/// Whether the recorded `Linear` reported `Act::F16RowScaled` on any `native_gemm` kernel.
#[cfg(vulkan_backend)]
fn ran_f16_row_scaled_gemm(report: &PrecisionReport) -> bool {
    report
        .prefill
        .ops
        .values()
        .flat_map(|e| &e.math)
        .any(|&(_, precision, kernel)| {
            kernel.starts_with("native_gemm")
                && matches!(
                    precision,
                    Precision::Linear {
                        act: Act::F16RowScaled,
                        ..
                    }
                )
        })
}

/// Staged cooperative-matrix GEMM paths (`Q4_1`, `Q5_0`, `Q5_1`, `BF16`, `F16`, 64×64
/// `native_gemm_*`, staged `native_gemm_warp_*`, and staged F16 split-K) under
/// `gemm.act_scale = row` (Q5_0 is pinned to the staged tile with
/// `gemm_warp.q5_0_ag = false` so the staged family is exercised whatever the device's row
/// selects; its A_GLOBAL twins are covered by
/// `linear_large_activations_act_scale_row_on_vulkan`; Q4_1's out_f = 128 case takes its
/// A_GLOBAL tile, which exists independently of any switch):
///
/// - Loud `1e5` rows produce finite outputs matching the CPU reference within bounds and report
///   `Act::F16RowScaled`.
/// - A single loud row mixed among quiet rows produces a finite, in-bounds loud row while every
///   quiet row stays bit-identical to `gemm.act_scale = off`.
/// - Normal quiet inputs (`amax <= 65504.0`) produce bit-identical outputs with
///   `gemm.act_scale = row` vs `gemm.act_scale = off`.
/// - Consecutive staged Linears sharing an input dispatch `row_scale_f16` once (memoized).
#[cfg(vulkan_backend)]
#[test]
#[ignore = "needs a Vulkan device"]
fn linear_large_activations_act_scale_row_staged_on_vulkan() {
    let base_pins: &[(&str, &str)] = &[
        ("gemm_i8cm_kq.enabled", "false"),
        ("gemm.quant_coopmat", "true"),
        ("gemm.float_coopmat", "true"),
        ("gemm_bf16cm.enabled", "false"),
        ("gemm_warp.direct_a", "false"),
        ("gemm_warp.q5_0_ag", "false"),
    ];
    let Some(probe) = gpu_pinned(base_pins) else {
        return;
    };
    if !probe.capabilities().f16_coopmat() {
        println!("skip: device has no 16x16x16 f16 cooperative matrix");
        return;
    }
    drop(probe);

    let cpu = infr_cpu::CpuBackend::reference();
    let row_pins = |extra: &[(&'static str, &'static str)]| -> Vec<(&'static str, &'static str)> {
        let mut p = base_pins.to_vec();
        p.push(("gemm.act_scale", "row"));
        p.extend_from_slice(extra);
        p
    };
    let off_pins = |extra: &[(&'static str, &'static str)]| -> Vec<(&'static str, &'static str)> {
        let mut p = base_pins.to_vec();
        p.push(("gemm.act_scale", "off"));
        p.extend_from_slice(extra);
        p
    };

    let loud_acts = |rows: usize, in_f: usize| -> Vec<f32> {
        (0..rows * in_f)
            .map(|i| if i.is_multiple_of(32) { LARGE } else { 1.0 })
            .collect()
    };
    let quiet_acts = |rows: usize, in_f: usize| -> Vec<f32> {
        (0..rows * in_f)
            .map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.1)
            .collect()
    };
    let res_vals = |rows: usize, out_f: usize| -> Vec<f32> {
        (0..rows * out_f)
            .map(|i| (((i * 19 + 5) % 100) as f32 - 50.0) * 0.25)
            .collect()
    };

    struct StagedCase {
        label: &'static str,
        dtype: DType,
        rows: usize,
        in_f: usize,
        out_f: usize,
        with_res: bool,
        want_kernel_substr: &'static str,
        extra: &'static [(&'static str, &'static str)],
    }

    const SPLITK_PINS: &[(&str, &str)] = &[
        ("split_k.min_k", "1024"),
        ("split_k.max_splits", "8"),
        ("split_k.fixed_grid", "128"),
    ];
    const PROJ_WARP_PINS: &[(&str, &str)] = &[("gemm_proj.warp_min_m", "16")];

    // 1. Loud 1e5 rows across every staged cooperative-matrix GEMM path.
    let loud_cases: &[StagedCase] = &[
        StagedCase {
            // Q4_1 has an A_GLOBAL family, so out_f % 128 == 0 takes its n128_ag tile (the
            // out_f = 64 case below keeps the 64x64 tile).
            label: "q4_1_warp_n128_ag",
            dtype: DType::Q4_1,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            want_kernel_substr: "native_gemm_warp_q4_1_n128_ag_srow",
            extra: &[],
        },
        StagedCase {
            label: "q4_1_64x64_n64",
            dtype: DType::Q4_1,
            rows: 64,
            in_f: 256,
            out_f: 64,
            with_res: false,
            want_kernel_substr: "native_gemm_q4_1_srow",
            extra: &[],
        },
        StagedCase {
            label: "q5_0_warp_n128",
            dtype: DType::Q5_0,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            want_kernel_substr: "native_gemm_warp_q5_0_n128_srow",
            extra: &[],
        },
        StagedCase {
            label: "q5_0_warp_res",
            dtype: DType::Q5_0,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: true,
            want_kernel_substr: "native_gemm_warp_q5_0_n128_res_srow",
            extra: &[],
        },
        StagedCase {
            label: "q5_0_64x64_n64",
            dtype: DType::Q5_0,
            rows: 64,
            in_f: 256,
            out_f: 64,
            with_res: false,
            want_kernel_substr: "native_gemm_q5_0_srow",
            extra: &[],
        },
        StagedCase {
            label: "q5_1_warp_n128",
            dtype: DType::Q5_1,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            want_kernel_substr: "native_gemm_warp_q5_1_n128_srow",
            extra: &[],
        },
        StagedCase {
            label: "q5_1_64x64_n64",
            dtype: DType::Q5_1,
            rows: 64,
            in_f: 256,
            out_f: 64,
            with_res: false,
            want_kernel_substr: "native_gemm_q5_1_srow",
            extra: &[],
        },
        StagedCase {
            label: "bf16_warp_n128",
            dtype: DType::Bf16,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            want_kernel_substr: "native_gemm_warp_bf16_n128",
            extra: &[],
        },
        StagedCase {
            label: "bf16_warp_res",
            dtype: DType::Bf16,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: true,
            want_kernel_substr: "_res_srow",
            extra: &[],
        },
        StagedCase {
            label: "bf16_64x64_n64",
            dtype: DType::Bf16,
            rows: 64,
            in_f: 256,
            out_f: 64,
            with_res: false,
            want_kernel_substr: "native_gemm_bf16_srow",
            extra: &[],
        },
        StagedCase {
            label: "f16_proj_64x64_n128",
            dtype: DType::F16,
            rows: 64,
            in_f: 256,
            out_f: 128,
            with_res: false,
            want_kernel_substr: "native_gemm_f16",
            extra: &[],
        },
        StagedCase {
            label: "f16_proj_warp_n256",
            dtype: DType::F16,
            rows: 64,
            in_f: 256,
            out_f: 256,
            with_res: false,
            want_kernel_substr: "native_gemm_warp_f16",
            extra: PROJ_WARP_PINS,
        },
        StagedCase {
            label: "f16_splitk_n128",
            dtype: DType::F16,
            rows: 64,
            in_f: 1024,
            out_f: 128,
            with_res: false,
            want_kernel_substr: "native_gemm_warp_f16_sk",
            extra: SPLITK_PINS,
        },
        StagedCase {
            label: "q4k_64x64_n64",
            dtype: DType::Q4K,
            rows: 64,
            in_f: 256,
            out_f: 64,
            with_res: false,
            want_kernel_substr: "native_gemm_q4k_srow",
            extra: &[("gemm.mmq", "false")],
        },
        StagedCase {
            label: "q8_0_k32_only",
            dtype: DType::Q8_0,
            rows: 64,
            in_f: 288,
            out_f: 128,
            with_res: false,
            want_kernel_substr: "native_gemm_q8_0_srow",
            extra: &[],
        },
    ];

    let mut misses = Vec::new();
    for c in loud_cases {
        let &StagedCase {
            label,
            dtype,
            rows,
            in_f,
            out_f,
            with_res,
            want_kernel_substr,
            extra,
        } = c;
        let acts = loud_acts(rows, in_f);
        let res = with_res.then(|| res_vals(rows, out_f));
        let (g, binds, dst) = linear_shape_case(rows, in_f, out_f, dtype, acts.clone(), res);
        let want = exec_bytes(&cpu, &g, &binds, dst, rows * out_f);
        let vk = gpu_pinned(&row_pins(extra)).expect("device opened above");
        vk.record_precision();
        vk.op_phase(Phase::Prefill);
        let got = exec_bytes(&vk, &g, &binds, dst, rows * out_f);
        let report = vk.precision();
        let kernels = prefill_kernels(&report);
        if !ran_f16_row_scaled_gemm(&report) {
            misses.push(format!(
                "{label}: did not report Act::F16RowScaled on native_gemm (kernels: {kernels:?})"
            ));
        }
        if !kernels.iter().any(|k| k.contains(want_kernel_substr)) {
            misses.push(format!(
                "{label}: expected kernel containing `{want_kernel_substr}` (got {kernels:?})"
            ));
        }
        if !kernels.iter().any(|k| k.ends_with("_srow")) {
            misses.push(format!(
                "{label}: expected `_srow` kernel (got {kernels:?})"
            ));
        }
        let w = dequant_block(dtype, &binds[1].1).expect("dequant");
        let bounds: Vec<f64> = acts
            .chunks(in_f)
            .flat_map(|a| w.chunks(in_f).map(|w| dot_bound(a, w, F16_CASTS)))
            .collect();
        let errors = against_bounds(&got, &want, &bounds);
        let non_finite = got.iter().filter(|v| !v.is_finite()).count();
        println!(
            "act_scale=row staged {label}: error {:e} of bound, {:e} of top, {non_finite} non-finite, kernels={kernels:?}",
            errors.of_bound, errors.of_top
        );
        if non_finite > 0 {
            misses.push(format!("{label}: {non_finite} non-finite outputs"));
        } else if let Some(broken) = errors.broken() {
            misses.push(format!("{label}: {broken}"));
        }
    }

    // 2. Mixed loud + quiet rows on staged 64x64 (Q4_1), staged warp (Q5_0), and float coopmat
    //    (F16): loud row finite & in bounds, every quiet row bit-identical to act_scale=off.
    for &(label, dtype, out_f) in &[
        ("mixed_q4_1_64x64", DType::Q4_1, 64usize),
        ("mixed_q5_0_warp", DType::Q5_0, 128usize),
        ("mixed_f16_proj", DType::F16, 128usize),
    ] {
        let (rows, in_f, loud_row) = (64, 256, 17);
        let mut acts = quiet_acts(rows, in_f);
        for c in (0..in_f).step_by(32) {
            acts[loud_row * in_f + c] = LARGE;
        }
        let (g, binds, dst) = linear_shape_case(rows, in_f, out_f, dtype, acts.clone(), None);
        let want = exec_bytes(&cpu, &g, &binds, dst, rows * out_f);
        let vk_row = gpu_pinned(&row_pins(&[])).expect("device opened above");
        let got_row = exec_bytes(&vk_row, &g, &binds, dst, rows * out_f);
        let vk_off = gpu_pinned(&off_pins(&[])).expect("device opened above");
        let got_off = exec_bytes(&vk_off, &g, &binds, dst, rows * out_f);

        let w = dequant_block(dtype, &binds[1].1).expect("dequant");
        let loud_bounds: Vec<f64> = w
            .chunks(in_f)
            .map(|w| dot_bound(&acts[loud_row * in_f..(loud_row + 1) * in_f], w, F16_CASTS))
            .collect();
        let loud_got = &got_row[loud_row * out_f..(loud_row + 1) * out_f];
        let loud_want = &want[loud_row * out_f..(loud_row + 1) * out_f];
        let loud_errors = against_bounds(loud_got, loud_want, &loud_bounds);
        if loud_got.iter().any(|v| !v.is_finite()) {
            misses.push(format!("{label}: loud row had non-finite outputs"));
        } else if let Some(broken) = loud_errors.broken() {
            misses.push(format!("{label} loud row: {broken}"));
        }
        let quiet_diffs: usize = (0..rows)
            .filter(|&r| r != loud_row)
            .flat_map(|r| {
                let s = r * out_f;
                got_row[s..s + out_f]
                    .iter()
                    .zip(&got_off[s..s + out_f])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
            })
            .count();
        if quiet_diffs > 0 {
            misses.push(format!(
                "{label}: {quiet_diffs} quiet elements differed from act_scale=off"
            ));
        }
    }

    // 3. Normal quiet inputs (amax <= 65504.0): bit-identical between act_scale=row and off.
    for c in loud_cases {
        let &StagedCase {
            label,
            dtype,
            rows,
            in_f,
            out_f,
            with_res,
            extra,
            ..
        } = c;
        let acts = quiet_acts(rows, in_f);
        let res = with_res.then(|| res_vals(rows, out_f));
        let (g, binds, dst) = linear_shape_case(rows, in_f, out_f, dtype, acts, res);
        let vk_row = gpu_pinned(&row_pins(extra)).expect("device opened above");
        let got_row = exec_bytes(&vk_row, &g, &binds, dst, rows * out_f);
        let vk_off = gpu_pinned(&off_pins(extra)).expect("device opened above");
        let got_off = exec_bytes(&vk_off, &g, &binds, dst, rows * out_f);
        let diffs = got_row
            .iter()
            .zip(&got_off)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if diffs > 0 {
            misses.push(format!(
                "quiet_{label}: {diffs} elements differed between act_scale=row and act_scale=off"
            ));
        }
    }

    // 4. Memoization: two consecutive staged Linears sharing the same input dispatch
    //    `row_scale_f16` once (not twice).
    for dt in [DType::Q5_0, DType::F16] {
        let (rows, in_f, out_f) = (64, 256, 128);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, in_f], DType::F32));
        let w1 = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let w2 = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let y1 = g.internal(TensorDesc::new(vec![rows, out_f], DType::F32));
        let y2 = g.internal(TensorDesc::new(vec![rows, out_f], DType::F32));
        let out = g.output(TensorDesc::new(vec![rows, out_f], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w1,
            dst: y1,
            m: rows as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        g.push(Op::Linear {
            x,
            weight: w2,
            dst: y2,
            m: rows as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: y1,
            b: y2,
            dst: out,
            n: (rows * out_f) as u32,
        });
        let acts = loud_acts(rows, in_f);
        let binds = vec![
            (
                x,
                bytemuck::cast_slice(&acts).to_vec(),
                BufferUsage::Activations,
            ),
            (w1, weight_bytes(dt, out_f * in_f, 7), BufferUsage::Weights),
            (w2, weight_bytes(dt, out_f * in_f, 11), BufferUsage::Weights),
        ];
        let vk = gpu_pinned(&row_pins(&[])).expect("device opened above");
        vk.record_precision();
        vk.op_phase(Phase::Prefill);
        let got = exec_bytes(&vk, &g, &binds, out, rows * out_f);
        if got.iter().any(|v| !v.is_finite()) {
            misses.push(format!("memo_{dt:?}: non-finite output"));
        }
        let report = vk.precision();
        let row_scale_dispatches: u64 = report
            .prefill
            .dispatched
            .iter()
            .filter(|(site, _)| site.kernel == "row_scale_f16")
            .map(|(_, &n)| n)
            .sum();
        if row_scale_dispatches != 1 {
            misses.push(format!(
                "memo_{dt:?}: expected 1 row_scale_f16 dispatch across two sibling Linears, got {row_scale_dispatches}"
            ));
        }
    }

    assert!(misses.is_empty(), "{misses:#?}");
}
