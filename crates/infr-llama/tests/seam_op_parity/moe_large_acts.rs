//! Expert activations near 1e5 through the down projection, past f16's largest finite value
//! (65504): llama.cpp's commit 0a8b29a6 reports a Mistral Small 4 layer reaching them.

use super::*;

const NE: usize = 256;
const NFF: usize = 256;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
/// The activation the loud outputs reach, about.
const LARGE: f32 = 1e5;
/// The bound on the max error against the f32 reference, relative to its largest output: what
/// int8 activations cost on these patterns is far below it.
const MAX_REL: f32 = 2e-2;

/// A tensor's handle, bytes and buffer usage, as `exec_bytes` takes them.
type Binding = (TensorId, Vec<u8>, BufferUsage);

/// Which of an expert's activations reach [`LARGE`].
#[derive(Clone, Copy, Debug)]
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

/// The down banks whose kernels read the f16 block sum (`MOE_MMQ_SACT_DTYPES`), and `Q8_0`, which
/// does not.
const DOWN_DTYPES: [DType; 5] = [
    DType::Q4K,
    DType::Q5K,
    DType::Q4_1,
    DType::Q5_1,
    DType::Q8_0,
];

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

/// What `be` misses the reference by, relative to its largest output; `None` within bounds.
fn miss(be: &dyn Backend, rows: usize, pattern: Pattern, down_dtype: DType) -> Option<String> {
    let want = reference(rows, pattern, down_dtype);
    let (g, binds, dst) = large_case(rows, pattern, down_dtype);
    let got = exec_bytes(be, &g, &binds, dst, rows * NE);
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel = maxerr(&got, &want) / top;
    let non_finite = got.iter().filter(|v| !v.is_finite()).count();
    println!(
        "large acts {down_dtype:?} {pattern:?} rows={rows}: max err {rel:e} of {top:e}, \
         {non_finite} non-finite"
    );
    (rel.is_nan() || rel > MAX_REL).then(|| {
        format!("{down_dtype:?} {pattern:?} rows={rows}: {rel:e}, {non_finite} non-finite")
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
