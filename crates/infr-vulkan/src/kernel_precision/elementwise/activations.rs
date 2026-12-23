//! The activation family.

use super::*;

// ─── activations ──────────────────────────────────────────────────────────────────────────────

/// Which gated activation a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ActKind {
    /// `Op::GatedAct` SiLU: `silu_mul`.
    Silu,
    /// The same with DeepSeek V4's clamp: `silu_mul` with the clamp on.
    SiluClamped,
    /// `Op::GatedAct` GELU (tanh form): `gelu_mul`.
    Gelu,
    /// `Op::GatedAct` sigmoid: `mul_sigmoid`.
    Sigmoid,
    /// `Op::GatedActFused` SiLU: `silu_mul_fused`.
    SiluFused,
    /// `Op::GatedActFused` GELU: `gelu_mul_fused`.
    GeluFused,
}

impl ActKind {
    pub(super) fn stems(self) -> &'static [&'static str] {
        match self {
            ActKind::Silu | ActKind::SiluClamped => &["silu_mul"],
            ActKind::Gelu => &["gelu_mul"],
            ActKind::Sigmoid => &["mul_sigmoid"],
            ActKind::SiluFused => &["silu_mul_fused"],
            ActKind::GeluFused => &["gelu_mul_fused"],
        }
    }

    pub(super) fn act(self) -> Activation {
        match self {
            ActKind::Silu | ActKind::SiluClamped | ActKind::SiluFused => Activation::Silu,
            ActKind::Gelu | ActKind::GeluFused => Activation::Gelu,
            ActKind::Sigmoid => Activation::Sigmoid,
        }
    }

    pub(super) fn clamp(self) -> Option<f32> {
        (self == ActKind::SiluClamped).then_some(ACT_CLAMP)
    }
}

/// The SwiGLU clamp of the clamped case: inside the gates' range, so both sides of it run.
const ACT_CLAMP: f32 = 7.0;

/// The gates' range: wide enough for the tails of each activation, narrow enough that `exp(-g)`
/// stays finite and normal.
const ACT_GATE: f32 = 20.0;

const ACT_ROWS: usize = 4;
const ACT_NFF: usize = 1024;

/// GELU's `√(2/π)` and cubic coefficient, as the shaders write them: GLSL float literals, so
/// rounded to f32.
pub(super) const GELU_K: f32 = 0.797_884_560_802_865_4_f64 as f32;
pub(super) const GELU_C: f32 = 0.044_715;

/// GELU (tanh form) as the shaders write it:
/// `0.5 * g * (1.0 + safe_tanh(K * (g + C * g * g * g)))`.
pub(super) fn gelu(g: Bounded) -> Bounded {
    let c = Bounded::exact(GELU_C);
    let inner = g.add(c.mul(g).mul(g).mul(g));
    let t = Bounded::exact(GELU_K)
        .mul(inner)
        .clamp(-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG)
        .tanh();
    Bounded::exact(0.5).mul(g).mul(Bounded::exact(1.0).add(t))
}

/// The gate and up operands of an activation case.
pub(super) fn act_inputs(seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Lcg::new(seed);
    let n = ACT_ROWS * ACT_NFF;
    let gate = (0..n)
        .map(|_| uniform(&mut rng, -ACT_GATE, ACT_GATE))
        .collect();
    (gate, spread(&mut rng, n, 4.0))
}

/// Run an activation case of kind `kind`.
pub(super) fn run_act(be: &VulkanBackend, kind: ActKind, gate: &[f32], up: &[f32]) -> Vec<f32> {
    let n = ACT_ROWS * ACT_NFF;
    let mut g = Graph::new();
    let dst = f32_output(&mut g, n);
    match kind {
        ActKind::SiluFused | ActKind::GeluFused => {
            let gu = f32_input(&mut g, 2 * n);
            g.push(Op::GatedActFused {
                gu,
                dst,
                rows: ACT_ROWS as u32,
                nff: ACT_NFF as u32,
                act: kind.act(),
                swiglu_clamp: None,
            });
            let packed: Vec<f32> = gate
                .chunks(ACT_NFF)
                .zip(up.chunks(ACT_NFF))
                .flat_map(|(g, u)| g.iter().chain(u).copied())
                .collect();
            run(be, &g, &[(gu, bytes(&packed))], dst, n)
        }
        _ => {
            let (gt, ut) = (f32_input(&mut g, n), f32_input(&mut g, n));
            g.push(Op::GatedAct {
                gate: gt,
                up: ut,
                dst,
                rows: ACT_ROWS as u32,
                nff: ACT_NFF as u32,
                act: kind.act(),
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp: kind.clamp(),
            });
            run(be, &g, &[(gt, bytes(gate)), (ut, bytes(up))], dst, n)
        }
    }
}

/// The reference of an activation of `act` (clamped at `clamp`) over the gates and ups.
pub(super) fn act_reference(
    act: Activation,
    clamp: Option<f32>,
    gate: &[f32],
    up: &[f32],
) -> Vec<Bounded> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let (mut g, mut u) = (Bounded::exact(g), Bounded::exact(u));
            if let Some(l) = clamp {
                (g, u) = (g.min(l), u.clamp(-l, l));
            }
            match act {
                Activation::Silu => silu(g).mul(u),
                Activation::Gelu => gelu(g).mul(u),
                // `mul_sigmoid.comp`: `a / (1 + exp(-g))`, `a` the up operand.
                Activation::Sigmoid => u.div(Bounded::exact(1.0).add(g.neg().exp())),
            }
        })
        .collect()
}

pub(super) fn activation_cases() -> Vec<Case> {
    use ActKind::*;
    [Silu, SiluClamped, Gelu, Sigmoid, SiluFused, GeluFused]
        .into_iter()
        .map(|kind| Case {
            family: "activation",
            label: format!("{kind:?} rows={ACT_ROWS} nff={ACT_NFF}"),
            stems: kind.stems(),
            tune: &[],
            run: Box::new(move |be| {
                let (gate, up) = act_inputs(0xac7);
                let got = run_act(be, kind, &gate, &up);
                let want = act_reference(kind.act(), kind.clamp(), &gate, &up);
                Outcome {
                    got,
                    mag: own_mag(&want),
                    want,
                    floor: None,
                    conforming: None,
                    row_sums: None,
                }
            }),
        })
        .collect()
}
