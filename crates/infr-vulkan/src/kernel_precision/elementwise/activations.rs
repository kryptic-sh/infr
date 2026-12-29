//! The activation family.

use super::*;

// ─── activations ──────────────────────────────────────────────────────────────────────────────

/// Which gated activation a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ActKind {
    /// `Op::GatedAct` SiLU: `silu_mul`.
    Silu,
    /// The same with DeepSeek V4's pre-activation clamp: `silu_mul` with the clamp on.
    SiluClamped,
    /// `Op::GatedAct` SiLU with post-activation clamp: `silu_mul_post_clamp`.
    SiluPostClamped,
    /// `Op::GatedAct` GELU (tanh form): `gelu_mul`.
    Gelu,
    /// `Op::GatedAct` exact GELU (`erf`): `gelu_erf_mul`.
    GeluErf,
    /// `Op::GatedAct` sigmoid: `mul_sigmoid`.
    Sigmoid,
    /// `Op::GatedActFused` SiLU: `silu_mul_fused`.
    SiluFused,
    /// `Op::GatedActFused` SiLU with post-activation clamp: `silu_mul_fused_post_clamp`.
    SiluFusedPostClamped,
    /// `Op::GatedActFused` GELU: `gelu_mul_fused`.
    GeluFused,
    /// `Op::GatedActFused` exact GELU (`erf`): `gelu_erf_mul_fused`.
    GeluErfFused,
    /// `Op::GatedAct` squared ReLU: `relu2_mul`.
    ReluSquared,
    /// `Op::GatedActFused` squared ReLU: `relu2_mul_fused`.
    ReluSquaredFused,
    /// `Op::GatedAct` Situ: `situ_mul`.
    Situ,
    /// `Op::GatedActFused` Situ: `situ_mul_fused`.
    SituFused,
}

impl ActKind {
    pub(super) fn stems(self) -> &'static [&'static str] {
        match self {
            Self::Silu | Self::SiluClamped => &["silu_mul"],
            Self::SiluPostClamped => &["silu_mul_post_clamp"],
            Self::Gelu => &["gelu_mul"],
            Self::GeluErf => &["gelu_erf_mul"],
            Self::Sigmoid => &["mul_sigmoid"],
            Self::SiluFused => &["silu_mul_fused"],
            Self::SiluFusedPostClamped => &["silu_mul_fused_post_clamp"],
            Self::GeluFused => &["gelu_mul_fused"],
            Self::GeluErfFused => &["gelu_erf_mul_fused"],
            Self::ReluSquared => &["relu2_mul"],
            Self::ReluSquaredFused => &["relu2_mul_fused"],
            Self::Situ => &["situ_mul"],
            Self::SituFused => &["situ_mul_fused"],
        }
    }

    pub(super) fn act(self) -> Activation {
        match self {
            Self::Silu
            | Self::SiluClamped
            | Self::SiluPostClamped
            | Self::SiluFused
            | Self::SiluFusedPostClamped => Activation::Silu,
            Self::Gelu | Self::GeluFused => Activation::Gelu,
            Self::GeluErf | Self::GeluErfFused => Activation::GeluErf,
            Self::Sigmoid => Activation::Sigmoid,
            Self::ReluSquared | Self::ReluSquaredFused => Activation::ReluSquared,
            Self::Situ | Self::SituFused => Activation::Situ {
                beta: 20.0,
                linear_beta: 30.0,
            },
        }
    }

    pub(super) fn clamp(self) -> Option<SwigluClamp> {
        match self {
            Self::SiluClamped => Some(SwigluClamp::PreAct(ACT_CLAMP)),
            Self::SiluPostClamped | Self::SiluFusedPostClamped => {
                Some(SwigluClamp::PostAct(ACT_CLAMP))
            }
            _ => None,
        }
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

/// Squared ReLU times `u`, as the shaders compute it: `p = max(g, 0.0); p * p * u`, `u` exact.
/// The `max` is exact, which leaves the two products. Each is correctly rounded, and no shader
/// declares a rounding mode, so a device may return either neighbour of the exact product: a
/// relative error under `f32::EPSILON` each, in whichever order a compiler takes them.
/// [`Bounded::mul`]'s half ulp assumes round-to-nearest, and no larger term hides that here, so
/// the bound is composed from the two relative errors.
pub(super) fn relu_squared_mul(g: Bounded, u: Bounded) -> Bounded {
    let p = g.max(0.0).v;
    let v = p * p * u.v;
    let eps = f64::from(f32::EPSILON);
    Bounded {
        v,
        e: v.abs() * ((1.0 + eps) * (1.0 + eps) - 1.0),
    }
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
        ActKind::SiluFused
        | ActKind::SiluFusedPostClamped
        | ActKind::GeluFused
        | ActKind::GeluErfFused
        | ActKind::ReluSquaredFused
        | ActKind::SituFused => {
            let gu = f32_input(&mut g, 2 * n);
            g.push(Op::GatedActFused {
                gu,
                dst,
                rows: ACT_ROWS as u32,
                nff: ACT_NFF as u32,
                act: kind.act(),
                swiglu_clamp: kind.clamp(),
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
    clamp: Option<SwigluClamp>,
    gate: &[f32],
    up: &[f32],
) -> Vec<Bounded> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let (mut g, mut u) = (Bounded::exact(g), Bounded::exact(u));
            if let Some(SwigluClamp::PreAct(l)) = clamp {
                (g, u) = (g.min(l), u.clamp(-l, l));
            } else if let Some(SwigluClamp::PostAct(l)) = clamp {
                u = u.clamp(-l, l);
            }
            let a = match act {
                Activation::Silu => silu(g),
                Activation::Gelu => gelu(g),
                Activation::GeluErf => {
                    let v = f64::from(infr_core::math::gelu_erf(g.v as f32));
                    let e = 16.0 * v.abs() * f64::from(f32::EPSILON) + 1.0e-6;
                    Bounded { v, e }
                }
                // `mul_sigmoid.comp`: `a / (1 + exp(-g))`, `a` the up operand.
                Activation::Sigmoid => return u.div(Bounded::exact(1.0).add(g.neg().exp())),
                Activation::ReluSquared => return relu_squared_mul(g, u),
                Activation::SwigluOai => unreachable!("no Vulkan dense kernel computes SwigluOai"),
                Activation::Situ { beta, linear_beta } => {
                    let b = Bounded::exact(beta);
                    let gt = g
                        .div(b)
                        .clamp(-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG)
                        .tanh()
                        .mul(b)
                        .div(Bounded::exact(1.0).add(g.neg().exp()));
                    let ut = if linear_beta > 0.0 {
                        let lb = Bounded::exact(linear_beta);
                        u.div(lb)
                            .clamp(-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG)
                            .tanh()
                            .mul(lb)
                    } else {
                        u
                    };
                    return gt.mul(ut);
                }
            };
            let a = match clamp {
                Some(SwigluClamp::PostAct(l)) => a.min(l),
                _ => a,
            };
            a.mul(u)
        })
        .collect()
}

pub(super) fn activation_cases() -> Vec<Case> {
    use ActKind::*;
    [
        Silu,
        SiluClamped,
        SiluPostClamped,
        Gelu,
        GeluErf,
        Sigmoid,
        SiluFused,
        SiluFusedPostClamped,
        GeluFused,
        GeluErfFused,
        ReluSquared,
        ReluSquaredFused,
        Situ,
        SituFused,
    ]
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
