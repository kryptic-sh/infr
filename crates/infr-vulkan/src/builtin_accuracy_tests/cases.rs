//! What is measured: each expression with its references and candidates, the argument domains and
//! where they come from, and the seeded samples of the expressions of several arguments.

use super::host;
use infr_core::math;
use std::sync::{Arc, LazyLock};

/// Seeded samples per two-argument class.
pub(super) const SAMPLES: usize = 1 << 22;

/// An input: up to three arguments.
pub(super) type Args = [f32; 3];

pub(super) type Reference<'a> = Box<dyn Fn(Args) -> f32 + Sync + 'a>;

/// The exact value, in `f64`.
pub(super) type Exact<'a> = Box<dyn Fn(Args) -> f64 + Sync + 'a>;

/// How far a built-in may be from the exact value. Where the input or the correctly rounded
/// result is subnormal nothing is asserted: a driver may flush.
#[derive(Clone, Copy)]
pub(super) enum Bound {
    /// Vulkan's ulp bound, as a function of the first argument.
    Ulp(fn(f32) -> f64),
    /// [`EXP`]'s rule.
    Exp,
    /// An absolute error.
    Absolute(f64),
    /// A composite expression: Vulkan states no bound for one.
    None,
}

/// Vulkan's bounds ("Precision and Operation of SPIR-V Instructions"). `/`: 2.5 ulp for a
/// divisor in [2^-126, 2^126].
pub(super) const DIVIDE_ULP: Bound = Bound::Ulp(|_| 2.5);
/// `inversesqrt`: 2 ulp.
pub(super) const RSQRT_ULP: Bound = Bound::Ulp(|_| 2.0);
/// `sqrt` is "inherited from 1.0 / inversesqrt": inversesqrt's 2 ulp, which the quotient can
/// see as 4 of its own across a binade, plus `/`'s 2.5.
pub(super) const SQRT_ULP: Bound = Bound::Ulp(|_| 6.5);
/// `exp`: 3 + 2|x| ulp. The figure grows without limit, so by itself it would pass any result
/// far enough out, and the test adds rules of its own for the two ends of binary32:
/// - where the exact value is `2^128` or more, +inf and the largest finite value pass, and so
///   does a finite result the ulp allowance reaches from the exact value (just past the edge);
/// - 0 and every value up to the smallest normal pass where the ulp allowance reaches below the
///   smallest normal from the exact value, since a driver may flush what Vulkan allows there;
/// - where the correctly rounded value is 0, only a result in that range passes.
pub(super) const EXP: Bound = Bound::Exp;
/// `log` on [0.5, 2.0]: an absolute error below 2^-21.
pub(super) const LOG_ABS: Bound = Bound::Absolute(1.0 / (1u64 << 21) as f64);
/// `tanh` is "inherited from sinh / cosh", which gives no figure near zero. This is the test's
/// own limit, not Vulkan's: what a driver's exp form (3 + 2|x| ulp per exp, |x| <= 10) stays
/// well inside.
pub(super) const TANH_ABS: Bound = Bound::Absolute(1.0 / (1u64 << 14) as f64);

/// A measured expression with what it is compared with.
pub(super) struct Case<'a> {
    pub(super) name: String,
    /// GLSL over `a`, `b`, `c` and the push constants: `[0]` is measured, the rest are the
    /// candidates the GPU computes itself. Each is a pipeline of its own ([`super::gpu`]).
    pub(super) exprs: Vec<(&'static str, String)>,
    /// The correctly rounded result (a composite: every step correctly rounded).
    pub(super) want: Reference<'a>,
    /// For the ulp error and the bound.
    pub(super) exact: Option<Exact<'a>>,
    pub(super) bound: Bound,
    /// The candidates the host computes, beside `want` itself.
    pub(super) host: Vec<(&'static str, Reference<'a>)>,
}

impl Case<'_> {
    /// The GPU's candidates and the host's.
    pub(super) fn candidates(&self) -> usize {
        self.exprs.len() - 1 + self.host.len()
    }
}

/// A run of consecutive bit patterns, both ends included.
#[derive(Clone, Copy)]
pub(super) struct Range {
    pub(super) lo: u32,
    pub(super) hi: u32,
}

impl Range {
    pub(super) const fn new(lo: u32, hi: u32) -> Self {
        Self { lo, hi }
    }

    /// The values from `lo` to `hi`, and their negatives.
    pub(super) fn both_signs(lo: f32, hi: f32) -> [Self; 2] {
        let r = Self::new(lo.to_bits(), hi.to_bits());
        [r, Self::new(r.lo | 0x8000_0000, r.hi | 0x8000_0000)]
    }

    pub(super) fn len(&self) -> u64 {
        u64::from(self.hi - self.lo) + 1
    }
}

pub(super) fn count(ranges: &[Range]) -> u64 {
    ranges.iter().map(Range::len).sum()
}

pub(super) const MIN_NORMAL: u32 = 0x0080_0000;
pub(super) const MAX_FINITE: u32 = 0x7f7f_ffff;
pub(super) const INF: u32 = 0x7f80_0000;
pub(super) const SIGN: u32 = 0x8000_0000;

/// Every non-NaN binary32: `exp`'s argument is any activation (`exp(-g)` of SiLU and the gates)
/// or any difference (`exp(s - m)`, `-1e30` for a masked score).
pub(super) const EXP_DOMAIN: [Range; 2] = [Range::new(0, INF), Range::new(SIGN, SIGN | INF)];

/// DeltaNet's softplus: `log(1.0 + e)` with `e = exp(-abs(z))` in [0, 1]. The router's softplus
/// gating (`moe_topk`) and `attn_temp` take `log` past 2, and are not measured.
pub(super) const LOG_DOMAIN: [Range; 1] = [Range::new(0x3f80_0000, 0x4000_0000)];

/// The square roots' arguments: sums of squares plus a positive epsilon. The positive
/// subnormals and then every positive normal; no range is left to an argument about binades.
pub(super) const ROOT_DOMAIN: [Range; 2] = [
    Range::new(1, MIN_NORMAL - 1),
    Range::new(MIN_NORMAL, MAX_FINITE),
];

/// `safe_tanh` clamps its argument to [-10, 10], so every argument it hands `tanh` is in there.
pub(super) fn tanh_domain() -> [Range; 2] {
    Range::both_signs(0.0, 10.0)
}

/// The composites of one argument: |x| in [2^-12, 2^7). Above it `exp(-x)` is under 2^-184 or
/// over 2^128. The lower end is chosen for cost, not derived: smaller arguments are not measured.
pub(super) fn composite_domain() -> [Range; 2] {
    Range::both_signs(2f32.powi(-12), 128f32.next_down())
}

/// The numerators of a fixed divisor: every mantissa, in [1, 2), in [-2, -1) and at 2^-60 and
/// 2^60. A quotient's rounding does not depend on the binade, the driver's is measured in four.
pub(super) fn numerator_domain() -> Vec<Range> {
    [1.0f32, -1.0, 2f32.powi(-60), 2f32.powi(60)]
        .into_iter()
        .map(|v| Range::new(v.to_bits(), v.to_bits() + MIN_NORMAL - 1))
        .collect()
}

/// The divisors `float(pc.dim)` takes in the norms (model widths and head widths, the powers of
/// two among them included).
pub(super) const DIMS: [u32; 31] = [
    64, 80, 96, 128, 192, 256, 384, 512, 640, 768, 896, 960, 1024, 1152, 1280, 1536, 1792, 2048,
    2304, 2560, 2816, 3072, 3584, 3840, 4096, 4608, 5120, 5376, 6144, 7168, 8192,
];

/// The logit and attention softcaps of gemma2, `softcap.comp`'s `x / pc.cap`.
pub(super) const CAPS: [f32; 2] = [30.0, 50.0];

pub(super) fn random_bits(rng: &mut rngr::Lcg64) -> u32 {
    (rng.next_u64() >> 24) as u32
}

/// A normal value with a random mantissa, sign, and an exponent in [-`spread`, `spread`].
pub(super) fn random_value(rng: &mut rngr::Lcg64, spread: u32) -> f32 {
    let bits = random_bits(rng);
    let exponent = 127 - spread + (rng.next_u64() >> 24) as u32 % (2 * spread + 1);
    f32::from_bits((bits & (SIGN | 0x007f_ffff)) | (exponent << 23))
}

/// The inverse of the odd `b` modulo 2^64 (Newton's iteration).
pub(super) fn inverse(b: u64) -> u64 {
    let mut x = 1u64;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(b.wrapping_mul(x)));
    }
    x
}

/// `a, b` whose quotient is as close to a rounding midpoint as 24-bit operands allow: with `B`
/// odd, `M` an odd 25-bit integer with `M·B ≡ ∓1 (mod 2^s)` gives `A = (M·B ± 1) / 2^s`, so
/// `A / B = M·2^-s ± 1 / (B·2^s)`, a midpoint of [1, 2) for `s = 24` (`a > b`) and of
/// [0.5, 1) for `s = 25` (`a < b`). Both signs of both operands.
pub(super) fn near_midpoint(rng: &mut rngr::Lcg64) -> Args {
    loop {
        let b = (1u64 << 23) | (rng.next_u64() >> 40) | 1;
        let r: u64 = if rng.next_u64() >> 63 == 1 {
            1
        } else {
            u64::MAX
        };
        let s = 24 + (rng.next_u64() >> 63);
        // M·B + r ≡ 0, so M ≡ -r·B^-1.
        let residue = r.wrapping_neg().wrapping_mul(inverse(b)) & ((1u64 << s) - 1);
        let m = if s == 24 {
            residue + (1 << 24)
        } else {
            residue
        };
        let a = m.wrapping_mul(b).wrapping_add(r) >> s;
        if (1 << 24..1 << 25).contains(&m) && a < (1 << 24) {
            let signs = rng.next_u64() >> 62;
            let signed = |v: u64, bit: u64| {
                if signs & bit == 0 {
                    v as f32
                } else {
                    -(v as f32)
                }
            };
            return [signed(a, 1), signed(b, 2), 0.0];
        }
    }
}

/// `a, b` with `a / b` exact: two 12-bit factors.
pub(super) fn exact_quotient(rng: &mut rngr::Lcg64) -> Args {
    let b = (rng.next_u64() >> 52) as u32 | 1;
    let q = (rng.next_u64() >> 52) as u32 | 1;
    [(b * q) as f32, b as f32, 0.0]
}

/// A divisor at most 15 steps from a power of two.
pub(super) fn near_power_of_two(rng: &mut rngr::Lcg64) -> Args {
    let power = random_value(rng, 40).to_bits() & !0x007f_ffff;
    let step = (rng.next_u64() >> 60) as u32;
    let b = if rng.next_u64() >> 63 == 1 {
        power + step
    } else {
        power - step
    };
    [random_value(rng, 40), f32::from_bits(b), 0.0]
}

pub(super) type Class = (&'static str, fn(&mut rngr::Lcg64) -> Args);

/// The classes of two free arguments, by name: every operand and quotient normal.
pub(super) fn divide_classes() -> Vec<Class> {
    vec![
        ("random", |r| {
            [random_value(r, 60), random_value(r, 60), 0.0]
        }),
        ("next to a midpoint", near_midpoint),
        ("exact quotient", exact_quotient),
        ("divisor near a power of two", near_power_of_two),
        // A denominator of the sigmoid and softmax shapes, 1 + e in (1, 2].
        ("divisor in (1, 2]", |r| {
            let b = f32::from_bits(0x3f80_0001 + (random_bits(r) & 0x007f_ffff));
            [random_value(r, 30), b, 0.0]
        }),
        // ... and past it: 1 + exp(-g) for negative g.
        ("divisor in [2, 2^64)", |r| {
            let exponent = 128 + (r.next_u64() >> 24) as u32 % 63;
            let b = f32::from_bits((random_bits(r) & 0x007f_ffff) | (exponent << 23));
            [random_value(r, 30), b, 0.0]
        }),
    ]
}

pub(super) fn samples(seed: u64, n: usize, f: impl Fn(&mut rngr::Lcg64) -> Args) -> Vec<Args> {
    let mut rng = rngr::Lcg64::new(seed);
    (0..n).map(|_| f(&mut rng)).collect()
}

/// Inputs made when first read, and held by the cases that share them.
pub(super) type Set = Arc<LazyLock<Vec<Args>, Box<dyn FnOnce() -> Vec<Args> + Send>>>;

fn lazy(make: impl FnOnce() -> Vec<Args> + Send + 'static) -> Set {
    Arc::new(LazyLock::new(Box::new(make)))
}

// ─── the cases ────────────────────────────────────────────────────────────────────────────────

/// A candidate of the first argument.
pub(super) fn of_x<'a>(f: impl Fn(f32) -> f32 + Sync + 'a) -> Reference<'a> {
    Box::new(move |a: Args| f(a[0]))
}

pub(super) fn glsl(exprs: &[(&'static str, &str)]) -> Vec<(&'static str, String)> {
    exprs.iter().map(|(n, e)| (*n, (*e).to_string())).collect()
}

/// `exp(x)` as `exp2` of `x·log2(e)`: the multiply rounded to binary32, as a driver that lowers
/// `exp` that way does it, or kept in `f64`. `exp2` here is `math::powf(2, ·)`, correctly
/// rounded on every input tested but not proven.
pub(super) fn exp_case<'a>() -> Case<'a> {
    Case {
        name: "exp".into(),
        exprs: glsl(&[
            ("exp(x)", "exp(a)"),
            (
                "exp2(x * log2(e)), the driver's exp2",
                "exp2(probe_opaque(a * 1.4426950408889634))",
            ),
        ]),
        want: of_x(math::exp),
        exact: Some(Box::new(|a: Args| f64::from(a[0]).exp())),
        bound: EXP,
        host: vec![
            (
                "correctly rounded exp2 of x * log2(e) rounded",
                of_x(|x| math::powf(2.0, x * std::f32::consts::LOG2_E)),
            ),
            (
                "correctly rounded exp2 of x * log2(e) kept in f64",
                of_x(|x| (f64::from(x) * std::f64::consts::LOG2_E).exp2() as f32),
            ),
        ],
    }
}

pub(super) fn log_case<'a>() -> Case<'a> {
    Case {
        name: "log".into(),
        exprs: glsl(&[
            ("log(x)", "log(a)"),
            (
                "log2(x) * ln(2), the driver's log2",
                "probe_opaque(log2(a)) * 0.6931471805599453",
            ),
        ]),
        want: of_x(math::ln),
        exact: Some(Box::new(|a: Args| f64::from(a[0]).ln())),
        bound: LOG_ABS,
        host: Vec::new(),
    }
}

pub(super) fn sqrt_case<'a>() -> Case<'a> {
    Case {
        name: "sqrt".into(),
        exprs: glsl(&[
            ("sqrt(x)", "sqrt(a)"),
            (
                "x * inversesqrt(x), the driver's",
                "a * probe_opaque(inversesqrt(a))",
            ),
            (
                "1.0 / inversesqrt(x), the driver's",
                "1.0 / probe_opaque(inversesqrt(a))",
            ),
        ]),
        want: of_x(f32::sqrt),
        exact: Some(Box::new(|a: Args| f64::from(a[0]).sqrt())),
        bound: SQRT_ULP,
        host: vec![(
            "x * correctly rounded inversesqrt",
            of_x(|x| x * host::rsqrt(x)),
        )],
    }
}

pub(super) fn rsqrt_case<'a>() -> Case<'a> {
    Case {
        name: "inversesqrt".into(),
        exprs: glsl(&[
            ("inversesqrt(x)", "inversesqrt(a)"),
            ("1.0 / sqrt(x), the driver's", "1.0 / probe_opaque(sqrt(a))"),
        ]),
        want: of_x(host::rsqrt),
        exact: Some(Box::new(|a: Args| 1.0 / f64::from(a[0]).sqrt())),
        bound: RSQRT_ULP,
        host: vec![("1.0 / sqrt(x), each rounded", of_x(|x| 1.0 / x.sqrt()))],
    }
}

/// `tanh` of the clamped argument. The exp forms are guesses at a driver's lowering, computed
/// with its own `exp`.
pub(super) fn tanh_case<'a>() -> Case<'a> {
    let of_exp = "(probe_opaque(exp(a)) - probe_opaque(exp(-a))) \
                  / (probe_opaque(exp(a)) + probe_opaque(exp(-a)))";
    let signed = format!(
        "uintBitsToFloat(floatBitsToUint(abs({of_exp})) | (floatBitsToUint(a) & 0x80000000u))"
    );
    Case {
        name: "safe_tanh".into(),
        exprs: glsl(&[
            ("safe_tanh(x)", "safe_tanh(a)"),
            ("(exp(x) - exp(-x)) / (exp(x) + exp(-x)) (a guess)", of_exp),
            (
                "(exp(x) - exp(-x)) / (exp(x) + exp(-x)) with the sign of x (a guess)",
                &signed,
            ),
            (
                "1 - 2 / (exp(2x) + 1) (a guess)",
                "1.0 - 2.0 / (probe_opaque(exp(2.0 * a)) + 1.0)",
            ),
        ]),
        want: of_x(math::tanh),
        exact: Some(Box::new(|a: Args| f64::from(a[0]).tanh())),
        bound: TANH_ABS,
        host: Vec::new(),
    }
}

/// `x / d` for a fixed divisor `d`, written `expr` in the shader.
pub(super) fn fixed_divisor_case<'a>(name: String, expr: &str, d: f32) -> Case<'a> {
    let reciprocal = 1.0 / d;
    Case {
        name,
        exprs: vec![
            ("x / d", format!("a / {expr}")),
            (
                "x * (1.0 / d), the driver's reciprocal",
                format!("a * probe_opaque(1.0 / {expr})"),
            ),
        ],
        want: Box::new(move |a: Args| a[0] / d),
        exact: Some(Box::new(move |a: Args| f64::from(a[0]) / f64::from(d))),
        bound: DIVIDE_ULP,
        host: vec![(
            "x * correctly rounded 1/d",
            Box::new(move |a: Args| a[0] * reciprocal),
        )],
    }
}

/// `1.0 / x`.
pub(super) fn reciprocal_case<'a>() -> Case<'a> {
    Case {
        name: "1.0 / x".into(),
        exprs: glsl(&[("1.0 / x", "1.0 / a")]),
        want: of_x(|x| 1.0 / x),
        exact: Some(Box::new(|a: Args| 1.0 / f64::from(a[0]))),
        bound: DIVIDE_ULP,
        host: Vec::new(),
    }
}

pub(super) fn free_divide_case<'a>() -> Case<'a> {
    Case {
        name: "a / b".into(),
        exprs: glsl(&[
            ("a / b", "a / b"),
            (
                "a * (1.0 / b), the driver's reciprocal",
                "a * probe_opaque(1.0 / b)",
            ),
        ]),
        want: Box::new(|a: Args| a[0] / a[1]),
        exact: Some(Box::new(|a: Args| f64::from(a[0]) / f64::from(a[1]))),
        bound: DIVIDE_ULP,
        host: vec![(
            "a * correctly rounded 1/b",
            Box::new(|a: Args| a[0] * (1.0 / a[1])),
        )],
    }
}

/// A whole expression the kernels write, beside the same one with every step kept apart
/// (`probe_opaque`), so that a fold or a fused multiply-add shows as a difference between them.
/// Each of the two is a pipeline of its own: in one shader they would share a product or a
/// quotient, and a driver does not fuse one with two uses.
pub(super) fn composite<'a>(
    name: &str,
    whole: &str,
    apart: &str,
    want: impl Fn(Args) -> f32 + Sync + 'a,
) -> Case<'a> {
    Case {
        name: name.into(),
        exprs: vec![
            ("as written", whole.to_string()),
            ("the same built-ins, one step at a time", apart.to_string()),
        ],
        want: Box::new(want),
        exact: None,
        bound: Bound::None,
        host: Vec::new(),
    }
}

/// `gelu_pytorch_tanh`'s constant and cube coefficient, as `silu_mul.comp` writes them.
pub(super) const GELU_SCALE: f32 = 0.797_884_6;
pub(super) const GELU_CUBE: f32 = 0.044715;

/// The composites of one argument, with their push constants.
pub(super) fn composites_of_one<'a>() -> Vec<(Case<'a>, Push)> {
    let none = Push::default();
    let cap = CAPS[0];
    vec![
        (
            composite(
                "SiLU, x / (1.0 + exp(-x))",
                "a / (1.0 + exp(-a))",
                "probe_opaque(a / probe_opaque(1.0 + probe_opaque(exp(-a))))",
                |a| a[0] / (1.0 + math::exp(-a[0])),
            ),
            none,
        ),
        (
            composite(
                "sigmoid, 1.0 / (1.0 + exp(-x))",
                "1.0 / (1.0 + exp(-a))",
                "probe_opaque(1.0 / probe_opaque(1.0 + probe_opaque(exp(-a))))",
                |a| 1.0 / (1.0 + math::exp(-a[0])),
            ),
            none,
        ),
        (
            composite(
                "softplus, max(x, 0.0) + log(1.0 + exp(-abs(x)))",
                "max(a, 0.0) + log(1.0 + exp(-abs(a)))",
                "probe_opaque(max(a, 0.0) + probe_opaque(log(probe_opaque(1.0 + \
                 probe_opaque(exp(-abs(a)))))))",
                |a| a[0].max(0.0) + math::ln(1.0 + math::exp(-a[0].abs())),
            ),
            none,
        ),
        (
            composite(
                "GELU gate",
                "0.5 * a * (1.0 + safe_tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)))",
                "probe_opaque(probe_opaque(0.5 * a) * probe_opaque(1.0 + probe_opaque(safe_tanh(\
                 probe_opaque(0.7978845608028654 * probe_opaque(a + probe_opaque(probe_opaque(\
                 probe_opaque(0.044715 * a) * a) * a)))))))",
                |a| {
                    let x = a[0];
                    let inner = GELU_SCALE * (x + GELU_CUBE * x * x * x);
                    0.5 * x * (1.0 + math::tanh(inner.clamp(-10.0, 10.0)))
                },
            ),
            none,
        ),
        (
            composite(
                "softcap, cap * safe_tanh(x / cap)",
                "pc.fp * safe_tanh(a / pc.fp)",
                "probe_opaque(pc.fp * probe_opaque(safe_tanh(probe_opaque(a / pc.fp))))",
                move |a| cap * math::tanh((a[0] / cap).clamp(-10.0, 10.0)),
            ),
            Push { ip: 0, fp: cap },
        ),
    ]
}

/// A composite of more than one argument with its inputs.
pub(super) struct Sampled<'a> {
    pub(super) case: Case<'a>,
    pub(super) inputs: Set,
    pub(super) push: Push,
    /// The number of inputs where the set is not a sample: else the count it was asked for.
    pub(super) fixed: Option<u64>,
}

/// The head width DeltaNet's `qscale` is measured at.
pub(super) const DELTA_KD: f32 = 128.0;

/// The norms' epsilon where the GGUF states none (`infr-llama`'s `rms_eps`): 1e-5, and 1e-6 for
/// qwen35. A GGUF states its own. DeltaNet's kernels are pushed 1e-6 whatever it says.
pub(super) const EPS_DEFAULT: f32 = 1e-5;
pub(super) const EPS_SMALL: f32 = 1e-6;

/// The widths the norm scale is measured at with [`EPS_SMALL`]: head and model widths, powers
/// of two and not. With [`EPS_DEFAULT`] it is measured at every width of [`DIMS`].
pub(super) const SMALL_EPS_DIMS: [u32; 5] = [128, 256, 640, 1024, 2560];

/// A positive value, as a sum of squares is.
fn positive(rng: &mut rngr::Lcg64) -> f32 {
    random_value(rng, 20).abs()
}

/// The sampled composites, with `n` draws to a sampled set.
pub(super) fn composites_sampled<'a>(n: usize) -> Vec<Sampled<'a>> {
    let eps = EPS_SMALL;
    let push = Push { ip: 0, fp: eps };
    let qscale = 1.0 / DELTA_KD.sqrt();
    // DeltaNet's kernels push `qscale` beside `eps`.
    let delta = Push {
        ip: qscale.to_bits(),
        fp: eps,
    };
    let sampled = |case, seed: u64, draw: fn(&mut rngr::Lcg64) -> Args, push| Sampled {
        case,
        inputs: lazy(move || samples(seed, n, draw)),
        push,
        fixed: None,
    };
    let mut out = vec![
        sampled(
            composite(
                "mul_sigmoid, a / (1.0 + exp(-g))",
                "a / (1.0 + exp(-b))",
                "probe_opaque(a / probe_opaque(1.0 + probe_opaque(exp(-b))))",
                |a| a[0] / (1.0 + math::exp(-a[1])),
            ),
            1,
            |r| [random_value(r, 20), random_value(r, 6), 0.0],
            push,
        ),
        sampled(
            composite(
                "DeltaNet 1.0 / sqrt(s + eps)",
                "1.0 / sqrt(a + pc.fp)",
                "probe_opaque(1.0 / probe_opaque(sqrt(probe_opaque(a + pc.fp))))",
                move |a| 1.0 / (a[0] + eps).sqrt(),
            ),
            3,
            |r| [positive(r), 0.0, 0.0],
            push,
        ),
        sampled(
            composite(
                "DeltaNet qscale / sqrt(s + eps)",
                "uintBitsToFloat(pc.ip) / sqrt(a + pc.fp)",
                "probe_opaque(uintBitsToFloat(pc.ip) / probe_opaque(sqrt(probe_opaque(a + \
                 pc.fp))))",
                move |a| qscale / (a[0] + eps).sqrt(),
            ),
            6,
            |r| [positive(r), 0.0, 0.0],
            delta,
        ),
        sampled(
            composite(
                "DeltaNet q / sqrt(s + eps) * qscale",
                "a / sqrt(b + pc.fp) * uintBitsToFloat(pc.ip)",
                "probe_opaque(probe_opaque(a / probe_opaque(sqrt(probe_opaque(b + pc.fp)))) * \
                 uintBitsToFloat(pc.ip))",
                move |a| a[0] / (a[1] + eps).sqrt() * qscale,
            ),
            4,
            |r| [random_value(r, 20), positive(r), 0.0],
            delta,
        ),
        sampled(
            composite(
                "softmax exp(x * scale - m)",
                "exp(a * b - c)",
                "probe_opaque(exp(probe_opaque(probe_opaque(a * b) - c)))",
                |a| math::exp(a[0] * a[1] - a[2]),
            ),
            5,
            |r| {
                let (x, scale) = (random_value(r, 5), random_value(r, 3).abs());
                // A maximum at or a little above the score.
                let above = random_value(r, 3).abs();
                [x, scale, x * scale + above]
            },
            push,
        ),
        Sampled {
            case: composite(
                "attention scale, 1.0 / sqrt(float(hd))",
                "1.0 / sqrt(a)",
                "probe_opaque(1.0 / probe_opaque(sqrt(a)))",
                |a| 1.0 / a[0].sqrt(),
            ),
            inputs: lazy(|| (1..=4096u32).map(|hd| [hd as f32, 0.0, 0.0]).collect()),
            push,
            fixed: Some(4096),
        },
    ];
    // The norms' scale, with the width and the epsilon pushed: `rmsnorm.comp`'s expression without
    // the `precise` it puts on the mean, which a composite's expression cannot carry. Over one set
    // of sums.
    let sums = lazy(move || samples(2, n, |r| [positive(r), 0.0, 0.0]));
    let widths = DIMS
        .iter()
        .map(|&dim| (dim, EPS_DEFAULT))
        .chain(SMALL_EPS_DIMS.iter().map(|&dim| (dim, EPS_SMALL)));
    out.extend(widths.map(|(dim, eps)| {
        let d = dim as f32;
        Sampled {
            case: composite(
                &format!("norm scale, inversesqrt(tot / float({dim}) + {eps:e})"),
                "inversesqrt(a / float(pc.ip) + pc.fp)",
                "probe_opaque(inversesqrt(probe_opaque(probe_opaque(a / float(pc.ip)) + \
                 pc.fp)))",
                move |a| host::rsqrt(a[0] / d + eps),
            ),
            inputs: Arc::clone(&sums),
            push: Push { ip: dim, fp: eps },
            fixed: None,
        }
    }));
    out
}

/// Specials and seeded values of `ranges`, plus `more`.
pub(super) fn position_values(ranges: &[Range], more: &[f32]) -> Vec<f32> {
    let mut rng = rngr::Lcg64::new(41);
    let mut out = more.to_vec();
    for r in ranges {
        out.extend([r.lo, r.hi].map(f32::from_bits));
        out.extend((0..1000).map(|_| {
            let at = (rng.next_u64() >> 16) % r.len();
            f32::from_bits(r.lo + at as u32)
        }));
    }
    out
}

/// The probe's push constants a case sets: `pc.ip` and `pc.fp`.
#[derive(Clone, Copy, Default)]
pub(super) struct Push {
    pub(super) ip: u32,
    pub(super) fp: f32,
}

impl Push {
    pub(super) fn bytes(self, n: u32, base: u32, rot: u32) -> [u8; 20] {
        let mut out = [0u8; 20];
        for (word, v) in out
            .chunks_mut(4)
            .zip([n, base, self.ip, self.fp.to_bits(), rot])
        {
            word.copy_from_slice(&v.to_ne_bytes());
        }
        out
    }
}
