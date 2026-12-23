//! The spec's allowances and [`Bounded`], an f64 reference value that carries the bound of the
//! kernel's f32 result.

use super::*;

/// A correctly rounded `+`, `-` or `*`: half an ulp of the result.
pub(super) const ROUNDED_ULPS: f64 = 0.5;

/// The Vulkan spec's precision of `x / y` (for `|y|` in `[2^-126, 2^126]`).
pub(super) const DIV_ULPS: f64 = 2.5;

/// The Vulkan spec's precision of `inversesqrt`.
pub(super) const RSQRT_ULPS: f64 = 2.0;

/// The Vulkan spec's precision of `sin` and `cos` on `[-π, π]`, absolute. Outside that range the
/// spec gives none.
pub(super) const SPEC_SINCOS_ABS: f64 = 1.0 / 2048.0;

/// The spacing of f32 at `x`: the ulp the spec's allowances are counted in. Below f32's least
/// normal it is the subnormal spacing; no case's values reach there.
pub fn ulp32(x: f64) -> f64 {
    let x = x.abs();
    if x < f64::from(f32::MIN_POSITIVE) {
        return f64::from(f32::MIN_POSITIVE) * f64::from(f32::EPSILON);
    }
    let exp = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    2f64.powi(exp - 23)
}

/// A step of a kernel's formula: its value over the exact operands, in f64, and how far the
/// kernel's f32 result of it may lie from that value under the spec's allowances.
#[derive(Clone, Copy, Debug)]
pub struct Bounded {
    pub(crate) v: f64,
    pub(crate) e: f64,
}

impl Bounded {
    /// An f32 operand or constant, exact.
    pub(crate) fn exact(x: f32) -> Self {
        Self {
            v: f64::from(x),
            e: 0.0,
        }
    }

    /// The largest magnitude the kernel's result may have.
    pub(crate) fn hi(self) -> f64 {
        self.v.abs() + self.e
    }

    /// The step of value `v` whose inputs move it by up to `e`, rounded within `ulps` of its
    /// result.
    pub(crate) fn step(v: f64, e: f64, ulps: f64) -> Self {
        Self {
            v,
            e: e + ulps * ulp32(v.abs() + e),
        }
    }

    pub(crate) fn neg(self) -> Self {
        Self { v: -self.v, ..self }
    }

    pub(crate) fn add(self, o: Self) -> Self {
        Self::step(self.v + o.v, self.e + o.e, ROUNDED_ULPS)
    }

    pub(crate) fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    pub(crate) fn mul(self, o: Self) -> Self {
        let e = self.v.abs() * o.e + o.v.abs() * self.e + self.e * o.e;
        Self::step(self.v * o.v, e, ROUNDED_ULPS)
    }

    pub(crate) fn div(self, o: Self) -> Self {
        let lo = o.v.abs() - o.e;
        assert!(lo > 0.0, "a divisor that may be zero: {o:?}");
        let v = self.v / o.v;
        Self::step(v, (self.e + v.abs() * o.e) / lo, DIV_ULPS)
    }

    /// `exp`, within `3 + 2·|x|` ulp of the exponential of the argument it is given.
    pub(crate) fn exp(self) -> Self {
        let v = self.v.exp();
        let top = (self.v + self.e).exp();
        let ulps = EXP_ULPS_BASE + EXP_ULPS_PER_ARG * self.hi();
        Self {
            v,
            e: v * (self.e.exp() - 1.0) + ulps * ulp32(top),
        }
    }

    /// `inversesqrt`, within [`RSQRT_ULPS`] of the reciprocal square root of its argument.
    pub(crate) fn rsqrt(self) -> Self {
        let lo = self.v - self.e;
        assert!(
            lo > 0.0,
            "inversesqrt of an argument that may not be positive: {self:?}"
        );
        let v = 1.0 / self.v.sqrt();
        let top = 1.0 / lo.sqrt();
        Self {
            v,
            e: top - v + RSQRT_ULPS * ulp32(top),
        }
    }

    /// `tanh`, whose precision the spec inherits from `sinh(x) / cosh(x)`, each of those from
    /// `(exp(x) ∓ exp(-x)) · 0.5`: the bound is that formula's over `Bounded` steps, the value the
    /// exact `tanh` (the formula's own f64 value cancels near zero).
    pub(super) fn tanh(self) -> Self {
        let half = Self::exact(0.5);
        let (p, n) = (self.exp(), self.neg().exp());
        let q = p.sub(n).mul(half).div(p.add(n).mul(half));
        Self {
            v: self.v.tanh(),
            e: q.e,
        }
    }

    /// `clamp(x, lo, hi)`: exact, and it moves an error by no more than it was.
    pub(super) fn clamp(self, lo: f32, hi: f32) -> Self {
        Self {
            v: self.v.clamp(f64::from(lo), f64::from(hi)),
            ..self
        }
    }

    /// `min(x, c)`: exact, as [`Self::clamp`].
    pub(super) fn min(self, c: f32) -> Self {
        Self {
            v: self.v.min(f64::from(c)),
            ..self
        }
    }

    /// `max(x, c)`: exact, as [`Self::clamp`].
    pub(super) fn max(self, c: f32) -> Self {
        Self {
            v: self.v.max(f64::from(c)),
            ..self
        }
    }

    /// The sum of `terms` in any order: their own errors, and `2·γ(n)·Σ(|t| + e)` for the adds.
    pub(crate) fn sum(terms: impl IntoIterator<Item = Self>) -> Self {
        let (mut v, mut e, mut abs, mut n) = (0.0, 0.0, 0.0, 0usize);
        for t in terms {
            v += t.v;
            e += t.e;
            abs += t.hi();
            n += 1;
        }
        Self {
            v,
            e: e + bound::BOUND_FACTOR * bound::gamma(n) * abs,
        }
    }
}

/// The sine and cosine of the f32 angle `theta`, each within `abs` of the exact value.
pub(super) fn sin_cos(theta: f32, abs: f64) -> (Bounded, Bounded) {
    let t = f64::from(theta);
    (
        Bounded { v: t.sin(), e: abs },
        Bounded { v: t.cos(), e: abs },
    )
}
