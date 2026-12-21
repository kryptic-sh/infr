//! The norm, activation, rope, softcap, softmax, argmax and plumbing families of the per-kernel
//! GPU harness (plan 23 S5g). Each case runs one graph op through the adapter on inputs of its
//! own and holds every output to an f64 reference with a bound derived from where the kernel
//! rounds.
//!
//! **No dispatch tag names these kernels.** The precision log opens only Linear, attention and
//! KV-write ops (`infr_core::precision::classify`), so a norm or a rope files no tag and carries
//! no [`infr_core::precision::Precision`]. A case instead records the grids its op dispatched
//! ([`crate::recorder::capture_test_grids`]) and fails unless the kernels that ran are exactly
//! the stems it expects; each of those stems' rows must name the case's family, and the row's
//! narrow stores are the declaration the reference rounds by: one ulp of the widest is added to
//! every output's bound ([`super::slack`]).
//!
//! **The reference and the bound** come from one evaluation of the kernel's formula, as its
//! shader writes it, over the f32 operands in f64 ([`Bounded`]): each step carries its value and
//! how far the GPU's f32 result of it may lie from that value. The allowance of each step is the
//! Vulkan spec's precision for the operation the shader uses:
//!
//! - `+`, `-` and `*`: correctly rounded, half an ulp of the result ([`ROUNDED_ULPS`]);
//! - `/`: [`DIV_ULPS`] (2.5 ulp);
//! - `exp(x)`: `3 + 2·|x|` ulp ([`super::attention::EXP_ULPS_BASE`],
//!   [`super::attention::EXP_ULPS_PER_ARG`]);
//! - `inversesqrt`: [`RSQRT_ULPS`] (2 ulp);
//! - `tanh`: inherited from `sinh(x) / cosh(x)`, each of those from `(exp(x) ∓ exp(-x)) · 0.5`,
//!   so [`Bounded::tanh`] evaluates that formula over `Bounded` steps and takes the bound it
//!   gives;
//! - `sin` and `cos`: `2^-11` absolute on `[-π, π]` and nothing outside it ([`SPEC_SINCOS_ABS`]).
//!   No production kernel here calls them: the rotary shaders take their own sine and cosine
//!   (`rope_angle.glsl`), held to [`ROPE_SINCOS_ABS`], which `ops::tests::rope_angle_matches_f64`
//!   derives and holds over the whole rope domain;
//! - a sum of `n` terms in any order: `2·γ(n)·Σ(|t_i| + e_i)` on top of the terms' own errors,
//!   the bound and margin [`infr_testkit::bound`] uses ([`Bounded::sum`]).
//!
//! A step's error enters the next at first order with its exact derivative bounds (`|a|·e_b +
//! |b|·e_a + e_a·e_b` for a product, the reciprocal's interval for a quotient and
//! `inversesqrt`, `e^x·(e^δ − 1)` for `exp`), so a bound is an upper bound however the errors of
//! shared intermediates correlate. A compiler may contract a multiply and an add into an fma
//! (none of these shaders is `precise`), which drops a rounding and stays inside the bound; it
//! may also reassociate a product, which changes no error term above. Denormal results are kept
//! out of every case's inputs: Vulkan lets a device flush them, which no ulp allowance covers.
//!
//! **The RMS.** Where a kernel's output error is its reduction's (the norms without a gate), the
//! RMS of `err / (u · mag)` is also held to [`bound::RMS_MULTIPLE`] times a floor: the same RMS of
//! a host f32 evaluation in the kernel's own shape ([`workgroup_sum`]: each thread's strided terms
//! in order, its subgroup's lanes by [`infr_core::emulate::order::adjacent_tree`], the subgroups'
//! partials in order;
//! `measure_elementwise_orders` measures that order on the device). That floor is one driver's
//! arithmetic: a driver may contract `ss + v·v` or an output's final multiply-add into an fma, and
//! adds `rmsnorm_wide`'s `dot(v, v)` in an order GLSL leaves to it (RADV's is not the in-order
//! one). So each RMS-judged norm also checks that the other forms the harness enumerates
//! ([`norm_forms`]: those contractions and `dot` orders, not every reassociation GLSL allows nor
//! the lanes' tree, `B-S5G-LEFT`) keep their host RMS within `RMS_MULTIPLE` times the adopted
//! floor's ([`super::moe::conforming_floors`]), as S5h's cases do. `mag` is the output's own
//! magnitude for the multiplicative ops, and the magnitude of its terms where it cancels
//! (layernorm's `x − mean`, an add). The host's `1/sqrt` is not the GPU's, so the floor holds the
//! class, not the bits. Where the output passes through `exp` (the gated norm's SiLU, every
//! softmax output) a conforming driver's `exp` alone can move the RMS past that multiple, so those
//! cases are held by the bound alone, as is every narrow store and every op that does not reduce
//! ([`the_rms_is_judged_only_where_a_conforming_exp_stays_under_it`] measures which); the
//! softmax's reduction is still checked, by its row sums (below). Before a floor is used the host
//! evaluation must itself sit inside the bound, so a derivation that is too tight fails there, on
//! the host, rather than on a device.
//!
//! **The softmax's row sums.** Each softmax output is `e'_i · inv` rounded, `inv` the driver's
//! `1.0 / tot'` and `tot'` its sum of the same `e'_i`, so a row's outputs added in f64 are
//! `Σ e'_i (1 + ε_i) · (1 + δ_d) / (Σ e'_i · (1 + δ_s))`: to first order `1 + δ_d − δ_s +
//! Σ w_i ε_i`, with `w_i` the row's weights (they sum to one), `|ε_i| ≤ u` the products'
//! roundings, `δ_s` the row sum's relative error and `δ_d` the divide's. Whatever `exp` returned
//! cancels, where the kernel's two evaluations of `exp(x·scale − m0)` (in the sum and in the
//! output) give the same bits. The spec does not promise that: without `NoContraction` a driver
//! may contract `x·scale − m0` into an fma at one site and round the product at the other, for
//! any element, and then that element's two exponents differ by `d_i`, the difference between
//! the unfused and the fused argument (`(x_i·scale − m0) − fma(x_i, scale, −m0)` in f32, zero
//! wherever the product is exact), which moves the row's sum by at most `Σ w_i·|d_i|`, computed on
//! the host per element. The check also relies on `exp` giving the same bits for the same
//! argument at both sites, which every driver does in practice but GLSL does not promise for an
//! expression that is not `precise`. So the RMS over rows of `(Σ row − 1) / u` is held to
//! [`bound::RMS_MULTIPLE`] times the host evaluation's, whose divide is correctly rounded, plus
//! two allowances the floor does not carry: the RMS over rows of [`DIV_ULPS`] ulp of the row's
//! `inv` relative to it (2.5 to 5 u, an f32 ulp being between u and 2u of its value), the
//! driver's divide; and the RMS over rows of that contraction term, in units of u
//! ([`row_sum_score`]).
//!
//! **argmax** is exact: the index of the largest logit, the lowest such index on a tie, as both
//! of `argmax.comp`'s passes resolve one (a lane keeps the first of its strided elements by a
//! strict `>`, and the trees take the lower index of two equal values). A logit at or below the
//! shaders' `-1e30` sentinel never wins, and a row with none above it gives index 0: a case whose
//! rows peak at and just below the sentinel, where a plain argmax would not give 0, holds the GPU
//! to that.
//!
//! **Planted faults.** Precision faults are edited copies of the shaders, compiled by `glslc`
//! from the build's own arguments ([`crate::shader_scan::compile_source`]) and run beside the
//! built kernel: an f16 sum of squares in `rmsnorm`
//! ([`a_planted_f16_sum_of_squares_exceeds_the_bound`]), and in the softmax a scale cut to f16's
//! mantissa and an f16 row sum ([`a_planted_narrow_softmax_exceeds_the_bound`]). `inversesqrt`
//! replaced by `1/sqrt` is a measurement, not a gate
//! ([`a_planted_rsqrt_as_one_over_sqrt_is_measured`] says why). The semantic faults run the real
//! kernels and score them against a reference the fault would have to match: a wrong norm
//! epsilon, a dropped rope divisor, a dropped softmax scale, a wrong softcap, GELU for SiLU, and
//! the highest index on an argmax tie.
//!
//! **The rope workaround.** [`measure_rope_native_sincos`] runs edited copies of `rope.comp`
//! with the `sin`, `cos` and `/` built-ins in place of `rope_angle.glsl`'s double-float sine and
//! cosine and `exact_div`, over small, large and near-maximum positions, and prints each one's
//! worst error against the spec's bound for its own formula and against [`ROPE_SINCOS_ABS`]: plan
//! 23 S10's evidence. It gates nothing.

use super::attention::{EXP_ULPS_BASE, EXP_ULPS_PER_ARG};
use super::moe::{conforming_floors, forms_note, order_figures, Floors, FUSED, WRITTEN};
use super::{slack, Lcg};
use crate::ops::ROPE_SINCOS_ABS;
use crate::precision_table::{row_of, Row, TABLE};
use crate::VulkanBackend;
use half::{bf16, f16};
use infr_core::emulate::order::adjacent_tree;
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_testkit::bound::{self, Score};
use std::collections::BTreeSet;
use std::sync::Arc;

/// The case ids of these families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 7] = [
    "norm",
    "activation",
    "rope",
    "softcap",
    "softmax",
    "argmax",
    "plumbing",
];

// ─── the spec's allowances ────────────────────────────────────────────────────────────────────

/// A correctly rounded `+`, `-` or `*`: half an ulp of the result.
pub(super) const ROUNDED_ULPS: f64 = 0.5;

/// The Vulkan spec's precision of `x / y` (for `|y|` in `[2^-126, 2^126]`).
pub(super) const DIV_ULPS: f64 = 2.5;

/// The Vulkan spec's precision of `inversesqrt`.
pub(super) const RSQRT_ULPS: f64 = 2.0;

/// The Vulkan spec's precision of `sin` and `cos` on `[-π, π]`, absolute. Outside that range the
/// spec gives none.
const SPEC_SINCOS_ABS: f64 = 1.0 / 2048.0;

/// `safe_tanh.glsl`'s clamp, which [`the_softcap_clamp_is_the_shaders`] reads back.
const SAFE_TANH_LIMIT: f32 = 10.0;

/// The lanes of the subgroups every reducing kernel here pins (`kernel_sg(.., 32)`).
const SUBGROUP: usize = 32;

/// The spacing of f32 at `x`: the ulp the spec's allowances are counted in. Below f32's least
/// normal it is the subnormal spacing; no case's values reach there.
pub(super) fn ulp32(x: f64) -> f64 {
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
pub(super) struct Bounded {
    pub(super) v: f64,
    pub(super) e: f64,
}

impl Bounded {
    /// An f32 operand or constant, exact.
    pub(super) fn exact(x: f32) -> Self {
        Self {
            v: f64::from(x),
            e: 0.0,
        }
    }

    /// The largest magnitude the kernel's result may have.
    pub(super) fn hi(self) -> f64 {
        self.v.abs() + self.e
    }

    /// The step of value `v` whose inputs move it by up to `e`, rounded within `ulps` of its
    /// result.
    pub(super) fn step(v: f64, e: f64, ulps: f64) -> Self {
        Self {
            v,
            e: e + ulps * ulp32(v.abs() + e),
        }
    }

    pub(super) fn neg(self) -> Self {
        Self { v: -self.v, ..self }
    }

    pub(super) fn add(self, o: Self) -> Self {
        Self::step(self.v + o.v, self.e + o.e, ROUNDED_ULPS)
    }

    pub(super) fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    pub(super) fn mul(self, o: Self) -> Self {
        let e = self.v.abs() * o.e + o.v.abs() * self.e + self.e * o.e;
        Self::step(self.v * o.v, e, ROUNDED_ULPS)
    }

    pub(super) fn div(self, o: Self) -> Self {
        let lo = o.v.abs() - o.e;
        assert!(lo > 0.0, "a divisor that may be zero: {o:?}");
        let v = self.v / o.v;
        Self::step(v, (self.e + v.abs() * o.e) / lo, DIV_ULPS)
    }

    /// `exp`, within `3 + 2·|x|` ulp of the exponential of the argument it is given.
    pub(super) fn exp(self) -> Self {
        let v = self.v.exp();
        let top = (self.v + self.e).exp();
        let ulps = EXP_ULPS_BASE + EXP_ULPS_PER_ARG * self.hi();
        Self {
            v,
            e: v * (self.e.exp() - 1.0) + ulps * ulp32(top),
        }
    }

    /// `inversesqrt`, within [`RSQRT_ULPS`] of the reciprocal square root of its argument.
    pub(super) fn rsqrt(self) -> Self {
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
    fn tanh(self) -> Self {
        let half = Self::exact(0.5);
        let (p, n) = (self.exp(), self.neg().exp());
        let q = p.sub(n).mul(half).div(p.add(n).mul(half));
        Self {
            v: self.v.tanh(),
            e: q.e,
        }
    }

    /// `clamp(x, lo, hi)`: exact, and it moves an error by no more than it was.
    fn clamp(self, lo: f32, hi: f32) -> Self {
        Self {
            v: self.v.clamp(f64::from(lo), f64::from(hi)),
            ..self
        }
    }

    /// `min(x, c)`: exact, as [`Self::clamp`].
    fn min(self, c: f32) -> Self {
        Self {
            v: self.v.min(f64::from(c)),
            ..self
        }
    }

    /// The sum of `terms` in any order: their own errors, and `2·γ(n)·Σ(|t| + e)` for the adds.
    pub(super) fn sum(terms: impl IntoIterator<Item = Self>) -> Self {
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
fn sin_cos(theta: f32, abs: f64) -> (Bounded, Bounded) {
    let t = f64::from(theta);
    (
        Bounded { v: t.sin(), e: abs },
        Bounded { v: t.cos(), e: abs },
    )
}

/// The sum of one row's per-element f32 `terms` as a workgroup of `threads` threads in
/// [`SUBGROUP`]-wide subgroups adds them: thread `t` its elements `t, t + threads, ..` in order,
/// each subgroup's lanes by [`adjacent_tree`], then the subgroups' partials in order.
fn workgroup_sum(terms: &[f32], threads: usize) -> f32 {
    let mut acc = vec![0f32; threads];
    for (i, &t) in terms.iter().enumerate() {
        acc[i % threads] += t;
    }
    lanes_then_subgroups(acc)
}

/// The threads' partial sums `acc` added as [`workgroup_sum`] adds them: each subgroup's lanes by
/// [`adjacent_tree`], then the subgroups' partials in order.
fn lanes_then_subgroups(acc: Vec<f32>) -> f32 {
    acc.chunks(SUBGROUP)
        .map(|lanes| adjacent_tree(lanes.to_vec()))
        .fold(0.0, |a, p| a + p)
}

// ─── cases ────────────────────────────────────────────────────────────────────────────────────

/// What one case produced: the kernel's output, the reference with its bound for each output,
/// each output's `mag`, the host f32 evaluation in the kernel's shape where the kernel's RMS is
/// judged (the floor), the host evaluations in every enumerated form of the kernel's arithmetic
/// where it has others (the floor's first, [`conforming_floors`]), and the host's row sums where
/// the outputs are a normalised row's.
struct Outcome {
    got: Vec<f32>,
    want: Vec<Bounded>,
    mag: Vec<f64>,
    floor: Option<Vec<f32>>,
    conforming: Option<Floors>,
    row_sums: Option<RowSums>,
}

/// The unit roundoff of f32, `2^-24`: the unit the row-sum check counts in.
const U32: f64 = f32::EPSILON as f64 / 2.0;

/// A normalised kernel's host evaluation, for the row-sum check: the row width, the host f32
/// outputs in the kernel's shape, each row's host reciprocal of its sum, and each row's
/// allowance, in units of u, for an exponent contracted at one `exp` site and not the other
/// (`Σ_i w_i·|d_i| / u`, `w_i` the row's softmax weights and `d_i` the unfused argument less the
/// fused one).
struct RowSums {
    dim: usize,
    host: Vec<f32>,
    inv: Vec<f64>,
    contraction: Vec<f64>,
}

/// The RMS over rows of `(Σ row − 1) / u`, each row's outputs added in f64.
fn row_sum_rms(out: &[f32], dim: usize) -> f64 {
    rms(out
        .chunks(dim)
        .map(|row| (row.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0) / U32))
}

/// The row-sum check of a normalised kernel's outputs: their RMS of `(Σ row − 1)/u`, the host
/// floor's, and the allowances for the driver's divide and for a contraction at one `exp` site.
#[derive(Clone, Copy, Debug)]
struct RowSumScore {
    rms: f64,
    floor: f64,
    div: f64,
    contraction: f64,
}

impl RowSumScore {
    /// `RMS_MULTIPLE` times the floor, plus the divide's and the contraction's allowances.
    fn limit(&self) -> f64 {
        bound::RMS_MULTIPLE * self.floor + self.div + self.contraction
    }

    fn verdict(&self) -> Result<(), String> {
        if self.rms <= self.limit() {
            Ok(())
        } else {
            Err(format!(
                "the row sums' RMS is {:.3}x its limit ({self})",
                self.rms / self.limit()
            ))
        }
    }
}

impl std::fmt::Display for RowSumScore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "row sums RMS {:.3} u against a limit of {:.3} u (floor {:.3}, divide {:.3}, \
             contraction {:.3})",
            self.rms,
            self.limit(),
            self.floor,
            self.div,
            self.contraction
        )
    }
}

/// The RMS of `v`.
fn rms(v: impl ExactSizeIterator<Item = f64>) -> f64 {
    let n = v.len() as f64;
    (v.map(|x| x * x).sum::<f64>() / n).sqrt()
}

/// `got`'s row-sum score against `sums`. The divide's allowance is the RMS over rows of
/// [`DIV_ULPS`] ulp of the row's reciprocal, relative to it, in units of u: what the driver's
/// `1.0 / tot` may add past the host's correctly rounded one. The contraction's is the RMS over
/// rows of [`RowSums::contraction`].
fn row_sum_score(got: &[f32], sums: &RowSums) -> RowSumScore {
    RowSumScore {
        rms: row_sum_rms(got, sums.dim),
        floor: row_sum_rms(&sums.host, sums.dim),
        div: rms(sums
            .inv
            .iter()
            .map(|&inv| DIV_ULPS * ulp32(inv) / inv / U32)),
        contraction: rms(sums.contraction.iter().copied()),
    }
}

/// One case: an op of one family, the kernels it must dispatch (the last writes the output), the
/// tuning parameters pinned for it, and how to run it on a backend.
struct Case {
    family: &'static str,
    label: String,
    stems: &'static [&'static str],
    tune: &'static [(&'static str, &'static str)],
    run: Box<dyn Fn(&VulkanBackend) -> Outcome>,
}

/// A backend with `tune` pinned, or `None` where no device opens.
pub(super) fn backend(tune: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    for (key, value) in tune {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

/// The device's name, architecture bucket and driver, for the report.
pub(super) fn device_of(be: &VulkanBackend) -> String {
    let facts = &be.tuning_report().device;
    format!(
        "{} ({}, {})",
        facts.name,
        facts.arch,
        facts.driver.as_deref().unwrap_or("no driver id")
    )
}

/// The row of the kernel that writes a case's output, after checking that every stem of the case
/// has a row naming `family`.
fn row_for(family: &str, stems: &[&str]) -> Result<&'static Row, String> {
    let mut last = None;
    for stem in stems {
        let row = row_of(TABLE, stem)?;
        match row.case {
            Some(f) if f == family => {}
            other => return Err(format!("`{stem}`'s row names {other:?}, not `{family}`")),
        }
        last = Some(row);
    }
    last.ok_or_else(|| "a case with no stems".to_string())
}

/// `got` against `want` under `row`'s narrow stores: the score, with the floor's RMS where a
/// floor is given.
fn score(row: &Row, got: &[f32], want: &[Bounded], mag: &[f64], floor: Option<&[f32]>) -> Score {
    let values: Vec<f64> = want.iter().map(|b| b.v).collect();
    let slacks: Vec<f64> = want.iter().map(|b| slack(row, b.hi())).collect();
    let bounds: Vec<f64> = want.iter().zip(&slacks).map(|(b, s)| b.e + s).collect();
    let s = bound::score_each(got, &values, mag, &bounds, &slacks);
    match floor {
        Some(f) => {
            let host = bound::score_each(f, &values, mag, &bounds, &slacks);
            assert!(
                host.worst_ratio <= 1.0,
                "the host's own f32 evaluation is outside the bound, so the derivation is too \
                 tight: {host}"
            );
            s.with_floor(host.rms_ratio)
        }
        None => s,
    }
}

/// [`Score::verdict`] where `rms` holds, and the worst-case bound alone otherwise.
pub(super) fn verdict(s: &Score, rms: bool) -> Result<(), String> {
    if rms {
        return s.verdict();
    }
    if s.n == 0 {
        return Err("no output was scored".into());
    }
    if s.worst_ratio > 1.0 {
        return Err(format!(
            "output {} is {:.3}x its bound",
            s.worst_index, s.worst_ratio
        ));
    }
    Ok(())
}

/// A score as the report prints it: the RMS only where it is judged.
pub(super) fn shown(s: &Score, rms: bool) -> String {
    if rms {
        s.to_string()
    } else {
        format!(
            "worst {:.4} of the bound at output {}, over {} outputs (bound only)",
            s.worst_ratio, s.worst_index, s.n
        )
    }
}

/// Which check a failing score fails first.
pub(super) fn caught_by(s: &Score) -> &'static str {
    if s.worst_ratio > 1.0 {
        "the worst-case bound"
    } else {
        "the RMS"
    }
}

/// What a case scored: its score, whether its RMS is judged, its row sums where it normalises,
/// the enumerated forms' check where it has them (its note and its failure, if any), and the
/// device's name.
struct Scored {
    score: Score,
    rms: bool,
    sums: Option<RowSumScore>,
    others: Option<(String, Option<String>)>,
    device: String,
}

/// Run `case` on a fresh backend, check the kernels it dispatched, and score it.
fn run_case(case: &Case) -> Option<Result<Scored, String>> {
    let be = backend(case.tune)?;
    let device = device_of(&be);
    let row = match row_for(case.family, case.stems) {
        Ok(row) => row,
        Err(why) => return Some(Err(why)),
    };
    let (out, grids) = crate::recorder::capture_test_grids(|| (case.run)(&be));
    let ran: BTreeSet<&str> = grids.iter().map(|(k, _)| *k).collect();
    let want: BTreeSet<&str> = case.stems.iter().copied().collect();
    if ran != want {
        return Some(Err(format!("dispatched {ran:?}, expected {want:?}")));
    }
    let s = score(row, &out.got, &out.want, &out.mag, out.floor.as_deref());
    let sums = out.row_sums.as_ref().map(|r| row_sum_score(&out.got, r));
    let others = out.conforming.as_ref().map(|floors| {
        conforming_floors(floors, floors[0].0, &|h| {
            score(row, h, &out.want, &out.mag, None).rms_ratio
        })
    });
    Some(Ok(Scored {
        score: s,
        rms: out.floor.is_some(),
        sums,
        others,
        device,
    }))
}

/// Run every case of the family `id` and hold each to its bound.
fn run_elementwise_family(id: &str) {
    assert!(CASE_IDS.contains(&id), "{id} is not an elementwise case id");
    let (mut ran, mut failures) = (0, Vec::new());
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    let mut device = None;
    for case in cases().into_iter().filter(|c| c.family == id) {
        let stem = case.stems.last().copied().unwrap_or("?");
        let Some(result) = run_case(&case) else {
            assert!(
                ran == 0,
                "{id}: no device opened for `{}` after {ran} cases",
                case.label
            );
            say!("SKIPPED {id}: no Vulkan device");
            return;
        };
        ran += 1;
        match result {
            Ok(Scored {
                score: s,
                rms,
                sums,
                others,
                device: dev,
            }) => {
                let (note, fail) = others.unzip();
                let v = verdict(&s, rms)
                    .and(sums.map_or(Ok(()), |r| r.verdict()))
                    .and(fail.flatten().map_or(Ok(()), Err));
                say!(
                    "{id} {:<44} {stem:<18} {} {}{}{}",
                    case.label,
                    if v.is_ok() { "PASS" } else { "FAIL" },
                    shown(&s, rms),
                    sums.map(|r| format!("; {r}")).unwrap_or_default(),
                    note.map(|n| format!("; {n}")).unwrap_or_default()
                );
                worst = worst.max(s.worst_ratio);
                if rms {
                    worst_rms = worst_rms.max(s.rms_over_floor());
                }
                if let Err(why) = v {
                    failures.push(format!("{} `{stem}`: {why}", case.label));
                }
                device = Some(dev);
            }
            Err(why) => failures.push(format!("{} `{stem}`: {why}", case.label)),
        }
    }
    say!(
        "RAN {id} on {}: {ran} cases, worst ratio to the bound {worst:.4}, worst RMS over its \
         floor {worst_rms:.3}",
        device.as_deref().unwrap_or("no device")
    );
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn norm_matches_its_emulation() {
    run_elementwise_family("norm");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn activation_matches_its_emulation() {
    run_elementwise_family("activation");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn rope_matches_its_emulation() {
    run_elementwise_family("rope");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn softcap_matches_its_emulation() {
    run_elementwise_family("softcap");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn softmax_matches_its_emulation() {
    run_elementwise_family("softmax");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn argmax_matches_its_emulation() {
    run_elementwise_family("argmax");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn plumbing_matches_its_emulation() {
    run_elementwise_family("plumbing");
}

/// Every case of every family.
fn cases() -> Vec<Case> {
    let mut out = norm_cases();
    out.extend(activation_cases());
    out.extend(rope_cases());
    out.extend(softcap_cases());
    out.extend(softmax_cases());
    out.extend(argmax_cases());
    out.extend(plumbing_cases());
    out
}

// ─── running a graph ──────────────────────────────────────────────────────────────────────────

/// `g`'s f32 output `out` of `n` elements, the tensors of `bound` uploaded.
fn run(
    be: &VulkanBackend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    out: TensorId,
    n: usize,
) -> Vec<f32> {
    infr_testkit::run_graph(be, g, bound, out, n)
}

/// `g`'s f16 output `out` of `n` elements, widened.
fn run_f16(
    be: &VulkanBackend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    out: TensorId,
    n: usize,
) -> Vec<f32> {
    run(be, g, bound, out, n.div_ceil(2))
        .iter()
        .flat_map(|v| {
            let b = v.to_bits();
            [b as u16, (b >> 16) as u16]
        })
        .take(n)
        .map(|h| f16::from_bits(h).to_f32())
        .collect()
}

fn f32_input(g: &mut Graph, n: usize) -> TensorId {
    g.input(TensorDesc::new(vec![n], DType::F32))
}

fn f32_weight(g: &mut Graph, n: usize) -> TensorId {
    g.weight(TensorDesc::new(vec![n], DType::F32))
}

fn f32_output(g: &mut Graph, n: usize) -> TensorId {
    g.output(TensorDesc::new(vec![n], DType::F32))
}

fn bytes(v: &[f32]) -> Vec<u8> {
    infr_testkit::f32_bytes(v)
}

/// A uniform value in `[lo, hi)`.
pub(super) fn uniform(rng: &mut Lcg, lo: f32, hi: f32) -> f32 {
    let u = (rng.bits() & 0xFF_FFFF) as f32 / (1u64 << 24) as f32;
    lo + (hi - lo) * u
}

/// `n` values of `decades` decades of magnitude centred on 1, signs random.
fn spread(rng: &mut Lcg, n: usize, decades: f32) -> Vec<f32> {
    (0..n).map(|_| rng.value(false, decades)).collect()
}

/// The magnitudes of a reference, for the RMS of a multiplicative op.
fn own_mag(want: &[Bounded]) -> Vec<f64> {
    want.iter().map(|b| b.v.abs()).collect()
}

// ─── norms ────────────────────────────────────────────────────────────────────────────────────

/// Which norm kernel a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NormKind {
    /// `Op::RmsNorm` over several rows: `rmsnorm`.
    Rms,
    /// `Op::RmsNorm` over one row, the decode shape: `rmsnorm_wide` (`rmsnorm.wide` pinned on).
    RmsWide,
    /// `Op::RmsNormAdd`: `rmsnorm_add`.
    RmsAdd,
    /// `Op::QkNorm { weight: None }`: `rmsnorm_nw`.
    RmsNoWeight,
    /// `Op::GatedRmsNorm`: `rmsnorm_gate`.
    RmsGate,
    /// `Op::QkNorm` over an f16 tensor: `rmsnorm_f16`.
    RmsF16,
    /// `Op::LayerNorm`: `layernorm`.
    Layer,
}

impl NormKind {
    fn stems(self) -> &'static [&'static str] {
        match self {
            NormKind::Rms => &["rmsnorm"],
            NormKind::RmsWide => &["rmsnorm_wide"],
            NormKind::RmsAdd => &["rmsnorm_add"],
            NormKind::RmsNoWeight => &["rmsnorm_nw"],
            NormKind::RmsGate => &["rmsnorm_gate"],
            NormKind::RmsF16 => &["rmsnorm_f16"],
            NormKind::Layer => &["layernorm"],
        }
    }

    /// Whether the case's RMS is judged against its floor: not for the f16 store (held by the
    /// bound alone, as every narrow store in the harness), and not for the gated norm, whose
    /// output error is its gate's `exp`, not the reduction's
    /// ([`the_rms_is_judged_only_where_a_conforming_exp_stays_under_it`]).
    fn judges_rms(self) -> bool {
        !matches!(self, NormKind::RmsF16 | NormKind::RmsGate)
    }
}

/// The epsilon every norm case runs at: deepseek32's and Qwen's.
const NORM_EPS: f32 = 1e-6;

/// The heads a per-head norm case's rows are cut into.
const NORM_HEADS: usize = 32;

/// `rmsnorm.wide` pinned on, so a one-row norm takes the 1024-wide build.
const NORM_WIDE: &[(&str, &str)] = &[("rmsnorm.wide", "true")];

/// One norm case.
#[derive(Clone, Copy, Debug)]
struct NormCase {
    kind: NormKind,
    rows: usize,
    dim: usize,
}

/// A norm case's operands: the rows, the weight and bias, the gate and the tensor an add lands
/// in.
struct NormInputs {
    x: Vec<f32>,
    w: Vec<f32>,
    b: Vec<f32>,
    z: Vec<f32>,
    d0: Vec<f32>,
}

/// Seeded operands. Row 0 has a mean near 20 and a spread of about ±2, so a norm that forgot to
/// centre (or centred an RMS norm) is far off; row 1 is near `NORM_EPS` in its mean square (an
/// RMS norm's tiny row of values near 1e-3, a layernorm's `0.5 ± 1/1024`, whose variance is near
/// 9.5e-7), so an epsilon outside the root or of the wrong size moves it by tens of percent. The
/// others span four decades with random signs. Every value of an f16 case is an f16.
fn norm_inputs(c: &NormCase, seed: u64) -> NormInputs {
    let mut rng = Lcg::new(seed ^ (c.rows * 7919 + c.dim) as u64);
    let mut x = spread(&mut rng, c.rows * c.dim, 4.0);
    for (i, v) in x[..c.dim].iter_mut().enumerate() {
        *v = 20.0 + ((i * 7) % 13) as f32 * 0.3 - 1.8;
    }
    if c.rows > 1 {
        for (i, v) in x[c.dim..2 * c.dim].iter_mut().enumerate() {
            *v = if c.kind == NormKind::Layer {
                0.5 + if i % 2 == 0 { 1.0 } else { -1.0 } / 1024.0
            } else {
                uniform(&mut rng, 0.5e-3, 1.5e-3) * if i % 3 == 0 { -1.0 } else { 1.0 }
            };
        }
    }
    if c.kind == NormKind::RmsF16 {
        x.iter_mut().for_each(|v| *v = f16::from_f32(*v).to_f32());
    }
    NormInputs {
        w: spread(&mut rng, c.dim, 1.0),
        b: spread(&mut rng, c.dim, 2.0)
            .into_iter()
            .map(|v| v * 0.1)
            .collect(),
        z: (0..c.rows * c.dim)
            .map(|_| uniform(&mut rng, -8.0, 8.0))
            .collect(),
        d0: spread(&mut rng, c.rows * c.dim, 4.0),
        x,
    }
}

/// Run a norm case at `eps`.
fn run_norm(be: &VulkanBackend, c: &NormCase, inp: &NormInputs, eps: f32) -> Vec<f32> {
    let (rows, dim) = (c.rows, c.dim);
    let n = rows * dim;
    let heads = |rows: usize| (rows / NORM_HEADS) as u32;
    let mut g = Graph::new();
    match c.kind {
        NormKind::Rms | NormKind::Layer => {
            let x = f32_input(&mut g, n);
            let w = f32_weight(&mut g, dim);
            let dst = f32_output(&mut g, n);
            let (rows, dim32) = (rows as u32, dim as u32);
            let mut bound = vec![(x, bytes(&inp.x)), (w, bytes(&inp.w))];
            if c.kind == NormKind::Layer {
                let b = f32_weight(&mut g, dim);
                g.push(Op::LayerNorm {
                    x,
                    weight: w,
                    bias: b,
                    dst,
                    rows,
                    dim: dim32,
                    eps,
                });
                bound.push((b, bytes(&inp.b)));
            } else {
                g.push(Op::RmsNorm {
                    x,
                    weight: w,
                    dst,
                    rows,
                    dim: dim32,
                    eps,
                });
            }
            run(be, &g, &bound, dst, n)
        }
        // One row a run: the wide build takes only the decode shape.
        NormKind::RmsWide => (0..rows)
            .flat_map(|r| {
                let mut g = Graph::new();
                let x = f32_input(&mut g, dim);
                let w = f32_weight(&mut g, dim);
                let dst = f32_output(&mut g, dim);
                g.push(Op::RmsNorm {
                    x,
                    weight: w,
                    dst,
                    rows: 1,
                    dim: dim as u32,
                    eps,
                });
                let row = &inp.x[r * dim..(r + 1) * dim];
                run(be, &g, &[(x, bytes(row)), (w, bytes(&inp.w))], dst, dim)
            })
            .collect(),
        // `dst += norm(x)`: the tensor it adds into is loaded from `d0` and read back after.
        NormKind::RmsAdd => {
            let x = f32_input(&mut g, n);
            let d0 = f32_input(&mut g, n);
            let w = f32_weight(&mut g, dim);
            let acc = g.internal(TensorDesc::new(vec![n], DType::F32));
            let out = f32_output(&mut g, n);
            let copy = |src, dst| Op::Copy {
                src,
                src_off: 0,
                dst,
                dst_off: 0,
                n: n as u32,
            };
            g.push(copy(d0, acc));
            g.push(Op::RmsNormAdd {
                x,
                weight: w,
                dst: acc,
                rows: rows as u32,
                dim: dim as u32,
                eps,
            });
            g.push(copy(acc, out));
            let bound = [(x, bytes(&inp.x)), (d0, bytes(&inp.d0)), (w, bytes(&inp.w))];
            run(be, &g, &bound, out, n)
        }
        NormKind::RmsNoWeight => {
            let x = f32_input(&mut g, n);
            let dst = f32_output(&mut g, n);
            g.push(Op::QkNorm {
                x,
                weight: None,
                dst,
                rows: heads(rows),
                n_head: NORM_HEADS as u32,
                head_dim: dim as u32,
                eps,
                x_stride: 0,
            });
            run(be, &g, &[(x, bytes(&inp.x))], dst, n)
        }
        NormKind::RmsGate => {
            let x = f32_input(&mut g, n);
            let z = f32_input(&mut g, n);
            let w = f32_weight(&mut g, dim);
            let dst = f32_output(&mut g, n);
            g.push(Op::GatedRmsNorm {
                x,
                weight: w,
                gate: z,
                dst,
                rows: heads(rows),
                n_head: NORM_HEADS as u32,
                head_dim: dim as u32,
                eps,
            });
            let bound = [(x, bytes(&inp.x)), (z, bytes(&inp.z)), (w, bytes(&inp.w))];
            run(be, &g, &bound, dst, n)
        }
        NormKind::RmsF16 => {
            let x = g.input(TensorDesc::new(vec![n], DType::F16));
            let w = f32_weight(&mut g, dim);
            let dst = g.output(TensorDesc::new(vec![n], DType::F16));
            g.push(Op::QkNorm {
                x,
                weight: Some(w),
                dst,
                rows: heads(rows),
                n_head: NORM_HEADS as u32,
                head_dim: dim as u32,
                eps,
                x_stride: 0,
            });
            let bound = [(x, infr_testkit::f16_bytes(&inp.x)), (w, bytes(&inp.w))];
            run_f16(be, &g, &bound, dst, n)
        }
    }
}

/// An RMS norm's scale over `row`: `inversesqrt(Σx² / dim + eps)`.
fn rms_scale(row: &[f32], eps: f32) -> Bounded {
    let ss = Bounded::sum(
        row.iter()
            .map(|&x| Bounded::exact(x).mul(Bounded::exact(x))),
    );
    ss.div(Bounded::exact(row.len() as f32))
        .add(Bounded::exact(eps))
        .rsqrt()
}

/// The order a `dot(v, v)` adds its four squares in: GLSL leaves it to the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DotOrder {
    /// `((v₀² + v₁²) + v₂²) + v₃²`.
    InOrder,
    /// `((v₃² + v₂²) + v₁²) + v₀²`, the last component's square first.
    Reversed,
    /// `(v₀² + v₁²) + (v₂² + v₃²)`.
    Pairwise,
    /// `(v₀² + v₂²) + (v₁² + v₃²)`.
    CrossPairs,
}

/// How a norm's threads add their squares into their partial sums (`ss`), one conforming form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Squares {
    /// `ss + v·v`, the product rounded: as `rmsnorm.comp` and `layernorm.comp` write it.
    Written,
    /// `fma(v, v, ss)`, the product contracted into the add.
    Fused,
    /// `rmsnorm_wide`'s `ss + dot(v, v)` over a `vec4`, its squares added in `order`, each
    /// rounded, or (`fused`) each after the first of a chain contracted into its add:
    /// `fma(v_b, v_b, v_a²)`.
    Dot { order: DotOrder, fused: bool },
    /// `ss + dot(v, v)` reassociated so the chain starts from `ss`: each square of `order` (in
    /// order or reversed) added to it in turn, rounded or (`fused`) contracted.
    DotFromSs { order: DotOrder, fused: bool },
}

impl Squares {
    /// The elements one thread step takes.
    fn width(self) -> usize {
        match self {
            Squares::Dot { .. } | Squares::DotFromSs { .. } => 4,
            _ => 1,
        }
    }

    /// `ss` plus the squares of `v` (one element, or one `vec4`), as this form adds them.
    fn add(self, ss: f32, v: &[f32]) -> f32 {
        match self {
            Squares::Written => ss + v[0] * v[0],
            Squares::Fused => v[0].mul_add(v[0], ss),
            Squares::Dot { order, fused } => ss + dot4(v, order, fused),
            Squares::DotFromSs { order, fused } => {
                let idx: [usize; 4] = match order {
                    DotOrder::InOrder => [0, 1, 2, 3],
                    DotOrder::Reversed => [3, 2, 1, 0],
                    other => panic!("a chain from ss takes its squares in a line, not {other:?}"),
                };
                idx.iter().fold(ss, |a, &i| {
                    if fused {
                        v[i].mul_add(v[i], a)
                    } else {
                        a + v[i] * v[i]
                    }
                })
            }
        }
    }
}

/// `dot(v, v)` over four components in `order`, each square rounded and added, or (`fused`) each
/// pair's or chain's later squares contracted into their adds.
fn dot4(v: &[f32], order: DotOrder, fused: bool) -> f32 {
    let chain = |idx: [usize; 4]| {
        let first = v[idx[0]] * v[idx[0]];
        idx[1..].iter().fold(first, |a, &i| {
            if fused {
                v[i].mul_add(v[i], a)
            } else {
                a + v[i] * v[i]
            }
        })
    };
    let pair = |a: usize, b: usize| {
        let first = v[a] * v[a];
        if fused {
            v[b].mul_add(v[b], first)
        } else {
            first + v[b] * v[b]
        }
    };
    match order {
        DotOrder::InOrder => chain([0, 1, 2, 3]),
        DotOrder::Reversed => chain([3, 2, 1, 0]),
        DotOrder::Pairwise => pair(0, 1) + pair(2, 3),
        DotOrder::CrossPairs => pair(0, 2) + pair(1, 3),
    }
}

/// One conforming f32 evaluation of a norm: how its threads add their squares, and whether its
/// output's final add (`rmsnorm_add`'s `dst + x·scale·w`, `layernorm`'s `… · w + b`) is
/// contracted into an fma. The adopted form of each kind leads [`norm_forms`]' list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NormForm {
    squares: Squares,
    out_fused: bool,
}

const fn norm_form(squares: Squares, out_fused: bool) -> NormForm {
    NormForm { squares, out_fused }
}

/// The forms of a norm whose output takes no add: its squares written or fused.
const PLAIN_NORM_FORMS: [(&str, NormForm); 2] = [
    (WRITTEN, norm_form(Squares::Written, false)),
    (FUSED, norm_form(Squares::Fused, false)),
];

/// The forms of a norm whose output ends in an add: either of its multiply-adds contracted.
const ADDING_NORM_FORMS: [(&str, NormForm); 4] = [
    (WRITTEN, norm_form(Squares::Written, false)),
    ("squares fused", norm_form(Squares::Fused, false)),
    ("output fused", norm_form(Squares::Written, true)),
    ("both fused", norm_form(Squares::Fused, true)),
];

const fn dot_form(order: DotOrder, fused: bool) -> NormForm {
    norm_form(Squares::Dot { order, fused }, false)
}

const fn dot_from_ss(order: DotOrder, fused: bool) -> NormForm {
    norm_form(Squares::DotFromSs { order, fused }, false)
}

/// `rmsnorm_wide`'s forms: every [`DotOrder`] of its `dot(v, v)`, each rounded or fused, and the
/// in-order and reversed chains started from `ss`, RADV's first (`measure_elementwise_orders`
/// matches it bit for bit on exact squares).
const WIDE_NORM_FORMS: [(&str, NormForm); 12] = [
    ("reversed", dot_form(DotOrder::Reversed, false)),
    ("in order", dot_form(DotOrder::InOrder, false)),
    ("pairwise", dot_form(DotOrder::Pairwise, false)),
    ("cross pairs", dot_form(DotOrder::CrossPairs, false)),
    ("reversed, fused", dot_form(DotOrder::Reversed, true)),
    ("in order, fused", dot_form(DotOrder::InOrder, true)),
    ("pairwise, fused", dot_form(DotOrder::Pairwise, true)),
    ("cross pairs, fused", dot_form(DotOrder::CrossPairs, true)),
    ("reversed from ss", dot_from_ss(DotOrder::Reversed, false)),
    ("in order from ss", dot_from_ss(DotOrder::InOrder, false)),
    (
        "reversed from ss, fused",
        dot_from_ss(DotOrder::Reversed, true),
    ),
    (
        "in order from ss, fused",
        dot_from_ss(DotOrder::InOrder, true),
    ),
];

/// The enumerated forms of `kind`'s f32 evaluation, by name, the adopted one (the floor) first.
/// The lanes' and subgroups' order is not varied: the floor keeps RADV's ([`workgroup_sum`]).
fn norm_forms(kind: NormKind) -> &'static [(&'static str, NormForm)] {
    match kind {
        NormKind::RmsWide => &WIDE_NORM_FORMS,
        NormKind::RmsAdd | NormKind::Layer => &ADDING_NORM_FORMS,
        NormKind::Rms | NormKind::RmsNoWeight | NormKind::RmsGate | NormKind::RmsF16 => {
            &PLAIN_NORM_FORMS
        }
    }
}

/// The sum of squares of one row as a workgroup of `threads` threads adds them in `squares`'
/// form: [`workgroup_sum`]'s shape, each thread's steps through `Squares::add`.
fn square_sum(row: &[f32], threads: usize, squares: Squares) -> f32 {
    let mut acc = vec![0f32; threads];
    for (i, v) in row.chunks(squares.width()).enumerate() {
        acc[i % threads] = squares.add(acc[i % threads], v);
    }
    lanes_then_subgroups(acc)
}

/// SiLU as the shaders write it: `g / (1 + exp(-g))`.
pub(super) fn silu(g: Bounded) -> Bounded {
    g.div(Bounded::exact(1.0).add(g.neg().exp()))
}

fn silu_f32(g: f32, exp32: fn(f32) -> f32) -> f32 {
    g / (1.0 + exp32(-g))
}

/// The host's own `exp`, which the floors take.
pub(super) fn host_exp(x: f32) -> f32 {
    x.exp()
}

/// An `exp` off by the spec's whole allowance (`3 + 2·|x|` ulp) in the direction `sign`, every
/// call the same way: the worst a conforming driver's `exp` may be, as a bias.
fn spec_exp(x: f32, sign: f64) -> f32 {
    let v = f64::from(x).exp();
    let ulps = EXP_ULPS_BASE + EXP_ULPS_PER_ARG * f64::from(x.abs());
    (v + sign * ulps * ulp32(v)) as f32
}

pub(super) fn spec_exp_high(x: f32) -> f32 {
    spec_exp(x, 1.0)
}

fn spec_exp_low(x: f32) -> f32 {
    spec_exp(x, -1.0)
}

/// The reference of a norm case at `eps`, each output's `mag`, and the host evaluation in the
/// kernel's adopted form with `exp32` for the gate's `exp` (the floor, where the case judges its
/// RMS).
fn norm_reference(
    c: &NormCase,
    inp: &NormInputs,
    eps: f32,
    exp32: fn(f32) -> f32,
) -> (Vec<Bounded>, Vec<f64>, Vec<f32>) {
    let dim = c.dim;
    let (mut want, mut mag) = (Vec::new(), Vec::new());
    for (r, row) in inp.x.chunks(dim).enumerate() {
        let at = |i: usize| r * dim + i;
        if c.kind == NormKind::Layer {
            let mean = Bounded::sum(row.iter().map(|&x| Bounded::exact(x)))
                .div(Bounded::exact(dim as f32));
            let d: Vec<Bounded> = row.iter().map(|&x| Bounded::exact(x).sub(mean)).collect();
            let var = Bounded::sum(d.iter().map(|&d| d.mul(d))).div(Bounded::exact(dim as f32));
            let scale = var.add(Bounded::exact(eps)).rsqrt();
            for i in 0..dim {
                let (w, b) = (Bounded::exact(inp.w[i]), Bounded::exact(inp.b[i]));
                want.push(d[i].mul(scale).mul(w).add(b));
                mag.push(
                    (f64::from(row[i].abs()) + mean.v.abs()) * scale.v * w.v.abs() + b.v.abs(),
                );
            }
            continue;
        }
        let scale = rms_scale(row, eps);
        for (i, &x) in row.iter().enumerate() {
            let xs = Bounded::exact(x).mul(scale);
            let w = Bounded::exact(inp.w[i]);
            let out = match c.kind {
                NormKind::Rms | NormKind::RmsWide | NormKind::RmsF16 => xs.mul(w),
                NormKind::RmsNoWeight => xs,
                NormKind::RmsAdd => Bounded::exact(inp.d0[at(i)]).add(xs.mul(w)),
                NormKind::RmsGate => xs.mul(w).mul(silu(Bounded::exact(inp.z[at(i)]))),
                NormKind::Layer => unreachable!("taken above"),
            };
            mag.push(match c.kind {
                NormKind::RmsAdd => f64::from(inp.d0[at(i)].abs()) + xs.mul(w).v.abs(),
                _ => out.v.abs(),
            });
            want.push(out);
        }
    }
    let floor = norm_host(c, inp, eps, exp32, norm_forms(c.kind)[0].1);
    (want, mag, floor)
}

/// The host f32 evaluation of a norm case at `eps` in `form`, with `exp32` for the gate's `exp`:
/// the kernel's shape, each workgroup sum in [`workgroup_sum`]'s order.
fn norm_host(
    c: &NormCase,
    inp: &NormInputs,
    eps: f32,
    exp32: fn(f32) -> f32,
    form: NormForm,
) -> Vec<f32> {
    let dim = c.dim;
    let threads = if c.kind == NormKind::RmsWide {
        1024
    } else {
        256
    };
    // `a·b + c`, as the form rounds the output's final add.
    let out_add = |a: f32, b: f32, c: f32| {
        if form.out_fused {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    };
    let mut host = Vec::with_capacity(inp.x.len());
    for (r, row) in inp.x.chunks(dim).enumerate() {
        let at = |i: usize| r * dim + i;
        if c.kind == NormKind::Layer {
            // Two workgroup sums, as `layernorm.comp`'s `wg_sum`.
            let mean32 = workgroup_sum(row, threads) / dim as f32;
            let d32: Vec<f32> = row.iter().map(|&x| x - mean32).collect();
            let ss = square_sum(&d32, threads, form.squares);
            let scale32 = 1.0 / (ss / dim as f32 + eps).sqrt();
            host.extend((0..dim).map(|i| out_add(d32[i] * scale32, inp.w[i], inp.b[i])));
            continue;
        }
        let ss = square_sum(row, threads, form.squares);
        let scale32 = 1.0 / (ss / dim as f32 + eps).sqrt();
        host.extend(row.iter().enumerate().map(|(i, &x)| {
            let x32 = x * scale32;
            match c.kind {
                NormKind::Rms | NormKind::RmsWide | NormKind::RmsF16 => x32 * inp.w[i],
                NormKind::RmsNoWeight => x32,
                NormKind::RmsAdd => out_add(x32, inp.w[i], inp.d0[at(i)]),
                NormKind::RmsGate => x32 * inp.w[i] * silu_f32(inp.z[at(i)], exp32),
                NormKind::Layer => unreachable!("taken above"),
            }
        }));
    }
    host
}

/// The host evaluations of a norm case in every form of [`norm_forms`], the adopted one first.
fn norm_floors(c: &NormCase, inp: &NormInputs, eps: f32) -> Floors {
    norm_forms(c.kind)
        .iter()
        .map(|&(name, form)| (name, norm_host(c, inp, eps, host_exp, form)))
        .collect()
}

/// The norm cases: kind, rows and width.
const NORM_SHAPES: [(NormKind, usize, usize); 9] = [
    (NormKind::Rms, 128, 300),
    (NormKind::Rms, 64, 4096),
    (NormKind::RmsWide, 32, 4096),
    (NormKind::RmsAdd, 128, 300),
    (NormKind::RmsNoWeight, 128, 128),
    (NormKind::RmsGate, 128, 128),
    (NormKind::RmsF16, 128, 128),
    (NormKind::Layer, 128, 300),
    (NormKind::Layer, 64, 4096),
];

fn norm_cases() -> Vec<Case> {
    NORM_SHAPES
        .into_iter()
        .map(|(kind, rows, dim)| {
            let c = NormCase { kind, rows, dim };
            Case {
                family: "norm",
                label: format!("{kind:?} rows={rows} dim={dim}"),
                stems: kind.stems(),
                tune: if kind == NormKind::RmsWide {
                    NORM_WIDE
                } else {
                    &[]
                },
                run: Box::new(move |be| {
                    let inp = norm_inputs(&c, 0x0e5);
                    let got = run_norm(be, &c, &inp, NORM_EPS);
                    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
                    Outcome {
                        got,
                        want,
                        mag,
                        floor: kind.judges_rms().then_some(floor),
                        conforming: kind.judges_rms().then(|| norm_floors(&c, &inp, NORM_EPS)),
                        row_sums: None,
                    }
                }),
            }
        })
        .collect()
}

// ─── activations ──────────────────────────────────────────────────────────────────────────────

/// Which gated activation a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActKind {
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
    fn stems(self) -> &'static [&'static str] {
        match self {
            ActKind::Silu | ActKind::SiluClamped => &["silu_mul"],
            ActKind::Gelu => &["gelu_mul"],
            ActKind::Sigmoid => &["mul_sigmoid"],
            ActKind::SiluFused => &["silu_mul_fused"],
            ActKind::GeluFused => &["gelu_mul_fused"],
        }
    }

    fn act(self) -> Activation {
        match self {
            ActKind::Silu | ActKind::SiluClamped | ActKind::SiluFused => Activation::Silu,
            ActKind::Gelu | ActKind::GeluFused => Activation::Gelu,
            ActKind::Sigmoid => Activation::Sigmoid,
        }
    }

    fn clamp(self) -> Option<f32> {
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
const GELU_K: f32 = 0.797_884_560_802_865_4_f64 as f32;
const GELU_C: f32 = 0.044_715;

/// GELU (tanh form) as the shaders write it:
/// `0.5 * g * (1.0 + safe_tanh(K * (g + C * g * g * g)))`.
fn gelu(g: Bounded) -> Bounded {
    let c = Bounded::exact(GELU_C);
    let inner = g.add(c.mul(g).mul(g).mul(g));
    let t = Bounded::exact(GELU_K)
        .mul(inner)
        .clamp(-SAFE_TANH_LIMIT, SAFE_TANH_LIMIT)
        .tanh();
    Bounded::exact(0.5).mul(g).mul(Bounded::exact(1.0).add(t))
}

/// The gate and up operands of an activation case.
fn act_inputs(seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Lcg::new(seed);
    let n = ACT_ROWS * ACT_NFF;
    let gate = (0..n)
        .map(|_| uniform(&mut rng, -ACT_GATE, ACT_GATE))
        .collect();
    (gate, spread(&mut rng, n, 4.0))
}

/// Run an activation case of kind `kind`.
fn run_act(be: &VulkanBackend, kind: ActKind, gate: &[f32], up: &[f32]) -> Vec<f32> {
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
fn act_reference(act: Activation, clamp: Option<f32>, gate: &[f32], up: &[f32]) -> Vec<Bounded> {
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

fn activation_cases() -> Vec<Case> {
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

// ─── rope ─────────────────────────────────────────────────────────────────────────────────────

/// Which rotary build a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RopeKind {
    Norm,
    Neox,
    Back,
    Ff,
    FfNeox,
    FfBack,
    F16,
    F16Ff,
}

impl RopeKind {
    fn stems(self) -> &'static [&'static str] {
        match self {
            RopeKind::Norm => &["rope"],
            RopeKind::Neox => &["rope_neox"],
            RopeKind::Back => &["rope_back"],
            RopeKind::Ff => &["rope_ff"],
            RopeKind::FfNeox => &["rope_ff_neox"],
            RopeKind::FfBack => &["rope_ff_back"],
            RopeKind::F16 => &["rope_f16"],
            RopeKind::F16Ff => &["rope_f16_ff"],
        }
    }

    fn ff(self) -> bool {
        matches!(
            self,
            RopeKind::Ff | RopeKind::FfNeox | RopeKind::FfBack | RopeKind::F16Ff
        )
    }

    fn neox(self) -> bool {
        matches!(self, RopeKind::Neox | RopeKind::FfNeox)
    }

    fn back(self) -> bool {
        matches!(self, RopeKind::Back | RopeKind::FfBack)
    }

    fn f16(self) -> bool {
        matches!(self, RopeKind::F16 | RopeKind::F16Ff)
    }
}

/// Tokens, heads, head width and rotated width of a rope case: the rotated part narrower than
/// the head, so the pass-through tail runs.
const ROPE_T: usize = 8;
const ROPE_NH: usize = 4;
const ROPE_HD: usize = 128;
const ROPE_DIM: usize = 96;
const ROPE_THETA: f32 = 10_000.0;

/// The first position of each range a rope case runs at: the start, around 131070 (where
/// Intel's built-ins once missed the CPU's rotation, `8e0a650a`), and the last positions the
/// host accepts, whose pair-0 angle reaches `ROPE_ANGLE_MAX`.
fn rope_ranges() -> [(&'static str, u32); 3] {
    let max = infr_core::math::ROPE_ANGLE_MAX as u32;
    [
        ("small", 0),
        ("large", 131_066),
        ("max", max + 1 - ROPE_T as u32),
    ]
}

/// The YaRN-style divisors of `pairs` rotation pairs for the `ff` builds, between 1 and 36.
fn rope_divisors(pairs: usize) -> Vec<f32> {
    (0..pairs).map(|p| 1.0 + (p % 8) as f32 * 5.0).collect()
}

/// The angle of pair `p` at `pos`, as the CPU forms it (`infr_core::math::rope_sin_cos`): the
/// product and the quotient each rounded to f32. The GPU's is the same bits: its product is
/// `precise` and its quotient `exact_div`.
fn rope_angle(pos: u32, freq: f32, divisor: Option<f32>) -> f32 {
    let ang = pos as f32 * freq;
    match divisor {
        Some(d) => ang / d,
        None => ang,
    }
}

/// The reference of a rope case over `x` (`[t, nh, hd]`) from position `pos0`, its sine and
/// cosine each within `sincos_abs`, with the divisors `ff` where given.
fn rope_reference(
    kind: RopeKind,
    x: &[f32],
    pos0: u32,
    ff: Option<&[f32]>,
    sincos_abs: f64,
) -> Vec<Bounded> {
    let freqs = infr_core::math::rope_freqs(ROPE_THETA, ROPE_DIM);
    let hf = ROPE_DIM / 2;
    let mut out: Vec<Bounded> = x.iter().map(|&v| Bounded::exact(v)).collect();
    for (head, chunk) in x.chunks(ROPE_HD).enumerate() {
        let pos = pos0 + (head / ROPE_NH) as u32;
        let base = head * ROPE_HD;
        for i in 0..hf {
            let theta = rope_angle(pos, freqs[i], ff.map(|f| f[i]));
            let (mut s, c) = sin_cos(theta, sincos_abs);
            if kind.back() {
                s = s.neg();
            }
            let (i0, i1) = if kind.neox() {
                (i, i + hf)
            } else {
                (2 * i, 2 * i + 1)
            };
            let (a, b) = (Bounded::exact(chunk[i0]), Bounded::exact(chunk[i1]));
            out[base + i0] = a.mul(c).sub(b.mul(s));
            out[base + i1] = a.mul(s).add(b.mul(c));
        }
    }
    out
}

/// Run a rope case of `kind` (with or without its divisors, `ff`) over `x` from `pos0`.
fn run_rope(be: &VulkanBackend, kind: RopeKind, ff: bool, x: &[f32], pos0: u32) -> Vec<f32> {
    let n = x.len();
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n);
    let pos = g.input(TensorDesc::new(vec![ROPE_T], DType::I32));
    let fid = ff.then(|| f32_weight(&mut g, ROPE_DIM / 2));
    let dst = if kind.f16() {
        g.output(TensorDesc::new(vec![n], DType::F16))
    } else {
        f32_output(&mut g, n)
    };
    g.push(Op::Rope {
        x: xi,
        positions: pos,
        dst,
        rows: ROPE_T as u32,
        n_head: ROPE_NH as u32,
        head_dim: ROPE_HD as u32,
        rope_dim: ROPE_DIM as u32,
        theta: ROPE_THETA,
        freq_factors: fid,
        x_stride: 0,
        neox: kind.neox(),
        backward: kind.back(),
    });
    let positions: Vec<u8> = (0..ROPE_T as u32)
        .flat_map(|r| ((pos0 + r) as i32).to_le_bytes())
        .collect();
    let mut bound = vec![(xi, bytes(x)), (pos, positions)];
    if let Some(f) = fid {
        bound.push((f, bytes(&rope_divisors(ROPE_DIM / 2))));
    }
    if kind.f16() {
        run_f16(be, &g, &bound, dst, n)
    } else {
        run(be, &g, &bound, dst, n)
    }
}

/// A rope case's activations: four decades, random signs.
fn rope_x(seed: u64) -> Vec<f32> {
    spread(&mut Lcg::new(seed), ROPE_T * ROPE_NH * ROPE_HD, 4.0)
}

fn rope_cases() -> Vec<Case> {
    use RopeKind::*;
    let mut out = Vec::new();
    for kind in [Norm, Neox, Back, Ff, FfNeox, FfBack, F16, F16Ff] {
        for (range, pos0) in rope_ranges() {
            out.push(Case {
                family: "rope",
                label: format!("{kind:?} {range} pos={pos0}"),
                stems: kind.stems(),
                tune: &[],
                run: Box::new(move |be| {
                    let x = rope_x(0x20e ^ u64::from(pos0));
                    let got = run_rope(be, kind, kind.ff(), &x, pos0);
                    let ff = kind.ff().then(|| rope_divisors(ROPE_DIM / 2));
                    let want = rope_reference(kind, &x, pos0, ff.as_deref(), ROPE_SINCOS_ABS);
                    Outcome {
                        got,
                        mag: own_mag(&want),
                        want,
                        floor: None,
                        conforming: None,
                        row_sums: None,
                    }
                }),
            });
        }
    }
    out
}

// ─── softcap ──────────────────────────────────────────────────────────────────────────────────

/// Logits over `[-30, 30)`, the range `logits_tail.rs`'s timing draws, with every 97th at ±400
/// so the shader's clamp of `x / cap` runs too.
fn logits(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    (0..n)
        .map(|i| match i % 97 {
            0 => 400.0,
            1 => -400.0,
            _ => uniform(&mut rng, -30.0, 30.0),
        })
        .collect()
}

/// `softcap.comp`: `cap * safe_tanh(x / cap)`.
fn softcap_reference(x: &[f32], cap: f32) -> Vec<Bounded> {
    let c = Bounded::exact(cap);
    x.iter()
        .map(|&v| {
            c.mul(
                Bounded::exact(v)
                    .div(c)
                    .clamp(-SAFE_TANH_LIMIT, SAFE_TANH_LIMIT)
                    .tanh(),
            )
        })
        .collect()
}

fn run_softcap(be: &VulkanBackend, x: &[f32], cap: f32) -> Vec<f32> {
    let n = x.len();
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n);
    let dst = f32_output(&mut g, n);
    g.push(Op::Softcap {
        x: xi,
        dst,
        cap,
        n: n as u32,
    });
    run(be, &g, &[(xi, bytes(x))], dst, n)
}

fn softcap_cases() -> Vec<Case> {
    [
        (1000usize, 30.0f32),
        (262_144, 30.0),
        (262_145, 30.0),
        (4096, 50.0),
    ]
    .into_iter()
    .map(|(n, cap)| Case {
        family: "softcap",
        label: format!("n={n} cap={cap}"),
        stems: &["softcap"],
        tune: &[],
        run: Box::new(move |be| {
            let x = logits(n, 3 + n as u64);
            let got = run_softcap(be, &x, cap);
            let want = softcap_reference(&x, cap);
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

// ─── softmax ──────────────────────────────────────────────────────────────────────────────────

/// `softmax.comp`'s threads per row.
const SOFTMAX_THREADS: usize = 256;

/// The reference of a row-wise softmax of `x` (`rows` rows of `dim`) at `scale`, the host
/// evaluation in the kernel's shape with `exp32`, and each row's host reciprocal of its sum
/// ([`RowSums`]). Every exponent `x·scale − max` is above -87 on these inputs, so no weight is
/// subnormal.
fn softmax_reference(
    x: &[f32],
    dim: usize,
    scale: f32,
    exp32: fn(f32) -> f32,
) -> (Vec<Bounded>, RowSums) {
    let (mut want, mut host, mut invs, mut contraction) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let s = Bounded::exact(scale);
    for row in x.chunks(dim) {
        // The max of the rounded products is the rounded product of the max: the kernel's `m0`,
        // exact. Any shift cancels in the softmax, so it adds no error of its own.
        let m0 = row.iter().map(|&v| v * scale).fold(-1e30f32, f32::max);
        let m = Bounded::exact(m0);
        let e: Vec<Bounded> = row
            .iter()
            .map(|&v| Bounded::exact(v).mul(s).sub(m).exp())
            .collect();
        let inv = Bounded::exact(1.0).div(Bounded::sum(e.iter().copied()));
        want.extend(e.iter().map(|&e| e.mul(inv)));
        let e32: Vec<f32> = row.iter().map(|&v| exp32(v * scale - m0)).collect();
        let inv32 = 1.0 / workgroup_sum(&e32, SOFTMAX_THREADS);
        host.extend(e32.iter().map(|e| e * inv32));
        invs.push(f64::from(inv32));
        // An argument contracted into an fma at one `exp` site and rounded at the other differs
        // by the unfused less the fused value, which moves that weight by as much, relatively.
        let tot: f64 = e.iter().map(|e| e.v).sum();
        contraction.push(
            row.iter()
                .zip(&e)
                .map(|(&v, e)| {
                    let d = (v * scale - m0) - v.mul_add(scale, -m0);
                    e.v / tot * f64::from(d.abs()) / U32
                })
                .sum(),
        );
    }
    (
        want,
        RowSums {
            dim,
            host,
            inv: invs,
            contraction,
        },
    )
}

/// Run a softmax of `x` over rows of `dim` at `scale`, from a device buffer where `dynamic`.
fn run_softmax(be: &VulkanBackend, x: &[f32], dim: usize, scale: f32, dynamic: bool) -> Vec<f32> {
    let n = x.len();
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n);
    let sb = dynamic.then(|| f32_input(&mut g, 1));
    let dst = f32_output(&mut g, n);
    g.push(Op::Softmax {
        x: xi,
        dst,
        rows: (n / dim) as u32,
        dim: dim as u32,
        scale: if dynamic { 1.0 } else { scale },
        scale_buf: sb,
    });
    let mut bound = vec![(xi, bytes(x))];
    if let Some(sb) = sb {
        bound.push((sb, bytes(&[scale])));
    }
    run(be, &g, &bound, dst, n)
}

/// The softmax cases: rows, width, scale, and whether the scale comes from a buffer.
const SOFTMAX_SHAPES: [(usize, usize, f32, bool); 3] = [
    (64, 1000, 1.0, false),
    (4, 32_768, 0.7, false),
    (16, 4096, 0.5, true),
];

/// A softmax case's logits: uniform over `[-30, 30)`.
fn softmax_x(rows: usize, dim: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x50f7 ^ dim as u64);
    (0..rows * dim)
        .map(|_| uniform(&mut rng, -30.0, 30.0))
        .collect()
}

fn softmax_cases() -> Vec<Case> {
    SOFTMAX_SHAPES
        .into_iter()
        .map(|(rows, dim, scale, dynamic)| Case {
            family: "softmax",
            label: format!(
                "rows={rows} dim={dim} scale={scale}{}",
                if dynamic { " from a buffer" } else { "" }
            ),
            stems: if dynamic {
                &["softmax_dyn"]
            } else {
                &["softmax"]
            },
            tune: &[],
            run: Box::new(move |be| {
                let x = softmax_x(rows, dim);
                let got = run_softmax(be, &x, dim, scale, dynamic);
                let (want, sums) = softmax_reference(&x, dim, scale, host_exp);
                Outcome {
                    got,
                    mag: own_mag(&want),
                    want,
                    floor: None,
                    conforming: None,
                    row_sums: Some(sums),
                }
            }),
        })
        .collect()
}

// ─── argmax ───────────────────────────────────────────────────────────────────────────────────

/// `argmax.comp`'s sentinel: a logit at or below it never wins.
const ARGMAX_SENTINEL: f32 = -1e30;

/// Where the sentinel case puts each row's largest value.
const SENTINEL_PEAK: usize = 100;

/// The index `argmax.comp` returns for `row`: the lowest index of its largest logit above the
/// sentinel, or the highest such index where `highest` (the planted wrong tie rule), and 0 when
/// no logit is above the sentinel.
fn argmax_reference(row: &[f32], highest: bool) -> u32 {
    let mut best = (ARGMAX_SENTINEL, 0usize);
    for (i, &v) in row.iter().enumerate() {
        if v > best.0 || (highest && v == best.0 && v > ARGMAX_SENTINEL) {
            best = (v, i);
        }
    }
    best.1 as u32
}

/// Logits whose maximum is planted three times in each row (a third of the way in, half of that,
/// and near the end), so the tie rule decides the answer.
fn argmax_inputs(n: usize, rows: usize) -> Vec<f32> {
    let mut v = logits(n * rows, 7 + n as u64);
    for r in 0..rows {
        let row = &mut v[r * n..(r + 1) * n];
        let m = row.iter().copied().fold(f32::MIN, f32::max) + 1.0;
        row[n / 3 + r] = m;
        row[n - 1 - r] = m;
        row[(n / 3 + r) / 2] = m;
    }
    v
}

/// The ids `Op::Argmax` returns for `x`, as integers.
fn run_argmax(be: &VulkanBackend, x: &[f32], n: usize, rows: usize) -> Vec<u32> {
    let mut g = Graph::new();
    let xi = f32_input(&mut g, n * rows);
    let dst = f32_output(&mut g, rows);
    g.push(Op::Argmax {
        x: xi,
        dst,
        n: n as u32,
        rows: rows as u32,
    });
    run(be, &g, &[(xi, bytes(x))], dst, rows)
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Ids as exact outputs: every id here is under 2^24, so an f32 holds it.
fn ids_as_outputs(ids: impl IntoIterator<Item = u32>) -> Vec<f32> {
    ids.into_iter().map(|i| i as f32).collect()
}

fn argmax_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for n in [1000usize, 1024, 4096, 151_936, 262_144, 262_145] {
        for rows in [1usize, 3] {
            out.push(Case {
                family: "argmax",
                label: format!("n={n} rows={rows}"),
                stems: &["argmax_part", "argmax"],
                tune: &[],
                run: Box::new(move |be| {
                    let x = argmax_inputs(n, rows);
                    let got = ids_as_outputs(run_argmax(be, &x, n, rows));
                    let want: Vec<Bounded> = x
                        .chunks(n)
                        .map(|row| Bounded::exact(argmax_reference(row, false) as f32))
                        .collect();
                    Outcome {
                        got,
                        mag: vec![0.0; rows],
                        want,
                        floor: None,
                        conforming: None,
                        row_sums: None,
                    }
                }),
            });
        }
    }
    // Rows with nothing above the sentinel: far below it everywhere, with the row's largest value
    // at `SENTINEL_PEAK`, at the sentinel in one row and between it and the rest in the other. A
    // plain argmax gives `SENTINEL_PEAK`; the shaders give 0.
    out.push(Case {
        family: "argmax",
        label: "n=4096 rows=2 at and below the sentinel".into(),
        stems: &["argmax_part", "argmax"],
        tune: &[],
        run: Box::new(|be| {
            let n = 4096;
            let mut x = vec![3.0 * ARGMAX_SENTINEL; 2 * n];
            x[SENTINEL_PEAK] = ARGMAX_SENTINEL;
            x[n + SENTINEL_PEAK] = 2.0 * ARGMAX_SENTINEL;
            for row in x.chunks(n) {
                let plain = (0..n).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                assert_eq!(plain, SENTINEL_PEAK, "a plain argmax must disagree with 0");
            }
            let got = ids_as_outputs(run_argmax(be, &x, n, 2));
            let want: Vec<Bounded> = x
                .chunks(n)
                .map(|row| Bounded::exact(argmax_reference(row, false) as f32))
                .collect();
            assert!(want.iter().all(|w| w.v == 0.0), "the reference gives 0");
            Outcome {
                got,
                mag: vec![0.0; 2],
                want,
                floor: None,
                conforming: None,
                row_sums: None,
            }
        }),
    });
    out
}

// ─── plumbing ─────────────────────────────────────────────────────────────────────────────────

/// Which data-movement or single-rounding op a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plumb {
    Add,
    AddBias,
    MulVec,
    Scale,
    EmbedF16,
    EmbedBf16,
    CopyStrided,
}

impl Plumb {
    fn stems(self) -> &'static [&'static str] {
        match self {
            Plumb::Add => &["add"],
            Plumb::AddBias => &["add_bias"],
            Plumb::MulVec => &["mul_vec"],
            Plumb::Scale => &["scale"],
            Plumb::EmbedF16 => &["embed_gather_f16"],
            Plumb::EmbedBf16 => &["embed_gather_bf16"],
            Plumb::CopyStrided => &["copy_strided"],
        }
    }
}

const PLUMB_ROWS: usize = 8;
const PLUMB_N: usize = 1000;
/// A scale that rounds most products: not a power of two.
const PLUMB_SCALE: f32 = 1.7;
/// The embedding table's rows and width.
const EMBED_VOCAB: usize = 64;
const EMBED_NE: usize = 256;
/// The strided copy's source row stride, wider than the row it copies.
const COPY_STRIDE: usize = 1024;

/// Run a plumbing case and its reference.
fn plumb_outcome(be: &VulkanBackend, kind: Plumb) -> Outcome {
    let mut rng = Lcg::new(0x91b ^ kind as u64);
    let n = PLUMB_ROWS * PLUMB_N;
    let mut g = Graph::new();
    let (got, want): (Vec<f32>, Vec<Bounded>) = match kind {
        Plumb::Add | Plumb::AddBias | Plumb::MulVec => {
            let a = spread(&mut rng, n, 4.0);
            let blen = if kind == Plumb::Add { n } else { PLUMB_N };
            let b = spread(&mut rng, blen, 4.0);
            let (ai, dst) = (f32_input(&mut g, n), f32_output(&mut g, n));
            let bi = if kind == Plumb::Add {
                f32_input(&mut g, n)
            } else {
                f32_weight(&mut g, blen)
            };
            let (rows, cols) = (PLUMB_ROWS as u32, PLUMB_N as u32);
            g.push(match kind {
                Plumb::Add => Op::Add {
                    a: ai,
                    b: bi,
                    dst,
                    n: n as u32,
                },
                Plumb::AddBias => Op::AddBias {
                    x: ai,
                    bias: bi,
                    dst,
                    rows,
                    n: cols,
                },
                _ => Op::MulVec {
                    x: ai,
                    vec: bi,
                    dst,
                    rows,
                    n: cols,
                },
            });
            let got = run(be, &g, &[(ai, bytes(&a)), (bi, bytes(&b))], dst, n);
            let want = a
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let (x, y) = (Bounded::exact(x), Bounded::exact(b[i % blen]));
                    if kind == Plumb::MulVec {
                        x.mul(y)
                    } else {
                        x.add(y)
                    }
                })
                .collect();
            (got, want)
        }
        Plumb::Scale => {
            let x = spread(&mut rng, n, 4.0);
            let (xi, dst) = (f32_input(&mut g, n), f32_output(&mut g, n));
            g.push(Op::Scale {
                x: xi,
                dst,
                s: PLUMB_SCALE,
                n: n as u32,
            });
            let got = run(be, &g, &[(xi, bytes(&x))], dst, n);
            let s = Bounded::exact(PLUMB_SCALE);
            (got, x.iter().map(|&v| Bounded::exact(v).mul(s)).collect())
        }
        Plumb::EmbedF16 | Plumb::EmbedBf16 => {
            let (dtype, table): (DType, Vec<f32>) = {
                let t = spread(&mut rng, EMBED_VOCAB * EMBED_NE, 4.0);
                if kind == Plumb::EmbedF16 {
                    (
                        DType::F16,
                        t.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
                    )
                } else {
                    (
                        DType::Bf16,
                        t.iter().map(|&v| bf16::from_f32(v).to_f32()).collect(),
                    )
                }
            };
            let tbytes: Vec<u8> = if dtype == DType::F16 {
                infr_testkit::f16_bytes(&table)
            } else {
                table
                    .iter()
                    .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                    .collect()
            };
            let ids: Vec<i32> = (0..PLUMB_ROWS)
                .map(|r| ((r * 37 + 5) % EMBED_VOCAB) as i32)
                .collect();
            let ti = g.weight(TensorDesc::new(vec![EMBED_VOCAB, EMBED_NE], dtype));
            let ii = g.input(TensorDesc::new(vec![PLUMB_ROWS], DType::I32));
            let dst = f32_output(&mut g, PLUMB_ROWS * EMBED_NE);
            g.push(Op::EmbedGather {
                ids: ii,
                table: ti,
                dst,
                rows: PLUMB_ROWS as u32,
                ne: EMBED_NE as u32,
                scale: PLUMB_SCALE,
            });
            let ibytes = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
            let got = run(
                be,
                &g,
                &[(ti, tbytes), (ii, ibytes)],
                dst,
                PLUMB_ROWS * EMBED_NE,
            );
            let s = Bounded::exact(PLUMB_SCALE);
            let want = ids
                .iter()
                .flat_map(|&id| {
                    let at = id as usize * EMBED_NE;
                    table[at..at + EMBED_NE].to_vec()
                })
                .map(|v| Bounded::exact(v).mul(s))
                .collect();
            (got, want)
        }
        Plumb::CopyStrided => {
            let src = spread(&mut rng, PLUMB_ROWS * COPY_STRIDE, 4.0);
            let si = f32_input(&mut g, src.len());
            let dst = f32_output(&mut g, n);
            g.push(Op::CopyStrided {
                src: si,
                src_off: 3,
                src_stride: COPY_STRIDE as u32,
                dst,
                dst_off: 0,
                dst_stride: PLUMB_N as u32,
                rows: PLUMB_ROWS as u32,
                n: PLUMB_N as u32,
            });
            let got = run(be, &g, &[(si, bytes(&src))], dst, n);
            let want = (0..n)
                .map(|i| Bounded::exact(src[3 + (i / PLUMB_N) * COPY_STRIDE + i % PLUMB_N]))
                .collect();
            (got, want)
        }
    };
    Outcome {
        got,
        mag: own_mag(&want),
        want,
        floor: None,
        conforming: None,
        row_sums: None,
    }
}

fn plumbing_cases() -> Vec<Case> {
    use Plumb::*;
    [
        Add,
        AddBias,
        MulVec,
        Scale,
        EmbedF16,
        EmbedBf16,
        CopyStrided,
    ]
    .into_iter()
    .map(|kind| Case {
        family: "plumbing",
        label: format!("{kind:?}"),
        stems: kind.stems(),
        tune: &[],
        run: Box::new(move |be| plumb_outcome(be, kind)),
    })
    .collect()
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// `got` against `want` under the row of `stem`, judged as the family judges it.
fn judged(stem: &str, got: &[f32], want: &[Bounded], floor: Option<&[f32]>) -> (Score, bool) {
    let row = row_of(TABLE, stem).expect("a row");
    let s = score(row, got, want, &own_mag(want), floor);
    (s, floor.is_some())
}

/// The layernorm case the epsilon fault runs: its row 1 has a variance near `NORM_EPS`.
const PLANTED_LAYER: NormCase = NormCase {
    kind: NormKind::Layer,
    rows: 128,
    dim: 300,
};

/// A norm that adds the wrong epsilon (ten times too large, as a misread config key would) is
/// what the real kernel computes when the op's epsilon is that value. So the fault is the
/// layernorm run at `10·eps`, scored against the reference at `eps`; the same output passes
/// against the reference at the epsilon it ran with.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_norm_epsilon_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted wrong norm epsilon: no Vulkan device");
        return;
    };
    let c = PLANTED_LAYER;
    let inp = norm_inputs(&c, 0x0e5);
    let wrong = 10.0 * NORM_EPS;
    let got = run_norm(&be, &c, &inp, wrong);
    let row = row_of(TABLE, "layernorm").expect("a row");
    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
    let caught = score(row, &got, &want, &mag, Some(&floor));
    let err = caught
        .verdict()
        .expect_err("an epsilon ten times too large must exceed the bound");
    say!(
        "planted wrong norm epsilon on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let (want, mag, floor) = norm_reference(&c, &inp, wrong, host_exp);
    score(row, &got, &want, &mag, Some(&floor))
        .verdict()
        .unwrap_or_else(|why| panic!("the same output against the epsilon it ran with: {why}"));
}

/// A rope that drops its frequency divisor computes exactly what the build without divisors
/// computes. So the fault is the plain `rope` run at a large position, scored against the
/// divisors' reference; the same output passes against the reference without them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_rope_divisor_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted dropped rope divisor: no Vulkan device");
        return;
    };
    let pos0 = rope_ranges()[1].1;
    let x = rope_x(0xd1f);
    let (got, grids) =
        crate::recorder::capture_test_grids(|| run_rope(&be, RopeKind::Norm, false, &x, pos0));
    assert!(grids.iter().all(|(k, _)| *k == "rope"), "{grids:?}");
    let ff = rope_divisors(ROPE_DIM / 2);
    let want = rope_reference(RopeKind::Ff, &x, pos0, Some(&ff), ROPE_SINCOS_ABS);
    let (caught, rms) = judged("rope", &got, &want, None);
    let err = verdict(&caught, rms).expect_err("a dropped divisor must exceed the bound");
    say!(
        "planted dropped rope divisor on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let own = rope_reference(RopeKind::Norm, &x, pos0, None, ROPE_SINCOS_ABS);
    let (clean, rms) = judged("rope", &got, &own, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output without divisors: {why}"));
}

/// A softmax that never multiplies by its scale computes the softmax at scale 1: the real kernel
/// at scale 1, scored against the reference at 0.7; it passes against the reference at 1.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_softmax_scale_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted dropped softmax scale: no Vulkan device");
        return;
    };
    let (dim, scale) = (1000, 0.7f32);
    let x: Vec<f32> = {
        let mut rng = Lcg::new(0x5ca1);
        (0..64 * dim)
            .map(|_| uniform(&mut rng, -30.0, 30.0))
            .collect()
    };
    let got = run_softmax(&be, &x, dim, 1.0, false);
    let (want, _) = softmax_reference(&x, dim, scale, host_exp);
    let (caught, rms) = judged("softmax", &got, &want, None);
    let err = verdict(&caught, rms).expect_err("an unscaled softmax must exceed the bound");
    say!(
        "planted dropped softmax scale on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let (want, _) = softmax_reference(&x, dim, 1.0, host_exp);
    let (clean, rms) = judged("softmax", &got, &want, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output at scale 1: {why}"));
}

/// A softcap of the wrong cap is the real kernel at that cap: run at 30, scored against 50.
/// And GELU in place of SiLU is the real GELU kernel scored against SiLU's reference. Each passes
/// against its own.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_softcap_and_activation_exceed_the_bound() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted wrong softcap and activation: no Vulkan device");
        return;
    };
    let x = logits(4096, 0xcab);
    let got = run_softcap(&be, &x, 30.0);
    let (caught, rms) = judged("softcap", &got, &softcap_reference(&x, 50.0), None);
    let err = verdict(&caught, rms).expect_err("a cap of 30 must exceed the bound of 50");
    say!("planted wrong softcap on {}: {err}", device_of(&be));
    let (clean, rms) = judged("softcap", &got, &softcap_reference(&x, 30.0), None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output at its own cap: {why}"));

    let (gate, up) = act_inputs(0x6e1);
    let got = run_act(&be, ActKind::Gelu, &gate, &up);
    let silu_ref = act_reference(Activation::Silu, None, &gate, &up);
    let (caught, rms) = judged("gelu_mul", &got, &silu_ref, None);
    let err = verdict(&caught, rms).expect_err("GELU must exceed SiLU's bound");
    say!("planted GELU for SiLU on {}: {err}", device_of(&be));
    let own = act_reference(Activation::Gelu, None, &gate, &up);
    let (clean, rms) = judged("gelu_mul", &got, &own, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output as GELU: {why}"));
}

/// The tie rule has teeth: on the rows whose maximum is planted three times, a reference that
/// keeps the highest index of a tie disagrees with the kernel, which keeps the lowest.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_argmax_tie_rule_disagrees_with_the_gpu() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted wrong argmax tie rule: no Vulkan device");
        return;
    };
    let (n, rows) = (151_936, 3);
    let x = argmax_inputs(n, rows);
    let got = run_argmax(&be, &x, n, rows);
    let lowest: Vec<u32> = x.chunks(n).map(|r| argmax_reference(r, false)).collect();
    let highest: Vec<u32> = x.chunks(n).map(|r| argmax_reference(r, true)).collect();
    say!(
        "argmax ties on {}: the kernel {got:?}, lowest {lowest:?}, highest {highest:?}",
        device_of(&be)
    );
    assert_eq!(got, lowest);
    assert!(
        got.iter().zip(&highest).all(|(g, h)| g != h),
        "the highest-index rule must miss every tie"
    );
}

/// The text of `stem`'s shader source, from the file `build.rs` compiles it from.
fn source_of(stem: &str) -> (&'static [&'static str], String) {
    let args = crate::precision_table::BUILT_ARGS
        .iter()
        .find(|(s, _)| *s == stem)
        .unwrap_or_else(|| panic!("no built stem {stem}"))
        .1;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(args.last().expect("a stem's arguments end with its source"));
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    (args, text)
}

/// `stem`'s shader with each `(from, to)` edit made where `from` occurs exactly once, compiled
/// with the build's arguments for the stem.
pub(super) fn edited(stem: &str, edits: &[(&str, &str)]) -> Vec<u32> {
    let (args, mut text) = source_of(stem);
    for (from, to) in edits {
        assert_eq!(
            text.matches(from).count(),
            1,
            "`{from}` is not in {stem}'s source exactly once"
        );
        text = text.replacen(from, to, 1);
    }
    crate::shader_scan::compile_source(args, &text)
}

/// A built or edited `rmsnorm.comp` (its base build: `x`, `w`, `y`, push `rows, dim, eps`) over
/// `rows` rows of `x`.
fn run_norm_spv(
    be: &VulkanBackend,
    name: &'static str,
    spv: &[u32],
    x: &[f32],
    w: &[f32],
    rows: usize,
    eps: f32,
) -> Vec<f32> {
    let dim = w.len();
    let k = be.kernel_sg(name, spv, 3, 12, SUBGROUP as u32);
    let mut push = [0u8; 12];
    push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&eps.to_ne_bytes());
    be.run_kernel(k, &[x, w], rows * dim, &push, rows as u32)
        .expect("run the norm")
}

/// A built or edited `softmax.comp` (its push-constant build: `x`, `y`, push `rows, dim, scale`)
/// over rows of `dim`.
fn run_softmax_spv(
    be: &VulkanBackend,
    name: &'static str,
    spv: &[u32],
    x: &[f32],
    dim: usize,
    scale: f32,
) -> Vec<f32> {
    let rows = x.len() / dim;
    let k = be.kernel_sg(name, spv, 2, 12, SUBGROUP as u32);
    let mut push = [0u8; 12];
    push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&scale.to_ne_bytes());
    be.run_kernel(k, &[x], rows * dim, &push, rows as u32)
        .expect("run the softmax")
}

/// `rmsnorm.comp`'s f32 sum of squares, and the planted copy's, whose accumulator clears its low
/// 13 mantissa bits (keeping f16's ten) after every add. Integer bitmask truncation keeps the copy
/// free of the f16 extensions, prevents drivers from eliding an `unpackHalf2x16(packHalf2x16(…))`
/// round-trip back to f32, and avoids driver-dependent `packHalf2x16` rounding modes.
const SS_LINE: &str = "{ float v = x[base + i]; ss += v * v; }";
const F16_SS_LINE: &str =
    "{ float v = x[base + i]; ss = uintBitsToFloat(floatBitsToUint(ss + v * v) & 0xFFFFE000u); }";

/// `softmax.comp`'s scale and row sum, and the planted copies': the scale and the row sum's
/// accumulator each with their low 13 mantissa bits cleared (f16's ten kept). Integer bitmask
/// truncation keeps the copy free of the f16 extensions, prevents drivers from eliding an
/// `unpackHalf2x16(packHalf2x16(…))` round-trip back to f32, and truncates deterministically
/// regardless of a driver's `packHalf2x16` rounding mode.
const SOFTMAX_SCALE_LINE: &str = "float scale = pc.scale;";
const TRUNCATED_SCALE_LINE: &str =
    "float scale = uintBitsToFloat(floatBitsToUint(pc.scale) & 0xFFFFE000u);";
const SOFTMAX_SUM_LINE: &str = "sum += exp(x[base + i] * scale - m0);";
const F16_SUM_LINE: &str =
    "sum = uintBitsToFloat(floatBitsToUint(sum + exp(x[base + i] * scale - m0)) & 0xFFFFE000u);";

/// A precision fault in a reduction: `rmsnorm.comp` with its sum of squares accumulated in f16,
/// built by `glslc` and scored as the norm family scores `rmsnorm`, on its 4096-wide case (16
/// terms a thread). Red unless the bound or the RMS catches it; the built kernel passes the same
/// check on the same inputs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_sum_of_squares_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted f16 sum of squares: no Vulkan device");
        return;
    };
    let (kind, rows, dim) = NORM_SHAPES[1];
    assert_eq!(
        (kind, dim),
        (NormKind::Rms, 4096),
        "the 4096-wide rmsnorm case"
    );
    let c = NormCase { kind, rows, dim };
    let inp = norm_inputs(&c, 0x0e5);
    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
    let row = row_of(TABLE, "rmsnorm").expect("a row");
    let copy = edited("rmsnorm", &[(SS_LINE, F16_SS_LINE)]);
    let got = run_norm_spv(
        &be,
        "rmsnorm_planted_f16_ss",
        &copy,
        &inp.x,
        &inp.w,
        rows,
        NORM_EPS,
    );
    let caught = score(row, &got, &want, &mag, Some(&floor));
    let err = caught
        .verdict()
        .expect_err("an f16 sum of squares must fail the norm's check");
    say!(
        "planted f16 sum of squares on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let built = run_norm_spv(
        &be,
        "rmsnorm",
        crate::gemm::rmsnorm_spv(),
        &inp.x,
        &inp.w,
        rows,
        NORM_EPS,
    );
    score(row, &built, &want, &mag, Some(&floor))
        .verdict()
        .unwrap_or_else(|why| panic!("the built kernel on the same inputs: {why}"));
}

/// Precision faults in the softmax: `softmax.comp` with its scale cut to f16's mantissa, and
/// with its row sum accumulated in f16, each built by `glslc` and run on the 32768-wide case at
/// scale 0.7 (not a short mantissa, so the cut moves it; 128 terms a thread), and judged as the
/// family judges it: the bound, and the row sums ([`row_sum_score`]). Red unless the bound catches
/// each, and unless the row sums catch the f16 sum (the cut scale changes every weight but not
/// how they normalise, so its rows still sum to one); the built kernel passes both on the same
/// inputs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_narrow_softmax_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted narrow softmax: no Vulkan device");
        return;
    };
    let (rows, dim, scale, dynamic) = SOFTMAX_SHAPES[1];
    assert_eq!(
        (dim, scale, dynamic),
        (32_768, 0.7, false),
        "the 32768-wide softmax case"
    );
    let x = softmax_x(rows, dim);
    let (want, sums) = softmax_reference(&x, dim, scale, host_exp);
    let truncated = edited("softmax", &[(SOFTMAX_SCALE_LINE, TRUNCATED_SCALE_LINE)]);
    let f16_sum = edited("softmax", &[(SOFTMAX_SUM_LINE, F16_SUM_LINE)]);
    for (name, spv, what, by_sums) in [
        (
            "softmax_planted_truncated_scale",
            &truncated,
            "scale cut to f16's mantissa",
            false,
        ),
        ("softmax_planted_f16_sum", &f16_sum, "f16 row sum", true),
    ] {
        let got = run_softmax_spv(&be, name, spv, &x, dim, scale);
        let (caught, rms) = judged("softmax", &got, &want, None);
        let err = verdict(&caught, rms).expect_err("a narrow softmax step must exceed the bound");
        let rs = row_sum_score(&got, &sums);
        say!(
            "planted {what} on {}, caught by the worst-case bound: {err}; {rs}, {:.1}x its limit",
            device_of(&be),
            rs.rms / rs.limit()
        );
        if by_sums {
            rs.verdict()
                .expect_err("an f16 row sum must fail the row-sum check");
        }
    }
    let built = run_softmax_spv(&be, "softmax", crate::gemm::softmax_spv(), &x, dim, scale);
    let (clean, rms) = judged("softmax", &built, &want, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the built kernel on the same inputs: {why}"));
    let rs = row_sum_score(&built, &sums);
    say!("the built softmax on the same inputs: {rs}");
    rs.verdict()
        .unwrap_or_else(|why| panic!("the built kernel's row sums: {why}"));
}

/// `rmsnorm.comp`'s scale line, and the planted copy's.
const RSQRT_LINE: &str = "float scale = inversesqrt(tot / float(pc.dim) + pc.eps);";
const ONE_OVER_SQRT_LINE: &str = "float scale = 1.0 / sqrt(tot / float(pc.dim) + pc.eps);";
/// The same copy with the scale `precise`, so the compiler may not fold the reciprocal of the
/// root back into one `inversesqrt`.
const PRECISE_ONE_OVER_SQRT_LINE: &str =
    "precise float scale = 1.0 / sqrt(tot / float(pc.dim) + pc.eps);";

/// Rows whose every step before the scale is exact, so a row's output 1 is the kernel's
/// `inversesqrt` of a known argument: small integers (each square, and the row's sum of squares,
/// exact in f32), a 1 at element 1 so its output is the scale itself, a weight of ones, a
/// power-of-two width (the mean square is the exact quotient) and no epsilon.
fn scale_probe_rows(rows: usize, dim: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x5c41e);
    let mut x: Vec<f32> = (0..rows * dim)
        .map(|_| (rng.bits() % 61) as f32 - 30.0)
        .collect();
    for row in x.chunks_mut(dim) {
        row[1] = 1.0;
    }
    x
}

/// How far each probe row's scale (its output 1) lies from the exact reciprocal root of its
/// exact mean square: the most ulps any row reaches, and the most of its spec bound (the
/// quotient's [`DIV_ULPS`] and `inversesqrt`'s [`RSQRT_ULPS`], [`Bounded`]) any row uses.
fn worst_scale(x: &[f32], got: &[f32], dim: usize) -> (f64, f64) {
    x.chunks(dim)
        .zip(got.chunks(dim))
        .map(|(row, out)| {
            let ss: f32 = row.iter().map(|&v| v * v).sum();
            let want = Bounded::exact(ss).div(Bounded::exact(dim as f32)).rsqrt();
            let err = (f64::from(out[1]) - want.v).abs();
            (err / ulp32(want.v), err / want.e)
        })
        .fold((0.0, 0.0), |(u, r), (eu, er)| {
            (f64::max(u, eu), f64::max(r, er))
        })
}

/// The plan's planted fault: `inversesqrt` replaced by `1/sqrt` in a copy of `rmsnorm.comp`,
/// built by `glslc` with the stem's build arguments and run beside the built kernel on the same
/// inputs, once as written and once with the scale `precise` (a compiler may otherwise fold
/// `1.0 / sqrt(x)` back into the same reciprocal-root instruction, and then the copy is the
/// built kernel in all but its SPIR-V). MEASUREMENT, not a gate: the copy's `sqrt` inherits
/// `1/inversesqrt` and its `/` adds [`DIV_ULPS`] more, so the spec lets it land several ulp off,
/// and a scale past `inversesqrt`'s own [`RSQRT_ULPS`] can still sit inside the family's bound,
/// which also allows the quotient `tot / dim` its [`DIV_ULPS`]. A gate on it would fail a
/// conforming driver whose `sqrt` and `/` are correctly rounded, which gives the copy no visible
/// error. It prints how many outputs each copy moved, each kernel's worst ratio to the norm
/// family's bound, and each kernel's scale on rows where nothing before the scale rounds
/// ([`scale_probe_rows`]), in ulps of the exact reciprocal root and as a fraction of the bound
/// for the built kernel's formula (the quotient's [`DIV_ULPS`], then [`RSQRT_ULPS`]).
///
/// What it asserts: the copy is not the built kernel (its SPIR-V differs), and the built kernel's
/// scale stays within its bound on the probe rows.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_rsqrt_as_one_over_sqrt_is_measured() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the planted 1/sqrt: no Vulkan device");
        return;
    };
    let copy = edited("rmsnorm", &[(RSQRT_LINE, ONE_OVER_SQRT_LINE)]);
    let precise = edited("rmsnorm", &[(RSQRT_LINE, PRECISE_ONE_OVER_SQRT_LINE)]);
    let built = crate::gemm::rmsnorm_spv();
    for spv in [&copy, &precise] {
        assert_ne!(
            spv.as_slice(),
            built,
            "the edit changed nothing in the SPIR-V"
        );
    }
    let kernels = [
        ("rmsnorm", built),
        ("rmsnorm_planted_sqrt", copy.as_slice()),
        ("rmsnorm_planted_sqrt_precise", precise.as_slice()),
    ];
    // The family's own case, through both kernels.
    let c = NormCase {
        kind: NormKind::Rms,
        rows: 128,
        dim: 300,
    };
    let inp = norm_inputs(&c, 0x0e5);
    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
    let row = row_of(TABLE, "rmsnorm").expect("a row");
    let mut outputs = Vec::new();
    for (name, spv) in kernels {
        let got = run_norm_spv(&be, name, spv, &inp.x, &inp.w, c.rows, NORM_EPS);
        let s = score(row, &got, &want, &mag, Some(&floor));
        say!(
            "{name} on {}: {} ({s})",
            device_of(&be),
            match s.verdict() {
                Ok(()) => "passes".to_string(),
                Err(_) => format!("caught by {}", caught_by(&s)),
            }
        );
        outputs.push(got);
    }
    for ((name, _), out) in kernels.iter().zip(&outputs).skip(1) {
        let moved = outputs[0]
            .iter()
            .zip(out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        say!("{name} moved {moved} of {} outputs", out.len());
    }
    // The scale alone, on rows where nothing before it rounds.
    let (rows, dim) = (8192, 256);
    let x = scale_probe_rows(rows, dim);
    let ones = vec![1.0f32; dim];
    let mut ratios = Vec::new();
    for (name, spv) in kernels {
        let got = run_norm_spv(&be, name, spv, &x, &ones, rows, 0.0);
        let (ulps, ratio) = worst_scale(&x, &got, dim);
        say!(
            "{name} scale over {rows} exact arguments on {}: worst {ulps:.3} ulp of the exact \
             root, {ratio:.4} of the bound",
            device_of(&be)
        );
        ratios.push(ratio);
    }
    assert!(
        ratios[0] <= 1.0,
        "the built kernel's scale is {}x its bound",
        ratios[0]
    );
}

// ─── the reduction orders, measured ───────────────────────────────────────────────────────────

/// `softmax.comp`'s reciprocal and output lines.
const SOFTMAX_INV_LINE: &str = "float inv = 1.0 / tot;";
const SOFTMAX_OUT_LINE: &str = "y[base + i] = exp(x[base + i] * scale - m0) * inv;";

/// Rows each order class is measured on.
const ORDER_ROWS: usize = 64;

/// Values whose squares are exact in f32 (at most 12 significant bits) over sixteen binades with
/// random signs, so a sum of them or of their squares rounds on most rows and only the order of
/// the adds decides its bits. Each row starts with 1, the element the measured copies write their
/// row's sum through unchanged.
fn order_inputs(rows: usize, dim: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x03d3 ^ dim as u64);
    let mut x: Vec<f32> = (0..rows * dim)
        .map(|_| {
            let m = (rng.bits() % 4095 + 1) as f32;
            let e = (rng.bits() % 17) as i32 - 8;
            let sign = if rng.bits().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign * m * 2f32.powi(e - 12)
        })
        .collect();
    for row in x.chunks_mut(dim) {
        row[0] = 1.0;
    }
    x
}

/// One row-sum class [`measure_elementwise_orders`] measures: its name, the edited kernel's name
/// and SPIR-V, its threads per row, the norm's forms whose sums of squares it compares (the
/// adopted one first, [`norm_forms`]) or `None` where the terms are the elements, and the widths
/// it runs at.
struct OrderClass<'a> {
    class: &'static str,
    name: &'static str,
    spv: &'a [u32],
    threads: usize,
    squares: Option<&'static [(&'static str, NormForm)]>,
    dims: &'static [usize],
}

/// MEASUREMENT, not a gate (called by `measure_reduction_orders`): whether the norms' and the
/// softmax's row sums add in the order their floors model ([`workgroup_sum`]: strided threads,
/// [`adjacent_tree`] over 32-lane subgroups, the subgroups' partials in order), bit for bit, on
/// this device, and which of a norm's enumerated forms ([`norm_forms`]) its sum equals. Edited
/// copies of the kernels write the row's sum where the output was: `rmsnorm` and `rmsnorm_wide`
/// with the scale replaced by the sum of squares (observed at element 0, whose `x` and `w` are
/// 1), the softmax with its terms replaced by the raw logits and every output by the row sum. The
/// inputs keep every term exact ([`order_inputs`]), so only the adds round: a form that differs
/// from another only in what it fuses gives the same sum (an fma of an exact square rounds as an
/// add of it), so the forms a sum matches say in what order the device adds the squares
/// (`rmsnorm_wide`'s `dot(v, v)`), not whether it contracts. What it asserts: most sums round, so
/// a match says something.
pub(super) fn measure_elementwise_orders() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the elementwise orders: no Vulkan device");
        return;
    };
    let device = device_of(&be);
    let tot_scale = "float scale = tot;";
    let norm = edited("rmsnorm", &[(RSQRT_LINE, tot_scale)]);
    let wide = edited("rmsnorm_wide", &[(RSQRT_LINE, tot_scale)]);
    let softmax = edited(
        "softmax",
        &[
            (SOFTMAX_SUM_LINE, "sum += x[base + i];"),
            (SOFTMAX_INV_LINE, "float inv = tot;"),
            (SOFTMAX_OUT_LINE, "y[base + i] = inv;"),
        ],
    );
    let class = |class, name, spv, threads, squares, dims| OrderClass {
        class,
        name,
        spv,
        threads,
        squares,
        dims,
    };
    let classes = [
        class(
            "norm",
            "rmsnorm_order",
            &norm,
            256,
            Some(norm_forms(NormKind::Rms)),
            &[300, 4096],
        ),
        class(
            "norm, wide",
            "rmsnorm_wide_order",
            &wide,
            1024,
            Some(norm_forms(NormKind::RmsWide)),
            &[4096],
        ),
        class(
            "softmax",
            "softmax_order",
            &softmax,
            SOFTMAX_THREADS,
            None,
            &[1000, 32_768],
        ),
    ];
    for OrderClass {
        class,
        name,
        spv,
        threads,
        squares,
        dims,
    } in classes
    {
        for &dim in dims {
            let x = order_inputs(ORDER_ROWS, dim);
            let got = match squares {
                Some(_) => run_norm_spv(&be, name, spv, &x, &vec![1.0; dim], ORDER_ROWS, 0.0),
                None => run_softmax_spv(&be, name, spv, &x, dim, 1.0),
            };
            let sums: Vec<f32> = got.chunks(dim).map(|out| out[0]).collect();
            // Each form's row sums, the adopted one first.
            let floors: Floors = match squares {
                Some(forms) => forms
                    .iter()
                    .map(|&(form, f)| {
                        let host = x
                            .chunks(dim)
                            .map(|row| square_sum(row, threads, f.squares))
                            .collect();
                        (form, host)
                    })
                    .collect(),
                None => vec![(
                    WRITTEN,
                    x.chunks(dim)
                        .map(|row| workgroup_sum(row, threads))
                        .collect(),
                )],
            };
            let rounded = x
                .chunks(dim)
                .zip(&floors[0].1)
                .filter(|(row, &host)| {
                    let exact: f64 = row
                        .iter()
                        .map(|&t| f64::from(if squares.is_some() { t * t } else { t }))
                        .sum();
                    f64::from(host) != exact
                })
                .count();
            let figures = order_figures(&sums, &floors);
            let differ = figures[0].1;
            let verdict = if differ == 0 {
                "matches bit for bit".to_string()
            } else {
                format!("{differ} of {ORDER_ROWS} row sums differ")
            };
            let forms_note = if squares.is_none() {
                String::new()
            } else {
                format!("; {}", forms_note(&figures))
            };
            say!(
                "order {class} (`{name}` dim={dim}) on {device}: {verdict}{forms_note}; {rounded} \
                 of {ORDER_ROWS} sums round"
            );
            assert!(
                rounded > ORDER_ROWS / 2,
                "`{name}` dim={dim}: only {rounded} of {ORDER_ROWS} sums round, so the inputs say \
                 nothing of order"
            );
        }
    }
}

// ─── the rope workaround, measured ────────────────────────────────────────────────────────────

/// `rope.comp`'s sine-and-cosine and divisor lines, and the built-ins that would replace them.
const SINCOS_LINE: &str = "vec2 sc = rope_sincos(ang);";
const NATIVE_SINCOS_LINE: &str = "vec2 sc = vec2(sin(ang), cos(ang));";
const EXACT_DIV_LINE: &str = "ang = exact_div(ang, ff[i]);";
const NATIVE_DIV_LINE: &str = "ang = ang / ff[i];";

/// Tokens per range of the measurement, one head of [`ROPE_HD`] each.
const MEASURE_T: usize = 256;

/// One rope build [`measure_rope_native_sincos`] runs: its label, kernel name and SPIR-V, whether
/// it takes the divisors, and whether its sine and cosine and its `/` are the built-ins.
#[derive(Clone, Copy)]
struct RopeVariant<'a> {
    label: &'static str,
    name: &'static str,
    spv: &'a [u32],
    ff: bool,
    native_sincos: bool,
    native_div: bool,
}

/// The first position of each range [`measure_rope_native_sincos`] takes.
fn measure_ranges() -> [(&'static str, u32); 4] {
    let max = infr_core::math::ROPE_ANGLE_MAX as u32;
    [
        ("small", 0),
        ("mid", 4096),
        ("large", 131_070 - MEASURE_T as u32 / 2),
        ("max", max + 1 - MEASURE_T as u32),
    ]
}

/// MEASUREMENT for plan 23 S10, not a gate: what a rope with the `sin`, `cos` and `/` built-ins
/// in place of `rope_angle.glsl`'s workaround (`rope_sincos`, `exact_div`) computes. Edited
/// copies of `rope.comp` (the plain and the divisor builds) run on inputs whose pairs are
/// `(1, 0)`, so each pair's outputs are the kernel's cosine and sine of its angle exactly, over
/// [`MEASURE_T`] positions from each range's start, and are compared with the sine and cosine of
/// the CPU's f32 angle.
///
/// Each variant is judged against the spec's bound for its own formula, per angle: the angle's
/// own error against the CPU's (none where it is the CPU's bits; for a native `/`, its
/// [`DIV_ULPS`] plus the CPU quotient's [`ROUNDED_ULPS`], which sine and cosine carry through at
/// most unchanged) plus the sine's and cosine's
/// (`rope_sincos`'s [`ROPE_SINCOS_ABS`], or the built-ins' [`SPEC_SINCOS_ABS`] on `[-π, π]`).
/// Outside `[-π, π]` the spec gives the built-ins no bound at all, so those angles are counted,
/// not judged. Each line also gives the worst error as a fraction of [`ROPE_SINCOS_ABS`], the
/// bound the rope family holds the built kernels to, which is the workaround's and not the spec's.
///
/// What it asserts: the built kernels stay within [`ROPE_SINCOS_ABS`], so the comparison is
/// against a kernel that meets it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_rope_native_sincos() {
    let Some(be) = backend(&[]) else {
        say!("SKIPPED the rope built-ins measurement: no Vulkan device");
        return;
    };
    let device = device_of(&be);
    let freqs = infr_core::math::rope_freqs(ROPE_THETA, ROPE_HD);
    let ff = rope_divisors(ROPE_HD / 2);
    let native_plain = edited("rope", &[(SINCOS_LINE, NATIVE_SINCOS_LINE)]);
    let native_ff = edited(
        "rope_ff",
        &[
            (SINCOS_LINE, NATIVE_SINCOS_LINE),
            (EXACT_DIV_LINE, NATIVE_DIV_LINE),
        ],
    );
    let native_sincos_ff = edited("rope_ff", &[(SINCOS_LINE, NATIVE_SINCOS_LINE)]);
    let native_div_ff = edited("rope_ff", &[(EXACT_DIV_LINE, NATIVE_DIV_LINE)]);
    let v = |label, name, spv, ff, native_sincos, native_div| RopeVariant {
        label,
        name,
        spv,
        ff,
        native_sincos,
        native_div,
    };
    let variants = [
        v(
            "built rope",
            "rope",
            crate::gemm::rope_spv(),
            false,
            false,
            false,
        ),
        v(
            "native sin/cos",
            "rope_native_sincos",
            &native_plain,
            false,
            true,
            false,
        ),
        v(
            "built rope_ff",
            "rope_ff",
            crate::gemm::rope_ff_spv(),
            true,
            false,
            false,
        ),
        v(
            "ff, native sin/cos",
            "rope_ff_native_sincos",
            &native_sincos_ff,
            true,
            true,
            false,
        ),
        v(
            "ff, native /",
            "rope_ff_native_div",
            &native_div_ff,
            true,
            false,
            true,
        ),
        v(
            "ff, native sin/cos and /",
            "rope_ff_native_all",
            &native_ff,
            true,
            true,
            true,
        ),
    ];
    let x: Vec<f32> = (0..MEASURE_T * ROPE_HD)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect();
    say!(
        "rope built-ins on {device}: worst |error| of sin and cos against the CPU angle's; as a \
         fraction of the spec's bound for the variant's own formula over the angles the spec \
         bounds; and as a fraction of the rope family's ROPE_SINCOS_ABS ({ROPE_SINCOS_ABS:e})"
    );
    for (range, pos0) in measure_ranges() {
        for variant in &variants {
            let RopeVariant {
                label,
                name,
                spv,
                ff: with_ff,
                native_sincos,
                native_div,
            } = *variant;
            let mut push = [0u8; 28];
            push[0..4].copy_from_slice(&(MEASURE_T as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&1u32.to_ne_bytes());
            push[8..12].copy_from_slice(&(ROPE_HD as u32).to_ne_bytes());
            push[12..16].copy_from_slice(&(ROPE_HD as u32).to_ne_bytes());
            push[16..20].copy_from_slice(&ROPE_THETA.to_ne_bytes());
            push[20..24].copy_from_slice(&pos0.to_ne_bytes());
            let n_buf = if with_ff { 4 } else { 3 };
            let k = be.kernel(name, spv, n_buf, 28);
            let inputs: Vec<&[f32]> = if with_ff {
                vec![&x, &freqs, &ff]
            } else {
                vec![&x, &freqs]
            };
            let got = be
                .run_kernel(k, &inputs, x.len(), &push, (MEASURE_T as u32).div_ceil(64))
                .expect("run the rope");
            let (mut worst, mut worst_spec, mut bounded, mut unbounded) =
                (0.0f64, 0.0f64, 0usize, 0usize);
            for (t, out) in got.chunks(ROPE_HD).enumerate() {
                let pos = pos0 + t as u32;
                for i in 0..ROPE_HD / 2 {
                    let theta = rope_angle(pos, freqs[i], with_ff.then(|| ff[i]));
                    let t = f64::from(theta);
                    let err = (f64::from(out[2 * i]) - t.cos())
                        .abs()
                        .max((f64::from(out[2 * i + 1]) - t.sin()).abs());
                    let err = if err.is_nan() { f64::INFINITY } else { err };
                    worst = worst.max(err);
                    // The native quotient is within DIV_ULPS of the exact one, the CPU's within
                    // half an ulp of it.
                    let angle_err = if native_div {
                        (DIV_ULPS + ROUNDED_ULPS) * ulp32(t)
                    } else {
                        0.0
                    };
                    let sincos = if !native_sincos {
                        ROPE_SINCOS_ABS
                    } else if t.abs() <= std::f64::consts::PI + angle_err {
                        SPEC_SINCOS_ABS
                    } else {
                        unbounded += 1;
                        continue;
                    };
                    bounded += 1;
                    worst_spec = worst_spec.max(err / (angle_err + sincos));
                }
            }
            say!(
                "  {range:<5} pos {pos0}..{} {label:<26} worst {worst:.3e}; {worst_spec:.4} of its \
                 spec bound over {bounded} angles, {unbounded} angles outside any spec bound; \
                 {:.3} of ROPE_SINCOS_ABS",
                pos0 + MEASURE_T as u32 - 1,
                worst / ROPE_SINCOS_ABS,
            );
            if name == "rope" || name == "rope_ff" {
                assert!(
                    worst <= ROPE_SINCOS_ABS,
                    "the built `{name}` misses the rope bound in range {range}: {worst:e}"
                );
            }
        }
    }
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

#[test]
fn every_elementwise_case_expects_built_stems_whose_rows_name_its_family() {
    let mut families = BTreeSet::new();
    for case in cases() {
        for stem in case.stems {
            assert!(
                crate::precision_table::BUILT_STEMS.contains(stem),
                "{}: `{stem}` is not a built stem",
                case.label
            );
        }
        row_for(case.family, case.stems).unwrap_or_else(|why| panic!("{}: {why}", case.label));
        families.insert(case.family);
    }
    assert_eq!(
        families,
        CASE_IDS.iter().copied().collect(),
        "every family has cases"
    );
}

/// The planted copies edit lines the shaders still have, exactly once each.
#[test]
fn the_planted_edits_find_their_lines() {
    for (stem, line) in [
        ("rmsnorm", RSQRT_LINE),
        ("rmsnorm", SS_LINE),
        ("softmax", SOFTMAX_SCALE_LINE),
        ("softmax", SOFTMAX_SUM_LINE),
        ("softmax", SOFTMAX_INV_LINE),
        ("softmax", SOFTMAX_OUT_LINE),
        ("rmsnorm_wide", RSQRT_LINE),
        ("rope", SINCOS_LINE),
        ("rope_ff", SINCOS_LINE),
        ("rope_ff", EXACT_DIV_LINE),
    ] {
        let (_, text) = source_of(stem);
        assert_eq!(text.matches(line).count(), 1, "{stem}: `{line}`");
    }
}

/// [`SAFE_TANH_LIMIT`] and GELU's constants are what the shaders write.
#[test]
fn the_softcap_clamp_is_the_shaders() {
    let tanh = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/safe_tanh.glsl"),
    )
    .expect("read safe_tanh.glsl");
    assert!(
        tanh.contains(&format!(
            "const float SAFE_TANH_LIMIT = {SAFE_TANH_LIMIT:.1};"
        )),
        "safe_tanh.glsl's clamp is not {SAFE_TANH_LIMIT}"
    );
    let (_, act) = source_of("gelu_mul");
    assert!(act.contains("0.7978845608028654 * (g + 0.044715 * g * g * g)"));
}

/// The bound's arithmetic on hand-worked steps: a correctly rounded op allows half an ulp, a
/// product carries its operands' errors, `inversesqrt` widens by its interval and two ulp, and a
/// sum adds `2·γ(n)` of its terms' magnitudes.
#[test]
fn the_bounded_steps_follow_the_spec() {
    assert_eq!(ulp32(1.0), 2f64.powi(-23));
    assert_eq!(ulp32(1.5), 2f64.powi(-23));
    assert_eq!(ulp32(2.0), 2f64.powi(-22));
    let one = Bounded::exact(1.0);
    assert_eq!(one.add(one).e, 0.5 * 2f64.powi(-22));
    let a = Bounded { v: 2.0, e: 0.25 };
    let b = Bounded { v: 3.0, e: 0.5 };
    let p = a.mul(b);
    assert_eq!(p.v, 6.0);
    assert_eq!(
        p.e,
        2.0 * 0.5 + 3.0 * 0.25 + 0.25 * 0.5 + 0.5 * ulp32(6.0 + 1.875)
    );
    let r = Bounded { v: 4.0, e: 0.0 }.rsqrt();
    assert_eq!(r.v, 0.5);
    assert_eq!(r.e, RSQRT_ULPS * ulp32(0.5));
    let s = Bounded::sum([one, one, one]);
    assert_eq!(s.v, 3.0);
    assert_eq!(s.e, bound::BOUND_FACTOR * bound::gamma(3) * 3.0);
    // tanh near zero: the inherited bound is absolute, a few exp ulps, not relative to tanh(x).
    let t = Bounded::exact(1e-6).tanh();
    assert!(t.e > 1e-7 && t.e < 1e-5, "{t:?}");
}

/// Each reference sits within its own bound of a plain f32 evaluation on the host, for every
/// family: a bound narrower than one f32 evaluation's error is a derivation slip, found here
/// without a GPU. (The floors check the same for the reducing families on every run.)
#[test]
fn a_host_f32_evaluation_sits_inside_each_bound() {
    let check = |what: &str, got: &[f32], want: &[Bounded]| {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (f64::from(*g) - w.v).abs();
            assert!(err <= w.e, "{what} output {i}: {g} vs {} ± {}", w.v, w.e);
        }
    };
    let (gate, up) = act_inputs(0xac7);
    let silu32: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| silu_f32(g, host_exp) * u)
        .collect();
    check(
        "silu",
        &silu32,
        &act_reference(Activation::Silu, None, &gate, &up),
    );
    let gelu32: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| {
            let t = (GELU_K * (g + GELU_C * g * g * g)).clamp(-SAFE_TANH_LIMIT, SAFE_TANH_LIMIT);
            0.5 * g * (1.0 + t.tanh()) * u
        })
        .collect();
    check(
        "gelu",
        &gelu32,
        &act_reference(Activation::Gelu, None, &gate, &up),
    );
    let sigmoid32: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| u / (1.0 + (-g).exp()))
        .collect();
    check(
        "mul_sigmoid",
        &sigmoid32,
        &act_reference(Activation::Sigmoid, None, &gate, &up),
    );
    let x = logits(4096, 1);
    let cap32: Vec<f32> = x
        .iter()
        .map(|&v| 30.0 * (v / 30.0).clamp(-SAFE_TANH_LIMIT, SAFE_TANH_LIMIT).tanh())
        .collect();
    check("softcap", &cap32, &softcap_reference(&x, 30.0));
    let x = rope_x(3);
    let pos0 = rope_ranges()[2].1;
    let freqs = infr_core::math::rope_freqs(ROPE_THETA, ROPE_DIM);
    let mut rope32 = x.clone();
    for (head, chunk) in x.chunks(ROPE_HD).enumerate() {
        let pos = pos0 + (head / ROPE_NH) as u32;
        for i in 0..ROPE_DIM / 2 {
            let (s, c) = infr_core::math::rope_sin_cos(pos as f32, freqs[i], None);
            let (a, b) = (chunk[2 * i], chunk[2 * i + 1]);
            rope32[head * ROPE_HD + 2 * i] = a * c - b * s;
            rope32[head * ROPE_HD + 2 * i + 1] = a * s + b * c;
        }
    }
    check(
        "rope",
        &rope32,
        &rope_reference(RopeKind::Norm, &x, pos0, None, ROPE_SINCOS_ABS),
    );
}

/// The argmax reference keeps the lowest index of a tie, ignores the sentinel and below, and
/// gives 0 for a row with nothing above it.
#[test]
fn the_argmax_reference_resolves_ties_as_the_shader_does() {
    assert_eq!(argmax_reference(&[1.0, 3.0, 3.0, 2.0], false), 1);
    assert_eq!(argmax_reference(&[1.0, 3.0, 3.0, 2.0], true), 2);
    assert_eq!(argmax_reference(&[-2e30, -1e30, -3e30], false), 0);
    assert_eq!(argmax_reference(&[-2e30, -5.0, -3e30], false), 1);
}

/// The RMS of a host evaluation against the reference, as a multiple of `u·mag`.
fn host_rms(stem: &str, host: &[f32], want: &[Bounded], mag: &[f64]) -> f64 {
    let row = row_of(TABLE, stem).expect("a row");
    score(row, host, want, mag, None).rms_ratio
}

/// Every RMS-judged norm case's enumerated forms ([`norm_forms`]) keep their host RMS within
/// `RMS_MULTIPLE` times the adopted floor's on the case's own inputs
/// ([`super::moe::conforming_floors`], which `norm_matches_its_emulation` also applies). Each
/// form's moved outputs are printed: a form can equal the floor on a shape (`rmsnorm_nw` at 128
/// wide gives each of its 256 threads at most one square, which an fma of it onto zero rounds as
/// the product does), so the test asserts only that the forms move outputs somewhere. Red if an
/// enumerated form, which a conforming driver may take, would fail the RMS against the floor
/// while correct.
#[test]
fn every_enumerated_norm_form_stays_within_the_multiple_of_the_floor() {
    let (mut checked, mut moved) = (0, 0);
    for (kind, rows, dim) in NORM_SHAPES {
        if !kind.judges_rms() {
            continue;
        }
        let c = NormCase { kind, rows, dim };
        let inp = norm_inputs(&c, 0x0e5);
        let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
        let floors = norm_floors(&c, &inp, NORM_EPS);
        let figures = order_figures(&floor, &floors[1..]);
        moved += figures.iter().filter(|&&(_, d, _)| d > 0).count();
        let (note, fail) = conforming_floors(&floors, floors[0].0, &|h| {
            host_rms(kind.stems()[0], h, &want, &mag)
        });
        let figures: Vec<String> = figures
            .iter()
            .map(|(form, d, n)| format!("{form} {d}/{n}"))
            .collect();
        say!(
            "{kind:?} {rows}x{dim}: {note}; outputs moved off the floor: {}",
            figures.join(", ")
        );
        assert!(fail.is_none(), "{kind:?} {rows}x{dim}: {}", fail.unwrap());
        checked += 1;
    }
    assert!(checked > 0, "no norm case judges its RMS");
    assert!(moved > 0, "no enumerated form moved any output");
}

/// The RMS check is kept only where the output's error is the reduction's. For each norm and
/// softmax case, the host evaluation's RMS with the host's `exp`, and with an `exp` off by the
/// spec's whole allowance in one direction ([`spec_exp`], the worst bias a conforming driver may
/// have): where the second exceeds [`bound::RMS_MULTIPLE`] times the first, a conforming device
/// with no other error could fail the RMS, so the case is exp-dominated and must be judged by the
/// bound alone. Red if a case judged by its RMS is exp-dominated, or one held by the bound alone
/// for that reason is not.
#[test]
fn the_rms_is_judged_only_where_a_conforming_exp_stays_under_it() {
    let dominated =
        |stem: &str, want: &[Bounded], mag: &[f64], floor: &dyn Fn(fn(f32) -> f32) -> Vec<f32>| {
            let host = host_rms(stem, &floor(host_exp), want, mag);
            let spec = host_rms(stem, &floor(spec_exp_high), want, mag).max(host_rms(
                stem,
                &floor(spec_exp_low),
                want,
                mag,
            ));
            say!("{stem}: RMS {host:.4} with the host's exp, {spec:.4} with the spec's worst bias");
            spec > bound::RMS_MULTIPLE * host
        };
    for (kind, rows, dim) in NORM_SHAPES {
        if kind == NormKind::RmsF16 {
            continue;
        }
        let c = NormCase { kind, rows, dim };
        let inp = norm_inputs(&c, 0x0e5);
        let (want, mag, _) = norm_reference(&c, &inp, NORM_EPS, host_exp);
        let exp_bound = dominated(kind.stems()[0], &want, &mag, &|e| {
            norm_reference(&c, &inp, NORM_EPS, e).2
        });
        assert_eq!(
            exp_bound,
            !kind.judges_rms(),
            "{kind:?} {rows}x{dim}: exp-dominated {exp_bound}, judged by its RMS {}",
            kind.judges_rms()
        );
    }
    for (rows, dim, scale, _) in SOFTMAX_SHAPES {
        let x = softmax_x(rows, dim);
        let (want, _) = softmax_reference(&x, dim, scale, host_exp);
        let mag = own_mag(&want);
        let exp_bound = dominated("softmax", &want, &mag, &|e| {
            softmax_reference(&x, dim, scale, e).1.host
        });
        assert!(
            exp_bound,
            "softmax {rows}x{dim}: held by the bound alone, but not exp-dominated"
        );
    }
}
