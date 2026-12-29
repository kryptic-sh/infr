//! The norm, activation, rope, softcap, softmax, argmax and plumbing families of the per-kernel
//! GPU harness. Each case runs one graph op through the adapter on inputs of its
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
//! - `+`, `-` and `*`: correctly rounded, half an ulp of the result ([`ROUNDED_ULPS`]), except
//!   squared ReLU's two products, bounded for either neighbour (`relu_squared_mul`);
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
//! where `precise` does not reach them, which drops a rounding and stays inside the bound; it
//! may also reassociate a product, which changes no error term above. Denormal results are kept
//! out of every case's inputs: Vulkan lets a device flush them, which no ulp allowance covers.
//!
//! **The RMS.** Where a kernel's output error is its reduction's (the norms without a gate), the
//! RMS of `err / (u · mag)` is also held to [`bound::RMS_MULTIPLE`] times a floor: the same RMS of
//! a host f32 evaluation in the kernel's own shape ([`workgroup_sum`]: each thread's strided terms
//! in order, its subgroup's lanes by [`infr_core::emulate::order::adjacent_tree`], the subgroups'
//! partials in order;
//! `measure_elementwise_orders` measures that order on the device). That floor is one driver's
//! arithmetic: a driver may contract an output's final multiply-add into an fma, and adds
//! `rmsnorm_wide`'s `dot(v, v)` in an order GLSL leaves to it (the floor adds it in order, as
//! every card measured with the `precise` mean does: `docs/testing/gpu-tolerance/findings.md`).
//! A driver may no longer contract `ss + v·v`: each norm's mean is `precise`, which `glslc` carries
//! back to the squares and the row sum. So each RMS-judged norm also checks that the other forms
//! the harness enumerates ([`norm_forms`](norms::norm_forms): contractions and `dot` orders, the
//! squares' contractions into `ss` among them although `precise` now rules them out, and not every
//! reassociation GLSL allows nor the lanes' tree, docs/backlog/per-kernel-elementwise-cases.md)
//! keep their host RMS within `RMS_MULTIPLE` times the adopted floor's
//! ([`super::moe::conforming_floors`]), as the MoE cases do. `mag` is the output's own magnitude
//! for the multiplicative ops, and the magnitude of its terms where it cancels (layernorm's `x −
//! mean`, an add). The host's `1/sqrt` is not the GPU's, so the floor holds the class, not the
//! bits. Where the output passes through `exp` (the gated norm's SiLU, every softmax output) a
//! conforming driver's `exp` alone can move the RMS past that multiple, so those cases are held by
//! the bound alone, as is every narrow store and every op that does not reduce
//! (`the_rms_is_judged_only_where_a_conforming_exp_stays_under_it` measures which); the softmax's
//! reduction is still checked, by its row sums (below). Before a floor is used the host evaluation
//! must itself sit inside the bound, so a derivation that is too tight fails there, on the host,
//! rather than on a device.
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
//! (`a_planted_f16_sum_of_squares_exceeds_the_bound`), and in the softmax a scale cut to f16's
//! mantissa and an f16 row sum (`a_planted_narrow_softmax_exceeds_the_bound`). `inversesqrt`
//! replaced by `1/sqrt` is a measurement, not a gate
//! (`a_planted_rsqrt_as_one_over_sqrt_is_measured` says why). The semantic faults run the real
//! kernels and score them against a reference the fault would have to match: a wrong norm
//! epsilon, a dropped rope divisor, a dropped softmax scale, a wrong softcap, GELU for SiLU, and
//! the highest index on an argmax tie.
//!
//! **The rope workaround.** `measure_rope_native_sincos` runs edited copies of `rope.comp`
//! with the `sin`, `cos` and `/` built-ins in place of `rope_angle.glsl`'s double-float sine and
//! cosine and `exact_div`, over small, large and near-maximum positions, and prints each one's
//! worst error against the spec's bound for its own formula and against [`ROPE_SINCOS_ABS`]: the
//! evidence on whether the rope's workaround is still needed. It gates nothing.

use super::attention::{EXP_ULPS_BASE, EXP_ULPS_PER_ARG};
use super::moe::{FUSED, Floors, WRITTEN, conforming_floors, forms_note, order_figures};
use super::{Lcg, slack};
use crate::VulkanBackend;
use crate::ops::ROPE_SINCOS_ABS;
use crate::precision_table::{Row, TABLE, row_of};
use half::{bf16, f16};
use infr_core::emulate::order::adjacent_tree;
use infr_core::graph::{Activation, Graph, Op, SwigluClamp};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_testkit::bound::{self, Score};
use std::collections::BTreeSet;
use std::sync::Arc;

mod activations;
mod bounded;
mod host_checks;
mod norms;
mod orders;
mod planted;
mod plumbing;
mod rope;
mod softmax;

use activations::activation_cases;
pub(super) use bounded::{Bounded, ulp32};
pub use bounded::{DIV_ULPS, ROUNDED_ULPS, RSQRT_ULPS};
use bounded::{SPEC_SINCOS_ABS, sin_cos};
pub(super) use norms::host_exp;
use norms::norm_cases;
pub(super) use norms::silu;
pub(super) use norms::spec_exp_high;
pub(super) use orders::measure_elementwise_orders;
pub(super) use planted::edited;
use plumbing::plumbing_cases;
use rope::rope_cases;
use softmax::argmax_cases;
use softmax::softcap_cases;
use softmax::softmax_cases;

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

/// `safe_tanh.glsl`'s clamp, which `the_softcap_clamp_is_the_shaders` reads back.
const SAFE_TANH_MAX_ARG: f32 = 10.0;

/// The lanes of the subgroups every reducing kernel here pins (`kernel_sg(.., 32)`).
const SUBGROUP: usize = 32;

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
pub(super) fn score(
    row: &Row,
    got: &[f32],
    want: &[Bounded],
    mag: &[f64],
    floor: Option<&[f32]>,
) -> Score {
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
        return Err(s.worst_output());
    }
    Ok(())
}

/// A score as the report prints it: the RMS only where it is judged.
pub(super) fn shown(s: &Score, rms: bool) -> String {
    if rms {
        s.to_string()
    } else {
        format!("{}, over {} outputs (bound only)", s.worst_in_bound(), s.n)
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
            infr_testkit::note_skip(&format_args!("{id}: no Vulkan device"));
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
                    .and_then(|()| sums.map_or(Ok(()), |r| r.verdict()))
                    .and_then(|()| fail.flatten().map_or(Ok(()), Err));
                say!(
                    "{id} {:<44} {stem:<18} {} {}{}{}",
                    case.label,
                    if v.is_ok() { "PASS" } else { "FAIL" },
                    shown(&s, rms),
                    sums.map_or_default(|r| format!("; {r}")),
                    note.map_or_default(|n| format!("; {n}"))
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
