//! The routed-expert (MoE) families of the per-kernel GPU harness (plan 23 S5h): the router
//! (`moe_topk`), the weighted accumulate across experts (`moe_accumulate`, its per-expert-scaled
//! twin, the batched arm's `moe_scatter_reduce` and llama4's `moe_weight_scale`), the int8
//! activation quantizers, plain and outlier (`quant_q8`, `quant_q8_hi` and their gathering
//! builds), and the batched arm's expert GEMMs (`native_gemm_mmq_*_xp*`, plain and outlier). Each
//! case drives the recorder directly ([`super::direct`]), so a stage is judged on the inputs it
//! reads, not through the whole `Op::MoeFfn`.
//!
//! **The router.** `moe_topk` computes a selection score per expert, picks the top `n_used` in
//! slot order (highest score, the lowest id on an exact tie), and the selected experts' weights.
//! The reference evaluates every score and weight in f64 over the shader's formula with the
//! Vulkan spec's allowance per step ([`Bounded`]): `exp` at `3 + 2·|x|` ulp, `/` at 2.5, `log`
//! at 3 ulp (2^-21 absolute on `[0.5, 2]`), `sqrt` as `1 / inversesqrt` (2 ulp, then 2.5), a sum
//! at `2·γ(n)`. The weights are held to that bound alone: every one passes through `exp`, which
//! S5g showed moves a conforming driver's RMS past the floor's multiple.
//!
//! **Top-k is discrete, so it is held to the reference's selection, except across a near-tie.**
//! Each score is an interval, its value plus or minus its bound. In each slot the GPU's pick must
//! be one the reference could have made: no expert still unpicked may have a score whose interval
//! lies wholly above the pick's ([`check_selection`]). Where two intervals overlap the reference
//! cannot tell which is larger, so either order passes, and the case counts how often the GPU
//! took the other one. Where both scores are exact (softmax ranking raw logits, with no bias and
//! no groups) the intervals are points, and an equal pair must go to the lower id, as the shader's
//! arg-max resolves it. The weights are then taken over the GPU's own selection, since a near-tie
//! decided the other way legitimately changes the renormalising sum. Cases plant both: an exact
//! tie on the raw-logit path (the lower id must win) and two logits one ulp apart on the
//! probability paths (either may). Group-limited routing chooses groups by their top-two sums,
//! also discrete; its inputs are redrawn until no kept group's interval overlaps a dropped one's
//! and no group's second and third scores overlap, so group near-ties are not exercised
//! (`B-S5H-LEFT`).
//!
//! **The accumulate** kernels add `n_used` products in slot order, then the residual. The bound
//! is the same per-step evaluation; the floor is a host f32 evaluation in that order with each
//! `acc += w · d` fused ([`ACC_FLOOR`]), and the RMS is judged, since nothing transcendental is
//! involved. Fusing is RADV's choice, not the spec's, so each case also checks that the written
//! order keeps its RMS within `RMS_MULTIPLE` times the floor's ([`conforming_floors`]).
//! `moe_weight_scale` is one multiply per output, held by the bound alone.
//!
//! **The quantizers** are spec-exact: the scale and reciprocal are `exact_div`, the codes
//! `roundEven` of a correctly rounded product, the outlier's remainder a `precise` product and
//! difference, and the maxima exact. So their codes, scales (with the outlier build's split
//! mark) and remainders are held to [`emulate::quantize`] bit for bit; that is not a model of an
//! order but the spec's correctly rounded operations. The stored block sum `sact` is a subgroup
//! sum of 32 products rounded to f16, held to its bound plus one f16 ulp. The inputs carry blocks
//! shaped like a first token's ([`outlier_rows`]): one activation of [`OUTLIER`] among values under
//! [`ORDINARY_MAX`] (a split), one ten times the rest (no split), an outlier alone in an otherwise
//! zero block (a zero scale and a negative-zero mark), two equal maxima and an all-zero block.
//!
//! **The batched arm's expert GEMMs** and the S10 measurements of the routed-expert int8
//! workarounds are [`super::moe_mmq`]'s, which reads the quantizers' outputs these cases check.
//!
//! **Planted faults**: the router's renormalisation dropped, and selection by the biased logit
//! (the bug `moe_groups_bias_parity` was written for); an expert slot dropped from the
//! accumulate; the plain quantizer's emulation against the outlier build; and the precision-class
//! plant, `moe_scatter_reduce` accumulating in f16 (an edited copy,
//! [`a_planted_f16_expert_accumulate_exceeds_the_bound`]).

use super::direct::{
    down, down_f32, down_u32, measure_direct_orders, record, run_direct_family, up_f32, up_u32,
    zeros, DirectCase, Judged,
};
use super::elementwise::{ulp32, uniform, Bounded};
use super::{store_ulp, Lcg};
use crate::precision::{Q8_OUTLIER, Q8_PLAIN};
use crate::precision_table::Store;
use crate::VulkanBackend;
use half::f16;
use infr_core::backend::{Buffer, BufferUsage};
use infr_core::emulate::{self, Quantized, BLOCK};
use infr_testkit::bound::{self, Score};

/// The case ids of these families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 3] = ["moe_router", "moe_accumulate", "moe_quant"];

/// The Vulkan spec's precision of `log` outside `[0.5, 2]`, in ulp of the result.
const LOG_ULPS: f64 = 3.0;

/// The Vulkan spec's precision of `log` inside `[0.5, 2]`, absolute.
const LOG_ABS_NEAR_ONE: f64 = 1.0 / 2_097_152.0;

/// `log`, within the spec's allowance of the logarithm of its argument.
pub(super) fn ln(x: Bounded) -> Bounded {
    let lo = x.v - x.e;
    assert!(
        lo > 0.0,
        "log of an argument that may not be positive: {x:?}"
    );
    let v = x.v.ln();
    // The logarithm is concave, so the argument's low end moves it most.
    let prop = v - lo.ln();
    let ulps = LOG_ULPS * ulp32(v.abs() + prop);
    let spec = if x.v + x.e >= 0.5 && lo <= 2.0 {
        ulps.max(LOG_ABS_NEAR_ONE)
    } else {
        ulps
    };
    Bounded { v, e: prop + spec }
}

/// `sqrt`, whose precision the spec inherits from `1.0 / inversesqrt(x)`.
pub(super) fn sqrt(x: Bounded) -> Bounded {
    let r = Bounded::exact(1.0).div(x.rsqrt());
    Bounded {
        v: x.v.sqrt(),
        e: r.e + (r.v - x.v.sqrt()).abs(),
    }
}

/// `1 / (1 + exp(-x))`, as the shaders write the sigmoid.
pub(super) fn sigmoid(x: Bounded) -> Bounded {
    let one = Bounded::exact(1.0);
    one.div(one.add(x.neg().exp()))
}

/// `got` against `want`, each output's bound its own `e` plus `slack(v)`, with the floor's RMS
/// where a host evaluation is given (and after checking the host sits inside the bound, so a
/// derivation that is too tight fails on the host first).
pub(super) fn bounded_score(
    got: &[f32],
    want: &[Bounded],
    mag: &[f64],
    slack: &dyn Fn(f64) -> f64,
    floor: Option<&[f32]>,
) -> Score {
    let values: Vec<f64> = want.iter().map(|b| b.v).collect();
    let slacks: Vec<f64> = want.iter().map(|b| slack(b.hi())).collect();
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

/// How many of `got` differ, bit for bit, from `host`.
pub(super) fn differ(got: &[f32], host: &[f32]) -> (usize, usize) {
    let d = got
        .iter()
        .zip(host)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    (d, got.len())
}

/// Host evaluations of a kernel in the candidate models of its order: each model's name and
/// outputs, the floor the case judges first.
pub(super) type Floors = Vec<(&'static str, Vec<f32>)>;

/// The order figures of `got` against every model in `floors`.
pub(super) fn order_figures(
    got: &[f32],
    floors: &[(&'static str, Vec<f32>)],
) -> Vec<(&'static str, usize, usize)> {
    floors
        .iter()
        .map(|(name, host)| {
            let (d, n) = differ(got, host);
            (*name, d, n)
        })
        .collect()
}

/// Summary of which models in `figures` (from [`order_figures`]) matched bit for bit, or the
/// closest model when none did.
pub(super) fn forms_note(figures: &[(&str, usize, usize)]) -> String {
    let matched: Vec<&str> = figures
        .iter()
        .filter(|&&(_, d, _)| d == 0)
        .map(|&(name, ..)| name)
        .collect();
    if matched.is_empty() {
        let (name, d, n) = figures
            .iter()
            .min_by_key(|&&(_, d, _)| d)
            .expect("at least one form");
        format!("matches none of its forms (closest: {name}, {d} of {n} differ)")
    } else {
        format!("matches the form(s) {}", matched.join(" / "))
    }
}

/// Whether every model in `floors` keeps its RMS within `RMS_MULTIPLE` times the adopted one's
/// (`adopted`, by name), and the ratios, for the note. The adopted floor is one driver's order;
/// Vulkan allows the others (contraction is permitted, not required), so a floor judges a
/// conforming driver only where every candidate fits under the multiple of it. `rms_of` is the
/// RMS ratio a host evaluation scores against the case's reference and bound.
pub(super) fn conforming_floors(
    floors: &Floors,
    adopted: &str,
    rms_of: &dyn Fn(&[f32]) -> f64,
) -> (String, Option<String>) {
    let base = floors
        .iter()
        .find(|(name, _)| *name == adopted)
        .map(|(_, host)| rms_of(host))
        .expect("the adopted floor is a candidate");
    let ratios: Vec<(&str, f64)> = floors
        .iter()
        .filter(|(name, _)| *name != adopted)
        .map(|(name, host)| (*name, rms_of(host) / base))
        .collect();
    let note = ratios
        .iter()
        .map(|(name, r)| format!("{name} {r:.3}x"))
        .collect::<Vec<_>>()
        .join(", ");
    let over: Vec<String> = ratios
        .iter()
        .filter(|(_, r)| *r > bound::RMS_MULTIPLE)
        .map(|(name, r)| format!("{name} at {r:.3}x"))
        .collect();
    let fail = (!over.is_empty()).then(|| {
        format!(
            "a conforming order's RMS exceeds {} times the adopted floor's ({adopted}): {}",
            bound::RMS_MULTIPLE,
            over.join(", ")
        )
    });
    (format!("other orders' RMS over the floor: {note}"), fail)
}

/// The written order: every product rounded, then added.
pub(super) const WRITTEN: &str = "as written";
/// The written order with each product fused into the add that takes it (`fma`), as a driver
/// may contract `acc += a * b`.
pub(super) const FUSED: &str = "fma-contracted";

// ─── the router ───────────────────────────────────────────────────────────────────────────────

const SOFTMAX: u32 = 0;
const SIGMOID: u32 = 1;
const SQRT_SOFTPLUS: u32 = 2;

/// One `moe_topk` configuration.
#[derive(Clone, Copy, Debug)]
struct Router {
    label: &'static str,
    tokens: usize,
    n_expert: usize,
    n_used: usize,
    gating: u32,
    norm_w: bool,
    bias: bool,
    /// `(n_expert_groups, n_expert_groups_used)`.
    groups: (u32, u32),
    scale: f32,
    /// The logits' range.
    range: (f32, f32),
    /// The bias's range, where the case has one.
    bias_range: (f32, f32),
    /// Plant a tie at token 0's selection boundary: an exact one where the scores are exact,
    /// one ulp apart otherwise.
    tie: bool,
}

impl Router {
    fn grouped(&self) -> bool {
        self.groups.0 > 1 && self.groups.1 > 0
    }

    /// Whether softmax ranks probabilities rather than raw logits (`sel_by_prob` in the shader).
    fn by_prob(&self) -> bool {
        self.gating == SOFTMAX && (self.bias || self.grouped())
    }
}

/// `score_of` in `moe_topk.comp`: the weight score of logit `l` against the softmax shift `mx`.
fn gate(c: &Router, l: f32, mx: f32) -> Bounded {
    let x = Bounded::exact(l);
    match c.gating {
        SOFTMAX => x.sub(Bounded::exact(mx)).exp(),
        SIGMOID => sigmoid(x),
        _ => {
            let xx = if l > 20.0 {
                x
            } else {
                ln(Bounded::exact(1.0).add(x.exp()))
            };
            sqrt(xx)
        }
    }
}

/// Each expert's selection score (`sel_score` plus the bias, before the group mask).
fn selection(c: &Router, l: &[f32], bias: &[f32]) -> Vec<Bounded> {
    let plus_bias = |s: Bounded, e: usize| {
        if c.bias {
            s.add(Bounded::exact(bias[e]))
        } else {
            s
        }
    };
    if c.gating == SOFTMAX && !c.by_prob() {
        return l.iter().map(|&x| Bounded::exact(x)).collect();
    }
    if c.gating == SOFTMAX {
        let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<Bounded> = l
            .iter()
            .map(|&x| Bounded::exact(x).sub(Bounded::exact(mx)).exp())
            .collect();
        let sum = Bounded::sum(exps.iter().copied());
        return exps
            .iter()
            .enumerate()
            .map(|(e, p)| plus_bias(p.div(sum), e))
            .collect();
    }
    l.iter()
        .enumerate()
        .map(|(e, &x)| plus_bias(gate(c, x, 0.0), e))
        .collect()
}

/// Whether two scores' intervals overlap, so the reference cannot order them.
fn overlap(a: Bounded, b: Bounded) -> bool {
    a.v - a.e <= b.v + b.e && b.v - b.e <= a.v + a.e
}

/// The experts group-limited routing keeps, or why the inputs leave its choice undetermined.
fn allowed(c: &Router, sel: &[Bounded]) -> Result<Vec<bool>, String> {
    let n = sel.len();
    if !c.grouped() {
        return Ok(vec![true; n]);
    }
    let (ng, keep) = (c.groups.0 as usize, c.groups.1 as usize);
    let per = n / ng;
    let mut gscore = Vec::with_capacity(ng);
    for g in 0..ng {
        let mut idx: Vec<usize> = (g * per..(g + 1) * per).collect();
        idx.sort_by(|&a, &b| sel[b].v.total_cmp(&sel[a].v));
        if overlap(sel[idx[1]], sel[idx[2]]) {
            return Err(format!("group {g}'s second and third scores overlap"));
        }
        gscore.push(sel[idx[0]].add(sel[idx[1]]));
    }
    let mut order: Vec<usize> = (0..ng).collect();
    order.sort_by(|&a, &b| gscore[b].v.total_cmp(&gscore[a].v).then(a.cmp(&b)));
    if overlap(gscore[order[keep - 1]], gscore[order[keep]]) {
        return Err("a kept and a dropped group's scores overlap".into());
    }
    let mut ok = vec![false; n];
    for &g in &order[..keep] {
        ok[g * per..(g + 1) * per].fill(true);
    }
    Ok(ok)
}

/// Whether score `o` of expert `u` must be taken ahead of score `s` of expert `id`: wholly above
/// it, or, both exact, equal with the lower id.
fn beats(o: Bounded, u: usize, s: Bounded, id: usize) -> bool {
    if s.e == 0.0 && o.e == 0.0 {
        o.v > s.v || (o.v == s.v && u < id)
    } else {
        o.v - o.e > s.v + s.e
    }
}

/// Hold the GPU's slots `ids` to the reference's selection (the module doc says how near-ties are
/// handled): every slot's pick is a possible maximum of the experts still unpicked. Returns how
/// many slots took another expert than the reference's own choice, inside a near-tie.
fn check_selection(sel: &[Bounded], allowed: &[bool], ids: &[u32]) -> Result<usize, String> {
    let n = sel.len();
    let mut taken = vec![false; n];
    let mut exempt = 0;
    for (slot, &id) in ids.iter().enumerate() {
        let id = id as usize;
        if id >= n || !allowed[id] || taken[id] {
            return Err(format!(
                "slot {slot}: expert {id} is out of range, masked or taken twice ({ids:?})"
            ));
        }
        let open = || (0..n).filter(|&e| allowed[e] && !taken[e]);
        if let Some(u) = open().find(|&u| u != id && beats(sel[u], u, sel[id], id)) {
            return Err(format!(
                "slot {slot}: expert {id} (score {} ± {:.3e}) taken ahead of {u} ({} ± {:.3e})",
                sel[id].v, sel[id].e, sel[u].v, sel[u].e
            ));
        }
        let best = open()
            .max_by(|&a, &b| sel[a].v.total_cmp(&sel[b].v).then(b.cmp(&a)))
            .expect("an expert is left");
        exempt += usize::from(best != id);
        taken[id] = true;
    }
    Ok(exempt)
}

/// How many experts outside the reference's top `k` the `k`-th one cannot be told from: the
/// near-ties at the selection boundary (an exact tie counts where the scores are intervals).
fn boundary_ties(sel: &[Bounded], allowed: &[bool], k: usize) -> usize {
    let mut order: Vec<usize> = (0..sel.len()).filter(|&e| allowed[e]).collect();
    order.sort_by(|&a, &b| sel[b].v.total_cmp(&sel[a].v).then(a.cmp(&b)));
    let edge = sel[order[k - 1]];
    order[k..]
        .iter()
        .filter(|&&u| (edge.e > 0.0 || sel[u].e > 0.0) && overlap(edge, sel[u]))
        .count()
}

/// The weights of the slots `ids` over the token's logits `l`, as `weights_of` computes them.
fn weights(c: &Router, l: &[f32], ids: &[u32]) -> Vec<Bounded> {
    let picked: Vec<f32> = ids.iter().map(|&e| l[e as usize]).collect();
    let mx = picked.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let scale = Bounded::exact(c.scale);
    if c.norm_w {
        let s: Vec<Bounded> = picked.iter().map(|&x| gate(c, x, mx)).collect();
        let sum = Bounded::sum(s.iter().copied());
        assert!(sum.v - sum.e > 1e-20, "the shader's 1e-20 floor would bind");
        s.iter().map(|w| w.div(sum).mul(scale)).collect()
    } else if c.gating == SOFTMAX {
        let mx_all = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e = |x: f32| Bounded::exact(x).sub(Bounded::exact(mx_all)).exp();
        let full = Bounded::sum(l.iter().map(|&x| e(x)));
        picked.iter().map(|&x| e(x).div(full).mul(scale)).collect()
    } else {
        picked.iter().map(|&x| gate(c, x, mx).mul(scale)).collect()
    }
}

/// A router case's inputs: the logits, `[tokens, n_expert]`, and the bias, redrawn per token
/// until group-limited routing's choice is determined, with token 0's tie planted.
fn router_inputs(c: &Router, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Lcg::new(seed);
    let n = c.n_expert;
    let mut bias: Vec<f32> = (0..n)
        .map(|_| {
            if c.bias {
                uniform(&mut rng, c.bias_range.0, c.bias_range.1)
            } else {
                0.0
            }
        })
        .collect();
    let mut logits = Vec::with_capacity(c.tokens * n);
    for t in 0..c.tokens {
        let row = loop {
            let mut row: Vec<f32> = (0..n)
                .map(|_| uniform(&mut rng, c.range.0, c.range.1))
                .collect();
            if t == 0 && c.tie {
                let sel = selection(c, &row, &bias);
                let ok = allowed(c, &sel).unwrap_or_else(|_| vec![true; n]);
                let mut order: Vec<usize> = (0..n).filter(|&e| ok[e]).collect();
                order.sort_by(|&a, &b| sel[b].v.total_cmp(&sel[a].v));
                let (a, b) = (order[c.n_used - 1], order[c.n_used]);
                row[b] = if sel[a].e == 0.0 {
                    row[a]
                } else {
                    f32::from_bits(row[a].to_bits() + 1)
                };
                bias[b] = bias[a];
            }
            let sel = selection(c, &row, &bias);
            if allowed(c, &sel).is_ok() {
                break row;
            }
        };
        logits.extend(row);
    }
    (logits, bias)
}

/// Run `moe_topk` on `logits` and `bias`: the slots' ids and weights.
fn run_topk(
    be: &VulkanBackend,
    c: &Router,
    gpu: &Router,
    logits: &[f32],
    bias: &[f32],
) -> Result<(Vec<u32>, Vec<f32>), String> {
    let slots = c.tokens * c.n_used;
    let bl = up_f32(be, logits, BufferUsage::Activations);
    let bb = up_f32(be, bias, BufferUsage::Activations);
    let hash = zeros(be, slots * 4);
    let ids = zeros(be, slots * 4);
    let wts = zeros(be, slots * 4);
    record(be, |rec| {
        rec.moe_topk(
            bl.as_ref(),
            ids.as_ref(),
            wts.as_ref(),
            bb.as_ref(),
            c.tokens,
            c.n_expert,
            c.n_used,
            gpu.scale,
            gpu.gating,
            gpu.norm_w,
            gpu.bias,
            gpu.groups.0,
            gpu.groups.1,
            hash.as_ref(),
            false,
        )
        .map_err(|e| e.to_string())
    })?;
    Ok((
        down_u32(be, ids.as_ref(), slots),
        down_f32(be, wts.as_ref(), slots),
    ))
}

/// Hold a router run's ids and weights to the reference of `c` (the planted faults pass another
/// configuration than the GPU ran, or another selection rule).
fn judge_router(
    c: &Router,
    logits: &[f32],
    bias: &[f32],
    ids: &[u32],
    wts: &[f32],
    sel_of: &dyn Fn(&[f32]) -> Vec<Bounded>,
) -> Judged {
    let n = c.n_expert;
    let (mut want, mut exempt, mut ties, mut fail) = (Vec::new(), 0, 0, None);
    for t in 0..c.tokens {
        let l = &logits[t * n..(t + 1) * n];
        let s = &ids[t * c.n_used..(t + 1) * c.n_used];
        let sel = sel_of(l);
        let ok = allowed(c, &selection(c, l, bias)).expect("the inputs were drawn determined");
        ties += boundary_ties(&sel, &ok, c.n_used);
        match check_selection(&sel, &ok, s) {
            Ok(x) => exempt += x,
            Err(why) => {
                fail.get_or_insert(format!("token {t}: {why}"));
            }
        }
        want.extend(weights(c, l, s));
    }
    let mag: Vec<f64> = want.iter().map(|b| b.v.abs()).collect();
    Judged {
        score: Some(bounded_score(wts, &want, &mag, &|_| 0.0, None)),
        rms: false,
        fail,
        note: format!(
            "selection held over {} tokens, {ties} boundary near-ties in the reference, {exempt} \
             slots decided the other way inside one",
            c.tokens
        ),
        order: Vec::new(),
    }
}

fn router_case(c: Router) -> DirectCase {
    DirectCase {
        family: "moe_router",
        label: c.label.to_string(),
        stems: vec!["moe_topk"],
        judged: "moe_topk",
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let (logits, bias) = router_inputs(&c, c.n_expert as u64 * 7919 + c.gating as u64);
            let (ids, wts) = run_topk(be, &c, &c, &logits, &bias)?;
            let first = selection(&c, &logits[..c.n_expert], &bias);
            let ok = allowed(&c, &first)?;
            if c.tie && first.iter().any(|s| s.e > 0.0) && boundary_ties(&first, &ok, c.n_used) == 0
            {
                return Err("the planted near-tie is not one the reference cannot order".into());
            }
            let j = judge_router(&c, &logits, &bias, &ids, &wts, &|l| selection(&c, l, &bias));
            Ok(j)
        }),
    }
}

const ROUTERS: [Router; 6] = [
    // Qwen3-30B-A3B: softmax over 128, eight used, renormalised; raw logits rank, exact tie.
    Router {
        label: "softmax E128 K8 norm, exact tie",
        tokens: 16,
        n_expert: 128,
        n_used: 8,
        gating: SOFTMAX,
        norm_w: true,
        bias: false,
        groups: (0, 0),
        scale: 1.0,
        range: (-6.0, 6.0),
        bias_range: (0.0, 0.0),
        tie: true,
    },
    // A softmax router whose weights are the full-row shares (no renormalisation).
    Router {
        label: "softmax E64 K6 full-row weights x2.5",
        tokens: 16,
        n_expert: 64,
        n_used: 6,
        gating: SOFTMAX,
        norm_w: false,
        bias: false,
        groups: (0, 0),
        scale: 2.5,
        range: (-6.0, 6.0),
        bias_range: (0.0, 0.0),
        tie: false,
    },
    // ERNIE 4.5: softmax with a bias on the probabilities, near-tie planted.
    Router {
        label: "softmax+bias E64 K6 norm, near-tie",
        tokens: 16,
        n_expert: 64,
        n_used: 6,
        gating: SOFTMAX,
        norm_w: true,
        bias: true,
        groups: (0, 0),
        scale: 1.0,
        range: (-4.0, 4.0),
        bias_range: (0.0, 0.03),
        tie: true,
    },
    // DeepSeek V3: sigmoid, bias, 8 groups keeping 4, scaled; near-tie planted.
    Router {
        label: "sigmoid+bias 8 groups keep 4 E256 K8 x2.5, near-tie",
        tokens: 16,
        n_expert: 256,
        n_used: 8,
        gating: SIGMOID,
        norm_w: true,
        bias: true,
        groups: (8, 4),
        scale: 2.5,
        range: (-4.0, 4.0),
        bias_range: (0.0, 0.1),
        tie: true,
    },
    // Llama 4: sigmoid, one used, not renormalised.
    Router {
        label: "sigmoid E16 K1 unnormalised",
        tokens: 32,
        n_expert: 16,
        n_used: 1,
        gating: SIGMOID,
        norm_w: false,
        bias: false,
        groups: (0, 0),
        scale: 1.0,
        range: (-6.0, 6.0),
        bias_range: (0.0, 0.0),
        tie: false,
    },
    // DeepSeek V4: sqrt(softplus), both branches (logits past 20 take the shortcut).
    Router {
        label: "sqrt-softplus E256 K6 norm x1.5, near-tie",
        tokens: 16,
        n_expert: 256,
        n_used: 6,
        gating: SQRT_SOFTPLUS,
        norm_w: true,
        bias: false,
        groups: (0, 0),
        scale: 1.5,
        range: (-8.0, 24.0),
        bias_range: (0.0, 0.0),
        tie: true,
    },
];

// ─── the accumulate ───────────────────────────────────────────────────────────────────────────

/// Which accumulate kernel a case runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Acc {
    /// `moe_accumulate`, the weights read (or, `prescaled`, taken as 1).
    Accumulate { prescaled: bool },
    /// `moe_accumulate_scaled`: each product also scaled by its expert's down scale.
    Scaled,
    /// `moe_scatter_reduce`: the batched arm's sum over each token's slots, through `inv_pos`.
    Scatter { prescaled: bool },
    /// `moe_weight_scale`: one multiply per output.
    WeightScale,
}

const ACC_NE: usize = 2048;
const ACC_USED: usize = 8;
const ACC_ROWS: usize = 4;
const ACC_EXPERTS: usize = 16;

/// One accumulate run: the operands, the GPU's output, the reference, each output's `mag` and the
/// host evaluations in the candidate orders ([`ACC_FLOOR`] first). `drop_slot` zeroes the last
/// slot's weight in what the GPU reads (the planted fault), not in the reference.
struct AccRun {
    got: Vec<f32>,
    want: Vec<Bounded>,
    mag: Vec<f64>,
    floors: Floors,
}

/// The accumulate kernels' floor: `measure_reduction_orders` finds RADV's output equal to the
/// fused model bit for bit on both devices.
const ACC_FLOOR: &str = FUSED;

fn acc_run(be: &VulkanBackend, kind: Acc, drop_slot: bool) -> Result<AccRun, String> {
    let mut rng = Lcg::new(0xacc ^ kind_seed(kind));
    let (rows, k, ne) = (ACC_ROWS, ACC_USED, ACC_NE);
    let slots = rows * k;
    let down: Vec<f32> = (0..slots * ne).map(|_| rng.value(false, 4.0)).collect();
    let mut w: Vec<f32> = (0..slots).map(|_| uniform(&mut rng, 0.01, 0.5)).collect();
    let hidden: Vec<f32> = (0..rows * ne).map(|_| rng.value(false, 4.0)).collect();
    let ids: Vec<u32> = (0..slots)
        .map(|_| (rng.bits() % ACC_EXPERTS as u64) as u32)
        .collect();
    let dscale: Vec<f32> = (0..ACC_EXPERTS)
        .map(|_| uniform(&mut rng, 0.5, 2.0))
        .collect();
    let mut perm: Vec<u32> = (0..slots as u32).collect();
    for i in (1..slots).rev() {
        perm.swap(i, (rng.bits() % (i as u64 + 1)) as usize);
    }
    let w_ref = w.clone();
    if drop_slot {
        for r in 0..rows {
            w[r * k + k - 1] = 0.0;
        }
    }
    let (mut want, mut mag, mut host, mut fused) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let got = match kind {
        Acc::WeightScale => {
            let (n_rows, width) = (slots, ne / 4);
            let y = &down[..n_rows * width];
            let by = up_f32(be, y, BufferUsage::Activations);
            let bw = up_f32(be, &w, BufferUsage::Activations);
            record(be, |rec| {
                rec.moe_weight_scale(by.as_ref(), bw.as_ref(), n_rows, width);
                Ok(())
            })?;
            for (i, &v) in y.iter().enumerate() {
                let p = Bounded::exact(v).mul(Bounded::exact(w_ref[i / width]));
                want.push(p);
                mag.push(p.v.abs());
                host.push(v * w_ref[i / width]);
                fused.push(v * w_ref[i / width]);
            }
            down_f32(be, by.as_ref(), n_rows * width)
        }
        _ => {
            let bd = up_f32(be, &down, BufferUsage::Activations);
            let bw = up_f32(be, &w, BufferUsage::Activations);
            let out_rows = rows;
            let bh = up_f32(be, &hidden, BufferUsage::Activations);
            let bi = up_u32(be, &ids);
            let bs = up_f32(be, &dscale, BufferUsage::Activations);
            let bp = up_u32(be, &perm);
            record(be, |rec| {
                match kind {
                    Acc::Accumulate { prescaled } => rec.moe_accumulate(
                        bd.as_ref(),
                        bw.as_ref(),
                        bh.as_ref(),
                        ne,
                        k,
                        rows,
                        prescaled,
                    ),
                    Acc::Scaled => rec.moe_accumulate_scaled(
                        bd.as_ref(),
                        bw.as_ref(),
                        bi.as_ref(),
                        bs.as_ref(),
                        bh.as_ref(),
                        ne,
                        k,
                        rows,
                    ),
                    Acc::Scatter { prescaled } => rec.moe_scatter_reduce(
                        bd.as_ref(),
                        bw.as_ref(),
                        bp.as_ref(),
                        bh.as_ref(),
                        rows,
                        ne,
                        k,
                        prescaled,
                    ),
                    Acc::WeightScale => unreachable!(),
                }
                Ok(())
            })?;
            for r in 0..out_rows {
                for i in 0..ne {
                    let (mut terms, mut acc32, mut accf) = (Vec::with_capacity(k), 0f32, 0f32);
                    for s in 0..k {
                        let (p, weight) = match kind {
                            Acc::Scatter { .. } => {
                                let p = perm[r * k + s] as usize;
                                (p, w_ref[p])
                            }
                            _ => (r * k + s, w_ref[r * k + s]),
                        };
                        let d = down[p * ne + i];
                        // The shader's `acc += a * d`: `a` the weight (1 where prescaled), or the
                        // weight times the expert's down scale, rounded first.
                        let (t, a) = match kind {
                            Acc::Accumulate { prescaled: true }
                            | Acc::Scatter { prescaled: true } => (Bounded::exact(d), 1.0),
                            Acc::Scaled => {
                                let ds = dscale[ids[p] as usize];
                                (
                                    Bounded::exact(weight)
                                        .mul(Bounded::exact(ds))
                                        .mul(Bounded::exact(d)),
                                    weight * ds,
                                )
                            }
                            _ => (Bounded::exact(weight).mul(Bounded::exact(d)), weight),
                        };
                        terms.push(t);
                        acc32 += a * d;
                        accf = a.mul_add(d, accf);
                    }
                    let sum = Bounded::sum(terms.iter().copied());
                    let m: f64 = terms.iter().map(|t| t.v.abs()).sum();
                    if matches!(kind, Acc::Scatter { .. }) {
                        want.push(sum);
                        mag.push(m);
                        host.push(acc32);
                        fused.push(accf);
                    } else {
                        let h = hidden[r * ne + i];
                        want.push(Bounded::exact(h).add(sum));
                        mag.push(m + f64::from(h).abs());
                        host.push(h + acc32);
                        fused.push(h + accf);
                    }
                }
            }
            down_f32(be, bh.as_ref(), out_rows * ne)
        }
    };
    let mut floors = vec![(WRITTEN, host), (FUSED, fused)];
    floors.sort_by_key(|(name, _)| *name != ACC_FLOOR);
    Ok(AccRun {
        got,
        want,
        mag,
        floors,
    })
}

fn kind_seed(kind: Acc) -> u64 {
    match kind {
        Acc::Accumulate { prescaled } => 1 + u64::from(prescaled),
        Acc::Scaled => 3,
        Acc::Scatter { prescaled } => 4 + u64::from(prescaled),
        Acc::WeightScale => 6,
    }
}

fn acc_stem(kind: Acc) -> &'static str {
    match kind {
        Acc::Accumulate { .. } => "moe_accumulate",
        Acc::Scaled => "moe_accumulate_scaled",
        Acc::Scatter { .. } => "moe_scatter_reduce",
        Acc::WeightScale => "moe_weight_scale",
    }
}

const ACCS: [Acc; 6] = [
    Acc::Accumulate { prescaled: false },
    Acc::Accumulate { prescaled: true },
    Acc::Scaled,
    Acc::Scatter { prescaled: false },
    Acc::Scatter { prescaled: true },
    Acc::WeightScale,
];

fn acc_case(kind: Acc) -> DirectCase {
    let stem = acc_stem(kind);
    DirectCase {
        family: "moe_accumulate",
        label: format!("{kind:?} ne={ACC_NE} n_used={ACC_USED}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let r = acc_run(be, kind, false)?;
            // One multiply per output: no reduction, so the bound alone (S5g's rule).
            let rms = kind != Acc::WeightScale;
            let (note, fail) = if rms {
                conforming_floors(&r.floors, ACC_FLOOR, &|h| {
                    bounded_score(h, &r.want, &r.mag, &|_| 0.0, None).rms_ratio
                })
            } else {
                (String::new(), None)
            };
            Ok(Judged {
                score: Some(bounded_score(
                    &r.got,
                    &r.want,
                    &r.mag,
                    &|_| 0.0,
                    rms.then_some(&r.floors[0].1[..]),
                )),
                rms,
                fail,
                note,
                order: order_figures(&r.got, &r.floors),
            })
        }),
    }
}

// ─── the quantizers ───────────────────────────────────────────────────────────────────────────

/// The magnitude of the planted outliers in the cases. An invented figure, not a measured one: a
/// first-token activation in the thousands among values of a few units. Real massive activations
/// sit in a few fixed channels of a model; a dump of one is owed to the S10 evidence
/// (`B-S5H-LEFT`), not to these cases, which need only blocks that split and blocks that do not.
pub(super) const OUTLIER: f32 = 1500.0;

/// The outlier magnitudes the S10 measurements sweep, since [`OUTLIER`] is invented: from one past
/// the split threshold of the values beside it to one well past any figure seen.
pub(super) const OUTLIER_SWEEP: [f32; 3] = [100.0, OUTLIER, 10_000.0];

/// The magnitude of block 6's two equal maxima in [`outlier_rows`].
const TIED_MAX: f32 = 4.0;

/// The largest of the ordinary activations [`outlier_rows`] draws (two decades under it).
pub(super) const ORDINARY_MAX: f32 = 5.0;

/// Activations of `rows` rows of `k`: values spread over two decades under [`ORDINARY_MAX`], and
/// in rows 0 and 1 the planted blocks the module doc lists (block 0 to 3: one activation of
/// `magnitude`, alternating in sign; 4: one ten times the rest; 5: one of `magnitude` alone in a
/// zero block; 6: two equal maxima; 7: all zero).
pub(super) fn outlier_rows(rows: usize, k: usize, seed: u64, magnitude: f32) -> Vec<f32> {
    // Every planted outlier splits its block: it is past the quantizer's ratio to the largest
    // value beside it.
    assert!(magnitude > crate::recorder::QUANT_Q8_HI_RATIO * ORDINARY_MAX);
    assert!(k >= 8 * BLOCK);
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f32> = (0..rows * k)
        .map(|_| rng.value(false, 2.0) * (ORDINARY_MAX / 10.0))
        .collect();
    for r in 0..rows.min(2) {
        let row = &mut x[r * k..(r + 1) * k];
        for b in 0..4 {
            let lane = (rng.bits() % BLOCK as u64) as usize;
            row[b * BLOCK + lane] = if b % 2 == 0 { magnitude } else { -magnitude };
        }
        let b4 = &mut row[4 * BLOCK..5 * BLOCK];
        let top = b4.iter().fold(0f32, |a, v| a.max(v.abs()));
        b4[9] = 10.0 * top;
        let b5 = &mut row[5 * BLOCK..6 * BLOCK];
        b5.fill(0.0);
        b5[17] = magnitude;
        let b6 = &mut row[6 * BLOCK..7 * BLOCK];
        b6.fill(0.0);
        b6[3] = TIED_MAX;
        b6[20] = -TIED_MAX;
        row[7 * BLOCK..8 * BLOCK].fill(0.0);
    }
    x
}

/// What a quantizer run stored, per row: the codes, the f16 scale bits, the f16 sums and the
/// remainders (`[rem, lane]` per block).
pub(super) struct Stored {
    pub(super) codes: Vec<i8>,
    pub(super) dact: Vec<u16>,
    pub(super) sact: Vec<u16>,
    pub(super) hres: Vec<[f32; 2]>,
}

/// Download `n` rows of `k` from the quantizer's buffers.
pub(super) fn stored(
    be: &VulkanBackend,
    bufs: &[Box<dyn Buffer>; 4],
    n: usize,
    k: usize,
    hi: bool,
) -> Stored {
    let nblk = k / BLOCK;
    let h16 =
        |b: &dyn Buffer| -> Vec<u16> { bytemuck::cast_slice(&down(be, b, n * nblk * 2)).to_vec() };
    Stored {
        codes: down(be, bufs[0].as_ref(), n * k)
            .into_iter()
            .map(|b| b as i8)
            .collect(),
        dact: h16(bufs[1].as_ref()),
        sact: h16(bufs[2].as_ref()),
        hres: if hi {
            down_f32(be, bufs[3].as_ref(), n * nblk * 2)
                .chunks(2)
                .map(|c| [c[0], c[1]])
                .collect()
        } else {
            vec![[0.0; 2]; n * nblk]
        },
    }
}

/// The quantizer's buffers for `rows` rows of `k` (padded past them, as the expert GEMMs read a
/// whole row tile): codes, scales, sums and remainders.
pub(super) fn quant_bufs(be: &VulkanBackend, rows: usize, k: usize) -> [Box<dyn Buffer>; 4] {
    let (pad, nblk) = (rows.div_ceil(64) * 64 + 64, k / BLOCK);
    [
        zeros(be, pad * k),
        zeros(be, pad * nblk * 2),
        zeros(be, pad * nblk * 2),
        zeros(be, pad * nblk * 8),
    ]
}

/// The f32 scale a block of `v` is quantized with, before it is stored: `amax / 127`, or for an
/// outlier block that splits, the rest's, rounded up to an f16 (`quant_q8.comp`).
pub(super) fn block_scale(v: &[f32], hi: bool) -> f32 {
    let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    if hi {
        let top = v.iter().position(|x| x.abs() == amax).unwrap_or(0);
        let next = v
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != top)
            .fold(0f32, |a, (_, x)| a.max(x.abs()));
        if amax > crate::recorder::QUANT_Q8_HI_RATIO * next {
            return emulate::f16_read_ceil(next / 127.0);
        }
    }
    amax / 127.0
}

/// A quantizer run's stored outputs against the emulation of each row `rows[s]`: the codes, the
/// scales (with the split mark) and the remainders bit for bit, the sums to their bound.
fn judge_quant(rows: &[&[f32]], got: &Stored, k: usize, hi: bool) -> Judged {
    let nblk = k / BLOCK;
    let quant = if hi { Q8_OUTLIER } else { Q8_PLAIN };
    let (mut want, mut mag, mut sums) = (Vec::new(), Vec::new(), Vec::new());
    let (mut mismatch, mut splits) = (Vec::new(), 0);
    for (s, row) in rows.iter().enumerate() {
        let q = emulate::quantize(quant, row).expect("an emulated quantizer");
        for b in 0..nblk {
            let at = s * nblk + b;
            let codes = &got.codes[s * k + b * BLOCK..s * k + (b + 1) * BLOCK];
            if codes != &q.codes[b * BLOCK..(b + 1) * BLOCK] {
                mismatch.push(format!("row {s} block {b}: codes"));
            }
            if got.dact[at] != f16::from_f32(q.dact[b]).to_bits() {
                mismatch.push(format!(
                    "row {s} block {b}: scale {:#06x}, emulated {:#06x}",
                    got.dact[at],
                    f16::from_f32(q.dact[b]).to_bits()
                ));
            }
            if let Some(Some((rem, lane))) = q.hres.get(b) {
                splits += 1;
                let [g_rem, g_lane] = got.hres[at];
                if g_rem.to_bits() != rem.to_bits() || g_lane != *lane as f32 {
                    mismatch.push(format!(
                        "row {s} block {b}: remainder ({g_rem}, {g_lane}), emulated ({rem}, {lane})"
                    ));
                }
            }
            let v = &row[b * BLOCK..(b + 1) * BLOCK];
            let d = block_scale(v, hi);
            let terms: Vec<Bounded> = codes
                .iter()
                .map(|&c| Bounded::exact(d).mul(Bounded::exact(f32::from(c))))
                .collect();
            want.push(Bounded::sum(terms.iter().copied()));
            mag.push(terms.iter().map(|t| t.v.abs()).sum());
            sums.push(f16::from_bits(got.sact[at]).to_f32());
        }
    }
    Judged {
        score: Some(bounded_score(
            &sums,
            &want,
            &mag,
            &|v| store_ulp(Store::F16, v),
            None,
        )),
        rms: false,
        fail: (!mismatch.is_empty()).then(|| {
            format!(
                "{} of the codes, scales and remainders differ from the emulation: {}",
                mismatch.len(),
                mismatch[..mismatch.len().min(4)].join("; ")
            )
        }),
        note: format!(
            "codes, scales and {splits} remainders bit for bit over {} blocks; sact to its bound",
            rows.len() * nblk
        ),
        order: Vec::new(),
    }
}

const QUANT_K: usize = 1024;
const QUANT_TOKENS: usize = 8;

/// The slot rows of a gathering quantizer: every token twice, in a scrambled order.
fn bucket_rows(tokens: usize) -> Vec<u32> {
    (0..2 * tokens)
        .map(|s| ((s * 5 + 3) % tokens) as u32)
        .collect()
}

fn quant_case(gather: bool, hi: bool) -> DirectCase {
    let stem = match (gather, hi) {
        (false, false) => "quant_q8",
        (false, true) => "quant_q8_hi",
        (true, false) => "quant_q8_gather",
        (true, true) => "quant_q8_gather_hi",
    };
    DirectCase {
        family: "moe_quant",
        label: format!("{stem} tokens={QUANT_TOKENS} k={QUANT_K}"),
        stems: vec![stem],
        judged: stem,
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let k = QUANT_K;
            let x = outlier_rows(QUANT_TOKENS, k, 0x9a17, OUTLIER);
            let bx = up_f32(be, &x, BufferUsage::Activations);
            let rows: Vec<u32> = if gather {
                bucket_rows(QUANT_TOKENS)
            } else {
                (0..QUANT_TOKENS as u32).collect()
            };
            let bufs = quant_bufs(be, rows.len(), k);
            let br = up_u32(be, &rows);
            record(be, |rec| {
                let h = hi.then_some(bufs[3].as_ref());
                if gather {
                    rec.quant_q8_gather_with(
                        bx.as_ref(),
                        br.as_ref(),
                        bufs[0].as_ref(),
                        bufs[1].as_ref(),
                        bufs[2].as_ref(),
                        h,
                        rows.len(),
                        k,
                    );
                } else {
                    rec.quant_q8_with(
                        bx.as_ref(),
                        bufs[0].as_ref(),
                        bufs[1].as_ref(),
                        bufs[2].as_ref(),
                        h,
                        rows.len(),
                        k,
                    );
                }
                Ok(())
            })?;
            let got = stored(be, &bufs, rows.len(), k, hi);
            let src: Vec<&[f32]> = rows
                .iter()
                .map(|&t| &x[t as usize * k..(t as usize + 1) * k])
                .collect();
            Ok(judge_quant(&src, &got, k, hi))
        }),
    }
}

// ─── the families ─────────────────────────────────────────────────────────────────────────────

fn cases() -> Vec<DirectCase> {
    let mut out: Vec<DirectCase> = ROUTERS.into_iter().map(router_case).collect();
    out.extend(ACCS.into_iter().map(acc_case));
    for gather in [false, true] {
        for hi in [false, true] {
            out.push(quant_case(gather, hi));
        }
    }
    out
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_router_matches_its_emulation() {
    run_direct_family("moe_router", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_accumulate_matches_its_emulation() {
    run_direct_family("moe_accumulate", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_quant_matches_its_emulation() {
    run_direct_family("moe_quant", cases());
}

/// MEASUREMENT: the accumulate kernels against their floors' order models, bit for bit
/// ([`measure_direct_orders`]). Called by `measure_reduction_orders`.
pub(super) fn measure_moe_orders() {
    let picked: Vec<DirectCase> = cases()
        .into_iter()
        .filter(|c| c.family == "moe_accumulate")
        .collect();
    measure_direct_orders("moe", picked);
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The router's renormalisation dropped: the GPU runs DeepSeek V3's router with `norm_w` off,
/// and its weights are scored against the renormalised reference. A wrong selection rule:
/// ERNIE's ids are held to a reference that ranks the biased logit, not the biased probability
/// (the bug `moe_groups_bias_parity` was written against).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_router_fault_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted router faults: no Vulkan device");
        return;
    };
    let c = ROUTERS[3];
    let (logits, bias) = router_inputs(&c, 0xfa17);
    let plain = Router { norm_w: false, ..c };
    let (ids, wts) = run_topk(&be, &c, &plain, &logits, &bias).unwrap();
    let j = judge_router(&c, &logits, &bias, &ids, &wts, &|l| selection(&c, l, &bias));
    let err = j
        .verdict()
        .expect_err("unrenormalised weights must exceed the bound");
    say!("planted dropped renormalisation, caught by the bound: {err}");

    // ERNIE's router with a bias large enough to reorder the probabilities, not the logits.
    let c = Router {
        bias_range: (0.0, 0.3),
        tie: false,
        ..ROUTERS[2]
    };
    let (logits, bias) = router_inputs(&c, 0xfa18);
    let (ids, wts) = run_topk(&be, &c, &c, &logits, &bias).unwrap();
    let by_logit = |l: &[f32]| -> Vec<Bounded> {
        l.iter()
            .zip(&bias)
            .map(|(&x, &b)| Bounded::exact(x + b))
            .collect()
    };
    let j = judge_router(&c, &logits, &bias, &ids, &wts, &by_logit);
    let err = j
        .fail
        .expect("selection by the biased logit must disagree with the GPU");
    say!("planted selection by the biased logit, caught by the selection check: {err}");
    judge_router(&c, &logits, &bias, &ids, &wts, &|l| selection(&c, l, &bias))
        .verdict()
        .expect("the same run passes against its own rule");
}

/// An expert slot dropped from the accumulate (its weight read as zero), scored against the
/// reference with the slot in.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_expert_slot_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted dropped slot: no Vulkan device");
        return;
    };
    let r = acc_run(&be, Acc::Accumulate { prescaled: false }, true).unwrap();
    let s = bounded_score(&r.got, &r.want, &r.mag, &|_| 0.0, Some(&r.floors[0].1));
    let err = s
        .verdict()
        .expect_err("a dropped slot must exceed the bound");
    say!(
        "planted dropped expert slot, caught by {}: {err}",
        super::elementwise::caught_by(&s)
    );
}

/// The plain quantizer's emulation against the outlier build's output: the split blocks' codes,
/// scales and remainders disagree.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_plain_quantizer_disagrees_with_the_outlier_build() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted quantizer: no Vulkan device");
        return;
    };
    let k = QUANT_K;
    let x = outlier_rows(QUANT_TOKENS, k, 0x9a17, OUTLIER);
    let bx = up_f32(&be, &x, BufferUsage::Activations);
    let bufs = quant_bufs(&be, QUANT_TOKENS, k);
    record(&be, |rec| {
        rec.quant_q8_with(
            bx.as_ref(),
            bufs[0].as_ref(),
            bufs[1].as_ref(),
            bufs[2].as_ref(),
            Some(bufs[3].as_ref()),
            QUANT_TOKENS,
            k,
        );
        Ok(())
    })
    .unwrap();
    let got = stored(&be, &bufs, QUANT_TOKENS, k, true);
    let rows: Vec<&[f32]> = x.chunks(k).collect();
    judge_quant(&rows, &got, k, true)
        .verdict()
        .expect("the outlier build matches its own emulation");
    let err = judge_quant(&rows, &got, k, false)
        .verdict()
        .expect_err("the plain emulation must disagree on the split blocks");
    say!("planted plain quantizer, caught by the exact check: {err}");
}

/// `moe_scatter_reduce.comp`'s accumulate, and the planted copy's, whose sum clears its low 13
/// mantissa bits (keeping f16's ten) after every add. Integer bitmask truncation keeps the copy
/// free of the f16 extensions, prevents drivers from eliding an `unpackHalf2x16(packHalf2x16(…))`
/// round-trip back to f32, and avoids driver-dependent `packHalf2x16` rounding modes.
const SCATTER_ACC_LINE: &str = "acc += w * y_all[p * pc.ne + c];";
const F16_SCATTER_ACC_LINE: &str =
    "acc = uintBitsToFloat(floatBitsToUint(acc + w * y_all[p * pc.ne + c]) & 0xFFFFE000u);";

/// The precision-class plant: a copy of `moe_scatter_reduce` that accumulates in f16, compiled by
/// `glslc` from the build's own arguments and run beside the built kernel on the same operands.
/// The built kernel passes; the copy fails the bound. The operands are scaled so the f16 sums stay
/// finite: an overflow to infinity would fail any check and say nothing of the rounding.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_expert_accumulate_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted f16 accumulate: no Vulkan device");
        return;
    };
    let (rows, k, ne) = (ACC_ROWS, ACC_USED, ACC_NE);
    let mut rng = Lcg::new(0xf16);
    let y: Vec<f32> = (0..rows * k * ne).map(|_| rng.value(false, 2.0)).collect();
    let w: Vec<f32> = (0..rows * k)
        .map(|_| uniform(&mut rng, 0.01, 0.5))
        .collect();
    let perm: Vec<u32> = (0..(rows * k) as u32).rev().collect();
    let (mut want, mut mag) = (Vec::new(), Vec::new());
    for r in 0..rows {
        for i in 0..ne {
            let terms: Vec<Bounded> = (0..k)
                .map(|s| {
                    let p = perm[r * k + s] as usize;
                    Bounded::exact(w[p]).mul(Bounded::exact(y[p * ne + i]))
                })
                .collect();
            want.push(Bounded::sum(terms.iter().copied()));
            mag.push(terms.iter().map(|t| t.v.abs()).sum());
        }
    }
    let mut push = [0u8; 16];
    for (i, v) in [rows, ne, k, 0].into_iter().enumerate() {
        push[i * 4..i * 4 + 4].copy_from_slice(&(v as u32).to_ne_bytes());
    }
    let ids: &[f32] = bytemuck::cast_slice(&perm);
    let groups = (rows * ne).div_ceil(64) as u32;
    let run = |name: &'static str, spv: &[u32]| {
        let kern = be.kernel(name, spv, 4, 16);
        be.run_kernel(kern, &[&y, &w, ids], rows * ne, &push, groups)
            .expect("run the scatter reduce")
    };
    let built = run(
        "moe_scatter_reduce",
        crate::kernels::moe_scatter_reduce_spv(),
    );
    let s = bounded_score(&built, &want, &mag, &|_| 0.0, None);
    super::elementwise::verdict(&s, false).expect("the built kernel passes");
    let planted = super::elementwise::edited(
        "moe_scatter_reduce",
        &[(SCATTER_ACC_LINE, F16_SCATTER_ACC_LINE)],
    );
    let got = run("moe_scatter_reduce_f16_acc_planted", &planted);
    assert!(got.iter().all(|v| v.is_finite()), "the f16 sum overflowed");
    let s = bounded_score(&got, &want, &mag, &|_| 0.0, None);
    let err = super::elementwise::verdict(&s, false)
        .expect_err("an f16 accumulator must exceed the bound");
    say!("planted f16 expert accumulate, caught by the bound: {err}");
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// The selection check on hand-made scores: an exact tie must go to the lower id; overlapping
/// intervals pass in either order and count as decided the other way; a score wholly above the
/// pick fails.
#[test]
fn the_selection_check_takes_either_side_of_a_near_tie_only() {
    let p = |v: f64, e: f64| Bounded { v, e };
    let all = [true; 3];
    let exact = [p(1.0, 0.0), p(1.0, 0.0), p(0.5, 0.0)];
    assert_eq!(check_selection(&exact, &all, &[0, 1]), Ok(0));
    assert!(
        check_selection(&exact, &all, &[1, 0]).is_err(),
        "an exact tie goes to the lower id"
    );
    let near = [p(1.0, 1e-6), p(1.0 + 1e-7, 1e-6), p(0.5, 1e-6)];
    assert_eq!(check_selection(&near, &all, &[1]), Ok(0));
    assert_eq!(
        check_selection(&near, &all, &[0]),
        Ok(1),
        "inside the near-tie"
    );
    assert!(
        check_selection(&near, &all, &[2]).is_err(),
        "0.5 lies wholly below 1.0"
    );
    assert!(
        check_selection(&near, &[true, true, false], &[2]).is_err(),
        "a masked expert"
    );
    assert!(
        check_selection(&near, &all, &[1, 1]).is_err(),
        "an expert taken twice"
    );
    assert_eq!(boundary_ties(&near, &all, 1), 1);
    assert_eq!(
        boundary_ties(&exact, &all, 1),
        0,
        "exact scores have no near-tie"
    );
}

/// The router's weights on a hand-worked row: softmax over the selected logits 0 and ln 3 gives
/// 1/4 and 3/4, and the bound is a few ulp of each, not wide enough to admit a wrong gating.
#[test]
fn the_router_weights_match_a_hand_worked_row() {
    let c = Router {
        n_expert: 3,
        n_used: 2,
        tokens: 1,
        ..ROUTERS[0]
    };
    let l = [0.0f32, 3f32.ln(), -5.0];
    let w = weights(&c, &l, &[1, 0]);
    for (b, want) in w.iter().zip([0.75, 0.25]) {
        assert!((b.v - want).abs() < 1e-7, "{b:?}");
        assert!(b.e < 64.0 * ulp32(want) && b.e > ulp32(want), "{b:?}");
    }
    let sig = weights(
        &Router {
            gating: SIGMOID,
            ..c
        },
        &l,
        &[1, 0],
    );
    assert!(
        (sig[0].v - w[0].v).abs() > 100.0 * w[0].e,
        "sigmoid is not softmax"
    );
}

/// The planted quantizer blocks do what the module doc says, on the host emulation: blocks 0 to
/// 3 and 5 split, 4, 6 and 7 do not, and the zero block's scale is zero.
#[test]
fn the_outlier_rows_split_where_planted() {
    let x = outlier_rows(2, QUANT_K, 1, OUTLIER);
    for row in x.chunks(QUANT_K) {
        let q: Quantized = emulate::quantize(Q8_OUTLIER, row).unwrap();
        let split: Vec<bool> = (0..8).map(|b| q.hres[b].is_some()).collect();
        assert_eq!(split, [true, true, true, true, false, true, false, false]);
        assert_eq!(q.dact[7], 0.0);
        let b6 = &row[6 * BLOCK..7 * BLOCK];
        let at_max = b6.iter().filter(|v| v.abs() == TIED_MAX).count();
        assert_eq!(
            at_max, 2,
            "block 6 holds two equal maxima and nothing larger"
        );
        assert!(b6.iter().all(|v| v.abs() <= TIED_MAX));
        assert_eq!(block_scale(&row[..BLOCK], true), q.dact[0].abs());
    }
}

/// `conforming_floors` refuses a candidate whose RMS passes `RMS_MULTIPLE` times the adopted
/// floor's, and passes one inside it: the check can fail.
#[test]
fn a_conforming_order_past_the_multiple_is_refused() {
    let floors: Floors = vec![
        ("adopted", vec![1.0]),
        ("near", vec![1.5]),
        ("far", vec![3.0]),
    ];
    let rms = |h: &[f32]| f64::from(h[0]);
    let (_, fail) = conforming_floors(&floors[..2].to_vec(), "adopted", &rms);
    assert_eq!(fail, None);
    let (note, fail) = conforming_floors(&floors, "adopted", &rms);
    let fail = fail.expect("a candidate at 3x must be refused");
    assert!(fail.contains("far") && !fail.contains("near"), "{fail}");
    assert!(note.contains("near 1.500x"), "{note}");
}
