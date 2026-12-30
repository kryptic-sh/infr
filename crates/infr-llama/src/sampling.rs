//! Token sampling: the greedy or temperature + top-k + top-p draws, their RNG, and the log
//! probabilities reported for them.

use infr_core::math;

mod penalties;
mod request;
mod step_gate;

pub(crate) use penalties::Penalties;
pub use request::{
    EffectivePenalties, RequestCtx, RequestSampling, UnsupportedSampling, abort_requested,
};
pub(crate) use step_gate::GatePass;
pub use step_gate::StepGate;

/// Token sampling: greedy when `temp <= 0`, else temperature + top-k + top-p (nucleus). Qwen3
/// recommends temp 0.6 / top_k 20 / top_p 0.95 — pure greedy makes thinking models degenerate
/// (fail to close `</think>`, repeat, or stop without answering).
#[derive(Clone, Copy, Debug)]
pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// llama.cpp's `min_p`: drop every token whose probability is below `min_p` times the top
    /// token's, judged on the RAW logits (llama.cpp's chain runs it before temperature). `0`
    /// disables it. Inert under greedy, which only ever draws the top token.
    pub min_p: f32,
}
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Default for Sampler {
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Sampler {
    /// The process-default sampler, read from the resolved [`infr_core::config::SamplingCfg`]: the
    /// seam paths' sampling config.
    ///
    /// The defaults are `SamplingCfg::default()`'s: nothing set means `temp: 0.0`, which is GREEDY,
    /// so library callers and the golden/parity tests stay deterministic; the CLI sets
    /// chat-appropriate defaults for run/serve through the config's CLI layer instead of the
    /// environment. Its `top_k` and `top_p` are inert under greedy.
    pub fn from_cfg(cfg: &infr_core::config::SamplingCfg) -> Self {
        Self {
            temp: cfg.temp,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            min_p: cfg.min_p,
        }
    }

    /// The sampler the decode loop actually runs: ONE sequence's EXPLICIT overrides (its
    /// [`RequestCtx`], carried by the scheduler's slot) layered over [`from_cfg`](Self::from_cfg).
    /// `req: None` (`infr run`, most of `bench`, most tests) IS `from_cfg(cfg)` — the precedence is
    /// `RequestCtx` > `Config`.
    pub fn resolve(req: Option<&RequestCtx>, cfg: &infr_core::config::SamplingCfg) -> Self {
        let mut s = Self::from_cfg(cfg);
        if let Some(r) = req.map(RequestCtx::sampling) {
            if let Some(t) = r.temp {
                s.temp = t;
            }
            if let Some(k) = r.top_k {
                s.top_k = k;
            }
            if let Some(p) = r.top_p {
                s.top_p = p;
            }
            if let Some(m) = r.min_p {
                s.min_p = m;
            }
        }
        s
    }
}

/// The RNG seed for this generation: the sequence's explicit `seed` wins, else `sampling.seed`
/// (`INFR_SEED`), else wall clock (see [`seed_rng`]). Per-SEQUENCE, so `seed: 42` reproduces
/// byte-identically no matter how many other requests are in flight.
///
/// The seed is mixed through [`rngr::splitmix64`] before it becomes the xorshift state: one
/// xorshift64 step leaves a small state small, so an unmixed small seed would make the first
/// [`next_uniform`] draw 0, which picks the most likely token: `seed: 42` would always open
/// greedily. Only a mixed seed of `0`, xorshift64's one forbidden state, is remapped
/// ([`rngr::XorShift64::new`]), so distinct seeds stay distinct streams; every seed entry point
/// ([`seed_rng`], DiffusionGemma's per-block reseed) takes that same route.
pub(crate) fn resolve_seed(req: Option<&RequestCtx>, cfg: &infr_core::config::SamplingCfg) -> u64 {
    match req.and_then(|r| r.sampling.seed) {
        Some(s) => rngr::XorShift64::from_mixed(s).state(),
        None => seed_rng(cfg),
    }
}

/// RNG seed for a generation's sampling draws (unused under greedy). `sampling.seed`
/// (`INFR_SEED`) pins it for distribution-identity testing (chained and per-token temp sampling
/// draw the same stream given the same seed, also when the backend declines a chain or cuts it
/// short); unset falls back to a wall-clock seed.
///
/// `sampling.seed` is deliberately an `Option`: the knob has TWO defaults in the tree (this
/// wall-clock one, and `42` in the CLI/diffusion paths) and BOTH stay at their own site.
///
/// The result is mixed and remapped by [`rngr::XorShift64::from_mixed`], exactly as
/// [`resolve_seed`] does. The mix keeps a small `INFR_SEED` from opening with the greedy token
/// (see [`resolve_seed`]); the remap keeps `INFR_SEED=2` and `INFR_SEED=3` DIFFERENT streams and
/// stops the wall-clock fallback from ever handing back xorshift's forbidden zero state.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn seed_rng(cfg: &infr_core::config::SamplingCfg) -> u64 {
    rngr::XorShift64::from_mixed(cfg.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(rngr::GOLDEN_GAMMA, |d| d.as_nanos() as u64)
    }))
    .state()
}

/// Advance the xorshift64 state and return a uniform draw in [0, 1) — the factored-out RNG step
/// shared by the host sampler and the GPU `Op::Sample` path (which uploads the draw as the
/// kernel's `u` input, keeping the two paths distribution-identical).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn next_uniform(rng: &mut u64) -> f32 {
    let x = rngr::xorshift64_step(*rng);
    *rng = x;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn argmax(v: &[f32]) -> usize {
    let mut bi = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi
}

/// How many candidates the `top_k == 0` nucleus probe selects on its first pass.
///
/// A `top_p` nucleus is the smallest DESCENDING prefix whose mass reaches `top_p`, so the right
/// size is "however deep the model's uncertainty goes at this position", not "vocab". At the
/// shipped Llama defaults (temp 0.6, top_p 0.9) on a 128256-entry vocab a measured, deliberately
/// peaked logit row needs **18** entries; pushing to top_p 0.95 needs **23**. Even pathologically
/// flat rows only run into the thousands. 1024 is ~50x the measured need, and deliberately so:
/// the two error directions cost wildly different amounts. Over-shooting K costs one `k log k`
/// sort of the surplus (measured at n = 128256: K=1024 is ~18µs/call slower than K=256, 526 vs
/// 508), while under-shooting costs a whole extra O(n) `select_nth_unstable_by` pass over the
/// vocab (~200µs). So err generous — a K that is 4x too big is an order of magnitude cheaper than
/// one widening, and the widening below is there for the rows no fixed K could have covered.
const NUCLEUS_PROBE_K: usize = 1024;

/// Widening factor when [`NUCLEUS_PROBE_K`] candidates did not reach `top_p`.
///
/// A near-uniform row can want the WHOLE vocab even at top_p 0.9, so the widening path is live
/// code, not a defensive branch — it just has to get there in few passes, because each pass re-runs
/// the O(n) selection. Doubling takes 8 passes to cross 128256 from 1024; ×8 takes 2 (1024 → 8192 →
/// n, see the `n / 2` snap below). `top_p >= 1` skips the selection entirely (see
/// [`truncated_softmax`]).
const NUCLEUS_WIDEN: usize = 8;

/// The value reported for a probability that underflowed to 0 in binary32, which has no finite
/// logarithm: `serde_json` writes `-inf` as `null`, and a client reading `logprob` as a number
/// would choke. llama.cpp's server (`completion_token_output::logarithm`) reports the lowest
/// finite float in that case, and so does this.
const LOGPROB_FLOOR: f32 = f32::MIN;

/// Build the truncated, normalized sampling support shared by [`sample_logits`] and
/// [`truncated_dist`]: top-k select, top-p (nucleus) cutoff on raw probabilities, then temperature
/// softmax normalized over the kept support. Returns `(idx, probs)` — parallel, ALREADY truncated
/// to the nucleus (and `min_p` when active, which can leave `probs` summing to ≤1). The pairs are
/// descending by logit, except with `top_k == 0` and `top_p >= 1`: that support is every token with
/// nonzero probability, in ascending index order, and no consumer may take `idx[0]` as the most
/// likely token.
/// The caller performs the final draw (bit-pinned) or hands the pairs out; keeping the draw OUT of
/// here is what preserves the existing sampler's exact float ops.
///
/// `temp` is clamped to a positive value (callers only reach this for `temp>0`; the clamp is a
/// div-by-zero guard). When `top_k==0` the support is the whole vocab, but instead of sorting all
/// of it only a bounded [`NUCLEUS_PROBE_K`] prefix is selected and sorted, widened on demand.
///
/// `min_p > 0` then also drops every token whose RAW logit is below the top logit plus
/// `ln(min_p)` — llama.cpp's `min_p` test (`p_i >= min_p * p_max` before temperature), in its
/// float expression. Its kept set and top-p's are both descending prefixes, so their order in the
/// chain does not matter: the support is the shorter one. The top token is always kept, as
/// llama.cpp's sorted path keeps it. `min_p <= 0` takes none of these branches, so the result is
/// bit-identical to the sampler without it.
fn truncated_softmax(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    let temp = if temp > 0.0 { temp } else { 1.0 };
    // Capped at the top logit, so a `min_p` above 1 (the server refuses one, a library caller need
    // not) still keeps the top token instead of leaving no candidates. At `min_p <= 1` the cap
    // changes nothing.
    let min_logit = |maxl: f32| (min_p > 0.0).then(|| (maxl + math::ln(min_p)).min(maxl));
    let k = if top_k == 0 { n } else { top_k.min(n) };
    if k < n {
        // Bounded top-k: the shared core, then the `min_p` cut only this sampler has.
        let (mut idx, mut probs) = infr_core::sampling::top_k_support(logits, k, temp, top_p);
        if let Some(m) = min_logit(logits[idx[0]]) {
            let kept = idx.iter().take_while(|&&i| logits[i] >= m).count();
            idx.truncate(kept.max(1));
            probs.truncate(kept.max(1));
        }
        (idx, probs)
    } else {
        // top_k==0 (or top_k >= n) — the DEFAULT for the whole Llama-3.x/4 family, which mirrors
        // Meta's published generation_config (temp 0.6, top_p 0.9, top_k off). `top_k == 0` with
        // `top_p < 1.0` or `min_p > 0.0` runs on the GPU when `caps.gpu_sample_full_vocab` is set,
        // falling back here on overflow, `top_p >= 1.0` with `min_p <= 0`, penalties, logprobs, or
        // constrained decoding. Reuse thread-local vocab scratch buffers to avoid per-token heap
        // allocations.
        //
        // The two O(n) passes below are LOAD-BEARING and stay: `maxl` for the exp shift, and the
        // full-vocab sum (`sum_raw` when `top_p < 1`, tempered `sum` when `top_p >= 1`) as the TRUE
        // full-vocab softmax denominator. Restricting the raw denominator to the selected
        // candidates would renormalize over a subset and silently change the nucleus cutoff (and
        // hence the sampled token, and `truncated_dist`'s MTP accept ratios). Note the index-order
        // summation is also what makes this arm deterministic and consistent across widening
        // passes.
        thread_local! {
            static FULL_VOCAB_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<usize>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        let maxl = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_logit = min_logit(maxl);
        // Ordering is descending by logit with ties broken by ASCENDING INDEX. `total_cmp` gives a
        // total order over floats (so `-inf` masked logits sort last, never into the nucleus), and
        // the index tiebreak makes the result fully DETERMINISTIC: `select_nth_unstable_by` and
        // `sort_unstable_by` are unstable, so without it two tokens with bit-identical logits could
        // swap places between runs or rustc versions. Tied entries carry identical probabilities,
        // so this only pins WHICH of two indistinguishable ids comes back.
        let cmp = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b));

        FULL_VOCAB_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let (e_buf, order_buf) = &mut *scratch;

            // `top_p >= 1` with no top-k cut (`top_k` 0, or at least `n`) keeps every token that
            // has any mass, so no order is needed and none is built: one O(n) pass in index order,
            // where the widening below would end in a sort of the whole vocab (llama.cpp's top-p
            // returns at once for `p >= 1` as well). Zero-probability tokens (masked `-inf`, or
            // underflowed) are left out, which the sorted loop gets for free by putting them last:
            // in index order one in front would take a draw of exactly 0. A row whose `sum` is not
            // finite (a NaN or `+inf` logit, or every logit `-inf`) has no distribution to keep
            // and stays on the sorted path, which handles it as before.
            if top_p >= 1.0 {
                e_buf.clear();
                e_buf.extend(logits.iter().map(|&l| (l - maxl) / temp));
                math::exp_slice(e_buf);
                let sum: f32 = e_buf.iter().sum();
                if sum.is_finite() {
                    let mut idx = Vec::with_capacity(n);
                    let mut probs = Vec::with_capacity(n);
                    for (i, &l) in logits.iter().enumerate() {
                        let p = e_buf[i] / sum;
                        if p > 0.0 && min_logit.is_none_or(|m| l >= m) {
                            idx.push(i);
                            probs.push(p);
                        }
                    }
                    return (idx, probs);
                }
                order_buf.clear();
                order_buf.extend(0..n);
                order_buf.sort_unstable_by(cmp);
                #[cfg(test)]
                tests::NUCLEUS_SORTED.with(|s| s.set(s.get() + n));
                let mut kept = 0usize;
                for &i in order_buf.iter() {
                    if min_logit.is_some_and(|m| logits[i] < m) && kept > 0 {
                        break;
                    }
                    kept += 1;
                }
                let idx = order_buf[..kept].to_vec();
                let probs = idx.iter().map(|&i| e_buf[i] / sum).collect();
                return (idx, probs);
            }

            // `top_p < 1.0`: compute raw probabilities over the full vocab to place the nucleus
            // cutoff, then compute tempered probabilities normalized over the kept prefix
            // (matching llama.cpp).
            e_buf.clear();
            e_buf.extend(logits.iter().map(|&l| l - maxl));
            math::exp_slice(e_buf);
            let sum_raw: f32 = e_buf.iter().sum();

            // An order over the whole vocab is not needed, so this is one bounded partial
            // selection rather than a heap of every entry allocated per token.
            order_buf.clear();
            order_buf.extend(0..n);
            let mut k = NUCLEUS_PROBE_K.min(n); // clamp: n may be smaller than the probe
            loop {
                if k < n {
                    order_buf.select_nth_unstable_by(k - 1, cmp); // top-k at the front (unordered)
                }
                #[cfg(test)]
                tests::NUCLEUS_SORTED.with(|s| s.set(s.get() + k));
                order_buf[..k].sort_unstable_by(cmp); // descending by logit, ties by index
                let mut kept = 0usize;
                let mut cum = 0.0f32;
                let mut reached = false;
                for &i in &order_buf[..k] {
                    // `order_buf` is descending, so the first token under the min-p floor ends the
                    // support exactly as reaching `top_p` does — and spares the widening pass.
                    if min_logit.is_some_and(|m| logits[i] < m) && kept > 0 {
                        reached = true;
                        break;
                    }
                    kept += 1;
                    cum += e_buf[i] / sum_raw;
                    if cum >= top_p {
                        reached = true;
                        break;
                    }
                }
                if reached || k == n {
                    // `reached`: `order_buf[..kept]` already stops at the cutoff. `k == n`: the
                    // nucleus is the whole vocab (a flat enough row) — never truncate short of
                    // `top_p`; that would drop mass the draw expects.
                    let idx = order_buf[..kept].to_vec();
                    let mut probs: Vec<f32> =
                        idx.iter().map(|&i| (logits[i] - maxl) / temp).collect();
                    math::exp_slice(&mut probs);
                    let sum: f32 = probs.iter().sum();
                    for p in probs.iter_mut() {
                        *p /= sum;
                    }
                    return (idx, probs);
                }
                // Widen. Snapping to `n` once the next step would land past the halfway mark
                // avoids a near-full selection followed immediately by a full one.
                k = if k.saturating_mul(NUCLEUS_WIDEN) >= n / 2 {
                    n
                } else {
                    k * NUCLEUS_WIDEN
                };
            }
        })
    }
}

/// Sample a token id from `logits` per `s`. Greedy if `temp<=0`/`top_k==1`; else temperature +
/// top-k + top-p (nucleus). `rng` is an xorshift64 state advanced in place.
///
/// An EMPTY `logits` returns token `0` and trips a `debug_assert!`, exactly as its sibling
/// [`sample_from_dist`] does for an empty distribution — the two are the crate's only "draw an id"
/// entry points and they must not disagree about the degenerate input. Before the guard the two
/// paths through this function failed in two DIFFERENT wrong ways on an empty slice: the sampled
/// path ran `truncated_softmax`'s `top_k==0` arm over an empty heap and then panicked on
/// `idx[idx.len() - 1]`, while the greedy path silently returned [`argmax`]'s `0`. A real vocab is
/// never empty, so the `debug_assert!` is what states that: it makes the "can't happen" LOUD in
/// tests and under `infr`'s debug builds, while release keeps the sibling's total behaviour rather
/// than aborting a live request over a slice a caller mis-sliced. The MTP speculative path calls
/// this with caller-computed per-position slices, so "the caller built the slice" is the case that
/// motivates a defined answer at all.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn sample_logits(logits: &[f32], s: Sampler, rng: &mut u64) -> u32 {
    if logits.is_empty() {
        debug_assert!(false, "sample_logits over an empty logits row");
        return 0; // empty support: nothing to draw (caller-guaranteed not to happen)
    }
    if s.temp <= 0.0 || s.top_k == 1 {
        return argmax(logits) as u32;
    }
    let (idx, probs) = truncated_softmax(logits, s.temp, s.top_k, s.top_p, s.min_p);
    // Final bit-pinned draw against the (un-renormalized) nucleus `probs`, scaled by their total:
    // the shared CDF walk, which never renormalizes `probs` a second time.
    let (j, r) = infr_core::sampling::draw(&probs, next_uniform(rng));
    // A draw of exactly 0 (one uniform in 2^24) lands on the first entry with any mass. The
    // sorted supports start with the most likely token, but the index-order one (`top_k` 0,
    // `top_p` 1) starts at the lowest id with nonzero mass — which can be a token whose mass only
    // failed to underflow, such as one a `logit_bias` of -100 banned. Take the most likely token,
    // as the sorted paths do; on those `argmax` is entry 0, so their draw is unchanged.
    if r == 0.0 {
        return idx[argmax(&probs)] as u32;
    }
    idx[j] as u32
}

/// Temperature + top-k + top-p (nucleus) truncated distribution over `logits`, returned as
/// `(vocab id, normalized probability)` pairs summing to 1 — the same support selection
/// [`sample_logits`] draws from, just not collapsed into a single draw. A fresh, SEPARATE
/// implementation (not a shared refactor of `sample_logits`) so the existing bit-pinned
/// greedy/temperature decode path is untouched by this addition — see `sample_logits`'s callers
/// (the GPU `Op::Sample` parity tests) for why that path's exact float ops must not move.
///
/// Used by the MTP temperature-aware speculative accept rule
/// (`crate::seam::model::spec_accept_stochastic`): the proposal (`q`, from the draft head) and
/// target (`p`, from the trunk verify) distributions are truncated with the SAME `Sampler` config,
/// so the importance ratio `p(x)/q(x)` and the residual `max(p-q,0)` are well-defined — a token
/// truncated out of a distribution simply has probability 0 in it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn truncated_dist(logits: &[f32], s: Sampler) -> Vec<(u32, f32)> {
    // Same support selection as `sample_logits`, but renormalized to sum to 1 over the nucleus (a
    // proper distribution) rather than collapsed into one draw. The nucleus renorm happens ONCE,
    // here, against the helper's `probs` — no coupled `cutoff`/`total` invariant to keep in sync.
    let (idx, probs) = truncated_softmax(logits, s.temp, s.top_k, s.top_p, s.min_p);
    let total: f32 = probs.iter().sum();
    idx.iter()
        .zip(probs.iter())
        .map(|(&i, &p)| (i as u32, p / total))
        .collect()
}

/// One token's log probability and up to `top_n` most likely alternatives: the log-softmax of the
/// whole logits row. Top-k/top-p/min-p truncate the SAMPLING support, but they are not part of
/// the model's distribution: renormalizing over the nucleus reports 0.0 for a token the model was
/// merely the most likely to emit, which is exactly the confidence signal a logprobs client
/// reads. Text is left empty for the caller that owns the tokenizer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn token_logprob(
    logits: &[f32],
    selected: u32,
    top_n: usize,
) -> infr_chat::TokenLogprob {
    // The model's OWN distribution: no temperature (it is a sampling knob, applied after the
    // distribution is fixed, and llama.cpp's `n_probs` reports without it too), and no top-k /
    // top-p / min-p truncation, which narrows the sampling support rather than the distribution.
    // `logits` reach here after `logit_bias` and the penalties were applied, so those ARE included.
    //
    // `ln p_i = l_i - max - ln(sum_j e^(l_j - max))`, taken directly rather than as the logarithm
    // of a normalized probability, so a token whose probability underflows binary32 still gets
    // its finite value. The normalizer is summed in binary64, because a binary32 running sum over
    // a whole vocabulary accumulates a rounding error per term and shifts every reported value by
    // the same amount. Its logarithm is binary64 (`math::ln_f64`, deterministic pure-Rust):
    // platform `ln` is barred here because its last bits differ across platforms
    // (`tests/no_platform_libm.rs` in `infr-core`).
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| f64::from(math::exp(l - max))).sum();
    let norm = f64::from(max) + math::ln_f64(sum);
    // A `-inf` logit, or a value past binary32's range, has no finite report: clamped, as below.
    let logprob_of = |l: f32| ((f64::from(l) - norm) as f32).max(LOGPROB_FLOOR);
    let logprob = logits
        .get(selected as usize)
        .map_or(LOGPROB_FLOOR, |&l| logprob_of(l));
    if top_n == 0 {
        return infr_chat::TokenLogprob::unresolved(selected, logprob, Vec::new());
    }
    let mut dist: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &l)| (id as u32, l))
        .collect();
    // Select the top n in O(n), then sort only those n. Log probabilities order as the logits do.
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if dist.len() > top_n {
        dist.select_nth_unstable_by(top_n - 1, cmp);
        dist.truncate(top_n);
    }
    dist.sort_unstable_by(cmp);
    let top = dist
        .into_iter()
        .map(|(id, l)| infr_chat::TokenLogprobAlt {
            token: id,
            text: String::new(),
            bytes: Vec::new(),
            logprob: logprob_of(l),
        })
        .collect();
    infr_chat::TokenLogprob::unresolved(selected, logprob, top)
}

/// Log probability of a token deterministically forced by a grammar constraint (probability 1,
/// log probability 0, with at most the forced token itself in `top`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn forced_token_logprob(selected: u32, top_n: usize) -> infr_chat::TokenLogprob {
    let top = if top_n == 0 {
        Vec::new()
    } else {
        vec![infr_chat::TokenLogprobAlt {
            token: selected,
            text: String::new(),
            bytes: Vec::new(),
            logprob: 0.0,
        }]
    };
    infr_chat::TokenLogprob::unresolved(selected, 0.0, top)
}

/// Draw one id from a normalized `(id, prob)` distribution (as returned by [`truncated_dist`])
/// using the shared xorshift64 uniform draw — the stochastic MTP accept rule's residual/bonus
/// sampling (`crate::seam::model::spec_accept_stochastic`).
///
/// Empty distribution ⇒ token `0` plus a `debug_assert!`, the same contract [`sample_logits`]
/// states for an empty logits row. Keep the two arms identical; they are the crate's two "draw an
/// id" entry points, and a caller that hits the degenerate case should not get a panic from one
/// and a `0` from the other depending on which one it happened to call.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn sample_from_dist(dist: &[(u32, f32)], rng: &mut u64) -> u32 {
    let Some(&(last_id, _)) = dist.last() else {
        debug_assert!(false, "sample_from_dist over an empty distribution");
        return 0; // empty distribution: nothing to draw (caller-guaranteed not to happen)
    };
    let r = next_uniform(rng);
    // Match `sample_logits`: a draw of exactly 0 (one uniform in 2^24) would otherwise land on the
    // first entry with any mass (or even a leading zero-mass entry). On the index-order support
    // (`top_k` 0, `top_p` 1) that is the lowest id, which can be a `logit_bias`-banned token whose
    // mass failed to underflow; take the most likely token instead.
    if r == 0.0 {
        let mut best_id = dist[0].0;
        let mut best_p = f32::NEG_INFINITY;
        for &(id, p) in dist {
            if p > best_p {
                best_p = p;
                best_id = id;
            }
        }
        return best_id;
    }
    let mut acc = 0.0;
    let mut last_nonzero = None;
    for &(id, p) in dist {
        if p > 0.0 {
            last_nonzero = Some(id);
            acc += p;
            if r <= acc {
                return id;
            }
        }
    }
    // Float rounding: r landed a hair past the cumulative sum — take the last entry with mass.
    last_nonzero.unwrap_or(last_id)
}

#[cfg(test)]
#[path = "sampling/sampling_tests.rs"]
mod tests;
