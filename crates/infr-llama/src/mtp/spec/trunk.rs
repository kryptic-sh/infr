//! The trunk forwards the speculative loop runs: the prompt prefill, the two verifies and the
//! one-row prefill.

use super::*;

/// Plain generation's prefill of `tokens`: every position but the last, through the same call it
/// makes, so the chunk split, the ubatch, the kernel choices and the per-token fallback are its
/// own and the trunk it leaves holds its bits. Returns the head input (`h`) of each row fed, in
/// order, `[rows * n_embd]`.
///
/// `tokens` is the whole prompt: whether the prefill is batched is decided by its length past the
/// slot's cached prefix, as in plain generation, and `req` is the caller's, whose GPU gate sets the
/// chunk height there too.
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder and the trunk forward's own inputs"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::mtp) fn run_prefill(
    be: &dyn Backend,
    bind: &BindWeightFn,
    prebound: Option<&crate::seam::BoundWeights>,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> Result<Vec<f32>> {
    let mut h = Vec::new();
    crate::seam::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        None,
        tokens,
        0,
        |_| {},
        state,
        max_ctx,
        crate::seam::ForwardJob {
            prebound,
            h_fed: Some(&mut h),
            req,
            ..Default::default()
        },
    )?;
    Ok(h)
}

/// Where `state` no longer holds the prompt's rows (`prompt_len - 1` of them: a recurrent state
/// that cannot rewind, or a ring that cannot serve the rewind), prefill them as plain generation
/// does, so that a forward of `tokens`, which starts with the prompt, feeds only rows that plain
/// generation decodes. Returns the positions of `tokens` the state then holds.
///
/// A prefill that a cancel cut short is an error ([`infr_core::RequestCancelled`]), also where
/// the per-token loop ended it without one.
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder and the trunk forward's own inputs"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn restore_prompt(
    be: &dyn Backend,
    bind: &BindWeightFn,
    prebound: Option<&crate::seam::BoundWeights>,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    prompt_len: usize,
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> Result<usize> {
    let held = state
        .as_ref()
        .map_or(0, |st| st.preview_start(be, cfg, tokens));
    if held + 1 >= prompt_len {
        return Ok(held);
    }
    run_prefill(
        be,
        bind,
        prebound,
        g,
        cfg,
        ec,
        token_embd,
        &tokens[..prompt_len],
        state,
        max_ctx,
        req,
    )?;
    infr_core::shutdown::ensure_not_requested()?;
    if crate::sampling::abort_requested(req) {
        return Err(infr_core::RequestCancelled.into());
    }
    Ok(prompt_len - 1)
}

/// One TARGET-trunk verify forward over `tokens`, returning (per-row greedy argmax ids `[m]`,
/// all-row hidden states `[m*n_embd]`) — the hidden rows are the extra tap the MTP head
/// consumes. Backend-generic: the trunk graph is `generate_dense_backend` (which already takes
/// `be` + a bind closure), so this drives Vulkan, Metal, or CPU by the caller's binder.
///
/// GPU-resident accept (issue #31): the runner's VERIFY branch appends a per-row `Op::Argmax`
/// when the backend supports it (`Capabilities::argmax_rows`; A/B escape via INFR_GPU_ARGMAX=0
/// or INFR_GPU_MTP_ACCEPT=0) so only m×4 id bytes cross the bus, not the m×vocab f32 logits.
/// When the device path is off (Metal, env A/B), the runner fills `logits` instead (ids left
/// empty) and THIS function does the exact host argmax per row — either way the caller sees the
/// same `[m]` id vector, bit-identical (both paths argmax the same f32 logits with strict-`>`
/// lowest-index tie-break).
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder and the trunk forward's own inputs"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::mtp) fn run_verify(
    be: &dyn Backend,
    bind: &BindWeightFn,
    prebound: Option<&crate::seam::BoundWeights>,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
    _req: Option<&crate::sampling::RequestCtx>,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let mut logits = Vec::new();
    let mut ids = Vec::new();
    let mut h = Vec::new();
    crate::seam::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        None,
        tokens,
        0,
        |_| {},
        state,
        max_ctx,
        crate::seam::ForwardJob {
            prebound,
            verify: Some(&mut logits),
            verify_ids: Some(&mut ids),
            h_out: Some(&mut h),
            ..Default::default()
        },
    )?;
    if ids.is_empty() {
        // Host fallback: the runner downloaded the m×vocab logits instead (see this fn's doc).
        let m = h.len() / cfg.n_embd;
        anyhow::ensure!(
            logits.len() == m * cfg.vocab,
            "run_verify: host-logits fallback expected {}*{} logits, got {}",
            m,
            cfg.vocab,
            logits.len()
        );
        ids = (0..m)
            .map(|j| argmax_row(&logits[j * cfg.vocab..(j + 1) * cfg.vocab]))
            .collect();
    }
    Ok((ids, h))
}

/// Full-distribution VERIFY forward — the temperature-aware MTP accept rule's twin of
/// [`run_verify`]. Identical batched trunk forward, except it passes `verify_ids: None` to
/// `generate_dense_backend`, which disables the GPU-resident argmax-only accept path (see that
/// param's doc) so the runner ALWAYS downloads the full `[m, vocab]` logits instead of `m` argmax
/// ids. `run_verify`'s fused id-only GPU accept can't support
/// `crate::seam::model::spec_accept_stochastic`'s importance-ratio test (it needs each row's full
/// truncated distribution, not just the argmax id), so temp>0 pays the full `m*vocab*4`-byte
/// download every verify cycle instead of `m*4` bytes — the perf tradeoff noted on
/// [`generate_mtp_spec_core`]'s doc. Returns `(logits [m*vocab], h [m*n_embd])`.
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder and the trunk forward's own inputs"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn run_verify_full(
    be: &dyn Backend,
    bind: &BindWeightFn,
    prebound: Option<&crate::seam::BoundWeights>,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
    _req: Option<&crate::sampling::RequestCtx>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut logits = Vec::new();
    let mut h = Vec::new();
    crate::seam::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        None,
        tokens,
        0,
        |_| {},
        state,
        max_ctx,
        crate::seam::ForwardJob {
            prebound,
            verify: Some(&mut logits),
            // `verify_ids: None` forces the full-logits download path (see this fn's doc)
            h_out: Some(&mut h),
            ..Default::default()
        },
    )?;
    Ok((logits, h))
}

/// Re-primes the trunk's KV/DeltaNet state over `tokens`' un-cached suffix WITHOUT paying
/// [`run_verify`]/[`run_verify_full`]'s full-batch lm_head cost — the reprime call site
/// (`mtp_reprime`'s doc on [`generate_mtp_spec_core`]) only ever consumes the LAST row's id (or
/// full distribution) and `h`, never the other `mr-1` rows [`run_verify`] computes the vocab-wide
/// `Op::Linear` over. This drives the ORDINARY (non-VERIFY) per-token decode path instead —
/// `generate_dense_backend`'s `logits_rows == 1` lm_head tail already extracts just the frontier
/// row via a `Copy` before the `Linear` (`seam/runner/tail.rs`'s `lm_in` selection), so the wasted
/// rows are simply never computed, not computed-then-discarded. `max_new = 1` samples that one
/// row greedily: it reads back `ids[0]` (the same
/// `Op::Argmax`-with-strict-`>`-tie-break every ordinary decode step already uses — bit-identical
/// to [`run_verify`]'s per-row argmax by construction, since it is the SAME kernel path); passing
/// `logits_out` additionally captures the row's raw logits (needed for the stochastic accept
/// rule's truncated distribution) without disturbing the sample. Using the exact path plain
/// (non-MTP) decode already runs for this shape is deliberate: it cannot introduce a NEW
/// precision asymmetry between the spec and non-spec streams (unlike, say, routing this row
/// through a small-batch GEMV kernel plain decode never touches — an int8-quantized-activation
/// mrow tier for Q5_K was tried as a *different* MTP verify lever earlier in this same campaign
/// and rejected for exactly that reason: it made MTP's own verify batch numerically diverge from
/// this fn's single-row path, occasionally flipping a greedy token). Returns `(id, logits or
/// empty, h[ne])` — `logits` is only populated when `want_logits` (the stochastic flavor).
///
/// The caller's state holds the prompt's prefill already, so every row this feeds is the prompt's
/// last token or a generated one, which plain generation decodes: where several are fed at once
/// they take the decode-matching kernels (`ForwardJob::decoded_rows`).
///
/// The row is sampled greedy and without penalties, whatever the configuration and the request
/// say: the caller applies both to the logits, and reads the id only where it applies neither. A
/// `req` of `None` also makes the forward one that no cancel ends.
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder and the trunk forward's own inputs"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(in crate::mtp) fn run_prime_last(
    be: &dyn Backend,
    bind: &BindWeightFn,
    prebound: Option<&crate::seam::BoundWeights>,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
    want_logits: bool,
    req: Option<&crate::sampling::RequestCtx>,
) -> Result<(u32, Vec<f32>, Vec<f32>)> {
    let argmax = req.map_or_else(
        || {
            crate::sampling::RequestCtx::new(crate::sampling::RequestSampling::default())
                .cancel_argmax()
        },
        crate::sampling::RequestCtx::cancel_argmax,
    );
    let mut logits = Vec::new();
    let mut h = Vec::new();
    let (ids, _) = crate::seam::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        None,
        tokens,
        1,
        |_| {},
        state,
        max_ctx,
        crate::seam::ForwardJob {
            prebound,
            // Rows past the prompt prefill are rows plain generation decodes.
            decoded_rows: true,
            logits_out: want_logits.then_some(&mut logits),
            h_out: Some(&mut h),
            req: Some(&argmax),
            ..Default::default()
        },
    )?;
    // A stop that arrived while the prefill ran ends the decode before its one token.
    if ids.is_empty() {
        infr_core::shutdown::ensure_not_requested()?;
        if crate::sampling::abort_requested(req) {
            return Err(infr_core::RequestCancelled.into());
        }
    }
    anyhow::ensure!(
        ids.len() == 1 && h.len() == cfg.n_embd,
        "run_prime_last: expected 1 id and {} h floats, got {} ids, {} h floats",
        cfg.n_embd,
        ids.len(),
        h.len()
    );
    Ok((ids[0], logits, h))
}

/// Re-verify a single tight-margin greedy position at `m = 1` on the ordinary decode path so its
/// argmax matches non-speculative target-only greedy decode.
///
/// `prompt_len` rows of `prefix` are the prompt; where the state no longer holds them they are
/// prefilled again first ([`restore_prompt`]).
///
/// Advances `state` from `boundary` (for unrewindable DeltaNet models, stepping one token at a
/// time so the recurrent state matches plain `m = 1` decode) up to `prefix[..prefix.len() - 1]`,
/// then runs `prefix[prefix.len() - 1]` as an `m = 1` forward (`run_prime_last` with
/// `want_logits = true`). Returns `(logits [vocab], h [n_embd])` for the final token of `prefix`.
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder and the trunk forward's own inputs"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn run_m1_reverify(
    be: &dyn Backend,
    bind: &BindWeightFn,
    prebound: Option<&crate::seam::BoundWeights>,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    prefix: &[u32],
    prompt_len: usize,
    boundary: usize,
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
    req: Option<&crate::sampling::RequestCtx>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let target_len = prefix.len();
    // A state rebuilt, or reset with nothing to rebuild (a one-token prompt), holds less than
    // `boundary`.
    let held = restore_prompt(
        be, bind, prebound, g, cfg, ec, token_embd, prefix, prompt_len, state, max_ctx, req,
    )?;
    let boundary = boundary.min(held);
    if cfg.has_unrewindable_state() && boundary < target_len {
        // Step one token at a time from `boundary` through `target_len - 1` so unrewindable
        // recurrent state (DeltaNet) matches plain `m = 1` decode bit-for-bit. `run_prime_last`
        // with `max_new = 1` feeds the single un-cached frontier token at `m = 1`.
        for end in (boundary + 1)..target_len {
            let _ = run_prime_last(
                be,
                bind,
                prebound,
                g,
                cfg,
                ec,
                token_embd,
                &prefix[..end],
                state,
                max_ctx,
                false,
                req,
            )?;
        }
    } else if target_len > 1 {
        // `max_new = 0` feeds `tokens[..tokens.len() - 1]` and leaves the frontier un-fed, so
        // passing `prefix` materializes `prefix[..target_len - 1]` and the `run_prime_last` call
        // below runs `prefix[target_len - 1]` at `m = 1`.
        let cancel = req.map(crate::sampling::RequestCtx::cancel_greedy);
        crate::seam::generate_dense_backend(
            be,
            bind,
            g,
            cfg,
            ec,
            token_embd,
            None,
            prefix,
            0,
            |_| {},
            state,
            max_ctx,
            crate::seam::ForwardJob {
                prebound,
                decoded_rows: true,
                req: cancel.as_ref(),
                ..Default::default()
            },
        )?;
    }
    let (_id, logits, h) = run_prime_last(
        be, bind, prebound, g, cfg, ec, token_embd, prefix, state, max_ctx, true, req,
    )?;
    Ok((logits, h))
}

/// Greedy argmax over one `[vocab]` logits row (unlike [`top1_softmax`], no probability needed —
/// `spec_accept`/the verify-round check only reads the winning id).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn argmax_row(row: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi as u32
}
