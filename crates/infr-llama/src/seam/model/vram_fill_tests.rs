//! The post-KV reserve against a deep prefill: a context the fit accepted must fill to its full
//! length without the VRAM budget guard refusing, which is what `memory.post_kv_reserve_mib` pays
//! for (activations, the pool's block granularity, the driver's own growth and the budget's drop).
//! The device is the one the test environment names (`INFR_DEV`), and the reserve is the one the
//! environment resolves (`INFR_TUNE=memory.post_kv_reserve_mib=N`). Ignored by default like every
//! other model-gated GPU test, and skipped without a GPU or without its model in the HF cache.

#[cfg(test)]
mod tests {
    use super::super::vram_limit_tests::tests::{in_use, limited_cfg_with, qwen3_06b, reader};
    use infr_core::backend::Backend;

    use crate::seam::model::{DenseVulkanSession, SeamModel};

    /// Decode steps run after the prefill, so the first tokens past the full context's fill are
    /// fed too.
    const DECODE_TOKENS: usize = 4;

    /// Tokens left free at the end of the window for the decode feed, so the fill plus the decode
    /// reaches the window's last row.
    const TAIL: usize = DECODE_TOKENS + 1;

    /// The context search's step, in tokens.
    const CTX_STEP: usize = 512;

    /// A session at the explicit context `ctx`, as `infr bench` opens one, loaded by a one-token
    /// generate so the full fit with the weights has run, or the first line of the refusal at
    /// either step. The session's `max_ctx` is then the capacity it serves, which the load's
    /// re-clamp can leave below `ctx`. The device's memory in use settles first, so a probe's fit
    /// does not read what the one before it freed.
    fn probe(model: &SeamModel, name: &str, ctx: usize) -> Result<DenseVulkanSession, String> {
        in_use();
        let res = model.vulkan_session(ctx).and_then(|mut sess| {
            model.generate_vulkan_session_ids(&mut sess, &model.bench_prompt(1), 1, |_| {})?;
            Ok(sess)
        });
        match &res {
            Ok(sess) => eprintln!(
                "{name}: probe ctx {ctx}: accepted, serving {} after the load",
                sess.max_ctx
            ),
            Err(e) => eprintln!(
                "{name}: probe ctx {ctx}: refused: {}",
                format!("{e:#}").lines().next().unwrap_or("")
            ),
        }
        res.map_err(|e| format!("{e:#}"))
    }

    /// The largest explicit context the fit accepts for `model`, in steps of [`CTX_STEP`], as a
    /// session opened at it: bisection between the context the fit picks by itself (accepted) and
    /// the trained window, a refusal counting as not accepted. Acceptance is assumed monotone in
    /// the context, not guaranteed: the pre-load q8 rung and the load's re-clamp can disagree, and
    /// the per-probe lines show it after the fact. Each probe's session is dropped before the
    /// next.
    fn largest_fitted(
        model: &SeamModel,
        name: &str,
    ) -> Result<(usize, DenseVulkanSession), String> {
        in_use();
        let auto = model
            .vulkan_session_default()
            .map_err(|e| format!("{name}: the fit refused every context: {e:#}"))?
            .max_ctx;
        let (mut lo, mut hi) = (auto, model.cfg.n_ctx_train / CTX_STEP * CTX_STEP);
        eprintln!("{name}: the fit picks ctx {auto} by itself; searching up to {hi}");
        // `lo` is accepted, every context from `hi` up is not (or is the end of the window).
        if hi > lo && probe(model, name, hi).is_ok() {
            lo = hi;
        } else {
            while hi > lo + CTX_STEP {
                let mid = (lo + hi) / 2 / CTX_STEP * CTX_STEP;
                if mid <= lo {
                    break;
                }
                if probe(model, name, mid).is_ok() {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
        }
        probe(model, name, lo).map(|sess| (lo, sess))
    }

    /// Fits the largest explicit context the fit accepts for `path` ([`largest_fitted`]), prefills
    /// it to (near) its full length in the default chunking and decodes a few tokens. `Err` names
    /// the context requested and served, the KV formats, the reserve and the error.
    fn fill(name: &str, path: &std::path::Path) -> Result<(), String> {
        let model = SeamModel::load_with(
            path,
            None,
            limited_cfg_with(u64::MAX, None, |c| c.kv.overflow = false),
        )
        .map_err(|e| format!("{name}: model load: {e:#}"))?;
        let (requested, mut sess) = largest_fitted(&model, name)?;
        let ctx = sess.max_ctx;
        let reserve_mib = sess.be.vram().post_kv_reserve >> 20;
        let prompt = model.bench_prompt(ctx.saturating_sub(TAIL).max(1));
        eprintln!(
            "{name} on {}: the largest ctx the fit accepted is {requested}, serving {ctx}, with a {reserve_mib} MiB post-KV reserve; \
             filling {} tokens",
            sess.be.capabilities().name,
            prompt.len()
        );
        let end = model.generate_vulkan_session_ids(&mut sess, &prompt, DECODE_TOKENS, |_| {});
        // The slot's formats, as the run left them (the KV is allocated before any forward runs,
        // so a refusal mid-prefill still leaves its slot).
        let (k_fmt, v_fmt, cached) = sess
            .pool
            .slots
            .iter()
            .flatten()
            .next()
            .map_or((None, None, 0), |kv| {
                (Some(kv.k_fmt), Some(kv.v_fmt), kv.cached_len())
            });
        match end {
            Ok(ids) => {
                // A successful run records the prompt and the decoded tokens it fed back, so a
                // skipped or truncated prefill leaves fewer rows than the prompt.
                if ids.is_empty() || cached < prompt.len() {
                    return Err(format!(
                        "{name}: ctx {requested} requested, {ctx} served ({k_fmt:?} K, {v_fmt:?} V KV): \
                         the run ended with {cached} rows cached for a {} token prompt and {} \
                         decoded tokens",
                        prompt.len(),
                        ids.len()
                    ));
                }
                eprintln!(
                    "{name}: filled {} tokens of ctx {ctx} ({k_fmt:?}/{v_fmt:?} KV), {cached} rows \
                     cached, decoded {}",
                    prompt.len(),
                    ids.len()
                );
                Ok(())
            }
            Err(e) => Err(format!(
                "{name}: ctx {requested} requested, {ctx} served ({k_fmt:?} K, {v_fmt:?} V KV), \
                 filling {} tokens, memory.post_kv_reserve_mib {reserve_mib}: {e:#}",
                prompt.len()
            )),
        }
    }

    /// The invariant the post-KV reserve exists for: any context the seam's fit accepts fills to
    /// its length without a budget guard refusal. Goes red at a reserve that undercuts what a deep
    /// prefill allocates after the KV cache, and fails on any error in the fill, not only the
    /// guard's. Skipped on unified memory: the fit takes the whole trained window there, so the
    /// post-KV reserve is never at a boundary and the run is only a long fill. The model loads with
    /// `kv.overflow` pinned off: this test guards the VRAM post-KV reserve, and a cache spilled to
    /// host would bypass it.
    #[test]
    #[ignore = "requires a Vulkan GPU: INFR_DEV names the device; Qwen3-0.6B and Ternary-Bonsai-1.7B in the HF cache"]
    fn a_fitted_ctx_fills_to_its_length_without_a_guard_refusal() {
        let Some(reader) = reader() else {
            return;
        };
        if reader.capabilities().unified_memory {
            eprintln!(
                "skip: unified memory \u{2014} the fit takes the whole trained window, so the \
                 post-KV reserve this test guards is never at a boundary"
            );
            return;
        }
        let bonsai = crate::util::test_hub_gguf_optional(
            "prism-ml/Ternary-Bonsai-1.7B-gguf",
            "Ternary-Bonsai-1.7B-Q2_0_g64.gguf",
        );
        let mut failed = Vec::new();
        for (name, path) in [("Qwen3-0.6B", qwen3_06b()), ("Ternary-Bonsai-1.7B", bonsai)] {
            let Some(path) = path else {
                eprintln!("skip: {name} is not in the HF cache");
                continue;
            };
            if let Err(why) = fill(name, &path) {
                failed.push(why);
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }
}
