//! The post-KV reserve against a deep prefill: a context the fit accepted must fill to its full
//! length without the VRAM budget guard refusing, which is what `memory.post_kv_reserve_mib` pays
//! for (activations, the pool's block granularity, the driver's own growth and the budget's drop).
//! The device is the one the test environment names (`INFR_DEV`), and the reserve is the one the
//! environment resolves (`INFR_TUNE=memory.post_kv_reserve_mib=N`). Ignored by default like every
//! other model-gated GPU test, and skipped without a GPU or without its model in the HF cache.
//!
//! The spill path has its own fill below: an explicit context f16 cannot hold in VRAM runs to its
//! length with part of its cache in host memory, under the default configuration.

#[cfg(test)]
mod tests {
    use super::super::vram_limit_tests::harness::{
        in_use, limited_cfg, limited_cfg_with, qwen3_06b, reader,
    };
    use infr_core::backend::Backend;
    use infr_core::DType;

    use crate::seam::model::{open_backend, DenseVulkanSession, SeamModel};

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
    /// the context, not guaranteed: the pre-load fit and the load's re-clamp can disagree, and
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
            limited_cfg_with(u64::MAX, None, |c| {
                c.kv.overflow = false;
                // The user's own q8_0 cache: half the bytes a token, so the fitted window is the
                // deepest the card serves, where the reserve is at its boundary. The cache is no
                // longer lowered to q8_0 on its own, and an f16 cache fits half the depth.
                c.kv.type_k = Some(DType::Q8_0);
                c.kv.type_k_specified = true;
                c.kv.type_v = Some(DType::Q8_0);
                c.kv.type_v_specified = true;
            }),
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
    /// host would bypass it. It runs the user's q8_0 cache for the depth (see [`fill`]).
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
        let qwen3 = qwen3_06b();
        if qwen3.is_none() {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
        }
        if qwen3.is_none() && bonsai.is_none() {
            infr_testkit::note_skip(&format_args!(
                "NOT RUN {}: neither of its models is cached",
                infr_testkit::test_name()
            ));
        }
        let mut failed = Vec::new();
        for (name, path) in [("Qwen3-0.6B", qwen3), ("Ternary-Bonsai-1.7B", bonsai)] {
            let Some(path) = path else {
                continue;
            };
            if let Err(why) = fill(name, &path) {
                failed.push(why);
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// The spill path's deep fill, at the default `kv.overflow`: an explicit context f16 cannot
    /// hold in VRAM beside the weights runs to its length with no error, part of its cache in host
    /// memory and the rest within the room the weights left, in f16 (never a quantized cache).
    /// The window is chosen past the f16 fit, so the placement must split the cache. Goes
    /// red when the spill leaves the cache whole in VRAM (host bytes read zero), when a deep
    /// prefill over the spilled cache fails, or when the precision was lowered to fit. Skipped on
    /// unified memory, and on a driver without `VK_EXT_memory_budget`, where the spill stays off.
    #[test]
    #[ignore = "requires a Vulkan GPU: INFR_DEV names the device; Qwen3-0.6B in the HF cache"]
    fn a_spilled_ctx_fills_to_its_length_with_part_of_the_kv_on_host() {
        let Some(reader) = reader() else {
            return;
        };
        if reader.capabilities().unified_memory {
            eprintln!(
                "skip: unified memory \u{2014} a spill frees nothing there, so it never arms"
            );
            return;
        }
        let Some(path) = qwen3_06b() else {
            eprintln!("skip: Qwen3-0.6B is not in the HF cache");
            return;
        };
        // The default configuration: nothing sets `kv.overflow`.
        let probe =
            SeamModel::load_with(&path, None, limited_cfg(u64::MAX, None)).expect("model load");
        let fit = {
            let vk = open_backend(None, probe.ecfg.clone()).expect("backend");
            if !infr_core::backend::DeviceMemory::kv_spill_armed(&vk) {
                // Only a driver with no live budget keeps the spill off on a discrete device;
                // anywhere else an unarmed spill is the default failing, not a reason to skip.
                assert!(
                    !vk.vram().live,
                    "the KV spill is not armed at the default configuration on a discrete device \
                     with a live budget"
                );
                eprintln!("skip: no live memory budget on this driver, so the KV spill is off");
                return;
            }
            let _scope = crate::seam::enter_backend_scope(&vk);
            probe.kv_fit_ctx(&vk).expect("an attention model")
        };
        let want = (fit + fit / 2) / CTX_STEP * CTX_STEP;
        let trained = probe.cfg.n_ctx_train;
        if want <= fit || want > trained {
            eprintln!("skip: f16 fits {fit}, so {want} is not a window past it within {trained}");
            return;
        }
        drop(probe);
        // The window is the user's (`--ctx`), as the load's re-clamp reads it: an explicit one is
        // kept as asked, not clamped to the fit.
        let model = SeamModel::load_with(&path, None, limited_cfg(u64::MAX, Some(want)))
            .expect("model load");
        in_use();
        let mut sess = model
            .vulkan_session(want)
            .unwrap_or_else(|e| panic!("ctx {want} (f16 fits {fit}) was refused: {e:#}"));
        let prompt = model.bench_prompt(want - TAIL);
        eprintln!(
            "f16 fits {fit}; filling {} tokens of ctx {want}",
            prompt.len()
        );
        let ids = model
            .generate_vulkan_session_ids(&mut sess, &prompt, DECODE_TOKENS, |_| {})
            .unwrap_or_else(|e| panic!("the spilled ctx {want} failed its fill: {e:#}"));
        let counts = sess.be.kv_spill_counts();
        let kv = sess
            .pool
            .slots
            .iter()
            .flatten()
            .next()
            .expect("the run opened a slot");
        eprintln!(
            "served {} ({:?}/{:?}), {} rows cached, decoded {}; {counts:?}, room after the \
             weights {:?}",
            kv.max_ctx,
            kv.k_fmt,
            kv.v_fmt,
            kv.cached_len(),
            ids.len(),
            kv.room_after_weights
        );
        assert_eq!(kv.max_ctx, want, "an explicit context is served as asked");
        assert_eq!(
            (kv.k_fmt, kv.v_fmt),
            (DType::F16, DType::F16),
            "the precision is never lowered to fit"
        );
        assert!(
            counts.host_bytes > 0,
            "part of the cache is on the host: {counts:?}"
        );
        // Bounded by the room the placement allocated from: the guard's, read after the backend
        // gave back what it holds, plus what it still reports reclaimable.
        if let Some(room) = kv
            .room_after_weights
            .map(|room| room + kv.reclaimable_after_weights.unwrap_or(0))
        {
            assert!(
                counts.vram_bytes <= room,
                "the device part of the cache {} is within the room the weights left {room}",
                counts.vram_bytes
            );
        }
        assert!(
            !ids.is_empty() && kv.cached_len() >= prompt.len(),
            "the fill ran to its length: {} rows cached for {} prompt tokens",
            kv.cached_len(),
            prompt.len()
        );
    }
}
