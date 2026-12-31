//! The recurrent state's snapshot at the prefill boundary, around chains that stop early.
#[cfg(vulkan_backend)]
use super::decode::ChainProbe;
#[cfg(vulkan_backend)]
use super::harness::{
    Hooked, LFM3_RING_CTX, Q35_FIRST, Q35_VOCAB, Q35Run, VkHooks, lfm3_gguf, qwen35_gguf,
    with_vulkan_run,
};
#[cfg(vulkan_backend)]
use super::{Config, EngineConfig, SeamKv};
#[cfg(vulkan_backend)]
use infr_core::backend::Backend as _;
#[cfg(vulkan_backend)]
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf};

/// Build the Vulkan fixture for the qwen35 chain tests and hand `body` the device and a runner
/// ([`with_chain_vulkan`] on the synthetic qwen35 with its attention layer).
#[cfg(vulkan_backend)]
fn with_q35_vulkan(body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>)) {
    with_chain_vulkan(
        "qwen35-chain",
        &qwen35_gguf(true),
        EngineConfig::default(),
        32,
        |cfg| assert!(cfg.is_qwen35_attn_layer(1)),
        body,
    );
}

/// Open `model` on Vulkan with `ec` and a `ctx`-token slot, check its config with `check`, and
/// hand `body` the device and a runner — or skip without a device, or on one whose decode
/// chain is a single step (an integrated GPU caps it so), where no chain runs and the decode
/// loop takes no prefill-boundary snapshot, so the snapshot tests' mechanism cannot be
/// reached. The skip names the reason on the harness's own stderr, so it shows without
/// `--nocapture`.
#[cfg(vulkan_backend)]
fn with_chain_vulkan(
    tag: &str,
    model: &SyntheticModel,
    ec: EngineConfig,
    ctx: usize,
    check: impl FnOnce(&Config),
    body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>),
) {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let name = infr_core::backend::Backend::capabilities(&vk).name;
    let chain = infr_core::backend::Backend::max_decode_chain(&vk);
    if chain < 2 {
        infr_testkit::note_skip(&format_args!(
            "{name} runs a decode chain of {chain}, so no chain or prefill-boundary snapshot \
             happens and the snapshot tests cannot exercise it"
        ));
        return;
    }
    with_vulkan_run(&vk, tag, model, ec, ctx, check, body);
}

/// The logits for `then` on a fresh slot that first prefilled `first` minus its last token
/// (`max_new = 0`): the same split a turn resuming from `first`'s prefill boundary takes —
/// those rows, then the rest of `then` — so the two agree bit for bit.
#[cfg(vulkan_backend)]
fn q35_boundary_reference(
    vk: &infr_vulkan::VulkanBackend,
    run: &Q35Run<'_>,
    first: &[u32],
    then: &[u32],
) -> Vec<f32> {
    let mut slot = None;
    run(vk, first, 0, &mut slot, None, None);
    let mut logits = Vec::new();
    run(vk, then, 1, &mut slot, None, Some(&mut logits));
    logits
}

/// An empty slot whose cache has decoded before. On a new cache the first step runs alone, which
/// measures the pace a chain is cut to, so a reply stopped at its first token would never chain.
#[cfg(vulkan_backend)]
fn paced_slot(vk: &infr_vulkan::VulkanBackend, run: &Q35Run<'_>) -> Option<SeamKv> {
    let mut slot = None;
    run(vk, &[5, 9], 2, &mut slot, None, None);
    slot.as_mut().expect("slot initialized").reset();
    slot
}

/// A chained decode runs every step of its chain on the device, so a stop partway through
/// leaves qwen35's recurrent state past the tokens `cached` records. A next prompt that
/// extends `cached` must not reuse that state, and must not pay for it with a prefill from
/// zero either: it resumes from the snapshot the decode loop took at the first turn's prefill
/// boundary, and its logits equal a slot that ran the same rows without the overrun.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_chain_stopped_early_is_not_reused_vulkan() {
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let second = [&first[..], &[7, 2]].concat();
        let reference = q35_boundary_reference(vk, run, &first, &second);

        // Stop after the first kept token of a chain several steps long.
        let mut slot = paced_slot(vk, run);
        let req = crate::sampling::RequestCtx::new(Default::default());
        run(vk, &first, 6, &mut slot, Some(&req), None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.cached, first, "only the prompt was fed");
        assert!(
            kv.written_end > kv.cached.len(),
            "the chain did not run past the stop (written to {}), so this test checks nothing",
            kv.written_end
        );

        let mut after = Vec::new();
        let (_, stats) = run(vk, &second, 1, &mut slot, None, Some(&mut after));
        // The first turn's prefill boundary: every prompt token but the last, which the
        // decode loop feeds.
        assert_eq!(
            stats.n_cached,
            first.len() - 1,
            "the next turn did not resume from the prefill-boundary snapshot"
        );
        assert_eq!(reference.len(), Q35_VOCAB);
        assert_eq!(
            after, reference,
            "the next turn reused a recurrent state the chain had advanced past the stop"
        );
    });
}

/// A chain the backend cut short leaves the slot's state past `cached` by the steps that ran, not
/// by those asked for: more would make the next turn refuse a state it could reuse.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_chain_cut_short_marks_only_the_steps_it_ran_vulkan() {
    const RAN: usize = 3;
    with_q35_vulkan(|vk, run| {
        let mut slot = paced_slot(vk, run);
        let req = crate::sampling::RequestCtx::new(Default::default());
        // The request ends at the first token of a chain of 8, cut to `RAN`.
        run(
            &ChainProbe::new(vk, 8, RAN),
            &Q35_FIRST,
            9,
            &mut slot,
            Some(&req),
            None,
        );
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.cached, Q35_FIRST, "only the prompt was fed");
        assert_eq!(
            kv.written_end,
            Q35_FIRST.len() - 1 + RAN,
            "the decode started at the prompt's last token and ran {RAN} steps"
        );
    });
}

/// The synthetic qwen35 (with its attention layer, so it chains) loaded as a `SeamModel`, with
/// `eos` as its end token and a vocabulary its tokenizer can be built from. Without one it ignores
/// end tokens: the tokenizer refuses an id outside the vocabulary.
#[cfg(vulkan_backend)]
fn q35_seam_model(eos: Option<u32>) -> (TempGguf, crate::SeamModel) {
    let mut m = qwen35_gguf(true);
    const EOS: &str = "tokenizer.ggml.eos_token_id";
    assert!(
        m.meta.iter().any(|(k, _)| k == EOS),
        "the synthetic qwen35 names no end token to replace"
    );
    m.meta.retain(|(k, _)| k != EOS);
    m.meta.extend([
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr((0..Q35_VOCAB).map(|i| format!("t{i}")).collect()),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        (EOS.to_string(), Meta::U32(eos.unwrap_or(0))),
    ]);
    let tmp = TempGguf::write(&format!("q35-seam-eos{eos:?}"), &m);
    let mut ec = EngineConfig::default();
    ec.sampling.ignore_eos = eos.is_none();
    let model = crate::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ec))
        .expect("synthetic qwen35 load");
    (tmp, model)
}

/// The resume `greedy_tail_vulkan` takes is exactly the chained one: a recurrent model, a
/// generation that chained and ended on an end token, and a step that reused every prompt
/// token but the last. Without a chain the decode never runs past its stop, so the same
/// resume after a per-token generation stays an error, and so does any other reuse.
#[test]
fn only_a_chained_recurrent_stop_resumes_at_the_boundary() {
    use crate::GenStats;
    let (plen, seq) = (8, 12);
    let stats = |n_chained, natural_stop| GenStats {
        n_chained,
        natural_stop,
        ..Default::default()
    };
    let step = |n_cached, n_prompt| GenStats {
        n_cached,
        n_prompt,
        ..Default::default()
    };
    let resume = step(plen - 1, seq - (plen - 1));
    let ok = |recurrent, g: &GenStats, s: &GenStats| {
        crate::seam::resumed_at_boundary(recurrent, g, s, plen, seq)
    };
    assert!(ok(true, &stats(3, true), &resume));
    assert!(!ok(true, &stats(0, true), &resume), "no chain ran");
    assert!(!ok(false, &stats(3, true), &resume), "no recurrent state");
    assert!(!ok(true, &stats(3, false), &resume), "no end token");
    assert!(
        !ok(true, &stats(3, true), &step(seq - 1, 1)),
        "the plain reuse"
    );
    assert!(
        !ok(true, &stats(3, true), &step(plen - 2, seq - (plen - 2))),
        "another reuse"
    );
}

/// A chained greedy generation of a recurrent model that ends on an end token ran its chain
/// past it on the device, so the step after it resumes from the prefill-boundary snapshot.
/// `greedy_tail_vulkan` takes exactly that resume and says so, rather than refuse it as a
/// re-prefill, which failed the tolerance gate's greedy check on every device that chains.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_chained_generation_ended_by_an_end_token_resumes_at_the_boundary_vulkan() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let chain = infr_core::backend::Backend::max_decode_chain(&vk);
    drop(vk);
    if chain < 2 {
        infr_testkit::note_skip(&format_args!(
            "a decode chain of {chain} runs no chain past an end token"
        ));
        return;
    }
    const N: usize = 12;
    // No end token: the generation runs its whole length.
    let (_free_file, free) = q35_seam_model(None);
    let full = free
        .greedy_tail_vulkan(|_| {}, &Q35_FIRST, N)
        .expect("the generation without an end token");
    assert!(
        !full.natural_stop && full.chained > 0 && !full.resumed_at_boundary,
        "the run without an end token chained {} tokens and stopped itself: {}",
        full.chained,
        full.natural_stop
    );
    // Make the first token sampled after the first step, and not before it, the end token.
    let k = (1..full.ids.len())
        .find(|&k| !full.ids[..k].contains(&full.ids[k]))
        .expect("a token first sampled after the first step");
    let (_stop_file, stopping) = q35_seam_model(Some(full.ids[k]));
    let t = stopping
        .greedy_tail_vulkan(|_| {}, &Q35_FIRST, N)
        .expect("the step after a generation that ended on an end token");
    assert!(
        t.natural_stop,
        "the generation did not stop on its end token"
    );
    assert_eq!(t.ids, full.ids[..=k], "the generation stopped elsewhere");
    assert!(
        t.resumed_at_boundary,
        "the step after the stop did not resume from the prefill boundary, so this test \
         checks nothing"
    );
}

/// The greedy check's generation, one step longer than its chains, ends on a single replay after
/// the last of them: no chain is declined at its start, which would move that step to the front.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_greedy_tail_ends_on_a_single_step_after_its_chains_vulkan() {
    if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()).is_none() {
        return;
    }
    let asked = EngineConfig::default().spec.decode_chain;
    // No end token: the generation runs its whole length.
    let (_file, model) = q35_seam_model(None);
    let t = model
        .greedy_tail_vulkan(|_| {}, &Q35_FIRST, 2 * asked + 1)
        .expect("the generation");
    // The run's own bound, not a fresh backend's: a cap can arm on the generation's forwards, and
    // the pace of its KV cache can cut a chain to fewer steps. Where the pace allows no two steps
    // the chain is declined, which leaves this bound alone and fails below.
    if let Some(allowed) = t.chain_allowed.filter(|&allowed| allowed < asked) {
        infr_testkit::note_skip(&format!(
            "the run allowed a decode chain of {allowed}, under the {asked} asked"
        ));
        return;
    }
    assert_eq!(
        (t.chained, t.chain_declined, t.recordings),
        (2 * asked, 0, 1),
        "chained tokens, declined chains, recordings"
    );
}

/// A turn that ended cleanly and is then sent again unchanged cannot reuse its state (that
/// would sample from the state after the whole prompt and the reply), but it can resume from
/// the snapshot at the prefill boundary instead of re-prefilling from zero.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_identical_resend_resumes_from_the_boundary_vulkan() {
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let reference = q35_boundary_reference(vk, run, &first, &first);

        let mut slot = None;
        run(vk, &first, 2, &mut slot, None, None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");

        let mut again = Vec::new();
        let (_, stats) = run(vk, &first, 1, &mut slot, None, Some(&mut again));
        assert_eq!(
            stats.n_cached,
            first.len() - 1,
            "the resend did not resume from the prefill-boundary snapshot"
        );
        assert_eq!(again, reference);
    });
}

/// Vulkan hooks (run as [`Hooked`], which says what reaches the device) refusing every
/// `KvCache` allocation once `refuse` is set — the VRAM guard turning down the snapshot's
/// second copy of the recurrent state. There is no knob that makes the real guard refuse a
/// chosen allocation.
///
/// It also fails the `fail_copy_at`-th `copy_buffer` (counted in `copies`, 0 = never), for a
/// device copy that dies partway through restoring a snapshot.
#[cfg(vulkan_backend)]
struct RefuseKv<'a> {
    vk: &'a infr_vulkan::VulkanBackend,
    refuse: std::sync::atomic::AtomicBool,
    refused: std::sync::atomic::AtomicUsize,
    fail_copy_at: std::sync::atomic::AtomicUsize,
    copies: std::sync::atomic::AtomicUsize,
}

#[cfg(vulkan_backend)]
impl VkHooks for RefuseKv<'_> {
    fn vk(&self) -> &infr_vulkan::VulkanBackend {
        self.vk
    }
    fn alloc(
        &self,
        bytes: usize,
        usage: infr_core::backend::BufferUsage,
    ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.refuse.load(Relaxed) && usage == infr_core::backend::BufferUsage::KvCache {
            self.refused.fetch_add(1, Relaxed);
            return Err(infr_core::error::Error::Backend(
                "test: VRAM budget exceeded".into(),
            ));
        }
        self.vk.alloc(bytes, usage)
    }
    fn copy_buffer(
        &self,
        src: &dyn infr_core::backend::Buffer,
        dst: &dyn infr_core::backend::Buffer,
        bytes: usize,
    ) -> infr_core::error::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let n = self.copies.fetch_add(1, Relaxed) + 1;
        if n == self.fail_copy_at.load(Relaxed) {
            return Err(infr_core::error::Error::Backend(
                "test: device copy failed".into(),
            ));
        }
        self.vk.copy_buffer(src, dst, bytes)
    }
}

/// The prefill-boundary snapshot is best effort: when its allocation is refused the turn
/// still succeeds, the refusal is remembered rather than retried every turn, and a turn after
/// a stop mid-chain re-prefills from zero and is still correct.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_refused_snapshot_is_best_effort_vulkan() {
    use std::sync::atomic::Ordering::Relaxed;
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let second = [&first[..], &[7, 2]].concat();
        let mut fresh = Vec::new();
        run(vk, &second, 1, &mut None, None, Some(&mut fresh));

        let be = Hooked(RefuseKv {
            vk,
            refuse: false.into(),
            refused: 0.into(),
            fail_copy_at: 0.into(),
            copies: 0.into(),
        });
        // Allocate the slot's own state and cache first; refuse only what comes after.
        let mut slot = None;
        run(&be, &first, 1, &mut slot, None, None);
        be.refuse.store(true, Relaxed);
        let req = crate::sampling::RequestCtx::new(Default::default());
        run(
            &be,
            &[&first[..], &[5]].concat(),
            6,
            &mut slot,
            Some(&req),
            None,
        );
        assert_eq!(
            be.refused.load(Relaxed),
            1,
            "the snapshot was attempted once"
        );
        assert!(slot.as_ref().expect("slot").delta_snapshot_refused);

        let mut after = Vec::new();
        let (_, stats) = run(&be, &second, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached, 0,
            "no snapshot, so the state restarts from zero"
        );
        assert_eq!(after, fresh);

        run(&be, &first, 6, &mut slot, None, None);
        assert_eq!(
            be.refused.load(Relaxed),
            1,
            "a refused snapshot is not retried"
        );
    });
}

/// A resume whose snapshot copy fails partway leaves the live state half restored. The slot
/// must not go on claiming the old `cached`: a next prompt that extends it would take plain
/// reuse and decode on that state. Instead the next turn zeroes, and matches a fresh slot.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn qwen35_failed_resume_is_not_reused_vulkan() {
    use std::sync::atomic::Ordering::Relaxed;
    with_q35_vulkan(|vk, run| {
        let first = Q35_FIRST;
        let be = Hooked(RefuseKv {
            vk,
            refuse: false.into(),
            refused: 0.into(),
            fail_copy_at: 0.into(),
            copies: 0.into(),
        });
        let mut slot = None;
        run(&be, &first, 2, &mut slot, None, None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");
        let then = [&kv.cached[..], &[5]].concat();
        let mut fresh = Vec::new();
        run(vk, &then, 1, &mut None, None, Some(&mut fresh));

        // An identical resend resumes from the boundary snapshot; fail its SECOND copy, so
        // the first layer buffer is already restored when the error comes back.
        be.copies.store(0, Relaxed);
        be.fail_copy_at.store(2, Relaxed);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(&be, &first, 1, &mut slot, None, None)
        }));
        be.fail_copy_at.store(0, Relaxed);
        let msg = failed
            .expect_err("the resume did not fail")
            .downcast::<String>()
            .map_or_default(|m| *m);
        assert!(msg.contains("test: device copy failed"), "{msg}");

        let mut after = Vec::new();
        let (_, stats) = run(&be, &then, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached, 0,
            "the state after a failed resume was reused"
        );
        assert_eq!(after, fresh);
    });
}

#[cfg(vulkan_backend)]
const LFM3_RING_UBATCH: usize = 16;

/// [`with_chain_vulkan`] on the synthetic LFM3 with [`LFM3_RING_UBATCH`]-row chunks, EOS
/// ignored so a turn decodes all it is asked to; `body` also gets the config and the window
/// layer's ring rows. The embedding table is f16, a dtype the device-side gather reads: a
/// decode chain needs that gather, and the f32 table would leave the decode per token.
#[cfg(vulkan_backend)]
fn with_lfm3_ring_vulkan(
    body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>, &Config, usize),
) {
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(LFM3_RING_UBATCH);
    ec.sampling.ignore_eos = true;
    let checked = std::cell::Cell::new(None);
    let mut model = lfm3_gguf();
    let embd = model
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .expect("the embedding table");
    embd.fill = Fill::ExactF16(embd.values());
    with_chain_vulkan(
        "lfm3-ring-chain",
        &model,
        ec,
        LFM3_RING_CTX,
        |cfg| {
            assert!(cfg.is_shortconv_layer(0) && cfg.is_swa_layer(1));
            checked.set(Some(cfg.clone()));
        },
        |vk, run| {
            let cfg = checked.take().expect("the config was checked");
            let rows = crate::seam::kv_rows_at(
                &cfg,
                1,
                LFM3_RING_CTX,
                true,
                LFM3_RING_UBATCH,
                infr_core::backend::Backend::kv_row_align(vk),
            );
            assert!(
                rows < LFM3_RING_CTX,
                "the window ring must be shorter than the slot"
            );
            body(vk, run, &cfg, rows)
        },
    );
}

/// LFM3 resumes from the prefill-boundary snapshot with a window ring that has wrapped: the
/// short convolution's history comes back from the snapshot, the window layer reads ring rows
/// the stopped chain left intact, and the turn lands on a slot that ran the same rows without
/// the overrun.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn lfm3_chain_stopped_early_resumes_past_the_window_vulkan() {
    with_lfm3_ring_vulkan(|vk, run, _, ring_rows| {
        let first: Vec<u32> = (0..100u32)
            .map(|i| (i * 7 + 3) % Q35_VOCAB as u32)
            .collect();
        let second = [&first[..], &[7, 2]].concat();
        let reference = q35_boundary_reference(vk, run, &first, &second);

        let mut slot = paced_slot(vk, run);
        let req = crate::sampling::RequestCtx::new(Default::default());
        run(vk, &first, 6, &mut slot, Some(&req), None);
        let kv = slot.as_ref().expect("slot initialized");
        assert!(
            kv.kv_ring && kv.written_end > ring_rows,
            "the first turn must wrap the window ring (written to {}, {ring_rows} rows)",
            kv.written_end
        );
        assert!(
            kv.written_end > kv.cached.len(),
            "the chain did not run past the stop, so this test checks nothing"
        );

        let mut after = Vec::new();
        let (_, stats) = run(vk, &second, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached,
            first.len() - 1,
            "the next turn did not resume from the prefill-boundary snapshot"
        );
        assert_eq!(reference.len(), Q35_VOCAB);
        assert_eq!(
            after, reference,
            "resuming past the window diverged from a slot without the overrun"
        );
    });
}

/// A snapshot is not resumed from once a later turn has recycled the ring rows its next
/// token's window reads: a long reply wraps the ring past the snapshot point, and a prompt
/// that diverges inside that reply must prefill from zero, matching a fresh slot.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn lfm3_snapshot_behind_a_recycled_ring_is_not_resumed_vulkan() {
    with_lfm3_ring_vulkan(|vk, run, cfg, ring_rows| {
        let first: Vec<u32> = (0..100u32)
            .map(|i| (i * 7 + 3) % Q35_VOCAB as u32)
            .collect();
        let mut slot = None;
        run(vk, &first, 70, &mut slot, None, None);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");
        assert_eq!(
            crate::seam::weights::delta_snapshot_len(&kv.mtp_delta_ckpt),
            Some(first.len() - 1),
            "no prefill-boundary snapshot was taken, so this test checks nothing"
        );
        // The snapshot sits at `first.len() - 1`; its next token's window reaches back
        // `swa_window` positions, which the reply has overwritten once it ran a ring past them.
        let resume = first.len() - 1;
        assert!(
            kv.written_end - ring_rows > resume - cfg.swa_window,
            "the reply (to {}) did not recycle the snapshot's window rows ({ring_rows} rows)",
            kv.written_end
        );
        let then = [&first[..], &[5]].concat();
        assert_ne!(
            kv.cached.get(first.len()),
            Some(&5),
            "`then` must diverge from the reply"
        );
        let mut fresh = Vec::new();
        run(vk, &then, 1, &mut None, None, Some(&mut fresh));

        let mut after = Vec::new();
        let (_, stats) = run(vk, &then, 1, &mut slot, None, Some(&mut after));
        assert_eq!(
            stats.n_cached, 0,
            "resumed from a snapshot whose window rows the ring had recycled"
        );
        assert_eq!(after, fresh);
    });
}
