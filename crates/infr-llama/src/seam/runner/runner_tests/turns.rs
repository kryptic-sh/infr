//! What a slot reuses across turns.
use super::harness::{gemma3_gguf, lfm3_gguf, open_synthetic, qwen35_gguf, Q35_FIRST, Q35_VOCAB};
use super::{Config, EngineConfig, Gguf, SeamKv};
use crate::seam::TokenEmbd;

/// The last prompt token's logits for `prompt`, run on `state` (`None` = a fresh slot).
fn q35_logits(
    g: &Gguf,
    cfg: &Config,
    embd: &std::sync::OnceLock<Vec<f32>>,
    prompt: &[u32],
    state: &mut Option<SeamKv>,
) -> Vec<f32> {
    let ec = EngineConfig::default();
    let be = infr_cpu::CpuBackend::new();
    let mut logits = Vec::new();
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        g,
        cfg,
        &ec,
        TokenEmbd::new(embd, g, cfg),
        None,
        prompt,
        1,
        |_| {},
        state,
        32,
        super::ForwardJob {
            logits_out: Some(&mut logits),
            ..Default::default()
        },
    )
    .expect("qwen35 synthetic generation");
    logits
}

/// After `SeamKv::reset`, the next prompt must run from a zeroed DeltaNet state: its logits
/// equal a fresh slot's, not those of a state still carrying the first prompt.
#[test]
fn qwen35_reset_slot_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("qwen35-reset", &qwen35_gguf(false));
    assert!(cfg.qwen35 && !cfg.is_qwen35_attn_layer(0));
    let embd = std::sync::OnceLock::new();

    let (first, second) = ([3u32, 1, 4, 1, 5, 9, 2, 6], [7u32, 2, 8, 1, 8, 2]);
    let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);

    let mut slot = None;
    q35_logits(&g, &cfg, &embd, &first, &mut slot);
    slot.as_mut().expect("slot initialized").reset();
    let after_reset = q35_logits(&g, &cfg, &embd, &second, &mut slot);

    // NaN-propagating: `f32::max` drops a NaN operand, and the reset check below is `== 0.0`.
    let diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, infr_testkit::nan_max)
    };
    assert_eq!(fresh.len(), Q35_VOCAB);
    // What `second` reads off a state that skipped the zeroing: the first call fed all of
    // `first` (its one sampled token is never fed), and this model has no positions, so that
    // is the recurrence of `first ++ second` from zero. It must differ from `fresh`, or the
    // equality below could not catch a reused state.
    let dirty = q35_logits(
        &g,
        &cfg,
        &embd,
        &[&first[..], &second[..]].concat(),
        &mut None,
    );
    assert!(
        diff(&dirty, &fresh) > 1e-2,
        "a carried-over state moves the logits by only {}: the fixture cannot tell states apart",
        diff(&dirty, &fresh)
    );
    assert!(
        diff(&fresh, &after_reset) == 0.0,
        "logits after reset differ from a fresh slot by {}: the DeltaNet state was reused",
        diff(&fresh, &after_reset)
    );
}

/// A turn that does not extend the slot's tokens must start the short convolution from a
/// zeroed history: its logits equal a fresh slot's exactly. Its first token differs from the
/// previous turn's, so no prefix is reused and both runs prefill the same chunk from position 0.
#[test]
fn lfm3_divergent_turn_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("lfm3-diverge", &lfm3_gguf());
    assert!(cfg.lfm3 && cfg.is_shortconv_layer(0) && cfg.is_swa_layer(1));
    let embd = std::sync::OnceLock::new();
    let (first, second) = ([3u32, 1, 4, 1, 5, 9, 2, 6], [7u32, 2, 8, 1, 8, 2]);
    let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);
    let mut slot = None;
    q35_logits(&g, &cfg, &embd, &first, &mut slot);
    let after = q35_logits(&g, &cfg, &embd, &second, &mut slot);
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "a divergent turn reused the short convolution's history"
    );
}

/// A turn that extends the slot's tokens continues from its history and KV rows, prefilling
/// only the new tokens, and lands on a fresh full prefill's logits. Past the four-token window,
/// so the window layer reads reused rows. Not bit-exact: the two runs batch the rows
/// differently.
#[test]
fn lfm3_extending_turn_matches_a_fresh_prefill() {
    let (g, cfg) = open_synthetic("lfm3-extend", &lfm3_gguf());
    let embd = std::sync::OnceLock::new();
    let first = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let second = [&first[..], &[5, 3, 5, 8]].concat();
    let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);
    let mut slot = None;
    q35_logits(&g, &cfg, &embd, &first, &mut slot);
    let extended = q35_logits(&g, &cfg, &embd, &second, &mut slot);
    let err = fresh
        .iter()
        .zip(&extended)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    assert!(
        err < 1e-4,
        "an extending turn misses a fresh prefill by {err}"
    );
}

/// A prefill cancelled between two chunks has advanced qwen35's recurrent state past the
/// prefix `cached` keeps, so the next call must not reuse that state: its logits equal a
/// fresh slot's.
#[test]
fn qwen35_aborted_prefill_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("qwen35-abort", &qwen35_gguf(false));
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    ec.device.ubatch = Some(2);
    let be = infr_cpu::CpuBackend::new();
    let run =
        |prompt: &[u32], state: &mut Option<SeamKv>, req: Option<&crate::sampling::RequestCtx>| {
            let mut logits = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                32,
                super::ForwardJob {
                    logits_out: Some(&mut logits),
                    req,
                    ..Default::default()
                },
            )
            .map(|_| logits)
        };
    let first = Q35_FIRST;
    // Extends `first`, so its prefill starts at `first.len()`; cancelled after one chunk.
    let cut = [&first[..], &[7, 2, 8, 1, 8, 2]].concat();
    let then = [&first[..], &[5, 5, 3]].concat();

    let fresh = run(&then, &mut None, None).expect("fresh slot");
    let mut slot = None;
    run(&first, &mut slot, None).expect("first turn");
    let req = crate::sampling::RequestCtx::new(Default::default()).abort_at_poll(1);
    let err = run(&cut, &mut slot, Some(&req)).expect_err("the prefill was not cancelled");
    assert!(
        err.to_string().contains("cancelled during prompt prefill"),
        "{err}"
    );
    let after = run(&then, &mut slot, None).expect("turn after the cancel");
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "the next call reused a recurrent state the cancelled prefill had advanced"
    );
}

/// The SWA ring keeps a position's row only until a position one ring length later is
/// written. A turn that rewinds and ends shorter than an earlier one leaves that earlier
/// turn's rows in the ring, so a later rewind judged against `cached.len()` would attend
/// rows that now hold other positions: its logits must still equal a fresh slot's.
#[test]
fn ring_rewind_after_a_shorter_turn_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("gemma3-ring", &gemma3_gguf());
    assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    // A ring of round64(window + ubatch) = 64 rows on the window layer.
    ec.device.ubatch = Some(8);
    const CTX: usize = 256;
    let be = infr_cpu::CpuBackend::new();
    let logits = |prompt: &[u32], state: &mut Option<SeamKv>| {
        let mut out = Vec::new();
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            1,
            |_| {},
            state,
            CTX,
            super::ForwardJob {
                logits_out: Some(&mut out),
                ..Default::default()
            },
        )
        .expect("gemma3 synthetic generation");
        out
    };
    let ids = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
            .collect()
    };

    // A writes positions 0..100, so rows 0..36 of the ring now hold positions 64..100.
    let a = ids(100, 3);
    // B rewinds to 50 (whose window rows A left intact) and ends at 60, shorter than A.
    let b = [&a[..50], &ids(10, 5)[..]].concat();
    // C is 42 tokens that all match B, so it rewinds to 41 (the last prompt token is always
    // re-fed), and that token's window reaches back to positions 34..36, whose rows A
    // recycled. (One layer, so only that token's own window matters.)
    let c = [&a[..40], &ids(2, 11)[..]].concat();

    let fresh = logits(&c, &mut None);
    let mut slot = None;
    logits(&a, &mut slot);
    assert!(slot.as_ref().expect("slot initialized").kv_ring);
    logits(&b, &mut slot);
    let after = logits(&c, &mut slot);
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "the rewind read ring rows an earlier, longer turn had recycled"
    );
}

/// A session's placement may pin a shorter prefill chunk, and its SWA rings are sized with
/// that height. The conversation-slot pickers fork and seed BEFORE entering the session's
/// placement scope, so both must take the height from the slot rather than from
/// `ubatch_rows`, which answers with the process fallback out there: the fork must have the
/// source's geometry, a wrapped source must not seed, and the fork must then score like a
/// fresh slot.
#[test]
fn fork_and_seed_outside_the_placement_scope_keep_the_ring_height() {
    let (g, cfg) = open_synthetic("gemma3-ring-pinned", &gemma3_gguf());
    assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
    let embd = std::sync::OnceLock::new();
    // No user-pinned chunk: the height comes from the placement pins.
    let ec = EngineConfig::default();
    const PINNED: usize = 16;
    // Long enough that the fallback height's ring is a different size from the pinned one's.
    const CTX: usize = 4096;
    assert_ne!(
        crate::seam::ubatch_rows(&ec),
        PINNED,
        "the fallback height must differ from the pinned one, or this test checks nothing"
    );
    let pins = std::sync::Arc::new(crate::seam::PlacementPins::default());
    {
        let _scope = crate::seam::PlacementScope::enter(pins.clone());
        crate::seam::pin_ubatch(PINNED);
    }
    let be = infr_cpu::CpuBackend::new();
    let logits = |prompt: &[u32], state: &mut Option<SeamKv>| {
        let _scope = crate::seam::PlacementScope::enter(pins.clone());
        let mut out = Vec::new();
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            prompt,
            1,
            |_| {},
            state,
            CTX,
            super::ForwardJob {
                logits_out: Some(&mut out),
                ..Default::default()
            },
        )
        .expect("gemma3 synthetic generation");
        out
    };
    let ids = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
            .collect()
    };

    // More positions than the pinned height's ring holds, so the source wraps.
    let a = ids(100, 3);
    let mut src = None;
    logits(&a, &mut src);
    let src = src.expect("slot initialized");
    let ring_rows = crate::seam::kv_rows_at(
        &cfg,
        0,
        CTX,
        true,
        PINNED,
        infr_core::backend::Backend::kv_row_align(&be),
    );
    assert!(
        src.kv_ring && src.written_end > ring_rows,
        "the source must wrap its ring"
    );

    let mut fork = src
        .fork(&be, &cfg)
        .expect("a fork must match its source's geometry");
    fork.seed_from(&be, &cfg, &src, a.len() - 1)
        .expect("seeding from a wrapped ring is skipped, not an error");
    assert!(
        fork.cached.is_empty(),
        "a ring that wrapped seeded {} positions",
        fork.cached.len()
    );

    let c = [&a[..40], &ids(2, 11)[..]].concat();
    let fresh = logits(&c, &mut None);
    let mut fork = Some(fork);
    assert_eq!(logits(&c, &mut fork), fresh);
}

/// A prefill cancelled between two chunks has written ring rows for positions `cached` never
/// records. A later turn that rewinds into the recycled part of the ring must re-prefill: its
/// logits equal a fresh slot's.
#[test]
fn ring_after_an_aborted_prefill_matches_a_fresh_slot() {
    let (g, cfg) = open_synthetic("gemma3-ring-abort", &gemma3_gguf());
    assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
    let embd = std::sync::OnceLock::new();
    let mut ec = EngineConfig::default();
    // A ring of round64(window + ubatch) = 64 rows on the window layer.
    ec.device.ubatch = Some(8);
    const CTX: usize = 256;
    let be = infr_cpu::CpuBackend::new();
    let run =
        |prompt: &[u32], state: &mut Option<SeamKv>, req: Option<&crate::sampling::RequestCtx>| {
            let mut out = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                CTX,
                super::ForwardJob {
                    logits_out: Some(&mut out),
                    req,
                    ..Default::default()
                },
            )
            .map(|_| out)
        };
    let ids = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
            .collect()
    };

    let a = ids(20, 3);
    // Extends A: its prefill runs from 20 in chunks of 8. Cancelled after nine of them, it
    // has written positions up to 92, so rows 0..28 of the ring hold positions 64..92 while
    // `cached` still ends at 20.
    let b = [&a[..], &ids(80, 5)[..]].concat();
    // Also extends A, so it would reuse `cached` from 20 on, attending positions 12..20 —
    // rows the cancelled prefill recycled.
    let c = [&a[..], &ids(5, 11)[..]].concat();

    let fresh = run(&c, &mut None, None).expect("fresh slot");
    let mut slot = None;
    run(&a, &mut slot, None).expect("first turn");
    let req = crate::sampling::RequestCtx::new(Default::default()).abort_at_poll(9);
    let err = run(&b, &mut slot, Some(&req)).expect_err("the prefill was not cancelled");
    assert!(
        err.to_string().contains("cancelled during prompt prefill"),
        "{err}"
    );
    assert_eq!(slot.as_ref().expect("slot").written_end, 92);
    let after = run(&c, &mut slot, None).expect("turn after the cancel");
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "the turn after a cancelled prefill read ring rows that prefill had recycled"
    );
}
