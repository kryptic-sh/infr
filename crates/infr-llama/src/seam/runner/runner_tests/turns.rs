//! What a slot reuses across turns.
use super::harness::{
    Q35_FIRST, Q35_VOCAB, gemma3_gguf, lfm3_gguf, llama_gguf, open_synthetic, qwen35_gguf,
};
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
    assert!(err.is::<infr_core::RequestCancelled>(), "{err}");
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

/// A ring-backed slot's prefill chunk height must stay bounded by the slot's recorded
/// `ring_ubatch` even when the live `ubatch_rows(ec)` grows (for instance, outside the
/// placement scope that sized the ring or under a larger `device.ubatch`), while non-ring slots,
/// non-SWA configs, and a `0` recorded height keep the live `ubatch_rows(ec)`.
#[test]
fn prefill_chunk_height_is_clamped_to_recorded_ring_ubatch() {
    let (g, cfg) = open_synthetic("gemma3-ring-clamp", &gemma3_gguf());
    assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
    let (_, non_swa_cfg) = open_synthetic("llama-non-swa", &llama_gguf("llama", None));
    assert!(!(0..non_swa_cfg.n_layer).any(|l| non_swa_cfg.is_swa_layer(l)));

    let mut live_ec = EngineConfig::default();
    live_ec.device.ubatch = Some(16);
    assert_eq!(
        super::effective_prefill_ubatch(&cfg, &live_ec, None, true, 4),
        4
    );
    assert_eq!(
        super::effective_prefill_ubatch(&cfg, &live_ec, None, true, 0),
        16
    );
    assert_eq!(
        super::effective_prefill_ubatch(&cfg, &live_ec, None, false, 4),
        16
    );
    assert_eq!(
        super::effective_prefill_ubatch(&non_swa_cfg, &live_ec, None, true, 4),
        16
    );

    let embd = std::sync::OnceLock::new();
    let be = infr_cpu::CpuBackend::new();
    const PINNED: usize = 4;
    const CTX: usize = 256;
    let pins = std::sync::Arc::new(crate::seam::PlacementPins::default());
    {
        let _scope = crate::seam::PlacementScope::enter(pins.clone());
        crate::seam::pin_ubatch(PINNED);
    }

    let mut init_ec = EngineConfig::default();
    init_ec.device.ubatch = None;
    let mut slot = None;
    {
        let _scope = crate::seam::PlacementScope::enter(pins);
        let init_prompt: Vec<u32> = (0..8).map(|i| (i * 3 + 1) % Q35_VOCAB as u32).collect();
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &init_ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &init_prompt,
            0,
            |_| {},
            &mut slot,
            CTX,
            super::ForwardJob::default(),
        )
        .expect("init ring slot");
    }
    let kv = slot.as_ref().expect("slot initialized");
    assert!(kv.kv_ring);
    assert_eq!(kv.ubatch, PINNED);

    // Run a divergent prompt on the warm slot under a larger live `ubatch_rows(ec)`:
    // 13 tokens => pf_end = 12, which must split into 4-row chunks [0, 4, 8] rather than [0].
    let next_prompt: Vec<u32> = (0..13).map(|i| (i * 5 + 2) % Q35_VOCAB as u32).collect();
    let mut tap = super::PrefillTap::default();
    assert!(crate::seam::ubatch_rows(&live_ec) > PINNED);
    super::generate_dense_backend(
        &be,
        &crate::seam::cpu_upload_bind(&be),
        &g,
        &cfg,
        &live_ec,
        TokenEmbd::new(&embd, &g, &cfg),
        None,
        &next_prompt,
        0,
        |_| {},
        &mut slot,
        CTX,
        super::ForwardJob {
            prefill_logits: Some(&mut tap),
            ..Default::default()
        },
    )
    .expect("warm ring prefill under larger ubatch");
    assert_eq!(tap.chunk_starts, vec![0, 4, 8]);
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
    assert!(err.is::<infr_core::RequestCancelled>(), "{err}");
    assert_eq!(slot.as_ref().expect("slot").written_end, 92);
    let after = run(&c, &mut slot, None).expect("turn after the cancel");
    assert_eq!(fresh.len(), Q35_VOCAB);
    assert_eq!(
        after, fresh,
        "the turn after a cancelled prefill read ring rows that prefill had recycled"
    );
}

/// `qwen4exp` with PLE must reuse both DeltaNet and PLE conv state when a prompt extends an
/// earlier turn, and zero-reset both on `SeamKv::reset()` or a divergent prompt (including after
/// growing the slot).
#[test]
fn qwen4exp_ple_session_continues_and_resets_conv_state() {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

    const ARCH: &str = crate::arch::QWEN4EXP;
    const NE: usize = 32;
    const VOCAB: usize = 32;
    const HC: usize = 4;
    const HC_LR: usize = 8;
    const N_HEAD: usize = 4;
    const N_KV: usize = 2;
    const HD: usize = 16;
    const D_STATE: usize = 8;
    const N_GROUP: usize = 2;
    const DT_RANK: usize = 4;
    const D_INNER: usize = 32;
    const CC: usize = D_INNER + 2 * N_GROUP * D_STATE;
    const N_EXP: usize = 4;
    const N_FF: usize = 16;
    let mk = |k: &str| format!("{ARCH}.{k}");

    let meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(4)),
        (mk("context_length"), Meta::U32(128)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (mk("rope.dimension_count"), Meta::U32(8)),
        (mk("rope.freq_base"), Meta::F32(1e7)),
        (
            mk("rope.dimension_sections"),
            Meta::U32Arr(vec![2, 1, 1, 0]),
        ),
        (mk("full_attention_interval"), Meta::U32(4)),
        (mk("ssm.conv_kernel"), Meta::U32(4)),
        (mk("ssm.state_size"), Meta::U32(D_STATE as u32)),
        (mk("ssm.inner_size"), Meta::U32(D_INNER as u32)),
        (mk("ssm.group_count"), Meta::U32(N_GROUP as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(DT_RANK as u32)),
        (mk("expert_count"), Meta::U32(N_EXP as u32)),
        (mk("expert_used_count"), Meta::U32(2)),
        (mk("expert_feed_forward_length"), Meta::U32(N_FF as u32)),
        (
            mk("expert_shared_feed_forward_length"),
            Meta::U32(N_FF as u32),
        ),
        (mk("hyper_connection.count"), Meta::U32(HC as u32)),
        (mk("hyper_connection.low_rank"), Meta::U32(HC_LR as u32)),
        (mk("attention.indexer.head_count"), Meta::U32(2)),
        (mk("attention.indexer.key_length"), Meta::U32(16)),
        (mk("attention.indexer.top_k"), Meta::U32(32)),
        (
            mk("attention.compress_ratios"),
            Meta::I32Arr(vec![0, 0, 0, 4]),
        ),
        (mk("ple.layers"), Meta::U32Arr(vec![1])),
        (mk("ple.ngram_size"), Meta::U32(3)),
        (mk("ple.heads_per_ngram"), Meta::U32(1)),
        (mk("ple.conv_kernel"), Meta::U32(4)),
        (mk("embedding_length_per_layer_input"), Meta::U32(16)),
        (mk("ple.eos_token_id"), Meta::U32(2)),
        (
            mk("ple.layer_multipliers"),
            Meta::U64Arr(vec![
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
            ]),
        ),
        (mk("ple.head_offsets"), Meta::U64Arr(vec![0, 11])),
        (mk("ple.head_vocab_sizes"), Meta::U64Arr(vec![11, 13])),
    ];
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
        TensorSpec::new("output_hc_norm.weight", vec![NE, HC], Fill::Gain),
        TensorSpec::new(
            "output_hc_down.weight",
            vec![HC * NE, HC_LR],
            Fill::Rand(0.2),
        ),
        TensorSpec::new("output_hc_up.weight", vec![HC_LR, HC * NE], Fill::Rand(0.2)),
        TensorSpec::new("per_layer_token_embd.weight", vec![16, 29], Fill::Rand(0.3)),
        TensorSpec::new(
            "per_layer_token_embd.scale",
            vec![1],
            Fill::Exact(vec![1.25]),
        ),
    ];
    for l in 0..4usize {
        let p = |n: &str| format!("blk.{l}.{n}");
        for side in ["hc_attn", "hc_ffn"] {
            tensors.push(TensorSpec::new(
                p(&format!("{side}_norm.weight")),
                vec![NE, HC],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_down.weight")),
                vec![HC * NE, HC_LR],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_up.weight")),
                vec![HC_LR, HC * NE],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p(&format!("{side}_inject.weight")),
                vec![HC * NE, HC],
                Fill::Rand(0.2),
            ));
        }
        if l == 3 {
            for (n, s, f) in [
                ("attn_q.weight", vec![NE, 2 * N_HEAD * HD], Fill::Rand(0.3)),
                ("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                ("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                (
                    "attn_output.weight",
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.25),
                ),
                ("attn_q_norm.weight", vec![HD], Fill::Gain),
                ("attn_k_norm.weight", vec![HD], Fill::Gain),
                ("indexer.q_proj.weight", vec![NE, 32], Fill::Rand(0.2)),
                ("indexer.k_proj.weight", vec![NE, 16], Fill::Rand(0.2)),
                ("indexer.q_norm.weight", vec![16], Fill::Gain),
                ("indexer.k_norm.weight", vec![16], Fill::Gain),
            ] {
                tensors.push(TensorSpec::new(p(n), s, f));
            }
        } else {
            for (n, s, f) in [
                ("attn_qkv.weight", vec![NE, CC], Fill::Rand(0.25)),
                ("attn_gate.weight", vec![NE, D_INNER], Fill::Rand(0.25)),
                ("ssm_conv1d.weight", vec![4, CC], Fill::Rand(0.2)),
                ("ssm_dt.bias", vec![DT_RANK], Fill::Rand(0.1)),
                ("ssm_a", vec![DT_RANK], Fill::Exact(vec![-1.0; DT_RANK])),
                ("ssm_beta.weight", vec![NE, DT_RANK], Fill::Rand(0.2)),
                ("ssm_alpha.weight", vec![NE, DT_RANK], Fill::Rand(0.2)),
                ("ssm_norm.weight", vec![D_STATE], Fill::Gain),
                ("ssm_out.weight", vec![D_INNER, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(n), s, f));
            }
        }
        if l == 1 {
            for (n, s, f) in [
                ("ple_key.weight", vec![NE, HC * NE], Fill::Rand(0.25)),
                ("ple_value.weight", vec![NE, NE], Fill::Rand(0.25)),
                ("ple_norm_key.weight", vec![NE, HC], Fill::Gain),
                ("ple_norm_query.weight", vec![NE, HC], Fill::Gain),
                ("ple_norm_conv.weight", vec![NE, HC], Fill::Gain),
                ("ple_conv1d.weight", vec![4, HC * NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(n), s, f));
            }
        }
        for (n, s, f) in [
            ("ffn_gate_inp.weight", vec![NE, N_EXP], Fill::Rand(0.3)),
            (
                "ffn_gate_exps.weight",
                vec![NE, N_FF, N_EXP],
                Fill::Rand(0.25),
            ),
            (
                "ffn_up_exps.weight",
                vec![NE, N_FF, N_EXP],
                Fill::Rand(0.25),
            ),
            (
                "ffn_down_exps.weight",
                vec![N_FF, NE, N_EXP],
                Fill::Rand(0.25),
            ),
            ("ffn_gate_inp_shexp.weight", vec![NE], Fill::Rand(0.3)),
            ("ffn_gate_shexp.weight", vec![NE, N_FF], Fill::Rand(0.25)),
            ("ffn_up_shexp.weight", vec![NE, N_FF], Fill::Rand(0.25)),
            ("ffn_down_shexp.weight", vec![N_FF, NE], Fill::Rand(0.25)),
        ] {
            tensors.push(TensorSpec::new(p(n), s, f));
        }
    }

    let (g, cfg) = open_synthetic("q4e-ple-turns", &SyntheticModel { meta, tensors });
    let embd = std::sync::OnceLock::new();
    let be = infr_cpu::CpuBackend::new();
    let ec = EngineConfig::default();
    let run = |prompt: &[u32], state: &mut Option<SeamKv>| -> Vec<f32> {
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
            64,
            super::ForwardJob {
                logits_out: Some(&mut out),
                ..Default::default()
            },
        )
        .expect("qwen4exp PLE turn");
        out
    };

    // Prompt crosses EOS (2) and exceeds conv history (K-1)*dil = 9.
    let p_prefix = [3u32, 11, 5, 2, 27, 8, 14, 2, 19, 7];
    let p_full = [3u32, 11, 5, 2, 27, 8, 14, 2, 19, 7, 25, 4, 16, 9, 30];
    let p_other = [29u32, 18, 6, 12, 24, 1, 15, 22, 10, 28, 13, 21];

    let fresh_full = run(&p_full, &mut None);

    // 1. Continuation across turns (prefix -> full) equals fresh single-shot.
    let mut slot = None;
    let _ = run(&p_prefix, &mut slot);
    let continued = run(&p_full, &mut slot);
    assert_eq!(continued, fresh_full, "PLE continuation drifted from fresh");

    // 2. Divergent prompt after `p_other` resets both DeltaNet and PLE conv states.
    let fresh_other = run(&p_other, &mut None);
    let after_diverge = run(&p_other, &mut slot);
    assert_eq!(
        after_diverge, fresh_other,
        "divergent prompt must reset PLE state"
    );

    // 3. Explicit `SeamKv::reset()` resets both DeltaNet and PLE conv states.
    slot.as_mut().expect("slot").reset();
    let after_reset = run(&p_full, &mut slot);
    assert_eq!(after_reset, fresh_full, "reset() must clear PLE conv state");

    // 4. `SeamKv::grow()` preserves PLE conv state across a continuation.
    let mut small = None;
    let _ = run(&p_prefix, &mut small);
    small
        .as_mut()
        .expect("slot")
        .grow(&be, &cfg, 128)
        .expect("grow");
    let after_grow = run(&p_full, &mut small);
    assert_eq!(
        after_grow, fresh_full,
        "grow() must preserve PLE conv state"
    );
}
