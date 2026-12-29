//! Synthetic GGUF integration tests for backend-generic speculative decoding (`SpecChat`,
//! `SpecTarget`, `SpecDrafter`, `ModelDrafter`, `generate_spec_core`) across CPU and Vulkan.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_spec_decode --locked
//! cargo test -p infr-llama --test synthetic_spec_decode --locked -- --ignored
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;

#[cfg(not(target_os = "macos"))]
use infr_llama::chat::DenseSeamChat;
use infr_llama::chat::{ChatModel, CpuDenseChat, SpecChat};
use infr_llama::sampling::{RequestCtx, RequestSampling};
use infr_llama::seam::model::{ModelDrafter, SpecDrafter};
use infr_llama::{EngineConfig, SeamModel};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use llama_fixture::token_text;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 32;
const NFF: usize = 96;
const VOCAB: usize = 64;
const ROPE_BASE: f32 = 1.0e4;
const PROMPT_TOKENS: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14];

fn synthetic_qwen3(n_layer: usize, scale: f32) -> SyntheticModel {
    synthetic_qwen3_with(n_layer, scale, scale)
}

fn synthetic_qwen3_with(n_layer: usize, embd_scale: f32, block_scale: f32) -> SyntheticModel {
    let k = |key: &str| format!("qwen3.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("qwen3".to_string()),
        ),
        u("block_count", n_layer),
        u("context_length", 256),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(ROPE_BASE)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr(
                (0..VOCAB as u32)
                    .map(|i| token_text(i).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(2)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    let mut tensors = vec![
        TensorSpec::new(
            "token_embd.weight",
            vec![NE, VOCAB],
            Fill::Rand(0.5 * embd_scale),
        ),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    let w = |l: usize, name: &str, shape: Vec<usize>, fill: Fill| {
        TensorSpec::new(format!("blk.{l}.{name}.weight"), shape, fill)
    };
    for l in 0..n_layer {
        tensors.extend([
            w(l, "attn_norm", vec![NE], Fill::Gain),
            w(l, "ffn_norm", vec![NE], Fill::Gain),
            w(l, "attn_q_norm", vec![HD], Fill::Gain),
            w(l, "attn_k_norm", vec![HD], Fill::Gain),
            w(
                l,
                "attn_q",
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.4 * block_scale),
            ),
            w(
                l,
                "attn_k",
                vec![NE, N_KV * HD],
                Fill::Rand(0.4 * block_scale),
            ),
            w(
                l,
                "attn_v",
                vec![NE, N_KV * HD],
                Fill::Rand(0.4 * block_scale),
            ),
            w(
                l,
                "attn_output",
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.2 * block_scale),
            ),
            w(l, "ffn_gate", vec![NE, NFF], Fill::Rand(0.2 * block_scale)),
            w(l, "ffn_up", vec![NE, NFF], Fill::Rand(0.2 * block_scale)),
            w(l, "ffn_down", vec![NFF, NE], Fill::Rand(0.2 * block_scale)),
        ]);
    }
    SyntheticModel { meta, tensors }
}

/// Build a repetitive prompt `[3, g0..g7, 3, g0, g1]` from the echo model's own greedy rollout so
/// suffix n-gram `[3, g0, g1]` matches the earlier segment and elicits accepted draft tokens.
fn repetitive_prompt_for(model_path: &std::path::Path, cfg: &Arc<EngineConfig>) -> Vec<u32> {
    let probe = SeamModel::load_with(model_path, None, cfg.clone()).unwrap();
    let mut chat = CpuDenseChat::new(probe);
    let mut out = String::new();
    chat.generate_ids(&[3], 8, None, &mut |p| out.push_str(p))
        .expect("generate_ids supported")
        .expect("probe greedy");
    let gen_ids: Vec<u32> = out.chars().map(|c| c as u32 - u32::from(b'!')).collect();
    let mut prompt = Vec::with_capacity(1 + gen_ids.len() + 3);
    prompt.push(3);
    prompt.extend_from_slice(&gen_ids);
    prompt.push(3);
    prompt.extend_from_slice(&gen_ids[..2]);
    prompt
}

fn greedy_cfg() -> Arc<EngineConfig> {
    let mut cfg = EngineConfig::default();
    cfg.sampling.temp = 0.0;
    cfg.sampling.ignore_eos = true;
    Arc::new(cfg)
}

fn stochastic_cfg(seed: u64) -> Arc<EngineConfig> {
    let mut cfg = EngineConfig::default();
    cfg.sampling.temp = 0.8;
    cfg.sampling.top_k = 16;
    cfg.sampling.top_p = 0.95;
    cfg.sampling.seed = Some(seed);
    cfg.sampling.ignore_eos = true;
    Arc::new(cfg)
}

#[test]
fn cpu_spec_chat_greedy_matches_target_only_greedy() {
    let target_file = TempGguf::write("spec_target_cpu", &synthetic_qwen3(2, 1.0));
    let draft_file = TempGguf::write("spec_draft_cpu", &synthetic_qwen3(1, 0.7));
    let cfg = greedy_cfg();

    // Target-only greedy baseline.
    let target_base = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let mut plain_chat = CpuDenseChat::new(target_base);
    let mut plain_out = String::new();
    let plain_stats = plain_chat
        .generate_ids(PROMPT_TOKENS, 24, None, &mut |p| plain_out.push_str(p))
        .expect("generate_ids supported")
        .expect("target-only greedy");

    // Distinct target + draft speculative decode.
    let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let draft = SeamModel::load_with(draft_file.path(), None, cfg.clone()).unwrap();
    let mut spec_chat = SpecChat::new_cpu(target, draft, 4);
    let mut spec_out = String::new();
    let spec_stats = spec_chat
        .generate_ids(PROMPT_TOKENS, 24, None, &mut |p| spec_out.push_str(p))
        .expect("generate_ids supported")
        .expect("spec greedy");

    assert_eq!(spec_stats.n_gen, plain_stats.n_gen);
    assert_eq!(
        spec_out, plain_out,
        "CPU SpecChat greedy output diverged from target-only greedy"
    );
    let accept = spec_chat.last_spec_stats().expect("spec stats recorded");
    assert!(accept.rounds > 0);
    assert!(accept.proposed > 0);
    assert!(accept.accepted <= accept.proposed);

    // Self-spec (draft == target) must accept 100% of proposed tokens and match target-only.
    let target_self = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let draft_self = SeamModel::load_with(target_file.path(), None, cfg).unwrap();
    let mut self_chat = SpecChat::new_cpu(target_self, draft_self, 4);
    let mut self_out = String::new();
    self_chat
        .generate_ids(PROMPT_TOKENS, 24, None, &mut |p| self_out.push_str(p))
        .expect("generate_ids supported")
        .expect("self-spec greedy");
    assert_eq!(self_out, plain_out);
    let self_accept = self_chat.last_spec_stats().expect("self-spec stats");
    assert!(self_accept.proposed > 0);
    assert_eq!(
        self_accept.accepted, self_accept.proposed,
        "self-spec must accept every drafted token"
    );
}

#[test]
fn cpu_spec_chat_stochastic_is_deterministic_and_tracks_acceptance() {
    let target_file = TempGguf::write("spec_target_stoch", &synthetic_qwen3(2, 1.0));
    let draft_file = TempGguf::write("spec_draft_stoch", &synthetic_qwen3(1, 0.8));

    let run = |seed: u64| {
        let cfg = stochastic_cfg(seed);
        let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
        let draft = SeamModel::load_with(draft_file.path(), None, cfg).unwrap();
        let mut chat = SpecChat::new_cpu(target, draft, 4);
        let mut out = String::new();
        let gen_stats = chat
            .generate_ids(PROMPT_TOKENS, 20, None, &mut |p| out.push_str(p))
            .expect("generate_ids supported")
            .expect("stochastic spec");
        let spec_stats = chat.last_spec_stats().expect("spec stats");
        (out, gen_stats.n_gen, spec_stats)
    };

    let (out_a, n_a, stats_a) = run(42);
    let (out_b, n_b, stats_b) = run(42);
    assert_eq!(n_a, 20);
    assert_eq!(n_a, n_b);
    assert_eq!(out_a, out_b, "same seed must reproduce identical output");
    assert_eq!(stats_a, stats_b, "same seed must reproduce identical stats");
    assert!(stats_a.rounds > 0);
    assert!(stats_a.proposed > 0);
    assert!(stats_a.accepted <= stats_a.proposed);
    let rate = stats_a.acceptance_rate();
    assert!(
        (0.0..=1.0).contains(&rate),
        "invalid acceptance rate {rate}"
    );

    // Per-request stochastic override on a greedy-configured model reproduces the same seeded
    // output.
    let greedy = greedy_cfg();
    let target = SeamModel::load_with(target_file.path(), None, greedy.clone()).unwrap();
    let draft = SeamModel::load_with(draft_file.path(), None, greedy).unwrap();
    let mut chat = SpecChat::new_cpu(target, draft, 4);
    let req = RequestCtx::new(RequestSampling {
        temp: Some(0.8),
        top_k: Some(16),
        top_p: Some(0.95),
        seed: Some(42),
        ..Default::default()
    });
    let mut out_req = String::new();
    chat.generate_ids(PROMPT_TOKENS, 20, Some(&req), &mut |p| out_req.push_str(p))
        .expect("generate_ids supported")
        .expect("per-request stochastic spec");
    assert_eq!(out_req, out_a);
}

#[test]
fn adaptive_k_adjusts_on_accept_and_reject_and_cancellation_stops_cleanly() {
    let target_file = TempGguf::write("spec_target_cancel", &synthetic_qwen3(2, 1.0));
    let draft_file = TempGguf::write("spec_draft_cancel", &synthetic_qwen3(1, 0.7));
    let cfg = greedy_cfg();

    // Verify adaptive k EMA on ModelDrafter directly.
    {
        let draft = SeamModel::load_with(draft_file.path(), None, cfg.clone()).unwrap();
        let mut draft_session = Default::default();
        let mut drafter =
            ModelDrafter::new_cpu(&draft, &mut draft_session, PROMPT_TOKENS, 16, None).unwrap();
        let initial_k = drafter.next_k(6);
        assert_eq!(initial_k, 2);

        // High acceptance pushes adaptive k up toward max_k.
        for _ in 0..8 {
            drafter.on_accept(6, 5, PROMPT_TOKENS);
        }
        assert!(
            drafter.next_k(6) > initial_k,
            "full accepts should raise adaptive k (ema={})",
            drafter.ema()
        );

        // Zero acceptance pushes adaptive k back down to 1.
        for _ in 0..12 {
            drafter.on_accept(6, 0, PROMPT_TOKENS);
        }
        assert_eq!(
            drafter.next_k(6),
            1,
            "repeated rejections should floor adaptive k at 1 (ema={})",
            drafter.ema()
        );

        drafter.reset();
        assert_eq!(drafter.next_k(6), 2);
    }

    // Pre-cancelled request stops immediately with zero generated tokens.
    let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let draft = SeamModel::load_with(draft_file.path(), None, cfg).unwrap();
    let mut chat = SpecChat::new_cpu(target, draft, 4);

    let cancel = Arc::new(AtomicBool::new(true));
    let req_pre = RequestCtx::new(RequestSampling::default()).with_cancel(cancel);
    let mut pre_out = String::new();
    let pre_stats = chat
        .generate_ids(PROMPT_TOKENS, 24, Some(&req_pre), &mut |p| {
            pre_out.push_str(p)
        })
        .expect("generate_ids supported")
        .expect("pre-cancelled generation returns cleanly");
    assert_eq!(pre_stats.n_gen, 0);
    assert!(pre_out.is_empty());

    // Mid-generation abort from `on_piece` stops immediately after the first emitted token.
    let req_mid = RequestCtx::new(RequestSampling::default());
    let mut pieces = 0usize;
    let mid_stats = chat
        .generate_ids(PROMPT_TOKENS, 24, Some(&req_mid), &mut |_| {
            pieces += 1;
            req_mid.abort();
        })
        .expect("generate_ids supported")
        .expect("mid-generation abort returns cleanly");
    assert_eq!(pieces, 1);
    assert_eq!(mid_stats.n_gen, 1);

    // Cancel flag flipped false -> generation runs normally afterwards.
    let live_cancel = Arc::new(AtomicBool::new(false));
    live_cancel.store(false, Ordering::Relaxed);
    let req_live = RequestCtx::new(RequestSampling::default()).with_cancel(live_cancel);
    let mut live_out = String::new();
    let live_stats = chat
        .generate_ids(PROMPT_TOKENS, 8, Some(&req_live), &mut |p| {
            live_out.push_str(p)
        })
        .expect("generate_ids supported")
        .expect("live generation");
    assert_eq!(live_stats.n_gen, 8);
    assert!(!live_out.is_empty());
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn vulkan_spec_chat_greedy_matches_target_only_greedy() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let target_file = TempGguf::write("spec_target_vk", &synthetic_qwen3(2, 1.0));
    let draft_file = TempGguf::write("spec_draft_vk", &synthetic_qwen3(1, 0.7));
    let cfg = greedy_cfg();

    let target_base = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let mut plain_chat = DenseSeamChat::new(target_base);
    let mut plain_out = String::new();
    let plain_stats = plain_chat
        .generate_ids(PROMPT_TOKENS, 24, None, &mut |p| plain_out.push_str(p))
        .expect("generate_ids supported")
        .expect("vulkan target-only greedy");

    let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let draft = SeamModel::load_with(draft_file.path(), None, cfg).unwrap();
    let mut spec_chat = SpecChat::new_vulkan(target, draft, 4);
    let mut spec_out = String::new();
    let spec_stats = spec_chat
        .generate_ids(PROMPT_TOKENS, 24, None, &mut |p| spec_out.push_str(p))
        .expect("generate_ids supported")
        .expect("vulkan spec greedy");

    assert_eq!(spec_stats.n_gen, plain_stats.n_gen);
    assert_eq!(
        spec_out, plain_out,
        "Vulkan SpecChat greedy output diverged from target-only greedy"
    );
    let accept = spec_chat.last_spec_stats().expect("vulkan spec stats");
    assert!(accept.rounds > 0);
    assert!(accept.proposed > 0);
    assert!(accept.accepted <= accept.proposed);
}

#[test]
fn cpu_ngram_spec_chat_greedy_matches_target_only_greedy() {
    let cfg = greedy_cfg();

    // Random-weight model: verify greedy target-identity including empty/fallback rounds.
    let target_file = TempGguf::write("ngram_target_cpu", &synthetic_qwen3(2, 1.0));
    let target_base = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let mut plain_chat = CpuDenseChat::new(target_base);
    let mut plain_out = String::new();
    let plain_stats = plain_chat
        .generate_ids(PROMPT_TOKENS, 24, None, &mut |p| plain_out.push_str(p))
        .expect("generate_ids supported")
        .expect("target-only greedy");

    let target = SeamModel::load_with(target_file.path(), None, cfg.clone()).unwrap();
    let mut ngram_chat = SpecChat::new_ngram_cpu(target, 4, 2, 4);
    let mut ngram_out = String::new();
    let ngram_stats = ngram_chat
        .generate_ids(PROMPT_TOKENS, 24, None, &mut |p| ngram_out.push_str(p))
        .expect("generate_ids supported")
        .expect("ngram spec greedy");
    assert_eq!(ngram_stats.n_gen, plain_stats.n_gen);
    assert_eq!(ngram_out, plain_out);

    // Repetitive prompt on echo-dominated weights: verify accepted > 0 and greedy identity.
    let echo_file = TempGguf::write("ngram_echo_cpu", &synthetic_qwen3_with(2, 1.0, 0.02));
    let rep_prompt = repetitive_prompt_for(echo_file.path(), &cfg);

    let echo_base = SeamModel::load_with(echo_file.path(), None, cfg.clone()).unwrap();
    let mut echo_plain = CpuDenseChat::new(echo_base);
    let mut echo_plain_out = String::new();
    let echo_plain_stats = echo_plain
        .generate_ids(&rep_prompt, 20, None, &mut |p| echo_plain_out.push_str(p))
        .expect("generate_ids supported")
        .expect("echo target-only greedy");

    let echo_spec_model = SeamModel::load_with(echo_file.path(), None, cfg).unwrap();
    let mut echo_ngram = SpecChat::new_ngram_cpu(echo_spec_model, 4, 2, 4);
    let mut echo_ngram_out = String::new();
    let echo_ngram_stats = echo_ngram
        .generate_ids(&rep_prompt, 20, None, &mut |p| echo_ngram_out.push_str(p))
        .expect("generate_ids supported")
        .expect("echo ngram greedy");

    assert_eq!(echo_ngram_stats.n_gen, echo_plain_stats.n_gen);
    assert_eq!(
        echo_ngram_out, echo_plain_out,
        "CPU n-gram SpecChat greedy output diverged from target-only greedy"
    );
    let accept = echo_ngram.last_spec_stats().expect("ngram spec stats");
    assert!(accept.rounds > 0);
    assert!(accept.proposed > 0);
    assert!(
        accept.accepted > 0,
        "repetitive prompt must yield accepted > 0 n-gram tokens (got {accept:?})"
    );
}

#[test]
fn cpu_ngram_spec_chat_stochastic_is_deterministic() {
    let echo_file = TempGguf::write("ngram_echo_stoch", &synthetic_qwen3_with(2, 1.0, 0.02));
    let rep_prompt = repetitive_prompt_for(echo_file.path(), &greedy_cfg());

    let run = |seed: u64| {
        let cfg = stochastic_cfg(seed);
        let target = SeamModel::load_with(echo_file.path(), None, cfg).unwrap();
        let mut chat = SpecChat::new_ngram_cpu(target, 4, 2, 4);
        let mut out = String::new();
        let gen_stats = chat
            .generate_ids(&rep_prompt, 20, None, &mut |p| out.push_str(p))
            .expect("generate_ids supported")
            .expect("stochastic ngram spec");
        let spec_stats = chat.last_spec_stats().expect("spec stats");
        (out, gen_stats.n_gen, spec_stats)
    };

    let (out_a, n_a, stats_a) = run(42);
    let (out_b, n_b, stats_b) = run(42);
    assert_eq!(n_a, 20);
    assert_eq!(n_a, n_b);
    assert_eq!(out_a, out_b, "same seed must reproduce identical output");
    assert_eq!(stats_a, stats_b, "same seed must reproduce identical stats");
    assert!(stats_a.rounds > 0);
    assert!(stats_a.proposed > 0);
    assert!(stats_a.accepted <= stats_a.proposed);

    let greedy = greedy_cfg();
    let target = SeamModel::load_with(echo_file.path(), None, greedy).unwrap();
    let mut chat = SpecChat::new_ngram_cpu(target, 4, 2, 4);
    let req = RequestCtx::new(RequestSampling {
        temp: Some(0.8),
        top_k: Some(16),
        top_p: Some(0.95),
        seed: Some(42),
        ..Default::default()
    });
    let mut out_req = String::new();
    chat.generate_ids(&rep_prompt, 20, Some(&req), &mut |p| out_req.push_str(p))
        .expect("generate_ids supported")
        .expect("per-request stochastic ngram spec");
    assert_eq!(out_req, out_a);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn vulkan_ngram_spec_chat_greedy_matches_target_only_greedy() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let echo_file = TempGguf::write("ngram_echo_vk", &synthetic_qwen3_with(2, 1.0, 0.02));
    let cfg = greedy_cfg();
    let rep_prompt = repetitive_prompt_for(echo_file.path(), &cfg);

    let target_base = SeamModel::load_with(echo_file.path(), None, cfg.clone()).unwrap();
    let mut plain_chat = DenseSeamChat::new(target_base);
    let mut plain_out = String::new();
    let plain_stats = plain_chat
        .generate_ids(&rep_prompt, 20, None, &mut |p| plain_out.push_str(p))
        .expect("generate_ids supported")
        .expect("vulkan target-only greedy");

    let target = SeamModel::load_with(echo_file.path(), None, cfg).unwrap();
    let mut ngram_chat = SpecChat::new_ngram_vulkan(target, 4, 2, 4);
    let mut ngram_out = String::new();
    let ngram_stats = ngram_chat
        .generate_ids(&rep_prompt, 20, None, &mut |p| ngram_out.push_str(p))
        .expect("generate_ids supported")
        .expect("vulkan ngram spec greedy");

    assert_eq!(ngram_stats.n_gen, plain_stats.n_gen);
    assert_eq!(
        ngram_out, plain_out,
        "Vulkan n-gram SpecChat greedy output diverged from target-only greedy"
    );
    let accept = ngram_chat
        .last_spec_stats()
        .expect("vulkan ngram spec stats");
    assert!(accept.rounds > 0);
    assert!(accept.proposed > 0);
    assert!(
        accept.accepted > 0,
        "repetitive prompt must yield accepted > 0 n-gram tokens on Vulkan (got {accept:?})"
    );
}
