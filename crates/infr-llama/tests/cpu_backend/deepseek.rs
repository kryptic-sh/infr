//! DeepSeek V1, V2-Lite and V3.2 on real models.

use super::*;

// ─── DeepSeek V1 ────────────────────────────────────────────────────────────────

/// Locate a DeepSeek-LLM-7B-Chat GGUF in the HF cache. The smallest V1 model (7B,
/// ~4 GB Q4_K_M). `None` ⇒ tests self-skip.
fn deepseek_v1_7b() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_DEEPSEEK") {
        return Some(PathBuf::from(p));
    }
    // `unsloth/DeepSeek-LLM-7B-Chat-GGUF` does not exist (the HF API 401s on it), so this
    // helper could only ever return `None` and every V1 test self-skipped forever.
    //
    // The replacement is the MoE-16B, not a dense 7B: `LLM_ARCH_DEEPSEEK` is really the MoE
    // variant. Dense DeepSeek-LLM-7B IS architecturally Llama, and every GGUF of it declares
    // `general.architecture = "llama"` — TheBloke's does, so it loads and generates fine while
    // testing none of the `deepseek` path. This file carries the arch string, 64 experts, 2
    // shared and 1 dense-lead layer, so it also exercises the `n_expert_shared > 1` shared-expert
    // width that docs/models/deepseek.md § "Questions that were open", item 4 settled on V2-Lite.
    find_gguf(
        "mradermacher--deepseek-moe-16b-chat-GGUF",
        "deepseek-moe-16b-chat.Q4_K_M.gguf",
    )
}

/// Config-only: open the GGUF and assert every deepseek gate boolean, plus that
/// other arches' gates are false. No model load needed.
#[test]
#[ignore = "needs DeepSeek-LLM-7B-Chat in the HF cache"]
fn cpu_deepseek_config() {
    let path = need_model!(deepseek_v1_7b(), "DeepSeek-LLM-7B-Chat");
    let g = infr_gguf::Gguf::open(&path).expect("open GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some(infr_llama::arch::DEEPSEEK),
        "arch string"
    );
    assert!(cfg.deepseek, "deepseek gate");
    assert!(!cfg.deepseek2, "deepseek2 must be false");
    assert!(!cfg.deepseek32, "deepseek32 must be false");
    assert!(!cfg.deepseek4, "deepseek4 must be false");
    assert!(!cfg.qk_norm, "qk_norm must be false");
    assert!(!cfg.qkv_bias, "qkv_bias must be false");
    assert!(!cfg.permute_qk_neox, "permute_qk_neox must be false");
    assert!(!cfg.sub_norm, "sub_norm must be false");
    assert!(!cfg.llama4, "llama4 must be false");
    assert!(!cfg.qwen35, "qwen35 must be false");
    assert!(!cfg.gemma, "gemma must be false");
    assert!(!cfg.gemma4, "gemma4 must be false");
    assert!(!cfg.shexp_gated, "shared expert must be ungated");
    assert!(cfg.moe.is_some(), "must have MoE config");
    let moe = cfg.moe.unwrap();
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Softmax);
    assert!(!moe.norm_w, "no top-k renormalization for V1");
    assert!(!moe.weight_before, "weight-before-FFN must be false");
    // n_layer_dense_lead is non-zero for MoE-16B, 0 for dense 7B.
    // Shared expert: deepseek-llm-7b-chat has no shared expert (shexp_ff=0);
    // deepseek-moe-16b-chat has n_expert_shared=2 → shexp_ff > 0.
    eprintln!(
        "deepseek V1: n_layer={} n_head={} n_embd={} moe.n_expert={} moe.n_used={} n_layer_dense_lead={} shexp_ff={}",
        cfg.n_layer, cfg.n_head, cfg.n_embd,
        moe.n_expert, moe.n_used,
        cfg.n_layer_dense_lead, cfg.shexp_ff,
    );
}

/// Greedy top-1 token after "The capital of France is" — validates the full
/// forward pass (attention + MoE + output) produces a non-empty response.
#[test]
#[ignore = "needs DeepSeek-LLM-7B-Chat in the HF cache"]
fn cpu_deepseek_prefill_paris() {
    let path = need_model!(deepseek_v1_7b(), "DeepSeek-LLM-7B-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let output = cpu_gen(&model, "The capital of France is", 8);
    assert!(!output.trim().is_empty(), "model produced no output");
    eprintln!("deepseek V1 'Paris': {output:?}");
}

// ── DeepSeek V2-Lite ───────────────────────────────────────────────────────────

/// Look up `INFR_TEST_DEEPSEEK2` env var, else the modern absorbed-layout HF repo. The
/// mradermacher V2-Lite file is the LEGACY pre-absorbed layout (`attn_kv_b`, no `attn_k_b`),
/// which infr's MLA path does not target — so prefer a file converted after the absorbed
/// `wk_b`/`wv_b` tensors became the default.
fn deepseek_v2_lite() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_DEEPSEEK2") {
        return Some(PathBuf::from(p));
    }
    find_gguf(
        "JenniSD--DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF",
        "deepseek-v2-lite-chat-q4_k_m.gguf",
    )
    .or_else(|| {
        find_gguf(
            "mradermacher--DeepSeek-V2-Lite-Chat-GGUF",
            "DeepSeek-V2-Lite-Chat.Q4_K_M.gguf",
        )
    })
}

/// Config-only: open the GGUF and assert every deepseek2 gate boolean, plus
/// that other arches' gates are false. No model load needed.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_config() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let g = infr_gguf::Gguf::open(&path).expect("open GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some(infr_llama::arch::DEEPSEEK2),
        "arch string"
    );
    assert!(cfg.deepseek2, "deepseek2 gate");
    assert!(!cfg.deepseek, "deepseek must be false");
    // `deepseek2` is the SHARED MLA/KV/MoE gate and `deepseek32` (V3.2) sets it too — so this is
    // the direction that matters on a real V2 file: the V3.2-only flag and its indexer
    // hyperparameters must stay off, or the loader would demand five tensors this GGUF has not got.
    assert!(!cfg.deepseek32, "deepseek32 must be false on a V2 GGUF");
    // V4, by contrast, does NOT widen `deepseek2` — it is not MLA. The direction that matters here
    // is the other one: none of V4's per-layer machinery may switch on for a real V2 file, or the
    // loader would ask this GGUF for compressor, hyper-connection and hash-routing tensors.
    assert!(!cfg.deepseek4, "deepseek4 must be false on a V2 GGUF");
    assert!(
        cfg.compress_ratios.is_empty() && cfg.swiglu_clamp_exp.is_empty(),
        "V2 has no per-layer compression tiers and no SwiGLU clamps"
    );
    assert_eq!(
        (cfg.hash_layer_count, cfg.hc_mult, cfg.o_group_count),
        (0, 0, 0),
        "V2 has no hash routing, no hyper-connections and no grouped output projection"
    );
    assert_eq!(
        (cfg.indexer_n_head, cfg.indexer_head_size, cfg.indexer_top_k),
        (0, 0, 0),
        "V2 has no lightning indexer"
    );
    assert_eq!(cfg.norm_eps, 0.0, "V2 emits no (non-RMS) LayerNorm");
    assert!(!cfg.qk_norm, "qk_norm must be false");
    assert!(!cfg.qkv_bias, "qkv_bias must be false");
    assert!(!cfg.permute_qk_neox, "permute_qk_neox must be false");
    assert!(!cfg.llama4, "llama4 must be false");
    assert!(!cfg.qwen35, "qwen35 must be false");
    assert!(cfg.moe.is_some(), "must have MoE config");
    let moe = cfg.moe.unwrap();
    assert!(moe.n_expert > 1, "must have multiple experts");
    assert!(cfg.kv_lora_rank > 0, "kv_lora_rank must be set for MLA");
    assert_eq!(
        cfg.n_kv, 1,
        "n_head_kv must be 1 for MLA (one KV row per token)"
    );
    eprintln!(
        "deepseek2 V2-Lite: n_layer={} n_head={} n_embd={} kv_lora_rank={} qk_rope_dim={} head_k_mla={} v_head_dim={} moe.n_expert={} moe.n_used={}",
        cfg.n_layer, cfg.n_head, cfg.n_embd,
        cfg.kv_lora_rank, cfg.qk_rope_dim, cfg.head_k_mla, cfg.v_head_dim,
        moe.n_expert, moe.n_used,
    );
}

/// Greedy generation on "The capital of France is" — the full forward pass (MLA attention +
/// MoE + output) must produce COHERENT text. This was the test that caught the whole DeepSeek
/// V2 bug family: it printed `"Reply CollaborReply Collabor CollaborReplyReplyReply"` before the
/// YaRN ramp + wk_b/wv_b orientation fixes. Since the doubled MLA residual was
/// removed it prints `" Paris."` — llama.cpp's own greedy continuation of the
/// same prompt at pin 030ebb5, token for token, EOS included.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_prefill_paris() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let output = cpu_gen(&model, "The capital of France is", 8);
    assert!(
        output.contains("Paris"),
        "incoherent deepseek2 V2-Lite generation: {output:?}"
    );
    eprintln!("deepseek2 V2-Lite 'Paris': {output:?}");
}

/// CPU golden-hash lock for DeepSeek V2-Lite (the MoE routed-expert + MLA path, per the
/// qwen3moe precedent). Blessed from the coherent post-fix output — `INFR_BLESS=1` prints the
/// text for a human coherence check before locking; the hash pins the exact generated stream.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_golden() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(
        &model,
        &[
            // (prompt, n_tokens, fnv1a hash of the generated text)
            // Re-blessed 2026-08-12 when the doubled MLA residual was removed: the text is now
            // `" Paris."`, which is llama.cpp's own greedy continuation of this prompt at pin
            // 030ebb5 rather than merely a coherent one.
            ("The capital of France is", 8, 0xe1c67fd1b7e0de68),
        ],
    );
}

/// Full CPU prefill on V2-Lite: all logits must be finite. Faster than a
/// generation test and catches NaN/Inf in MLA attention or MoE routing.
#[test]
#[ignore = "needs DeepSeek-V2-Lite-Chat in the HF cache"]
fn cpu_deepseek2_prefill_finite() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let cfg = model.config();
    assert!(cfg.deepseek2, "deepseek2 gate");
    let tokens = model
        .encode("What is the capital of France? Answer briefly.")
        .expect("encode");
    assert!(!tokens.is_empty(), "empty prompt");
    let t0 = std::time::Instant::now();
    let last_row = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    eprintln!(
        "cpu_deepseek2_prefill_finite: {} tokens, prefill {:.1}s",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(last_row.len(), cfg.vocab, "logits shape");
    assert!(
        last_row.iter().all(|v| v.is_finite()),
        "non-finite logit in the prefill output"
    );
    println!("top-5 last-row tokens: {:?}", top_k(&last_row, 5));
}

/// V2-Lite prefill through the Vulkan seam vs the CPU oracle. MLA attention
/// and MoE both have discrete-selection steps (MLA's absorbed form with its
/// own kernel, MoE top-k routing), so this follows the qwen35moe precedent:
/// top-5 overlap + cosine floor, NOT bit-identical.
///
/// The prompt is 55 tokens, not the ten-token one this carried while the
/// doubled MLA residual was in the tree: that divergence was LENGTH-driven
/// (0.9996 at two tokens, 0.9385 at fifty-six), so a short prompt was the one
/// length at which it could not show. It measures 0.99861 here today, against
/// 0.9385 before the fix.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_matches_cpu_deepseek2() {
    let path = need_model!(deepseek_v2_lite(), "DeepSeek-V2-Lite-Chat");
    need_resident_room!(path, "DeepSeek-V2-Lite-Chat");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    let tokens = model
        .encode("The sky appears blue because of a phenomenon called Rayleigh scattering, which is the scattering of sunlight by the molecules of the atmosphere. Shorter wavelengths of light are scattered much more strongly than longer ones, so the light that reaches our eyes from every direction of the sky is blue.")
        .expect("encode");
    let vocab = model.config().vocab;
    let cpu_last = model.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let gpu_last = model
        .prefill_logits_vulkan(&tokens)
        .expect("vulkan prefill");
    assert_eq!(cpu_last.len(), vocab, "cpu logits shape");
    assert_eq!(gpu_last.len(), vocab, "gpu logits shape");
    assert!(
        gpu_last.iter().all(|v| v.is_finite()),
        "non-finite logit in the Vulkan prefill output"
    );
    let (cpu_top, gpu_top) = (top_k(&cpu_last, 20), top_k(&gpu_last, 20));
    println!("cpu    top-5: {:?}", &cpu_top[..5]);
    println!("vulkan top-5: {:?}", &gpu_top[..5]);
    assert!(
        cpu_top[..5].iter().any(|&(id, _)| id == gpu_top[0].0)
            || gpu_top[..5].iter().any(|&(id, _)| id == cpu_top[0].0),
        "CPU/Vulkan top tokens don't even overlap in each other's top-5: cpu={:?} vulkan={:?}",
        cpu_top[0],
        gpu_top[0]
    );
    let cos = cosine(&cpu_last, &gpu_last);
    println!("cpu/vulkan whole-vocab cosine similarity: {cos}");
    // 0.99, not the 0.5 this floor carried until 2026-08-12: a forward whose MLA residual was
    // doubled still cleared 0.5 comfortably, so the old floor guarded nothing.
    assert!(
        cos > 0.99,
        "CPU/Vulkan last-row logits diverged too far: cosine={cos}"
    );
}

// ── DeepSeek V3.2, at real V3 scale ────────────────────────────────────────────
//
// `unsloth/DeepSeek-V3.2-GGUF` declares `general.architecture = "deepseek2"`, not `deepseek32`:
// its converter emitted the model as dense MLA and dropped the lightning indexer. (Public files
// that declare `deepseek32` exist, but none small enough for this box — `docs/backlog.md` B102.)
// So these tests exercise the `deepseek2` path at 671B/61-layer/256-expert
// scale, and they are the FIRST time group-limited routing (`n_expert_groups`) and the
// `exp_probs_b` router bias run on a real file rather than the synthetic GGUFs of
// `tests/synthetic_deepseek2.rs`.
//
// The file is 245 GB of Q2_K across five shards and the box has 60 GB of RAM, so every weight
// streams from disk through the host pager on EVERY forward: one prefill costs minutes and one
// decoded token ~1.5 minutes. Only the metadata test runs unattended; the two that load weights
// are `#[ignore]`d and self-skip on top of that.

/// Locate the real DeepSeek-V3.2 Q2_K shard set in the HF cache (shard 1 of 5; the loader follows
/// the split naming for the rest). `INFR_TEST_DEEPSEEK_V32` overrides — point it at the
/// single-file `DeepSeek-V3.2-UD-TQ1_0.gguf` to run these against TQ1_0 instead. `None` ⇒ skip.
fn deepseek_v32() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_DEEPSEEK_V32") {
        return Some(PathBuf::from(p));
    }
    find_gguf(
        "unsloth--DeepSeek-V3.2-GGUF",
        "Q2_K/DeepSeek-V3.2-Q2_K-00001-of-00005.gguf",
    )
}

/// Metadata only (no weight load, so this one is cheap enough to run unattended): the V3-scale
/// hyperparameters that the V2-Lite config test cannot reach. Group-limited routing, the sigmoid
/// gate, the router-bias normalisation and the 2.5 routed-weight scale are all V3-only, and until
/// this file existed they were asserted only on a synthetic GGUF this repo wrote itself.
#[test]
#[ignore = "needs DeepSeek-V3.2 in the HF cache"]
fn cpu_deepseek_v32_config() {
    let path = need_model!(deepseek_v32(), "DeepSeek-V3.2");
    let g = infr_gguf::Gguf::open(&path).expect("open GGUF");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse config");
    assert_eq!(
        g.metadata().str("general.architecture"),
        Some(infr_llama::arch::DEEPSEEK2),
        "this V3.2 GGUF declares deepseek2, not deepseek32"
    );
    assert!(cfg.deepseek2, "deepseek2 gate");
    assert!(
        !cfg.deepseek32,
        "the indexer path must stay off: this file has no indexer tensors"
    );
    assert!(!cfg.deepseek4, "deepseek4 must be false");
    // MLA geometry — V3's, not V2-Lite's.
    assert_eq!(cfg.n_layer, 61, "V3 layer count");
    assert_eq!(cfg.q_lora_rank, 1536, "V3 q_lora_rank (V2-Lite has none)");
    assert_eq!(cfg.kv_lora_rank, 512, "V3 kv_lora_rank");
    assert_eq!(cfg.key_length, 192, "attention.key_length_mla");
    assert_eq!(cfg.qk_rope_dim, 64, "rope.dimension_count");
    assert_eq!(cfg.head_k_mla, 128, "key_length_mla - rope.dimension_count");
    assert_eq!(cfg.v_head_dim, 128, "attention.value_length_mla");
    assert_eq!(cfg.n_kv, 1, "MLA caches one compressed row per token");
    // Routing — the half that has never run on a real file.
    let moe = cfg.moe.expect("V3 is MoE");
    assert_eq!(moe.n_expert, 256, "V3 routed-expert count");
    assert_eq!(moe.n_used, 8, "V3 experts per token");
    assert_eq!(moe.n_expert_groups, 8, "group-limited routing: groups");
    assert_eq!(moe.n_expert_groups_used, 4, "group-limited routing: used");
    assert_eq!(cfg.expert_gating_func, 2, "sigmoid gate");
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(moe.norm_w, "expert_weights_norm");
    assert!(!moe.weight_before, "weight applies to the expert OUTPUT");
    assert_eq!(moe.scale, 2.5, "expert_weights_scale");
    assert!(
        cfg.n_layer_dense_lead > 0,
        "V3 leads with dense layers before the MoE stack"
    );
    // YaRN — factor 40 over a 4096-token original context.
    assert!(cfg.rope_scaling_yarn, "rope.scaling.type == yarn");
    assert_eq!(cfg.rope_scaling_factor, 40.0, "rope.scaling.factor");
    assert_eq!(
        cfg.rope_scaling_orig_ctx, 4096,
        "the ramp's n_ctx_orig, NOT context_length"
    );
    eprintln!(
        "deepseek2 V3.2: n_layer={} n_head={} n_embd={} vocab={} n_ff={} \
         moe.n_ff_exp={} n_layer_dense_lead={} shexp_ff={} yarn_log_mul={} attn_factor={}",
        cfg.n_layer,
        cfg.n_head,
        cfg.n_embd,
        cfg.vocab,
        cfg.n_ff,
        moe.n_ff_exp,
        cfg.n_layer_dense_lead,
        cfg.shexp_ff,
        cfg.rope_yarn_log_mul,
        cfg.rope_attn_factor,
    );
}

/// CPU golden-hash lock at V3 scale, same shape as [`cpu_deepseek2_golden`]. `#[ignore]`d: this
/// is ~26 minutes of disk streaming (the run it was blessed from spent 814 s in prefill and ~95 s
/// per decoded token), so it is a deliberate `--include-ignored` run, not part of the suite.
///
/// Six prompt tokens and eight generated ones is the shortest case that still locks REAL
/// behaviour: the answer token itself plus enough continuation that a routing or MLA regression
/// cannot land on the same stream by chance. Going shorter would not buy much anyway — prefill,
/// not the token count, is what dominates the wall time here.
#[test]
#[ignore = "streams 245 GB per forward: ~26 min. Run with --include-ignored"]
fn cpu_deepseek_v32_golden() {
    let path = need_model!(deepseek_v32(), "DeepSeek-V3.2");
    let mut _tlk = test_serial_lock();
    let model = model_default(&path);
    check_golden(
        &model,
        &[
            // (prompt, n_tokens, fnv1a hash of the generated text)
            // Re-blessed 2026-08-12 when the doubled MLA residual was removed — V3.2 is
            // `deepseek2`-family, so it rode the same defective graph and its old hash encoded it.
            // Now generates `"Hmm, the user is asking for"`: `model_default` applies the chat
            // template, so the prompt arrives as a user turn and V3.2 — a reasoning model — opens
            // with chain-of-thought. Read and confirmed coherent before the hash was locked.
            //
            // Unlike `cpu_deepseek2_golden`, this one cannot be checked against llama.cpp: the
            // 671B model does not load there on this box, so it locks what infr does, not what is
            // correct. What carries the correctness claim is the V2-Lite oracle over the SAME
            // shared MLA graph (`gpu_prefill_matches_llama_debug_dump` and its CPU twin).
            ("The capital of France is", 8, 0x407f00c3711378bf),
        ],
    );
}
