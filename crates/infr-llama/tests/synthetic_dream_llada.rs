//! Synthetic-GGUF parity, bidirectional attention, shifted/unshifted masked diffusion, and
//! backend refusal suite for `dream`, `llada`, and `llada-moe`.

#[path = "support/llama_fixture.rs"]
mod llama_fixture;

use infr_core::tensor::DType;
use infr_llama::chat::{ChatModel, TextDiffusionChat};
#[cfg(metal_backend)]
use infr_llama::diffusion::MetalMaskedDiffusionSession;
#[cfg(vulkan_backend)]
use infr_llama::diffusion::VulkanMaskedDiffusionSession;
use infr_llama::diffusion::{
    CpuMaskedDiffusionSession, DiffusionAlgorithm, DiffusionSchedule, MaskedDiffusionParams,
    masked_diffusion_generate,
};
use infr_llama::seam::model::SeamModel;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::llama_debug_logits;
use llama_fixture::{max_abs_diff, token_text};
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::Arc;

const N_LAYER: usize = 2;
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const NFF: usize = 96;
const VOCAB: usize = 64;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const MASK_TOKEN: u32 = 63;

/// Token ids whose printable characters avoid backslash/quote escaping in `llama-debug`.
const PROMPT_A: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14];
/// Identical to [`PROMPT_A`] except the LAST token differs (tests bidirectional non-causal flow).
const PROMPT_B: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 19];

const F32_ORACLE_MAX_ABS: f32 = 1e-4;
const Q8_ORACLE_MAX_REL: f32 = 2.5e-2;
const MIN_ABLATION_SEP: f32 = 1e-3;

fn common_tokenizer_meta() -> Vec<(String, Meta)> {
    let mut toks: Vec<String> = (0..VOCAB as u32)
        .map(|i| token_text(i).to_string())
        .collect();
    toks[MASK_TOKEN as usize] = "<|mask|>".to_string();
    vec![
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Meta::StrArr(toks)),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.mask_token_id".into(), Meta::U32(MASK_TOKEN)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ]
}

fn dream_model(fused_qkv: bool, qkv_bias: bool, tied_head: bool) -> SyntheticModel {
    let k = |s: &str| format!("dream.{s}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("dream".into())),
        (k("block_count"), Meta::U32(N_LAYER as u32)),
        (k("context_length"), Meta::U32(256)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("feed_forward_length"), Meta::U32(NFF as u32)),
        (k("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (k("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (k("attention.key_length"), Meta::U32(HD as u32)),
        (k("attention.value_length"), Meta::U32(HD as u32)),
        (k("rope.dimension_count"), Meta::U32(HD as u32)),
        (k("rope.freq_base"), Meta::F32(1e6)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("attention.causal"), Meta::Bool(false)),
        ("diffusion.shift_logits".into(), Meta::Bool(true)),
    ];
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    if !tied_head {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![NE, VOCAB],
            Fill::Rand(0.4),
        ));
    }
    for l in 0..N_LAYER {
        let w = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(w("attn_norm.weight"), vec![NE], Fill::Gain));
        tensors.push(TensorSpec::new(w("ffn_norm.weight"), vec![NE], Fill::Gain));
        if fused_qkv {
            tensors.push(TensorSpec::new(
                w("attn_qkv.weight"),
                vec![NE, (N_HEAD + 2 * N_KV) * HD],
                Fill::Rand(0.3),
            ));
            if qkv_bias {
                tensors.push(TensorSpec::new(
                    w("attn_qkv.bias"),
                    vec![(N_HEAD + 2 * N_KV) * HD],
                    Fill::Rand(0.2),
                ));
            }
        } else {
            tensors.push(TensorSpec::new(
                w("attn_q.weight"),
                vec![NE, N_HEAD * HD],
                Fill::Rand(0.3),
            ));
            tensors.push(TensorSpec::new(
                w("attn_k.weight"),
                vec![NE, N_KV * HD],
                Fill::Rand(0.3),
            ));
            tensors.push(TensorSpec::new(
                w("attn_v.weight"),
                vec![NE, N_KV * HD],
                Fill::Rand(0.3),
            ));
            if qkv_bias {
                tensors.push(TensorSpec::new(
                    w("attn_q.bias"),
                    vec![N_HEAD * HD],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    w("attn_k.bias"),
                    vec![N_KV * HD],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    w("attn_v.bias"),
                    vec![N_KV * HD],
                    Fill::Rand(0.2),
                ));
            }
        }
        tensors.push(TensorSpec::new(
            w("attn_output.weight"),
            vec![N_HEAD * HD, NE],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            w("ffn_gate.weight"),
            vec![NE, NFF],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            w("ffn_up.weight"),
            vec![NE, NFF],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            w("ffn_down.weight"),
            vec![NFF, NE],
            Fill::Rand(0.25),
        ));
    }
    SyntheticModel { meta, tensors }
}

fn llada_model(extra_ignored_biases: bool) -> SyntheticModel {
    let k = |s: &str| format!("llada.{s}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("llada".into())),
        (k("block_count"), Meta::U32(N_LAYER as u32)),
        (k("context_length"), Meta::U32(256)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("feed_forward_length"), Meta::U32(NFF as u32)),
        (k("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (k("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (k("attention.key_length"), Meta::U32(HD as u32)),
        (k("attention.value_length"), Meta::U32(HD as u32)),
        (k("rope.dimension_count"), Meta::U32(HD as u32)),
        (k("rope.freq_base"), Meta::F32(5e5)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
        (k("attention.causal"), Meta::Bool(false)),
    ];
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
    ];
    for l in 0..N_LAYER {
        let w = |n: &str| format!("blk.{l}.{n}");
        tensors.extend([
            TensorSpec::new(w("attn_norm.weight"), vec![NE], Fill::Gain),
            TensorSpec::new(w("ffn_norm.weight"), vec![NE], Fill::Gain),
            TensorSpec::new(w("attn_q.weight"), vec![NE, N_HEAD * HD], Fill::Rand(0.3)),
            TensorSpec::new(w("attn_k.weight"), vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(w("attn_v.weight"), vec![NE, N_KV * HD], Fill::Rand(0.3)),
            TensorSpec::new(
                w("attn_output.weight"),
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.25),
            ),
            TensorSpec::new(w("ffn_gate.weight"), vec![NE, NFF], Fill::Rand(0.25)),
            TensorSpec::new(w("ffn_up.weight"), vec![NE, NFF], Fill::Rand(0.25)),
            TensorSpec::new(w("ffn_down.weight"), vec![NFF, NE], Fill::Rand(0.25)),
        ]);
        if extra_ignored_biases {
            tensors.extend([
                TensorSpec::new(w("attn_output.bias"), vec![NE], Fill::Rand(0.1)),
                TensorSpec::new(w("ffn_gate.bias"), vec![NFF], Fill::Rand(0.1)),
                TensorSpec::new(w("ffn_up.bias"), vec![NFF], Fill::Rand(0.1)),
                TensorSpec::new(w("ffn_down.bias"), vec![NE], Fill::Rand(0.1)),
            ]);
        }
    }
    SyntheticModel { meta, tensors }
}

fn llada_moe_model(quant: bool, expert_scale: f32) -> SyntheticModel {
    let k = |s: &str| format!("llada-moe.{s}");
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("llada-moe".into())),
        (k("block_count"), Meta::U32(N_LAYER as u32)),
        (k("context_length"), Meta::U32(256)),
        (k("embedding_length"), Meta::U32(NE as u32)),
        (k("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (k("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (k("attention.key_length"), Meta::U32(HD as u32)),
        (k("attention.value_length"), Meta::U32(HD as u32)),
        (k("rope.dimension_count"), Meta::U32(HD as u32)),
        (k("rope.freq_base"), Meta::F32(5e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (k("attention.causal"), Meta::Bool(false)),
        (k("expert_count"), Meta::U32(N_EXPERT as u32)),
        (k("expert_used_count"), Meta::U32(N_USED as u32)),
        (k("expert_feed_forward_length"), Meta::U32(N_FF_EXP as u32)),
        (k("expert_weights_scale"), Meta::F32(expert_scale)),
    ];
    meta.extend(common_tokenizer_meta());

    let linear_fill = |r: f32| {
        if quant {
            Fill::Quant(DType::Q8_0)
        } else {
            Fill::Rand(r)
        }
    };

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.4)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], linear_fill(0.4)),
    ];
    for l in 0..N_LAYER {
        let w = |n: &str| format!("blk.{l}.{n}");
        tensors.extend([
            TensorSpec::new(w("attn_norm.weight"), vec![NE], Fill::Gain),
            TensorSpec::new(w("ffn_norm.weight"), vec![NE], Fill::Gain),
            TensorSpec::new(w("attn_q_norm.weight"), vec![HD], Fill::Gain),
            TensorSpec::new(w("attn_k_norm.weight"), vec![HD], Fill::Gain),
            TensorSpec::new(w("attn_q.weight"), vec![NE, N_HEAD * HD], linear_fill(0.3)),
            TensorSpec::new(w("attn_k.weight"), vec![NE, N_KV * HD], linear_fill(0.3)),
            TensorSpec::new(w("attn_v.weight"), vec![NE, N_KV * HD], linear_fill(0.3)),
            TensorSpec::new(
                w("attn_output.weight"),
                vec![N_HEAD * HD, NE],
                linear_fill(0.25),
            ),
            TensorSpec::new(
                w("ffn_gate_inp.weight"),
                vec![NE, N_EXPERT],
                Fill::Rand(0.3),
            ),
            TensorSpec::new(
                w("ffn_gate_exps.weight"),
                vec![NE, N_FF_EXP, N_EXPERT],
                linear_fill(0.25),
            ),
            TensorSpec::new(
                w("ffn_up_exps.weight"),
                vec![NE, N_FF_EXP, N_EXPERT],
                linear_fill(0.25),
            ),
            TensorSpec::new(
                w("ffn_down_exps.weight"),
                vec![N_FF_EXP, NE, N_EXPERT],
                linear_fill(0.25),
            ),
        ]);
    }
    SyntheticModel { meta, tensors }
}

fn load_model(tag: &str, model: &SyntheticModel) -> (TempGguf, SeamModel) {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kv.type_k = Some(DType::F32);
    cfg.kv.type_v = Some(DType::F32);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v_specified = true;
    let loaded =
        SeamModel::load_with(tmp.path(), None, Arc::new(cfg)).expect("synthetic model load");
    (tmp, loaded)
}

fn find_llama_debug() -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join("llama-debug");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for candidate in ["/usr/sbin/llama-debug", "/usr/bin/llama-debug"] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn prompt_str(ids: &[u32]) -> String {
    ids.iter().map(|&id| token_text(id)).collect()
}

fn check_llama_debug_parity(
    tag: &str,
    model: &SyntheticModel,
    prompt: &[u32],
    tol: f32,
    is_rel: bool,
) {
    let Some(exe) = find_llama_debug() else {
        infr_testkit::note_skip(&format!("{tag}: llama-debug binary not found"));
        return;
    };
    let (tmp, loaded) = load_model(tag, model);
    let p_str = prompt_str(prompt);
    let extra: [&OsStr; 8] = [
        "-ngl".as_ref(),
        "0".as_ref(),
        "-fa".as_ref(),
        "off".as_ref(),
        "-ctk".as_ref(),
        "f32".as_ref(),
        "-ctv".as_ref(),
        "f32".as_ref(),
    ];
    let (ref_tokens, want) = llama_debug_logits(
        exe.to_str().expect("UTF-8 path"),
        tmp.path(),
        &p_str,
        &extra,
    );
    assert_eq!(
        ref_tokens, prompt,
        "{tag}: llama-debug tokenization mismatch"
    );
    assert_eq!(want.len(), VOCAB, "{tag}: llama-debug logit count");

    let all_logits = loaded
        .text_diffusion_logits_cpu(prompt)
        .expect("CPU bidirectional logits");
    assert_eq!(all_logits.len(), prompt.len() * VOCAB);
    let last_logits = &all_logits[(prompt.len() - 1) * VOCAB..prompt.len() * VOCAB];
    let err = max_abs_diff(&want, last_logits);
    let max_mag = want
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let rel = err / max_mag;
    println!(
        "{tag}: cpu-vs-llama-debug max |logit diff| = {err:e}, rel = {rel:e} (max_mag = {max_mag:.3})"
    );
    if is_rel {
        assert!(
            rel < tol,
            "{tag}: rel diff {rel:e} (abs {err:e}) exceeds tolerance {tol:e}"
        );
    } else {
        assert!(
            err < tol,
            "{tag}: max_abs_diff {err:e} exceeds tolerance {tol:e}"
        );
    }
}

#[test]
fn dream_split_and_fused_cpu_logits_match_llama_cpp() {
    check_llama_debug_parity(
        "dream-split-bias-tied",
        &dream_model(false, true, true),
        PROMPT_A,
        F32_ORACLE_MAX_ABS,
        false,
    );
    check_llama_debug_parity(
        "dream-fused-bias-untied",
        &dream_model(true, true, false),
        PROMPT_A,
        F32_ORACLE_MAX_ABS,
        false,
    );
}

#[test]
fn llada_cpu_logits_match_llama_cpp() {
    check_llama_debug_parity(
        "llada-f32",
        &llada_model(true),
        PROMPT_A,
        F32_ORACLE_MAX_ABS,
        false,
    );
}

#[test]
fn llada_moe_f32_and_q8_cpu_logits_match_llama_cpp() {
    check_llama_debug_parity(
        "llada-moe-f32",
        &llada_moe_model(false, 1.75),
        PROMPT_A,
        F32_ORACLE_MAX_ABS,
        false,
    );
    check_llama_debug_parity(
        "llada-moe-q8",
        &llada_moe_model(true, 1.75),
        PROMPT_A,
        Q8_ORACLE_MAX_REL,
        true,
    );
}

#[test]
fn bidirectional_attention_flows_future_tokens_back_to_position_zero() {
    for (tag, model) in [
        ("bidir-dream", dream_model(false, true, false)),
        ("bidir-llada", llada_model(false)),
        ("bidir-llada-moe", llada_moe_model(false, 1.25)),
    ] {
        let (_tmp, loaded) = load_model(tag, &model);
        let logits_a = loaded
            .text_diffusion_logits_cpu(PROMPT_A)
            .expect("logits A");
        let logits_b = loaded
            .text_diffusion_logits_cpu(PROMPT_B)
            .expect("logits B");
        // Under causal attention, token 0 is invariant to changes at position `len - 1`.
        // Under bidirectional diffusion attention (`AttnMask::Canvas { lo: 0 }`), row 0 must move.
        let row0_diff = max_abs_diff(&logits_a[..VOCAB], &logits_b[..VOCAB]);
        println!("{tag}: row-0 max |diff| when last token flips = {row0_diff:e}");
        assert!(
            row0_diff > MIN_ABLATION_SEP,
            "{tag}: row 0 did not react to last token ({row0_diff:e})"
        );
    }
}

#[test]
fn shifted_logits_vs_unshifted_and_unmasking_schedules() {
    // 1. Compare shifted (dream default) vs unshifted (llada default) predictions at mask positions.
    let (_tmp_d, dream) = load_model("ablation-dream", &dream_model(false, true, false));
    let mut dream_sess = CpuMaskedDiffusionSession::new();
    let seq = [PROMPT_A[0], PROMPT_A[1], MASK_TOKEN, MASK_TOKEN];
    let raw_logits = dream.text_diffusion_logits_cpu(&seq).expect("step logits");
    let row_pos2_shifted = &raw_logits[VOCAB..2 * VOCAB]; // pos 2 uses pos - 1 = 1
    let row_pos2_unshifted = &raw_logits[2 * VOCAB..3 * VOCAB]; // pos 2 uses pos 2
    assert!(
        max_abs_diff(row_pos2_shifted, row_pos2_unshifted) > MIN_ABLATION_SEP,
        "shifted vs unshifted logit rows must differ"
    );

    // Run masked diffusion generation under ConfidenceBased (TimestepBased), EntropyBased (BlockBased),
    // MarginBased, Origin, and remask_threshold > 0.
    for (name, alg, sched, shift, remask) in [
        (
            "dream-conf-ts",
            DiffusionAlgorithm::ConfidenceBased,
            DiffusionSchedule::TimestepBased,
            true,
            0.0,
        ),
        (
            "llada-ent-block",
            DiffusionAlgorithm::EntropyBased,
            DiffusionSchedule::BlockBased,
            false,
            0.0,
        ),
        (
            "llada-margin-remask",
            DiffusionAlgorithm::MarginBased,
            DiffusionSchedule::BlockBased,
            false,
            0.99,
        ),
        (
            "llada-origin",
            DiffusionAlgorithm::Origin,
            DiffusionSchedule::BlockBased,
            false,
            0.0,
        ),
    ] {
        dream_sess.reset();
        let params = MaskedDiffusionParams {
            steps: 6,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            mask_token_id: MASK_TOKEN,
            shift_logits: shift,
            algorithm: alg,
            schedule: sched,
            eps: 1e-3,
            block_length: 3,
            alg_temp: 0.0,
            seed: 42,
            remask_threshold: remask,
        };
        let mut observed_steps = Vec::new();
        let res = masked_diffusion_generate(
            &mut dream_sess,
            &dream,
            &PROMPT_A[..4],
            VOCAB,
            dream.config().eos_ids.as_slice(),
            &params,
            6,
            Some(&mut |sv| {
                observed_steps.push((
                    sv.block,
                    sv.step,
                    sv.accepted.iter().filter(|&&a| a).count(),
                ));
            }),
            None,
        )
        .unwrap_or_else(|e| panic!("{name} failed: {e:#}"));
        assert!(res.steps >= 1, "{name} ran 0 steps");
        assert!(!observed_steps.is_empty(), "{name} emitted no step views");
        assert!(
            res.tokens.iter().all(|&t| t != MASK_TOKEN),
            "{name} left mask tokens in output: {:?}",
            res.tokens
        );
    }

    // Also test TextDiffusionChat adapter end-to-end on llada.
    let (_tmp_l, llada) = load_model("chat-llada", &llada_model(false));
    let mut chat = TextDiffusionChat::new(llada);
    let mut streamed = String::new();
    let stats = chat
        .generate(&prompt_str(&PROMPT_A[..4]), 6, None, &mut |piece| {
            streamed.push_str(piece);
        })
        .expect("TextDiffusionChat generation succeeds on CPU");
    assert_eq!(stats.n_prompt, 4);
    assert!(stats.n_gen <= 6);
    assert_eq!(chat.device_name().as_deref(), Some("cpu"));
    assert!(!chat.supports_constraint());
}

#[test]
fn incompatible_modes_refuse_dream_llada_and_llada_moe() {
    for (tag, model) in [
        ("refuse-dream", dream_model(false, false, false)),
        ("refuse-llada", llada_model(false)),
        ("refuse-llada-moe", llada_moe_model(false, 1.0)),
    ] {
        let (_tmp, loaded) = load_model(tag, &model);
        for be in ["cpu", "vulkan", "metal"] {
            assert!(
                infr_llama::seam::refuse_unimplemented_arch_on(loaded.config(), be).is_ok(),
                "{tag} on {be}"
            );
        }
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(loaded.config(), "expert_parallel")
                .is_err(),
            "{tag} must refuse expert_parallel"
        );

        // Embeddings unsupported.
        let err = loaded
            .embed_ids(&PROMPT_A[..4])
            .expect_err("embed_ids must refuse text diffusion")
            .to_string();
        assert!(
            err.to_lowercase().contains("embed"),
            "{tag} embed err: {err}"
        );

        // Autoregressive generation unsupported.
        let err = loaded
            .generate_cpu(&prompt_str(&PROMPT_A[..2]), 4, None, |_| {})
            .expect_err("autoregressive generate_cpu must refuse text diffusion")
            .to_string();
        assert!(err.contains("autoregressive"), "{tag} ar err: {err}");
    }
}

#[cfg(any(vulkan_backend, metal_backend))]
fn load_model_default(tag: &str, model: &SyntheticModel, prof_ops: bool) -> (TempGguf, SeamModel) {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.prof.ops = prof_ops;
    let loaded =
        SeamModel::load_with(tmp.path(), None, Arc::new(cfg)).expect("synthetic model load");
    (tmp, loaded)
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dream_llada_and_llada_moe_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }

    for (tag, model, logit_tol, is_rel, check_gen) in [
        (
            "dream-split-bias-vk",
            dream_model(false, true, true),
            5.0e-3f32,
            false,
            true,
        ),
        (
            "dream-fused-bias-vk",
            dream_model(true, true, false),
            5.0e-3f32,
            false,
            false,
        ),
        ("llada-f32-vk", llada_model(true), 5.0e-3f32, false, true),
        (
            "llada-moe-f32-vk",
            llada_moe_model(false, 1.75),
            5.0e-3f32,
            false,
            true,
        ),
        (
            "llada-moe-q8-vk",
            llada_moe_model(true, 1.75),
            3.0e-2f32,
            true,
            true,
        ),
    ] {
        let (_tmp, loaded) = load_model_default(tag, &model, prof_ops);

        // 1. Raw bidirectional logits parity over the full sequence.
        let want = loaded
            .text_diffusion_logits_cpu(PROMPT_A)
            .expect("CPU bidirectional logits");
        let got = loaded
            .text_diffusion_logits_vulkan(PROMPT_A)
            .expect("Vulkan bidirectional logits");
        assert_eq!(got.len(), PROMPT_A.len() * VOCAB);
        let err = max_abs_diff(&want, &got);
        let max_mag = want
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let rel = err / max_mag;
        println!(
            "{tag} logits ({} tok): max |logit diff| = {err:e}, rel = {rel:e} (max_mag = {max_mag:.3})",
            PROMPT_A.len()
        );
        if is_rel {
            assert!(
                rel < logit_tol,
                "{tag}: Vulkan bidirectional logits rel diff {rel:e} (abs {err:e}) >= {logit_tol:e}"
            );
        } else {
            assert!(
                err < logit_tol,
                "{tag}: Vulkan bidirectional logits diverged from CPU ({err:e} >= {logit_tol:e})"
            );
        }

        // 2. Bidirectional flow on Vulkan: flipping the last token must move row 0.
        let got_b = loaded
            .text_diffusion_logits_vulkan(PROMPT_B)
            .expect("Vulkan bidirectional logits B");
        let row0_diff = max_abs_diff(&got[..VOCAB], &got_b[..VOCAB]);
        assert!(
            row0_diff > MIN_ABLATION_SEP,
            "{tag}: Vulkan row 0 did not react to last token ({row0_diff:e})"
        );

        // 3. Single-token edge case (exercises scalar fallback guard for Canvas { lo: 0 }).
        let want_1 = loaded
            .text_diffusion_logits_cpu(&PROMPT_A[..1])
            .expect("CPU 1-tok logits");
        let got_1 = loaded
            .text_diffusion_logits_vulkan(&PROMPT_A[..1])
            .expect("Vulkan 1-tok logits");
        let err_1 = max_abs_diff(&want_1, &got_1);
        let max_mag_1 = want_1
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let rel_1 = err_1 / max_mag_1;
        if is_rel {
            assert!(
                rel_1 < logit_tol,
                "{tag}: Vulkan 1-tok logits rel diff {rel_1:e} (abs {err_1:e}) >= {logit_tol:e}"
            );
        } else {
            assert!(
                err_1 < logit_tol,
                "{tag}: Vulkan 1-tok logits diverged ({err_1:e} >= {logit_tol:e})"
            );
        }

        // 4. End-to-end masked_diffusion_generate parity (persistent Vulkan session vs CPU).
        if check_gen {
            let mut params = MaskedDiffusionParams::for_config(loaded.config(), 6, 42);
            params.steps = 6;
            params.block_length = 3;
            params.temperature = 0.0;

            let mut cpu_sess = CpuMaskedDiffusionSession::new();
            let cpu_res = masked_diffusion_generate(
                &mut cpu_sess,
                &loaded,
                &PROMPT_A[..4],
                VOCAB,
                loaded.config().eos_ids.as_slice(),
                &params,
                6,
                None,
                None,
            )
            .expect("CPU masked_diffusion_generate");

            let mut vk_sess = VulkanMaskedDiffusionSession::new();
            let vk_res = masked_diffusion_generate(
                &mut vk_sess,
                &loaded,
                &PROMPT_A[..4],
                VOCAB,
                loaded.config().eos_ids.as_slice(),
                &params,
                6,
                None,
                None,
            )
            .expect("Vulkan masked_diffusion_generate");

            assert_eq!(
                vk_res.tokens, cpu_res.tokens,
                "{tag}: masked_diffusion_generate token mismatch (vk={:?}, cpu={:?})",
                vk_res.tokens, cpu_res.tokens
            );
            assert!(
                vk_sess.device_name().is_some(),
                "{tag}: Vulkan session reported no device_name"
            );
        }
    }

    // 5. End-to-end TextDiffusionChat::new_vulkan warmup + generate.
    let (_tmp, llada) = load_model_default("chat-llada-vk", &llada_model(false), prof_ops);
    let mut chat = TextDiffusionChat::new_vulkan(llada);
    chat.warmup().expect("Vulkan TextDiffusionChat warmup");
    let dev_name = chat
        .device_name()
        .expect("Vulkan TextDiffusionChat reports device name after warmup");
    assert_ne!(dev_name, "cpu");
    let mut streamed = String::new();
    let stats = chat
        .generate(&prompt_str(&PROMPT_A[..4]), 6, None, &mut |piece| {
            streamed.push_str(piece);
        })
        .expect("TextDiffusionChat generation succeeds on Vulkan");
    assert_eq!(stats.n_prompt, 4);
    assert!(stats.n_gen <= 6);
}

#[cfg(metal_backend)]
#[test]
fn dream_and_llada_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let prof_ops = infr_testkit::env_config().prof.ops;

    for (tag, model, logit_tol, check_gen) in [
        (
            "dream-split-bias-mtl",
            dream_model(false, true, true),
            5.0e-3f32,
            true,
        ),
        (
            "dream-fused-bias-mtl",
            dream_model(true, true, false),
            5.0e-3f32,
            false,
        ),
        ("llada-f32-mtl", llada_model(true), 5.0e-3f32, true),
    ] {
        let (_tmp, loaded) = load_model_default(tag, &model, prof_ops);

        // 1. Raw bidirectional logits parity over the full sequence.
        let want = loaded
            .text_diffusion_logits_cpu(PROMPT_A)
            .expect("CPU bidirectional logits");
        let got = loaded
            .text_diffusion_logits_metal(PROMPT_A)
            .expect("Metal bidirectional logits");
        assert_eq!(got.len(), PROMPT_A.len() * VOCAB);
        let err = max_abs_diff(&want, &got);
        println!(
            "{tag} logits ({} tok): max |logit diff| = {err:e}",
            PROMPT_A.len()
        );
        assert!(
            err < logit_tol,
            "{tag}: Metal bidirectional logits diverged from CPU ({err:e} >= {logit_tol:e})"
        );

        // 2. Bidirectional flow on Metal: flipping the last token must move row 0.
        let got_b = loaded
            .text_diffusion_logits_metal(PROMPT_B)
            .expect("Metal bidirectional logits B");
        let row0_diff = max_abs_diff(&got[..VOCAB], &got_b[..VOCAB]);
        assert!(
            row0_diff > MIN_ABLATION_SEP,
            "{tag}: Metal row 0 did not react to last token ({row0_diff:e})"
        );

        // 3. Single-token edge case.
        let want_1 = loaded
            .text_diffusion_logits_cpu(&PROMPT_A[..1])
            .expect("CPU 1-tok logits");
        let got_1 = loaded
            .text_diffusion_logits_metal(&PROMPT_A[..1])
            .expect("Metal 1-tok logits");
        let err_1 = max_abs_diff(&want_1, &got_1);
        assert!(
            err_1 < logit_tol,
            "{tag}: Metal 1-tok logits diverged ({err_1:e} >= {logit_tol:e})"
        );

        // 4. End-to-end masked_diffusion_generate parity + Metal kernel dispatch assertion.
        if check_gen {
            let mut params = MaskedDiffusionParams::for_config(loaded.config(), 6, 42);
            params.steps = 6;
            params.block_length = 3;
            params.temperature = 0.0;

            let mut cpu_sess = CpuMaskedDiffusionSession::new();
            let cpu_res = masked_diffusion_generate(
                &mut cpu_sess,
                &loaded,
                &PROMPT_A[..4],
                VOCAB,
                loaded.config().eos_ids.as_slice(),
                &params,
                6,
                None,
                None,
            )
            .expect("CPU masked_diffusion_generate");

            let mut mtl_sess = MetalMaskedDiffusionSession::new();
            mtl_sess
                .observe_dispatches(&loaded, true)
                .expect("Metal dispatch observation");
            let mtl_res = masked_diffusion_generate(
                &mut mtl_sess,
                &loaded,
                &PROMPT_A[..4],
                VOCAB,
                loaded.config().eos_ids.as_slice(),
                &params,
                6,
                None,
                None,
            )
            .expect("Metal masked_diffusion_generate");

            let kernels = mtl_sess.dispatched_kernel_names();
            assert!(
                kernels.iter().any(|k| k.starts_with("attention_canvas")),
                "{tag}: expected Metal bidirectional canvas kernel, got {kernels:?}"
            );
            assert!(
                kernels.iter().any(|k| k.starts_with("linear")),
                "{tag}: expected Metal linear kernel, got {kernels:?}"
            );
            assert_eq!(
                mtl_res.tokens, cpu_res.tokens,
                "{tag}: masked_diffusion_generate token mismatch (mtl={:?}, cpu={:?})",
                mtl_res.tokens, cpu_res.tokens
            );
            assert!(
                mtl_sess.device_name().is_some(),
                "{tag}: Metal session reported no device_name"
            );
        }
    }

    // 5. End-to-end TextDiffusionChat::new_metal warmup + generate.
    let (_tmp, llada) = load_model_default("chat-llada-mtl", &llada_model(false), prof_ops);
    let mut chat = TextDiffusionChat::new_metal(llada);
    chat.warmup().expect("Metal TextDiffusionChat warmup");
    let dev_name = chat
        .device_name()
        .expect("Metal TextDiffusionChat reports device name after warmup");
    assert_ne!(dev_name, "cpu");
    let mut streamed = String::new();
    let stats = chat
        .generate(&prompt_str(&PROMPT_A[..4]), 6, None, &mut |piece| {
            streamed.push_str(piece);
        })
        .expect("TextDiffusionChat generation succeeds on Metal");
    assert_eq!(stats.n_prompt, 4);
    assert!(stats.n_gen <= 6);
}
