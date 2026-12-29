//! Synthetic-GGUF parity and feature-ablation harness for `hy_v4_flash` (Tencent Hy4-Flash):
//! hybrid SWA + sparse MLA with per-layer head counts, sandwich norms (`post_attention_norm` and
//! `post_ffw_norm`), independent Hyper-Connections (iHC), LatentMoE (`ffn_routed_down`/`up`),
//! `IndexPool` pooled sparse indexer (`kpool`, `kpool_select_tail`), optional IMROPE
//! `rope.dimension_sections`, and Engram PLE n-gram lookup tables with dead-token masking.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_hy_v4_flash
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_hy_v4_flash -- --ignored \
//!     synthetic_hy_v4_flash_regenerate_llama_cpp_fixtures
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, token_text};
use std::fmt::Write as _;

const N_LAYER: usize = 4;
const DENSE_LEAD: usize = 1;
const NE: usize = 64;
const N_HEAD_SWA: usize = 4;
const N_HEAD_FULL: usize = 2;
const Q_LORA_RANK: usize = 24;
const KV_LORA_RANK: usize = 16;
const QK_ROPE_DIM: usize = 6;
const KEY_LENGTH_MLA: usize = 22;
const QK_NOPE_DIM: usize = KEY_LENGTH_MLA - QK_ROPE_DIM;
const VALUE_LENGTH_MLA: usize = 14;
const NFF: usize = 96;
const EXPERT_LATENT_LENGTH: usize = 32;
const NFF_EXP: usize = 32;
const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const N_SHARED: usize = 2;
const NFF_SHEXP: usize = NFF_EXP * N_SHARED;
const HC_MULT: usize = 3;
const HC_EPS: f32 = 0.05;
const HC_MAGNITUDE: f32 = 1.75;
const SWA_WINDOW: usize = 4;
const IX_N_HEAD: usize = 2;
const IX_KEY_LEN: usize = 12;
const IX_TOP_K: usize = 4;
const KPOOL: usize = 2;
const SWIGLU_CLAMP: f32 = 0.5;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 10_000.0;
const ROPE_THETA_SWA: f32 = 5_000.0;
const RMS_EPS: f32 = 1.0e-6;

const PLE_NGRAM: usize = 3;
const PLE_HEADS_PER_NGRAM: usize = 2;
const PLE_HEAD_COUNT: usize = (PLE_NGRAM - 1) * PLE_HEADS_PER_NGRAM;
const PLE_HEAD_DIM: usize = 8;
const PLE_ROWS: usize = 40;
const DEAD_TOKEN: u32 = 13;

// Layer 0: SWA + Dense + Engram 0; Layer 1: Sparse IndexPool + LatentMoE;
// Layer 2: SWA + LatentMoE; Layer 3: Sparse IndexPool + LatentMoE + Engram 1.
const SWA_LAYERS: [bool; N_LAYER] = [true, false, true, false];
const HEAD_COUNTS: [u32; N_LAYER] = [
    N_HEAD_SWA as u32,
    N_HEAD_FULL as u32,
    N_HEAD_SWA as u32,
    N_HEAD_FULL as u32,
];
const PLE_LAYERS: [u32; 2] = [0, 3];

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, DEAD_TOKEN, 27, 8, 61, 19, 44, 7, 15];
const ORACLE_MAX_ABS: f32 = 1.0e-4;
const MOVE_MIN_ABS: f32 = 1.0e-3;
const ORACLE_KV: &str = "f32";

const TAIL_FIXTURES: [(&[u32], &str); 2] = [
    (
        SHORT_PROMPT,
        "tests/fixtures/synthetic_hy_v4_flash_short_llama_cpp.txt",
    ),
    (
        LONG_PROMPT,
        "tests/fixtures/synthetic_hy_v4_flash_llama_cpp.txt",
    ),
];
const IMROPE_FIXTURE: &str = "tests/fixtures/synthetic_hy_v4_flash_imrope_llama_cpp.txt";

fn varied_vec(n: usize, phase: usize, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| amp * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    varied_vec(n, phase, 0.25)
        .into_iter()
        .map(|v| 0.75 + v)
        .collect()
}

fn token_map() -> Vec<i32> {
    (0..VOCAB as i32)
        .map(|id| {
            if id == DEAD_TOKEN as i32 {
                -1
            } else {
                id * 3 + 5
            }
        })
        .collect()
}

fn hy_v4_flash_model(select_tail: bool, with_mrope: bool, with_engram: bool) -> SyntheticModel {
    let k = |key: &str| format!("hy_v4_flash.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("hy_v4_flash".to_string()),
        ),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("leading_dense_block_count", DENSE_LEAD),
        (
            k("attention.head_count"),
            Meta::U32Arr(HEAD_COUNTS.to_vec()),
        ),
        u("attention.head_count_kv", 1),
        u("attention.key_length", KV_LORA_RANK + QK_ROPE_DIM),
        u("attention.value_length", KV_LORA_RANK),
        u("attention.q_lora_rank", Q_LORA_RANK),
        u("attention.kv_lora_rank", KV_LORA_RANK),
        u("attention.key_length_mla", KEY_LENGTH_MLA),
        u("attention.value_length_mla", VALUE_LENGTH_MLA),
        u("attention.key_length_mla_swa", KEY_LENGTH_MLA),
        u("attention.value_length_mla_swa", VALUE_LENGTH_MLA),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("attention.sliding_window", SWA_WINDOW),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(SWA_LAYERS.to_vec()),
        ),
        u("rope.dimension_count", QK_ROPE_DIM),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("rope.freq_base_swa"), Meta::F32(ROPE_THETA_SWA)),
        u("attention.indexer.head_count", IX_N_HEAD),
        u("attention.indexer.key_length", IX_KEY_LEN),
        u("attention.indexer.top_k", IX_TOP_K),
        u("attention.indexer.kpool", KPOOL),
        (
            k("attention.indexer.kpool_select_tail"),
            Meta::Bool(select_tail),
        ),
        (
            k("attention.indexer.types"),
            Meta::U32Arr(SWA_LAYERS.iter().map(|&s| u32::from(!s)).collect()),
        ),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_latent_length", EXPERT_LATENT_LENGTH),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_count", N_SHARED),
        (k("expert_weights_norm"), Meta::Bool(true)),
        (k("expert_weights_scale"), Meta::F32(1.25)),
        u("expert_gating_func", 2),
        (k("swiglu_clamp_exp"), Meta::F32(SWIGLU_CLAMP)),
        u("hyper_connection.count", HC_MULT),
        (k("hyper_connection.epsilon"), Meta::F32(HC_EPS)),
        (k("hyper_connection.magnitude"), Meta::F32(HC_MAGNITUDE)),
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

    if with_mrope {
        meta.push((k("rope.dimension_sections"), Meta::I32Arr(vec![1, 1, 1, 0])));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
        TensorSpec::new(
            "output_hc_fn.weight",
            vec![HC_MULT * NE, HC_MULT],
            Fill::Rand(0.25),
        ),
        TensorSpec::new(
            "output_hc_base.weight",
            vec![HC_MULT],
            Fill::Exact(varied_vec(HC_MULT, 1, 0.3)),
        ),
        TensorSpec::new("output_hc_scale.weight", vec![1], Fill::Exact(vec![0.85])),
    ];

    if with_engram {
        meta.extend([
            (k("ple.layers"), Meta::U32Arr(PLE_LAYERS.to_vec())),
            u("ple.ngram_size", PLE_NGRAM),
            u("ple.heads_per_ngram", PLE_HEADS_PER_NGRAM),
            u("embedding_length_per_layer_input", PLE_HEAD_DIM),
            (
                k("ple.layer_multipliers"),
                Meta::U64Arr(vec![101, 203, 307, 409, 503, 607]),
            ),
            (
                k("ple.head_offsets"),
                Meta::U64Arr(vec![0, 5, 10, 15, 20, 25, 30, 35]),
            ),
            (
                k("ple.head_vocab_sizes"),
                Meta::U64Arr(vec![5, 5, 5, 5, 5, 5, 5, 5]),
            ),
            u("engram.pad_token_id", 0),
            (k("engram.token_map"), Meta::I32Arr(token_map())),
        ]);
        tensors.push(TensorSpec::new(
            "per_layer_token_embd.weight",
            vec![PLE_HEAD_DIM, PLE_ROWS],
            Fill::Rand(0.7),
        ));
    }

    for (l, &is_swa) in SWA_LAYERS.iter().enumerate() {
        let nh = HEAD_COUNTS[l] as usize;
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t(
            "attn_sinks.weight",
            vec![nh],
            Fill::Exact(varied_vec(nh, l + 3, 0.6)),
        );
        t("attn_q_a.weight", vec![NE, Q_LORA_RANK], Fill::Rand(0.35));
        t(
            "attn_q_a_norm.weight",
            vec![Q_LORA_RANK],
            Fill::Exact(varied_gain(Q_LORA_RANK, l * 2 + 1)),
        );
        t(
            "attn_q_b.weight",
            vec![Q_LORA_RANK, nh * KEY_LENGTH_MLA],
            Fill::Rand(0.35),
        );
        t(
            "attn_kv_a_mqa.weight",
            vec![NE, KV_LORA_RANK + QK_ROPE_DIM],
            Fill::Rand(0.35),
        );
        t(
            "attn_kv_a_norm.weight",
            vec![KV_LORA_RANK],
            Fill::Exact(varied_gain(KV_LORA_RANK, l * 2 + 3)),
        );
        t(
            "attn_k_b.weight",
            vec![QK_NOPE_DIM, KV_LORA_RANK, nh],
            Fill::Rand(0.3),
        );
        t(
            "attn_v_b.weight",
            vec![KV_LORA_RANK, VALUE_LENGTH_MLA, nh],
            Fill::Rand(0.3),
        );
        t(
            "attn_output.weight",
            vec![nh * VALUE_LENGTH_MLA, NE],
            Fill::Rand(0.3),
        );
        t(
            "attn_gate.weight",
            vec![NE, nh * VALUE_LENGTH_MLA],
            Fill::Rand(0.45),
        );
        t(
            "post_attention_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 5 + 2)),
        );

        if !is_swa {
            t(
                "indexer.attn_q_b.weight",
                vec![Q_LORA_RANK, IX_N_HEAD * IX_KEY_LEN],
                Fill::Rand(0.35),
            );
            t(
                "indexer.attn_k.weight",
                vec![NE, IX_KEY_LEN],
                Fill::Rand(0.35),
            );
            t(
                "indexer.k_norm.weight",
                vec![IX_KEY_LEN],
                Fill::Exact(varied_gain(IX_KEY_LEN, l * 3 + 2)),
            );
            t(
                "indexer_compressor_value.weight",
                vec![IX_KEY_LEN, IX_KEY_LEN],
                Fill::Rand(0.4),
            );
            t(
                "indexer_compressor_gate.weight",
                vec![IX_KEY_LEN, IX_KEY_LEN],
                Fill::Rand(0.45),
            );
            t(
                "indexer_compressor_ape.weight",
                vec![IX_KEY_LEN, KPOOL],
                Fill::Exact(varied_vec(IX_KEY_LEN * KPOOL, l * 7 + 1, 0.5)),
            );
            t(
                "indexer_compressor_norm.weight",
                vec![IX_KEY_LEN],
                Fill::Exact(varied_gain(IX_KEY_LEN, l * 4 + 1)),
            );
            t("indexer.proj.weight", vec![NE, IX_N_HEAD], Fill::Rand(0.4));
        }

        if with_engram && PLE_LAYERS.contains(&(l as u32)) {
            t(
                "engram_kv.weight",
                vec![PLE_HEAD_COUNT * PLE_HEAD_DIM, NE * (HC_MULT + 1)],
                Fill::Rand(0.5),
            );
            t(
                "engram_kv_b.weight",
                vec![NE, HC_MULT + 1],
                Fill::Exact(varied_vec(NE * (HC_MULT + 1), l * 3 + 5, 0.25)),
            );
            t("engram_gate.weight", vec![NE, HC_MULT], Fill::Rand(0.6));
            t(
                "engram_lookup_norm.weight",
                vec![PLE_HEAD_DIM, PLE_HEAD_COUNT],
                Fill::Exact(varied_gain(PLE_HEAD_DIM * PLE_HEAD_COUNT, l + 9)),
            );
            t(
                "engram_pre_gamma.weight",
                vec![NE],
                Fill::Exact(varied_gain(NE, l * 2 + 7)),
            );
            t(
                "engram_hc_scale.weight",
                vec![NE, HC_MULT],
                Fill::Exact(varied_vec(NE * HC_MULT, l * 5 + 3, 0.35)),
            );
        }

        t(
            "hc_attn_fn.weight",
            vec![HC_MULT * NE, 2 * HC_MULT],
            Fill::Rand(0.25),
        );
        t(
            "hc_attn_base.weight",
            vec![2 * HC_MULT],
            Fill::Exact(varied_vec(2 * HC_MULT, l + 1, 0.3)),
        );
        t("hc_attn_scale.weight", vec![2], Fill::Exact(vec![0.7, 1.3]));
        t(
            "hc_ffn_fn.weight",
            vec![HC_MULT * NE, 2 * HC_MULT],
            Fill::Rand(0.25),
        );
        t(
            "hc_ffn_base.weight",
            vec![2 * HC_MULT],
            Fill::Exact(varied_vec(2 * HC_MULT, l + 4, 0.3)),
        );
        t("hc_ffn_scale.weight", vec![2], Fill::Exact(vec![1.1, 0.8]));

        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if l < DENSE_LEAD {
            t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.4));
            t("ffn_up.weight", vec![NE, NFF], Fill::Rand(0.4));
            t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.25));
        } else {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.6));
            t(
                "exp_probs_b.bias",
                vec![N_EXPERT],
                Fill::Exact(varied_vec(N_EXPERT, l * 3 + 2, 0.35)),
            );
            t(
                "ffn_routed_down.weight",
                vec![NE, EXPERT_LATENT_LENGTH],
                Fill::Rand(0.4),
            );
            t(
                "ffn_routed_up.weight",
                vec![EXPERT_LATENT_LENGTH, NE],
                Fill::Rand(0.35),
            );
            t(
                "ffn_gate_exps.weight",
                vec![EXPERT_LATENT_LENGTH, NFF_EXP, N_EXPERT],
                Fill::Rand(0.55),
            );
            t(
                "ffn_up_exps.weight",
                vec![EXPERT_LATENT_LENGTH, NFF_EXP, N_EXPERT],
                Fill::Rand(0.55),
            );
            t(
                "ffn_down_exps.weight",
                vec![NFF_EXP, EXPERT_LATENT_LENGTH, N_EXPERT],
                Fill::Rand(0.25),
            );
            t(
                "ffn_gate_shexp.weight",
                vec![NE, NFF_SHEXP],
                Fill::Rand(0.25),
            );
            t("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(0.25));
            t(
                "ffn_down_shexp.weight",
                vec![NFF_SHEXP, NE],
                Fill::Rand(0.2),
            );
        }
        t(
            "post_ffw_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 6 + 3)),
        );
    }

    SyntheticModel { meta, tensors }
}

fn hy_v4_flash_q8_model() -> SyntheticModel {
    let mut model = hy_v4_flash_model(true, false, true);
    for t in &mut model.tensors {
        if t.name.ends_with("_exps.weight") {
            t.fill = Fill::Quant(DType::Q8_0);
        }
    }
    model
}

fn kv_config(kv: &str) -> infr_llama::EngineConfig {
    let mut cfg = infr_testkit::env_device_config();
    let dt = infr_core::budget::parse_kv_dtype(kv).expect("a KV format name");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    cfg
}

fn load(tmp: &TempGguf, kv: &str) -> anyhow::Result<infr_llama::SeamModel> {
    infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(kv_config(kv)))
}

fn cpu_logits(tag: &str, model: &SyntheticModel, prompt: &[u32]) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load(&tmp, ORACLE_KV)
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

#[test]
fn synthetic_hy_v4_flash_cpu_matches_llama_cpp_across_modes() {
    let base = hy_v4_flash_model(true, false, true);
    let base_tmp = TempGguf::write("hyv4flash-parity", &base);
    let base_loaded = load(&base_tmp, ORACLE_KV).expect("hy_v4_flash load");
    for (prompt, fixture) in TAIL_FIXTURES {
        let (want_tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(want_tokens, prompt);
        let got = base_loaded
            .prefill_logits_cpu(prompt)
            .expect("cpu tail prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic hy_v4_flash tail=true, prompt len {}, max |logit diff| vs llama.cpp: {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "hy_v4_flash diverges from llama.cpp at {} tokens: {err:e}",
            prompt.len()
        );
    }

    let imrope = hy_v4_flash_model(true, true, true);
    let (want_tokens, want) = llama_fixture::read_oracle_fixture(IMROPE_FIXTURE);
    assert_eq!(want_tokens, LONG_PROMPT);
    let got_imrope = cpu_logits("hyv4flash-imrope-parity", &imrope, LONG_PROMPT);
    let err = max_abs_diff(&want, &got_imrope);
    println!(
        "synthetic hy_v4_flash IMROPE sections, prompt len {}, max |logit diff| vs llama.cpp: {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "hy_v4_flash (IMROPE sections) diverges from llama.cpp: {err:e}"
    );

    let got_text = base_loaded
        .prefill_logits_cpu(LONG_PROMPT)
        .expect("cpu text-only prefill");
    let text_vs_imrope = max_abs_diff(&got_text, &got_imrope);
    println!(
        "synthetic hy_v4_flash text-only vs IMROPE sections: max |logit diff| {text_vs_imrope:e}"
    );
    assert!(
        text_vs_imrope < 1.0e-5,
        "IMROPE text-only logits drifted from plain RoPE by {text_vs_imrope:e}"
    );
}

#[test]
fn synthetic_hy_v4_flash_planted_ablations_move_logits() {
    let base = hy_v4_flash_model(true, false, true);
    let want = cpu_logits("hyv4flash-ablate-base", &base, LONG_PROMPT);

    let mut narrow_swa = hy_v4_flash_model(true, false, true);
    for (k, v) in &mut narrow_swa.meta {
        if k == "hy_v4_flash.attention.sliding_window" {
            *v = Meta::U32(2);
        }
    }
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4flash-ablate-swa", &narrow_swa, LONG_PROMPT),
    );
    println!("synthetic hy_v4_flash ablation SWA window: max|Δ| {diff:e}");
    assert!(
        diff > MOVE_MIN_ABS,
        "SWA window moved logits by only {diff:e}"
    );

    let notail = hy_v4_flash_model(false, false, true);
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4flash-ablate-kpool", &notail, LONG_PROMPT),
    );
    println!("synthetic hy_v4_flash ablation IndexPool tail: max|Δ| {diff:e}");
    assert!(
        diff > MOVE_MIN_ABS,
        "IndexPool moved logits by only {diff:e}"
    );

    let mut flat_latent = hy_v4_flash_model(true, false, true);
    for t in &mut flat_latent.tensors {
        if t.name.ends_with("ffn_routed_down.weight") {
            t.fill = Fill::Exact(vec![0.0; t.numel()]);
        }
    }
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4flash-ablate-latent-moe", &flat_latent, LONG_PROMPT),
    );
    println!("synthetic hy_v4_flash ablation LatentMoE: max|Δ| {diff:e}");
    assert!(
        diff > MOVE_MIN_ABS,
        "LatentMoE moved logits by only {diff:e}"
    );

    let mut flat_sandwich = hy_v4_flash_model(true, false, true);
    for t in &mut flat_sandwich.tensors {
        if t.name.ends_with("post_attention_norm.weight")
            || t.name.ends_with("post_ffw_norm.weight")
        {
            t.fill = Fill::Exact(vec![1.0; t.numel()]);
        }
    }
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4flash-ablate-sandwich", &flat_sandwich, LONG_PROMPT),
    );
    println!("synthetic hy_v4_flash ablation sandwich norms: max|Δ| {diff:e}");
    assert!(
        diff > MOVE_MIN_ABS,
        "sandwich norms moved logits by only {diff:e}"
    );

    let no_engram = hy_v4_flash_model(true, false, false);
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4flash-ablate-engram", &no_engram, LONG_PROMPT),
    );
    println!("synthetic hy_v4_flash ablation Engram: max|Δ| {diff:e}");
    assert!(diff > MOVE_MIN_ABS, "Engram moved logits by only {diff:e}");

    let mut unmasked_dead = hy_v4_flash_model(true, false, true);
    for (k, v) in &mut unmasked_dead.meta {
        if k == "hy_v4_flash.engram.token_map" {
            let mut m = token_map();
            m[DEAD_TOKEN as usize] = 0;
            *v = Meta::I32Arr(m);
        }
    }
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4flash-ablate-dead-mask", &unmasked_dead, LONG_PROMPT),
    );
    println!("synthetic hy_v4_flash ablation dead-token mask: max|Δ| {diff:e}");
    assert!(
        diff > MOVE_MIN_ABS,
        "dead-token mask moved logits by only {diff:e}"
    );
}

#[test]
fn synthetic_hy_v4_flash_cpu_rows_give_the_same_bits_in_any_chunks() {
    let mut model = hy_v4_flash_q8_model();
    for (k, v) in &mut model.meta {
        if k == "tokenizer.ggml.eos_token_id" {
            *v = Meta::U32(VOCAB as u32);
        }
    }
    let tmp = TempGguf::write("hyv4flash-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic hy_v4_flash",
        &load_fn,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[test]
fn synthetic_hy_v4_flash_refuses_metal_and_ep_backends() {
    let model = hy_v4_flash_model(true, false, true);
    let tmp = TempGguf::write("hyv4flash-refuse", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("cpu load");
    let metal_err = loaded
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            SHORT_PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("Metal must refuse hy_v4_flash")
        .to_string();
    assert!(
        metal_err.contains("not yet implemented") || metal_err.contains("macOS only"),
        "{metal_err}"
    );
    let ep_err = loaded
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse hy_v4_flash")
        .to_string();
    assert!(
        ep_err.contains("hy_v4_flash") && ep_err.contains("not yet implemented"),
        "{ep_err}"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_hy_v4_flash_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, DEAD_TOKEN, 25, 33];
    for (tag, model, bound, is_quant) in [
        (
            "hyv4flash-tail-f32-vk",
            hy_v4_flash_model(true, false, true),
            2.0e-3f32,
            false,
        ),
        (
            "hyv4flash-notail-f32-vk",
            hy_v4_flash_model(false, false, true),
            2.0e-3f32,
            false,
        ),
        (
            "hyv4flash-imrope-f32-vk",
            hy_v4_flash_model(true, true, true),
            2.0e-3f32,
            false,
        ),
        ("hyv4flash-q8-vk", hy_v4_flash_q8_model(), 5.0e-3f32, true),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, "f16").expect("hy_v4_flash Vulkan load");
        if !is_quant {
            for prompt in [SHORT_PROMPT, LONG_PROMPT] {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
                println!(
                    "{tag} prefill ({} tok): max |logit diff| {err:e}",
                    prompt.len()
                );
                assert!(
                    err < bound,
                    "{tag} prefill ({} tok) diverges on Vulkan: {err:e} (bound {bound:e})",
                    prompt.len()
                );
            }
        }
        let cpu_on = if is_quant {
            infr_llama::seam::ForcedOn::CpuReference
        } else {
            infr_llama::seam::ForcedOn::Cpu
        };
        let cpu_f = loaded
            .forced_logits(
                cpu_on,
                |_| {},
                LONG_PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                None,
                |step, _| decode_tokens[step],
            )
            .expect("cpu forced_logits");
        let vk_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Vulkan,
                |c| {
                    c.prof.ops = prof_ops;
                },
                LONG_PROMPT,
                decode_tokens.len(),
                infr_llama::seam::PrefillHead::All,
                cpu_f.routing.as_ref(),
                |step, _| decode_tokens[step],
            )
            .expect("vulkan forced_logits");
        let err = max_abs_diff(&cpu_f.logits, &vk_f.logits);
        let mag = cpu_f
            .logits
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1.0);
        let rel = err / mag;
        println!(
            "{tag} prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            assert!(
                rel < bound,
                "{tag} prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "{tag} prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_hy_v4_flash_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let version = llama_cpp_version(&exe);
    let args: [&std::ffi::OsStr; 8] = [
        "--cache-type-k".as_ref(),
        ORACLE_KV.as_ref(),
        "--cache-type-v".as_ref(),
        ORACLE_KV.as_ref(),
        "--flash-attn".as_ref(),
        "off".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
    ];
    let mut cases: Vec<(&str, SyntheticModel, &[u32], &str)> = vec![(
        "imrope",
        hy_v4_flash_model(true, true, true),
        LONG_PROMPT,
        IMROPE_FIXTURE,
    )];
    for &(prompt, fixture) in &TAIL_FIXTURES {
        cases.push((
            "tail=true",
            hy_v4_flash_model(true, false, true),
            prompt,
            fixture,
        ));
    }

    for (tag, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(&format!("hyv4flash-oracle-regen-{tag}"), &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("hyv4flash-regen-cpu-{tag}"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic hy_v4_flash ({tag}) of synthetic_hy_v4_flash.rs\n\
             # at the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_hy_v4_flash -- --ignored \\\n\
             #   synthetic_hy_v4_flash_regenerate_llama_cpp_fixtures\n\
             # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \\\n\
             #   --logits-output-dir <dir> --cache-type-k f32 --cache-type-v f32 --flash-attn off \\\n\
             #   --device none\n\
             # infr CPU at generation: max |logit diff| {:e}\n\
             # tokens: {}\n",
            max_abs_diff(&ours, &logits),
            tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        );
        for v in &logits {
            writeln!(out, "{v:e}").expect("write into a String");
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
        if let Some(written) = write_or_compare_fixture(&path, &out) {
            println!("wrote {}", written.display());
        }
    }
}

/// Adding a trailing `hy_v4_flash` NextN block (`nextn_predict_layers = 1`, `block_count = N + 1`,
/// plus `blk.{N}.nextn.*` and sparse-layer tensors) leaves the trunk logits bit-for-bit identical
/// to the header-only export, and requesting MTP draft execution refuses `hy_v4_flash` by name.
#[test]
fn hy_v4_flash_nextn_tensors_are_skipped_by_trunk_and_draft_is_refused_by_name() {
    let base_model = hy_v4_flash_model(true, false, true);
    let base_logits = cpu_logits("hyv4flash-nextn-base", &base_model, LONG_PROMPT);

    let mut with_nextn = hy_v4_flash_model(true, false, true);
    for (k, v) in &mut with_nextn.meta {
        match k.as_str() {
            "hy_v4_flash.block_count" => *v = Meta::U32((N_LAYER + 1) as u32),
            "hy_v4_flash.attention.sliding_window_pattern" => match v {
                Meta::U32Arr(arr) => arr.push(0),
                Meta::BoolArr(arr) => arr.push(false),
                _ => {}
            },
            "hy_v4_flash.attention.head_count" => {
                if let Meta::U32Arr(arr) = v {
                    arr.push(N_HEAD_FULL as u32);
                }
            }
            "hy_v4_flash.attention.indexer.types" => {
                if let Meta::U32Arr(arr) = v {
                    arr.push(1);
                }
            }
            _ => {}
        }
    }
    with_nextn
        .meta
        .push(("hy_v4_flash.nextn_predict_layers".into(), Meta::U32(1)));

    let nextn_il = N_LAYER;
    let p = |n: &str| format!("blk.{nextn_il}.{n}");
    for (name, shape) in [
        (p("nextn.enorm.weight"), vec![NE]),
        (p("nextn.hnorm.weight"), vec![NE]),
        (p("nextn.eh_proj.weight"), vec![2 * NE, NE]),
        (p("nextn.shared_head_norm.weight"), vec![NE]),
        (p("attn_norm.weight"), vec![NE]),
        (p("attn_q_a.weight"), vec![NE, Q_LORA_RANK]),
        (
            p("attn_kv_a_mqa.weight"),
            vec![NE, KV_LORA_RANK + QK_ROPE_DIM],
        ),
        (p("ffn_norm.weight"), vec![NE]),
    ] {
        let len: usize = shape.iter().product();
        with_nextn
            .tensors
            .push(TensorSpec::new(name, shape, Fill::Exact(vec![0.125; len])));
    }

    let nextn_logits = cpu_logits("hyv4flash-nextn-with", &with_nextn, LONG_PROMPT);
    assert_eq!(
        base_logits, nextn_logits,
        "hy_v4_flash trunk logits must be bit-for-bit identical with and without NextN tensors"
    );

    let tmp = TempGguf::write("hyv4flash-nextn-refuse", &with_nextn);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open gguf");
    let cfg = infr_llama::Config::from_gguf(&g).expect("parse hy_v4_flash with NextN");
    assert_eq!(cfg.n_layer, N_LAYER);
    assert_eq!(cfg.n_layer_nextn, 1);
    let err = infr_llama::mtp::load_mtp_head(&g, &cfg)
        .map(drop)
        .expect_err("hy_v4_flash MTP draft must be refused by name")
        .to_string();
    assert!(
        err.contains("hy_v4_flash"),
        "expected hy_v4_flash refusal by name, got: {err}"
    );
}
