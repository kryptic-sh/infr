//! Synthetic-GGUF parity and feature-ablation harness for `deepseek41` (DeepSeek-V4.1):
//! single-pass mHC without `output_hc_*`, shared KV and lightning-indexer source layers
//! (`compress_ratios` in `{0, 1, 2}`), two-stage candidate-block indexer selection, optional
//! Engram PLE n-gram hash modules with dead-token masking, and CPU-only backend enforcement.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_deepseek41
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_deepseek41 -- --ignored \
//!     synthetic_deepseek41_regenerate_llama_cpp_fixtures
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

const N_LAYER: usize = 5;
const NE: usize = 64;
const N_HEAD: usize = 4;
const HD: usize = 16;
const ROPE_DIM: usize = 8;
const Q_LORA_RANK: usize = 16;
const O_GROUP_COUNT: usize = 2;
const O_LORA_RANK: usize = 8;
const HC_MULT: usize = 4;
const HC_SINKHORN: usize = 5;
const HC_EPS: f32 = 1.0e-6;
const WINDOW: usize = 4;
const ROPE_THETA: f32 = 10_000.0;
const COMPRESS_ROPE_THETA: f32 = 20_000.0;
const RMS_EPS: f32 = 1.0e-5;
const NORM_EPS: f32 = 1.0e-6;

const IX_N_HEAD: usize = 8;
const IX_HEAD_SIZE: usize = 64;
const IX_TOP_K: usize = 3;
const CAND_SRC: i32 = 2;
const CAND_TOP_K_BLOCKS: usize = 2;
const CAND_BLOCK_SIZE: usize = 2;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const NFF_EXP: usize = 32;
const N_SHARED: usize = 1;
const EXPERT_WEIGHTS_SCALE: f32 = 0.75;
const VOCAB: usize = 64;

const PLE_NGRAM: usize = 3;
const PLE_HEADS_PER_NGRAM: usize = 2;
const PLE_HEAD_COUNT: usize = (PLE_NGRAM - 1) * PLE_HEADS_PER_NGRAM;
const PLE_HEAD_DIM: usize = 8;
const PLE_ROWS: usize = 40;
const DEAD_TOKEN: u32 = 13;

// Ratios cover 0, 1, and 2: layer 0 has ratio 1 (direct KV+idx source + Engram 0), layer 1 has
// ratio 0 (raw window), layer 2 has ratio 2 (KV+idx source + candidate source), layer 3 shares
// both KV and idx from layer 2 (+ Engram 1), layer 4 shares KV from layer 2 and runs its own
// indexer consuming candidate blocks from layer 2.
const RATIOS: [i32; N_LAYER] = [1, 0, 2, 2, 2];
const KV_SOURCES: [u32; 2] = [0, 2];
const IX_SOURCES: [u32; 3] = [0, 2, 4];
const PLE_LAYERS: [u32; 2] = [0, 3];

const SHORT_PROMPT: &[u32] = &[3];
const MID_PROMPT: &[u32] = &[3, 11, 5, 40];
const LONG_PROMPT: &[u32] = &[
    3, 11, 5, 40, DEAD_TOKEN, 27, 8, 61, 19, 44, 7, 15, 31, 22, 9,
];
const PROMPTS: [&[u32]; 3] = [SHORT_PROMPT, MID_PROMPT, LONG_PROMPT];
const ORACLE_FIXTURES: [&str; 3] = [
    "tests/fixtures/synthetic_deepseek41_short_llama_cpp.txt",
    "tests/fixtures/synthetic_deepseek41_mid_llama_cpp.txt",
    "tests/fixtures/synthetic_deepseek41_llama_cpp.txt",
];
const ORACLE_MAX_ABS: f32 = 1.0e-4;
const MOVE_MIN_ABS: f32 = 1.0e-3;
const ORACLE_KV: &str = "f32";

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.7 + 0.2 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn hc_scale_vals() -> Vec<f32> {
    vec![0.35, 0.45, 0.55]
}

fn hc_base_vals(phase: usize) -> Vec<f32> {
    let n = (2 + HC_MULT) * HC_MULT;
    (0..n)
        .map(|i| (((i * 5 + phase) % 9) as f32 - 4.0) * 0.12)
        .collect()
}

fn token_map() -> Vec<i32> {
    (0..VOCAB as i32)
        .map(|id| {
            if id == DEAD_TOKEN as i32 {
                -1
            } else {
                id * 3 + 7
            }
        })
        .collect()
}

fn deepseek41_model(with_engram: bool) -> SyntheticModel {
    let k = |key: &str| format!("deepseek41.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("deepseek41".to_string()),
        ),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF_EXP),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", 1),
        u("attention.key_length", HD),
        u("attention.q_lora_rank", Q_LORA_RANK),
        u("attention.sliding_window", WINDOW),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (k("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)),
        u("attention.output_group_count", O_GROUP_COUNT),
        u("attention.output_lora_rank", O_LORA_RANK),
        (
            k("attention.compress_rope_freq_base"),
            Meta::F32(COMPRESS_ROPE_THETA),
        ),
        (
            k("attention.compress_ratios"),
            Meta::I32Arr(RATIOS.to_vec()),
        ),
        (
            k("attention.kv_source_layers"),
            Meta::U32Arr(KV_SOURCES.to_vec()),
        ),
        (
            k("attention.indexer.source_layers"),
            Meta::U32Arr(IX_SOURCES.to_vec()),
        ),
        u("attention.indexer.head_count", IX_N_HEAD),
        u("attention.indexer.key_length", IX_HEAD_SIZE),
        u("attention.indexer.top_k", IX_TOP_K),
        (
            k("attention.indexer.candidate_source_layer"),
            Meta::I32(CAND_SRC),
        ),
        u(
            "attention.indexer.candidate_top_k_blocks",
            CAND_TOP_K_BLOCKS,
        ),
        u("attention.indexer.candidate_block_size", CAND_BLOCK_SIZE),
        u("rope.dimension_count", ROPE_DIM),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("rope.scaling.type"), Meta::Str("yarn".to_string())),
        (k("rope.scaling.factor"), Meta::F32(4.0)),
        u("rope.scaling.original_context_length", 64),
        u("hyper_connection.count", HC_MULT),
        u("hyper_connection.sinkhorn_iterations", HC_SINKHORN),
        (k("hyper_connection.epsilon"), Meta::F32(HC_EPS)),
        u("hash_layer_count", 0),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_count", N_SHARED),
        (k("expert_weights_scale"), Meta::F32(EXPERT_WEIGHTS_SCALE)),
        (k("expert_weights_norm"), Meta::Bool(true)),
        u("expert_gating_func", 4),
        (k("swiglu_clamp_exp"), Meta::F32(0.0)),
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

    if with_engram {
        meta.extend([
            (k("ple.layers"), Meta::U32Arr(PLE_LAYERS.to_vec())),
            u("ple.ngram_size", PLE_NGRAM),
            u("ple.heads_per_ngram", PLE_HEADS_PER_NGRAM),
            u("embedding_length_per_layer_input", PLE_HEAD_DIM),
            (
                k("ple.layer_multipliers"),
                Meta::U64Arr(vec![
                    0x9E37_79B9_7F4A_7C15,
                    0xBF58_476D_1CE4_E5B9,
                    0x94D0_49BB_1331_11EB,
                    0x517C_C1B7_2722_0A95,
                    0x2545_F491_4F6C_DD1D,
                    0xD6E8_FEB8_6659_FD93,
                ]),
            ),
            (
                k("ple.head_offsets"),
                Meta::U64Arr(vec![0, 5, 10, 15, 20, 25, 30, 35]),
            ),
            (k("ple.head_vocab_sizes"), Meta::U64Arr(vec![5; 8])),
            u("engram.pad_token_id", 0),
            (k("engram.token_map"), Meta::I32Arr(token_map())),
        ]);
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.75)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
    ];
    if with_engram {
        tensors.push(TensorSpec::new(
            "per_layer_token_embd.weight",
            vec![PLE_HEAD_DIM, PLE_ROWS],
            Fill::Rand(0.6),
        ));
    }

    let hc_mix_dim = (2 + HC_MULT) * HC_MULT;
    let hd_g = (N_HEAD * HD) / O_GROUP_COUNT;
    for (l, &ratio) in RATIOS.iter().enumerate() {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t(
            "attn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l)),
        );
        t("attn_sinks.weight", vec![N_HEAD], Fill::Rand(0.4));
        t("attn_q_a.weight", vec![NE, Q_LORA_RANK], Fill::Rand(0.5));
        t(
            "attn_q_a_norm.weight",
            vec![Q_LORA_RANK],
            Fill::Exact(varied_gain(Q_LORA_RANK, l + 1)),
        );
        t(
            "attn_q_b.weight",
            vec![Q_LORA_RANK, N_HEAD * HD],
            Fill::Rand(0.5),
        );
        t("attn_kv.weight", vec![NE, HD], Fill::Rand(0.5));
        t(
            "attn_kv_a_norm.weight",
            vec![HD],
            Fill::Exact(varied_gain(HD, l + 2)),
        );
        t(
            "attn_output_a.weight",
            vec![hd_g, O_LORA_RANK * O_GROUP_COUNT],
            Fill::Rand(0.4),
        );
        t(
            "attn_output_b.weight",
            vec![O_GROUP_COUNT * O_LORA_RANK, NE],
            Fill::Rand(0.4),
        );

        t(
            "hc_attn_fn.weight",
            vec![HC_MULT * NE, hc_mix_dim],
            Fill::Rand(0.4),
        );
        t(
            "hc_attn_base.weight",
            vec![hc_mix_dim],
            Fill::Exact(hc_base_vals(l)),
        );
        t(
            "hc_attn_scale.weight",
            vec![3],
            Fill::Exact(hc_scale_vals()),
        );
        t(
            "hc_ffn_fn.weight",
            vec![HC_MULT * NE, hc_mix_dim],
            Fill::Rand(0.4),
        );
        t(
            "hc_ffn_base.weight",
            vec![hc_mix_dim],
            Fill::Exact(hc_base_vals(l + 3)),
        );
        t("hc_ffn_scale.weight", vec![3], Fill::Exact(hc_scale_vals()));

        if KV_SOURCES.contains(&(l as u32)) {
            t("attn_compressor_kv.weight", vec![NE, HD], Fill::Rand(0.45));
            t(
                "attn_compressor_norm.weight",
                vec![HD],
                Fill::Exact(varied_gain(HD, l + 4)),
            );
            if ratio > 1 {
                t(
                    "attn_compressor_gate.weight",
                    vec![NE, HD],
                    Fill::Rand(0.45),
                );
            }
            t(
                "indexer.attn_k.weight",
                vec![HD, IX_HEAD_SIZE],
                Fill::Rand(0.45),
            );
            t(
                "indexer.k_norm.weight",
                vec![IX_HEAD_SIZE],
                Fill::Exact(varied_gain(IX_HEAD_SIZE, l + 5)),
            );
        }
        if IX_SOURCES.contains(&(l as u32)) {
            t(
                "indexer.attn_q_b.weight",
                vec![Q_LORA_RANK, IX_N_HEAD * IX_HEAD_SIZE],
                Fill::Rand(0.55),
            );
            t("indexer.proj.weight", vec![NE, IX_N_HEAD], Fill::Rand(0.55));
        }
        if with_engram && PLE_LAYERS.contains(&(l as u32)) {
            t(
                "engram_kv.weight",
                vec![PLE_HEAD_COUNT * PLE_HEAD_DIM, NE * (HC_MULT + 1)],
                Fill::Rand(0.55),
            );
            t("engram_gate.weight", vec![NE, HC_MULT], Fill::Rand(0.75));
        }

        t(
            "ffn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l + 6)),
        );
        t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.6));
        t(
            "exp_probs_b.bias",
            vec![N_EXPERT],
            Fill::Exact(
                (0..N_EXPERT)
                    .map(|e| ((e + l) as f32 - 2.5) * 0.4)
                    .collect(),
            ),
        );
        t(
            "ffn_gate_exps.weight",
            vec![NE, NFF_EXP, N_EXPERT],
            Fill::Rand(0.75),
        );
        t(
            "ffn_up_exps.weight",
            vec![NE, NFF_EXP, N_EXPERT],
            Fill::Rand(0.75),
        );
        t(
            "ffn_down_exps.weight",
            vec![NFF_EXP, NE, N_EXPERT],
            Fill::Rand(0.35),
        );
        t(
            "ffn_gate_shexp.weight",
            vec![NE, NFF_EXP * N_SHARED],
            Fill::Rand(0.75),
        );
        t(
            "ffn_up_shexp.weight",
            vec![NE, NFF_EXP * N_SHARED],
            Fill::Rand(0.75),
        );
        t(
            "ffn_down_shexp.weight",
            vec![NFF_EXP * N_SHARED, NE],
            Fill::Rand(0.35),
        );
    }

    SyntheticModel { meta, tensors }
}

fn deepseek41_q8_model() -> SyntheticModel {
    let mut model = deepseek41_model(true);
    for t in &mut model.tensors {
        if t.name.starts_with("blk.")
            && (t.name.contains(".attn_")
                || t.name.contains(".ffn_")
                || t.name.contains(".engram_"))
            && !t.name.contains("_norm")
            && !t.name.contains("sinks")
            && t.name.ends_with(".weight")
            && t.shape[0].is_multiple_of(32)
        {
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
fn synthetic_deepseek41_cpu_logits_match_llama_cpp_across_prompts() {
    let model = deepseek41_model(true);
    let tmp = TempGguf::write("dsv41-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic deepseek41 load");

    for (prompt, fixture_rel) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let (fixture_tokens, want) = llama_fixture::read_oracle_fixture(fixture_rel);
        assert_eq!(fixture_tokens, prompt, "fixture token mismatch");
        assert_eq!(want.len(), VOCAB, "fixture logit length mismatch");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic deepseek41 at {} tokens vs llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "CPU logits at {} tokens miss llama.cpp by {err} (bound {ORACLE_MAX_ABS})",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_deepseek41_ablations_move_logits() {
    let base = deepseek41_model(true);
    let want = cpu_logits("dsv41-base", &base, LONG_PROMPT);

    // 1. Engram PLE ablation: removing Engram moves logits cleanly.
    let no_engram = deepseek41_model(false);
    let moved = max_abs_diff(
        &want,
        &cpu_logits("dsv41-no-engram", &no_engram, LONG_PROMPT),
    );
    println!("synthetic deepseek41 without Engram: max|Δ| {moved:e}");
    assert!(moved > MOVE_MIN_ABS, "Engram moved logits by {moved}");

    // 2. Shared KV / indexer source-layer ablation: turning layer 3 into its own indexer source
    // moves logits relative to sharing layer 2's selection.
    let mut own_idx = deepseek41_model(true);
    for (k, v) in &mut own_idx.meta {
        if k == "deepseek41.attention.indexer.source_layers" {
            *v = Meta::U32Arr(vec![0, 2, 3, 4]);
        }
    }
    own_idx.tensors.push(TensorSpec::new(
        "blk.3.indexer.attn_q_b.weight",
        vec![Q_LORA_RANK, IX_N_HEAD * IX_HEAD_SIZE],
        Fill::Rand(0.55),
    ));
    own_idx.tensors.push(TensorSpec::new(
        "blk.3.indexer.proj.weight",
        vec![NE, IX_N_HEAD],
        Fill::Rand(0.55),
    ));
    let moved = max_abs_diff(&want, &cpu_logits("dsv41-own-idx3", &own_idx, LONG_PROMPT));
    println!("synthetic deepseek41 breaking shared indexer on layer 3: max|Δ| {moved:e}");
    assert!(
        moved > MOVE_MIN_ABS,
        "shared indexer moved logits by {moved}"
    );

    // 3. Single-pass mHC ablation: perturbing layer 4's FFN hc_pre (consumed directly by the
    // final head without hc_head) moves logits.
    let mut no_mhc = deepseek41_model(true);
    for t in no_mhc
        .tensors
        .iter_mut()
        .filter(|t| t.name == "blk.4.hc_ffn_fn.weight")
    {
        t.fill = Fill::Exact(vec![0.0; t.numel()]);
    }
    let moved = max_abs_diff(&want, &cpu_logits("dsv41-zero-hc4", &no_mhc, LONG_PROMPT));
    println!("synthetic deepseek41 zeroed blk.4.hc_ffn_fn: max|Δ| {moved:e}");
    assert!(
        moved > MOVE_MIN_ABS,
        "single-pass mHC moved logits by {moved}"
    );

    // 4. Candidate block selection ablation: disabling candidate_source_layer moves logits when
    // candidate blocks drop out of layer 4's indexer.
    let mut no_cand = deepseek41_model(true);
    for (k, v) in &mut no_cand.meta {
        if k == "deepseek41.attention.indexer.candidate_source_layer" {
            *v = Meta::I32(-1);
        }
    }
    let moved = max_abs_diff(&want, &cpu_logits("dsv41-no-cand", &no_cand, LONG_PROMPT));
    println!("synthetic deepseek41 without candidate selection: max|Δ| {moved:e}");
    assert!(
        moved > MOVE_MIN_ABS,
        "candidate selection moved logits by {moved}"
    );
}

#[test]
fn synthetic_deepseek41_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("dsv41-rows", &deepseek41_q8_model());
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..12)
        .map(|i| {
            if i == 5 {
                DEAD_TOKEN
            } else {
                ((i * 11 + 3) % VOCAB) as u32
            }
        })
        .collect();
    row_identity::assert_row_count_identity(
        "synthetic deepseek41",
        &load_fn,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[test]
fn synthetic_deepseek41_allows_metal_and_refuses_ep_backend() {
    let tmp = TempGguf::write("dsv41-refuse-metal", &deepseek41_model(true));
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic model load");
    for be in ["cpu", "vulkan", "metal"] {
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(loaded.config(), be).is_ok(),
            "deepseek41 should allow {be}"
        );
    }
    #[cfg(vulkan_backend)]
    {
        let ep_err = loaded
            .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
            .expect_err("EP must refuse deepseek41")
            .to_string();
        assert!(
            ep_err.contains("deepseek41") && ep_err.contains("not yet implemented"),
            "{ep_err}"
        );
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_deepseek41_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }

    let argmax = |_: usize, row: &[f32]| -> u32 {
        (0..row.len())
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .expect("a logit row") as u32
    };

    for (label, model, is_q8, limit) in [
        ("f32", deepseek41_model(true), false, 2.0e-3f32),
        ("Q8_0", deepseek41_q8_model(), true, 2.0e-2f32),
    ] {
        let tmp = TempGguf::write(&format!("dsv41-vk-{label}"), &model);
        let mut cfg = kv_config("f16");
        cfg.kernels.cpu.reference = true;
        cfg.prof.ops = prof_ops;
        let loaded = infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("synthetic deepseek41 load");
        // `SHORT_PROMPT` has 1 token (< 4 minimum for `forced_logits`); check prefill directly.
        // Also check prefill across all prompts on `f32` (since F32 MoE runs per-token on
        // Vulkan while CPU batches it, so `forced_logits` uses `PrefillHead::Off` on `f32`).
        let prefill_prompts: &[&[u32]] = if is_q8 { &[SHORT_PROMPT] } else { &PROMPTS };
        for &prompt in prefill_prompts {
            let cpu = loaded
                .prefill_logits_cpu(prompt)
                .unwrap_or_else(|e| panic!("cpu prefill ({label}, len={}): {e}", prompt.len()));
            let vk = loaded
                .prefill_logits_vulkan(prompt)
                .unwrap_or_else(|e| panic!("vulkan prefill ({label}, len={}): {e}", prompt.len()));
            let err = max_abs_diff(&cpu, &vk);
            println!(
                "synthetic deepseek41 {label} (prompt={}, prefill) vulkan-vs-cpu max |logit diff| {err:e}",
                prompt.len()
            );
            assert!(
                err < limit,
                "synthetic deepseek41 {label} (len={}) Vulkan prefill misses CPU by {err:e} (limit {limit:e})",
                prompt.len()
            );
        }
        let head = if is_q8 {
            infr_llama::seam::PrefillHead::All
        } else {
            infr_llama::seam::PrefillHead::Off
        };
        for prompt in [MID_PROMPT, LONG_PROMPT] {
            let n_steps = if prompt.len() == LONG_PROMPT.len() {
                4
            } else {
                2
            };
            let cpu_forced = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::CpuReference,
                    |_| {},
                    prompt,
                    n_steps,
                    head,
                    None,
                    argmax,
                )
                .unwrap_or_else(|e| {
                    panic!("cpu forced_logits ({label}, len={}): {e}", prompt.len())
                });
            let limit_active = if is_q8 { 0.35 } else { limit };
            if is_q8 {
                // `Fill::Quant(Q8_0)` weights produce large activations whose int8 `Q8_1`
                // prefill quantization (`mmv_mrow` / `silu_mul_fused_q8`) rounds within ~0.25,
                // which can flip a `LightningIndexer` `top_k` selection when `kv_len > top_k`.
                // Disabling int8 activation quant verifies the Q8_0 weight math on both prompts
                // within `limit`; the default int8 activation path is checked against CPU on
                // `MID_PROMPT` (`kv_len <= top_k`) and checked finite on `LONG_PROMPT`.
                let vk_f32_act = loaded
                    .forced_logits(
                        infr_llama::seam::ForcedOn::Vulkan,
                        |c| {
                            c.prof.ops = prof_ops;
                            c.kernels.vulkan.tune.pin("mmv_mrow.enabled", "false");
                            c.kernels.vulkan.tune.pin("gemm.mmq", "false");
                            c.kernels.vulkan.tune.pin("moe.int8_experts", "false");
                        },
                        prompt,
                        n_steps,
                        head,
                        cpu_forced.routing.as_ref(),
                        argmax,
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "vulkan forced_logits ({label} f32-act, len={}): {e}",
                            prompt.len()
                        )
                    });
                let f32_act_err = max_abs_diff(&cpu_forced.logits, &vk_f32_act.logits);
                println!(
                    "synthetic deepseek41 {label} f32-act (prompt={}, steps={n_steps}) vulkan-vs-cpu max |logit diff| {f32_act_err:e}",
                    prompt.len()
                );
                assert!(
                    f32_act_err < limit,
                    "synthetic deepseek41 {label} f32-act (len={}) Vulkan misses CPU by {f32_act_err:e} (limit {limit:e})",
                    prompt.len()
                );
            }
            let vk_forced = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Vulkan,
                    |c| c.prof.ops = prof_ops,
                    prompt,
                    n_steps,
                    head,
                    cpu_forced.routing.as_ref(),
                    argmax,
                )
                .unwrap_or_else(|e| {
                    panic!("vulkan forced_logits ({label}, len={}): {e}", prompt.len())
                });
            let err = max_abs_diff(&cpu_forced.logits, &vk_forced.logits);
            println!(
                "synthetic deepseek41 {label} (prompt={}, steps={n_steps}) vulkan-vs-cpu max |logit diff| {err:e}",
                prompt.len()
            );
            if is_q8 && prompt.len() == LONG_PROMPT.len() {
                assert_eq!(vk_forced.logits.len(), cpu_forced.logits.len());
                assert!(
                    vk_forced.logits.iter().all(|v| v.is_finite()),
                    "synthetic deepseek41 {label} (len={}) produced non-finite logits",
                    prompt.len()
                );
            } else {
                assert!(
                    err < limit_active,
                    "synthetic deepseek41 {label} (len={}) Vulkan misses CPU by {err:e} (limit {limit_active:e})",
                    prompt.len()
                );
            }
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_deepseek41_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = deepseek41_model(true);
    let tmp = TempGguf::write("dsv41-oracle-regen", &model);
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits("dsv41-regen-cpu", &model, prompt);
        let err = max_abs_diff(&ours, &logits);
        println!(
            "deepseek41 regen {} tokens: max |logit diff| {err:e}",
            prompt.len()
        );
        let mut out = format!(
            "# llama.cpp logits for the synthetic deepseek41 of synthetic_deepseek41.rs at the last\n\
             # position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_deepseek41 -- --ignored \\\n\
             #   synthetic_deepseek41_regenerate_llama_cpp_fixtures\n\
             # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \\\n\
             #   --logits-output-dir <dir> --cache-type-k f32 --cache-type-v f32 --flash-attn off \\\n\
             #   --device none\n\
             # infr CPU at generation: max |logit diff| {err:e}\n\
             # tokens: {}\n",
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
