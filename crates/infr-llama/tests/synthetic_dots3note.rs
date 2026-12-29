//! Synthetic-GGUF parity and feature-ablation harness for `dots3note` (RedNote Dots3Note):
//! absorbed MLA with per-layer SWA geometry (`kv_lora_rank_swa`, `key_length_mla_swa`,
//! `value_length_mla_swa`), per-layer `head_count`, NORM-RoPE with pre-RoPE `attn_k_norm`,
//! head-wise sigmoid `attn_gate` (`[n_embd, n_head_l]`), `1 / sqrt(key_length_mla)` score scale,
//! DSA lightning indexer on `!is_swa` layers (`attention.indexer.types`), leading dense SiLU
//! blocks + routed MoE (`exp_probs_b.bias`, `expert_gating_func`, `expert_weights_norm`/`scale`) +
//! ungated shared expert, optional tied `output.weight`, skipped trailing NextN/MTP blocks,
//! chunked prefill bit-identity, and explicit refusals on non-CPU backends.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_dots3note --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_dots3note -- --ignored \
//!     synthetic_dots3note_regenerate_llama_cpp_fixtures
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

const ARCH: &str = "dots3note";
const N_LAYER: usize = 4;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_FF: usize = 96;

const Q_LORA_RANK: usize = 12;
const QK_ROPE_DIM: usize = 8;

const KV_LORA_RANK_FULL: usize = 16;
const QK_NOPE_DIM_FULL: usize = 12;
const KEY_LENGTH_MLA_FULL: usize = QK_NOPE_DIM_FULL + QK_ROPE_DIM;
const VALUE_LENGTH_MLA_FULL: usize = 14;

const KV_LORA_RANK_SWA: usize = 12;
const QK_NOPE_DIM_SWA: usize = 10;
const KEY_LENGTH_MLA_SWA: usize = QK_NOPE_DIM_SWA + QK_ROPE_DIM;
const VALUE_LENGTH_MLA_SWA: usize = 10;

const IX_N_HEAD: usize = 2;
const IX_HEAD_SIZE: usize = 64;
const IX_TOP_K: usize = 3;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
// Exceeds `swa_window = 4` so SWA masking and DSA top-k selection both trigger on non-trivial ranges.
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const ORACLE_FIXTURES: [(&[u32], &str); 2] = [
    (
        SHORT_PROMPT,
        "tests/fixtures/synthetic_dots3note_short_llama_cpp.txt",
    ),
    (
        LONG_PROMPT,
        "tests/fixtures/synthetic_dots3note_llama_cpp.txt",
    ),
];
const ALT_TIED_FIXTURE: &str = "tests/fixtures/synthetic_dots3note_alt_tied_llama_cpp.txt";
const ORACLE_MAX_ABS: f32 = 1.0e-4;
const ORACLE_KV: &str = "f32";

fn mk(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

#[derive(Clone, Copy)]
struct Dots3Opts {
    swa_layers: [bool; N_LAYER],
    head_counts: [usize; N_LAYER],
    scalar_head_count: bool,
    dense_lead: usize,
    gating_func: u32,
    weights_norm: bool,
    weights_scale: f32,
    shared_count: usize,
    scalar_exp_ff: bool,
    swa_window: usize,
    rope_freq_base_swa: f32,
    indexer_top_k: usize,
    with_output: bool,
    n_nextn: usize,
    expert_dtype: DType,
}

impl Default for Dots3Opts {
    fn default() -> Self {
        Self {
            swa_layers: [true, false, true, false],
            head_counts: [4, 2, 4, 2],
            scalar_head_count: false,
            dense_lead: 1,
            gating_func: 2,
            weights_norm: true,
            weights_scale: 1.5,
            shared_count: 1,
            scalar_exp_ff: false,
            swa_window: 4,
            rope_freq_base_swa: 2_500.0,
            indexer_top_k: IX_TOP_K,
            with_output: true,
            n_nextn: 1,
            expert_dtype: DType::F32,
        }
    }
}

fn alt_tied_opts() -> Dots3Opts {
    Dots3Opts {
        swa_layers: [false, true, false, false],
        head_counts: [4, 4, 4, 4],
        scalar_head_count: true,
        dense_lead: 0,
        gating_func: 1,
        weights_norm: false,
        weights_scale: 0.0,
        shared_count: 2,
        scalar_exp_ff: true,
        swa_window: 4,
        rope_freq_base_swa: 2_500.0,
        indexer_top_k: IX_TOP_K,
        with_output: false,
        n_nextn: 0,
        expert_dtype: DType::F32,
    }
}

fn dots3note_model(opts: Dots3Opts) -> SyntheticModel {
    let fill_exps = || {
        if opts.expert_dtype == DType::F32 {
            Fill::Rand(0.25)
        } else {
            Fill::Quant(opts.expert_dtype)
        }
    };
    let n_all = N_LAYER + opts.n_nextn;
    let swa_pattern_arr: Vec<bool> = opts
        .swa_layers
        .iter()
        .copied()
        .chain(std::iter::repeat_n(false, opts.n_nextn))
        .collect();
    let indexer_types_arr: Vec<u32> = opts
        .swa_layers
        .iter()
        .map(|&is_swa| u32::from(!is_swa))
        .collect();

    let head_count_meta = if opts.scalar_head_count {
        Meta::U32(opts.head_counts[0] as u32)
    } else {
        let mut arr: Vec<u32> = opts.head_counts.iter().map(|&h| h as u32).collect();
        arr.extend(std::iter::repeat_n(
            opts.head_counts[0] as u32,
            opts.n_nextn,
        ));
        Meta::U32Arr(arr)
    };
    let exp_ff_meta = if opts.scalar_exp_ff {
        Meta::U32(N_FF_EXP as u32)
    } else {
        Meta::U32Arr(vec![N_FF_EXP as u32; n_all])
    };

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(n_all as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (
            mk("leading_dense_block_count"),
            Meta::U32(opts.dense_lead as u32),
        ),
        (mk("attention.head_count"), head_count_meta),
        (mk("attention.head_count_kv"), Meta::U32(1)),
        (
            mk("attention.key_length"),
            Meta::U32((KV_LORA_RANK_FULL + QK_ROPE_DIM) as u32),
        ),
        (
            mk("attention.value_length"),
            Meta::U32(KV_LORA_RANK_FULL as u32),
        ),
        (
            mk("attention.key_length_swa"),
            Meta::U32((KV_LORA_RANK_SWA + QK_ROPE_DIM) as u32),
        ),
        (
            mk("attention.value_length_swa"),
            Meta::U32(KV_LORA_RANK_SWA as u32),
        ),
        (mk("attention.q_lora_rank"), Meta::U32(Q_LORA_RANK as u32)),
        (
            mk("attention.kv_lora_rank"),
            Meta::U32(KV_LORA_RANK_FULL as u32),
        ),
        (
            mk("attention.key_length_mla"),
            Meta::U32(KEY_LENGTH_MLA_FULL as u32),
        ),
        (
            mk("attention.value_length_mla"),
            Meta::U32(VALUE_LENGTH_MLA_FULL as u32),
        ),
        (
            mk("attention.kv_lora_rank_swa"),
            Meta::U32(KV_LORA_RANK_SWA as u32),
        ),
        (
            mk("attention.key_length_mla_swa"),
            Meta::U32(KEY_LENGTH_MLA_SWA as u32),
        ),
        (
            mk("attention.value_length_mla_swa"),
            Meta::U32(VALUE_LENGTH_MLA_SWA as u32),
        ),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (
            mk("attention.sliding_window"),
            Meta::U32(opts.swa_window as u32),
        ),
        (
            mk("attention.sliding_window_pattern"),
            Meta::BoolArr(swa_pattern_arr),
        ),
        (mk("rope.dimension_count"), Meta::U32(QK_ROPE_DIM as u32)),
        (mk("rope.freq_base"), Meta::F32(1.0e4)),
        (mk("rope.freq_base_swa"), Meta::F32(opts.rope_freq_base_swa)),
        (
            mk("attention.indexer.head_count"),
            Meta::U32(IX_N_HEAD as u32),
        ),
        (
            mk("attention.indexer.key_length"),
            Meta::U32(IX_HEAD_SIZE as u32),
        ),
        (
            mk("attention.indexer.top_k"),
            Meta::U32(opts.indexer_top_k as u32),
        ),
        (
            mk("attention.indexer.types"),
            Meta::U32Arr(indexer_types_arr),
        ),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (mk("expert_feed_forward_length"), exp_ff_meta),
        (
            mk("expert_shared_count"),
            Meta::U32(opts.shared_count as u32),
        ),
        (mk("expert_gating_func"), Meta::U32(opts.gating_func)),
        (mk("expert_weights_norm"), Meta::Bool(opts.weights_norm)),
        (mk("expert_weights_scale"), Meta::F32(opts.weights_scale)),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr(
                (0..VOCAB as u32)
                    .map(|i| token_text(i).to_string())
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        (
            "tokenizer.ggml.eos_token_id".into(),
            Meta::U32(VOCAB as u32),
        ),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ];
    if opts.dense_lead > 0 {
        meta.push((mk("feed_forward_length"), Meta::U32(N_FF as u32)));
    }
    if opts.n_nextn > 0 {
        meta.push((mk("nextn_predict_layers"), Meta::U32(opts.n_nextn as u32)));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 17)),
        ),
    ];
    if opts.with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![NE, VOCAB],
            Fill::Rand(0.35),
        ));
    }

    let shexp_ff = N_FF_EXP * opts.shared_count.max(1);

    for (l, (&is_swa, &n_head_l)) in opts.swa_layers.iter().zip(&opts.head_counts).enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        let (kv_lora_rank, qk_nope_dim, k_mla, v_mla) = if is_swa {
            (
                KV_LORA_RANK_SWA,
                QK_NOPE_DIM_SWA,
                KEY_LENGTH_MLA_SWA,
                VALUE_LENGTH_MLA_SWA,
            )
        } else {
            (
                KV_LORA_RANK_FULL,
                QK_NOPE_DIM_FULL,
                KEY_LENGTH_MLA_FULL,
                VALUE_LENGTH_MLA_FULL,
            )
        };

        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        tensors.push(TensorSpec::new(
            p("attn_q_a.weight"),
            vec![NE, Q_LORA_RANK],
            Fill::Rand(0.3),
        ));
        tensors.push(TensorSpec::new(
            p("attn_q_a_norm.weight"),
            vec![Q_LORA_RANK],
            Fill::Exact(varied_gain(Q_LORA_RANK, l * 5 + 1)),
        ));
        tensors.push(TensorSpec::new(
            p("attn_q_b.weight"),
            vec![Q_LORA_RANK, n_head_l * k_mla],
            Fill::Rand(0.3),
        ));
        tensors.push(TensorSpec::new(
            p("attn_kv_a_mqa.weight"),
            vec![NE, kv_lora_rank + QK_ROPE_DIM],
            Fill::Rand(0.3),
        ));
        tensors.push(TensorSpec::new(
            p("attn_kv_a_norm.weight"),
            vec![kv_lora_rank],
            Fill::Exact(varied_gain(kv_lora_rank, l * 5 + 3)),
        ));
        tensors.push(TensorSpec::new(
            p("attn_k_norm.weight"),
            vec![QK_ROPE_DIM],
            Fill::Exact(varied_gain(QK_ROPE_DIM, l * 7 + 2)),
        ));
        tensors.push(TensorSpec::new(
            p("attn_k_b.weight"),
            vec![qk_nope_dim, kv_lora_rank, n_head_l],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            p("attn_v_b.weight"),
            vec![kv_lora_rank, v_mla, n_head_l],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            p("attn_gate.weight"),
            vec![NE, n_head_l],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            p("attn_output.weight"),
            vec![n_head_l * v_mla, NE],
            Fill::Rand(0.25),
        ));

        if !is_swa {
            tensors.push(TensorSpec::new(
                p("indexer.k_norm.weight"),
                vec![IX_HEAD_SIZE],
                Fill::Exact(varied_gain(IX_HEAD_SIZE, l * 9 + 1)),
            ));
            let kb: Vec<f32> = (0..IX_HEAD_SIZE)
                .map(|i| 0.05 * (((i + l * 3) % 5) as f32 - 2.0))
                .collect();
            tensors.push(TensorSpec::new(
                p("indexer.k_norm.bias"),
                vec![IX_HEAD_SIZE],
                Fill::Exact(kb),
            ));
            tensors.push(TensorSpec::new(
                p("indexer.proj.weight"),
                vec![NE, IX_N_HEAD],
                Fill::Rand(0.35),
            ));
            tensors.push(TensorSpec::new(
                p("indexer.attn_k.weight"),
                vec![NE, IX_HEAD_SIZE],
                Fill::Rand(0.35),
            ));
            tensors.push(TensorSpec::new(
                p("indexer.attn_q_b.weight"),
                vec![Q_LORA_RANK, IX_N_HEAD * IX_HEAD_SIZE],
                Fill::Rand(0.35),
            ));
        }

        tensors.push(TensorSpec::new(
            p("ffn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 5 + 2)),
        ));

        if l < opts.dense_lead {
            for (name, shape) in [
                ("ffn_gate.weight", vec![NE, N_FF]),
                ("ffn_up.weight", vec![NE, N_FF]),
                ("ffn_down.weight", vec![N_FF, NE]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.25)));
            }
        } else {
            for (name, shape, fill) in [
                ("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.4)),
                (
                    "ffn_gate_exps.weight",
                    vec![NE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_up_exps.weight",
                    vec![NE, N_FF_EXP, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_down_exps.weight",
                    vec![N_FF_EXP, NE, N_EXPERT],
                    fill_exps(),
                ),
                (
                    "ffn_gate_shexp.weight",
                    vec![NE, shexp_ff],
                    Fill::Rand(0.25),
                ),
                ("ffn_up_shexp.weight", vec![NE, shexp_ff], Fill::Rand(0.25)),
                (
                    "ffn_down_shexp.weight",
                    vec![shexp_ff, NE],
                    Fill::Rand(0.25),
                ),
                (
                    "exp_probs_b.bias",
                    vec![N_EXPERT],
                    Fill::Exact((0..N_EXPERT).map(|i| ((i as f32) - 2.5) * 0.08).collect()),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }
    }

    // Trailing NextN/MTP blocks use the SWA geometry and dense FFN in `dots3note.cpp`.
    let n_head_mtp = opts.head_counts[0];
    for l in N_LAYER..n_all {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape) in [
            ("attn_norm.weight", vec![NE]),
            ("attn_q_a.weight", vec![NE, Q_LORA_RANK]),
            ("attn_q_a_norm.weight", vec![Q_LORA_RANK]),
            (
                "attn_q_b.weight",
                vec![Q_LORA_RANK, n_head_mtp * KEY_LENGTH_MLA_SWA],
            ),
            (
                "attn_kv_a_mqa.weight",
                vec![NE, KV_LORA_RANK_SWA + QK_ROPE_DIM],
            ),
            ("attn_kv_a_norm.weight", vec![KV_LORA_RANK_SWA]),
            ("attn_k_norm.weight", vec![QK_ROPE_DIM]),
            (
                "attn_k_b.weight",
                vec![QK_NOPE_DIM_SWA, KV_LORA_RANK_SWA, n_head_mtp],
            ),
            (
                "attn_v_b.weight",
                vec![KV_LORA_RANK_SWA, VALUE_LENGTH_MLA_SWA, n_head_mtp],
            ),
            ("attn_gate.weight", vec![NE, n_head_mtp]),
            (
                "attn_output.weight",
                vec![n_head_mtp * VALUE_LENGTH_MLA_SWA, NE],
            ),
            ("ffn_norm.weight", vec![NE]),
            ("ffn_gate.weight", vec![NE, N_FF]),
            ("ffn_up.weight", vec![NE, N_FF]),
            ("ffn_down.weight", vec![N_FF, NE]),
            ("nextn.eh_proj.weight", vec![2 * NE, NE]),
            ("nextn.enorm.weight", vec![NE]),
            ("nextn.hnorm.weight", vec![NE]),
            ("nextn.shared_head_norm.weight", vec![NE]),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
        }
    }

    SyntheticModel { meta, tensors }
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
        .expect("synthetic dots3note load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

fn f32_values(t: &TensorSpec) -> Vec<f32> {
    t.bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn synthetic_dots3note_cpu_matches_llama_cpp_across_prompt_lengths_and_variants() {
    let model = dots3note_model(Dots3Opts::default());
    let tmp = TempGguf::write("dots3-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic dots3note load");
    for (prompt, fixture) in ORACLE_FIXTURES {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch for {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch for {fixture}");
        let got = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic dots3note len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU misses llama.cpp by {err} at len={}",
            prompt.len()
        );
    }

    let alt = dots3note_model(alt_tied_opts());
    let alt_tmp = TempGguf::write("dots3-alt-oracle", &alt);
    let alt_loaded = load(&alt_tmp, ORACLE_KV).expect("synthetic alt dots3note load");
    let (tokens, want) = llama_fixture::read_oracle_fixture(ALT_TIED_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    assert_eq!(want.len(), VOCAB);
    let got = alt_loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    println!("synthetic dots3note alt+tied+softmax cpu-vs-llama.cpp max |logit diff| {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "infr CPU alt+tied+softmax misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_dots3note_planted_ablations_move_logits() {
    let base_model = dots3note_model(Dots3Opts::default());
    let base = cpu_logits("dots3-planted-base", &base_model, LONG_PROMPT);

    for (label, name) in [
        ("swa_k_norm", "blk.0.attn_k_norm.weight"),
        ("full_k_norm", "blk.1.attn_k_norm.weight"),
        ("swa_head_gate", "blk.0.attn_gate.weight"),
        ("full_head_gate", "blk.1.attn_gate.weight"),
        ("dsa_q_b", "blk.1.indexer.attn_q_b.weight"),
        ("dsa_k", "blk.1.indexer.attn_k.weight"),
        ("dsa_k_norm_w", "blk.1.indexer.k_norm.weight"),
        ("dsa_k_norm_b", "blk.1.indexer.k_norm.bias"),
        ("dsa_proj", "blk.1.indexer.proj.weight"),
        ("shexp_down", "blk.1.ffn_down_shexp.weight"),
        ("moe_bias", "blk.1.exp_probs_b.bias"),
    ] {
        let mut altered = dots3note_model(Dots3Opts::default());
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let flipped: Vec<f32> = if name.ends_with("attn_k_norm.weight") {
            f32_values(t).into_iter().map(|v| v * 3.0).collect()
        } else if name.ends_with("k_norm.weight") {
            f32_values(t)
                .into_iter()
                .enumerate()
                .map(|(i, v)| if i % 2 == 0 { v * 3.0 } else { -v })
                .collect()
        } else if name.ends_with("k_norm.bias") {
            f32_values(t)
                .into_iter()
                .enumerate()
                .map(|(i, v)| if i % 2 == 0 { v + 5.0 } else { v - 5.0 })
                .collect()
        } else {
            f32_values(t).into_iter().map(|v| -v).collect()
        };
        t.fill = Fill::Exact(flipped);
        let got = cpu_logits("dots3-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic dots3note planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    for (label, opts) in [
        (
            "swa_window",
            Dots3Opts {
                swa_window: 64,
                ..Default::default()
            },
        ),
        (
            "rope_freq_base_swa",
            Dots3Opts {
                rope_freq_base_swa: 100_000.0,
                ..Default::default()
            },
        ),
        (
            "indexer_top_k",
            Dots3Opts {
                indexer_top_k: 1,
                ..Default::default()
            },
        ),
    ] {
        let altered = dots3note_model(opts);
        let got = cpu_logits("dots3-planted-meta", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic dots3note planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-3,
            "planted change to {label} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_dots3note_cpu_rows_give_the_same_bits_in_any_chunks() {
    let model = dots3note_model(Dots3Opts {
        expert_dtype: DType::Q8_0,
        ..Default::default()
    });
    let tmp = TempGguf::write("dots3-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic dots3note load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic dots3note",
        &load_fn,
        &kv_config(ORACLE_KV),
        &prompt,
        4,
        &[7, 3, 2, 1],
    );
}

#[test]
fn synthetic_dots3note_refuses_metal_and_ep() {
    let model = dots3note_model(Dots3Opts::default());
    let tmp = TempGguf::write("dots3-refusals", &model);

    let seam = load(&tmp, ORACLE_KV).expect("CPU load");
    let metal_err = seam
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            SHORT_PROMPT,
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("Metal must refuse dots3note")
        .to_string();
    assert!(
        metal_err.contains("arch=dots3note on the metal backend is not yet implemented")
            || metal_err.contains("macOS only"),
        "{metal_err}"
    );

    let ep_err = seam
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse dots3note")
        .to_string();
    assert!(
        ep_err.contains("dots3note") && ep_err.contains("not yet implemented"),
        "{ep_err}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_dots3note_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, bound, is_quant) in [
        (
            "dots3-default-f32-vk",
            dots3note_model(Dots3Opts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "dots3-alt-tied-f32-vk",
            dots3note_model(alt_tied_opts()),
            2.0e-3f32,
            false,
        ),
        (
            "dots3-q8-vk",
            dots3note_model(Dots3Opts {
                expert_dtype: DType::Q8_0,
                ..Default::default()
            }),
            5.0e-3f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, "f16").expect("dots3note Vulkan load");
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
                    if is_quant {
                        c.kernels.vulkan.tune.pin("mmv_mrow.enabled", "false");
                        c.kernels.vulkan.tune.pin("gemm.mmq", "false");
                        c.kernels.vulkan.tune.pin("moe.int8_experts", "false");
                    }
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
fn synthetic_dots3note_regenerate_llama_cpp_fixtures() {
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

    let base_model = dots3note_model(Dots3Opts::default());
    let base_tmp = TempGguf::write("dots3-oracle-regen", &base_model);
    let alt_model = dots3note_model(alt_tied_opts());
    let alt_tmp = TempGguf::write("dots3-alt-oracle-regen", &alt_model);

    let mut cases: Vec<(&str, &TempGguf, &SyntheticModel, &[u32], &str)> = ORACLE_FIXTURES
        .into_iter()
        .map(|(prompt, fixture)| ("dots3note", &base_tmp, &base_model, prompt, fixture))
        .collect();
    cases.push((
        "dots3note (alt SWA + tied output + softmax + uniform heads)",
        &alt_tmp,
        &alt_model,
        LONG_PROMPT,
        ALT_TIED_FIXTURE,
    ));

    for (label, tmp, model, prompt, fixture) in cases {
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits("dots3-regen-cpu", model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_dots3note.rs at the\n\
             # last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_dots3note -- --ignored \\\n\
             #   synthetic_dots3note_regenerate_llama_cpp_fixtures\n\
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
