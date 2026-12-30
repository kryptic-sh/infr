//! Synthetic-GGUF parity and feature-ablation harness for `bailingmoe3` (`BailingMoeV3`):
//! hybrid Kimi Delta Attention (KDA) recurrent layers (`ssm_f_a` / `ssm_g_a` full-rank without
//! `ssm_f_b` / `ssm_g_b`, positive `exp(A_log)` in `ssm_a`, `kda.safe_gate`, negative
//! `kda.gate_lower_bound`) interleaved with NORM-RoPE absorbed MLA layers (optional `q_lora_rank`,
//! head-wise sigmoid `attn_gate` `[n_embd, n_head]`, `1 / sqrt(key_length_mla)` score scale),
//! optional `rope.dimension_sections` M-RoPE, dense lead + routed MoE (`exp_probs_b.bias`,
//! multi-function gating, `expert_weights_norm`, `expert_weights_scale`) + ungated shared expert,
//! optional tied `output.weight`, skipped trailing NextN blocks, chunked prefill bit-identity, and
//! explicit refusals on non-CPU backends.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_bailingmoe3 --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_bailingmoe3 -- --ignored \
//!     synthetic_bailingmoe3_regenerate_llama_cpp_fixtures
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::WeightSource;
use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, token_text};
use std::fmt::Write as _;

const ARCH: &str = "bailingmoe3";
const N_LAYER: usize = 4;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_FF: usize = 96;

// Layer layout: 0 = KDA (+ dense when dense_lead > 0), 1 = MLA + MoE, 2 = KDA + MoE, 3 = MLA + MoE.
const KDA_LAYERS: [bool; N_LAYER] = [true, false, true, false];
const KDA_HEAD_DIM: usize = 16;
const D_INNER: usize = N_HEAD * KDA_HEAD_DIM;
const D_CONV: usize = 4;

const KV_LORA_RANK: usize = 16;
const QK_NOPE_DIM: usize = 12;
const QK_ROPE_DIM: usize = 8;
const KEY_LENGTH_MLA: usize = QK_NOPE_DIM + QK_ROPE_DIM;
const VALUE_LENGTH_MLA: usize = 14;

const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const ORACLE_FIXTURES: [(&[u32], &str); 2] = [
    (
        SHORT_PROMPT,
        "tests/fixtures/synthetic_bailingmoe3_short_llama_cpp.txt",
    ),
    (
        LONG_PROMPT,
        "tests/fixtures/synthetic_bailingmoe3_llama_cpp.txt",
    ),
];
const LITE_TIED_FIXTURE: &str = "tests/fixtures/synthetic_bailingmoe3_lite_tied_llama_cpp.txt";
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
struct Bailing3Opts {
    dense_lead: usize,
    q_lora_rank: Option<usize>,
    gating_func: u32,
    weights_norm: bool,
    weights_scale: f32,
    shexp_ff_key: Option<usize>,
    shared_count: usize,
    gate_lower_bound: f32,
    safe_gate_meta: bool,
    rope_sections: Option<[u32; 4]>,
    with_output: bool,
    n_nextn: usize,
    fused_qkv: bool,
    expert_dtype: DType,
}

impl Default for Bailing3Opts {
    fn default() -> Self {
        Self {
            dense_lead: 1,
            q_lora_rank: Some(12),
            gating_func: 2,
            weights_norm: true,
            weights_scale: 1.5,
            shexp_ff_key: Some(40),
            shared_count: 1,
            gate_lower_bound: -5.0,
            safe_gate_meta: true,
            rope_sections: None,
            with_output: true,
            n_nextn: 1,
            fused_qkv: false,
            expert_dtype: DType::F32,
        }
    }
}

fn lite_tied_mrope_opts() -> Bailing3Opts {
    Bailing3Opts {
        dense_lead: 0,
        q_lora_rank: None,
        gating_func: 1,
        weights_norm: false,
        weights_scale: 0.0,
        shexp_ff_key: None,
        shared_count: 2,
        gate_lower_bound: -3.5,
        safe_gate_meta: false,
        rope_sections: Some([2, 1, 1, 0]),
        with_output: false,
        n_nextn: 0,
        fused_qkv: false,
        expert_dtype: DType::F32,
    }
}

fn bailingmoe3_model(opts: Bailing3Opts) -> SyntheticModel {
    let fill_exps = || {
        if opts.expert_dtype == DType::F32 {
            Fill::Rand(0.25)
        } else {
            Fill::Quant(opts.expert_dtype)
        }
    };
    let n_all = N_LAYER + opts.n_nextn;
    let mut head_count_kv: Vec<u32> = KDA_LAYERS
        .iter()
        .map(|&is_kda| if is_kda { 0 } else { 1 })
        .collect();
    head_count_kv.extend(std::iter::repeat_n(1u32, opts.n_nextn));

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(n_all as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (
            mk("leading_dense_block_count"),
            Meta::U32(opts.dense_lead as u32),
        ),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32Arr(head_count_kv)),
        (
            mk("attention.key_length"),
            Meta::U32((KV_LORA_RANK + QK_ROPE_DIM) as u32),
        ),
        (
            mk("attention.key_length_mla"),
            Meta::U32(KEY_LENGTH_MLA as u32),
        ),
        (
            mk("attention.value_length_mla"),
            Meta::U32(VALUE_LENGTH_MLA as u32),
        ),
        (mk("attention.kv_lora_rank"), Meta::U32(KV_LORA_RANK as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (mk("rope.dimension_count"), Meta::U32(QK_ROPE_DIM as u32)),
        (mk("rope.freq_base"), Meta::F32(1.0e4)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("kda.head_dim"), Meta::U32(KDA_HEAD_DIM as u32)),
        (mk("kda.gate_lower_bound"), Meta::F32(opts.gate_lower_bound)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (
            mk("expert_feed_forward_length"),
            Meta::U32Arr(vec![N_FF_EXP as u32; n_all]),
        ),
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
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ];
    if opts.dense_lead > 0 {
        meta.push((mk("feed_forward_length"), Meta::U32(N_FF as u32)));
    }
    if let Some(qlr) = opts.q_lora_rank {
        meta.push((mk("attention.q_lora_rank"), Meta::U32(qlr as u32)));
    }
    if let Some(sff) = opts.shexp_ff_key {
        meta.push((
            mk("expert_shared_feed_forward_length"),
            Meta::U32(sff as u32),
        ));
    }
    if opts.safe_gate_meta {
        meta.push((mk("kda.safe_gate"), Meta::Bool(true)));
    }
    if let Some(sec) = opts.rope_sections {
        meta.push((mk("rope.dimension_sections"), Meta::U32Arr(sec.to_vec())));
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

    let shexp_ff = opts
        .shexp_ff_key
        .unwrap_or_else(|| N_FF_EXP * opts.shared_count.max(1));

    for (l, &is_kda) in KDA_LAYERS.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));

        if is_kda {
            if opts.fused_qkv {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, 3 * D_INNER],
                    Fill::Rand(0.25),
                ));
            } else {
                for name in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    tensors.push(TensorSpec::new(
                        p(name),
                        vec![NE, D_INNER],
                        Fill::Rand(0.25),
                    ));
                }
            }
            // `conversion/bailingmoe3.py` writes positive `exp(A_log)` into `ssm_a`.
            let decays: Vec<f32> = (0..N_HEAD).map(|h| 0.5 + 0.15 * (h as f32)).collect();
            for (name, shape, fill) in [
                (
                    "ssm_conv1d_q.weight",
                    vec![D_CONV, 1, D_INNER, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_k.weight",
                    vec![D_CONV, 1, D_INNER, 1],
                    Fill::Rand(0.2),
                ),
                (
                    "ssm_conv1d_v.weight",
                    vec![D_CONV, 1, D_INNER, 1],
                    Fill::Rand(0.2),
                ),
                ("ssm_f_a.weight", vec![NE, D_INNER], Fill::Rand(0.25)),
                ("ssm_beta.weight", vec![NE, N_HEAD], Fill::Rand(0.25)),
                ("ssm_a", vec![1, N_HEAD], Fill::Exact(decays)),
                ("ssm_dt.bias", vec![D_INNER], Fill::Rand(0.2)),
                ("ssm_g_a.weight", vec![NE, D_INNER], Fill::Rand(0.3)),
                (
                    "ssm_norm.weight",
                    vec![KDA_HEAD_DIM],
                    Fill::Exact(varied_gain(KDA_HEAD_DIM, l * 3 + 2)),
                ),
                ("attn_output.weight", vec![D_INNER, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            if let Some(qlr) = opts.q_lora_rank {
                tensors.push(TensorSpec::new(
                    p("attn_q_a.weight"),
                    vec![NE, qlr],
                    Fill::Rand(0.3),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_q_a_norm.weight"),
                    vec![qlr],
                    Fill::Exact(varied_gain(qlr, l * 5 + 1)),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_q_b.weight"),
                    vec![qlr, N_HEAD * KEY_LENGTH_MLA],
                    Fill::Rand(0.3),
                ));
            } else {
                tensors.push(TensorSpec::new(
                    p("attn_q.weight"),
                    vec![NE, N_HEAD * KEY_LENGTH_MLA],
                    Fill::Rand(0.3),
                ));
            }
            for (name, shape, fill) in [
                (
                    "attn_kv_a_mqa.weight",
                    vec![NE, KV_LORA_RANK + QK_ROPE_DIM],
                    Fill::Rand(0.3),
                ),
                (
                    "attn_kv_a_norm.weight",
                    vec![KV_LORA_RANK],
                    Fill::Exact(varied_gain(KV_LORA_RANK, l * 5 + 3)),
                ),
                (
                    "attn_k_b.weight",
                    vec![QK_NOPE_DIM, KV_LORA_RANK, N_HEAD],
                    Fill::Rand(0.25),
                ),
                (
                    "attn_v_b.weight",
                    vec![KV_LORA_RANK, VALUE_LENGTH_MLA, N_HEAD],
                    Fill::Rand(0.25),
                ),
                ("attn_gate.weight", vec![NE, N_HEAD], Fill::Rand(0.25)),
                (
                    "attn_output.weight",
                    vec![N_HEAD * VALUE_LENGTH_MLA, NE],
                    Fill::Rand(0.25),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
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

    for l in N_LAYER..n_all {
        let p = |n: &str| format!("blk.{l}.{n}");
        let qlr = opts.q_lora_rank.unwrap_or(0);
        for (name, shape) in [
            ("attn_norm.weight", vec![NE]),
            ("attn_kv_a_mqa.weight", vec![NE, KV_LORA_RANK + QK_ROPE_DIM]),
            ("attn_kv_a_norm.weight", vec![KV_LORA_RANK]),
            ("attn_k_b.weight", vec![QK_NOPE_DIM, KV_LORA_RANK, N_HEAD]),
            (
                "attn_v_b.weight",
                vec![KV_LORA_RANK, VALUE_LENGTH_MLA, N_HEAD],
            ),
            ("attn_gate.weight", vec![NE, N_HEAD]),
            ("attn_output.weight", vec![N_HEAD * VALUE_LENGTH_MLA, NE]),
            ("ffn_norm.weight", vec![NE]),
            ("ffn_gate_inp.weight", vec![NE, N_EXPERT]),
            ("exp_probs_b.bias", vec![N_EXPERT]),
            ("ffn_gate_exps.weight", vec![NE, N_FF_EXP, N_EXPERT]),
            ("ffn_up_exps.weight", vec![NE, N_FF_EXP, N_EXPERT]),
            ("ffn_down_exps.weight", vec![N_FF_EXP, NE, N_EXPERT]),
            ("ffn_gate_shexp.weight", vec![NE, shexp_ff]),
            ("ffn_up_shexp.weight", vec![NE, shexp_ff]),
            ("ffn_down_shexp.weight", vec![shexp_ff, NE]),
            ("nextn.eh_proj.weight", vec![2 * NE, NE]),
            ("nextn.enorm.weight", vec![NE]),
            ("nextn.hnorm.weight", vec![NE]),
            ("layer_output_norm.weight", vec![NE]),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
        }
        if qlr > 0 {
            tensors.push(TensorSpec::new(
                p("attn_q_a.weight"),
                vec![NE, qlr],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_q_a_norm.weight"),
                vec![qlr],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("attn_q_b.weight"),
                vec![qlr, N_HEAD * KEY_LENGTH_MLA],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![NE, N_HEAD * KEY_LENGTH_MLA],
                Fill::Rand(0.1),
            ));
        }
    }

    SyntheticModel { meta, tensors }
}

fn fuse_kda_qkv(src: &SyntheticModel) -> SyntheticModel {
    let tmp = TempGguf::write("bm3-split-src", src);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open split bailingmoe3 gguf");
    let f32_vec = |name: &str| -> Vec<f32> {
        let info = g
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = g.tensor_bytes_arc(name).expect("read bytes");
        infr_gguf::dequant::dequant_block(info.dtype, &bytes).expect("dequant")
    };
    let mut tensors = Vec::new();
    for t in &src.tensors {
        if let Some(prefix) = t.name.strip_suffix("attn_q.weight")
            && t.shape == vec![NE, D_INNER]
        {
            let mut qkv = f32_vec(&t.name);
            qkv.extend(f32_vec(&format!("{prefix}attn_k.weight")));
            qkv.extend(f32_vec(&format!("{prefix}attn_v.weight")));
            tensors.push(TensorSpec::new(
                format!("{prefix}attn_qkv.weight"),
                vec![NE, 3 * D_INNER],
                Fill::Exact(qkv),
            ));
        } else if (t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_v.weight"))
            && t.shape == vec![NE, D_INNER]
        {
            continue;
        } else {
            tensors.push(t.clone());
        }
    }
    SyntheticModel {
        meta: src.meta.clone(),
        tensors,
    }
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
        .expect("synthetic bailingmoe3 load")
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
fn synthetic_bailingmoe3_cpu_matches_llama_cpp_across_prompt_lengths_and_lite_mrope() {
    let model = bailingmoe3_model(Bailing3Opts::default());
    let tmp = TempGguf::write("bm3-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic bailingmoe3 load");
    for (prompt, fixture) in ORACLE_FIXTURES {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch for {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch for {fixture}");
        let got = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic bailingmoe3 len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU misses llama.cpp by {err} at len={}",
            prompt.len()
        );
    }

    let lite = bailingmoe3_model(lite_tied_mrope_opts());
    let lite_tmp = TempGguf::write("bm3-lite-oracle", &lite);
    let lite_loaded = load(&lite_tmp, ORACLE_KV).expect("synthetic lite bailingmoe3 load");
    let (tokens, want) = llama_fixture::read_oracle_fixture(LITE_TIED_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    assert_eq!(want.len(), VOCAB);
    let got = lite_loaded
        .prefill_logits_cpu(&tokens)
        .expect("cpu prefill");
    let err = max_abs_diff(&want, &got);
    println!("synthetic bailingmoe3 lite+tied+mrope cpu-vs-llama.cpp max |logit diff| {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "infr CPU lite+tied+mrope misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_bailingmoe3_fused_attn_qkv_matches_split_projections() {
    let split = bailingmoe3_model(Bailing3Opts::default());
    let fused = fuse_kda_qkv(&split);
    let want = cpu_logits("bm3-split", &split, LONG_PROMPT);
    let got = cpu_logits("bm3-fused", &fused, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!("synthetic bailingmoe3 fused attn_qkv vs split max |diff| {err:e}");
    assert!(
        err < 1.0e-5,
        "fused attn_qkv diverges from split attn_q/k/v by {err}"
    );
}

#[test]
fn synthetic_bailingmoe3_planted_ablations_move_logits() {
    let base_model = bailingmoe3_model(Bailing3Opts::default());
    let base = cpu_logits("bm3-planted-base", &base_model, LONG_PROMPT);

    for (label, name) in [
        ("kda_decay_f_a", "blk.0.ssm_f_a.weight"),
        ("kda_decay_ssm_a", "blk.0.ssm_a"),
        ("kda_gate_g_a", "blk.0.ssm_g_a.weight"),
        ("kda_out", "blk.0.attn_output.weight"),
        ("mla_q_a", "blk.1.attn_q_a.weight"),
        ("mla_k_b", "blk.1.attn_k_b.weight"),
        ("mla_v_b", "blk.1.attn_v_b.weight"),
        ("mla_head_gate", "blk.1.attn_gate.weight"),
        ("shexp_down", "blk.1.ffn_down_shexp.weight"),
        ("moe_bias", "blk.1.exp_probs_b.bias"),
    ] {
        let mut altered = bailingmoe3_model(Bailing3Opts::default());
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let flipped: Vec<f32> = if name.ends_with("ssm_a") {
            f32_values(t).into_iter().map(|v| v * 3.0).collect()
        } else {
            f32_values(t).into_iter().map(|v| -v).collect()
        };
        t.fill = Fill::Exact(flipped);
        let got = cpu_logits("bm3-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic bailingmoe3 planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-2,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    let mut lb_altered = bailingmoe3_model(Bailing3Opts {
        gate_lower_bound: -0.5,
        ..Default::default()
    });
    let _ = &mut lb_altered;
    let lb_got = cpu_logits("bm3-planted-lb", &lb_altered, LONG_PROMPT);
    let lb_moved = max_abs_diff(&base, &lb_got);
    println!("synthetic bailingmoe3 planted kda.gate_lower_bound: max |Δ| {lb_moved:e}");
    assert!(
        lb_moved > 1.0e-2,
        "planted change to kda.gate_lower_bound moved logits by only {lb_moved}"
    );
}

#[test]
fn synthetic_bailingmoe3_cpu_rows_give_the_same_bits_in_any_chunks() {
    let model = bailingmoe3_model(Bailing3Opts {
        expert_dtype: DType::Q8_0,
        ..Default::default()
    });
    let tmp = TempGguf::write("bm3-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic bailingmoe3 load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic bailingmoe3",
        &load_fn,
        &kv_config(ORACLE_KV),
        &prompt,
        4,
        &[7, 3, 2, 1],
    );
}

#[test]
fn synthetic_bailingmoe3_refuses_metal_and_ep() {
    let model = bailingmoe3_model(Bailing3Opts::default());
    let tmp = TempGguf::write("bm3-refusals", &model);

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
        .expect_err("Metal must refuse bailingmoe3")
        .to_string();
    assert!(
        metal_err.contains("arch=bailingmoe3 on the metal backend is not yet implemented")
            || metal_err.contains("the Metal backend is not available in this build"),
        "{metal_err}"
    );

    #[cfg(vulkan_backend)]
    {
        let ep_err = seam
            .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
            .expect_err("EP must refuse bailingmoe3")
            .to_string();
        assert!(
            ep_err.contains("bailingmoe3") && ep_err.contains("not yet implemented"),
            "{ep_err}"
        );
    }
}

#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_bailingmoe3_vulkan_matches_cpu() {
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
            "bm3-default-f32-vk",
            bailingmoe3_model(Bailing3Opts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "bm3-lite-mrope-f32-vk",
            bailingmoe3_model(lite_tied_mrope_opts()),
            2.0e-3f32,
            false,
        ),
        (
            "bm3-fused-qkv-q8-vk",
            bailingmoe3_model(Bailing3Opts {
                fused_qkv: true,
                expert_dtype: DType::Q8_0,
                ..Default::default()
            }),
            5.0e-3f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, "f16").expect("bailingmoe3 Vulkan load");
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
fn synthetic_bailingmoe3_regenerate_llama_cpp_fixtures() {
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

    let base_model = bailingmoe3_model(Bailing3Opts::default());
    let base_tmp = TempGguf::write("bm3-oracle-regen", &base_model);
    let lite_model = bailingmoe3_model(lite_tied_mrope_opts());
    let lite_tmp = TempGguf::write("bm3-lite-oracle-regen", &lite_model);

    let mut cases: Vec<(&str, &TempGguf, &SyntheticModel, &[u32], &str)> = ORACLE_FIXTURES
        .into_iter()
        .map(|(prompt, fixture)| ("bailingmoe3", &base_tmp, &base_model, prompt, fixture))
        .collect();
    cases.push((
        "bailingmoe3 (lite MLA + tied output + softmax + M-RoPE)",
        &lite_tmp,
        &lite_model,
        LONG_PROMPT,
        LITE_TIED_FIXTURE,
    ));

    for (label, tmp, model, prompt, fixture) in cases {
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits("bm3-regen-cpu", model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_bailingmoe3.rs at the\n\
             # last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_bailingmoe3 -- --ignored \\\n\
             #   synthetic_bailingmoe3_regenerate_llama_cpp_fixtures\n\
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
