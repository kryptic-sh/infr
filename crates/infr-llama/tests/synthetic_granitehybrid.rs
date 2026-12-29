//! Synthetic-GGUF harness for `granitehybrid` (IBM Granite Hybrid, e.g. Granite 4.0 H Micro /
//! Tiny / Small): sequential Mamba-2 selective scan (`attention.head_count_kv[il] == 0`)
//! interleaved with NORM-RoPE or NoPE (`rope.scaling.finetuned`) GQA attention (split Q/K/V or
//! fused `attn_qkv.weight`, optional Q/K/V and `attn_output` biases, optional `rope_freqs.weight`),
//! dense SiLU FFN (optional gate/up/down biases) or softmax-gated top-k-renormalized MoE (with or
//! without `ffn_gate_exps.weight` + optional plain-summed shared SwiGLU expert), Granite's four
//! scale factors (`embedding_scale`, `residual_scale`, `attention.scale`, `logit_scale`),
//! optional tied `output.weight`, and explicit non-CPU backend refusals.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_granitehybrid --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_granitehybrid -- --ignored \
//!     synthetic_granitehybrid_regenerate_llama_cpp_fixtures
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
const NE: usize = 32;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 8;
const NFF: usize = 48;

const D_CONV: usize = 4;
const D_STATE: usize = 8;
const N_GROUP: usize = 2;
const DT_RANK: usize = 4;

const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const SHEXP_FF: usize = 24;

const RMS_EPS: f32 = 1.0e-5;
const ROPE_THETA: f32 = 1.0e5;

/// `attention.head_count_kv`: zero marks a Mamba-2 recurrent layer.
const KV_PER_LAYER: [u32; N_LAYER] = [0, N_KV as u32, 0, N_KV as u32];

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const DENSE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_granitehybrid_dense_short_llama_cpp.txt",
    "tests/fixtures/synthetic_granitehybrid_dense_llama_cpp.txt",
];
const MOE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_granitehybrid_moe_short_llama_cpp.txt",
    "tests/fixtures/synthetic_granitehybrid_moe_llama_cpp.txt",
];
const UNGATED_MOE_FIXTURE: &str =
    "tests/fixtures/synthetic_granitehybrid_ungated_moe_llama_cpp.txt";

const ORACLE_MAX_ABS: f32 = 1.0e-4;
const MOVE_MIN_ABS: f32 = 1.0e-3;
const ORACLE_KV: &str = "f32";

#[derive(Clone, Copy)]
struct GraniteHybridOpts {
    ne: usize,
    nff: usize,
    moe: bool,
    with_gate_exps: bool,
    shexp_ff: usize,
    rope_finetuned: bool,
    with_rope_freqs: bool,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_attn_out_bias: bool,
    with_conv_bias: bool,
    with_ffn_bias: bool,
    tied_output: bool,
    embedding_scale: f32,
    residual_scale: f32,
    attention_scale: f32,
    logit_scale: f32,
    quant: bool,
}

impl GraniteHybridOpts {
    const fn dense_full() -> Self {
        Self {
            ne: NE,
            nff: NFF,
            moe: false,
            with_gate_exps: false,
            shexp_ff: 0,
            rope_finetuned: true,
            with_rope_freqs: true,
            fused_qkv: false,
            with_qkv_bias: true,
            with_attn_out_bias: true,
            with_conv_bias: true,
            with_ffn_bias: true,
            tied_output: false,
            embedding_scale: 2.5,
            residual_scale: 0.35,
            attention_scale: 0.175,
            logit_scale: 1.6,
            quant: false,
        }
    }

    const fn moe_nope() -> Self {
        Self {
            ne: NE,
            nff: NFF,
            moe: true,
            with_gate_exps: true,
            shexp_ff: SHEXP_FF,
            rope_finetuned: false,
            with_rope_freqs: false,
            fused_qkv: true,
            with_qkv_bias: false,
            with_attn_out_bias: false,
            // `mamba-base.cpp` passes `ssm_conv1d_b` directly to `ggml_add` in llama.cpp.
            with_conv_bias: true,
            with_ffn_bias: false,
            tied_output: true,
            embedding_scale: 1.8,
            residual_scale: 0.4,
            attention_scale: 0.0,
            logit_scale: 2.0,
            quant: false,
        }
    }

    const fn moe_ungated() -> Self {
        Self {
            ne: NE,
            nff: NFF,
            moe: true,
            with_gate_exps: false,
            shexp_ff: 0,
            rope_finetuned: true,
            with_rope_freqs: false,
            fused_qkv: false,
            with_qkv_bias: false,
            with_attn_out_bias: false,
            with_conv_bias: true,
            with_ffn_bias: false,
            tied_output: false,
            embedding_scale: 0.0,
            residual_scale: 0.5,
            attention_scale: 0.0,
            logit_scale: 0.0,
            quant: false,
        }
    }
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn common_tokenizer_meta() -> Vec<(String, Meta)> {
    vec![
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
    ]
}

fn granite_hybrid_model(opts: GraniteHybridOpts) -> SyntheticModel {
    let arch = "granitehybrid";
    let mk = |k: &str| format!("{arch}.{k}");
    let u = |k: &str, v: usize| (mk(k), Meta::U32(v as u32));
    let mat_fill = |scale: f32, qdt: DType| {
        if opts.quant {
            Fill::Quant(qdt)
        } else {
            Fill::Rand(scale)
        }
    };

    let d_inner = 2 * opts.ne;
    let cc = d_inner + 2 * N_GROUP * D_STATE;
    let d_in_proj = 2 * d_inner + 2 * N_GROUP * D_STATE + DT_RANK;

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", opts.ne),
        u("attention.head_count", N_HEAD),
        (
            mk("attention.head_count_kv"),
            Meta::U32Arr(KV_PER_LAYER.to_vec()),
        ),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("feed_forward_length", opts.nff),
        u("rope.dimension_count", HD),
        (mk("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (
            mk("rope.scaling.finetuned"),
            Meta::Bool(opts.rope_finetuned),
        ),
        u("ssm.conv_kernel", D_CONV),
        u("ssm.inner_size", d_inner),
        u("ssm.state_size", D_STATE),
        u("ssm.time_step_rank", DT_RANK),
        u("ssm.group_count", N_GROUP),
    ];
    if opts.embedding_scale != 0.0 {
        meta.push((mk("embedding_scale"), Meta::F32(opts.embedding_scale)));
    }
    if opts.residual_scale != 0.0 {
        meta.push((mk("residual_scale"), Meta::F32(opts.residual_scale)));
    }
    if opts.attention_scale != 0.0 {
        meta.push((mk("attention.scale"), Meta::F32(opts.attention_scale)));
    }
    if opts.logit_scale != 0.0 {
        meta.push((mk("logit_scale"), Meta::F32(opts.logit_scale)));
    }
    if opts.moe {
        meta.push(u("expert_count", N_EXPERT));
        meta.push(u("expert_used_count", N_USED));
        if opts.shexp_ff > 0 {
            meta.push(u("expert_shared_feed_forward_length", opts.shexp_ff));
        }
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![opts.ne, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, 13)),
        ),
    ];
    if !opts.tied_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![opts.ne, VOCAB],
            Fill::Rand(0.35),
        ));
    }
    if opts.with_rope_freqs {
        tensors.push(TensorSpec::new(
            "rope_freqs.weight",
            vec![HD / 2],
            Fill::Exact(varied_gain(HD / 2, 9)),
        ));
    }

    for (l, &n_kv) in KV_PER_LAYER.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        let decays: Vec<f32> = (0..DT_RANK).map(|h| -0.65 - 0.15 * h as f32).collect();
        let skip_d: Vec<f32> = (0..DT_RANK).map(|h| 0.4 + 0.2 * h as f32).collect();
        let dt_bias: Vec<f32> = (0..DT_RANK).map(|h| -1.5 + 1.1 * h as f32).collect();

        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 3 + 2)),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_norm.weight"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 5 + 4)),
        ));

        if n_kv == 0 {
            tensors.push(TensorSpec::new(
                p("ssm_in.weight"),
                vec![opts.ne, d_in_proj],
                mat_fill(0.25, DType::Q8_0),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_conv1d.weight"),
                vec![D_CONV, cc],
                Fill::Rand(0.25),
            ));
            if opts.with_conv_bias {
                tensors.push(TensorSpec::new(
                    p("ssm_conv1d.bias"),
                    vec![cc],
                    Fill::Rand(0.15),
                ));
            }
            tensors.push(TensorSpec::new(
                p("ssm_dt.bias"),
                vec![DT_RANK],
                Fill::Exact(dt_bias),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_a"),
                vec![1, DT_RANK],
                Fill::Exact(decays),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_d"),
                vec![1, DT_RANK],
                Fill::Exact(skip_d),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_norm.weight"),
                vec![d_inner / N_GROUP, N_GROUP],
                Fill::Exact(varied_gain(d_inner, l * 7 + 1)),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_out.weight"),
                vec![d_inner, opts.ne],
                mat_fill(0.25, DType::Q8_0),
            ));
        } else {
            if opts.fused_qkv {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![opts.ne, (N_HEAD + 2 * N_KV) * HD],
                    mat_fill(0.3, DType::Q8_0),
                ));
            } else {
                tensors.push(TensorSpec::new(
                    p("attn_q.weight"),
                    vec![opts.ne, N_HEAD * HD],
                    mat_fill(0.3, DType::Q8_0),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_k.weight"),
                    vec![opts.ne, N_KV * HD],
                    mat_fill(0.3, DType::Q8_0),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_v.weight"),
                    vec![opts.ne, N_KV * HD],
                    mat_fill(0.3, DType::Q8_0),
                ));
            }
            if opts.with_qkv_bias {
                tensors.push(TensorSpec::new(
                    p("attn_q.bias"),
                    vec![N_HEAD * HD],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_k.bias"),
                    vec![N_KV * HD],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_v.bias"),
                    vec![N_KV * HD],
                    Fill::Rand(0.15),
                ));
            }
            tensors.push(TensorSpec::new(
                p("attn_output.weight"),
                vec![N_HEAD * HD, opts.ne],
                mat_fill(0.25, DType::Q8_0),
            ));
            if opts.with_attn_out_bias {
                tensors.push(TensorSpec::new(
                    p("attn_output.bias"),
                    vec![opts.ne],
                    Fill::Rand(0.15),
                ));
            }
        }

        if opts.moe {
            tensors.push(TensorSpec::new(
                p("ffn_gate_inp.weight"),
                vec![opts.ne, N_EXPERT],
                Fill::Rand(0.35),
            ));
            if opts.with_gate_exps {
                tensors.push(TensorSpec::new(
                    p("ffn_gate_exps.weight"),
                    vec![opts.ne, opts.nff, N_EXPERT],
                    mat_fill(0.25, DType::Q4K),
                ));
            }
            tensors.push(TensorSpec::new(
                p("ffn_up_exps.weight"),
                vec![opts.ne, opts.nff, N_EXPERT],
                mat_fill(0.25, DType::Q4K),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_down_exps.weight"),
                vec![opts.nff, opts.ne, N_EXPERT],
                mat_fill(0.25, DType::Q5_0),
            ));
            if opts.shexp_ff > 0 {
                tensors.push(TensorSpec::new(
                    p("ffn_gate_shexp.weight"),
                    vec![opts.ne, opts.shexp_ff],
                    mat_fill(0.25, DType::Q4K),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_up_shexp.weight"),
                    vec![opts.ne, opts.shexp_ff],
                    mat_fill(0.25, DType::Q4K),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down_shexp.weight"),
                    vec![opts.shexp_ff, opts.ne],
                    mat_fill(0.25, DType::Q5_0),
                ));
            }
        } else {
            tensors.push(TensorSpec::new(
                p("ffn_gate.weight"),
                vec![opts.ne, opts.nff],
                mat_fill(0.25, DType::Q4K),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_up.weight"),
                vec![opts.ne, opts.nff],
                mat_fill(0.25, DType::Q4K),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_down.weight"),
                vec![opts.nff, opts.ne],
                mat_fill(0.25, DType::Q5_0),
            ));
            if opts.with_ffn_bias {
                tensors.push(TensorSpec::new(
                    p("ffn_gate.bias"),
                    vec![opts.nff],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_up.bias"),
                    vec![opts.nff],
                    Fill::Rand(0.15),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down.bias"),
                    vec![opts.ne],
                    Fill::Rand(0.15),
                ));
            }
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
        .expect("synthetic granitehybrid load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

#[test]
fn synthetic_granitehybrid_parses_and_refuses_non_cpu_backends() {
    let tmp = TempGguf::write(
        "granitehybrid-refuse",
        &granite_hybrid_model(GraniteHybridOpts::dense_full()),
    );
    let loaded = load(&tmp, ORACLE_KV).expect("granitehybrid loads");
    let c = loaded.config();
    assert!(c.granite_hybrid && !c.permute_qk_neox && !c.qk_norm && c.qkv_bias);
    assert!(c.is_mamba2_layer(0) && c.is_recurrent_layer(0));
    assert!(!c.is_mamba2_layer(1) && !c.is_recurrent_layer(1));
    assert!(c.has_unrewindable_state() && !c.can_truncate_to_depth());

    let vk_err = loaded
        .prefill_logits_vulkan(SHORT_PROMPT)
        .expect_err("vulkan must refuse granitehybrid");
    assert!(
        format!("{vk_err:#}")
            .contains("arch=granitehybrid on the vulkan backend is not yet implemented"),
        "unexpected vulkan refusal: {vk_err:#}"
    );
    let vk_sess_err = loaded
        .vulkan_session_default()
        .err()
        .expect("vulkan session must refuse granitehybrid");
    assert!(
        format!("{vk_sess_err:#}")
            .contains("arch=granitehybrid on the vulkan backend is not yet implemented"),
        "unexpected vulkan session refusal: {vk_sess_err:#}"
    );
}

#[test]
fn synthetic_granitehybrid_cpu_logits_match_llama_cpp() {
    for (tag, opts, fixtures) in [
        (
            "granitehybrid-dense-oracle",
            GraniteHybridOpts::dense_full(),
            DENSE_FIXTURES,
        ),
        (
            "granitehybrid-moe-oracle",
            GraniteHybridOpts::moe_nope(),
            MOE_FIXTURES,
        ),
    ] {
        let model = granite_hybrid_model(opts);
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, ORACLE_KV).expect("synthetic granitehybrid load");

        for (prompt, fixture_rel) in PROMPTS.into_iter().zip(fixtures) {
            let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
            let (fixture_tokens, want) = llama_fixture::read_oracle_fixture(fixture_rel);
            assert_eq!(fixture_tokens, prompt, "fixture token mismatch");
            assert_eq!(want.len(), VOCAB, "fixture logit length mismatch");
            let err = max_abs_diff(&want, &got);
            println!(
                "{tag} at {} tokens vs llama.cpp max |logit diff| {err:e}",
                prompt.len()
            );
            assert!(
                err < ORACLE_MAX_ABS,
                "{tag} at {} tokens misses llama.cpp by {err} (bound {ORACLE_MAX_ABS})",
                prompt.len()
            );
        }
    }

    let ungated = granite_hybrid_model(GraniteHybridOpts::moe_ungated());
    let got = cpu_logits("granitehybrid-ungated-oracle", &ungated, LONG_PROMPT);
    let (fixture_tokens, want) = llama_fixture::read_oracle_fixture(UNGATED_MOE_FIXTURE);
    assert_eq!(fixture_tokens, LONG_PROMPT);
    assert_eq!(want.len(), VOCAB);
    let err = max_abs_diff(&want, &got);
    println!("granitehybrid-ungated at 10 tokens vs llama.cpp max |logit diff| {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "granitehybrid-ungated misses llama.cpp by {err} (bound {ORACLE_MAX_ABS})"
    );
}

#[test]
fn synthetic_granitehybrid_ablations_move_logits() {
    let base_want = cpu_logits(
        "gh-ablate-base",
        &granite_hybrid_model(GraniteHybridOpts::dense_full()),
        LONG_PROMPT,
    );
    assert!(base_want.iter().all(|v| v.is_finite()));

    let set_suffix = |suffix: &str, val: f32| {
        let mut m = granite_hybrid_model(GraniteHybridOpts::dense_full());
        for t in m.tensors.iter_mut().filter(|t| t.name.ends_with(suffix)) {
            t.fill = Fill::Exact(vec![val; t.numel()]);
        }
        m
    };

    for (label, suffix, val) in [
        ("ssm_a", ".ssm_a", 0.0),
        ("ssm_d", ".ssm_d", 0.0),
        ("ssm_dt.bias", ".ssm_dt.bias", 0.0),
        ("ssm_conv1d.bias", ".ssm_conv1d.bias", 0.0),
        ("ssm_norm.weight", ".ssm_norm.weight", 1.0),
        ("ssm_out.weight", ".ssm_out.weight", 0.0),
        ("attn_q.bias", ".attn_q.bias", 0.0),
        ("attn_k.bias", ".attn_k.bias", 0.0),
        ("attn_output.bias", ".attn_output.bias", 0.0),
        ("ffn_gate.bias", ".ffn_gate.bias", 0.0),
        ("ffn_up.bias", ".ffn_up.bias", 0.0),
        ("ffn_down.bias", ".ffn_down.bias", 0.0),
        ("rope_freqs.weight", "rope_freqs.weight", 1.0),
    ] {
        let moved = max_abs_diff(
            &base_want,
            &cpu_logits(
                &format!("gh-ablate-{label}"),
                &set_suffix(suffix, val),
                LONG_PROMPT,
            ),
        );
        println!("synthetic granitehybrid ablated {label}: max|Δ| {moved:e}");
        assert!(moved > MOVE_MIN_ABS, "{label} moved logits by only {moved}");
    }

    for (label, opts) in [
        (
            "no-embedding-scale",
            GraniteHybridOpts {
                embedding_scale: 0.0,
                ..GraniteHybridOpts::dense_full()
            },
        ),
        (
            "no-residual-scale",
            GraniteHybridOpts {
                residual_scale: 0.0,
                ..GraniteHybridOpts::dense_full()
            },
        ),
        (
            "no-attention-scale",
            GraniteHybridOpts {
                attention_scale: 0.0,
                ..GraniteHybridOpts::dense_full()
            },
        ),
        (
            "no-logit-scale",
            GraniteHybridOpts {
                logit_scale: 0.0,
                ..GraniteHybridOpts::dense_full()
            },
        ),
        (
            "nope",
            GraniteHybridOpts {
                rope_finetuned: false,
                ..GraniteHybridOpts::dense_full()
            },
        ),
    ] {
        let moved = max_abs_diff(
            &base_want,
            &cpu_logits(
                &format!("gh-ablate-{label}"),
                &granite_hybrid_model(opts),
                LONG_PROMPT,
            ),
        );
        println!("synthetic granitehybrid ablated {label}: max|Δ| {moved:e}");
        assert!(moved > MOVE_MIN_ABS, "{label} moved logits by only {moved}");
    }

    // Shared expert moves MoE logits.
    let moe_base = cpu_logits(
        "gh-moe-ablate-base",
        &granite_hybrid_model(GraniteHybridOpts::moe_nope()),
        LONG_PROMPT,
    );
    let moe_no_shexp = cpu_logits(
        "gh-moe-ablate-shexp",
        &granite_hybrid_model(GraniteHybridOpts {
            shexp_ff: 0,
            ..GraniteHybridOpts::moe_nope()
        }),
        LONG_PROMPT,
    );
    let shexp_moved = max_abs_diff(&moe_base, &moe_no_shexp);
    println!("synthetic granitehybrid ablated shared-expert: max|Δ| {shexp_moved:e}");
    assert!(
        shexp_moved > MOVE_MIN_ABS,
        "shared expert moved logits by only {shexp_moved}"
    );

    // Dense variant without `ssm_conv1d.bias` loads and produces finite logits.
    let no_conv_bias = granite_hybrid_model(GraniteHybridOpts {
        with_conv_bias: false,
        ..GraniteHybridOpts::dense_full()
    });
    let no_cb_logits = cpu_logits("gh-no-conv-bias", &no_conv_bias, LONG_PROMPT);
    assert_eq!(no_cb_logits.len(), VOCAB);
    assert!(no_cb_logits.iter().all(|v| v.is_finite()));
}

#[test]
fn synthetic_granitehybrid_cpu_rows_give_the_same_bits_in_any_chunks() {
    let quant_dense = GraniteHybridOpts {
        ne: 256,
        nff: 256,
        quant: true,
        ..GraniteHybridOpts::dense_full()
    };
    let quant_moe = GraniteHybridOpts {
        ne: 256,
        nff: 256,
        shexp_ff: 256,
        quant: true,
        ..GraniteHybridOpts::moe_nope()
    };
    let quant_ungated_moe = GraniteHybridOpts {
        ne: 256,
        nff: 256,
        quant: true,
        ..GraniteHybridOpts::moe_ungated()
    };
    for (label, mut model) in [
        (
            "synthetic granitehybrid dense",
            granite_hybrid_model(GraniteHybridOpts::dense_full()),
        ),
        (
            "synthetic granitehybrid quantized dense",
            granite_hybrid_model(quant_dense),
        ),
        (
            "synthetic granitehybrid quantized moe",
            granite_hybrid_model(quant_moe),
        ),
        (
            "synthetic granitehybrid quantized ungated moe",
            granite_hybrid_model(quant_ungated_moe),
        ),
    ] {
        for (k, v) in &mut model.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(VOCAB as u32);
            }
        }
        let tmp = TempGguf::write(label, &model);
        let load_fn = |cfg| {
            infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("granitehybrid load")
        };
        row_identity::assert_row_count_identity(
            label,
            &load_fn,
            &infr_llama::EngineConfig::default(),
            LONG_PROMPT,
            4,
            &[64, 5, 3, 1],
        );
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_granitehybrid_regenerate_llama_cpp_fixtures() {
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

    struct RegenSpec {
        tag: &'static str,
        label: &'static str,
        opts: GraniteHybridOpts,
        runs: &'static [(&'static [u32], &'static str)],
    }
    let specs = [
        RegenSpec {
            tag: "gh-dense-regen",
            label: "granitehybrid (dense)",
            opts: GraniteHybridOpts::dense_full(),
            runs: &[
                (SHORT_PROMPT, DENSE_FIXTURES[0]),
                (LONG_PROMPT, DENSE_FIXTURES[1]),
            ],
        },
        RegenSpec {
            tag: "gh-moe-regen",
            label: "granitehybrid (moe)",
            opts: GraniteHybridOpts::moe_nope(),
            runs: &[
                (SHORT_PROMPT, MOE_FIXTURES[0]),
                (LONG_PROMPT, MOE_FIXTURES[1]),
            ],
        },
        RegenSpec {
            tag: "gh-ungated-regen",
            label: "granitehybrid (ungated moe)",
            opts: GraniteHybridOpts::moe_ungated(),
            runs: &[(LONG_PROMPT, UNGATED_MOE_FIXTURE)],
        },
    ];

    for RegenSpec {
        tag,
        label,
        opts,
        runs,
    } in specs
    {
        let model = granite_hybrid_model(opts);
        let tmp = TempGguf::write(tag, &model);
        for &(prompt, fixture) in runs {
            let text: String = prompt.iter().map(|&i| token_text(i)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
            assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
            assert_eq!(logits.len(), VOCAB);
            let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
            let mut out = format!(
                "# llama.cpp logits for the synthetic {label} of synthetic_granitehybrid.rs at\n\
                 # the last position of its prompt, one per vocabulary id.\n\
                 # llama.cpp {version}, on the CPU (`--device none`).\n\
                 # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
                 #   -p infr-llama --test synthetic_granitehybrid -- --ignored \\\n\
                 #   synthetic_granitehybrid_regenerate_llama_cpp_fixtures\n\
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
}
