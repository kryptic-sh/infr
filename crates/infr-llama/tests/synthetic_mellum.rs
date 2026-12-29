//! Synthetic-GGUF harness for `mellum`: per-head pre-RoPE QK-norm + full-head NEOX RoPE
//! (`Op::QkNormRope`), optional sliding-window attention pattern (`dense_first = false`, default
//! period 4, optional `rope.freq_base_swa` override), fused/split QKV with optional Q/K/V biases,
//! routed MoE without `exp_probs_b.bias` or shared expert (default softmax with
//! `expert_weights_norm = true`, optional sigmoid and `expert_weights_norm = false`,
//! `expert_feed_forward_length` fallback from `feed_forward_length`), skipped trailing NextN
//! blocks, chunked prefill bit-identity, and explicit refusals on non-CPU backends.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_mellum --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_mellum -- --ignored \
//!     synthetic_mellum_regenerate_llama_cpp_fixtures
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, read_oracle_fixture, token_text};
use std::fmt::Write as _;

const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 1.0e4;
const SWA_ROPE_THETA: f32 = 5.0e3;
const RMS_EPS: f32 = 1.0e-6;

const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const MELLUM_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_mellum_short_llama_cpp.txt",
    "tests/fixtures/synthetic_mellum_llama_cpp.txt",
];
const MELLUM_SIGMOID_FUSED_FIXTURE: &str =
    "tests/fixtures/synthetic_mellum_sigmoid_fused_llama_cpp.txt";

const ORACLE_MAX_ABS: f32 = 1e-4;
const MOVE_MIN_ABS: f32 = 1e-3;
const ORACLE_KV: &str = "f32";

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

fn fill_weight(quant: bool, scale: f32) -> Fill {
    if quant {
        Fill::Quant(DType::Q8_0)
    } else {
        Fill::Rand(scale)
    }
}

#[derive(Clone, Copy)]
struct MellumOpts {
    ne: usize,
    hd: usize,
    n_trunk: usize,
    n_nextn: usize,
    swa: Option<u32>,
    swa_base: Option<f32>,
    gating_func: Option<u32>,
    weights_norm: Option<bool>,
    fused_qkv: bool,
    with_qkv_bias: bool,
    expert_ff_fallback: bool,
    quant: bool,
}

impl Default for MellumOpts {
    fn default() -> Self {
        Self {
            ne: NE,
            hd: HD,
            n_trunk: 4,
            n_nextn: 1,
            swa: Some(6),
            swa_base: Some(SWA_ROPE_THETA),
            gating_func: None,
            weights_norm: None,
            fused_qkv: false,
            with_qkv_bias: false,
            expert_ff_fallback: false,
            quant: false,
        }
    }
}

fn mellum_sigmoid_fused_opts() -> MellumOpts {
    MellumOpts {
        n_trunk: 3,
        n_nextn: 0,
        swa: None,
        swa_base: None,
        gating_func: Some(2),
        weights_norm: Some(false),
        fused_qkv: true,
        with_qkv_bias: true,
        expert_ff_fallback: true,
        ..Default::default()
    }
}

fn mellum_model(opts: MellumOpts) -> SyntheticModel {
    let n_all = opts.n_trunk + opts.n_nextn;
    let ne = opts.ne;
    let hd = opts.hd;
    let qrow = N_HEAD * hd;
    let kvrow = N_KV * hd;
    let k = |key: &str| format!("mellum.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("mellum".into())),
        u("block_count", n_all),
        u("context_length", 64),
        u("embedding_length", ne),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", hd),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
    ];
    if opts.expert_ff_fallback {
        meta.push(u("feed_forward_length", N_FF_EXP * N_USED));
        meta.push(u("expert_feed_forward_length", 0));
    } else {
        meta.push(u("expert_feed_forward_length", N_FF_EXP));
    }
    if opts.n_nextn > 0 {
        meta.push(u("nextn_predict_layers", opts.n_nextn));
    }
    if let Some(w) = opts.swa {
        meta.push((k("attention.sliding_window"), Meta::U32(w)));
    }
    if let Some(b) = opts.swa_base {
        meta.push((k("rope.freq_base_swa"), Meta::F32(b)));
    }
    if let Some(gf) = opts.gating_func {
        meta.push((k("expert_gating_func"), Meta::U32(gf)));
    }
    if let Some(wn) = opts.weights_norm {
        meta.push((k("expert_weights_norm"), Meta::Bool(wn)));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 11)),
        ),
        TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            fill_weight(opts.quant, 0.25),
        ),
    ];

    for l in 0..n_all {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        tensors.push(w(
            "attn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 1)),
        ));
        if opts.fused_qkv {
            tensors.push(w(
                "attn_qkv.weight",
                vec![ne, qrow + 2 * kvrow],
                fill_weight(opts.quant, 0.25),
            ));
        } else {
            tensors.push(w(
                "attn_q.weight",
                vec![ne, qrow],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "attn_k.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "attn_v.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.25),
            ));
        }
        if opts.with_qkv_bias {
            tensors.push(w("attn_q.bias", vec![qrow], Fill::Rand(0.08)));
            tensors.push(w("attn_k.bias", vec![kvrow], Fill::Rand(0.08)));
            tensors.push(w("attn_v.bias", vec![kvrow], Fill::Rand(0.08)));
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, ne],
            fill_weight(opts.quant, 0.2),
        ));
        tensors.push(w(
            "attn_q_norm.weight",
            vec![hd],
            Fill::Exact(varied_gain(hd, l * 5 + 2)),
        ));
        tensors.push(w(
            "attn_k_norm.weight",
            vec![hd],
            Fill::Exact(varied_gain(hd, l * 7 + 3)),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 6)),
        ));
        tensors.push(w(
            "ffn_gate_inp.weight",
            vec![ne, N_EXPERT],
            Fill::Rand(0.35),
        ));
        tensors.push(w(
            "ffn_gate_exps.weight",
            vec![ne, N_FF_EXP, N_EXPERT],
            fill_weight(opts.quant, 0.2),
        ));
        tensors.push(w(
            "ffn_up_exps.weight",
            vec![ne, N_FF_EXP, N_EXPERT],
            fill_weight(opts.quant, 0.2),
        ));
        tensors.push(w(
            "ffn_down_exps.weight",
            vec![N_FF_EXP, ne, N_EXPERT],
            fill_weight(opts.quant, 0.2),
        ));
        if l >= opts.n_trunk {
            tensors.push(w(
                "nextn.eh_proj.weight",
                vec![2 * ne, ne],
                Fill::Rand(0.15),
            ));
            tensors.push(w(
                "nextn.enorm.weight",
                vec![ne],
                Fill::Exact(varied_gain(ne, 13)),
            ));
            tensors.push(w(
                "nextn.hnorm.weight",
                vec![ne],
                Fill::Exact(varied_gain(ne, 17)),
            ));
            tensors.push(w(
                "nextn.shared_head_norm.weight",
                vec![ne],
                Fill::Exact(varied_gain(ne, 19)),
            ));
        }
    }
    SyntheticModel { meta, tensors }
}

fn load_with_kv(tmp: &TempGguf, kv: &str) -> anyhow::Result<infr_llama::SeamModel> {
    let mut cfg = infr_testkit::env_device_config();
    let dt = infr_core::budget::parse_kv_dtype(kv).expect("a KV format name");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v_specified = true;
    infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
}

fn cpu_logits(tag: &str, model: &SyntheticModel, prompt: &[u32]) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    load_with_kv(&tmp, ORACLE_KV)
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

fn with_constant(model: &SyntheticModel, name: &str, v: f32) -> SyntheticModel {
    let mut m = SyntheticModel {
        meta: model.meta.clone(),
        tensors: model.tensors.clone(),
    };
    let t = m
        .tensors
        .iter_mut()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no tensor {name}"));
    t.fill = Fill::Exact(vec![v; t.shape.iter().product()]);
    m
}

#[test]
fn synthetic_mellum_parses_and_refuses_metal_and_ep() {
    let tmp = TempGguf::write("mellum-refuse", &mellum_model(MellumOpts::default()));
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("mellum loads");
    let c = loaded.config();
    assert!(c.mellum && c.qk_norm && !c.permute_qk_neox && !c.sandwich_norm);
    assert_eq!((c.n_layer, c.n_layer_nextn, c.swa_window), (4, 1, 6));
    assert!(c.is_swa_layer(0) && c.is_swa_layer(1) && c.is_swa_layer(2));
    assert!(!c.is_swa_layer(3));
    assert_eq!(c.layer_rope_theta(0), SWA_ROPE_THETA);
    assert_eq!(c.layer_rope_theta(3), ROPE_THETA);
    let mc = c.moe.expect("moe");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w);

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
        .expect_err("metal must refuse mellum")
        .to_string();
    assert!(
        metal_err.contains("arch=mellum on the metal backend is not yet implemented")
            || metal_err.contains("macOS only"),
        "unexpected metal refusal: {metal_err}"
    );
    let ep_err = loaded
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse mellum")
        .to_string();
    assert!(
        ep_err.contains("mellum") && ep_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_err}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_mellum_vulkan_matches_cpu() {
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
            "mellum-swa-f32-vk",
            mellum_model(MellumOpts::default()),
            2.0e-3f32,
            false,
        ),
        (
            "mellum-sigmoid-fused-f32-vk",
            mellum_model(mellum_sigmoid_fused_opts()),
            2.0e-3f32,
            false,
        ),
        (
            "mellum-swa-q8-vk",
            mellum_model(MellumOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            }),
            5.0e-3f32,
            true,
        ),
        (
            "mellum-sigmoid-fused-q8-vk",
            mellum_model(MellumOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..mellum_sigmoid_fused_opts()
            }),
            5.0e-3f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("mellum Vulkan load");
        if !is_quant {
            for prompt in PROMPTS {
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
fn synthetic_mellum_cpu_logits_match_llama_cpp() {
    let model = mellum_model(MellumOpts::default());
    let tmp = TempGguf::write("mellum-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic mellum load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(MELLUM_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "mellum ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "mellum ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let sf_model = mellum_model(mellum_sigmoid_fused_opts());
    let (tokens, want) = read_oracle_fixture(MELLUM_SIGMOID_FUSED_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("mellum-sigmoid-fused-oracle", &sf_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "mellum-sigmoid-fused ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "mellum sigmoid fused misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_mellum_ablations_move_logits() {
    let base = mellum_model(MellumOpts::default());
    let base_logits = cpu_logits("mellum-ablate-base", &base, LONG_PROMPT);
    assert!(base_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "attn_q_norm (swa layer)",
            with_constant(&base, "blk.0.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm (full layer 3)",
            with_constant(&base, "blk.3.attn_k_norm.weight", 1.0),
        ),
        (
            "swa window (6 vs none)",
            mellum_model(MellumOpts {
                swa: None,
                swa_base: None,
                ..Default::default()
            }),
        ),
        (
            "rope.freq_base_swa",
            mellum_model(MellumOpts {
                swa_base: Some(1.0e5),
                ..Default::default()
            }),
        ),
        (
            "router weights",
            with_constant(&base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "moe experts",
            with_constant(&base, "blk.2.ffn_down_exps.weight", 0.0),
        ),
        (
            "softmax vs sigmoid gating",
            mellum_model(MellumOpts {
                gating_func: Some(2),
                ..Default::default()
            }),
        ),
        (
            "expert_weights_norm",
            mellum_model(MellumOpts {
                weights_norm: Some(false),
                ..Default::default()
            }),
        ),
    ] {
        let moved = max_abs_diff(
            &base_logits,
            &cpu_logits(&format!("mellum-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("mellum ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "mellum ablation {what} moved logits by only {moved}"
        );
    }

    let sf_base = mellum_model(mellum_sigmoid_fused_opts());
    let sf_logits = cpu_logits("mellum-sf-ablate-base", &sf_base, LONG_PROMPT);
    for (what, ablated) in [
        (
            "qkv bias",
            with_constant(&sf_base, "blk.0.attn_q.bias", 0.0),
        ),
        (
            "attn_q_norm (fused qkv)",
            with_constant(&sf_base, "blk.0.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm (fused qkv)",
            with_constant(&sf_base, "blk.0.attn_k_norm.weight", 1.0),
        ),
        (
            "router weights (sigmoid)",
            with_constant(&sf_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
    ] {
        let moved = max_abs_diff(
            &sf_logits,
            &cpu_logits(&format!("mellum-sf-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("mellum sigmoid-fused ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "mellum sigmoid-fused ablation {what} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_mellum_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (label, mut model) in [
        (
            "synthetic mellum swa quantized",
            mellum_model(MellumOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic mellum sigmoid fused quantized",
            mellum_model(MellumOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..mellum_sigmoid_fused_opts()
            }),
        ),
    ] {
        for (k, v) in &mut model.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(VOCAB as u32);
            }
        }
        let tmp = TempGguf::write(label, &model);
        let load = |cfg| {
            infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
        };
        row_identity::assert_row_count_identity(
            label,
            &load,
            &infr_llama::EngineConfig::default(),
            LONG_PROMPT,
            4,
            &[64, 5, 3, 1],
        );
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_mellum_regenerate_llama_cpp_fixtures() {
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

    let mut cases: Vec<(&str, &str, SyntheticModel, &[u32], &str)> = Vec::new();
    for (prompt, fixture) in PROMPTS.into_iter().zip(MELLUM_FIXTURES) {
        cases.push((
            "mellum-regen",
            "mellum (SWA + freq_base_swa + QK-norm + softmax + NextN)",
            mellum_model(MellumOpts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "mellum-sigmoid-fused-regen",
        "mellum (no SWA + fused QKV + QKV bias + sigmoid + norm_w=false + ff fallback)",
        mellum_model(mellum_sigmoid_fused_opts()),
        LONG_PROMPT,
        MELLUM_SIGMOID_FUSED_FIXTURE,
    ));

    for (tag, label, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(tag, &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_mellum.rs at\n\
             # the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_mellum -- --ignored \\\n\
             #   synthetic_mellum_regenerate_llama_cpp_fixtures\n\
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
