//! Synthetic-GGUF harness for `apertus` (`llama.cpp/src/models/apertus.cpp`): GQA with
//! per-head pre-RoPE Q/K RMSNorm + full-head NEOX RoPE (`Op::QkNormRope`, optional
//! `rope_freqs.weight` divisors), fused or split QKV with optional Q/K/V and `attn_output` biases,
//! ungated FFN (`ffn_up` -> `Op::Xielu` with per-layer `alpha_n`/`alpha_p`/`beta`/`eps` ->
//! `ffn_down`), required `output.weight`, chunked prefill bit-identity, Vulkan GPU parity, and
//! explicit refusals on unsupported backends (`expert_parallel`).
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_apertus --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_apertus -- --ignored \
//!     synthetic_apertus_regenerate_llama_cpp_fixtures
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
const N_FF: usize = 96;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 1.2e7;
const RMS_EPS: f32 = 1.0e-5;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const APERTUS_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_apertus_short_llama_cpp.txt",
    "tests/fixtures/synthetic_apertus_llama_cpp.txt",
];
const APERTUS_FUSED_BIAS_FIXTURE: &str =
    "tests/fixtures/synthetic_apertus_fused_bias_llama_cpp.txt";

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
struct ApertusOpts {
    ne: usize,
    hd: usize,
    n_layer: usize,
    per_layer_xielu: bool,
    alpha_n: f32,
    alpha_p: f32,
    beta: f32,
    eps: f32,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_out_bias: bool,
    with_rope_freqs: bool,
    quant: bool,
}

impl Default for ApertusOpts {
    fn default() -> Self {
        Self {
            ne: NE,
            hd: HD,
            n_layer: 3,
            per_layer_xielu: true,
            alpha_n: 0.35,
            alpha_p: -0.2,
            beta: 0.5,
            eps: -1e-4,
            fused_qkv: false,
            with_qkv_bias: false,
            with_out_bias: false,
            with_rope_freqs: false,
            quant: false,
        }
    }
}

fn apertus_fused_bias_opts() -> ApertusOpts {
    ApertusOpts {
        per_layer_xielu: false,
        fused_qkv: true,
        with_qkv_bias: true,
        with_out_bias: true,
        with_rope_freqs: true,
        ..Default::default()
    }
}

fn apertus_model(opts: ApertusOpts) -> SyntheticModel {
    let ne = opts.ne;
    let hd = opts.hd;
    let qrow = N_HEAD * hd;
    let kvrow = N_KV * hd;
    let k = |key: &str| format!("apertus.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("apertus".into())),
        u("block_count", opts.n_layer),
        u("context_length", 64),
        u("embedding_length", ne),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", hd),
        u("feed_forward_length", N_FF),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
    ];
    if opts.per_layer_xielu {
        let arr = |base: f32, step: f32| {
            Meta::F32Arr((0..opts.n_layer).map(|l| base + l as f32 * step).collect())
        };
        meta.extend([
            ("xielu.alpha_n".into(), arr(opts.alpha_n, 0.12)),
            ("xielu.alpha_p".into(), arr(opts.alpha_p, 0.15)),
            ("xielu.beta".into(), arr(opts.beta, 0.08)),
            ("xielu.eps".into(), arr(opts.eps, -2e-3)),
        ]);
    } else {
        meta.extend([
            ("xielu.alpha_n".into(), Meta::F32(opts.alpha_n)),
            ("xielu.alpha_p".into(), Meta::F32(opts.alpha_p)),
            ("xielu.beta".into(), Meta::F32(opts.beta)),
            ("xielu.eps".into(), Meta::F32(opts.eps)),
        ]);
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
    if opts.with_rope_freqs {
        let freqs: Vec<f32> = (0..hd / 2)
            .map(|i| 1.0 + 0.35 * (i as f32 / (hd / 2) as f32))
            .collect();
        tensors.push(TensorSpec::new(
            "rope_freqs.weight",
            vec![hd / 2],
            Fill::Exact(freqs),
        ));
    }

    for l in 0..opts.n_layer {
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
        if opts.with_out_bias {
            tensors.push(w("attn_output.bias", vec![ne], Fill::Rand(0.06)));
        }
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
            "ffn_up.weight",
            vec![ne, N_FF],
            fill_weight(opts.quant, 0.25),
        ));
        tensors.push(w(
            "ffn_down.weight",
            vec![N_FF, ne],
            fill_weight(opts.quant, 0.2),
        ));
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
fn synthetic_apertus_parses_config() {
    let tmp = TempGguf::write("apertus-parse", &apertus_model(ApertusOpts::default()));
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("apertus loads");
    let c = loaded.config();
    assert!(c.apertus && c.qk_norm && !c.permute_qk_neox && c.rope_freq_factors);
    assert_eq!((c.n_layer, c.n_head, c.n_kv, c.head_dim), (3, 4, 2, 16));
}

#[test]
fn synthetic_apertus_cpu_logits_match_llama_cpp() {
    let model = apertus_model(ApertusOpts::default());
    let tmp = TempGguf::write("apertus-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic apertus load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(APERTUS_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "apertus ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "apertus ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let fb_model = apertus_model(apertus_fused_bias_opts());
    let (tokens, want) = read_oracle_fixture(APERTUS_FUSED_BIAS_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("apertus-fused-bias-oracle", &fb_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "apertus-fused-bias ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "apertus fused+bias misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_apertus_ablations_move_logits() {
    let base = apertus_model(ApertusOpts::default());
    let base_logits = cpu_logits("apertus-ablate-base", &base, LONG_PROMPT);
    assert!(base_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "xielu.alpha_n",
            apertus_model(ApertusOpts {
                alpha_n: 1.5,
                ..Default::default()
            }),
        ),
        (
            "xielu.alpha_p",
            apertus_model(ApertusOpts {
                alpha_p: 1.2,
                ..Default::default()
            }),
        ),
        (
            "xielu.beta",
            apertus_model(ApertusOpts {
                beta: 1.25,
                ..Default::default()
            }),
        ),
        (
            "xielu.eps",
            apertus_model(ApertusOpts {
                eps: -0.5,
                ..Default::default()
            }),
        ),
        (
            "attn_q_norm",
            with_constant(&base, "blk.0.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm",
            with_constant(&base, "blk.1.attn_k_norm.weight", 1.0),
        ),
        (
            "ffn_down",
            with_constant(&base, "blk.2.ffn_down.weight", 0.0),
        ),
    ] {
        let moved = max_abs_diff(
            &base_logits,
            &cpu_logits(&format!("apertus-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("apertus ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "apertus ablation {what} moved logits by only {moved}"
        );
    }

    let fb_base = apertus_model(apertus_fused_bias_opts());
    let fb_logits = cpu_logits("apertus-fb-ablate-base", &fb_base, LONG_PROMPT);
    for (what, ablated) in [
        (
            "qkv bias",
            with_constant(&fb_base, "blk.0.attn_q.bias", 0.0),
        ),
        (
            "attn_output.bias",
            with_constant(&fb_base, "blk.1.attn_output.bias", 0.0),
        ),
        (
            "rope_freqs.weight",
            with_constant(&fb_base, "rope_freqs.weight", 1.0),
        ),
        (
            "attn_q_norm (fused qkv)",
            with_constant(&fb_base, "blk.0.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm (fused qkv)",
            with_constant(&fb_base, "blk.2.attn_k_norm.weight", 1.0),
        ),
    ] {
        let moved = max_abs_diff(
            &fb_logits,
            &cpu_logits(&format!("apertus-fb-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("apertus fused-bias ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "apertus fused-bias ablation {what} moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_apertus_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (label, mut model) in [
        (
            "synthetic apertus split quantized",
            apertus_model(ApertusOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic apertus fused bias quantized",
            apertus_model(ApertusOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..apertus_fused_bias_opts()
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

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_apertus_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [14, 29, 7, 52];

    for (tag, opts, bound, is_quant) in [
        (
            "apertus-split-f32",
            ApertusOpts::default(),
            1.5e-2f32,
            false,
        ),
        (
            "apertus-fused-bias-f32",
            apertus_fused_bias_opts(),
            1.5e-2f32,
            false,
        ),
        (
            "apertus-split-q8",
            ApertusOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            },
            3.0e-2f32,
            true,
        ),
        (
            "apertus-fused-bias-q8",
            ApertusOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..apertus_fused_bias_opts()
            },
            3.0e-2f32,
            true,
        ),
    ] {
        let model = apertus_model(opts);
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("apertus model loads");

        if !is_quant {
            for prompt in PROMPTS {
                let cpu_p = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let vk_p = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&cpu_p, &vk_p);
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

        let cpu_f = loaded
            .forced_logits(
                if is_quant {
                    infr_llama::seam::ForcedOn::CpuReference
                } else {
                    infr_llama::seam::ForcedOn::Cpu
                },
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
            // Default Vulkan Q8_0 path exercises fused `xielu_q8` + int8-activation matmuls
            // (`native_mmv_mrow_q8_0_m16`), which carries int8 activation quantization noise vs
            // `CpuReference` (~3% across 3 quadratic xIELU layers).
            assert!(
                rel < 5.0e-2,
                "{tag} Q8_0 default (xielu_q8) prefill+decode diverges on Vulkan: rel {rel:e} (abs {err:e})"
            );
            // Also pin the f32-activation Q8_0 path tightly against `CpuReference`.
            let vk_f32act = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Vulkan,
                    |c| {
                        c.kernels.vulkan.tune.pin("mmv_mrow.enabled", "false");
                        c.kernels.vulkan.tune.pin("gemm.mmq", "false");
                    },
                    LONG_PROMPT,
                    decode_tokens.len(),
                    infr_llama::seam::PrefillHead::All,
                    cpu_f.routing.as_ref(),
                    |step, _| decode_tokens[step],
                )
                .expect("vulkan f32-act forced_logits");
            let err_f32 = max_abs_diff(&cpu_f.logits, &vk_f32act.logits);
            let rel_f32 = err_f32 / mag;
            println!(
                "{tag} (f32-act) prefill+{}-decode: max |logit diff| {err_f32:e} (rel {rel_f32:e})",
                decode_tokens.len()
            );
            assert!(
                rel_f32 < bound,
                "{tag} Q8_0 f32-act prefill+decode diverges on Vulkan: rel {rel_f32:e} (abs {err_f32:e}, bound {bound:e})"
            );
        } else {
            assert!(
                err < bound,
                "{tag} F32 prefill+decode diverges on Vulkan: abs {err:e} (bound {bound:e})"
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_apertus_regenerate_llama_cpp_fixtures() {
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(APERTUS_FIXTURES) {
        cases.push((
            "apertus-regen",
            "apertus (split QKV + QK-norm + per-layer xIELU)",
            apertus_model(ApertusOpts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "apertus-fused-bias-regen",
        "apertus (fused QKV + QKV bias + attn_output.bias + rope_freqs + scalar xIELU)",
        apertus_model(apertus_fused_bias_opts()),
        LONG_PROMPT,
        APERTUS_FUSED_BIAS_FIXTURE,
    ));

    for (tag, label, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(tag, &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_apertus.rs at\n\
             # the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_apertus -- --ignored \\\n\
             #   synthetic_apertus_regenerate_llama_cpp_fixtures\n\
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
