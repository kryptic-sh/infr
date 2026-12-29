//! Synthetic-GGUF harness for `gemma3n` (`llama.cpp/src/models/gemma3n.cpp`): AltUp 4-stream
//! residual (`altup_proj`, `altup_predict`, `altup_correct`, `altup_unembd_proj` +
//! `Op::MatchMagnitude`), LAUREL low-rank residual, per-layer embeddings (`n_embd_per_layer =
//! 256`), `Op::GaussianTopk` FFN sparsity on the leading 10 layers, SWA pattern 5 + dual-RoPE,
//! weightless per-head V-norm (`scale = 1.0`), KV-cache sharing past layer 20 (`n_layer = 25`),
//! chunked prefill bit-identity, and Vulkan-vs-CPU parity.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_gemma3n --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_gemma3n -- --ignored \
//!     synthetic_gemma3n_regenerate_llama_cpp_fixtures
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
const N_ALTUP: usize = 4;
const LAUREL_RANK: usize = 64;
const N_EMBD_ALTUP: usize = 256;
const ROPE_THETA: f32 = 1.0e6;
const SWA_ROPE_THETA: f32 = 1.0e4;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const GEMMA3N_12L_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_gemma3n_short_llama_cpp.txt",
    "tests/fixtures/synthetic_gemma3n_llama_cpp.txt",
];
const GEMMA3N_25L_FIXTURE: &str = "tests/fixtures/synthetic_gemma3n_25l_fused_tied_llama_cpp.txt";

/// Both run f32 weights, while llama.cpp CPU applies `ggml_gelu`'s FP16 lookup table (twice per
/// layer: FFN GeGLU and per-layer embedding gate) across 12–25 layers before the 30.0 softcap.
const ORACLE_MAX_ABS: f32 = 5e-3;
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
struct Gemma3nOpts {
    ne: usize,
    hd: usize,
    n_layer: usize,
    swa_window: usize,
    swa_rope_theta: f32,
    per_layer_n_ff: bool,
    fused_qkv: bool,
    with_qkv_bias: bool,
    tied_output: bool,
    quant: bool,
}

impl Default for Gemma3nOpts {
    fn default() -> Self {
        Self {
            ne: NE,
            hd: HD,
            n_layer: 12,
            swa_window: 6,
            swa_rope_theta: SWA_ROPE_THETA,
            per_layer_n_ff: false,
            fused_qkv: false,
            with_qkv_bias: false,
            tied_output: false,
            quant: false,
        }
    }
}

fn gemma3n_25l_opts() -> Gemma3nOpts {
    Gemma3nOpts {
        n_layer: 25,
        per_layer_n_ff: false,
        fused_qkv: true,
        with_qkv_bias: false,
        tied_output: true,
        ..Default::default()
    }
}

fn layer_n_ff(opts: &Gemma3nOpts, l: usize) -> usize {
    if opts.per_layer_n_ff && l >= 20 {
        N_FF + 32
    } else {
        N_FF
    }
}

fn gemma3n_model(opts: Gemma3nOpts) -> SyntheticModel {
    let ne = opts.ne;
    let hd = opts.hd;
    let qrow = N_HEAD * hd;
    let kvrow = N_KV * hd;
    let k = |key: &str| format!("gemma3n.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("gemma3n".into())),
        u("block_count", opts.n_layer),
        u("context_length", 64),
        u("embedding_length", ne),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", hd),
        u("attention.sliding_window", opts.swa_window),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("rope.freq_base_swa"), Meta::F32(opts.swa_rope_theta)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
    ];
    if opts.per_layer_n_ff {
        let arr: Vec<u32> = (0..opts.n_layer)
            .map(|l| layer_n_ff(&opts, l) as u32)
            .collect();
        meta.push((k("feed_forward_length"), Meta::U32Arr(arr)));
    } else {
        meta.push(u("feed_forward_length", N_FF));
    }
    meta.extend(common_tokenizer_meta());

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.15)),
        TensorSpec::new(
            "output_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, 11)),
        ),
        TensorSpec::new(
            "altup_proj.weight",
            vec![ne, ne, N_ALTUP - 1],
            fill_weight(opts.quant, 0.12),
        ),
        TensorSpec::new(
            "altup_unembd_proj.weight",
            vec![ne, ne, N_ALTUP - 1],
            fill_weight(opts.quant, 0.12),
        ),
        TensorSpec::new(
            "per_layer_token_embd.weight",
            vec![N_EMBD_ALTUP * opts.n_layer, VOCAB],
            Fill::Rand(0.08),
        ),
        TensorSpec::new(
            "per_layer_model_proj.weight",
            vec![ne, N_EMBD_ALTUP * opts.n_layer],
            fill_weight(opts.quant, 0.08),
        ),
        TensorSpec::new(
            "per_layer_proj_norm.weight",
            vec![N_EMBD_ALTUP],
            Fill::Exact(varied_gain(N_EMBD_ALTUP, 3)),
        ),
    ];
    if !opts.tied_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, VOCAB],
            fill_weight(opts.quant, 0.2),
        ));
    }

    for l in 0..opts.n_layer {
        let nff = layer_n_ff(&opts, l);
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
                fill_weight(opts.quant, 0.18),
            ));
        } else {
            tensors.push(w(
                "attn_q.weight",
                vec![ne, qrow],
                fill_weight(opts.quant, 0.18),
            ));
            tensors.push(w(
                "attn_k.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.18),
            ));
            tensors.push(w(
                "attn_v.weight",
                vec![ne, kvrow],
                fill_weight(opts.quant, 0.18),
            ));
        }
        if opts.with_qkv_bias {
            tensors.push(w("attn_q.bias", vec![qrow], Fill::Rand(0.05)));
            tensors.push(w("attn_k.bias", vec![kvrow], Fill::Rand(0.05)));
            tensors.push(w("attn_v.bias", vec![kvrow], Fill::Rand(0.05)));
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, ne],
            fill_weight(opts.quant, 0.16),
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
            "post_attention_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 4)),
        ));
        tensors.push(w(
            "ffn_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 5)),
        ));
        tensors.push(w(
            "ffn_gate.weight",
            vec![ne, nff],
            fill_weight(opts.quant, 0.18),
        ));
        tensors.push(w(
            "ffn_up.weight",
            vec![ne, nff],
            fill_weight(opts.quant, 0.18),
        ));
        tensors.push(w(
            "ffn_down.weight",
            vec![nff, ne],
            fill_weight(opts.quant, 0.16),
        ));
        tensors.push(w(
            "post_ffw_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 6)),
        ));
        tensors.push(w(
            "inp_gate.weight",
            vec![ne, N_EMBD_ALTUP],
            fill_weight(opts.quant, 0.12),
        ));
        tensors.push(w(
            "proj.weight",
            vec![N_EMBD_ALTUP, ne],
            fill_weight(opts.quant, 0.12),
        ));
        tensors.push(w(
            "post_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 7)),
        ));
        tensors.push(w(
            "altup_correct_coef.weight",
            vec![N_ALTUP, N_ALTUP],
            Fill::Rand(0.15),
        ));
        tensors.push(w(
            "altup_correct_scale.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 8)),
        ));
        tensors.push(w(
            "altup_predict_coef.weight",
            vec![N_ALTUP, N_ALTUP * N_ALTUP],
            Fill::Rand(0.15),
        ));
        tensors.push(w("altup_router.weight", vec![ne, N_ALTUP], Fill::Rand(0.2)));
        tensors.push(w(
            "altup_router_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 9)),
        ));
        tensors.push(w(
            "laurel_l.weight",
            vec![ne, LAUREL_RANK],
            fill_weight(opts.quant, 0.15),
        ));
        tensors.push(w(
            "laurel_r.weight",
            vec![LAUREL_RANK, ne],
            fill_weight(opts.quant, 0.15),
        ));
        tensors.push(w(
            "laurel_post_norm.weight",
            vec![ne],
            Fill::Exact(varied_gain(ne, l * 3 + 10)),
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
fn synthetic_gemma3n_parses() {
    let tmp = TempGguf::write("gemma3n-parse", &gemma3n_model(Gemma3nOpts::default()));
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("gemma3n loads");
    let c = loaded.config();
    assert!(c.gemma3n && c.gemma && c.qk_norm && !c.permute_qk_neox);
    assert_eq!(
        (
            c.n_layer,
            c.n_head,
            c.n_kv,
            c.head_dim,
            c.hc_mult,
            c.laurel_rank,
            c.n_embd_per_layer,
            c.n_layer_kv_from_start,
            c.n_layer_sparsity,
            c.swa_pattern
        ),
        (12, 4, 2, 16, 4, 64, 256, 20, 10, 5)
    );
    assert_eq!(c.final_softcap, 30.0);
}

#[test]
fn synthetic_gemma3n_cpu_logits_match_llama_cpp() {
    let model = gemma3n_model(Gemma3nOpts::default());
    let tmp = TempGguf::write("gemma3n-12l-oracle", &model);
    let loaded = load_with_kv(&tmp, ORACLE_KV).expect("synthetic gemma3n load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(GEMMA3N_12L_FIXTURES) {
        let (tokens, want) = read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch in {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch in {fixture}");
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "gemma3n-12l ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "gemma3n-12l ({} tok) misses llama.cpp by {err}",
            prompt.len()
        );
    }

    let deep_model = gemma3n_model(gemma3n_25l_opts());
    let (tokens, want) = read_oracle_fixture(GEMMA3N_25L_FIXTURE);
    assert_eq!(tokens, LONG_PROMPT);
    let got = cpu_logits("gemma3n-25l-oracle", &deep_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "gemma3n-25l-fused-tied ({} tok) cpu-vs-llama.cpp max |logit diff| {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "gemma3n-25l fused+tied misses llama.cpp by {err}"
    );
}

#[test]
fn synthetic_gemma3n_ablations_move_logits() {
    let base = gemma3n_model(Gemma3nOpts::default());
    let base_logits = cpu_logits("gemma3n-ablate-base", &base, LONG_PROMPT);
    assert!(base_logits.iter().all(|v| v.is_finite()));

    for (what, ablated) in [
        (
            "altup_proj",
            with_constant(&base, "altup_proj.weight", 0.05),
        ),
        (
            "altup_unembd_proj",
            with_constant(&base, "altup_unembd_proj.weight", 0.05),
        ),
        (
            "altup_predict_coef",
            with_constant(&base, "blk.0.altup_predict_coef.weight", 0.0),
        ),
        (
            "altup_correct_coef",
            with_constant(&base, "blk.1.altup_correct_coef.weight", 0.0),
        ),
        (
            "altup_correct_scale",
            with_constant(&base, "blk.2.altup_correct_scale.weight", 1.0),
        ),
        (
            "altup_router",
            with_constant(&base, "blk.0.altup_router.weight", 0.0),
        ),
        (
            "laurel_l",
            with_constant(&base, "blk.1.laurel_l.weight", 0.0),
        ),
        (
            "per_layer_token_embd",
            with_constant(&base, "per_layer_token_embd.weight", 0.0),
        ),
        (
            "inp_gate",
            with_constant(&base, "blk.3.inp_gate.weight", 0.0),
        ),
        (
            "attn_q_norm",
            with_constant(&base, "blk.0.attn_q_norm.weight", 1.0),
        ),
        (
            "attn_k_norm",
            with_constant(&base, "blk.0.attn_k_norm.weight", 1.0),
        ),
        (
            "ffn_gate sparsity",
            with_constant(&base, "blk.0.ffn_gate.weight", 0.0),
        ),
        (
            "swa_window",
            gemma3n_model(Gemma3nOpts {
                swa_window: 64,
                ..Default::default()
            }),
        ),
        (
            "rope.freq_base_swa",
            gemma3n_model(Gemma3nOpts {
                swa_rope_theta: ROPE_THETA,
                ..Default::default()
            }),
        ),
    ] {
        let moved = max_abs_diff(
            &base_logits,
            &cpu_logits(&format!("gemma3n-ablate-{what}"), &ablated, LONG_PROMPT),
        );
        println!("gemma3n ablation ({what}): max|Δ| {moved:e}");
        assert!(
            moved > MOVE_MIN_ABS,
            "gemma3n ablation {what} moved logits by only {moved}"
        );
    }

    // Verify KV sharing past layer 20 (`n_layer = 25`): mutating shared layer 22's unused
    // `attn_k.weight` produces 0.0 logit delta, while mutating its source layer 18 moves logits.
    let deep_base = gemma3n_model(Gemma3nOpts {
        n_layer: 25,
        per_layer_n_ff: false,
        fused_qkv: false,
        with_qkv_bias: false,
        tied_output: true,
        ..Default::default()
    });
    let deep_logits = cpu_logits("gemma3n-25l-kv-base", &deep_base, LONG_PROMPT);
    let shared_unused = cpu_logits(
        "gemma3n-25l-kv-unused",
        &with_constant(&deep_base, "blk.22.attn_k.weight", 0.0),
        LONG_PROMPT,
    );
    assert_eq!(
        max_abs_diff(&deep_logits, &shared_unused),
        0.0,
        "shared KV layer 22 must not read its own attn_k.weight"
    );
    for src in [18, 19] {
        let moved = max_abs_diff(
            &deep_logits,
            &cpu_logits(
                &format!("gemma3n-25l-kv-src-{src}"),
                &with_constant(&deep_base, &format!("blk.{src}.attn_k.weight"), 0.0),
                LONG_PROMPT,
            ),
        );
        assert!(
            moved > MOVE_MIN_ABS,
            "source KV layer {src} attn_k.weight ablation moved logits by only {moved}"
        );
    }
}

#[test]
fn synthetic_gemma3n_cpu_rows_give_the_same_bits_in_any_chunks() {
    for (label, mut model) in [
        (
            "synthetic gemma3n 12l split quantized",
            gemma3n_model(Gemma3nOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            }),
        ),
        (
            "synthetic gemma3n 25l fused tied quantized",
            gemma3n_model(Gemma3nOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..gemma3n_25l_opts()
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
fn synthetic_gemma3n_vulkan_matches_cpu() {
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
            "gemma3n-12l-split-f32-vk",
            gemma3n_model(Gemma3nOpts::default()),
            2.5e-2f32,
            false,
        ),
        (
            "gemma3n-25l-fused-tied-f32-vk",
            gemma3n_model(gemma3n_25l_opts()),
            2.5e-2f32,
            false,
        ),
        (
            "gemma3n-12l-split-q8-vk",
            gemma3n_model(Gemma3nOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..Default::default()
            }),
            1.0e-2f32,
            true,
        ),
        (
            "gemma3n-25l-fused-tied-q8-vk",
            gemma3n_model(Gemma3nOpts {
                ne: 256,
                hd: 64,
                quant: true,
                ..gemma3n_25l_opts()
            }),
            8.0e-2f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_with_kv(&tmp, "f16").expect("gemma3n Vulkan load");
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
        let cpu_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Cpu,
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
            let cpu_ref = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::CpuReference,
                    |_| {},
                    LONG_PROMPT,
                    decode_tokens.len(),
                    infr_llama::seam::PrefillHead::All,
                    None,
                    |step, _| decode_tokens[step],
                )
                .expect("cpu ref forced_logits");
            let cpu_vs_ref = max_abs_diff(&cpu_ref.logits, &cpu_f.logits);
            let vk_f32_act = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Vulkan,
                    |c| {
                        c.prof.ops = prof_ops;
                        c.kernels.vulkan.tune.pin("mmv_mw.decode_int8", "false");
                        c.kernels.vulkan.tune.pin("mmv_mrow.enabled", "false");
                        c.kernels.vulkan.tune.pin("mmv_decode.enabled", "false");
                        c.kernels.vulkan.tune.pin("gemm.mmq", "false");
                        c.kernels.vulkan.tune.pin("gemm.quant_coopmat", "false");
                    },
                    LONG_PROMPT,
                    decode_tokens.len(),
                    infr_llama::seam::PrefillHead::All,
                    None,
                    |step, _| decode_tokens[step],
                )
                .expect("vulkan f32-act forced_logits");
            let f32_err = max_abs_diff(&cpu_ref.logits, &vk_f32_act.logits);
            let ref_mag = cpu_ref
                .logits
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(1.0);
            let f32_rel = f32_err / ref_mag;
            println!(
                "{tag} (f32-act) prefill+{}-decode: max |logit diff| {f32_err:e} (rel {f32_rel:e}, cpu-vs-ref {cpu_vs_ref:e})",
                decode_tokens.len()
            );
            assert!(
                f32_rel < bound,
                "{tag} (f32-act) rel diff on Vulkan: {f32_rel:e} (bound {bound:e})"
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
fn synthetic_gemma3n_regenerate_llama_cpp_fixtures() {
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(GEMMA3N_12L_FIXTURES) {
        cases.push((
            "gemma3n-12l-regen",
            "gemma3n (12L split QKV + AltUp + LAUREL + PLE + GaussianTopk + SWA)",
            gemma3n_model(Gemma3nOpts::default()),
            prompt,
            fixture,
        ));
    }
    cases.push((
        "gemma3n-25l-regen",
        "gemma3n (25L KV sharing + fused QKV + tied output)",
        gemma3n_model(gemma3n_25l_opts()),
        LONG_PROMPT,
        GEMMA3N_25L_FIXTURE,
    ));

    for (tag, label, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(tag, &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic {label} of synthetic_gemma3n.rs at\n\
             # the last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_gemma3n -- --ignored \\\n\
             #   synthetic_gemma3n_regenerate_llama_cpp_fixtures\n\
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
