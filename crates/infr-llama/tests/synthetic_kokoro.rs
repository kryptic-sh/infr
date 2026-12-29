//! Synthetic-GGUF CPU and Vulkan parity, tensor-shape validation, ablation, and Metal/EP
//! refusal tests for `kokoro` (`llama.cpp/src/models/kokoro.cpp`):
//! - ALBERT / PL-BERT phoneme encoder with bottleneck token+position width (`n_embd_tok <=
//!   n_embd`), `token_embd_norm.{weight,bias}` at `n_embd_tok`, and `token_embd_proj.{weight,bias}`
//!   projecting `n_embd_tok -> n_embd`,
//! - Weight-tied `blk.0.*` layers repeated `n_layer` times,
//! - Bidirectional NoPE multi-head attention (`scale = 1 / sqrt(head_dim)`), split or fused QKV
//!   with optional biases, post-attention LayerNorm (`attn_output_norm`), ungated GELU FFN
//!   (`Op::Gelu`), and post-FFN LayerNorm (`layer_output_norm`),
//! - Live `llama-debug` CPU parity (`llama-debug` on `PATH` or `/usr/sbin/llama-debug`), skipped
//!   cleanly when absent.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_kokoro --locked -- --nocapture
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;

use infr_core::tensor::DType;
use infr_llama::seam::refuse_unimplemented_arch_on;
use infr_llama::{EmbeddingsUnsupported, SeamModel};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::run_headless;
use llama_fixture::{max_abs_diff, token_text};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const VOCAB: usize = 64;
const NE: usize = 32;
const N_CTX_TRAIN: usize = 64;
const N_FF: usize = 48;
const NORM_EPS: f32 = 1e-5;
// `llama.cpp` ggml-cpu evaluates `ggml_gelu` via an f16 lookup table (`ggml_table_gelu_f16`),
// whereas infr computes f32 tanh-GELU directly (`Op::Gelu`), and quantized Q8_0 runs use SIMD
// activation-quantization dot products.
const ORACLE_F32_MAX_ABS: f32 = 1e-4;
const ORACLE_F32_MIN_COSINE: f64 = 0.999_99;
const ORACLE_Q8_MAX_ABS: f32 = 1e-2;
const ORACLE_Q8_MIN_COSINE: f64 = 0.999;

#[derive(Clone, Copy)]
struct KokoroOpts {
    n_layer: usize,
    n_embd: usize,
    n_embd_tok: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_split_qkv_bias: bool,
    pooling_type: Option<u32>,
    quant: bool,
}

impl Default for KokoroOpts {
    fn default() -> Self {
        Self {
            n_layer: 2,
            n_embd: NE,
            n_embd_tok: 16,
            n_ff: N_FF,
            n_head: 4,
            n_kv: 4,
            fused_qkv: false,
            with_qkv_bias: false,
            with_split_qkv_bias: false,
            pooling_type: Some(1),
            quant: false,
        }
    }
}

fn fill_weight(quant: bool, scale: f32) -> Fill {
    if quant {
        Fill::Quant(DType::Q8_0)
    } else {
        Fill::Rand(scale)
    }
}

fn kokoro_model(opts: KokoroOpts) -> SyntheticModel {
    let ne = opts.n_embd;
    let nt = opts.n_embd_tok;
    let n_ff = opts.n_ff;
    let hd = ne / opts.n_head;
    let qrow = opts.n_head * hd;
    let kvrow = opts.n_kv * hd;
    let k = |key: &str| format!("kokoro.{key}");

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str("kokoro".into())),
        (k("block_count"), Meta::U32(opts.n_layer as u32)),
        (k("context_length"), Meta::U32(N_CTX_TRAIN as u32)),
        (k("embedding_length"), Meta::U32(ne as u32)),
        (k("feed_forward_length"), Meta::U32(n_ff as u32)),
        (k("attention.head_count"), Meta::U32(opts.n_head as u32)),
        (k("attention.head_count_kv"), Meta::U32(opts.n_kv as u32)),
        (k("attention.key_length"), Meta::U32(hd as u32)),
        (k("attention.value_length"), Meta::U32(hd as u32)),
        (k("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)),
        (k("attention.causal"), Meta::Bool(false)),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("default".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr(
                (0..VOCAB as u32)
                    .map(|i| token_text(i).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            Meta::I32Arr(vec![1; VOCAB]),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), Meta::Bool(false)),
    ];
    if let Some(p) = opts.pooling_type {
        meta.push((k("pooling_type"), Meta::U32(p)));
    }

    // Pad token_embd rows with distinct values past n_embd_tok to verify `kokoro` slices
    // `[0..n_embd_tok]` rather than reading `[n_embd_tok..n_embd]`.
    let mut tok_embd_data = vec![0.0f32; VOCAB * ne];
    for r in 0..VOCAB {
        for c in 0..nt {
            tok_embd_data[r * ne + c] = (((r * 31 + c * 17 + 5) % 97) as f32 - 48.0) / 96.0;
        }
        for c in nt..ne {
            tok_embd_data[r * ne + c] = 100.0;
        }
    }

    let mut tensors = vec![
        TensorSpec::new(
            "token_embd.weight",
            vec![ne, VOCAB],
            Fill::Exact(tok_embd_data),
        ),
        TensorSpec::new(
            "position_embd.weight",
            vec![nt, N_CTX_TRAIN],
            Fill::Rand(0.35),
        ),
        TensorSpec::new("token_embd_norm.weight", vec![nt], Fill::Gain),
        TensorSpec::new("token_embd_norm.bias", vec![nt], Fill::Rand(0.15)),
        TensorSpec::new(
            "token_embd_proj.weight",
            vec![nt, ne],
            fill_weight(opts.quant, 0.35),
        ),
        TensorSpec::new("token_embd_proj.bias", vec![ne], Fill::Rand(0.15)),
        TensorSpec::new(
            "blk.0.attn_output.weight",
            vec![qrow, ne],
            fill_weight(opts.quant, 0.25),
        ),
        TensorSpec::new("blk.0.attn_output.bias", vec![ne], Fill::Rand(0.15)),
        TensorSpec::new("blk.0.attn_output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_output_norm.bias", vec![ne], Fill::Rand(0.15)),
        TensorSpec::new(
            "blk.0.ffn_up.weight",
            vec![ne, n_ff],
            fill_weight(opts.quant, 0.35),
        ),
        TensorSpec::new("blk.0.ffn_up.bias", vec![n_ff], Fill::Rand(0.15)),
        TensorSpec::new(
            "blk.0.ffn_down.weight",
            vec![n_ff, ne],
            fill_weight(opts.quant, 0.15),
        ),
        TensorSpec::new("blk.0.ffn_down.bias", vec![ne], Fill::Rand(0.15)),
        TensorSpec::new("blk.0.layer_output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.layer_output_norm.bias", vec![ne], Fill::Rand(0.15)),
    ];
    if opts.fused_qkv {
        tensors.push(TensorSpec::new(
            "blk.0.attn_qkv.weight",
            vec![ne, qrow + 2 * kvrow],
            fill_weight(opts.quant, 0.35),
        ));
        if opts.with_qkv_bias {
            tensors.push(TensorSpec::new(
                "blk.0.attn_qkv.bias",
                vec![qrow + 2 * kvrow],
                Fill::Rand(0.15),
            ));
        }
    } else {
        tensors.push(TensorSpec::new(
            "blk.0.attn_q.weight",
            vec![ne, qrow],
            fill_weight(opts.quant, 0.35),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_k.weight",
            vec![ne, kvrow],
            fill_weight(opts.quant, 0.35),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_v.weight",
            vec![ne, kvrow],
            fill_weight(opts.quant, 0.35),
        ));
    }
    if opts.with_split_qkv_bias {
        tensors.push(TensorSpec::new(
            "blk.0.attn_q.bias",
            vec![qrow],
            Fill::Rand(0.15),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_k.bias",
            vec![kvrow],
            Fill::Rand(0.15),
        ));
        tensors.push(TensorSpec::new(
            "blk.0.attn_v.bias",
            vec![kvrow],
            Fill::Rand(0.15),
        ));
    }
    SyntheticModel { meta, tensors }
}

fn kokoro_model_with_constant(opts: KokoroOpts, tensor: &str, val: f32) -> SyntheticModel {
    let mut m = kokoro_model(opts);
    for t in &mut m.tensors {
        if t.name == tensor {
            let numel: usize = t.shape.iter().product();
            t.fill = Fill::Exact(vec![val; numel]);
        }
    }
    m
}

fn load_cpu(tag: &str, model: &SyntheticModel, reference: bool) -> SeamModel {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.cpu.reference = reference;
    SeamModel::load_with(tmp.path(), None, Arc::new(cfg)).expect("load kokoro")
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

fn llama_debug_embeddings(
    exe: &Path,
    gguf: &Path,
    prompt: &str,
    pooling: &str,
) -> (Vec<u32>, Vec<f32>) {
    let out_dir = gguf.with_extension("llama-debug");
    match std::fs::remove_dir_all(&out_dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("clear {}: {e}", out_dir.display()),
    }
    let args: [&OsStr; 17] = [
        "-m".as_ref(),
        gguf.as_os_str(),
        "-p".as_ref(),
        prompt.as_ref(),
        "--save-logits".as_ref(),
        "--logits-output-dir".as_ref(),
        out_dir.as_os_str(),
        "--embedding".as_ref(),
        "--pooling".as_ref(),
        pooling.as_ref(),
        "--embd-normalize".as_ref(),
        "2".as_ref(),
        "-fa".as_ref(),
        "off".as_ref(),
        "--device".as_ref(),
        "none".as_ref(),
        "-ngl".as_ref(),
    ];
    let mut full_args: Vec<&OsStr> = args.to_vec();
    full_args.push("0".as_ref());
    run_headless(exe.to_str().expect("UTF-8 path"), &full_args);

    let stem = gguf
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("UTF-8 file stem");
    let read_f32_or_u32 = |suffix: &str| {
        let path = out_dir.join(format!("llamacpp-{stem}{suffix}"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(bytes.len() % 4, 0, "{} is not 4-byte words", path.display());
        bytes
    };
    let embds: Vec<f32> = read_f32_or_u32("-embeddings.bin")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let tokens: Vec<u32> = read_f32_or_u32("-embeddings-tokens.bin")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    std::fs::remove_dir_all(&out_dir).expect("remove llama-debug output directory");
    (tokens, embds)
}

#[test]
fn kokoro_allows_cpu_and_vulkan_and_refuses_metal_ep_text_gen_and_unsupported_pooling() {
    let model = load_cpu("kokoro-refuse", &kokoro_model(KokoroOpts::default()), true);
    let cfg = model.config();
    assert!(refuse_unimplemented_arch_on(cfg, "cpu").is_ok());
    assert!(refuse_unimplemented_arch_on(cfg, "vulkan").is_ok());
    for be in ["metal", "expert_parallel"] {
        let err = refuse_unimplemented_arch_on(cfg, be)
            .expect_err("metal/EP backend must refuse kokoro")
            .to_string();
        assert!(
            err.contains("kokoro") && err.contains("CPU and Vulkan only") && err.contains(be),
            "{be}: {err}"
        );
    }

    let metal_err = model
        .forced_logits(
            infr_llama::seam::ForcedOn::Metal,
            |_| {},
            &[3, 11, 5],
            0,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, _| 0,
        )
        .expect_err("live Metal must refuse kokoro")
        .to_string();
    assert!(
        metal_err.contains("arch=kokoro on the metal backend is not yet implemented")
            || metal_err.contains("macOS only"),
        "unexpected metal refusal: {metal_err}"
    );

    let err = model
        .generate_cpu_ids(&[3, 11, 5], 2, |_| {})
        .expect_err("embedding-only kokoro refuses text generation")
        .to_string();
    assert!(
        err.contains("kokoro") && err.contains("embedding-only encoder"),
        "{err}"
    );

    for (tag, raw_pool) in [("kokoro-pool-none", 0), ("kokoro-pool-rank", 4)] {
        let m = load_cpu(
            tag,
            &kokoro_model(KokoroOpts {
                pooling_type: Some(raw_pool),
                ..Default::default()
            }),
            true,
        );
        let err = m
            .embed_ids(&[3, 11])
            .expect_err("none/rank pooling refused");
        assert!(err.downcast_ref::<EmbeddingsUnsupported>().is_some());
    }

    let over_ctx = model
        .embed_ids(&vec![3; N_CTX_TRAIN])
        .expect_err("prompt == n_ctx_train exceeds one-shot ctx");
    assert!(over_ctx.to_string().contains("exceeds"));
}

#[test]
fn kokoro_bottleneck_full_width_weight_tying_bidirectional_and_ablations() {
    let prompt_a = [3u32, 11, 5, 40, 27];
    let prompt_b = [3u32, 11, 5, 40, 19];

    // CLS pooling: token 0 must move when token 4 changes (bidirectional attention).
    let cls_model = load_cpu(
        "kokoro-bidir-cls",
        &kokoro_model(KokoroOpts {
            pooling_type: Some(2),
            ..Default::default()
        }),
        true,
    );
    let va = cls_model.embed_ids(&prompt_a).expect("embed a");
    let vb = cls_model.embed_ids(&prompt_b).expect("embed b");
    assert_eq!(va.len(), NE);
    let bidir_diff = max_abs_diff(&va, &vb);
    assert!(
        bidir_diff > 1e-4,
        "bidirectional kokoro CLS token must depend on later tokens ({bidir_diff:e})"
    );

    // Weight-tying: n_layer=2 must differ from n_layer=1 using the exact same blk.0.* weights.
    let base_opts = KokoroOpts {
        n_layer: 2,
        n_embd_tok: 16,
        with_split_qkv_bias: true,
        pooling_type: Some(1),
        ..Default::default()
    };
    let m1 = load_cpu(
        "kokoro-1layer",
        &kokoro_model(KokoroOpts {
            n_layer: 1,
            ..base_opts
        }),
        true,
    );
    let m2 = load_cpu("kokoro-2layer", &kokoro_model(base_opts), true);
    let v1 = m1.embed_ids(&prompt_a).expect("embed 1 layer");
    let v2 = m2.embed_ids(&prompt_a).expect("embed 2 layers");
    let layer_diff = max_abs_diff(&v1, &v2);
    assert!(
        layer_diff > 1e-3,
        "kokoro n_layer=2 must iterate blk.0 twice ({layer_diff:e})"
    );

    // Full-width (n_embd_tok == n_embd) + fused QKV + QKV bias + ablations.
    let full_opts = KokoroOpts {
        n_layer: 3,
        n_embd_tok: NE,
        fused_qkv: true,
        with_qkv_bias: true,
        pooling_type: Some(1),
        ..Default::default()
    };
    let full_base = load_cpu("kokoro-full-base", &kokoro_model(full_opts), true)
        .embed_ids(&prompt_a)
        .expect("embed full base");
    let norm_sq: f64 = full_base.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    assert!((norm_sq.sqrt() - 1.0).abs() < 1e-5, "unit norm: {norm_sq}");

    for (label, m) in [
        (
            "position_embd",
            kokoro_model_with_constant(full_opts, "position_embd.weight", 0.0),
        ),
        (
            "token_embd_norm",
            kokoro_model_with_constant(full_opts, "token_embd_norm.weight", 1.0),
        ),
        (
            "token_embd_norm_b",
            kokoro_model_with_constant(full_opts, "token_embd_norm.bias", 0.0),
        ),
        (
            "token_embd_proj",
            kokoro_model_with_constant(full_opts, "token_embd_proj.weight", 0.05),
        ),
        (
            "token_embd_proj_b",
            kokoro_model_with_constant(full_opts, "token_embd_proj.bias", 0.0),
        ),
        (
            "attn_qkv_b",
            kokoro_model_with_constant(full_opts, "blk.0.attn_qkv.bias", 0.0),
        ),
        (
            "attn_output_b",
            kokoro_model_with_constant(full_opts, "blk.0.attn_output.bias", 0.0),
        ),
        (
            "ffn_up_b",
            kokoro_model_with_constant(full_opts, "blk.0.ffn_up.bias", 0.0),
        ),
        (
            "ffn_down_b",
            kokoro_model_with_constant(full_opts, "blk.0.ffn_down.bias", 0.0),
        ),
    ] {
        let moved = max_abs_diff(
            &full_base,
            &load_cpu(&format!("kokoro-abl-{label}"), &m, true)
                .embed_ids(&prompt_a)
                .expect("embed ablation"),
        );
        assert!(moved > 1e-3, "kokoro ablation {label} moved {moved:e}");
    }
}

#[test]
fn kokoro_cpu_embeddings_match_llama_debug() {
    let Some(exe) = find_llama_debug() else {
        infr_testkit::note_skip(
            &"NOT RUN kokoro_cpu_embeddings_match_llama_debug: llama-debug not found",
        );
        return;
    };

    let prompt_ids: Vec<u32> = vec![3, 11, 5, 40, 27, 8, 19, 31];
    let prompt_text: String = prompt_ids.iter().map(|&id| token_text(id)).collect();

    let cases = [
        (
            "kokoro-bottleneck-split-nobias-default",
            "mean",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: 16,
                fused_qkv: false,
                with_split_qkv_bias: false,
                pooling_type: None,
                ..Default::default()
            },
        ),
        (
            "kokoro-bottleneck-split-mean",
            "mean",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: 16,
                fused_qkv: false,
                with_split_qkv_bias: true,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "kokoro-bottleneck-fused-last",
            "last",
            KokoroOpts {
                n_layer: 3,
                n_embd_tok: 12,
                fused_qkv: true,
                with_qkv_bias: true,
                pooling_type: Some(3),
                ..Default::default()
            },
        ),
        (
            "kokoro-full-split-nobias-mean",
            "mean",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: NE,
                fused_qkv: false,
                with_split_qkv_bias: false,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "kokoro-full-fused-cls",
            "cls",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: NE,
                fused_qkv: true,
                with_qkv_bias: true,
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "kokoro-bottleneck-q8",
            "mean",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: 32,
                n_embd: 64,
                n_ff: 64,
                n_head: 4,
                n_kv: 2,
                fused_qkv: false,
                with_split_qkv_bias: true,
                pooling_type: Some(1),
                quant: true,
                ..Default::default()
            },
        ),
    ];

    for (tag, pool_flag, opts) in cases {
        let model_spec = kokoro_model(opts);
        let tmp = TempGguf::write(tag, &model_spec);
        let (ref_tokens, want) = llama_debug_embeddings(&exe, tmp.path(), &prompt_text, pool_flag);
        assert_eq!(ref_tokens, prompt_ids, "{tag}: llama-debug tokenization");
        assert_eq!(want.len(), opts.n_embd, "{tag}: llama-debug embd length");

        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !opts.quant;
        let infr_model = SeamModel::load_with(tmp.path(), None, Arc::new(cfg)).expect("load");
        let encoded = infr_model
            .encode_for_embedding(&prompt_text)
            .expect("encode");
        assert_eq!(encoded, prompt_ids, "{tag}: infr tokenization");
        let got = infr_model.embed(&prompt_text).expect("infr embed");
        assert_eq!(got.len(), opts.n_embd, "{tag}: infr embd length");

        let err = max_abs_diff(&want, &got);
        let (dot_num, norm_w, norm_g) =
            want.iter()
                .zip(&got)
                .fold((0.0f64, 0.0f64, 0.0f64), |(d, nw, ng), (&w, &g)| {
                    let (wf, gf) = (f64::from(w), f64::from(g));
                    (d + wf * gf, nw + wf * wf, ng + gf * gf)
                });
        let cosine = dot_num / (norm_w.sqrt() * norm_g.sqrt());
        println!("{tag}: cpu-vs-llama-debug max |embd diff| = {err:e}, cosine = {cosine:.9}");
        let (tol, min_cos) = if opts.quant {
            (ORACLE_Q8_MAX_ABS, ORACLE_Q8_MIN_COSINE)
        } else {
            (ORACLE_F32_MAX_ABS, ORACLE_F32_MIN_COSINE)
        };
        assert!(
            err < tol && cosine > min_cos,
            "{tag}: max_abs_diff {err:e} (tol {tol:e}) / cosine {cosine} (min {min_cos})"
        );
    }
}

/// End-to-end Vulkan-vs-CPU embedding parity for `kokoro` across bottleneck (`n_embd_tok < n_embd`,
/// including non-multiple-of-32 widths), full-width (`n_embd_tok == n_embd`), split and fused QKV
/// with biases, and Q8_0 weights.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kokoro_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prompt_ids = [3u32, 11, 5, 40, 27, 8, 19, 31];
    let cases = [
        (
            "kokoro-vk-bottleneck16-split-mean",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: 16,
                fused_qkv: false,
                with_split_qkv_bias: true,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "kokoro-vk-bottleneck12-fused-last",
            KokoroOpts {
                n_layer: 3,
                n_embd_tok: 12,
                fused_qkv: true,
                with_qkv_bias: true,
                pooling_type: Some(3),
                ..Default::default()
            },
        ),
        (
            "kokoro-vk-full-split-nobias-mean",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: NE,
                fused_qkv: false,
                with_split_qkv_bias: false,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "kokoro-vk-full-fused-cls",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: NE,
                fused_qkv: true,
                with_qkv_bias: true,
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "kokoro-vk-bottleneck32-q8-split-mean",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: 32,
                n_embd: 64,
                n_ff: 64,
                n_head: 4,
                n_kv: 2,
                fused_qkv: false,
                with_split_qkv_bias: true,
                pooling_type: Some(1),
                quant: true,
                ..Default::default()
            },
        ),
        (
            "kokoro-vk-full64-q8-fused-cls",
            KokoroOpts {
                n_layer: 2,
                n_embd_tok: 64,
                n_embd: 64,
                n_ff: 64,
                n_head: 4,
                n_kv: 4,
                fused_qkv: true,
                with_qkv_bias: true,
                pooling_type: Some(2),
                quant: true,
                ..Default::default()
            },
        ),
    ];

    for (tag, opts) in cases {
        let tmp = TempGguf::write(tag, &kokoro_model(opts));
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !opts.quant;
        let model = SeamModel::load_with(tmp.path(), None, Arc::new(cfg)).expect("load");
        let cpu_vec = model.embed_ids(&prompt_ids).expect("cpu embed");
        assert_eq!(cpu_vec.len(), opts.n_embd, "{tag}: cpu embd len");

        let mut sess = model.vulkan_session_default().expect("vulkan session");
        let (vk_vec, _) = model
            .embed_vulkan_session_ids(&mut sess, &prompt_ids, None)
            .expect("vulkan embed");
        assert_eq!(vk_vec.len(), opts.n_embd, "{tag}: vk embd len");

        let err = max_abs_diff(&cpu_vec, &vk_vec);
        let (dot_num, norm_c, norm_v) =
            cpu_vec
                .iter()
                .zip(&vk_vec)
                .fold((0.0f64, 0.0f64, 0.0f64), |(d, nc, nv), (&c, &v)| {
                    let (cf, vf) = (f64::from(c), f64::from(v));
                    (d + cf * vf, nc + cf * cf, nv + vf * vf)
                });
        let cosine = dot_num / (norm_c.sqrt() * norm_v.sqrt());
        println!("{tag}: vk-vs-cpu max |embd diff| = {err:e}, cosine = {cosine:.9}");
        // Default Vulkan Q8_0 runs fused `-DQ8` producers + int8-activation dp4a matmuls
        // (`mmv_mrow`/`mmq`), which carries ~1% int8 activation quantization noise vs CPU.
        let (max_err, min_cos) = if opts.quant {
            (2.5e-2, 0.998)
        } else {
            (5e-4, 0.999_99)
        };
        assert!(
            err < max_err && cosine >= min_cos,
            "{tag}: vulkan diverges from cpu (max_abs_diff={err:e} tol={max_err:e}, cosine={cosine} min={min_cos})"
        );
    }
}
