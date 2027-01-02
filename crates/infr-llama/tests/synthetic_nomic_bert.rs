//! Synthetic-GGUF harness for `nomic-bert` and `nomic-bert-moe`
//! (`llama.cpp/src/models/nomic-bert.cpp`, `nomic-bert-moe.cpp`, and `bert.cpp`):
//! bidirectional non-causal attention (`AttnMask::Canvas { lo: 0 }`), `token_embd_norm` + optional
//! row-0 `token_types.weight`, NEOX RoPE, fused/split QKV with optional QKV and `attn_output`
//! biases, post-attention & post-FFN LayerNorms, dense SwiGLU (`nomic-bert`) vs interleaved
//! ungated GELU dense + ungated GELU softmax MoE (`nomic-bert-moe`), pooling (`Mean`/`Cls`/`Last`)
//! & L2-normalization, bidirectional attention ablation, live `llama-embedding` parity (when
//! installed), and explicit refusals on non-CPU backends and text generation.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_nomic_bert --locked
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;

#[cfg(vulkan_backend)]
#[path = "support/parallel_embed.rs"]
mod parallel_embed;

use infr_core::tensor::DType;
use infr_llama::chat::{ChatModel, CpuDenseChat};
use infr_llama::{EmbeddingsUnsupported, SeamModel, l2_normalize, truncate_and_l2_normalize};
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use llama_fixture::{max_abs_diff, token_text};

const NE: usize = 32;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 8;
const ROPE_DIM: usize = 8;
const N_FF: usize = 64;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 10000.0;
const NORM_EPS: f32 = 1.0e-12;

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.7 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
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
        (
            "tokenizer.ggml.token_type".into(),
            Meta::I32Arr(vec![1; VOCAB]),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), Meta::Bool(false)),
        ("tokenizer.ggml.token_type_count".into(), Meta::U32(2)),
    ]
}

#[derive(Clone, Copy)]
struct NomicOpts {
    moe: bool,
    n_layer: usize,
    moe_every_n_layers: usize,
    n_head: usize,
    n_kv: usize,
    rope_dim: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_split_qkv_bias: bool,
    with_out_bias: bool,
    with_ffn_bias: bool,
    with_type_embd: bool,
    pooling_type: Option<u32>,
    quant: bool,
}

impl Default for NomicOpts {
    fn default() -> Self {
        Self {
            moe: false,
            n_layer: 2,
            moe_every_n_layers: 0,
            n_head: N_HEAD,
            n_kv: N_KV,
            rope_dim: ROPE_DIM,
            fused_qkv: false,
            with_qkv_bias: false,
            with_split_qkv_bias: false,
            with_out_bias: false,
            with_ffn_bias: false,
            with_type_embd: true,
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

fn nomic_model(opts: NomicOpts) -> SyntheticModel {
    let arch = if opts.moe {
        "nomic-bert-moe"
    } else {
        "nomic-bert"
    };
    let k = |key: &str| format!("{arch}.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", opts.n_layer),
        u("context_length", 64),
        u("embedding_length", NE),
        u("attention.head_count", opts.n_head),
        u("attention.head_count_kv", opts.n_kv),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", opts.rope_dim),
        u("feed_forward_length", N_FF),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("attention.layer_norm_epsilon"), Meta::F32(NORM_EPS)),
        (k("attention.causal"), Meta::Bool(false)),
    ];
    if let Some(p) = opts.pooling_type {
        meta.push((k("pooling_type"), Meta::U32(p)));
    }
    if opts.moe {
        meta.extend([
            u("expert_count", 4),
            u("expert_used_count", 2),
            u("moe_every_n_layers", opts.moe_every_n_layers),
        ]);
    }
    meta.extend(common_tokenizer_meta());

    let qrow = opts.n_head * HD;
    let kvrow = opts.n_kv * HD;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new(
            "token_embd_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 1)),
        ),
        TensorSpec::new("token_embd_norm.bias", vec![NE], Fill::Rand(0.05)),
    ];
    if opts.with_type_embd {
        tensors.push(TensorSpec::new(
            "token_types.weight",
            vec![NE, 2],
            Fill::Rand(0.08),
        ));
    }

    for l in 0..opts.n_layer {
        let w = |name: &str, shape: Vec<usize>, fill: Fill| {
            TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
        };
        if opts.fused_qkv {
            tensors.push(w(
                "attn_qkv.weight",
                vec![NE, qrow + 2 * kvrow],
                fill_weight(opts.quant, 0.25),
            ));
        } else {
            tensors.push(w(
                "attn_q.weight",
                vec![NE, qrow],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "attn_k.weight",
                vec![NE, kvrow],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "attn_v.weight",
                vec![NE, kvrow],
                fill_weight(opts.quant, 0.25),
            ));
        }
        if opts.with_qkv_bias {
            tensors.push(w("attn_qkv.bias", vec![qrow + 2 * kvrow], Fill::Rand(0.07)));
        }
        if opts.with_split_qkv_bias {
            tensors.push(w("attn_q.bias", vec![qrow], Fill::Rand(0.07)));
            tensors.push(w("attn_k.bias", vec![kvrow], Fill::Rand(0.07)));
            tensors.push(w("attn_v.bias", vec![kvrow], Fill::Rand(0.07)));
        }
        tensors.push(w(
            "attn_output.weight",
            vec![qrow, NE],
            fill_weight(opts.quant, 0.2),
        ));
        if opts.with_out_bias {
            tensors.push(w("attn_output.bias", vec![NE], Fill::Rand(0.06)));
        }
        tensors.push(w(
            "attn_output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 2)),
        ));
        tensors.push(w("attn_output_norm.bias", vec![NE], Fill::Rand(0.04)));

        let is_moe = opts.moe && opts.moe_every_n_layers > 0 && l % opts.moe_every_n_layers == 1;
        if is_moe {
            tensors.push(w("ffn_gate_inp.weight", vec![NE, 4], Fill::Rand(0.3)));
            tensors.push(w(
                "ffn_up_exps.weight",
                vec![NE, N_FF, 4],
                fill_weight(opts.quant, 0.22),
            ));
            tensors.push(w(
                "ffn_down_exps.weight",
                vec![N_FF, NE, 4],
                fill_weight(opts.quant, 0.2),
            ));
        } else {
            if !opts.moe {
                tensors.push(w(
                    "ffn_gate.weight",
                    vec![NE, N_FF],
                    fill_weight(opts.quant, 0.25),
                ));
            }
            tensors.push(w(
                "ffn_up.weight",
                vec![NE, N_FF],
                fill_weight(opts.quant, 0.25),
            ));
            tensors.push(w(
                "ffn_down.weight",
                vec![N_FF, NE],
                fill_weight(opts.quant, 0.2),
            ));
            if opts.with_ffn_bias {
                tensors.push(w("ffn_up.bias", vec![N_FF], Fill::Rand(0.05)));
                tensors.push(w("ffn_down.bias", vec![NE], Fill::Rand(0.05)));
            }
        }
        tensors.push(w(
            "layer_output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 5 + 3)),
        ));
        tensors.push(w("layer_output_norm.bias", vec![NE], Fill::Rand(0.04)));
    }
    SyntheticModel { meta, tensors }
}

fn load_cpu(tag: &str, model: &SyntheticModel) -> SeamModel {
    let tmp = TempGguf::write(tag, model);
    let mut cfg = infr_testkit::env_device_config();
    cfg.kernels.cpu.reference = true;
    SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load nomic-bert")
}

fn embed_with(tag: &str, model: &SyntheticModel, tokens: &[u32]) -> Vec<f32> {
    load_cpu(tag, model).embed_ids(tokens).expect("embed_ids")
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
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    t.fill = Fill::Exact(vec![v; t.shape.iter().product()]);
    m
}

fn assert_unit_norm(v: &[f32], label: &str) {
    assert_eq!(v.len(), NE, "{label}: length");
    assert!(v.iter().all(|x| x.is_finite()), "{label}: non-finite");
    let norm: f64 = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-5,
        "{label}: expected unit L2 norm, got {norm}"
    );
}

#[test]
fn nomic_bert_refuses_text_generation() {
    for (tag, opts) in [
        ("nomic-refuse-dense", NomicOpts::default()),
        (
            "nomic-refuse-moe",
            NomicOpts {
                moe: true,
                moe_every_n_layers: 2,
                ..Default::default()
            },
        ),
    ] {
        let model = load_cpu(tag, &nomic_model(opts));
        for be in ["cpu", "vulkan", "metal"] {
            assert!(
                infr_llama::seam::refuse_unimplemented_arch_on(model.config(), be).is_ok(),
                "{tag} on {be}"
            );
        }
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(model.config(), "expert_parallel")
                .is_err(),
            "{tag} must refuse expert_parallel"
        );
        let prompt = format!("{}{}", token_text(3), token_text(4));
        let gen_err = model
            .generate_cpu(&prompt, 1, None, |_| {})
            .expect_err("text generation must refuse embedding-only encoder");
        assert!(
            format!("{gen_err:#}").contains("embedding-only encoder"),
            "{tag} gen err: {gen_err:#}"
        );
    }
}

#[test]
fn nomic_bert_attention_is_bidirectional_for_dense_and_moe() {
    for (tag, opts) in [
        (
            "nomic-bidir-dense",
            NomicOpts {
                pooling_type: Some(2), // Cls: reads row 0 only
                ..Default::default()
            },
        ),
        (
            "nomic-bidir-moe",
            NomicOpts {
                moe: true,
                moe_every_n_layers: 2,
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                pooling_type: Some(2), // Cls: reads row 0 only
                ..Default::default()
            },
        ),
    ] {
        let model = load_cpu(tag, &nomic_model(opts));
        let v_a = model.embed_ids(&[4, 9, 15, 22]).expect("embed A");
        let v_b = model.embed_ids(&[4, 9, 15, 37]).expect("embed B");
        assert_unit_norm(&v_a, "cls A");
        assert_unit_norm(&v_b, "cls B");
        let diff = max_abs_diff(&v_a, &v_b);
        assert!(
            diff > 1e-3,
            "{tag}: changing the last token did not move token 0 CLS embedding ({diff:e}); attention is causal!"
        );
    }
}

#[test]
fn nomic_bert_pooling_modes_normalization_matryoshka_and_session() {
    let prompt = [3, 11, 5, 40, 27, 8];
    let default_m = load_cpu(
        "nomic-pool-default",
        &nomic_model(NomicOpts {
            pooling_type: None,
            ..Default::default()
        }),
    );
    let mean_m = load_cpu(
        "nomic-pool-mean",
        &nomic_model(NomicOpts {
            pooling_type: Some(1),
            ..Default::default()
        }),
    );
    let cls_m = load_cpu(
        "nomic-pool-cls",
        &nomic_model(NomicOpts {
            pooling_type: Some(2),
            ..Default::default()
        }),
    );
    let last_m = load_cpu(
        "nomic-pool-last",
        &nomic_model(NomicOpts {
            pooling_type: Some(3),
            ..Default::default()
        }),
    );
    let v_def = default_m.embed_ids(&prompt).expect("default");
    let v_mean = mean_m.embed_ids(&prompt).expect("mean");
    let v_cls = cls_m.embed_ids(&prompt).expect("cls");
    let v_last = last_m.embed_ids(&prompt).expect("last");
    assert_unit_norm(&v_def, "default");
    assert_unit_norm(&v_mean, "mean");
    assert_unit_norm(&v_cls, "cls");
    assert_unit_norm(&v_last, "last");
    assert!(max_abs_diff(&v_def, &v_mean) < 1e-6);
    assert_ne!(v_mean, v_cls);
    assert_ne!(v_mean, v_last);
    assert_ne!(v_cls, v_last);

    let mut trunc = v_mean.clone();
    truncate_and_l2_normalize(&mut trunc, 8).expect("matryoshka");
    let mut manual = v_mean[..8].to_vec();
    l2_normalize(&mut manual);
    assert!(max_abs_diff(&trunc, &manual) < 1e-6);

    for (tag, raw) in [("nomic-pool-none", 0), ("nomic-pool-rank", 4)] {
        let m = load_cpu(
            tag,
            &nomic_model(NomicOpts {
                pooling_type: Some(raw),
                ..Default::default()
            }),
        );
        let err = m
            .embed_ids(&[3, 4])
            .expect_err("none/rank pooling must be refused");
        assert!(err.downcast_ref::<EmbeddingsUnsupported>().is_some());
    }

    let mut chat = CpuDenseChat::new(mean_m);
    let (s1, c1) = chat
        .embed_ids_with_stats(&prompt[..4], None)
        .expect("sess 1");
    let (s2, c2) = chat.embed_ids_with_stats(&prompt, None).expect("sess 2");
    assert_eq!(c1, 0);
    assert_eq!(c2, 0);
    assert_unit_norm(&s1, "sess 1");
    assert!(max_abs_diff(&s2, &v_mean) < 1e-6);
}

#[test]
fn nomic_bert_and_moe_ablations_move_embeddings() {
    let dense_base = nomic_model(NomicOpts {
        fused_qkv: true,
        with_qkv_bias: true,
        with_out_bias: true,
        ..Default::default()
    });
    let prompt = [3, 11, 5, 40, 27, 8];
    let v_dense = embed_with("nomic-ablate-dense", &dense_base, &prompt);
    for (label, model) in [
        (
            "token_types",
            with_constant(&dense_base, "token_types.weight", 0.0),
        ),
        (
            "token_embd_norm.bias",
            with_constant(&dense_base, "token_embd_norm.bias", 0.0),
        ),
        (
            "attn_qkv.bias",
            with_constant(&dense_base, "blk.0.attn_qkv.bias", 0.0),
        ),
        (
            "attn_output.bias",
            with_constant(&dense_base, "blk.0.attn_output.bias", 0.0),
        ),
        (
            "attn_output_norm.bias",
            with_constant(&dense_base, "blk.0.attn_output_norm.bias", 0.0),
        ),
        (
            "layer_output_norm.bias",
            with_constant(&dense_base, "blk.1.layer_output_norm.bias", 0.0),
        ),
    ] {
        let moved = max_abs_diff(
            &v_dense,
            &embed_with(&format!("nomic-ablate-{label}"), &model, &prompt),
        );
        assert!(moved > 1e-3, "dense ablation {label} moved only {moved:e}");
    }

    let moe_base = nomic_model(NomicOpts {
        moe: true,
        moe_every_n_layers: 2,
        with_split_qkv_bias: true,
        with_out_bias: true,
        with_ffn_bias: true,
        ..Default::default()
    });
    let v_moe = embed_with("nomic-ablate-moe", &moe_base, &prompt);
    for (label, model) in [
        (
            "dense ffn_up.bias",
            with_constant(&moe_base, "blk.0.ffn_up.bias", 0.0),
        ),
        (
            "dense ffn_down.bias",
            with_constant(&moe_base, "blk.0.ffn_down.bias", 0.0),
        ),
        (
            "moe ffn_gate_inp",
            with_constant(&moe_base, "blk.1.ffn_gate_inp.weight", 0.0),
        ),
        (
            "moe ffn_up_exps",
            with_constant(&moe_base, "blk.1.ffn_up_exps.weight", 0.0),
        ),
    ] {
        let moved = max_abs_diff(
            &v_moe,
            &embed_with(&format!("nomic-moe-ablate-{label}"), &model, &prompt),
        );
        assert!(moved > 1e-3, "moe ablation {label} moved only {moved:e}");
    }
}

#[test]
fn nomic_bert_matches_llama_embedding_when_installed() {
    let bin = std::env::var_os("PATH").and_then(|path_var| {
        std::env::split_paths(&path_var)
            .map(|d| d.join("llama-embedding"))
            .find(|p| p.is_file())
    });
    let Some(bin) = bin else {
        infr_testkit::note_skip(
            &"NOT RUN nomic_bert_matches_llama_embedding_when_installed: llama-embedding not on PATH",
        );
        return;
    };

    let prompt_ids: Vec<u32> = vec![3, 11, 5, 40, 27, 8, 19, 31];
    let prompt_text: String = prompt_ids.iter().map(|&id| token_text(id)).collect();

    let cases = [
        (
            "nomic-llama-split",
            "mean",
            NomicOpts {
                quant: false,
                ..Default::default()
            },
        ),
        (
            "nomic-llama-fused-bias-cls",
            "cls",
            NomicOpts {
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_type_embd: false,
                rope_dim: 4, // partial NEOX RoPE
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "nomic-llama-moe",
            "mean",
            NomicOpts {
                moe: true,
                moe_every_n_layers: 2,
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "nomic-llama-q8",
            "mean",
            NomicOpts {
                moe: true,
                moe_every_n_layers: 2,
                quant: true,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
    ];

    for (tag, pool_flag, opts) in cases {
        let model_spec = nomic_model(opts);
        let tmp = TempGguf::write(tag, &model_spec);
        let output = std::process::Command::new(&bin)
            .arg("-m")
            .arg(tmp.path())
            .arg("--no-warmup")
            .arg("-p")
            .arg(&prompt_text)
            .arg("--pooling")
            .arg(pool_flag)
            .arg("--embd-normalize")
            .arg("2")
            .arg("--embd-output-format")
            .arg("array")
            .arg("-fa")
            .arg("off")
            .arg("--device")
            .arg("none")
            .output()
            .expect("invoke llama-embedding");
        assert!(
            output.status.success(),
            "{tag}: llama-embedding failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let arr: Vec<Vec<f32>> = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("{tag}: parse llama-embedding json: {e}\nstdout={stdout}"));
        let llama_vec = arr.first().expect("llama-embedding empty output");

        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !opts.quant;
        let infr_model =
            SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load");
        let encoded = infr_model
            .encode_for_embedding(&prompt_text)
            .expect("encode");
        assert_eq!(encoded, prompt_ids, "{tag}: tokenizer mismatch");
        let infr_vec = infr_model.embed(&prompt_text).expect("infr embed");
        assert_unit_norm(&infr_vec, tag);

        let err = max_abs_diff(&infr_vec, llama_vec);
        let dot: f64 = infr_vec
            .iter()
            .zip(llama_vec.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        println!("{tag}: vs llama-embedding max_abs_diff={err:e} cosine={dot:.9}");
        let (max_err, min_dot) = if opts.quant {
            (1e-2, 0.999)
        } else {
            (1e-4, 0.999_99)
        };
        assert!(
            err < max_err && dot > min_dot,
            "{tag}: diverges from llama-embedding (max_abs_diff={err:e}, cosine={dot})"
        );
    }
}

/// End-to-end Vulkan-vs-CPU embedding parity for `nomic-bert` and `nomic-bert-moe` across
/// F32 and Q8_0 weights, fused/split QKV with biases, and Mean/Cls/Last pooling + L2 norm.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn nomic_bert_and_moe_vulkan_matches_cpu() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prompt_ids = [3u32, 7, 11, 19, 23, 5];
    let cases = [
        (
            "nomic-vk-dense-f32-mean",
            NomicOpts {
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "nomic-vk-dense-q8-cls",
            NomicOpts {
                quant: true,
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
        (
            "nomic-vk-moe-f32-mean",
            NomicOpts {
                moe: true,
                moe_every_n_layers: 2,
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "nomic-vk-moe-q8-last",
            NomicOpts {
                moe: true,
                moe_every_n_layers: 2,
                quant: true,
                pooling_type: Some(3),
                ..Default::default()
            },
        ),
    ];

    for (tag, opts) in cases {
        let tmp = TempGguf::write(tag, &nomic_model(opts));
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !opts.quant;
        let model = SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load");
        let cpu_vec = model.embed_ids(&prompt_ids).expect("cpu embed");
        assert_unit_norm(&cpu_vec, tag);

        let mut sess = model.vulkan_session_default().expect("vulkan session");
        let (vk_vec, _) = model
            .embed_vulkan_session_ids(&mut sess, &prompt_ids, None)
            .expect("vulkan embed");
        assert_unit_norm(&vk_vec, tag);

        let err = max_abs_diff(&cpu_vec, &vk_vec);
        let dot: f64 = cpu_vec
            .iter()
            .zip(&vk_vec)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        println!("{tag}: vk vs cpu max_abs_diff={err:e} cosine={dot:.9}");
        // Default Vulkan Q8_0 runs fused `-DQ8` producers + int8-activation dp4a matmuls
        // (`mmv_mrow`/`mmq`), which carries ~1% int8 activation quantization noise vs CPU.
        let (max_err, min_dot) = if opts.quant {
            (2.5e-2, 0.998)
        } else {
            (5e-4, 0.999_99)
        };
        assert!(
            err < max_err && dot > min_dot,
            "{tag}: vulkan diverges from cpu (max_abs_diff={err:e}, cosine={dot})"
        );
    }
}

/// `infr serve` on Vulkan: the parallel engine starts on BERT-type encoders and both its slots
/// embed.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn nomic_bert_and_moe_serve_two_parallel_slots() {
    let Some(_vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let dense = NomicOpts {
        pooling_type: Some(1),
        ..Default::default()
    };
    let moe = NomicOpts {
        moe: true,
        moe_every_n_layers: 2,
        pooling_type: Some(1),
        ..Default::default()
    };
    for (tag, opts) in [("nomic-par-dense", dense), ("nomic-par-moe", moe)] {
        parallel_embed::two_slots_embed_like_the_cpu(tag, &nomic_model(opts), false);
    }
}

/// End-to-end Metal-vs-CPU embedding parity for `nomic-bert` across F32 and Q8_0 weights,
/// fused/split QKV with biases, and Mean/Cls pooling + L2 norm.
#[cfg(metal_backend)]
#[test]
fn nomic_bert_metal_matches_cpu() {
    if infr_metal::MetalBackend::new().is_err() {
        infr_testkit::note_skip(&"no Metal GPU available");
        return;
    }
    let prompt_ids = [3u32, 7, 11, 19, 23, 5];
    let cases = [
        (
            "nomic-mtl-dense-f32-mean",
            NomicOpts {
                fused_qkv: true,
                with_qkv_bias: true,
                with_out_bias: true,
                with_ffn_bias: true,
                pooling_type: Some(1),
                ..Default::default()
            },
        ),
        (
            "nomic-mtl-dense-q8-cls",
            NomicOpts {
                quant: true,
                pooling_type: Some(2),
                ..Default::default()
            },
        ),
    ];

    for (tag, opts) in cases {
        let tmp = TempGguf::write(tag, &nomic_model(opts));
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.cpu.reference = !opts.quant;
        let model = SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg)).expect("load");
        let cpu_vec = model.embed_ids(&prompt_ids).expect("cpu embed");
        assert_unit_norm(&cpu_vec, tag);

        let mut sess = model.metal_session(128).expect("metal session");
        sess.observe_dispatches(true);
        let (mtl_vec, _) = model
            .embed_metal_session_ids(&mut sess, &prompt_ids, None)
            .expect("metal embed");
        assert_unit_norm(&mtl_vec, tag);
        let kernels = sess.dispatched_kernel_names();
        assert!(
            kernels.iter().any(|k| k.starts_with("attention_canvas")),
            "{tag}: expected bidirectional Metal canvas attention kernel, got {kernels:?}"
        );
        assert!(
            kernels.contains(&"layernorm_f32"),
            "{tag}: expected Metal LayerNorm kernel, got {kernels:?}"
        );
        assert!(
            kernels.iter().any(|k| k.starts_with("linear")),
            "{tag}: expected Metal linear kernel, got {kernels:?}"
        );

        let err = max_abs_diff(&cpu_vec, &mtl_vec);
        let dot: f64 = cpu_vec
            .iter()
            .zip(&mtl_vec)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        println!("{tag}: mtl vs cpu max_abs_diff={err:e} cosine={dot:.9}");
        let (max_err, min_dot) = if opts.quant {
            (2.5e-2, 0.998)
        } else {
            (5e-4, 0.999_99)
        };
        assert!(
            err < max_err && dot > min_dot,
            "{tag}: metal diverges from cpu (max_abs_diff={err:e}, cosine={dot})"
        );
    }
}
