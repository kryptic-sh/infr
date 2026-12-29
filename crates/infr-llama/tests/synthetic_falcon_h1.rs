//! Synthetic-GGUF harness for `falcon-h1` (TII Falcon-H1): parallel Mamba-2 selective scan
//! (`ssm_in`, causal `conv1d` with optional `ssm_conv1d.bias`, `ssm_a`, `ssm_d`, `ssm_dt.bias`,
//! optional grouped RMSNorm `ssm_norm.weight`, `ssm_out`) summed with NEOX-RoPE GQA attention
//! (split Q/K/V with optional biases or fused `attn_qkv.weight`) on shared `attn_norm.weight`,
//! followed by bare `ffn_norm` (no `.weight` suffix) + SwiGLU FFN with optional biases, optional
//! tied `output.weight`, Vulkan parity against the CPU, and explicit refusals on Metal and EP.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_falcon_h1 --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_falcon_h1 -- --ignored \
//!     synthetic_falcon_h1_regenerate_llama_cpp_fixtures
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

const N_LAYER: usize = 2;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const NFF: usize = 96;

const D_CONV: usize = 4;
const D_STATE: usize = 8;
const N_GROUP: usize = 2;
const DT_RANK: usize = 4;
const D_INNER: usize = 32;
const CC: usize = D_INNER + 2 * N_GROUP * D_STATE; // 64
const D_IN_PROJ: usize = 2 * D_INNER + 2 * N_GROUP * D_STATE + DT_RANK; // 100

const RMS_EPS: f32 = 1.0e-5;
const ROPE_THETA: f32 = 1.0e5;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const FULL_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_falcon_h1_full_short_llama_cpp.txt",
    "tests/fixtures/synthetic_falcon_h1_full_llama_cpp.txt",
];
const MINIMAL_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_falcon_h1_minimal_short_llama_cpp.txt",
    "tests/fixtures/synthetic_falcon_h1_minimal_llama_cpp.txt",
];

const ORACLE_MAX_ABS: f32 = 1.0e-4;
const MOVE_MIN_ABS: f32 = 1.0e-2;
const ORACLE_KV: &str = "f32";

#[derive(Clone, Copy)]
struct FalconH1Opts {
    ne: usize,
    nff: usize,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_conv_bias: bool,
    with_ssm_norm: bool,
    with_ffn_bias: bool,
    with_unused_optionals: bool,
    tied_output: bool,
    quant: bool,
}

impl FalconH1Opts {
    const fn full() -> Self {
        Self {
            ne: NE,
            nff: NFF,
            fused_qkv: false,
            with_qkv_bias: true,
            with_conv_bias: true,
            with_ssm_norm: true,
            with_ffn_bias: true,
            with_unused_optionals: true,
            tied_output: false,
            quant: false,
        }
    }

    const fn minimal() -> Self {
        Self {
            ne: NE,
            nff: NFF,
            fused_qkv: true,
            with_qkv_bias: false,
            // llama.cpp's `mamba-base.cpp` passes `ssm_conv1d_b` directly to `ggml_add`, so the
            // oracle fixture keeps `ssm_conv1d.bias`; conv-bias-free files are checked below.
            with_conv_bias: true,
            with_ssm_norm: false,
            with_ffn_bias: false,
            with_unused_optionals: false,
            tied_output: true,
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

fn falcon_h1_model(opts: FalconH1Opts) -> SyntheticModel {
    let arch = "falcon-h1";
    let mk = |k: &str| format!("{arch}.{k}");
    let u = |k: &str, v: usize| (mk(k), Meta::U32(v as u32));
    let mat_fill = |scale: f32, qdt: DType| {
        if opts.quant {
            Fill::Quant(qdt)
        } else {
            Fill::Rand(scale)
        }
    };

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", opts.ne),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("feed_forward_length", opts.nff),
        u("rope.dimension_count", HD),
        (mk("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("ssm.conv_kernel", D_CONV),
        u("ssm.inner_size", D_INNER),
        u("ssm.state_size", D_STATE),
        u("ssm.time_step_rank", DT_RANK),
        u("ssm.group_count", N_GROUP),
    ];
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
    if opts.with_unused_optionals {
        tensors.push(TensorSpec::new(
            "rope_freqs.weight",
            vec![HD / 2],
            Fill::Exact(varied_gain(HD / 2, 9)),
        ));
    }

    for l in 0..N_LAYER {
        let p = |n: &str| format!("blk.{l}.{n}");
        let decays: Vec<f32> = (0..DT_RANK).map(|h| -0.65 - 0.15 * h as f32).collect();
        let skip_d: Vec<f32> = (0..DT_RANK).map(|h| 0.4 + 0.2 * h as f32).collect();
        let dt_bias: Vec<f32> = (0..DT_RANK).map(|h| -1.5 + 1.1 * h as f32).collect();

        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 3 + 2)),
        ));
        // `falcon-h1.cpp` creates `blk.{l}.ffn_norm` with no `.weight` suffix.
        tensors.push(TensorSpec::new(
            p("ffn_norm"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 5 + 4)),
        ));

        // Parallel Mamba-2 branch
        tensors.push(TensorSpec::new(
            p("ssm_in.weight"),
            vec![opts.ne, D_IN_PROJ],
            mat_fill(0.25, DType::Q8_0),
        ));
        tensors.push(TensorSpec::new(
            p("ssm_conv1d.weight"),
            vec![D_CONV, CC],
            Fill::Rand(0.25),
        ));
        if opts.with_conv_bias {
            tensors.push(TensorSpec::new(
                p("ssm_conv1d.bias"),
                vec![CC],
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
        if opts.with_ssm_norm {
            tensors.push(TensorSpec::new(
                p("ssm_norm.weight"),
                vec![D_INNER / N_GROUP, N_GROUP],
                Fill::Exact(varied_gain(D_INNER, l * 7 + 1)),
            ));
        }
        tensors.push(TensorSpec::new(
            p("ssm_out.weight"),
            vec![D_INNER, opts.ne],
            mat_fill(0.25, DType::Q8_0),
        ));

        // Parallel GQA attention branch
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
        if opts.with_unused_optionals {
            tensors.push(TensorSpec::new(
                p("attn_output.bias"),
                vec![opts.ne],
                Fill::Rand(0.15),
            ));
        }

        // SwiGLU FFN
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
        .expect("synthetic falcon-h1 load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

#[test]
fn synthetic_falcon_h1_parses_and_refuses_metal_and_ep_backends() {
    let tmp = TempGguf::write("falcon-h1-refuse", &falcon_h1_model(FalconH1Opts::full()));
    let loaded = load(&tmp, ORACLE_KV).expect("falcon-h1 loads");
    let c = loaded.config();
    assert!(c.falcon_h1 && c.permute_qk_neox && !c.qk_norm && c.qkv_bias);
    assert!(!c.is_recurrent_layer(0) && c.is_mamba2_layer(0));
    assert!(c.has_unrewindable_state() && !c.can_truncate_to_depth());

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
        .expect_err("metal must refuse falcon-h1")
        .to_string();
    assert!(
        metal_err.contains("not yet implemented") || metal_err.contains("macOS only"),
        "unexpected metal refusal: {metal_err}"
    );
    let ep_err = loaded
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse falcon-h1")
        .to_string();
    assert!(
        ep_err.contains("falcon-h1") && ep_err.contains("not yet implemented"),
        "unexpected EP refusal: {ep_err}"
    );
}

fn with_q8_0_weights(mut model: SyntheticModel) -> SyntheticModel {
    for t in &mut model.tensors {
        if matches!(t.fill, Fill::Quant(_)) {
            t.fill = Fill::Quant(DType::Q8_0);
        }
    }
    model
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_falcon_h1_vulkan_matches_cpu() {
    if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()).is_none() {
        return;
    }
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    let quant_opts = FalconH1Opts {
        quant: true,
        ..FalconH1Opts::full()
    };
    for (tag, model, bound, is_quant) in [
        (
            "falcon-h1-full-f32-vk",
            falcon_h1_model(FalconH1Opts::full()),
            5.0e-3f32,
            false,
        ),
        (
            "falcon-h1-minimal-f32-vk",
            falcon_h1_model(FalconH1Opts::minimal()),
            5.0e-3f32,
            false,
        ),
        (
            "falcon-h1-full-q8-vk",
            with_q8_0_weights(falcon_h1_model(quant_opts)),
            8.0e-2f32,
            true,
        ),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, "f16").expect("falcon-h1 Vulkan load");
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
        for (chunk_label, ubatch) in [("unchunked", None), ("ub3", Some(3usize))] {
            let vk_f = loaded
                .forced_logits(
                    infr_llama::seam::ForcedOn::Vulkan,
                    |c| {
                        c.prof.ops = prof_ops;
                        if let Some(ub) = ubatch {
                            c.device.ubatch = Some(ub);
                            c.device.ubatch_specified = true;
                        }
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
                "{tag} ({chunk_label}) prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
                decode_tokens.len()
            );
            if is_quant {
                assert!(
                    rel < bound,
                    "{tag} ({chunk_label}) prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                    decode_tokens.len()
                );
            } else {
                assert!(
                    err < bound,
                    "{tag} ({chunk_label}) prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                    decode_tokens.len()
                );
            }
        }
    }
}

#[test]
fn synthetic_falcon_h1_cpu_logits_match_llama_cpp() {
    for (tag, opts, fixtures) in [
        ("falcon-h1-full-oracle", FalconH1Opts::full(), FULL_FIXTURES),
        (
            "falcon-h1-minimal-oracle",
            FalconH1Opts::minimal(),
            MINIMAL_FIXTURES,
        ),
    ] {
        let model = falcon_h1_model(opts);
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, ORACLE_KV).expect("synthetic falcon-h1 load");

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
}

#[test]
fn synthetic_falcon_h1_ablations_move_logits() {
    let base_want = cpu_logits(
        "fh1-ablate-base",
        &falcon_h1_model(FalconH1Opts::full()),
        LONG_PROMPT,
    );
    assert!(base_want.iter().all(|v| v.is_finite()));

    let set_suffix = |suffix: &str, val: f32| {
        let mut m = falcon_h1_model(FalconH1Opts::full());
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
        ("attn_output.weight", ".attn_output.weight", 0.0),
        ("ffn_norm", ".ffn_norm", 1.0),
        ("ffn_gate.bias", ".ffn_gate.bias", 0.0),
        ("ffn_up.bias", ".ffn_up.bias", 0.0),
        ("ffn_down.bias", ".ffn_down.bias", 0.0),
    ] {
        let moved = max_abs_diff(
            &base_want,
            &cpu_logits(
                &format!("fh1-ablate-{label}"),
                &set_suffix(suffix, val),
                LONG_PROMPT,
            ),
        );
        println!("synthetic falcon-h1 ablated {label}: max|Δ| {moved:e}");
        assert!(moved > MOVE_MIN_ABS, "{label} moved logits by only {moved}");
    }

    // In `falcon-h1.cpp`, `blk.{i}.attn_output.bias` and `rope_freqs.weight` are loaded as
    // `TENSOR_NOT_REQUIRED` but unused (`build_attn` passes `NULL` and `get_rope_params` nulls
    // `res.factors`), so zeroing them leaves logits unchanged.
    for (label, suffix) in [
        ("attn_output.bias", ".attn_output.bias"),
        ("rope_freqs.weight", ".rope_freqs.weight"),
    ] {
        let moved = max_abs_diff(
            &base_want,
            &cpu_logits(
                &format!("fh1-unused-{label}"),
                &set_suffix(suffix, 0.0),
                LONG_PROMPT,
            ),
        );
        assert_eq!(
            moved, 0.0,
            "{label} should be ignored by falcon-h1 just like llama.cpp"
        );
    }

    // Minimal variant without `ssm_conv1d.bias` loads and produces finite logits.
    let no_conv_bias = falcon_h1_model(FalconH1Opts {
        with_conv_bias: false,
        ..FalconH1Opts::minimal()
    });
    let no_cb_logits = cpu_logits("fh1-no-conv-bias", &no_conv_bias, LONG_PROMPT);
    assert_eq!(no_cb_logits.len(), VOCAB);
    assert!(no_cb_logits.iter().all(|v| v.is_finite()));
}

#[test]
fn synthetic_falcon_h1_cpu_rows_give_the_same_bits_in_any_chunks() {
    let quant_opts = FalconH1Opts {
        ne: 256,
        nff: 256,
        quant: true,
        ..FalconH1Opts::full()
    };
    for (label, mut model) in [
        (
            "synthetic falcon-h1 full",
            falcon_h1_model(FalconH1Opts::full()),
        ),
        (
            "synthetic falcon-h1 minimal",
            falcon_h1_model(FalconH1Opts::minimal()),
        ),
        ("synthetic falcon-h1 quantized", falcon_h1_model(quant_opts)),
    ] {
        for (k, v) in &mut model.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(VOCAB as u32);
            }
        }
        let tmp = TempGguf::write(label, &model);
        let load_fn =
            |cfg| infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("falcon-h1 load");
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
fn synthetic_falcon_h1_regenerate_llama_cpp_fixtures() {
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

    for (tag, label, opts, fixtures) in [
        (
            "fh1-full-regen",
            "falcon-h1 (full)",
            FalconH1Opts::full(),
            FULL_FIXTURES,
        ),
        (
            "fh1-min-regen",
            "falcon-h1 (minimal)",
            FalconH1Opts::minimal(),
            MINIMAL_FIXTURES,
        ),
    ] {
        let model = falcon_h1_model(opts);
        let tmp = TempGguf::write(tag, &model);
        for (prompt, fixture) in PROMPTS.into_iter().zip(fixtures) {
            let text: String = prompt.iter().map(|&i| token_text(i)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
            assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
            assert_eq!(logits.len(), VOCAB);
            let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
            let mut out = format!(
                "# llama.cpp logits for the synthetic {label} of synthetic_falcon_h1.rs at\n\
                 # the last position of its prompt, one per vocabulary id.\n\
                 # llama.cpp {version}, on the CPU (`--device none`).\n\
                 # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
                 #   -p infr-llama --test synthetic_falcon_h1 -- --ignored \\\n\
                 #   synthetic_falcon_h1_regenerate_llama_cpp_fixtures\n\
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
