//! Synthetic-GGUF harness for `plamo2` (Preferred Networks PLaMo-2): sequential Mamba-2
//! selective scan (`attention.head_count_kv[il] == 0`, `ssm.group_count == 0`, `ssm_in`
//! interleaving `(z, x)` per head, `ssm_conv1d` over `x` only, `ssm_x` projecting to
//! RMS-normed `(B, C, dt)` with `dt_dim = max(64, n_embd / 16)`, `ssm_dt` + `ssm_dt.bias`,
//! scalar `ssm_a`/`ssm_d`, `silu(z) * y` gating) interleaved with GQA attention (`attn_qkv.weight`,
//! per-head `[head_dim, n_head]` / `[head_dim, n_kv]` pre-RoPE QK RMSNorm, and NEOX RoPE),
//! sandwich norms (`post_attention_norm` and `post_ffw_norm` without `.weight` suffix), fused
//! `ffn_up.weight` (`[n_embd, 2*n_ff]`) SwiGLU FFN without `ffn_gate.weight`, optional tied
//! `output.weight`, and explicit non-CPU backend refusals.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_plamo2 --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_plamo2 -- --ignored \
//!     synthetic_plamo2_regenerate_llama_cpp_fixtures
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
const DT_RANK: usize = 4;

const RMS_EPS: f32 = 1.0e-5;
const ROPE_THETA: f32 = 1.0e5;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61, 14, 33, 20];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];

const FULL_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_plamo2_full_short_llama_cpp.txt",
    "tests/fixtures/synthetic_plamo2_full_llama_cpp.txt",
];
const TIED_PARTIAL_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_plamo2_tied_partial_short_llama_cpp.txt",
    "tests/fixtures/synthetic_plamo2_tied_partial_llama_cpp.txt",
];

const ORACLE_MAX_ABS: f32 = 1.0e-4;
const MOVE_MIN_ABS: f32 = 1.0e-3;
const ORACLE_KV: &str = "f32";

#[derive(Clone, Copy)]
struct Plamo2Opts {
    ne: usize,
    nff: usize,
    kv_per_layer: [u32; N_LAYER],
    rope_dim: usize,
    tied_output: bool,
    quant: bool,
}

impl Plamo2Opts {
    const fn full() -> Self {
        Self {
            ne: NE,
            nff: NFF,
            kv_per_layer: [0, N_KV as u32, 0, N_KV as u32],
            rope_dim: HD,
            tied_output: false,
            quant: false,
        }
    }

    const fn tied_partial() -> Self {
        Self {
            ne: NE,
            nff: NFF,
            kv_per_layer: [0, 0, N_KV as u32, 0],
            rope_dim: HD / 2,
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

fn plamo2_model(opts: Plamo2Opts) -> SyntheticModel {
    let arch = "plamo2";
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
    let dt_dim = (opts.ne / 16).max(64);

    let mut meta = vec![
        ("general.architecture".into(), Meta::Str(arch.into())),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", opts.ne),
        u("attention.head_count", N_HEAD),
        (
            mk("attention.head_count_kv"),
            Meta::U32Arr(opts.kv_per_layer.to_vec()),
        ),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("feed_forward_length", opts.nff),
        u("rope.dimension_count", opts.rope_dim),
        (mk("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("ssm.conv_kernel", D_CONV),
        u("ssm.inner_size", d_inner),
        u("ssm.state_size", D_STATE),
        u("ssm.time_step_rank", DT_RANK),
        u("ssm.group_count", 0),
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

    for (l, &n_kv) in opts.kv_per_layer.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        let decays: Vec<f32> = (0..DT_RANK).map(|h| -0.65 - 0.15 * h as f32).collect();
        let skip_d: Vec<f32> = (0..DT_RANK).map(|h| 0.4 + 0.2 * h as f32).collect();
        let dt_bias: Vec<f32> = (0..DT_RANK).map(|h| -1.5 + 1.1 * h as f32).collect();

        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 3 + 2)),
        ));

        if n_kv == 0 {
            tensors.push(TensorSpec::new(
                p("ssm_in.weight"),
                vec![opts.ne, 2 * d_inner],
                mat_fill(0.25, DType::Q8_0),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_conv1d.weight"),
                vec![D_CONV, d_inner],
                Fill::Rand(0.25),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_x.weight"),
                vec![d_inner, dt_dim + 2 * D_STATE],
                mat_fill(0.25, DType::Q8_0),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_dt.weight"),
                vec![dt_dim, DT_RANK],
                mat_fill(0.25, DType::Q8_0),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_dt.bias"),
                vec![DT_RANK],
                Fill::Exact(dt_bias),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_a"),
                vec![DT_RANK],
                Fill::Exact(decays),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_d"),
                vec![DT_RANK],
                Fill::Exact(skip_d),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_dt_norm"),
                vec![dt_dim],
                Fill::Exact(varied_gain(dt_dim, l * 5 + 3)),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_b_norm"),
                vec![D_STATE],
                Fill::Exact(varied_gain(D_STATE, l * 7 + 1)),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_c_norm"),
                vec![D_STATE],
                Fill::Exact(varied_gain(D_STATE, l * 11 + 2)),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_out.weight"),
                vec![d_inner, opts.ne],
                mat_fill(0.25, DType::Q8_0),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_qkv.weight"),
                vec![opts.ne, (N_HEAD + 2 * N_KV) * HD],
                mat_fill(0.3, DType::Q8_0),
            ));
            tensors.push(TensorSpec::new(
                p("attn_q_norm.weight"),
                vec![HD, N_HEAD],
                Fill::Exact(varied_gain(HD * N_HEAD, l * 5 + 7)),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k_norm.weight"),
                vec![HD, N_KV],
                Fill::Exact(varied_gain(HD * N_KV, l * 9 + 4)),
            ));
            tensors.push(TensorSpec::new(
                p("attn_output.weight"),
                vec![N_HEAD * HD, opts.ne],
                mat_fill(0.25, DType::Q8_0),
            ));
        }

        tensors.push(TensorSpec::new(
            p("post_attention_norm"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 3 + 9)),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_norm.weight"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 5 + 4)),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up.weight"),
            vec![opts.ne, opts.nff * 2],
            mat_fill(0.25, DType::Q4K),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down.weight"),
            vec![opts.nff, opts.ne],
            mat_fill(0.25, DType::Q5_0),
        ));
        tensors.push(TensorSpec::new(
            p("post_ffw_norm"),
            vec![opts.ne],
            Fill::Exact(varied_gain(opts.ne, l * 7 + 6)),
        ));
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
        .expect("synthetic plamo2 load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

#[test]
fn synthetic_plamo2_parses_and_refuses_non_cpu_backends() {
    let tmp = TempGguf::write("plamo2-refuse", &plamo2_model(Plamo2Opts::full()));
    let loaded = load(&tmp, ORACLE_KV).expect("plamo2 loads");
    let c = loaded.config();
    assert!(c.plamo2 && c.qk_norm && c.sandwich_norm && !c.permute_qk_neox);
    assert!(c.is_mamba2_layer(0) && c.is_recurrent_layer(0));
    assert!(!c.is_mamba2_layer(1) && !c.is_recurrent_layer(1));
    assert!(c.has_unrewindable_state() && !c.can_truncate_to_depth());

    let vk_err = loaded
        .prefill_logits_vulkan(SHORT_PROMPT)
        .expect_err("vulkan must refuse plamo2");
    assert!(
        format!("{vk_err:#}").contains("arch=plamo2 on the vulkan backend is not yet implemented"),
        "unexpected vulkan refusal: {vk_err:#}"
    );
    let vk_sess_err = loaded
        .vulkan_session_default()
        .err()
        .expect("vulkan session must refuse plamo2");
    assert!(
        format!("{vk_sess_err:#}")
            .contains("arch=plamo2 on the vulkan backend is not yet implemented"),
        "unexpected vulkan session refusal: {vk_sess_err:#}"
    );
}

#[test]
fn synthetic_plamo2_cpu_logits_match_llama_cpp() {
    for (tag, opts, fixtures) in [
        ("plamo2-full-oracle", Plamo2Opts::full(), FULL_FIXTURES),
        (
            "plamo2-tied-partial-oracle",
            Plamo2Opts::tied_partial(),
            TIED_PARTIAL_FIXTURES,
        ),
    ] {
        let model = plamo2_model(opts);
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, ORACLE_KV).expect("synthetic plamo2 load");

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
fn synthetic_plamo2_ablations_move_logits() {
    let base_want = cpu_logits(
        "plamo2-ablate-base",
        &plamo2_model(Plamo2Opts::full()),
        LONG_PROMPT,
    );
    assert!(base_want.iter().all(|v| v.is_finite()));

    let set_suffix = |suffix: &str, val: f32| {
        let mut m = plamo2_model(Plamo2Opts::full());
        for t in m.tensors.iter_mut().filter(|t| t.name.ends_with(suffix)) {
            t.fill = Fill::Exact(vec![val; t.numel()]);
        }
        m
    };

    for (label, suffix, val) in [
        ("ssm_a", ".ssm_a", 0.0),
        ("ssm_d", ".ssm_d", 0.0),
        ("ssm_dt.bias", ".ssm_dt.bias", 0.0),
        ("ssm_dt_norm", ".ssm_dt_norm", 1.0),
        ("ssm_b_norm", ".ssm_b_norm", 1.0),
        ("ssm_c_norm", ".ssm_c_norm", 1.0),
        ("ssm_x.weight", ".ssm_x.weight", 0.0),
        ("ssm_dt.weight", ".ssm_dt.weight", 0.0),
        ("ssm_out.weight", ".ssm_out.weight", 0.0),
        ("attn_q_norm.weight", ".attn_q_norm.weight", 1.0),
        ("attn_k_norm.weight", ".attn_k_norm.weight", 1.0),
        ("post_attention_norm", ".post_attention_norm", 1.0),
        ("post_ffw_norm", ".post_ffw_norm", 1.0),
    ] {
        let moved = max_abs_diff(
            &base_want,
            &cpu_logits(
                &format!("plamo2-ablate-{label}"),
                &set_suffix(suffix, val),
                LONG_PROMPT,
            ),
        );
        println!("synthetic plamo2 ablated {label}: max|Δ| {moved:e}");
        assert!(moved > MOVE_MIN_ABS, "{label} moved logits by only {moved}");
    }
}

#[test]
fn synthetic_plamo2_cpu_rows_give_the_same_bits_in_any_chunks() {
    let quant_opts = Plamo2Opts {
        ne: 256,
        nff: 256,
        quant: true,
        ..Plamo2Opts::full()
    };
    for (label, mut model) in [
        ("synthetic plamo2 full", plamo2_model(Plamo2Opts::full())),
        (
            "synthetic plamo2 tied partial",
            plamo2_model(Plamo2Opts::tied_partial()),
        ),
        ("synthetic plamo2 quantized", plamo2_model(quant_opts)),
    ] {
        for (k, v) in &mut model.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(VOCAB as u32);
            }
        }
        let tmp = TempGguf::write(label, &model);
        let load_fn =
            |cfg| infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("plamo2 load");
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
fn synthetic_plamo2_regenerate_llama_cpp_fixtures() {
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
        opts: Plamo2Opts,
        runs: &'static [(&'static [u32], &'static str)],
    }
    let specs = [
        RegenSpec {
            tag: "plamo2-full-regen",
            label: "plamo2 (full)",
            opts: Plamo2Opts::full(),
            runs: &[
                (SHORT_PROMPT, FULL_FIXTURES[0]),
                (LONG_PROMPT, FULL_FIXTURES[1]),
            ],
        },
        RegenSpec {
            tag: "plamo2-tied-partial-regen",
            label: "plamo2 (tied output, partial RoPE)",
            opts: Plamo2Opts::tied_partial(),
            runs: &[
                (SHORT_PROMPT, TIED_PARTIAL_FIXTURES[0]),
                (LONG_PROMPT, TIED_PARTIAL_FIXTURES[1]),
            ],
        },
    ];

    for RegenSpec {
        tag,
        label,
        opts,
        runs,
    } in specs
    {
        let model = plamo2_model(opts);
        let tmp = TempGguf::write(tag, &model);
        for &(prompt, fixture) in runs {
            let text: String = prompt.iter().map(|&i| token_text(i)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
            assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
            assert_eq!(logits.len(), VOCAB);
            let ours = cpu_logits(&format!("{tag}-cpu"), &model, prompt);
            let mut out = format!(
                "# llama.cpp logits for the synthetic {label} of synthetic_plamo2.rs at\n\
                 # the last position of its prompt, one per vocabulary id.\n\
                 # llama.cpp {version}, on the CPU (`--device none`).\n\
                 # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
                 #   -p infr-llama --test synthetic_plamo2 -- --ignored \\\n\
                 #   synthetic_plamo2_regenerate_llama_cpp_fixtures\n\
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
