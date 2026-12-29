//! Synthetic-GGUF harness for `gpt-oss`: a tiny model with several KV heads, sliding-window and
//! full layers, non-zero attention sinks and every bias, a routed MoE on each layer and the
//! keys the converter writes, neither the window pattern nor the window layers' rope base among
//! them. It is written to a temp file and driven through the REAL loader and seam, on the CPU
//! unconditionally and on Vulkan behind `#[ignore]`.
//!
//! The same model is scored against llama.cpp with no model download:
//! `fixtures/synthetic_gpt_oss{_short,}_llama_cpp.txt` hold the logits llama.cpp computed for it,
//! at a prompt inside the window and one several windows long. Each header names the llama.cpp
//! build and the command that wrote it.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_gpt_oss
//! cargo test -p infr-llama --test synthetic_gpt_oss -- --include-ignored   # + Vulkan
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_gpt_oss -- --ignored synthetic_gpt_oss_regenerate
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
/// The widths are multiples of 32, the block of the Vulkan native kernels and of MXFP4.
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const NFF: usize = 32;
const N_EXPERT: usize = 8;
const N_USED: usize = 3;
const VOCAB: usize = 64;
const WINDOW: usize = 4;
/// The prompt inside the window, and one several windows long. The ids avoid the backslash and
/// the double quote, which llama.cpp's prompt escaping and the command line would rewrite.
const SHORT_PROMPT: &[u32] = &[3, 11, 5];
const LONG_PROMPT: &[u32] = &[
    3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9, 52, 36, 18, 62, 25, 44, 7, 30, 56, 12, 39, 21,
];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
/// The llama.cpp logits for each of [`PROMPTS`]' last positions on [`gpt_oss_model`].
const ORACLE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_gpt_oss_short_llama_cpp.txt",
    "tests/fixtures/synthetic_gpt_oss_llama_cpp.txt",
];
/// The bound on infr's CPU logits against the fixture: f32 on both sides, so only summation
/// order separates them.
const ORACLE_MAX_ABS: f32 = 1e-4;
/// The bound on Vulkan's logits (f16 KV) against the CPU reference, the value `synthetic_lfm3.rs`
/// and `synthetic_gemma4.rs` use: about ten times the largest difference seen (2.1e-3, on an
/// RX 7900 XTX and a Raphael iGPU alike) and a tenth of the smallest change that dropping one
/// bias or sink makes (0.23). The computed bound comes with the accuracy slice.
const VULKAN_MAX_ABS: f32 = 2e-2;
/// The KV format both engines run at, so that neither rounds its cache.
const ORACLE_KV: &str = "f32";

/// A vector of `n` values, `big` on every seventh and `-big` on every eleventh, so that the
/// expert activation's clamps bind on some units and not on others.
fn biases(n: usize, big: f32) -> Fill {
    Fill::Exact(
        (0..n)
            .map(|i| match (i % 7, i % 11) {
                (0, _) => big,
                (_, 0) => -big,
                _ => 0.1 * ((i % 5) as f32 - 2.0),
            })
            .collect(),
    )
}

fn gpt_oss_model() -> SyntheticModel {
    let k = |key: &str| format!("gpt-oss.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("gpt-oss".to_string()),
        ),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        u("attention.sliding_window", WINDOW),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF),
        (k("rope.freq_base"), Meta::F32(1.0e3)),
        (k("rope.scaling.type"), Meta::Str("yarn".to_string())),
        (k("rope.scaling.factor"), Meta::F32(4.0)),
        u("rope.scaling.original_context_length", 8),
        // The minimum tokenizer `build_tokenizer` accepts; the tests hand token ids to the seam.
        (
            "tokenizer.ggml.model".to_string(),
            Meta::Str("gpt2".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            Meta::StrArr(
                (0..VOCAB as u32)
                    .map(|i| token_text(i).to_string())
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(2)),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            Meta::Bool(false),
        ),
    ];
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.3)),
    ];
    for l in 0..N_LAYER {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t("post_attention_norm.weight", vec![NE], Fill::Gain);
        t("attn_q.weight", vec![NE, N_HEAD * HD], Fill::Rand(0.3));
        t("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3));
        t("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3));
        t("attn_q.bias", vec![N_HEAD * HD], Fill::Rand(0.5));
        t("attn_k.bias", vec![N_KV * HD], Fill::Rand(0.5));
        t("attn_v.bias", vec![N_KV * HD], Fill::Rand(0.5));
        t("attn_output.weight", vec![N_HEAD * HD, NE], Fill::Rand(0.2));
        t("attn_output.bias", vec![NE], Fill::Rand(0.5));
        // One sink per head, large enough to take a share of each row's weight.
        let sinks = (0..N_HEAD).map(|h| 1.0 + (l + h) as f32 * 0.7).collect();
        t("attn_sinks.weight", vec![N_HEAD], Fill::Exact(sinks));
        t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.6));
        // Large enough to change which experts a row selects.
        t("ffn_gate_inp.bias", vec![N_EXPERT], Fill::Rand(2.0));
        t(
            "ffn_gate_exps.weight",
            vec![NE, NFF, N_EXPERT],
            Fill::Rand(0.4),
        );
        t(
            "ffn_up_exps.weight",
            vec![NE, NFF, N_EXPERT],
            Fill::Rand(0.4),
        );
        t(
            "ffn_down_exps.weight",
            vec![NFF, NE, N_EXPERT],
            Fill::Rand(0.1),
        );
        t(
            "ffn_gate_exps.bias",
            vec![NFF, N_EXPERT],
            biases(NFF * N_EXPERT, 12.0),
        );
        t(
            "ffn_up_exps.bias",
            vec![NFF, N_EXPERT],
            biases(NFF * N_EXPERT, 9.0),
        );
        t("ffn_down_exps.bias", vec![NE, N_EXPERT], Fill::Rand(0.5));
    }
    SyntheticModel { meta, tensors }
}

/// [`gpt_oss_model`] with its expert weights in MXFP4, as the converter writes gpt-oss's.
fn gpt_oss_mxfp4_model() -> SyntheticModel {
    let mut model = gpt_oss_model();
    for t in &mut model.tensors {
        if t.name.ends_with("_exps.weight") {
            t.fill = Fill::Quant(DType::Mxfp4);
        }
    }
    model
}

/// The engine configuration of the device the environment names (`INFR_DEV`; unset keeps the
/// backend's default), with its GPU knobs and the KV format named `kv`.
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
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

/// `model` without tensor `name`.
fn without(mut model: SyntheticModel, name: &str) -> SyntheticModel {
    let before = model.tensors.len();
    model.tensors.retain(|t| t.name != name);
    assert_eq!(model.tensors.len(), before - 1, "no tensor {name}");
    model
}

fn refusal(tag: &str, model: &SyntheticModel) -> String {
    let tmp = TempGguf::write(tag, model);
    let err = load(&tmp, "f16").err().expect("the file must be refused");
    format!("{err:#}")
}

/// A file with neither the pattern key nor the window layers' rope base parses to llama.cpp's
/// defaults for them.
#[test]
fn synthetic_gpt_oss_parses_its_absent_keys_as_llama_cpp_does() {
    let tmp = TempGguf::write("gptoss-parse", &gpt_oss_model());
    let model = load(&tmp, "f16").expect("synthetic model load");
    let c = model.config();
    assert!(c.gpt_oss && c.qkv_bias && c.permute_qk_neox);
    assert_eq!(c.swa_window, WINDOW);
    for l in 0..N_LAYER {
        assert_eq!(c.is_swa_layer(l), l % 2 == 0, "layer {l} window");
        assert_eq!(c.layer_rope_theta(l), 1.0e3, "layer {l} rope base");
        assert!(c.is_moe_layer(l));
    }
    let moe = c.moe.expect("a MoE model");
    assert_eq!(
        (moe.n_expert, moe.n_used, moe.n_ff_exp),
        (N_EXPERT, N_USED, NFF)
    );
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Softmax);
    assert!(moe.norm_w);
    assert!(c.yarn_rope_divisors().is_some(), "YaRN applies");
}

/// The output head and each bias and sink are required tensors: a file without one is refused
/// naming it.
#[test]
fn synthetic_gpt_oss_refuses_a_missing_bias_or_sink() {
    let layer = [
        "attn_output.bias",
        "attn_sinks.weight",
        "ffn_gate_inp.bias",
        "ffn_gate_exps.bias",
        "ffn_up_exps.bias",
        "ffn_down_exps.bias",
    ]
    .map(|name| format!("blk.1.{name}"));
    for name in layer.into_iter().chain(["output.weight".to_string()]) {
        let err = refusal("gptoss-missing", &without(gpt_oss_model(), &name));
        assert!(
            err.contains(&format!("{name} is missing")),
            "unexpected refusal without {name}: {err}"
        );
    }
}

/// The window layers' rope base is read, and under YaRN one other than the full layers' is
/// refused; so is a window pattern of 0.
#[test]
fn synthetic_gpt_oss_refuses_what_it_cannot_run() {
    let mut other_base = gpt_oss_model();
    other_base
        .meta
        .push(("gpt-oss.rope.freq_base_swa".to_string(), Meta::F32(2.0e3)));
    let err = refusal("gptoss-swa-base", &other_base);
    assert!(err.contains("rope.freq_base_swa"), "{err}");

    let mut all_window = gpt_oss_model();
    all_window.meta.push((
        "gpt-oss.attention.sliding_window_pattern".to_string(),
        Meta::U32(0),
    ));
    let err = refusal("gptoss-pattern", &all_window);
    assert!(err.contains("sliding_window_pattern = 0"), "{err}");

    let mut grouped = gpt_oss_model();
    grouped
        .meta
        .push(("gpt-oss.expert_group_count".to_string(), Meta::U32(2)));
    let err = refusal("gptoss-groups", &grouped);
    assert!(err.contains("expert_group_count = 2"), "{err}");

    let mut no_eps = gpt_oss_model();
    no_eps
        .meta
        .retain(|(k, _)| k != "gpt-oss.attention.layer_norm_rms_epsilon");
    let err = refusal("gptoss-eps", &no_eps);
    assert!(err.contains("layer_norm_rms_epsilon missing"), "{err}");
}

/// **The external oracle that runs in CI.** infr's CPU prefill against the logits llama.cpp
/// computed for the same file and ids, inside the window and past it.
#[test]
fn synthetic_gpt_oss_cpu_matches_llama_cpp() {
    let model = gpt_oss_model();
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "{fixture} is for another prompt");
        assert_eq!(want.len(), VOCAB, "{fixture} is for another vocabulary");
        let got = cpu_logits("gptoss-oracle", &model, prompt);
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic gpt-oss at {} tokens, cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr's CPU misses llama.cpp by {err} at {} tokens",
            prompt.len()
        );
    }
}

/// Every bias and sink moves the logits by over ten times the Vulkan bound, and so far past the
/// oracle's: a loader or a graph that drops one passes neither comparison.
#[test]
fn synthetic_gpt_oss_every_bias_and_sink_reaches_the_logits() {
    let base = gpt_oss_model();
    let want = cpu_logits("gptoss-base", &base, LONG_PROMPT);
    for name in [
        "attn_q.bias",
        "attn_k.bias",
        "attn_v.bias",
        "attn_output.bias",
        "attn_sinks.weight",
        "ffn_gate_inp.bias",
        "ffn_gate_exps.bias",
        "ffn_up_exps.bias",
        "ffn_down_exps.bias",
    ] {
        let mut m = gpt_oss_model();
        for t in m.tensors.iter_mut().filter(|t| t.name.ends_with(name)) {
            // A sink of -inf would be no sink; a large negative one is as good.
            let v = if name == "attn_sinks.weight" {
                -30.0
            } else {
                0.0
            };
            t.fill = Fill::Exact(vec![v; t.numel()]);
        }
        let got = cpu_logits("gptoss-zeroed", &m, LONG_PROMPT);
        let moved = max_abs_diff(&want, &got);
        println!("synthetic gpt-oss without {name}: max|Δ| {moved:e}");
        assert!(
            moved > 10.0 * VULKAN_MAX_ABS,
            "{name} moves the logits by only {moved}"
        );
    }
}

/// The prompt prefilled in chunks of 64, 25, 5, 3 and one row at a time gives the same ids and
/// the same bits in the decode steps. The prompt is past the 64 rows the window layers' ring
/// holds at the short chunks, so those wrap it, one write of 25 across the end, while at 64 the
/// ring still holds every position. The experts are MXFP4, as a real file's: an MoE is prefilled
/// in chunks only for a quantized expert dtype (`MOE_MMQ_DTYPES`).
#[test]
fn synthetic_gpt_oss_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("gptoss-rows", &gpt_oss_mxfp4_model());
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..90).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity_across_rings(
        "synthetic gpt-oss",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        6,
        &[64, 25, 5, 3, 1],
    );
}

/// The Vulkan seam against the CPU reference: the sinks' scalar attention over several KV heads,
/// the window mask on alternate layers, the biased router and experts, with f32 experts and with
/// MXFP4 ones.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_gpt_oss_vulkan_matches_cpu() {
    for (experts, model) in [("f32", gpt_oss_model()), ("MXFP4", gpt_oss_mxfp4_model())] {
        let tmp = TempGguf::write("gptoss-vk", &model);
        let mut cfg = kv_config("f16");
        cfg.kernels.cpu.reference = true;
        let loaded = infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("synthetic model load");
        for prompt in PROMPTS {
            let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
            let got = loaded
                .prefill_logits_vulkan(prompt)
                .expect("vulkan prefill");
            let err = max_abs_diff(&want, &got);
            println!(
                "synthetic gpt-oss, {experts} experts, at {} tokens, vulkan-vs-cpu max |logit \
                 diff| {err:e}",
                prompt.len()
            );
            assert!(
                err < VULKAN_MAX_ABS,
                "Vulkan misses the CPU by {err} with {experts} experts"
            );
        }
    }
}

/// Experts paged from disk compute `Activation::SwigluOai` and the router/expert biases on both
/// f32 and MXFP4 banks, matching the CPU reference through prefill and decode.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_gpt_oss_vulkan_paged_experts_match_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    for (experts, model) in [("f32", gpt_oss_model()), ("MXFP4", gpt_oss_mxfp4_model())] {
        let tmp = TempGguf::write("gptoss-paged", &model);
        let mut cfg = kv_config("f16");
        cfg.kernels.cpu.reference = true;
        cfg.paging.cache = Some(infr_core::SizeSpec::Bytes(1));
        let loaded = infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("synthetic model load");
        let want = loaded.prefill_logits_cpu(LONG_PROMPT).expect("cpu prefill");
        let got = loaded
            .prefill_logits_vulkan(LONG_PROMPT)
            .expect("paged vulkan prefill");
        let err = max_abs_diff(&want, &got);
        println!("synthetic gpt-oss paged ({experts}), vulkan-vs-cpu max |logit diff| {err:e}");
        assert!(
            err < VULKAN_MAX_ABS,
            "paged Vulkan misses the CPU by {err} with {experts} experts"
        );
        let mut session = loaded.vulkan_session(64).expect("session");
        let ids = loaded
            .generate_vulkan_session_ids(&mut session, LONG_PROMPT, 2, |_| {})
            .expect("paged decode step");
        assert_eq!(ids.len(), 2);
    }
}

/// Recompute the fixtures: write the synthetic GGUF, run `llama-debug --save-logits` (the binary
/// `INFR_LLAMA_DEBUG` names) on each prompt's text, check llama.cpp tokenized it to exactly those
/// ids, and record its last-position logits. The result is compared with the checked-in file, or
/// written into the directory `INFR_LLAMA_FIXTURE_OUT` names. Without `INFR_LLAMA_DEBUG` it
/// returns at once.
#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_gpt_oss_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = gpt_oss_model();
    let tmp = TempGguf::write("gptoss-oracle-regen", &model);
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
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits("gptoss-regen-cpu", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic gpt-oss of synthetic_gpt_oss.rs at the last\n\
             # position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_gpt_oss -- --ignored synthetic_gpt_oss_regenerate\n\
             # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
             --logits-output-dir <dir> --cache-type-k f32 --cache-type-v f32 --flash-attn off \
             --device none\n\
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
        write_or_compare_fixture(&path, &out);
    }
}
