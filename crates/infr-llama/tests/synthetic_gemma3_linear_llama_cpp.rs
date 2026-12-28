//! llama.cpp as an external oracle for `linear` rope scaling on `gemma3`, with no download: a tiny
//! synthetic gemma3 declaring `linear` factor 8, whose logits llama.cpp computed for the very
//! file this test builds. llama.cpp divides the angles of the global (non-sliding-window) layers
//! by the factor and leaves the sliding-window layers alone (`llama_model::get_rope_freq_scale`).
//!
//! `fixtures/synthetic_gemma3_linear_llama_cpp.txt` holds them;
//! [`synthetic_gemma3_linear_cpu_matches_llama_cpp`] compares infr's CPU prefill with them, and
//! checks the same file WITHOUT its scaling keys, and with every layer global (so every layer
//! scaled), is far from them, so the comparison cannot pass on an engine that ignores the scaling
//! or applies it to the wrong layers. The ignored
//! [`synthetic_gemma3_linear_regenerate_llama_cpp_fixture`], with `INFR_LLAMA_DEBUG` naming a
//! `llama-debug` binary, recomputes the fixture and checks the checked-in data still matches; it
//! writes the new file only into a directory `INFR_LLAMA_FIXTURE_OUT` names.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_gemma3_linear_llama_cpp
//! LD_LIBRARY_PATH=<llama.cpp>/build/bin INFR_LLAMA_DEBUG=<llama.cpp>/build/bin/llama-debug \
//!   [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_gemma3_linear_llama_cpp -- --ignored \
//!   synthetic_gemma3_linear_regenerate_llama_cpp_fixture
//! ```

use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use std::fmt::Write as _;

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
use llama_fixture::{max_abs_diff, read_oracle_fixture, token_text};

const N_LAYER: usize = 6;
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 32;
const NFF: usize = 96;
const VOCAB: usize = 64;
const LINEAR_FACTOR: f32 = 8.0;
/// Short, so the sliding-window layers see only the last few positions of [`ORACLE_PROMPT`].
const WINDOW: usize = 4;
/// Every `PATTERN`-th layer is global (layers 2 and 5 of [`N_LAYER`]), the rest sliding-window.
const PATTERN: usize = 3;
const ROPE_BASE: f32 = 1.0e6;
const ROPE_BASE_SWA: f32 = 1.0e4;
/// Its ids avoid the backslash and the double quote, which llama.cpp's prompt escaping and the
/// command line would rewrite.
const ORACLE_PROMPT: &[u32] = &[
    3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9, 52, 36, 18, 62, 25, 44, 7, 30, 56, 12, 39, 21,
];
/// The llama.cpp logits for [`ORACLE_PROMPT`]'s last position on [`gemma3_model`] with `linear`.
const ORACLE_FIXTURE: &str = "tests/fixtures/synthetic_gemma3_linear_llama_cpp.txt";
/// The bound on infr's CPU logits against the fixture. Both run f32 weights, but infr's CPU
/// rounds q, k and the KV cache to f16 as the GPU kernels do, where the fixture's llama.cpp runs
/// them in f32 (`-ctk f32 -ctv f32 -fa off`): the bound is that rounding's, and what the scaling
/// is held to is [`MIN_SEPARATION`], well above it.
const ORACLE_MAX_ABS: f32 = 5e-3;
/// How far each variant of the model (no scaling, every layer scaled) must sit from both the
/// fixture and the full model: well above [`ORACLE_MAX_ABS`].
const MIN_SEPARATION: f32 = 5e-2;

/// The synthetic gemma3 with the global layers every `pattern`-th layer, declaring `linear`
/// scaling when `linear` is set. [`fixture_model`] is the fixture's.
fn gemma3_model(pattern: usize, linear: bool) -> SyntheticModel {
    let k = |key: &str| format!("gemma3.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("gemma3".to_string()),
        ),
        u("block_count", N_LAYER),
        u("context_length", 4096),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        u("rope.dimension_count", HD),
        (k("rope.freq_base"), Meta::F32(ROPE_BASE)),
        (k("rope.freq_base_swa"), Meta::F32(ROPE_BASE_SWA)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        u("attention.sliding_window", WINDOW),
        u("attention.sliding_window_pattern", pattern),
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
    if linear {
        meta.extend([
            (k("rope.scaling.type"), Meta::Str("linear".to_string())),
            (k("rope.scaling.factor"), Meta::F32(LINEAR_FACTOR)),
        ]);
    }
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    let w = |l: usize, name: &str, shape: Vec<usize>, fill: Fill| {
        TensorSpec::new(format!("blk.{l}.{name}.weight"), shape, fill)
    };
    for l in 0..N_LAYER {
        tensors.extend([
            w(l, "attn_norm", vec![NE], Fill::Gain),
            w(l, "ffn_norm", vec![NE], Fill::Gain),
            w(l, "post_attention_norm", vec![NE], Fill::Gain),
            w(l, "post_ffw_norm", vec![NE], Fill::Gain),
            w(l, "attn_q_norm", vec![HD], Fill::Gain),
            w(l, "attn_k_norm", vec![HD], Fill::Gain),
            w(l, "attn_q", vec![NE, N_HEAD * HD], Fill::Rand(0.4)),
            w(l, "attn_k", vec![NE, N_KV * HD], Fill::Rand(0.4)),
            w(l, "attn_v", vec![NE, N_KV * HD], Fill::Rand(0.4)),
            w(l, "attn_output", vec![N_HEAD * HD, NE], Fill::Rand(0.2)),
            w(l, "ffn_gate", vec![NE, NFF], Fill::Rand(0.2)),
            w(l, "ffn_up", vec![NE, NFF], Fill::Rand(0.2)),
            w(l, "ffn_down", vec![NFF, NE], Fill::Rand(0.2)),
        ]);
    }
    SyntheticModel { meta, tensors }
}

/// The fixture's model: `linear` 8, global layers every [`PATTERN`]-th.
fn fixture_model() -> SyntheticModel {
    gemma3_model(PATTERN, true)
}

fn cpu_logits(tag: &str, model: &SyntheticModel) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    let cfg = infr_testkit::env_device_config();
    infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
        .expect("synthetic model load")
        .prefill_logits_cpu(ORACLE_PROMPT)
        .expect("cpu prefill")
}

/// **The external oracle that runs in CI.** infr's CPU prefill of the synthetic `linear` gemma3
/// against the logits llama.cpp computed for the same file and ids: the global layers' angles
/// divided by the factor, the sliding-window layers' untouched, and the attention score scale as
/// it is without scaling.
///
/// The same file with no scaling, and with every layer global (so every layer scaled), is each
/// far from the fixture and from the full model, so an engine that drops the scaling or applies
/// it to the wrong layers cannot pass.
#[test]
fn synthetic_gemma3_linear_cpu_matches_llama_cpp() {
    let (tokens, want) = read_oracle_fixture(ORACLE_FIXTURE);
    assert_eq!(tokens, ORACLE_PROMPT, "the fixture is for another prompt");
    assert_eq!(want.len(), VOCAB, "the fixture is for another vocabulary");
    let got = cpu_logits("gemma3-linear-oracle-cpu", &fixture_model());
    let err = max_abs_diff(&want, &got);
    println!("synthetic gemma3 linear cpu-vs-llama.cpp max |logit diff| {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "infr's CPU misses llama.cpp by {err} on the synthetic linear gemma3"
    );
    for (name, model) in [
        ("no scaling", gemma3_model(PATTERN, false)),
        ("every layer scaled", gemma3_model(1, true)),
    ] {
        let part = cpu_logits("gemma3-linear-oracle-part", &model);
        let (from_fixture, from_full) = (max_abs_diff(&want, &part), max_abs_diff(&got, &part));
        println!("{name}: {from_fixture:e} from the fixture, {from_full:e} from the full model");
        assert!(
            from_fixture > MIN_SEPARATION && from_full > MIN_SEPARATION,
            "{name} is only {from_fixture} from the fixture and {from_full} from the full \
             model: the comparison cannot tell it from the layer-selective scaling"
        );
    }
}

/// Recompute the fixture [`synthetic_gemma3_linear_cpu_matches_llama_cpp`] reads: write the
/// synthetic GGUF, run `llama-debug --save-logits` on [`ORACLE_PROMPT`]'s text (the binary
/// `INFR_LLAMA_DEBUG` names), check llama.cpp tokenized it to exactly those ids, and record its
/// last-position logits with the build's version line and the command. The result is compared with
/// the checked-in file, or written into the directory `INFR_LLAMA_FIXTURE_OUT` names
/// (`write_or_compare_fixture`).
///
/// Without `INFR_LLAMA_DEBUG` it returns at once.
#[test]
#[ignore = "recomputes the llama.cpp fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_gemma3_linear_regenerate_llama_cpp_fixture() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let tmp = TempGguf::write("gemma3-linear-oracle", &fixture_model());
    let prompt: String = ORACLE_PROMPT.iter().map(|&id| token_text(id)).collect();
    let version = llama_cpp_version(&exe);
    let (tokens, logits) = llama_debug_logits(
        &exe,
        tmp.path(),
        &prompt,
        &[
            "-ngl".as_ref(),
            "0".as_ref(),
            "-t".as_ref(),
            "2".as_ref(),
            "-ctk".as_ref(),
            "f32".as_ref(),
            "-ctv".as_ref(),
            "f32".as_ref(),
            "-fa".as_ref(),
            "off".as_ref(),
        ],
    );
    assert_eq!(
        tokens, ORACLE_PROMPT,
        "llama.cpp tokenized the prompt differently"
    );
    assert_eq!(logits.len(), VOCAB, "llama.cpp returned another vocabulary");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite llama.cpp logits"
    );

    let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
    let mut text = format!(
        "# llama.cpp logits for the synthetic linear gemma3 model (`fixture_model()` in\n\
         # synthetic_gemma3_linear_llama_cpp.rs) at the last position of ORACLE_PROMPT, one per\n\
         # vocabulary id.\n\
         # llama.cpp {version}\n\
         # Regenerate: LD_LIBRARY_PATH=<llama.cpp>/build/bin INFR_LLAMA_DEBUG=<llama-debug> \
         INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \
         -p infr-llama --test synthetic_gemma3_linear_llama_cpp -- --ignored \
         synthetic_gemma3_linear_regenerate_llama_cpp_fixture\n\
         # which runs: llama-debug -m <synthetic gguf> -p <ORACLE_PROMPT as text> --save-logits \
         --logits-output-dir <dir> -ngl 0 -t 2 -ctk f32 -ctv f32 -fa off\n\
         # tokens: {}\n",
        ids.join(" ")
    );
    for v in &logits {
        let _ = writeln!(text, "{v}");
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ORACLE_FIXTURE);
    if let Some(written) = write_or_compare_fixture(&path, &text) {
        println!("wrote {}", written.display());
    }
    println!("{version}");
}
