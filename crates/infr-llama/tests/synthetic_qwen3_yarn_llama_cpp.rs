//! llama.cpp as an external oracle for YaRN on `qwen3`, with no download: a tiny synthetic qwen3
//! declaring `yarn` (factor 4, an original context short enough that the ramp has pairs inside
//! it), whose logits llama.cpp computed for the very file this test builds.
//!
//! `fixtures/synthetic_qwen3_yarn_llama_cpp.txt` holds them;
//! [`synthetic_qwen3_yarn_cpu_matches_llama_cpp`] compares infr's CPU prefill with them, and
//! checks the same file WITHOUT its YaRN keys is far from them, so the comparison cannot pass on
//! an engine that ignores the scaling. The ignored
//! [`synthetic_qwen3_yarn_regenerate_llama_cpp_fixture`], with `INFR_LLAMA_DEBUG` naming a
//! `llama-debug` binary, recomputes the fixture and checks the checked-in data still matches; it
//! writes the new file only into a directory `INFR_LLAMA_FIXTURE_OUT` names.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_qwen3_yarn_llama_cpp
//! INFR_LLAMA_DEBUG=<llama.cpp>/build/bin/llama-debug [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_qwen3_yarn_llama_cpp -- --ignored \
//!   synthetic_qwen3_yarn_regenerate_llama_cpp_fixture
//! ```

use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};

const N_LAYER: usize = 2;
const NE: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 32;
const NFF: usize = 96;
const VOCAB: usize = 64;
const YARN_FACTOR: f32 = 4.0;
/// Short enough that the ramp's corners fall inside the rope's pairs (`HD / 2` of them at base
/// [`ROPE_BASE`]): the first pairs stay as they are, the next few blend, the rest take the factor.
const YARN_ORIG_CTX: u32 = 64;
const ROPE_BASE: f32 = 1.0e4;
/// Its ids avoid the backslash and the double quote, which llama.cpp's prompt escaping and the
/// command line would rewrite.
const ORACLE_PROMPT: &[u32] = &[
    3, 11, 5, 40, 27, 8, 61, 14, 33, 20, 47, 9, 52, 36, 18, 62, 25, 44, 7, 30, 56, 12, 39, 21,
];
/// The llama.cpp logits for [`ORACLE_PROMPT`]'s last position on [`qwen3_model`] with YaRN.
const ORACLE_FIXTURE: &str = "tests/fixtures/synthetic_qwen3_yarn_llama_cpp.txt";
/// The bound on infr's CPU logits against the fixture. Both run f32 weights, but infr's CPU
/// rounds q, k and the KV cache to f16 as the GPU kernels do, where the fixture's llama.cpp runs
/// them in f32 (`-ctk f32 -ctv f32 -fa off`): the bound is that rounding's, and what the YaRN
/// halves are held to is [`MIN_SEPARATION`], well above it.
const ORACLE_MAX_ABS: f32 = 5e-3;
/// How far each variant of the model (no scaling, the ramp alone, the magnitude alone) must sit
/// from both the fixture and the full YaRN model: well above [`ORACLE_MAX_ABS`].
const MIN_SEPARATION: f32 = 5e-2;

/// Token `id`'s text: the printable ASCII characters from `!` on, each its own GPT-2 byte-level
/// symbol, so with no merges llama.cpp's tokenizer reads a string of them back as exactly these
/// ids.
fn token_text(id: u32) -> char {
    char::from(b'!' + u8::try_from(id).expect("a vocab id"))
}

/// The synthetic qwen3, declaring YaRN with `yarn = Some((original context, attn_factor))`, or no
/// scaling with `None`. [`full_yarn`] is the fixture's.
fn qwen3_model(yarn: Option<(u32, f32)>) -> SyntheticModel {
    let k = |key: &str| format!("qwen3.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("qwen3".to_string()),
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
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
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
    if let Some((orig_ctx, attn_factor)) = yarn {
        meta.extend([
            (k("rope.scaling.type"), Meta::Str("yarn".to_string())),
            (k("rope.scaling.factor"), Meta::F32(YARN_FACTOR)),
            (
                k("rope.scaling.original_context_length"),
                Meta::U32(orig_ctx),
            ),
            (k("rope.scaling.attn_factor"), Meta::F32(attn_factor)),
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

/// The fixture's model: the ramp and the magnitude both.
fn full_yarn() -> Option<(u32, f32)> {
    Some((YARN_ORIG_CTX, 1.0))
}

/// The ramp alone: `attn_factor` cancels the magnitude `1 + 0.1·ln(factor)` that YaRN multiplies
/// in (`Yarn::magnitude`), so q and k keep their length.
fn ramp_only() -> Option<(u32, f32)> {
    Some((YARN_ORIG_CTX, 1.0 / (1.0 + 0.1 * YARN_FACTOR.ln())))
}

/// The magnitude alone: an original context so long that every pair sits below the ramp, whose
/// divisors are then all 1.
fn magnitude_only() -> Option<(u32, f32)> {
    Some((1_000_000_000, 1.0))
}

fn cpu_logits(tag: &str, model: &SyntheticModel) -> Vec<f32> {
    let tmp = TempGguf::write(tag, model);
    let cfg = infr_testkit::env_device_config();
    infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
        .expect("synthetic model load")
        .prefill_logits_cpu(ORACLE_PROMPT)
        .expect("cpu prefill")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit vector lengths");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, |m, d| {
            if m.is_nan() || d.is_nan() {
                f32::NAN
            } else {
                m.max(d)
            }
        })
}

/// The fixture's token ids and logits: `# tokens:` names the ids, every other non-`#` line is one
/// logit.
fn read_oracle_fixture() -> (Vec<u32>, Vec<f32>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ORACLE_FIXTURE);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut tokens = None;
    let mut logits = Vec::new();
    for line in text.lines() {
        if let Some(ids) = line.strip_prefix("# tokens:") {
            tokens = Some(
                ids.split_whitespace()
                    .map(|t| t.parse().expect("a token id"))
                    .collect(),
            );
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            logits.push(line.trim().parse().expect("a logit"));
        }
    }
    (tokens.expect("the fixture names its token ids"), logits)
}

/// **The external oracle that runs in CI.** infr's CPU prefill of the synthetic YaRN qwen3 against
/// the logits llama.cpp computed for the same file and ids: the ramp's per-pair angles and the
/// `1 + 0.1·ln(factor)` magnitude on q and k, in f32 on both sides.
///
/// Each half is held to the fixture on its own: the same file with no scaling, with the ramp
/// alone and with the magnitude alone is each far from the fixture and from the full model, so an
/// engine that drops either half, or both, cannot pass.
#[test]
fn synthetic_qwen3_yarn_cpu_matches_llama_cpp() {
    let (tokens, want) = read_oracle_fixture();
    assert_eq!(tokens, ORACLE_PROMPT, "the fixture is for another prompt");
    assert_eq!(want.len(), VOCAB, "the fixture is for another vocabulary");
    let got = cpu_logits("qwen3-yarn-oracle-cpu", &qwen3_model(full_yarn()));
    let err = max_abs_diff(&want, &got);
    println!("synthetic qwen3 YaRN cpu-vs-llama.cpp max |logit diff| {err:e}");
    assert!(
        err < ORACLE_MAX_ABS,
        "infr's CPU misses llama.cpp by {err} on the synthetic YaRN qwen3"
    );
    for (name, yarn) in [
        ("no scaling", None),
        ("the ramp alone", ramp_only()),
        ("the magnitude alone", magnitude_only()),
    ] {
        let part = cpu_logits("qwen3-yarn-oracle-part", &qwen3_model(yarn));
        let (from_fixture, from_full) = (max_abs_diff(&want, &part), max_abs_diff(&got, &part));
        println!("{name}: {from_fixture:e} from the fixture, {from_full:e} from the full model");
        assert!(
            from_fixture > MIN_SEPARATION && from_full > MIN_SEPARATION,
            "{name} is only {from_fixture} from the fixture and {from_full} from the full YaRN \
             model: the comparison cannot tell it from the full scaling"
        );
    }
}

/// Recompute the fixture [`synthetic_qwen3_yarn_cpu_matches_llama_cpp`] reads: write the synthetic
/// GGUF, run `llama-debug --save-logits` on [`ORACLE_PROMPT`]'s text (the binary `INFR_LLAMA_DEBUG`
/// names), check llama.cpp tokenized it to exactly those ids, and record its last-position logits
/// with the build's version line and the command. The result is compared with the checked-in file,
/// or written into the directory `INFR_LLAMA_FIXTURE_OUT` names (`write_or_compare_fixture`).
///
/// Without `INFR_LLAMA_DEBUG` it returns at once.
#[test]
#[ignore = "recomputes the llama.cpp fixture: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_qwen3_yarn_regenerate_llama_cpp_fixture() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        eprintln!("skip: INFR_LLAMA_DEBUG not set");
        return;
    };
    let tmp = TempGguf::write("qwen3-yarn-oracle", &qwen3_model(full_yarn()));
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
        "# llama.cpp logits for the synthetic YaRN qwen3 model (`qwen3_model(full_yarn())` in\n\
         # synthetic_qwen3_yarn_llama_cpp.rs) at the last position of ORACLE_PROMPT, one per\n\
         # vocabulary id.\n\
         # llama.cpp {version}\n\
         # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \
         -p infr-llama --test synthetic_qwen3_yarn_llama_cpp -- --ignored \
         synthetic_qwen3_yarn_regenerate_llama_cpp_fixture\n\
         # which runs: llama-debug -m <synthetic gguf> -p <ORACLE_PROMPT as text> --save-logits \
         --logits-output-dir <dir> -ngl 0 -t 2 -ctk f32 -ctv f32 -fa off\n\
         # tokens: {}\n",
        ids.join(" ")
    );
    for v in &logits {
        text.push_str(&format!("{v}\n"));
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(ORACLE_FIXTURE);
    if let Some(written) = write_or_compare_fixture(&path, &text) {
        println!("wrote {}", written.display());
    }
    println!("{version}");
}
