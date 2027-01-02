//! Ministral 3-shaped `mistral3` files against llama.cpp: the query temperature past the original
//! context, YaRN's ramp and magnitude with every `rope.scaling` knob llama.cpp reads for the
//! arch, `rope_freqs.weight`, a tied and a separate output, q/k/v biases and a head width that is
//! not `n_embd / n_head`; and what the loader refuses.
//!
//! ```text
//! INFR_LLAMA_DEBUG=<llama.cpp>/build/bin/llama-debug [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_deepseek2 -- --ignored \
//!   synthetic_mistral3_regenerate
//! ```

use super::llama_cpp_oracle::{ORACLE_KV, ORACLE_MAX_ABS, Oracle, OracleRun, load_kv};
use super::*;

const ARCH: &str = "mistral3";
pub const N_LAYER: usize = 2;
const NE: usize = 48;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 32;
const NFF: usize = 96;
/// The oracle prompt's vocabulary, that of the `deepseek2` synthetic files.
const VOCAB: usize = 64;
/// Short, so that the prompts reach past it, and long enough that YaRN's ramp has pairs inside
/// it.
pub const ORIG_CTX: usize = 64;
/// Prompt lengths: wholly below the floor scale, one position past it, and past twice it.
const PROMPT_LENS: [usize; 3] = [8, 65, 150];
const TEMP_SCALE: f32 = 0.5;

/// How far a dropped knob must move the logits, well above [`ORACLE_MAX_ABS`].
const MIN_SEPARATION: f32 = 100.0 * ORACLE_MAX_ABS;

const REGENERATE: &str = "INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo \
     test -p infr-llama --test synthetic_deepseek2 -- --ignored synthetic_mistral3_regenerate";

pub fn key(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn tensor(l: usize, name: &str, shape: Vec<usize>, fill: Fill) -> TensorSpec {
    TensorSpec::new(format!("blk.{l}.{name}"), shape, fill)
}

/// The dense model with a tied output, the temperature and no rope key.
fn base() -> SyntheticModel {
    sized(NE, HD, NFF)
}

/// [`base`] at embedding width `ne`, head width `hd` and feed-forward width `nff`.
pub fn sized(ne: usize, hd: usize, nff: usize) -> SyntheticModel {
    let u = |k: &str, v: usize| (key(k), Meta::U32(v as u32));
    let meta = vec![
        ("general.architecture".to_string(), Meta::Str(ARCH.into())),
        u("block_count", N_LAYER),
        u("context_length", 4096),
        u("embedding_length", ne),
        u("feed_forward_length", nff),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_KV),
        u("attention.key_length", hd),
        u("attention.value_length", hd),
        u("rope.dimension_count", hd),
        u("rope.scaling.original_context_length", ORIG_CTX),
        (key("rope.freq_base"), Meta::F32(1.0e4)),
        (key("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        (key("attention.temperature_scale"), Meta::F32(TEMP_SCALE)),
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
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
        TensorSpec::new("token_embd.weight", vec![ne, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
    ];
    for l in 0..N_LAYER {
        let w = |name: &str, shape: Vec<usize>, amp: f32| {
            tensor(l, &format!("{name}.weight"), shape, Fill::Rand(amp))
        };
        tensors.extend([
            tensor(l, "attn_norm.weight", vec![ne], Fill::Gain),
            tensor(l, "ffn_norm.weight", vec![ne], Fill::Gain),
            w("attn_q", vec![ne, N_HEAD * hd], 0.4),
            w("attn_k", vec![ne, N_KV * hd], 0.4),
            w("attn_v", vec![ne, N_KV * hd], 0.4),
            w("attn_output", vec![N_HEAD * hd, ne], 0.2),
            w("ffn_gate", vec![ne, nff], 0.2),
            w("ffn_up", vec![ne, nff], 0.2),
            w("ffn_down", vec![nff, ne], 0.2),
        ]);
    }
    SyntheticModel { meta, tensors }
}

/// [`base`] declaring `rope.scaling.{key}` for each of `knobs`.
fn with_knobs(mut m: SyntheticModel, knobs: &[(&str, f32)]) -> SyntheticModel {
    for &(k, v) in knobs {
        m = with_new_meta(m, &key(&format!("rope.scaling.{k}")), Meta::F32(v));
    }
    m
}

/// `m` as a `"yarn"` file of factor 4.
pub fn yarn(m: SyntheticModel, knobs: &[(&str, f32)]) -> SyntheticModel {
    let m = with_new_meta(m, &key("rope.scaling.type"), Meta::Str("yarn".into()));
    with_knobs(with_knobs(m, &[("factor", 4.0)]), knobs)
}

/// Like the Ministral 3 files: YaRN with a log multiplier of 1, tied output.
pub fn plain_model() -> SyntheticModel {
    yarn(base(), &[("yarn_log_multiplier", 1.0)])
}

/// [`knobs_model`]'s knobs.
const KNOBS: [(&str, f32); 6] = [
    ("yarn_log_multiplier", 0.5),
    ("yarn_beta_fast", 4.0),
    ("yarn_beta_slow", 0.5),
    ("yarn_ext_factor", 0.5),
    ("attn_factor", 1.2),
    // Unread beside a non-zero extrapolation factor.
    ("yarn_attn_factor", 1.5),
];

/// Every knob off its default, a separate output and q/k/v biases.
fn knobs_model() -> SyntheticModel {
    let mut m = yarn(base(), &KNOBS);
    m.tensors.push(TensorSpec::new(
        "output.weight",
        vec![NE, VOCAB],
        Fill::Rand(0.5),
    ));
    for l in 0..N_LAYER {
        for (name, n) in [("attn_q", N_HEAD), ("attn_k", N_KV), ("attn_v", N_KV)] {
            m.tensors.push(tensor(
                l,
                &format!("{name}.bias"),
                vec![n * HD],
                Fill::Rand(0.5),
            ));
        }
    }
    m
}

/// An extrapolation factor of 0: no ramp, and `yarn_attn_factor` is the rope's factor.
fn no_ramp_model() -> SyntheticModel {
    yarn(
        base(),
        &[("yarn_ext_factor", 0.0), ("yarn_attn_factor", 1.3)],
    )
}

/// No YaRN, and per-pair divisors from `rope_freqs.weight`.
fn freqs_model() -> SyntheticModel {
    let mut m = base();
    m.tensors.push(TensorSpec::new(
        "rope_freqs.weight",
        vec![HD / 2],
        Fill::Exact((0..HD / 2).map(|i| 1.0 + 0.25 * i as f32).collect()),
    ));
    m
}

/// The oracle files: tag, model and fixture.
pub fn oracles() -> [(&'static str, SyntheticModel, Oracle); 4] {
    let oracle = |fixture| Oracle {
        fixture,
        lens: &PROMPT_LENS,
        regenerate: REGENERATE,
    };
    [
        (
            "m3-plain",
            plain_model(),
            oracle("tests/fixtures/synthetic_mistral3_llama_cpp.txt"),
        ),
        (
            "m3-knobs",
            knobs_model(),
            oracle("tests/fixtures/synthetic_mistral3_knobs_llama_cpp.txt"),
        ),
        (
            "m3-no-ramp",
            no_ramp_model(),
            oracle("tests/fixtures/synthetic_mistral3_no_ramp_llama_cpp.txt"),
        ),
        (
            "m3-freqs",
            freqs_model(),
            oracle("tests/fixtures/synthetic_mistral3_freqs_llama_cpp.txt"),
        ),
    ]
}

/// infr's CPU prefill against llama.cpp's logits at every stored length of every file.
#[test]
fn synthetic_mistral3_cpu_matches_llama_cpp() {
    let mut misses = Vec::new();
    for (tag, model, oracle) in oracles() {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load_kv(&tmp, ORACLE_KV);
        for OracleRun {
            tokens,
            logits: want,
        } in oracle.runs()
        {
            let got = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
            let err = max_abs_diff(&got, &want);
            let len = tokens.len();
            let (top, shared) = (top_ids(&got, 1) == top_ids(&want, 1), shared(&got, &want));
            println!(
                "synthetic {tag} cpu at {len} tokens: max |logit diff| {err:e}, same top-1 \
                 {top}, shared top-5 {shared}/5"
            );
            if err.is_nan() || err >= ORACLE_MAX_ABS || !top || shared != 5 {
                misses.push(format!("{tag} at {len} tokens: {err:e}"));
            }
        }
    }
    assert!(
        misses.is_empty(),
        "infr's CPU misses llama.cpp: {misses:#?}"
    );
}

/// The `k` ids of the largest logits, best first.
fn top_ids(logits: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    ids.truncate(k);
    ids
}

fn shared(a: &[f32], b: &[f32]) -> usize {
    let b = top_ids(b, 5);
    top_ids(a, 5).iter().filter(|id| b.contains(id)).count()
}

/// The temperature is exactly 1 up to the original context and moves the logits past it, so the
/// short prompt of the oracle says nothing about it and the long ones do.
#[test]
fn synthetic_mistral3_temperature_starts_past_the_original_context() {
    let off = with_meta(
        plain_model(),
        &key("attention.temperature_scale"),
        Meta::F32(0.0),
    );
    for len in [ORIG_CTX, ORIG_CTX + 1, 150] {
        let prompt = oracle_prompt(len);
        let with = cpu_logits_of("m3-temp-on", &plain_model(), &prompt);
        let without = cpu_logits_of("m3-temp-off", &off, &prompt);
        let d = max_abs_diff(&with, &without);
        println!("mistral3 temperature at {len} tokens: max|Δ| = {d:e}");
        if len <= ORIG_CTX {
            assert_eq!(with, without, "the temperature acts before the floor scale");
        } else {
            assert!(d > MIN_SEPARATION, "the temperature moves only {d}");
        }
    }
}

/// Each knob moves the logits past the oracle bound, so a loader that drops one cannot pass
/// [`synthetic_mistral3_cpu_matches_llama_cpp`].
#[test]
fn synthetic_mistral3_rope_knobs_move_the_logits_past_the_oracle_bound() {
    let prompt = oracle_prompt(150);
    let logits = |tag: &str, m: SyntheticModel| cpu_logits_of(tag, &m, &prompt);
    let moves = |what: &str, a: &[f32], b: &[f32]| {
        let d = max_abs_diff(a, b);
        println!("mistral3 {what}: max|Δ| = {d:e}");
        assert!(d > MIN_SEPARATION, "{what} moves only {d}");
    };
    let without = |dropped: &str| {
        let knobs: Vec<(&str, f32)> = KNOBS.into_iter().filter(|&(k, _)| k != dropped).collect();
        yarn(base(), &knobs)
    };
    let all = logits("m3-knob-all", yarn(base(), &KNOBS));
    for (k, _) in KNOBS {
        let part = logits("m3-knob-part", without(k));
        if k == "yarn_attn_factor" {
            assert_eq!(all, part, "{k} reached a ramping file");
        } else {
            moves(k, &all, &part);
        }
    }
    let ramped = logits("m3-ramp", plain_model());
    moves("no ramp", &ramped, &logits("m3-noramp", no_ramp_model()));
    moves(
        "yarn_attn_factor with no ramp",
        &logits("m3-attn", no_ramp_model()),
        &logits("m3-attn-default", yarn(base(), &[("yarn_ext_factor", 0.0)])),
    );
    moves(
        "rope_freqs.weight",
        &logits("m3-freqs", freqs_model()),
        &logits("m3-nofreqs", base()),
    );
}

/// With a temperature scale of 0 and no scaling, `mistral3` builds the `llama` block exactly:
/// the same config fields and the same logits to the bit. A Mistral Small 3.x or Devstral file
/// with no temperature and no YaRN therefore runs as the reference's `llama` path would.
#[test]
fn synthetic_mistral3_without_temperature_matches_llama() {
    let as_llama = |m: SyntheticModel| {
        let mut llama = m;
        for (key, _) in llama.meta.iter_mut() {
            if let Some(rest) = key.strip_prefix("mistral3.") {
                *key = format!("llama.{rest}");
            }
        }
        let llama = with_meta(llama, "general.architecture", Meta::Str("llama".into()));
        let llama = without_meta(llama, "llama.attention.temperature_scale");
        without_meta(llama, "llama.rope.scaling.original_context_length")
    };
    let prompt = oracle_prompt(8);
    let m3 = with_meta(base(), &key("attention.temperature_scale"), Meta::F32(0.0));
    let llama = as_llama(base());
    let cfg = |tag: &str, m: &SyntheticModel| {
        let tmp = TempGguf::write(tag, m);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open");
        infr_llama::Config::from_gguf(&g).expect("parses")
    };
    let (m3_cfg, llama_cfg) = (
        cfg("m3-as-llama-cfg", &m3),
        cfg("llama-as-llama-cfg", &llama),
    );
    assert_eq!(
        format!("{m3_cfg:?}"),
        format!("{llama_cfg:?}"),
        "a temperature-free, unscaled mistral3 differs from llama in its config"
    );
    let m3_logits = cpu_logits_of("m3-as-llama-cpu", &m3, &prompt);
    let llama_logits = cpu_logits_of("llama-as-llama-cpu", &llama, &prompt);
    assert_eq!(
        max_abs_diff(&m3_logits, &llama_logits),
        0.0,
        "mistral3 and llama produced different logits for the same weights"
    );
}

/// `blk.*.attn_output.bias` is optional on `mistral3` and applied after `wo` when present: a zero
/// bias is the identity to the bit, and a non-zero one moves the logits past the oracle bound.
#[test]
fn synthetic_mistral3_attention_output_bias_is_applied() {
    let with_bias = |fill: Fill| {
        let mut m = plain_model();
        for l in 0..N_LAYER {
            m.tensors
                .push(tensor(l, "attn_output.bias", vec![NE], fill.clone()));
        }
        m
    };
    let prompt = oracle_prompt(8);
    let none = cpu_logits_of("m3-bias-none", &plain_model(), &prompt);
    let zero = cpu_logits_of(
        "m3-bias-zero",
        &with_bias(Fill::Exact(vec![0.0; NE])),
        &prompt,
    );
    assert_eq!(none, zero, "a zero attention output bias moved the logits");
    let values: Vec<f32> = (0..NE).map(|i| 0.25 * ((i % 5) as f32 - 2.0)).collect();
    let biased = cpu_logits_of("m3-bias-some", &with_bias(Fill::Exact(values)), &prompt);
    let d = max_abs_diff(&none, &biased);
    println!("mistral3 attention output bias: max|Δ| = {d:e}");
    assert!(
        d > MIN_SEPARATION,
        "attn_output.bias was not applied (moved the logits by {d})"
    );
}

/// The floor scale is the original context, else the context length.
#[test]
fn synthetic_mistral3_floor_scale_is_the_original_context() {
    let floor = |m: SyntheticModel| {
        let tmp = TempGguf::write("m3-floor", &m);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open");
        let cfg = infr_llama::Config::from_gguf(&g).expect("parses");
        (cfg.attn_temp_scale, cfg.attn_temp_floor_scale)
    };
    assert_eq!(floor(plain_model()), (TEMP_SCALE, ORIG_CTX as u32));
    let orig = key("rope.scaling.original_context_length");
    assert_eq!(
        floor(without_meta(plain_model(), &orig)),
        (TEMP_SCALE, 4096)
    );
}

/// What the loader refuses, each by a message naming the cause.
#[test]
fn synthetic_mistral3_refuses_what_it_would_run_differently() {
    let extra = |name: &str, shape: Vec<usize>| {
        let mut m = plain_model();
        m.tensors
            .push(TensorSpec::new(name, shape, Fill::Rand(0.1)));
        m
    };
    let kv = |k: &str, v: Meta| with_new_meta(base(), &key(k), v);
    let cases: Vec<(SyntheticModel, &str)> = vec![
        (
            extra("blk.0.ffn_gate_inp.weight", vec![NE, 4]),
            "blk.0.ffn_gate_inp.weight",
        ),
        (
            extra("blk.0.ffn_norm_ada_down.weight", vec![NE, 4]),
            "ffn_norm_ada_down",
        ),
        (extra("blk.1.ffn_up.bias", vec![NFF]), "ffn_up.bias"),
        (kv("expert_count", Meta::U32(4)), "mixture-of-experts"),
        (kv("attention.causal", Meta::Bool(false)), "non-causal"),
        (
            yarn(base(), &[("yarn_beta_slow", -1.0)]),
            "yarn_beta_slow = -1",
        ),
        (
            yarn(base(), &[("yarn_beta_fast", f32::NAN)]),
            "yarn_beta_fast = NaN",
        ),
        (
            with_meta(base(), &key("attention.value_length"), Meta::U32(16)),
            "one head width",
        ),
        (
            with_meta(base(), &key("rope.dimension_count"), Meta::U32(16)),
            "ropes the whole head",
        ),
        (
            kv("rope.scaling.yarn_attn_factor", Meta::F32(1.5)),
            "without",
        ),
        (
            kv("rope.scaling.yarn_ext_factor", Meta::F32(1.0)),
            "without",
        ),
        (kv("rope.scaling.factor", Meta::F32(4.0)), "\"linear\""),
        (
            kv("rope.scaling.type", Meta::Str("longrope".into())),
            "longrope",
        ),
        (extra("rope_factors_long.weight", vec![16]), "LongRoPE"),
        (extra("rope_freqs.weight", vec![16]), "beside YaRN"),
        (
            yarn(base(), &[("yarn_log_multiplier", -100.0)]),
            "finite positive",
        ),
        (
            with_meta(
                plain_model(),
                &key("rope.scaling.original_context_length"),
                Meta::U32(0),
            ),
            "original context",
        ),
        (
            without_meta(plain_model(), &key("attention.layer_norm_rms_epsilon")),
            "layer_norm_rms_epsilon missing",
        ),
    ];
    for (i, (model, want)) in cases.into_iter().enumerate() {
        let why = config_err(&format!("m3-refuse-{i}"), &model);
        assert!(why.contains(want), "case {i}: want {want:?} in {why:?}");
    }
    // What sits next to a refusal loads: a causal file that says so, a ramp corner of 0, and
    // per-tensor `.scale` weights (applied during graph build/load).
    let causal = kv("attention.causal", Meta::Bool(true));
    let zero = yarn(base(), &[("yarn_beta_fast", 0.0), ("yarn_beta_slow", 0.0)]);
    let q_scale = extra("blk.0.attn_q.scale", vec![1]);
    for (tag, model) in [
        ("m3-causal", causal),
        ("m3-beta-0", zero),
        ("m3-q-scale", q_scale),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let g = infr_gguf::Gguf::open(tmp.path()).expect("open synthetic GGUF");
        infr_llama::Config::from_gguf(&g).expect(tag);
    }
}

/// The checked-in llama.cpp data was made from the files the builders write today.
#[test]
fn synthetic_mistral3_llama_cpp_fixtures_match_their_ggufs() {
    for (_, model, oracle) in oracles() {
        oracle.assert_made_from(&model);
    }
}

/// Recompute the fixtures ([`Oracle::regenerate_from`]), with what infr's CPU measured.
#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_mistral3_regenerate_llama_cpp_fixtures() {
    for (tag, model, oracle) in oracles() {
        let tmp = TempGguf::write(&format!("{tag}-ours"), &model);
        let ours = load_kv(&tmp, ORACLE_KV);
        let title = format!(
            "# llama.cpp logits for the synthetic Ministral 3-shaped mistral3 model `{tag}`\n\
             # (synthetic_deepseek2/mistral3.rs) at the last position of each prompt, one per\n\
             # vocabulary id.\n"
        );
        oracle.regenerate_from(tag, &model, &title, |ids, logits| {
            let cpu = ours.prefill_logits_cpu(ids).expect("cpu prefill");
            format!(
                "infr CPU at {} tokens: max |logit diff| {:e}",
                ids.len(),
                max_abs_diff(&cpu, logits)
            )
        });
    }
}
