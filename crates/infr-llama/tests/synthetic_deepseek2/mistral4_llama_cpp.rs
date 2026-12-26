//! Mistral Small 4-shaped `mistral4` files against llama.cpp: the fused `ffn_gate_up_exps` banks,
//! a YaRN multiplier other than 1, and every `rope.scaling` knob llama.cpp reads for the arch.
//! One file ramps (declared corners and extrapolation factor, under which llama.cpp leaves
//! `yarn_attn_factor` unread), the other has an extrapolation factor of 0 (no ramp, and
//! `yarn_attn_factor` applies).
//!
//! ```text
//! INFR_LLAMA_DEBUG=<llama.cpp>/build/bin/llama-debug [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_deepseek2 -- --ignored \
//!   synthetic_mistral4_regenerate
//! ```

use super::llama_cpp_oracle::{
    ORACLE_KV, ORACLE_MAX_ABS, Oracle, OracleRun, as_llama_cpp_file, load_kv,
};
use super::mistral4::{m4_dims, with_fused_exps};
use super::*;

/// The ramp corners and factors the files declare, other than llama.cpp's defaults. Each corner
/// alone has to move an end of the ramp on this model's short rope and original context, which
/// most values near the defaults do not.
const M4_BETA_FAST: f32 = 4.0;
const M4_BETA_SLOW: f32 = 4.0;
const M4_EXT_FACTOR: f32 = 0.5;
const M4_YARN_ATTN_FACTOR: f32 = 1.5;

/// The llama.cpp data of [`mistral4_model`].
const M4_ORACLE: Oracle = Oracle {
    fixture: "tests/fixtures/synthetic_mistral4_llama_cpp.txt",
    lens: &M4_PROMPT_LENS,
    regenerate: M4_REGENERATE,
};

/// The llama.cpp data of [`mistral4_no_ramp_model`].
const M4_NO_RAMP_ORACLE: Oracle = Oracle {
    fixture: "tests/fixtures/synthetic_mistral4_no_ramp_llama_cpp.txt",
    lens: &M4_PROMPT_LENS,
    regenerate: M4_REGENERATE,
};

/// The prompt lengths scored against llama.cpp.
const M4_PROMPT_LENS: [usize; 3] = [8, 16, 40];

/// The command that regenerates both fixtures.
const M4_REGENERATE: &str = "INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo \
     test -p infr-llama --test synthetic_deepseek2 -- --ignored synthetic_mistral4_regenerate";

/// The canonical MLA model as `mistral4` with fused expert banks (its YaRN multiplier is not 1),
/// without any `rope.scaling` knob beyond that model's.
fn mistral4_default_knobs() -> SyntheticModel {
    let d = m4_dims();
    let arch = infr_llama::arch::MISTRAL4;
    let m = with_fused_exps(mla_model(arch, &d, None), &d);
    as_llama_cpp_file(m, arch, &d)
}

/// `m` declaring each `rope.scaling.{key}` of `knobs`.
fn with_knobs(mut m: SyntheticModel, knobs: &[(&str, f32)]) -> SyntheticModel {
    for &(key, v) in knobs {
        m = with_new_meta(m, &format!("mistral4.rope.scaling.{key}"), Meta::F32(v));
    }
    m
}

/// Declared ramp corners, a partial extrapolation factor, and a `yarn_attn_factor` that
/// llama.cpp does not read beside it.
fn mistral4_model() -> SyntheticModel {
    with_knobs(
        mistral4_default_knobs(),
        &[
            ("yarn_beta_fast", M4_BETA_FAST),
            ("yarn_beta_slow", M4_BETA_SLOW),
            ("yarn_ext_factor", M4_EXT_FACTOR),
            ("yarn_attn_factor", M4_YARN_ATTN_FACTOR),
        ],
    )
}

/// An extrapolation factor of 0: llama.cpp takes `yarn_attn_factor` as the rope's factor.
fn mistral4_no_ramp_model() -> SyntheticModel {
    with_knobs(
        mistral4_default_knobs(),
        &[
            ("yarn_ext_factor", 0.0),
            ("yarn_attn_factor", M4_YARN_ATTN_FACTOR),
        ],
    )
}

/// Both oracle files, with the data made from each and a tag for its temporary files.
fn m4_oracles() -> [(&'static str, SyntheticModel, Oracle); 2] {
    [
        ("m4-oracle", mistral4_model(), M4_ORACLE),
        (
            "m4-oracle-no-ramp",
            mistral4_no_ramp_model(),
            M4_NO_RAMP_ORACLE,
        ),
    ]
}

/// infr's CPU prefill against llama.cpp's logits at every stored length of both files.
#[test]
fn synthetic_mistral4_cpu_matches_llama_cpp() {
    let mut misses = Vec::new();
    for (tag, model, oracle) in m4_oracles() {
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
            println!("synthetic {tag} cpu at {len} tokens: max |logit diff| {err:e}");
            if err.is_nan() || err >= ORACLE_MAX_ABS {
                misses.push(format!("{tag} at {len} tokens: {err:e}"));
            }
        }
    }
    assert!(
        misses.is_empty(),
        "infr's CPU misses llama.cpp: {misses:#?}"
    );
}

/// Each declared knob moves the logits past the oracle bound, so a loader that drops one cannot
/// pass [`synthetic_mistral4_cpu_matches_llama_cpp`]; and beside a non-zero extrapolation factor
/// `yarn_attn_factor` moves nothing.
#[test]
fn synthetic_mistral4_rope_knobs_move_the_logits_past_the_oracle_bound() {
    let prompt = oracle_prompt(*M4_PROMPT_LENS.last().expect("lengths"));
    let logits = |tag: &str, knobs: &[(&str, f32)]| {
        let m = with_knobs(mistral4_default_knobs(), knobs);
        cpu_logits_of(tag, &m, &prompt)
    };
    let moves = |what: &str, a: &[f32], b: &[f32]| {
        let d = max_abs_diff(a, b);
        println!("mistral4 {what}: max|Δ| = {d:e}");
        assert!(d > 10.0 * ORACLE_MAX_ABS, "{what} moves only {d}");
    };
    let default = logits("m4-knobs-none", &[]);
    for (key, v) in [
        ("yarn_beta_fast", M4_BETA_FAST),
        ("yarn_beta_slow", M4_BETA_SLOW),
    ] {
        let tag = format!("m4-knobs-{key}");
        moves(key, &default, &logits(&tag, &[(key, v)]));
    }
    let ext = [("yarn_ext_factor", M4_EXT_FACTOR)];
    moves(
        "extrapolation factor",
        &default,
        &logits("m4-knobs-ext", &ext),
    );
    let no_ramp = logits("m4-knobs-ext0", &[("yarn_ext_factor", 0.0)]);
    let attn = [
        ("yarn_ext_factor", 0.0),
        ("yarn_attn_factor", M4_YARN_ATTN_FACTOR),
    ];
    moves(
        "yarn_attn_factor with no ramp",
        &no_ramp,
        &logits("m4-knobs-attn0", &attn),
    );
    let unread = [("yarn_attn_factor", M4_YARN_ATTN_FACTOR)];
    assert_eq!(
        default,
        logits("m4-knobs-attn-unread", &unread),
        "yarn_attn_factor reached the logits of a ramping file"
    );
}

/// The checked-in llama.cpp data was made from the files the builders write today.
#[test]
fn synthetic_mistral4_llama_cpp_fixtures_match_their_ggufs() {
    for (_, model, oracle) in m4_oracles() {
        oracle.assert_made_from(&model);
    }
}

/// Recompute both fixtures ([`Oracle::regenerate_from`]), with what infr's CPU measured against
/// each.
#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_mistral4_regenerate_llama_cpp_fixtures() {
    let tmp_default = TempGguf::write("m4-oracle-default", &mistral4_default_knobs());
    let ours_default = load_kv(&tmp_default, ORACLE_KV);
    for (tag, model, oracle) in m4_oracles() {
        let tmp = TempGguf::write(&format!("{tag}-ours"), &model);
        let ours = load_kv(&tmp, ORACLE_KV);
        let title = format!(
            "# llama.cpp logits for the synthetic Mistral Small 4-shaped mistral4 model `{tag}`\n\
             # (synthetic_deepseek2/mistral4_llama_cpp.rs) at the last position of each prompt,\n\
             # one per vocabulary id.\n"
        );
        oracle.regenerate_from(tag, &model, &title, |ids, logits| {
            let cpu = ours.prefill_logits_cpu(ids).expect("cpu prefill");
            let default = ours_default.prefill_logits_cpu(ids).expect("cpu prefill");
            format!(
                "infr CPU at {} tokens: max |logit diff| {:e}; with no rope knob declared {:e}",
                ids.len(),
                max_abs_diff(&cpu, logits),
                max_abs_diff(&default, logits)
            )
        });
    }
}
