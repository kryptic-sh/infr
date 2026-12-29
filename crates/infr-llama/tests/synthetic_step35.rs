//! Synthetic-GGUF harness for `step35`: SWA pattern, per-layer query head counts and
//! partial NEOX RoPE, optional Q/K RMSNorm, head-wise sigmoid attention gate (`attn_gate.weight`),
//! dense leading layer, sigmoid MoE with `exp_probs_b.bias`, plain-summed shared expert,
//! post-SiLU SwiGLU clamps (`swiglu_clamp_exp` / `swiglu_clamp_shexp`), and inline NextN blocks
//! skipped at inference.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_step35
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_step35 -- --ignored \
//!     synthetic_step35_regenerate_llama_cpp_fixtures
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

const N_LAYER_TRUNK: usize = 4;
const N_NEXTN: usize = 1;
const N_LAYER_ALL: usize = N_LAYER_TRUNK + N_NEXTN;
const NE: usize = 64;
const N_HEAD_SWA: usize = 6;
const N_HEAD_FULL: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const RAW_ROPE_DIM: usize = 16; // full layers halve to 8; SWA layers keep 16
const NFF: usize = 64;
const NFF_EXP: usize = 32;
const NFF_SHEXP: usize = 32;
const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const VOCAB: usize = 64;
const WINDOW: usize = 4;
const ROPE_THETA: f32 = 100_000.0;
const ROPE_THETA_SWA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-5;
const WEIGHTS_SCALE: f32 = 0.75;

// Small clamp bounds + larger FFN gains so both gate and up clamping (including post-SiLU vs
// pre-SiLU differences) actively contribute to the logits.
const CLAMP_EXP: f32 = 1.4;
const CLAMP_SHEXP: f32 = 1.2;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
const ORACLE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_step35_short_llama_cpp.txt",
    "tests/fixtures/synthetic_step35_llama_cpp.txt",
];
const ORACLE_MAX_ABS: f32 = 1e-4;
#[cfg(not(target_os = "macos"))]
const VULKAN_MAX_ABS: f32 = 2e-2;
// `step35_model` sets `Fill::Rand(1.1)` FFN gains so the clamps bite hard; on `Q8_0` prefill that
// makes int8 activation quantization (`mmv_mrow`) differ by ~7.6e-2 from f32 CPU reference
// (while f32-activation Vulkan on the same `Q8_0` weights matches within `7.4e-4`).
#[cfg(not(target_os = "macos"))]
const VULKAN_Q8_PREFILL_MAX_ABS: f32 = 0.1;
const MOVE_MIN_ABS: f32 = 5e-2;
const ORACLE_KV: &str = "f32";

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn step35_model(with_qk_norm: bool) -> SyntheticModel {
    // Trunk: layer 0 = dense + SWA, layer 1 = MoE + full, layer 2 = MoE + SWA, layer 3 = MoE + full.
    // Trailing NextN block at index 4 (skipped by trunk forward).
    let swa_pat = vec![true, false, true, false, false];
    let head_counts: Vec<u32> = swa_pat
        .iter()
        .map(|&s| {
            if s {
                N_HEAD_SWA as u32
            } else {
                N_HEAD_FULL as u32
            }
        })
        .collect();
    let kv_counts = vec![N_KV as u32; N_LAYER_ALL];
    let clamp_exp = vec![0.0f32, CLAMP_EXP, CLAMP_EXP, CLAMP_EXP, 0.0];
    let clamp_shexp = vec![CLAMP_SHEXP, CLAMP_SHEXP, CLAMP_SHEXP, CLAMP_SHEXP, 0.0];

    let k = |key: &str| format!("step35.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("step35".to_string()),
        ),
        u("block_count", N_LAYER_ALL),
        u("nextn_predict_layers", N_NEXTN),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        (k("attention.head_count"), Meta::U32Arr(head_counts)),
        (k("attention.head_count_kv"), Meta::U32Arr(kv_counts)),
        u("attention.key_length", HD),
        u("attention.value_length", HD),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("attention.sliding_window", WINDOW),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(swa_pat.clone()),
        ),
        u("rope.dimension_count", RAW_ROPE_DIM),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (k("rope.freq_base_swa"), Meta::F32(ROPE_THETA_SWA)),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_feed_forward_length", NFF_SHEXP),
        (k("expert_weights_norm"), Meta::Bool(true)),
        (k("expert_weights_scale"), Meta::F32(WEIGHTS_SCALE)),
        (k("swiglu_clamp_exp"), Meta::F32Arr(clamp_exp)),
        (k("swiglu_clamp_shexp"), Meta::F32Arr(clamp_shexp)),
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
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.8)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
    ];

    for (l, &is_swa) in swa_pat.iter().enumerate() {
        let nh = if is_swa { N_HEAD_SWA } else { N_HEAD_FULL };
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t(
            "attn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l)),
        );
        t("attn_q.weight", vec![NE, nh * HD], Fill::Rand(0.5));
        t("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.5));
        t("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.5));
        t("attn_output.weight", vec![nh * HD, NE], Fill::Rand(0.35));
        if with_qk_norm {
            t(
                "attn_q_norm.weight",
                vec![HD],
                Fill::Exact(varied_gain(HD, l + 1)),
            );
            t(
                "attn_k_norm.weight",
                vec![HD],
                Fill::Exact(varied_gain(HD, l + 5)),
            );
        }
        // Non-zero head-wise gate weights so sigmoid(g_proj(x)) materially shapes attention.
        t("attn_gate.weight", vec![NE, nh], Fill::Rand(0.9));
        t(
            "ffn_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, l + 3)),
        );

        if l == 0 {
            t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(1.1));
            t("ffn_up.weight", vec![NE, NFF], Fill::Rand(1.1));
            t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.35));
        } else {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.7));
            t(
                "ffn_gate_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                Fill::Rand(1.1),
            );
            t(
                "ffn_up_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                Fill::Rand(1.1),
            );
            t(
                "ffn_down_exps.weight",
                vec![NFF_EXP, NE, N_EXPERT],
                Fill::Rand(0.35),
            );
            t(
                "exp_probs_b.bias",
                vec![N_EXPERT],
                Fill::Exact(
                    (0..N_EXPERT)
                        .map(|e| ((e + l) as f32 - 2.5) * 0.6)
                        .collect(),
                ),
            );
            t(
                "ffn_gate_shexp.weight",
                vec![NE, NFF_SHEXP],
                Fill::Rand(1.1),
            );
            t("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(1.1));
            t(
                "ffn_down_shexp.weight",
                vec![NFF_SHEXP, NE],
                Fill::Rand(0.35),
            );
        }

        if l >= N_LAYER_TRUNK {
            t("nextn.eh_proj.weight", vec![2 * NE, NE], Fill::Rand(0.2));
            t("nextn.enorm.weight", vec![NE], Fill::Gain);
            t("nextn.hnorm.weight", vec![NE], Fill::Gain);
        }
    }

    SyntheticModel { meta, tensors }
}

fn step35_q8_model() -> SyntheticModel {
    let mut model = step35_model(true);
    for t in &mut model.tensors {
        if t.name.starts_with("blk.")
            && (t.name.contains("attn_") || t.name.contains("ffn_"))
            && !t.name.contains("_norm")
            && t.name.ends_with(".weight")
        {
            t.fill = Fill::Quant(DType::Q8_0);
        }
    }
    model
}

fn kv_config(kv: &str) -> infr_llama::EngineConfig {
    let mut cfg = infr_testkit::env_device_config();
    cfg.prof.ops = infr_testkit::env_config().prof.ops;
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

#[test]
fn synthetic_step35_cpu_logits_match_llama_cpp_at_short_and_windowed_prompts() {
    let model = step35_model(true);
    let tmp = TempGguf::write("step35-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic model load");

    for (prompt, fixture_rel) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let got = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
        let (fixture_tokens, want) = llama_fixture::read_oracle_fixture(fixture_rel);
        assert_eq!(fixture_tokens, prompt, "fixture token mismatch");
        assert_eq!(want.len(), VOCAB, "fixture logit length mismatch");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic step35 at {} tokens vs llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "CPU logits at {} tokens miss llama.cpp by {err} (bound {ORACLE_MAX_ABS})",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_step35_ablations_move_logits() {
    let base = step35_model(true);
    let want = cpu_logits("step35-base", &base, LONG_PROMPT);

    // 1. Head-wise attention gate ablation (zeroing attn_gate.weight forces sigmoid(0) = 0.5).
    let mut no_gate = step35_model(true);
    no_gate
        .tensors
        .retain(|t| !t.name.ends_with("attn_gate.weight"));
    let moved = max_abs_diff(&want, &cpu_logits("step35-no-gate", &no_gate, LONG_PROMPT));
    println!("synthetic step35 without attn_gate: max|Δ| {moved:e}");
    assert!(moved > MOVE_MIN_ABS, "attn_gate moved logits by {moved}");

    // 2. SwiGLU clamp ablation (disabling swiglu_clamp_exp and swiglu_clamp_shexp).
    let mut no_clamp = step35_model(true);
    for (k, v) in &mut no_clamp.meta {
        if k == "step35.swiglu_clamp_exp" || k == "step35.swiglu_clamp_shexp" {
            *v = Meta::F32Arr(vec![0.0; N_LAYER_ALL]);
        }
    }
    let moved = max_abs_diff(
        &want,
        &cpu_logits("step35-no-clamp", &no_clamp, LONG_PROMPT),
    );
    println!("synthetic step35 without swiglu clamps: max|Δ| {moved:e}");
    assert!(
        moved > MOVE_MIN_ABS,
        "swiglu clamps moved logits by {moved}"
    );

    // 3. Shared expert ablation (zeroing ffn_down_shexp.weight).
    let mut zero_shexp = step35_model(true);
    for t in zero_shexp
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("ffn_down_shexp.weight"))
    {
        t.fill = Fill::Exact(vec![0.0; t.numel()]);
    }
    let moved = max_abs_diff(
        &want,
        &cpu_logits("step35-zero-shexp", &zero_shexp, LONG_PROMPT),
    );
    println!("synthetic step35 zeroed shared expert: max|Δ| {moved:e}");
    assert!(
        moved > MOVE_MIN_ABS,
        "shared expert moved logits by {moved}"
    );

    // 4. Router selection bias ablation (zeroing exp_probs_b.bias).
    let mut zero_epb = step35_model(true);
    for t in zero_epb
        .tensors
        .iter_mut()
        .filter(|t| t.name.ends_with("exp_probs_b.bias"))
    {
        t.fill = Fill::Exact(vec![0.0; t.numel()]);
    }
    let moved = max_abs_diff(
        &want,
        &cpu_logits("step35-zero-epb", &zero_epb, LONG_PROMPT),
    );
    println!("synthetic step35 zeroed exp_probs_b: max|Δ| {moved:e}");
    assert!(moved > MOVE_MIN_ABS, "exp_probs_b moved logits by {moved}");
}

#[test]
fn synthetic_step35_cpu_rows_give_the_same_bits_in_any_chunks() {
    let tmp = TempGguf::write("step35-rows", &step35_q8_model());
    let load = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic step35",
        &load,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[test]
fn synthetic_step35_without_qk_norm_loads_and_runs_cpu() {
    let model = step35_model(false);
    let tmp = TempGguf::write("step35-no-qknorm", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("step35 without Q/K norm loads");
    let logits = loaded.prefill_logits_cpu(LONG_PROMPT).expect("cpu prefill");
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_step35_without_qk_norm_vulkan_matches_cpu() {
    let model = step35_model(false);
    let tmp = TempGguf::write("step35-no-qknorm-vk", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("step35 without Q/K norm loads");
    let want = loaded.prefill_logits_cpu(LONG_PROMPT).expect("cpu prefill");
    let got = loaded
        .prefill_logits_vulkan(LONG_PROMPT)
        .expect("step35 without Q/K norm runs on Vulkan");
    let err = max_abs_diff(&want, &got);
    println!("synthetic step35 without Q/K norm vulkan-vs-cpu max |logit diff| {err:e}");
    assert!(
        err < VULKAN_MAX_ABS,
        "Vulkan misses the CPU by {err} without Q/K norm"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_step35_vulkan_matches_cpu() {
    for (label, model) in [("f32", step35_model(true)), ("Q8_0", step35_q8_model())] {
        let tmp = TempGguf::write(&format!("step35-vk-{label}"), &model);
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
            let limit = if label == "Q8_0" && prompt.len() > 1 {
                VULKAN_Q8_PREFILL_MAX_ABS
            } else {
                VULKAN_MAX_ABS
            };
            println!(
                "synthetic step35, {label}, at {} tokens, vulkan-vs-cpu max |logit diff| {err:e}",
                prompt.len()
            );
            assert!(
                err < limit,
                "Vulkan misses the CPU by {err} with {label} (limit {limit})"
            );
        }
        if label == "Q8_0" {
            let mut f32_act_cfg = kv_config("f16");
            f32_act_cfg.kernels.cpu.reference = true;
            f32_act_cfg
                .kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "mmv_mrow.enabled".into(),
                    value: "false".into(),
                    level: infr_core::config::TuneLevel::Cli,
                });
            let loaded_f32_act = infr_llama::SeamModel::load_with(
                tmp.path(),
                None,
                std::sync::Arc::new(f32_act_cfg),
            )
            .expect("synthetic model load");
            let want = loaded_f32_act
                .prefill_logits_cpu(LONG_PROMPT)
                .expect("cpu prefill");
            let got = loaded_f32_act
                .prefill_logits_vulkan(LONG_PROMPT)
                .expect("vulkan prefill (f32 activations)");
            let err = max_abs_diff(&want, &got);
            println!(
                "synthetic step35, Q8_0 (f32 act), at {} tokens, vulkan-vs-cpu max |logit diff| {err:e}",
                LONG_PROMPT.len()
            );
            assert!(
                err < VULKAN_MAX_ABS,
                "Vulkan Q8_0 (f32 activations) misses CPU by {err}"
            );
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_step35_vulkan_decode_replays_bit_identical() {
    let tmp = TempGguf::write("step35-vk-replay", &step35_q8_model());
    let run_decode = |static_decode: bool| {
        let mut cfg = kv_config("f16");
        cfg.kernels.vulkan.replay = !static_decode;
        let loaded = infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("synthetic model load");
        let mut sess = loaded.vulkan_session(64).expect("vulkan session");
        let ids = loaded
            .generate_vulkan_session_ids(&mut sess, LONG_PROMPT, 6, |_| {})
            .expect("vulkan decode");
        let rec = sess.decode_recordings();
        let stat = sess.static_executes();
        (ids, rec, stat)
    };
    let (replayed_ids, rec_replay, _) = run_decode(false);
    let (static_ids, rec_static, stat_static) = run_decode(true);
    assert_eq!(
        rec_replay, 1,
        "step35 decode must record once and replay (got {rec_replay} recordings)"
    );
    assert_eq!(rec_static, 0, "static_decode must not record replay");
    assert!(stat_static >= 6, "static_decode must execute per token");
    assert_eq!(
        replayed_ids, static_ids,
        "step35 decode replay diverged from static decode"
    );
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_step35_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = step35_model(true);
    let tmp = TempGguf::write("step35-oracle-regen", &model);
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
        let ours = cpu_logits("step35-regen-cpu", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic step35 of synthetic_step35.rs at the last\n\
             # position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_step35 -- --ignored \\\n\
             #   synthetic_step35_regenerate_llama_cpp_fixtures\n\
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
