//! Synthetic-GGUF harness for `hy_v4` (Tencent Hy4): independent Hyper-Connections (iHC),
//! absorbed gated MLA with `attn_sinks` and `attn_gate`, NORM RoPE, optional DSA lightning
//! indexer (`full` + `shared` layers with LayerNorm `k_norm`), leading dense SiLU blocks, and
//! routed MoE (`swiglu_clamp_exp`, `exp_probs_b.bias`, `expert_weights_norm`/`scale`) summed
//! with an ungated shared SwiGLU expert.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_hy_v4
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_hy_v4 -- --ignored \
//!     synthetic_hy_v4_regenerate_llama_cpp_fixtures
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

const N_LAYER: usize = 3;
const DENSE_LEAD: usize = 1;
const NE: usize = 64;
const N_HEAD: usize = 4;
const Q_LORA_RANK: usize = 24;
const KV_LORA_RANK: usize = 16;
const QK_ROPE_DIM: usize = 8;
const KEY_LENGTH_MLA: usize = 20;
const QK_NOPE_DIM: usize = KEY_LENGTH_MLA - QK_ROPE_DIM;
const VALUE_LENGTH_MLA: usize = 14;
const NFF: usize = 96;
const NFF_EXP: usize = 32;
const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_SHARED: usize = 2;
const NFF_SHEXP: usize = NFF_EXP * N_SHARED;
const HC_MULT: usize = 3;
const HC_EPS: f32 = 0.05;
const HC_MAGNITUDE: f32 = 1.75;
const IX_N_HEAD: usize = 2;
const IX_KEY_LEN: usize = 12;
const IX_TOP_K: usize = 3;
const SWIGLU_CLAMP: f32 = 0.5;
const VOCAB: usize = 64;
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const ORACLE_MAX_ABS: f32 = 1e-4;
const ORACLE_KV: &str = "f32";

const DSA_FIXTURES: [(&[u32], &str); 2] = [
    (
        SHORT_PROMPT,
        "tests/fixtures/synthetic_hy_v4_short_llama_cpp.txt",
    ),
    (LONG_PROMPT, "tests/fixtures/synthetic_hy_v4_llama_cpp.txt"),
];
const NODSA_FIXTURE: &str = "tests/fixtures/synthetic_hy_v4_nodsa_llama_cpp.txt";

fn varied_vec(n: usize, phase: usize, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| amp * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    varied_vec(n, phase, 0.25)
        .into_iter()
        .map(|v| 0.75 + v)
        .collect()
}

fn hy_v4_model(with_dsa: bool) -> SyntheticModel {
    let k = |key: &str| format!("hy_v4.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("hy_v4".to_string()),
        ),
        u("block_count", N_LAYER),
        u("context_length", 128),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("leading_dense_block_count", DENSE_LEAD),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", 1),
        u("attention.key_length", KV_LORA_RANK + QK_ROPE_DIM),
        u("attention.value_length", KV_LORA_RANK),
        u("attention.q_lora_rank", Q_LORA_RANK),
        u("attention.kv_lora_rank", KV_LORA_RANK),
        u("attention.key_length_mla", KEY_LENGTH_MLA),
        u("attention.value_length_mla", VALUE_LENGTH_MLA),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        u("rope.dimension_count", QK_ROPE_DIM),
        (k("rope.freq_base"), Meta::F32(ROPE_THETA)),
        u("expert_count", N_EXPERT),
        u("expert_used_count", N_USED),
        u("expert_feed_forward_length", NFF_EXP),
        u("expert_shared_count", N_SHARED),
        (k("expert_weights_norm"), Meta::Bool(true)),
        (k("expert_weights_scale"), Meta::F32(1.25)),
        u("expert_gating_func", 2),
        (k("swiglu_clamp_exp"), Meta::F32(SWIGLU_CLAMP)),
        u("hyper_connection.count", HC_MULT),
        (k("hyper_connection.epsilon"), Meta::F32(HC_EPS)),
        (k("hyper_connection.magnitude"), Meta::F32(HC_MAGNITUDE)),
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
    let indexer_full = if with_dsa {
        meta.push(u("attention.indexer.head_count", IX_N_HEAD));
        meta.push(u("attention.indexer.key_length", IX_KEY_LEN));
        meta.push(u("attention.indexer.top_k", IX_TOP_K));
        meta.push((k("attention.indexer.types"), Meta::U32Arr(vec![1, 0, 1])));
        [true, false, true]
    } else {
        [false, false, false]
    };

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
        TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.35)),
        TensorSpec::new(
            "output_hc_fn.weight",
            vec![HC_MULT * NE, HC_MULT],
            Fill::Rand(0.25),
        ),
        TensorSpec::new(
            "output_hc_base.weight",
            vec![HC_MULT],
            Fill::Exact(varied_vec(HC_MULT, 1, 0.3)),
        ),
        TensorSpec::new("output_hc_scale.weight", vec![1], Fill::Exact(vec![0.85])),
    ];
    for (l, &full_ix) in indexer_full.iter().enumerate() {
        let mut t = |name: &str, shape: Vec<usize>, fill: Fill| {
            tensors.push(TensorSpec::new(format!("blk.{l}.{name}"), shape, fill));
        };
        t("attn_norm.weight", vec![NE], Fill::Gain);
        t(
            "attn_sinks.weight",
            vec![N_HEAD],
            Fill::Exact(varied_vec(N_HEAD, l + 3, 0.6)),
        );
        t("attn_q_a.weight", vec![NE, Q_LORA_RANK], Fill::Rand(0.35));
        t(
            "attn_q_a_norm.weight",
            vec![Q_LORA_RANK],
            Fill::Exact(varied_gain(Q_LORA_RANK, l * 2 + 1)),
        );
        t(
            "attn_q_b.weight",
            vec![Q_LORA_RANK, N_HEAD * KEY_LENGTH_MLA],
            Fill::Rand(0.35),
        );
        t(
            "attn_kv_a_mqa.weight",
            vec![NE, KV_LORA_RANK + QK_ROPE_DIM],
            Fill::Rand(0.35),
        );
        t(
            "attn_kv_a_norm.weight",
            vec![KV_LORA_RANK],
            Fill::Exact(varied_gain(KV_LORA_RANK, l * 2 + 3)),
        );
        t(
            "attn_k_b.weight",
            vec![QK_NOPE_DIM, KV_LORA_RANK, N_HEAD],
            Fill::Rand(0.3),
        );
        t(
            "attn_v_b.weight",
            vec![KV_LORA_RANK, VALUE_LENGTH_MLA, N_HEAD],
            Fill::Rand(0.3),
        );
        t(
            "attn_output.weight",
            vec![N_HEAD * VALUE_LENGTH_MLA, NE],
            Fill::Rand(0.3),
        );
        t(
            "attn_gate.weight",
            vec![NE, N_HEAD * VALUE_LENGTH_MLA],
            Fill::Rand(0.45),
        );

        if full_ix {
            t(
                "indexer.attn_q_b.weight",
                vec![Q_LORA_RANK, IX_N_HEAD * IX_KEY_LEN],
                Fill::Rand(0.35),
            );
            t(
                "indexer.attn_k.weight",
                vec![NE, IX_KEY_LEN],
                Fill::Rand(0.35),
            );
            t(
                "indexer.k_norm.weight",
                vec![IX_KEY_LEN],
                Fill::Exact(varied_gain(IX_KEY_LEN, l * 3 + 2)),
            );
            t(
                "indexer.k_norm.bias",
                vec![IX_KEY_LEN],
                Fill::Exact(varied_vec(IX_KEY_LEN, l * 5 + 1, 0.2)),
            );
            t("indexer.proj.weight", vec![NE, IX_N_HEAD], Fill::Rand(0.4));
        }

        t(
            "hc_attn_fn.weight",
            vec![HC_MULT * NE, 2 * HC_MULT],
            Fill::Rand(0.25),
        );
        t(
            "hc_attn_base.weight",
            vec![2 * HC_MULT],
            Fill::Exact(varied_vec(2 * HC_MULT, l + 1, 0.3)),
        );
        t("hc_attn_scale.weight", vec![2], Fill::Exact(vec![0.7, 1.3]));
        t(
            "hc_ffn_fn.weight",
            vec![HC_MULT * NE, 2 * HC_MULT],
            Fill::Rand(0.25),
        );
        t(
            "hc_ffn_base.weight",
            vec![2 * HC_MULT],
            Fill::Exact(varied_vec(2 * HC_MULT, l + 4, 0.3)),
        );
        t("hc_ffn_scale.weight", vec![2], Fill::Exact(vec![1.1, 0.8]));

        t("ffn_norm.weight", vec![NE], Fill::Gain);
        if l < DENSE_LEAD {
            t("ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.4));
            t("ffn_up.weight", vec![NE, NFF], Fill::Rand(0.4));
            t("ffn_down.weight", vec![NFF, NE], Fill::Rand(0.25));
        } else {
            t("ffn_gate_inp.weight", vec![NE, N_EXPERT], Fill::Rand(0.6));
            t(
                "exp_probs_b.bias",
                vec![N_EXPERT],
                Fill::Exact(varied_vec(N_EXPERT, l * 3 + 2, 0.35)),
            );
            t(
                "ffn_gate_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                Fill::Rand(0.55),
            );
            t(
                "ffn_up_exps.weight",
                vec![NE, NFF_EXP, N_EXPERT],
                Fill::Rand(0.55),
            );
            t(
                "ffn_down_exps.weight",
                vec![NFF_EXP, NE, N_EXPERT],
                Fill::Rand(0.25),
            );
            t(
                "ffn_gate_shexp.weight",
                vec![NE, NFF_SHEXP],
                Fill::Rand(0.25),
            );
            t("ffn_up_shexp.weight", vec![NE, NFF_SHEXP], Fill::Rand(0.25));
            t(
                "ffn_down_shexp.weight",
                vec![NFF_SHEXP, NE],
                Fill::Rand(0.2),
            );
        }
    }
    SyntheticModel { meta, tensors }
}

fn hy_v4_q8_model() -> SyntheticModel {
    let mut model = hy_v4_model(true);
    for t in &mut model.tensors {
        if t.name.ends_with("_exps.weight") {
            t.fill = Fill::Quant(DType::Q8_0);
        }
    }
    model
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
        .expect("synthetic model load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

#[test]
fn synthetic_hy_v4_cpu_matches_llama_cpp_dsa_and_nodsa() {
    let dsa_model = hy_v4_model(true);
    let dsa_tmp = TempGguf::write("hyv4-dsa-parity", &dsa_model);
    let dsa_loaded = load(&dsa_tmp, ORACLE_KV).expect("hy_v4 DSA model load");
    for (prompt, fixture) in DSA_FIXTURES {
        let (want_tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(want_tokens, prompt);
        let got = dsa_loaded
            .prefill_logits_cpu(prompt)
            .expect("cpu DSA prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic hy_v4 DSA, prompt len {}, max |logit diff| vs llama.cpp: {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "hy_v4 DSA diverges from llama.cpp at {} tokens: {err:e}",
            prompt.len()
        );
    }

    let nodsa_model = hy_v4_model(false);
    let (want_tokens, want) = llama_fixture::read_oracle_fixture(NODSA_FIXTURE);
    assert_eq!(want_tokens, LONG_PROMPT);
    let got = cpu_logits("hyv4-nodsa-parity", &nodsa_model, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!(
        "synthetic hy_v4 no-DSA, prompt len {}, max |logit diff| vs llama.cpp: {err:e}",
        LONG_PROMPT.len()
    );
    assert!(
        err < ORACLE_MAX_ABS,
        "hy_v4 no-DSA diverges from llama.cpp: {err:e}"
    );
}

#[test]
fn synthetic_hy_v4_planted_ablations_move_logits() {
    let base = hy_v4_model(true);
    let want = cpu_logits("hyv4-ablate-base", &base, LONG_PROMPT);

    let mut no_ihc = hy_v4_model(true);
    for t in &mut no_ihc.tensors {
        if t.name == "output_hc_scale.weight" {
            t.fill = Fill::Exact(vec![0.0]);
        }
    }
    let diff = max_abs_diff(&want, &cpu_logits("hyv4-ablate-ihc", &no_ihc, LONG_PROMPT));
    println!("synthetic hy_v4 ablation iHC: max|Δ| {diff:e}");
    assert!(diff > 1e-2, "iHC moved logits by only {diff:e}");

    let mut flat_gate = hy_v4_model(true);
    for t in &mut flat_gate.tensors {
        if t.name.ends_with("attn_gate.weight") {
            t.fill = Fill::Exact(vec![0.0; t.numel()]);
        }
    }
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4-ablate-gate", &flat_gate, LONG_PROMPT),
    );
    println!("synthetic hy_v4 ablation attn_gate: max|Δ| {diff:e}");
    assert!(diff > 1e-2, "attn_gate moved logits by only {diff:e}");

    let mut strong_sinks = hy_v4_model(true);
    for t in &mut strong_sinks.tensors {
        if t.name.ends_with("attn_sinks.weight") {
            t.fill = Fill::Exact(vec![5.0; N_HEAD]);
        }
    }
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4-ablate-sinks", &strong_sinks, LONG_PROMPT),
    );
    println!("synthetic hy_v4 ablation attn_sinks: max|Δ| {diff:e}");
    assert!(diff > 1e-2, "attn_sinks moved logits by only {diff:e}");

    let no_dsa = hy_v4_model(false);
    let diff = max_abs_diff(&want, &cpu_logits("hyv4-ablate-dsa", &no_dsa, LONG_PROMPT));
    println!("synthetic hy_v4 ablation DSA indexer: max|Δ| {diff:e}");
    assert!(diff > 1e-2, "DSA indexer moved logits by only {diff:e}");

    let mut no_clamp = hy_v4_model(true);
    for (k, v) in &mut no_clamp.meta {
        if k == "hy_v4.swiglu_clamp_exp" {
            *v = Meta::F32(0.0);
        }
    }
    let diff = max_abs_diff(
        &want,
        &cpu_logits("hyv4-ablate-clamp", &no_clamp, LONG_PROMPT),
    );
    println!("synthetic hy_v4 ablation swiglu_clamp_exp: max|Δ| {diff:e}");
    assert!(
        diff > 1e-3,
        "swiglu_clamp_exp moved logits by only {diff:e}"
    );
}

#[test]
fn synthetic_hy_v4_cpu_rows_give_the_same_bits_in_any_chunks() {
    let mut model = hy_v4_q8_model();
    for (k, v) in &mut model.meta {
        if k == "tokenizer.ggml.eos_token_id" {
            *v = Meta::U32(VOCAB as u32);
        }
    }
    let tmp = TempGguf::write("hyv4-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic model load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic hy_v4",
        &load_fn,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[5, 3, 2, 1],
    );
}

#[test]
fn synthetic_hy_v4_refuses_metal_and_ep_backends() {
    let model = hy_v4_model(true);
    let tmp = TempGguf::write("hyv4-refuse", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("cpu load");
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
        .expect_err("Metal must refuse hy_v4")
        .to_string();
    assert!(
        metal_err.contains("not yet implemented") || metal_err.contains("macOS only"),
        "{metal_err}"
    );
    let ep_err = loaded
        .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
        .expect_err("EP must refuse hy_v4")
        .to_string();
    assert!(
        ep_err.contains("hy_v4") && ep_err.contains("not yet implemented"),
        "{ep_err}"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_hy_v4_vulkan_matches_cpu() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }
    let decode_tokens: [u32; 4] = [9, 17, 25, 33];
    for (tag, model, bound, is_quant) in [
        ("hyv4-dsa-f32-vk", hy_v4_model(true), 2.0e-3f32, false),
        ("hyv4-nodsa-f32-vk", hy_v4_model(false), 2.0e-3f32, false),
        ("hyv4-dsa-q8-vk", hy_v4_q8_model(), 5.0e-3f32, true),
    ] {
        let tmp = TempGguf::write(tag, &model);
        let loaded = load(&tmp, "f16").expect("hy_v4 Vulkan load");
        if !is_quant {
            for prompt in [SHORT_PROMPT, LONG_PROMPT] {
                let want = loaded.prefill_logits_cpu(prompt).expect("cpu prefill");
                let got = loaded
                    .prefill_logits_vulkan(prompt)
                    .expect("vulkan prefill");
                let err = max_abs_diff(&want, &got);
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
        let vk_f = loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Vulkan,
                |c| {
                    c.prof.ops = prof_ops;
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
            "{tag} prefill+{}-decode: max |logit diff| {err:e} (max |logit| {mag:e}, rel {rel:e})",
            decode_tokens.len()
        );
        if is_quant {
            assert!(
                rel < bound,
                "{tag} prefill+{}-decode rel diff on Vulkan: {rel:e} (bound {bound:e})",
                decode_tokens.len()
            );
        } else {
            assert!(
                err < bound,
                "{tag} prefill+{}-decode diverges on Vulkan: {err:e} (bound {bound:e})",
                decode_tokens.len()
            );
        }
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_hy_v4_regenerate_llama_cpp_fixtures() {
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
    let mut cases: Vec<(&str, SyntheticModel, &[u32], &str)> =
        vec![("no-DSA", hy_v4_model(false), LONG_PROMPT, NODSA_FIXTURE)];
    for &(prompt, fixture) in &DSA_FIXTURES {
        cases.push(("DSA", hy_v4_model(true), prompt, fixture));
    }

    for (tag, model, prompt, fixture) in cases {
        let tmp = TempGguf::write(&format!("hyv4-oracle-regen-{tag}"), &model);
        let text: String = prompt.iter().map(|&i| token_text(i)).collect();
        let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &text, &args);
        assert_eq!(tokens, prompt, "llama.cpp read the prompt as other ids");
        assert_eq!(logits.len(), VOCAB);
        let ours = cpu_logits(&format!("hyv4-regen-cpu-{tag}"), &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic hy_v4 ({tag}) of synthetic_hy_v4.rs at the\n\
             # last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_hy_v4 -- --ignored \\\n\
             #   synthetic_hy_v4_regenerate_llama_cpp_fixtures\n\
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

/// Dense `hy_v4` MLA fixture (all layers dense, no MoE experts) with optional DSA indexer.
fn hy_v4_dense_model(with_dsa: bool) -> SyntheticModel {
    let mut m = hy_v4_model(with_dsa);
    for (k, v) in &mut m.meta {
        if k == "hy_v4.leading_dense_block_count" {
            *v = Meta::U32(N_LAYER as u32);
        } else if k == "hy_v4.expert_shared_count" {
            *v = Meta::U32(0);
        }
    }
    m.meta.retain(|(k, _)| {
        ![
            "hy_v4.expert_count",
            "hy_v4.expert_used_count",
            "hy_v4.expert_feed_forward_length",
            "hy_v4.expert_weights_norm",
            "hy_v4.expert_weights_scale",
            "hy_v4.expert_gating_func",
            "hy_v4.swiglu_clamp_exp",
        ]
        .contains(&k.as_str())
    });
    m.tensors.retain(|t| {
        ![".ffn_gate_inp.", ".exp_probs_b.", "_exps.", "_shexp."]
            .iter()
            .any(|pat| t.name.contains(pat))
    });
    for l in DENSE_LEAD..N_LAYER {
        for (role, shape, fill) in [
            ("ffn_gate", vec![NE, NFF], Fill::Rand(0.4)),
            ("ffn_up", vec![NE, NFF], Fill::Rand(0.4)),
            ("ffn_down", vec![NFF, NE], Fill::Rand(0.25)),
        ] {
            m.tensors.push(TensorSpec::new(
                format!("blk.{l}.{role}.weight"),
                shape,
                fill,
            ));
        }
    }
    m
}

#[test]
fn synthetic_hy_v4_dense_mla_runs_cpu() {
    for with_dsa in [false, true] {
        let model = hy_v4_dense_model(with_dsa);
        let tmp = TempGguf::write(&format!("hyv4-dense-mla-cpu-{with_dsa}"), &model);
        let loaded = load(&tmp, ORACLE_KV).expect("dense MLA load");
        assert!(loaded.config().moe.is_none());
        let logits = loaded
            .prefill_logits_cpu(LONG_PROMPT)
            .expect("dense MLA cpu prefill");
        assert_eq!(logits.len(), VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}

/// Dense MLA (`attn_q_a`, `attn_q_b`, `attn_kv_a_mqa`, `attn_output`, `attn_gate`, plus DSA
/// indexer `indexer.{attn_k,attn_q_b,proj}`) streams under a tight `paging.cache` budget while
/// keeping `attn_k_b`/`attn_v_b` resident, and matches the all-resident Vulkan run.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn synthetic_hy_v4_dense_mla_vulkan_streams_under_tight_budget_and_matches_resident() {
    use infr_core::Backend;
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let combined_gu = vk.capabilities().combined_gu;
    let gate_up_groups = if combined_gu { 1 } else { 2 };
    for with_dsa in [false, true] {
        let model = hy_v4_dense_model(with_dsa);
        let tmp = TempGguf::write(&format!("hyv4-dense-mla-vk-{with_dsa}"), &model);
        let expected_groups = N_LAYER * (5 + gate_up_groups + 1) + if with_dsa { 2 * 3 } else { 0 };
        let load_with_cfg = |stream: bool| {
            let mut ec = kv_config("f16");
            if stream {
                ec.kernels
                    .vulkan
                    .tune
                    .pin("memory.placement", "device_local");
                ec.paging.cache = Some(infr_core::SizeSpec::Bytes(64 * 1024));
                ec.paging.dram = Some(infr_core::SizeSpec::Bytes(0));
            }
            infr_llama::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ec))
                .expect("dense MLA load")
        };
        let resident = load_with_cfg(false);
        let streamed = load_with_cfg(true);
        let want = resident
            .prefill_logits_vulkan(LONG_PROMPT)
            .expect("resident dense MLA vulkan prefill");
        let got = streamed
            .prefill_logits_vulkan(LONG_PROMPT)
            .expect("streamed dense MLA vulkan prefill");
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "with_dsa={with_dsa}: streamed prefill logits diverged from resident"
        );

        let mut res_sess = resident.vulkan_session(128).expect("resident session");
        let mut res_ids = Vec::new();
        resident
            .generate_vulkan_session_ids(&mut res_sess, LONG_PROMPT, 6, |id| res_ids.push(id))
            .expect("resident dense MLA vulkan gen");

        let mut st_sess = streamed.vulkan_session(128).expect("streamed session");
        let mut st_ids = Vec::new();
        streamed
            .generate_vulkan_session_ids(&mut st_sess, LONG_PROMPT, 6, |id| st_ids.push(id))
            .expect("streamed dense MLA vulkan gen");
        let totals = st_sess
            .dense_pager_totals()
            .expect("dense MLA streamed session must report dense pager totals");
        assert_eq!(totals.groups, expected_groups, "with_dsa={with_dsa}");
        assert!(
            totals.vram.evictions > 0,
            "with_dsa={with_dsa}: tight budget must evict ({totals:?})"
        );
        assert_eq!(st_ids, res_ids, "with_dsa={with_dsa}");
    }
}
