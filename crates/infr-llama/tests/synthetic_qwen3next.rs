//! Synthetic-GGUF harness for `qwen3next` (`Qwen3-Next-80B-A3B`): 3:1 grouped-head
//! gated-DeltaNet linear attention (`ssm_ba`, `attn_qkv`+`attn_gate` and legacy `ssm_in`) and
//! Q-gated full attention with partial NEOX RoPE, `post_attention_norm`, routed softmax MoE
//! (split or fused `ffn_gate_up_exps`) + sigmoid-gated shared expert, optional `output.weight`
//! fallback, and inline NextN/MTP block skipping.
//!
//! ```text
//! cargo test -p infr-llama --test synthetic_qwen3next --locked
//! INFR_LLAMA_DEBUG=<llama-debug> [INFR_LLAMA_FIXTURE_OUT=<dir>] \
//!   cargo test -p infr-llama --test synthetic_qwen3next -- --ignored \
//!     synthetic_qwen3next_regenerate_llama_cpp_fixtures
//! ```

#[path = "support/llama_fixture.rs"]
mod llama_fixture;
#[path = "support/row_identity.rs"]
mod row_identity;

use infr_core::WeightSource;
use infr_core::tensor::DType;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
use infr_testkit::llama_cpp::{llama_cpp_version, llama_debug_logits, write_or_compare_fixture};
use llama_fixture::{max_abs_diff, token_text};
use std::fmt::Write as _;

const ARCH: &str = "qwen3next";
const N_LAYER: usize = 4;
const INTERVAL: usize = 4;
const NE: usize = 64;
const VOCAB: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const ROPE_DIM: usize = 8;
const N_EXPERT: usize = 6;
const N_USED: usize = 2;
const N_FF_EXP: usize = 32;
const SHEXP_FF: usize = 48;
const D_CONV: usize = 4;
const D_STATE: usize = 8;
const N_GROUP: usize = 2;
const DT_RANK: usize = 4; // nv = 2 * nk so grouped vs tiled broadcast differs
const D_INNER: usize = D_STATE * DT_RANK; // 32
const ROPE_THETA: f32 = 1.0e7;
const RMS_EPS: f32 = 1.0e-6;

const SHORT_PROMPT: &[u32] = &[3];
const LONG_PROMPT: &[u32] = &[3, 11, 5, 40, 27, 8, 61];
const PROMPTS: [&[u32]; 2] = [SHORT_PROMPT, LONG_PROMPT];
const ORACLE_FIXTURES: [&str; 2] = [
    "tests/fixtures/synthetic_qwen3next_short_llama_cpp.txt",
    "tests/fixtures/synthetic_qwen3next_llama_cpp.txt",
];
const ORACLE_MAX_ABS: f32 = 1.0e-4;
const ORACLE_KV: &str = "f32";

fn mk(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn varied_gain(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.65 + 0.25 * (((i * 7 + phase) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn qwen3next_model(expert_dtype: DType, with_output: bool) -> SyntheticModel {
    qwen3next_model_with_ssm(D_STATE, DT_RANK, N_GROUP, expert_dtype, with_output)
}

fn qwen3next_model_with_ssm(
    d_state: usize,
    dt_rank: usize,
    n_group: usize,
    expert_dtype: DType,
    with_output: bool,
) -> SyntheticModel {
    let d_inner = d_state * dt_rank;
    let cc = d_inner + 2 * n_group * d_state;
    let fill_exps = || {
        if expert_dtype == DType::F32 {
            Fill::Rand(0.25)
        } else {
            Fill::Quant(expert_dtype)
        }
    };

    let meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(N_LAYER as u32)),
        (mk("context_length"), Meta::U32(256)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(RMS_EPS)),
        (mk("rope.dimension_count"), Meta::U32(ROPE_DIM as u32)),
        (mk("rope.freq_base"), Meta::F32(ROPE_THETA)),
        (mk("full_attention_interval"), Meta::U32(INTERVAL as u32)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("ssm.state_size"), Meta::U32(d_state as u32)),
        (mk("ssm.inner_size"), Meta::U32(d_inner as u32)),
        (mk("ssm.group_count"), Meta::U32(n_group as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(dt_rank as u32)),
        (mk("expert_count"), Meta::U32(N_EXPERT as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (
            mk("expert_feed_forward_length"),
            Meta::U32Arr(vec![N_FF_EXP as u32; N_LAYER]),
        ),
        (
            mk("expert_shared_feed_forward_length"),
            Meta::U32(SHEXP_FF as u32),
        ),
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
    ];

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.45)),
        TensorSpec::new(
            "output_norm.weight",
            vec![NE],
            Fill::Exact(varied_gain(NE, 17)),
        ),
    ];
    if with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![NE, VOCAB],
            Fill::Rand(0.35),
        ));
    }

    for l in 0..N_LAYER {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(
            p("attn_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 3 + 1)),
        ));
        tensors.push(TensorSpec::new(
            p("post_attention_norm.weight"),
            vec![NE],
            Fill::Exact(varied_gain(NE, l * 5 + 2)),
        ));

        if (l + 1).is_multiple_of(INTERVAL) {
            for (name, shape, fill) in [
                ("attn_q.weight", vec![NE, 2 * N_HEAD * HD], Fill::Rand(0.3)),
                ("attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                ("attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                (
                    "attn_output.weight",
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.25),
                ),
                (
                    "attn_q_norm.weight",
                    vec![HD],
                    Fill::Exact(varied_gain(HD, l * 7 + 3)),
                ),
                (
                    "attn_k_norm.weight",
                    vec![HD],
                    Fill::Exact(varied_gain(HD, l * 7 + 5)),
                ),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            let decays: Vec<f32> = (0..dt_rank).map(|h| -0.7 - 0.15 * (h as f32)).collect();
            for (name, shape, fill) in [
                ("attn_qkv.weight", vec![NE, cc], Fill::Rand(0.25)),
                ("attn_gate.weight", vec![NE, d_inner], Fill::Rand(0.3)),
                ("ssm_conv1d.weight", vec![D_CONV, cc], Fill::Rand(0.2)),
                ("ssm_dt.bias", vec![dt_rank], Fill::Rand(0.2)),
                ("ssm_a", vec![dt_rank], Fill::Exact(decays)),
                ("ssm_ba.weight", vec![NE, 2 * dt_rank], Fill::Rand(0.25)),
                (
                    "ssm_norm.weight",
                    vec![d_state],
                    Fill::Exact(varied_gain(d_state, l * 3 + 1)),
                ),
                ("ssm_out.weight", vec![d_inner, NE], Fill::Rand(0.25)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }

        tensors.push(TensorSpec::new(
            p("ffn_gate_inp.weight"),
            vec![NE, N_EXPERT],
            Fill::Rand(0.4),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_exps.weight"),
            vec![NE, N_FF_EXP, N_EXPERT],
            fill_exps(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up_exps.weight"),
            vec![NE, N_FF_EXP, N_EXPERT],
            fill_exps(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_exps.weight"),
            vec![N_FF_EXP, NE, N_EXPERT],
            fill_exps(),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_inp_shexp.weight"),
            vec![NE],
            Fill::Rand(0.4),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.25),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_shexp.weight"),
            vec![SHEXP_FF, NE],
            Fill::Rand(0.25),
        ));
    }

    SyntheticModel { meta, tensors }
}

/// Convert `attn_qkv` + `attn_gate` -> legacy `ssm_in` (grouped `[q_g | k_g | v_g | z_g]` per
/// k-head) and `ffn_gate_exps` + `ffn_up_exps` -> fused `ffn_gate_up_exps` with identical F32
/// weights.
fn legacy_and_fused_from(src: &SyntheticModel) -> SyntheticModel {
    let tmp = TempGguf::write("q3n-legacy-src", src);
    let g = infr_gguf::Gguf::open(tmp.path()).expect("open q3n src gguf");
    let f32_vec = |name: &str| -> Vec<f32> {
        let info = g
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let bytes = g.tensor_bytes_arc(name).expect("read bytes");
        infr_gguf::dequant::dequant_block(info.dtype, &bytes).expect("dequant")
    };
    let mut tensors = Vec::new();
    let r = DT_RANK / N_GROUP;
    let kd = D_STATE;
    let vd = D_STATE;
    for t in &src.tensors {
        if let Some(prefix) = t.name.strip_suffix("attn_qkv.weight") {
            let qkv = f32_vec(&t.name);
            let gate = f32_vec(&format!("{prefix}attn_gate.weight"));
            let key_dim = N_GROUP * kd;
            let mut ssm_in = Vec::with_capacity((2 * key_dim + 2 * D_INNER) * NE);
            for grp in 0..N_GROUP {
                let q_off = grp * kd * NE;
                let k_off = (key_dim + grp * kd) * NE;
                let v_off = (2 * key_dim + grp * r * vd) * NE;
                let z_off = (grp * r * vd) * NE;
                ssm_in.extend_from_slice(&qkv[q_off..q_off + kd * NE]);
                ssm_in.extend_from_slice(&qkv[k_off..k_off + kd * NE]);
                ssm_in.extend_from_slice(&qkv[v_off..v_off + r * vd * NE]);
                ssm_in.extend_from_slice(&gate[z_off..z_off + r * vd * NE]);
            }
            tensors.push(TensorSpec::new(
                format!("{prefix}ssm_in.weight"),
                vec![NE, 2 * key_dim + 2 * D_INNER],
                Fill::Exact(ssm_in),
            ));
        } else if t.name.ends_with("attn_gate.weight") {
            continue;
        } else if let Some(prefix) = t.name.strip_suffix("ffn_gate_exps.weight") {
            let gate = f32_vec(&t.name);
            let up = f32_vec(&format!("{prefix}ffn_up_exps.weight"));
            let half = N_FF_EXP * NE;
            let mut fused = Vec::with_capacity(2 * N_EXPERT * half);
            for e in 0..N_EXPERT {
                fused.extend_from_slice(&gate[e * half..(e + 1) * half]);
                fused.extend_from_slice(&up[e * half..(e + 1) * half]);
            }
            tensors.push(TensorSpec::new(
                format!("{prefix}ffn_gate_up_exps.weight"),
                vec![NE, 2 * N_FF_EXP, N_EXPERT],
                Fill::Exact(fused),
            ));
        } else if t.name.ends_with("ffn_up_exps.weight") {
            continue;
        } else {
            tensors.push(t.clone());
        }
    }
    SyntheticModel {
        meta: src.meta.clone(),
        tensors,
    }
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
        .expect("synthetic qwen3next load")
        .prefill_logits_cpu(prompt)
        .expect("cpu prefill")
}

#[test]
fn synthetic_qwen3next_cpu_matches_llama_cpp_across_prompt_lengths() {
    let model = qwen3next_model(DType::F32, true);
    let tmp = TempGguf::write("q3n-oracle", &model);
    let loaded = load(&tmp, ORACLE_KV).expect("synthetic qwen3next load");
    for (prompt, fixture) in PROMPTS.into_iter().zip(ORACLE_FIXTURES) {
        let (tokens, want) = llama_fixture::read_oracle_fixture(fixture);
        assert_eq!(tokens, prompt, "fixture prompt mismatch for {fixture}");
        assert_eq!(want.len(), VOCAB, "fixture vocab mismatch for {fixture}");
        let got = loaded.prefill_logits_cpu(&tokens).expect("cpu prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic qwen3next len={} cpu-vs-llama.cpp max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(
            err < ORACLE_MAX_ABS,
            "infr CPU misses llama.cpp by {err} at len={}",
            prompt.len()
        );
    }
}

#[test]
fn synthetic_qwen3next_legacy_ssm_in_and_fused_exps_match_modern_split() {
    let modern = qwen3next_model(DType::F32, true);
    let legacy = legacy_and_fused_from(&modern);
    let want = cpu_logits("q3n-modern", &modern, LONG_PROMPT);
    let got = cpu_logits("q3n-legacy", &legacy, LONG_PROMPT);
    let err = max_abs_diff(&want, &got);
    println!("synthetic qwen3next legacy+fused vs modern+split max |diff| {err:e}");
    assert!(
        err < 1.0e-5,
        "legacy ssm_in / fused gate_up_exps diverges from modern split by {err}"
    );
}

#[test]
fn synthetic_qwen3next_cpu_rows_give_the_same_bits_in_any_chunks() {
    let mut model = qwen3next_model(DType::Q8_0, true);
    for t in &mut model.tensors {
        if t.name.ends_with("ssm_ba.weight") {
            t.fill = Fill::Quant(DType::Q8_0);
        }
    }
    let tmp = TempGguf::write("q3n-rows", &model);
    let load_fn = |cfg| {
        infr_llama::SeamModel::load_with(tmp.path(), None, cfg).expect("synthetic qwen3next load")
    };
    let prompt: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    row_identity::assert_row_count_identity(
        "synthetic qwen3next",
        &load_fn,
        &infr_llama::EngineConfig::default(),
        &prompt,
        4,
        &[7, 3, 2, 1],
    );
}

#[test]
fn synthetic_qwen3next_planted_changes_move_logits() {
    let base_model = qwen3next_model(DType::F32, true);
    let base = cpu_logits("q3n-plant-base", &base_model, LONG_PROMPT);

    let f32_values = |t: &TensorSpec| -> Vec<f32> {
        t.bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };

    // Ablating DeltaNet output, GDN z-gate, ssm_ba, shared expert gate, or shared expert FFN
    // must each move logits significantly.
    for (label, name) in [
        ("deltanet_out", "blk.0.ssm_out.weight"),
        ("deltanet_z_gate", "blk.0.attn_gate.weight"),
        ("deltanet_ssm_ba", "blk.0.ssm_ba.weight"),
        ("shexp_gate", "blk.2.ffn_gate_inp_shexp.weight"),
        ("shexp_down", "blk.2.ffn_down_shexp.weight"),
    ] {
        let mut altered = qwen3next_model(DType::F32, true);
        let t = altered
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let negated: Vec<f32> = f32_values(t).into_iter().map(|v| -v).collect();
        t.fill = Fill::Exact(negated);
        let got = cpu_logits("q3n-planted", &altered, LONG_PROMPT);
        let moved = max_abs_diff(&base, &got);
        println!("synthetic qwen3next planted {label}: max |Δ| {moved:e}");
        assert!(
            moved > 1.0e-2,
            "planted change to {label} moved logits by only {moved}"
        );
    }

    // Negating only the interleaved gate half of head 0 in `blk.3.attn_q.weight` proves the
    // full-attention Q-gate actively shapes logits.
    let mut altered_qgate = qwen3next_model(DType::F32, true);
    let q_t = altered_qgate
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.3.attn_q.weight")
        .expect("blk.3.attn_q.weight");
    let mut q_vals = f32_values(q_t);
    for v in &mut q_vals[HD * NE..2 * HD * NE] {
        *v = -*v;
    }
    q_t.fill = Fill::Exact(q_vals);
    let moved_qgate = max_abs_diff(
        &base,
        &cpu_logits("q3n-planted-qgate", &altered_qgate, LONG_PROMPT),
    );
    println!("synthetic qwen3next planted attn_q_gate: max |Δ| {moved_qgate:e}");
    assert!(
        moved_qgate > 1.0e-2,
        "planted change to full-attention Q-gate moved logits by only {moved_qgate}"
    );
}

#[test]
fn synthetic_qwen3next_skips_inline_mtp_ties_output_and_refuses_metal_and_ep() {
    let base_model = qwen3next_model(DType::F32, true);
    let base = cpu_logits("q3n-mtp-base", &base_model, LONG_PROMPT);

    let mut with_mtp = qwen3next_model(DType::F32, true);
    with_mtp
        .meta
        .retain(|(k, _)| k != &mk("block_count") && k != &mk("expert_feed_forward_length"));
    with_mtp
        .meta
        .push((mk("block_count"), Meta::U32((N_LAYER + 1) as u32)));
    with_mtp
        .meta
        .push((mk("nextn_predict_layers"), Meta::U32(1)));
    with_mtp.meta.push((
        mk("expert_feed_forward_length"),
        Meta::U32Arr(vec![N_FF_EXP as u32; N_LAYER + 1]),
    ));
    with_mtp.meta.push((
        mk("attention.recurrent_layers"),
        Meta::BoolArr(vec![true, true, true, false, false]),
    ));
    for (role, shape) in [
        ("attn_norm.weight", vec![NE]),
        ("post_attention_norm.weight", vec![NE]),
        ("attn_q.weight", vec![NE, 2 * N_HEAD * HD]),
        ("attn_k.weight", vec![NE, N_KV * HD]),
        ("attn_v.weight", vec![NE, N_KV * HD]),
        ("attn_output.weight", vec![N_HEAD * HD, NE]),
        ("attn_q_norm.weight", vec![HD]),
        ("attn_k_norm.weight", vec![HD]),
        ("ffn_gate_inp.weight", vec![NE, N_EXPERT]),
        ("ffn_gate_exps.weight", vec![NE, N_FF_EXP, N_EXPERT]),
        ("ffn_up_exps.weight", vec![NE, N_FF_EXP, N_EXPERT]),
        ("ffn_down_exps.weight", vec![N_FF_EXP, NE, N_EXPERT]),
        ("ffn_gate_inp_shexp.weight", vec![NE]),
        ("ffn_gate_shexp.weight", vec![NE, SHEXP_FF]),
        ("ffn_up_shexp.weight", vec![NE, SHEXP_FF]),
        ("ffn_down_shexp.weight", vec![SHEXP_FF, NE]),
        ("nextn.eh_proj.weight", vec![2 * NE, NE]),
        ("nextn.enorm.weight", vec![NE]),
        ("nextn.hnorm.weight", vec![NE]),
    ] {
        with_mtp.tensors.push(TensorSpec::new(
            format!("blk.{N_LAYER}.{role}"),
            shape,
            Fill::Rand(0.1),
        ));
    }
    let mtp_logits = cpu_logits("q3n-with-mtp", &with_mtp, LONG_PROMPT);
    assert_eq!(
        max_abs_diff(&base, &mtp_logits),
        0.0,
        "inline MTP block changed main-layer logits"
    );

    // Omitting `output.weight` ties LM head to `token_embd.weight`.
    let untied_same = {
        let mut m = qwen3next_model(DType::F32, false);
        let emb = m
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .unwrap()
            .clone();
        let emb_f32: Vec<f32> = emb
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        m.tensors.push(TensorSpec::new(
            "output.weight",
            emb.shape,
            Fill::Exact(emb_f32),
        ));
        cpu_logits("q3n-explicit-tied", &m, LONG_PROMPT)
    };
    let tied = cpu_logits("q3n-tied", &qwen3next_model(DType::F32, false), LONG_PROMPT);
    assert_eq!(
        max_abs_diff(&untied_same, &tied),
        0.0,
        "omitted output.weight did not match token_embd.weight"
    );

    // Metal now allows qwen3next; EP still refuses it.
    let tmp = TempGguf::write("q3n-refusals", &base_model);
    let seam = load(&tmp, ORACLE_KV).expect("load");
    for be in ["cpu", "vulkan", "metal"] {
        assert!(
            infr_llama::seam::refuse_unimplemented_arch_on(seam.config(), be).is_ok(),
            "qwen3next should allow {be}"
        );
    }
    #[cfg(not(target_os = "macos"))]
    {
        let ep_err = seam
            .generate_ep_ids(&[0], SHORT_PROMPT, 1, |_| {})
            .expect_err("EP must refuse qwen3next")
            .to_string();
        assert!(
            ep_err.contains("qwen3next") && ep_err.contains("not yet implemented"),
            "{ep_err}"
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn synthetic_qwen3next_vulkan_matches_cpu_and_replays_bit_identical() {
    let Some(_) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let prof_ops = infr_testkit::env_config().prof.ops;
    if prof_ops {
        infr_prof_rt::arm_device_report();
    }

    // d_state=128 with dt_rank=6, n_group=2 (nv/nk = 3) exercises the fast kd==128 tiers:
    // deltanet_seq_grouped[_strided] on prefill and deltanet_decode_grouped[_strided] on decode,
    // plus full-attention Q-gate with partial NEOX RoPE and MoE + gated shared expert.
    let fast_model = qwen3next_model_with_ssm(128, 6, 2, DType::F32, true);
    let fast_tmp = TempGguf::write("q3n-vk-fast", &fast_model);
    let fast_loaded = load(&fast_tmp, "f16").expect("synthetic qwen3next fast load");

    let cpu_forced = fast_loaded
        .forced_logits(
            infr_llama::seam::ForcedOn::CpuReference,
            |_| {},
            LONG_PROMPT,
            4,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, row| {
                (0..row.len())
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .expect("a logit row") as u32
            },
        )
        .expect("cpu forced_logits");

    for (label, strided, mode) in [
        ("seq-packed", false, "seq"),
        ("seq-strided", true, "seq"),
        ("chunked-split-strided", true, "chunked_split"),
        ("chunked-strided", true, "chunked"),
    ] {
        let vk_forced = fast_loaded
            .forced_logits(
                infr_llama::seam::ForcedOn::Vulkan,
                |c| {
                    c.prof.ops = prof_ops;
                    c.kernels.vulkan.delta_strided = strided;
                    c.kernels.vulkan.tune.pin("deltanet.prefill_mode", mode);
                },
                LONG_PROMPT,
                4,
                infr_llama::seam::PrefillHead::All,
                cpu_forced.routing.as_ref(),
                |_, row| {
                    (0..row.len())
                        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                        .expect("a logit row") as u32
                },
            )
            .unwrap_or_else(|e| panic!("vulkan forced_logits ({label}): {e}"));
        let err = max_abs_diff(&cpu_forced.logits, &vk_forced.logits);
        println!("synthetic qwen3next {label} cpu-vs-vulkan max |logit diff| {err:e}");
        assert!(
            err < 2.0e-3,
            "synthetic qwen3next {label} Vulkan misses CPU by {err:e}"
        );
    }

    // Record-once decode replay bit-identity against static per-execute decode (`replay = false`).
    let replay_tail = fast_loaded
        .greedy_tail_vulkan(
            |c| {
                c.sampling.ignore_eos = true;
                c.kernels.vulkan.replay = true;
                c.spec.decode_chain = 0;
            },
            LONG_PROMPT,
            4,
        )
        .expect("replayed greedy_tail_vulkan");
    assert_eq!(
        replay_tail.recordings, 1,
        "qwen3next decode must record once and replay (refusal: {:?})",
        replay_tail.decode_refusal
    );
    assert_eq!(replay_tail.decode_refusal, None);

    let static_tail = fast_loaded
        .greedy_tail_vulkan(
            |c| {
                c.prof.ops = prof_ops;
                c.sampling.ignore_eos = true;
                c.kernels.vulkan.replay = false;
                c.spec.decode_chain = 0;
            },
            LONG_PROMPT,
            4,
        )
        .expect("static greedy_tail_vulkan");
    assert_eq!(static_tail.recordings, 0);
    assert_eq!(
        replay_tail.ids, static_tail.ids,
        "qwen3next replayed decode ids differ from static"
    );
    let replay_diff = max_abs_diff(&replay_tail.row, &static_tail.row);
    println!("synthetic qwen3next decode-replay vs static max |logit diff| {replay_diff:e}");
    assert_eq!(
        replay_diff, 0.0,
        "qwen3next decode replay is not bit-identical to static decode ({replay_diff:e})"
    );

    // Also verify quantized (Q8_0) experts so MoE prefill batches through `deltanet_seq_grouped`
    // and decode runs `deltanet_decode_grouped` (and replays bit-identically).
    let q8_model = qwen3next_model_with_ssm(128, 6, 2, DType::Q8_0, true);
    let q8_tmp = TempGguf::write("q3n-vk-q8", &q8_model);
    let q8_loaded = load(&q8_tmp, "f16").expect("synthetic qwen3next q8 load");
    let q8_cpu = q8_loaded
        .forced_logits(
            infr_llama::seam::ForcedOn::CpuReference,
            |_| {},
            LONG_PROMPT,
            4,
            infr_llama::seam::PrefillHead::All,
            None,
            |_, row| {
                (0..row.len())
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .expect("a logit row") as u32
            },
        )
        .expect("q8 cpu forced_logits");
    let q8_vk = q8_loaded
        .forced_logits(
            infr_llama::seam::ForcedOn::Vulkan,
            |c| {
                c.prof.ops = prof_ops;
                c.kernels.vulkan.delta_strided = true;
            },
            LONG_PROMPT,
            4,
            infr_llama::seam::PrefillHead::All,
            q8_cpu.routing.as_ref(),
            |_, row| {
                (0..row.len())
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .expect("a logit row") as u32
            },
        )
        .expect("q8 vulkan forced_logits");
    let q8_err = max_abs_diff(&q8_cpu.logits, &q8_vk.logits);
    println!("synthetic qwen3next q8-seq-strided cpu-vs-vulkan max |logit diff| {q8_err:e}");
    assert!(
        q8_err < 5.0e-3,
        "q8 synthetic qwen3next Vulkan misses CPU by {q8_err:e}"
    );
    let q8_replay = q8_loaded
        .greedy_tail_vulkan(
            |c| {
                c.sampling.ignore_eos = true;
                c.kernels.vulkan.replay = true;
                c.spec.decode_chain = 0;
            },
            LONG_PROMPT,
            4,
        )
        .expect("q8 replayed greedy_tail_vulkan");
    assert_eq!(q8_replay.recordings, 1);
    let q8_static = q8_loaded
        .greedy_tail_vulkan(
            |c| {
                c.prof.ops = prof_ops;
                c.sampling.ignore_eos = true;
                c.kernels.vulkan.replay = false;
                c.spec.decode_chain = 0;
            },
            LONG_PROMPT,
            4,
        )
        .expect("q8 static greedy_tail_vulkan");
    assert_eq!(q8_replay.ids, q8_static.ids);
    assert_eq!(max_abs_diff(&q8_replay.row, &q8_static.row), 0.0);

    // Also verify the legacy-ssm_in + fused-expert variant on Vulkan (monolithic chunked route at
    // d_state=8, matching the llama.cpp fixture's model dimensions).
    let oracle_model = qwen3next_model(DType::F32, true);
    let oracle_tmp = TempGguf::write("q3n-vk-oracle", &oracle_model);
    let mut cfg = kv_config("f16");
    cfg.kernels
        .vulkan
        .tune
        .pin("deltanet.prefill_mode", "chunked");
    let oracle_loaded =
        infr_llama::SeamModel::load_with(oracle_tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("oracle qwen3next load");
    for prompt in PROMPTS {
        let want = oracle_loaded
            .prefill_logits_cpu(prompt)
            .expect("cpu prefill");
        let got = oracle_loaded
            .prefill_logits_vulkan(prompt)
            .expect("vulkan prefill");
        let err = max_abs_diff(&want, &got);
        println!(
            "synthetic qwen3next d_state=8 len={} cpu-vs-vulkan max |logit diff| {err:e}",
            prompt.len()
        );
        assert!(err < 2.0e-3, "d_state=8 Vulkan misses CPU by {err:e}");
    }
}

#[test]
#[ignore = "recomputes the llama.cpp fixtures: needs INFR_LLAMA_DEBUG (a llama-debug binary)"]
fn synthetic_qwen3next_regenerate_llama_cpp_fixtures() {
    let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
        infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
        return;
    };
    let model = qwen3next_model(DType::F32, true);
    let tmp = TempGguf::write("q3n-oracle-regen", &model);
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
        let ours = cpu_logits("q3n-regen-cpu", &model, prompt);
        let mut out = format!(
            "# llama.cpp logits for the synthetic qwen3next of synthetic_qwen3next.rs at the\n\
             # last position of its prompt, one per vocabulary id.\n\
             # llama.cpp {version}, on the CPU (`--device none`).\n\
             # Regenerate: INFR_LLAMA_DEBUG=<llama-debug> INFR_LLAMA_FIXTURE_OUT=<dir> cargo test \\\n\
             #   -p infr-llama --test synthetic_qwen3next -- --ignored \\\n\
             #   synthetic_qwen3next_regenerate_llama_cpp_fixtures\n\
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
