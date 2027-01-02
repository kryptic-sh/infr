//! End-to-end synthetic tests for per-tensor `.scale` weight application (dense, MoE, and
//! 1.0 no-op omission) and dual-FFN Expert Parallelism (`gemma4_moe`).

use super::harness::{Q35_NE, Q35_VOCAB, bits, fresh_logits, open_synthetic, q35_values};
#[cfg(vulkan_backend)]
use super::harness::{with_tokenizer, with_vulkan_run};
use super::{Config, EngineConfig, Gguf};
use infr_core::DType;
use infr_core::graph::Op;
#[cfg(vulkan_backend)]
use infr_testkit::gguf::TempGguf;
use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

const NFF: usize = 32;
const HD: usize = Q35_NE / 2;

/// Dense 1-layer `llama` synthetic model with deterministic weights; `dtype` controls the
/// projection tensors (norm weights stay `F32`).
pub(super) fn dense_llama_model(dtype: DType) -> SyntheticModel {
    let k = |s: &str| format!("llama.{s}");
    let u = |s: &str, v: usize| (k(s), Meta::U32(v as u32));
    let meta = vec![
        ("general.architecture".into(), Meta::Str("llama".into())),
        u("block_count", 1),
        u("context_length", 64),
        u("embedding_length", Q35_NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", 2),
        u("attention.head_count_kv", 2),
        u("rope.dimension_count", HD),
        (
            "tokenizer.ggml.eos_token_id".into(),
            Meta::U32(Q35_VOCAB as u32 - 1),
        ),
    ];
    let spec = |name: &str, shape: Vec<usize>, seed: u64, base: f32, proj: bool| {
        let vals = q35_values(shape.iter().product(), seed, base);
        let fill = if proj && dtype != DType::F32 {
            Fill::Quant(dtype)
        } else {
            Fill::Exact(vals)
        };
        TensorSpec::new(name, shape, fill)
    };
    let tensors = vec![
        spec("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 1, 0.0, false),
        spec("output_norm.weight", vec![Q35_NE], 2, 1.0, false),
        spec("output.weight", vec![Q35_NE, Q35_VOCAB], 3, 0.0, true),
        spec("blk.0.attn_norm.weight", vec![Q35_NE], 4, 1.0, false),
        spec("blk.0.attn_q.weight", vec![Q35_NE, 2 * HD], 5, 0.0, true),
        spec("blk.0.attn_k.weight", vec![Q35_NE, 2 * HD], 6, 0.0, true),
        spec("blk.0.attn_v.weight", vec![Q35_NE, 2 * HD], 7, 0.0, true),
        spec(
            "blk.0.attn_output.weight",
            vec![2 * HD, Q35_NE],
            8,
            0.0,
            true,
        ),
        spec("blk.0.ffn_norm.weight", vec![Q35_NE], 9, 1.0, false),
        spec("blk.0.ffn_gate.weight", vec![Q35_NE, NFF], 10, 0.0, true),
        spec("blk.0.ffn_up.weight", vec![Q35_NE, NFF], 11, 0.0, true),
        spec("blk.0.ffn_down.weight", vec![NFF, Q35_NE], 12, 0.0, true),
    ];
    SyntheticModel { meta, tensors }
}

/// Load weights for `g` on CPU using `session_stable`.
fn load_synthetic_weights(
    be: &infr_cpu::CpuBackend,
    g: &Gguf,
    cfg: &Config,
) -> anyhow::Result<(
    crate::seam::weights::SessionStable,
    super::super::weight_order::Loaded,
)> {
    let ec = EngineConfig::default();
    let stable = super::super::session_init::session_stable(be, g, cfg, &ec)?;
    let bind = crate::seam::cpu_upload_bind(be);
    let lcx = super::super::weight_order::LoadCtx {
        be,
        bind_weight: &bind,
        g,
        c: cfg,
        has_wv: &stable.has_wv,
        has_wk: &stable.has_wk,
        has_q_norm: &stable.has_q_norm,
        has_k_norm: &stable.has_k_norm,
        has_q_norm_b: &stable.has_q_norm_b,
        has_k_norm_b: &stable.has_k_norm_b,
        has_layer0_attn_norm: stable.has_layer0_attn_norm,
        has_attn_norm_2: &stable.has_attn_norm_2,
        has_attn_post_norm: &stable.has_attn_post_norm,
        has_ffn_post_norm: &stable.has_ffn_post_norm,
        has_tok_embd: stable.has_tok_embd,
        has_lm_head: stable.has_lm_head,
        has_tok_norm: stable.has_tok_norm,
        has_ffn_gate: &stable.has_ffn_gate,
        has_fused_ffn_up: &stable.has_fused_ffn_up,
        has_sinks: &stable.has_sinks,
        has_disk_wqkv: &stable.has_disk_wqkv,
        has_attn_gate: &stable.has_attn_gate,
        has_ssm_conv_bias: &stable.has_ssm_conv_bias,
        has_ssm_norm: &stable.has_ssm_norm,
        has_attn_out_bias: &stable.has_attn_out_bias,
        has_ffn_gate_bias: &stable.has_ffn_gate_bias,
        has_ffn_up_bias: &stable.has_ffn_up_bias,
        has_ffn_down_bias: &stable.has_ffn_down_bias,
        has_latent_moe: &stable.has_latent_moe,
        has_routed_norm: &stable.has_routed_norm,
        has_ungated_exps: &stable.has_ungated_exps,
        has_type_embd: stable.has_type_embd,
        fuse_qkv: stable.fuse_qkv,
        fuse_gu: stable.fuse_gu,
        shexp_wgu: stable.shexp_wgu,
        gpu_embed: false,
        untied_lm: stable.has_lm_head,
        gpu_ple: false,
    };
    let loaded = super::super::weight_order::load_weights(&lcx)?;
    Ok((stable, loaded))
}

/// Build the 1-token decode graph of `g` on `be` and return `(n_scale_ops, weight_scales_len)`.
fn build_decode_scale_stats(be: &infr_cpu::CpuBackend, g: &Gguf, cfg: &Config) -> (usize, usize) {
    let ec = EngineConfig::default();
    let (stable, loaded) = load_synthetic_weights(be, g, cfg).expect("load_synthetic_weights");
    let scale_slots = loaded.layout.weight_scales.len();
    let act = cfg.ffn_act.expect("ffn_act");
    let bcx = super::super::build::BuildCx {
        c: cfg,
        e2b: false,
        ne: cfg.n_embd,
        nh: cfg.n_head,
        npl: 0,
        nff: cfg.n_ff,
        max_qrow: cfg.n_head * cfg.head_dim,
        max_kvrow: cfg.n_kv * cfg.head_dim,
        mla_qrow: 0,
        mla_key_len: 0,
        gemma4: false,
        act,
        max_ctx: 64,
        kv_ring: false,
        ring_ubatch: 1,
        be,
        k_fmt: DType::F16,
        v_fmt: DType::F16,
        rf_buf: &None,
        yff_buf: &None,
        gpu_ple: false,
        wspecs: &loaded.wspecs,
        layout: &loaded.layout,
        layer_has_epb: &loaded.layer_has_epb,
        has_wv: &stable.has_wv,
        has_wk: &stable.has_wk,
        has_q_norm: &stable.has_q_norm,
        has_k_norm: &stable.has_k_norm,
        has_q_norm_b: &stable.has_q_norm_b,
        has_k_norm_b: &stable.has_k_norm_b,
        has_layer0_attn_norm: stable.has_layer0_attn_norm,
        has_attn_norm_2: &stable.has_attn_norm_2,
        has_attn_post_norm: &stable.has_attn_post_norm,
        has_ffn_post_norm: &stable.has_ffn_post_norm,
        has_tok_embd: stable.has_tok_embd,
        has_lm_head: stable.has_lm_head,
        has_tok_norm: stable.has_tok_norm,
        has_ffn_gate: &stable.has_ffn_gate,
        has_fused_ffn_up: &stable.has_fused_ffn_up,
        has_sinks: &stable.has_sinks,
        has_disk_wqkv: &stable.has_disk_wqkv,
        has_attn_gate: &stable.has_attn_gate,
        has_ssm_conv_bias: &stable.has_ssm_conv_bias,
        has_ssm_norm: &stable.has_ssm_norm,
        has_attn_out_bias: &stable.has_attn_out_bias,
        has_ffn_gate_bias: &stable.has_ffn_gate_bias,
        has_ffn_up_bias: &stable.has_ffn_up_bias,
        has_ffn_down_bias: &stable.has_ffn_down_bias,
        has_latent_moe: &stable.has_latent_moe,
        has_routed_norm: &stable.has_routed_norm,
        has_ungated_exps: &stable.has_ungated_exps,
        has_type_embd: stable.has_type_embd,
        fuse_qkv: stable.fuse_qkv,
        fuse_gu: stable.fuse_gu,
        shexp_wgu: stable.shexp_wgu,
        gpu_embed: false,
        untied_lm: stable.has_lm_head,
        delta_strided_ok: false,
        attn_strided_ok: false,
        attn_bias_ok: false,
        fuse_gated_rmsnorm: false,
        out_scale: &stable.out_scale,
        dec_out_scale: &stable.dec_out_scale,
        route_ask: None,
        sampler: crate::sampling::Sampler::from_cfg(&ec.sampling),
        gpu_penalties: None,
        q4_ple: None,
        dsv41_engram: None,
    };
    let (graph, _) = super::super::build::build_graph(
        &bcx,
        super::super::build::BuildArgs {
            batch: 1,
            start_pos: 0,
            logits_rows: 1,
            denoise: false,
            gpu_sc: None,
            dyn_sc_scale: false,
            h_rows: 0,
            h_embed: false,
            gpu_argmax: false,
            gpu_sample: false,
            gpu_penalties: false,
            copy_logits_to_host: false,
            use_ids: false,
            replay_only: false,
            mtp_verify: false,
            span: None,
            layer_taps: Vec::new(),
            shared_kv_tap: Vec::new(),
            eb_sample: false,
            eb_stats: false,
            sparse_sc: false,
            sc_fused: false,
        },
    );
    let n_scale = graph
        .ops
        .iter()
        .filter(|op| matches!(op, Op::Scale { .. }))
        .count();
    (n_scale, scale_slots)
}

/// Non-1.0 dense `.scale` tensors match manually pre-scaled weights on CPU, and `1.0` `.scale`
/// tensors emit no extra `Op::Scale` ops in the built graph.
#[test]
fn dense_weight_scales_match_prescaled_weights_and_unit_scale_omits_op() {
    let base = dense_llama_model(DType::F32);
    let pairs = [
        ("blk.0.attn_q.weight", "blk.0.attn_q.scale", 1.75f32),
        (
            "blk.0.attn_output.weight",
            "blk.0.attn_output.scale",
            0.6f32,
        ),
        ("blk.0.ffn_gate.weight", "blk.0.ffn_gate.scale", 1.3f32),
        ("blk.0.ffn_up.weight", "blk.0.ffn_up.scale", 0.85f32),
        ("blk.0.ffn_down.weight", "blk.0.ffn_down.scale", 1.25f32),
        ("output.weight", "output.scale", 0.9f32),
    ];

    let mut scaled_m = dense_llama_model(DType::F32);
    let mut prescaled_m = dense_llama_model(DType::F32);
    let mut unit_m = dense_llama_model(DType::F32);
    for &(w_name, s_name, s) in &pairs {
        scaled_m
            .tensors
            .push(TensorSpec::new(s_name, vec![1], Fill::Exact(vec![s])));
        unit_m
            .tensors
            .push(TensorSpec::new(s_name, vec![1], Fill::Exact(vec![1.0])));
        let t = prescaled_m
            .tensors
            .iter_mut()
            .find(|t| t.name == w_name)
            .expect("weight present");
        let Fill::Exact(ref mut v) = t.fill else {
            panic!("expected F32 Fill::Exact");
        };
        for x in v.iter_mut() {
            *x *= s;
        }
    }

    let be = infr_cpu::CpuBackend::new();
    let bind = crate::seam::cpu_upload_bind(&be);
    let prompt = [2u32, 5, 1, 9];
    let ec = EngineConfig::default();

    let (bg, bcfg) = open_synthetic("dense-base", &base);
    let (sg, scfg) = open_synthetic("dense-scaled", &scaled_m);
    let (pg, pcfg) = open_synthetic("dense-prescaled", &prescaled_m);
    let (ug, ucfg) = open_synthetic("dense-unit", &unit_m);

    let (base_ops, base_slots) = build_decode_scale_stats(&be, &bg, &bcfg);
    let (scaled_ops, scaled_slots) = build_decode_scale_stats(&be, &sg, &scfg);
    let (unit_ops, unit_slots) = build_decode_scale_stats(&be, &ug, &ucfg);
    assert_eq!((base_ops, base_slots), (0, 0));
    assert_eq!(
        unit_slots, 0,
        "1.0 .scale tensors must not record scale slots"
    );
    assert_eq!(
        unit_ops, base_ops,
        "1.0 .scale tensors must emit zero extra Op::Scale"
    );
    assert_eq!((scaled_ops, scaled_slots), (pairs.len(), pairs.len()));

    let base_logits = fresh_logits(&be, &bind, &bg, &bcfg, &ec, &prompt);
    let scaled_logits = fresh_logits(&be, &bind, &sg, &scfg, &ec, &prompt);
    let prescaled_logits = fresh_logits(&be, &bind, &pg, &pcfg, &ec, &prompt);
    let unit_logits = fresh_logits(&be, &bind, &ug, &ucfg, &ec, &prompt);

    assert_eq!(
        bits(&unit_logits),
        bits(&base_logits),
        "1.0 .scale tensors must match unscaled logits bit-for-bit"
    );
    assert_ne!(
        bits(&scaled_logits),
        bits(&base_logits),
        "non-1.0 dense scales must affect output logits"
    );
    for (i, (got, want)) in scaled_logits.iter().zip(&prescaled_logits).enumerate() {
        assert!(
            (got - want).abs() < 1e-4,
            "dense scaled vs prescaled mismatch at {i}: got {got} want {want}"
        );
    }
}

/// Non-1.0 dense `.scale` tensors on quantized `Q8_0` weights match CPU logits on Vulkan.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dense_weight_scales_vulkan_matches_cpu() {
    let ec = EngineConfig::default();
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(ec.clone()),
    )) else {
        return;
    };
    let unscaled = dense_llama_model(DType::Q8_0);
    let mut scaled = dense_llama_model(DType::Q8_0);
    for (s_name, s) in [
        ("blk.0.attn_q.scale", 1.75f32),
        ("blk.0.attn_k.scale", 0.7f32),
        ("blk.0.attn_v.scale", 1.15f32),
        ("blk.0.attn_output.scale", 0.6f32),
        ("blk.0.ffn_gate.scale", 1.3f32),
        ("blk.0.ffn_up.scale", 0.85f32),
        ("blk.0.ffn_down.scale", 1.25f32),
        ("output.scale", 0.9f32),
    ] {
        scaled
            .tensors
            .push(TensorSpec::new(s_name, vec![1], Fill::Exact(vec![s])));
    }

    let prompt = [2u32, 5, 1, 9];
    let cpu = infr_cpu::CpuBackend::new();
    let (sg, scfg) = open_synthetic("dense-vk-cpu", &scaled);
    let want = fresh_logits(
        &cpu,
        &crate::seam::cpu_upload_bind(&cpu),
        &sg,
        &scfg,
        &ec,
        &prompt,
    );

    let mut got_scaled = Vec::new();
    with_vulkan_run(
        &vk,
        "dense-vk-scaled",
        &scaled,
        ec.clone(),
        32,
        |_| {},
        |be, run| {
            run(be, &prompt, 1, &mut None, None, Some(&mut got_scaled));
        },
    );
    let mut got_unscaled = Vec::new();
    with_vulkan_run(
        &vk,
        "dense-vk-unscaled",
        &unscaled,
        ec,
        32,
        |_| {},
        |be, run| {
            run(be, &prompt, 1, &mut None, None, Some(&mut got_unscaled));
        },
    );
    assert_ne!(
        bits(&got_scaled),
        bits(&got_unscaled),
        "dense .scale had no effect on Vulkan"
    );
    for (i, (g, w)) in got_scaled.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 2e-2,
            "Vulkan vs CPU dense .scale mismatch at {i}: got {g} want {w}"
        );
    }
}

/// 1-layer synthetic `qwen3moe` model (`ne=32`, `nff=32`, `4` experts, `2` used). When `dtype` is
/// `DType::Q8_0`, projections are encoded from `0.25`-amplitude `q35_values` via
/// `quantize_q8_0_row` so multi-stage int8 activations stay well-conditioned against F32 CPU.
pub(super) fn qwen3moe_model(dtype: DType) -> SyntheticModel {
    let n_expert = 4usize;
    let k = |s: &str| format!("qwen3moe.{s}");
    let u = |s: &str, v: usize| (k(s), Meta::U32(v as u32));
    let meta = vec![
        ("general.architecture".into(), Meta::Str("qwen3moe".into())),
        u("block_count", 1),
        u("context_length", 64),
        u("embedding_length", Q35_NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", 2),
        u("attention.head_count_kv", 2),
        u("rope.dimension_count", HD),
        u("expert_count", n_expert),
        u("expert_used_count", 2),
        u("expert_feed_forward_length", NFF),
        (
            "tokenizer.ggml.eos_token_id".into(),
            Meta::U32(Q35_VOCAB as u32 - 1),
        ),
    ];
    let spec = |name: &str, shape: Vec<usize>, seed: u64, base: f32, quant: bool| {
        let vals = q35_values(shape.iter().product(), seed, base);
        let fill = if quant && dtype == DType::Q8_0 {
            let scaled: Vec<f32> = vals.iter().map(|&v| v * 0.25).collect();
            let mut bytes = vec![0u8; infr_gguf::nbytes(DType::Q8_0, scaled.len())];
            infr_cpu::kvquant::quantize_q8_0_row(&scaled, &mut bytes);
            Fill::Encoded(DType::Q8_0, bytes)
        } else if quant && dtype != DType::F32 {
            Fill::Quant(dtype)
        } else {
            Fill::Exact(vals)
        };
        TensorSpec::new(name, shape, fill)
    };
    let tensors = vec![
        spec("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 1, 0.0, false),
        spec("output_norm.weight", vec![Q35_NE], 2, 1.0, false),
        spec("output.weight", vec![Q35_NE, Q35_VOCAB], 3, 0.0, true),
        spec("blk.0.attn_norm.weight", vec![Q35_NE], 4, 1.0, false),
        spec("blk.0.attn_q.weight", vec![Q35_NE, 2 * HD], 5, 0.0, true),
        spec("blk.0.attn_k.weight", vec![Q35_NE, 2 * HD], 6, 0.0, true),
        spec("blk.0.attn_v.weight", vec![Q35_NE, 2 * HD], 7, 0.0, true),
        spec("blk.0.attn_q_norm.weight", vec![HD], 8, 1.0, false),
        spec("blk.0.attn_k_norm.weight", vec![HD], 9, 1.0, false),
        spec(
            "blk.0.attn_output.weight",
            vec![2 * HD, Q35_NE],
            10,
            0.0,
            true,
        ),
        spec("blk.0.ffn_norm.weight", vec![Q35_NE], 11, 1.0, false),
        spec(
            "blk.0.ffn_gate_inp.weight",
            vec![Q35_NE, n_expert],
            12,
            0.0,
            false,
        ),
        spec(
            "blk.0.ffn_gate_exps.weight",
            vec![Q35_NE, NFF, n_expert],
            13,
            0.0,
            true,
        ),
        spec(
            "blk.0.ffn_up_exps.weight",
            vec![Q35_NE, NFF, n_expert],
            14,
            0.0,
            true,
        ),
        spec(
            "blk.0.ffn_down_exps.weight",
            vec![NFF, Q35_NE, n_expert],
            15,
            0.0,
            true,
        ),
    ];
    SyntheticModel { meta, tensors }
}

/// MoE `.scale` tensors (`ffn_gate_exps.scale`, `ffn_up_exps.scale`, `ffn_down_exps.scale`, and
/// `ffn_gate_inp.scale`) match manually pre-scaled weights on CPU, and `1.0` scales omit extra
/// `Op::Scale` / scale tables.
#[test]
fn moe_weight_scales_match_prescaled_weights() {
    let n_expert = 4usize;
    let gate_s = [1.2f32, 0.8, 1.5, 0.9];
    let up_s = [0.7f32, 1.3, 1.1, 0.6];
    let down_s = [1.4f32, 0.9, 1.2, 0.8];
    let router_s = 1.3f32;

    let base = qwen3moe_model(DType::F32);
    let mut scaled = qwen3moe_model(DType::F32);
    scaled.tensors.extend([
        TensorSpec::new(
            "blk.0.ffn_gate_exps.scale",
            vec![n_expert],
            Fill::Exact(gate_s.to_vec()),
        ),
        TensorSpec::new(
            "blk.0.ffn_up_exps.scale",
            vec![n_expert],
            Fill::Exact(up_s.to_vec()),
        ),
        TensorSpec::new(
            "blk.0.ffn_down_exps.scale",
            vec![n_expert],
            Fill::Exact(down_s.to_vec()),
        ),
        TensorSpec::new(
            "blk.0.ffn_gate_inp.scale",
            vec![1],
            Fill::Exact(vec![router_s]),
        ),
    ]);

    let mut unit = qwen3moe_model(DType::F32);
    unit.tensors.extend([
        TensorSpec::new(
            "blk.0.ffn_gate_exps.scale",
            vec![n_expert],
            Fill::Exact(vec![1.0; n_expert]),
        ),
        TensorSpec::new("blk.0.ffn_up_exps.scale", vec![1], Fill::Exact(vec![1.0])),
        TensorSpec::new("blk.0.ffn_down_exps.scale", vec![1], Fill::Exact(vec![1.0])),
        TensorSpec::new("blk.0.ffn_gate_inp.scale", vec![1], Fill::Exact(vec![1.0])),
    ]);

    let mut prescaled = qwen3moe_model(DType::F32);
    for (w_name, scales) in [
        ("blk.0.ffn_gate_exps.weight", &gate_s[..]),
        ("blk.0.ffn_up_exps.weight", &up_s[..]),
        ("blk.0.ffn_down_exps.weight", &down_s[..]),
    ] {
        let t = prescaled
            .tensors
            .iter_mut()
            .find(|t| t.name == w_name)
            .expect("expert bank present");
        let Fill::Exact(ref mut v) = t.fill else {
            panic!("expected F32 Fill::Exact");
        };
        let chunk = v.len() / n_expert;
        for (e, &s) in scales.iter().enumerate() {
            for x in &mut v[e * chunk..(e + 1) * chunk] {
                *x *= s;
            }
        }
    }
    if let Some(t) = prescaled
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.ffn_gate_inp.weight")
        && let Fill::Exact(ref mut v) = t.fill
    {
        for x in v.iter_mut() {
            *x *= router_s;
        }
    }

    let be = infr_cpu::CpuBackend::new();
    let bind = crate::seam::cpu_upload_bind(&be);
    let prompt = [2u32, 5, 1, 9];
    let ec = EngineConfig::default();

    let (bg, bcfg) = open_synthetic("moe-base", &base);
    let (sg, scfg) = open_synthetic("moe-scaled", &scaled);
    let (pg, pcfg) = open_synthetic("moe-prescaled", &prescaled);
    let (ug, ucfg) = open_synthetic("moe-unit", &unit);

    let (unit_ops, unit_slots) = build_decode_scale_stats(&be, &ug, &ucfg);
    let (base_ops, base_slots) = build_decode_scale_stats(&be, &bg, &bcfg);
    assert_eq!((unit_ops, unit_slots), (base_ops, base_slots));

    let base_logits = fresh_logits(&be, &bind, &bg, &bcfg, &ec, &prompt);
    let scaled_logits = fresh_logits(&be, &bind, &sg, &scfg, &ec, &prompt);
    let prescaled_logits = fresh_logits(&be, &bind, &pg, &pcfg, &ec, &prompt);
    let unit_logits = fresh_logits(&be, &bind, &ug, &ucfg, &ec, &prompt);

    assert_eq!(
        bits(&unit_logits),
        bits(&base_logits),
        "1.0 MoE .scale must match unscaled logits bit-for-bit"
    );
    assert_ne!(
        bits(&scaled_logits),
        bits(&base_logits),
        "non-1.0 MoE .scale had no effect"
    );
    for (i, (got, want)) in scaled_logits.iter().zip(&prescaled_logits).enumerate() {
        assert!(
            (got - want).abs() < 1e-4,
            "MoE scaled vs prescaled mismatch at {i}: got {got} want {want}"
        );
    }
}

/// Non-1.0 MoE `.scale` tensors on quantized `Q8_0` banks match CPU logits on Vulkan across
/// batched prefill and small-m decode.
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_weight_scales_vulkan_matches_cpu() {
    let ec = EngineConfig::default();
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
        std::sync::Arc::new(ec.clone()),
    )) else {
        return;
    };
    let n_expert = 4usize;
    let unscaled = qwen3moe_model(DType::Q8_0);
    let mut scaled = qwen3moe_model(DType::Q8_0);
    scaled.tensors.extend([
        TensorSpec::new(
            "blk.0.ffn_gate_exps.scale",
            vec![n_expert],
            Fill::Exact(vec![1.2, 0.8, 1.5, 0.9]),
        ),
        TensorSpec::new(
            "blk.0.ffn_up_exps.scale",
            vec![n_expert],
            Fill::Exact(vec![0.7, 1.3, 1.1, 0.6]),
        ),
        TensorSpec::new(
            "blk.0.ffn_down_exps.scale",
            vec![n_expert],
            Fill::Exact(vec![1.4, 0.9, 1.2, 0.8]),
        ),
        TensorSpec::new("blk.0.ffn_gate_inp.scale", vec![1], Fill::Exact(vec![1.3])),
    ]);

    // Prompt length 10 clears `moe_small_m = 8` on batched prefill, then decodes at m = 1.
    let prompt: Vec<u32> = (0..10).map(|i| (i * 3 + 1) % Q35_VOCAB as u32).collect();
    let cpu = infr_cpu::CpuBackend::new();
    let cpu_bind = crate::seam::cpu_upload_bind(&cpu);
    let (sg, scfg) = open_synthetic("moe-vk-cpu", &scaled);
    let want = fresh_logits(&cpu, &cpu_bind, &sg, &scfg, &ec, &prompt);

    let mut got_scaled = Vec::new();
    with_vulkan_run(
        &vk,
        "moe-vk-scaled",
        &scaled,
        ec.clone(),
        32,
        |_| {},
        |be, run| {
            run(be, &prompt, 1, &mut None, None, Some(&mut got_scaled));
        },
    );
    let mut got_unscaled = Vec::new();
    with_vulkan_run(
        &vk,
        "moe-vk-unscaled",
        &unscaled,
        ec,
        32,
        |_| {},
        |be, run| {
            run(be, &prompt, 1, &mut None, None, Some(&mut got_unscaled));
        },
    );
    assert_ne!(
        bits(&got_scaled),
        bits(&got_unscaled),
        "MoE .scale had no effect on Vulkan"
    );
    for (i, (g, w)) in got_scaled.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 2e-2,
            "Vulkan vs CPU MoE .scale mismatch at {i}: got {g} want {w}"
        );
    }
}

/// Synthetic dual-FFN `gemma4_moe` GGUF (`2` layers: SWA + full, `4` experts, `2` used, with both
/// `ffn_down_exps.scale` and `ffn_gate_up_exps.scale`).
#[cfg(vulkan_backend)]
pub(super) fn gemma4_moe_ep_model() -> SyntheticModel {
    let ne = 32usize;
    let nff = 32usize;
    let n_expert = 4usize;
    let k = |s: &str| format!("gemma4.{s}");
    let u = |s: &str, v: usize| (k(s), Meta::U32(v as u32));
    let mut model = SyntheticModel {
        meta: vec![
            ("general.architecture".into(), Meta::Str("gemma4".into())),
            u("block_count", 2),
            u("context_length", 64),
            u("embedding_length", ne),
            u("feed_forward_length", nff),
            u("attention.head_count", 4),
            u("attention.head_count_kv", 2),
            u("attention.key_length", 32),
            u("attention.value_length", 32),
            u("attention.key_length_swa", 16),
            u("attention.value_length_swa", 16),
            u("rope.dimension_count", 32),
            u("rope.dimension_count_swa", 16),
            (k("rope.freq_base"), Meta::F32(1.0e6)),
            (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
            u("attention.sliding_window", 4),
            (
                k("attention.sliding_window_pattern"),
                Meta::BoolArr(vec![true, false]),
            ),
            u("expert_count", n_expert),
            u("expert_used_count", 2),
            u("expert_feed_forward_length", nff),
            (
                "tokenizer.ggml.eos_token_id".into(),
                Meta::U32(Q35_VOCAB as u32 - 1),
            ),
        ],
        tensors: Vec::new(),
    };
    with_tokenizer(&mut model, Q35_VOCAB);
    let mut tensors = Vec::new();
    let rope: Vec<f32> = (0..16).map(|p| if p < 8 { 1.0 } else { 1.0e30 }).collect();
    let mut seed = 1u64;
    let mut make = |name: String, shape: Vec<usize>, base: f32, dt: DType| {
        seed += 1;
        let fill = match dt {
            DType::F32 => Fill::Exact(q35_values(shape.iter().product(), seed, base)),
            DType::F16 => Fill::ExactF16(q35_values(shape.iter().product(), seed, base)),
            q => Fill::Quant(q),
        };
        TensorSpec::new(name, shape, fill)
    };
    tensors.push(make(
        "token_embd.weight".into(),
        vec![ne, Q35_VOCAB],
        0.0,
        DType::F16,
    ));
    tensors.push(make("output_norm.weight".into(), vec![ne], 1.0, DType::F32));
    tensors.push(TensorSpec::new(
        "rope_freqs.weight",
        vec![16],
        Fill::Exact(rope),
    ));
    for l in 0..2 {
        let hd = if l == 0 { 16 } else { 32 };
        let w = |n: &str| format!("blk.{l}.{n}.weight");
        for n in [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
            "post_ffw_norm_1",
            "pre_ffw_norm_2",
            "post_ffw_norm_2",
        ] {
            tensors.push(make(w(n), vec![ne], 1.0, DType::F32));
        }
        tensors.push(make(w("attn_q"), vec![ne, 4 * hd], 0.0, DType::Q4_0));
        tensors.push(make(w("attn_k"), vec![ne, 2 * hd], 0.0, DType::Q4_0));
        tensors.push(make(w("attn_v"), vec![ne, 2 * hd], 0.0, DType::Q4_0));
        tensors.push(make(w("attn_q_norm"), vec![hd], 1.0, DType::F32));
        tensors.push(make(w("attn_k_norm"), vec![hd], 1.0, DType::F32));
        tensors.push(make(w("attn_output"), vec![4 * hd, ne], 0.0, DType::Q4_0));
        tensors.push(make(w("ffn_gate"), vec![ne, nff], 0.0, DType::Q4_0));
        tensors.push(make(w("ffn_up"), vec![ne, nff], 0.0, DType::Q4_0));
        tensors.push(make(w("ffn_down"), vec![nff, ne], 0.0, DType::Q4_0));
        tensors.push(make(w("layer_output_scale"), vec![1], 0.5, DType::F32));
        tensors.push(make(w("ffn_gate_inp"), vec![ne, n_expert], 0.0, DType::F32));
        tensors.push(make(
            w("ffn_gate_up_exps"),
            vec![ne, 2 * nff, n_expert],
            0.0,
            DType::Q8_0,
        ));
        tensors.push(make(
            w("ffn_down_exps"),
            vec![nff, ne, n_expert],
            0.0,
            DType::Q8_0,
        ));
        tensors.push(make(
            format!("blk.{l}.ffn_gate_inp.scale"),
            vec![ne],
            1.0,
            DType::F32,
        ));
        tensors.push(TensorSpec::new(
            format!("blk.{l}.ffn_down_exps.scale"),
            vec![n_expert],
            Fill::Exact(vec![0.7, 1.3, 0.9, 1.4]),
        ));
        tensors.push(TensorSpec::new(
            format!("blk.{l}.ffn_gate_up_exps.scale"),
            vec![n_expert],
            Fill::Exact(vec![1.2, 0.8, 1.5, 0.6]),
        ));
    }
    model.tensors = tensors;
    model
}

/// Dual-FFN `gemma4_moe` (with dense branch carried across the MoE cut and both `in_scale` and
/// `down_scale` sharded by band) produces identical tokens across 2 EP ranks on one device (`&[0, 0]`)
/// vs 1 rank (`&[0]`).
#[cfg(vulkan_backend)]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn ep_gemma4_moe_2_ranks_on_one_device_matches_1_rank() {
    let ec = EngineConfig::default();
    if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(
        ec.clone(),
    )))
    .is_none()
    {
        return;
    }
    let tmp = TempGguf::write("g4moe-ep", &gemma4_moe_ep_model());
    let model = crate::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(ec))
        .expect("load gemma4_moe");
    crate::seam::expert_parallel_guard(model.config()).expect("gemma4_moe accepted by EP");
    let prompt = [2u32, 5, 1, 9, 3, 7, 4, 8, 6, 10];
    let one_rank = model
        .generate_ep_ids(&[0], &prompt, 4, |_| {})
        .expect("1-rank ep gen");
    let two_ranks = model
        .generate_ep_ids(&[0, 0], &prompt, 4, |_| {})
        .expect("2-rank ep gen");
    assert_eq!(
        one_rank, two_ranks,
        "2-rank EP gemma4_moe diverged from 1 rank"
    );
}

/// Asymmetric MoE `gate_s != up_s` whose folded `down_scale = d * (u / g)` overflows `f32` must
/// return an explicit error rather than uploading `±inf`.
#[test]
fn moe_folded_scale_overflow_is_refused() {
    let n_expert = 4usize;
    let mut overflow = qwen3moe_model(DType::F32);
    overflow.tensors.extend([
        TensorSpec::new(
            "blk.0.ffn_gate_exps.scale",
            vec![n_expert],
            Fill::Exact(vec![1.0e-30, 1.0, 1.0, 1.0]),
        ),
        TensorSpec::new(
            "blk.0.ffn_up_exps.scale",
            vec![n_expert],
            Fill::Exact(vec![1.0e20, 1.0, 1.0, 1.0]),
        ),
    ]);
    let be = infr_cpu::CpuBackend::new();
    let (g, cfg) = open_synthetic("moe-scale-overflow", &overflow);
    let Err(err) = load_synthetic_weights(&be, &g, &cfg) else {
        panic!("overflowing d * (u / g) must be refused");
    };
    let msg = format!("{err:#}");
    assert!(
        msg.contains("overflows f32"),
        "expected overflow error, got: {msg}"
    );
}
