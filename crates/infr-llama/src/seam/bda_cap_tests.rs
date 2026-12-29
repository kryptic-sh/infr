use super::{
    BDA_ELEMENT_UNIT_MAX, Config, DType, check_bda_dense_chunk_cap, check_bda_element_cap,
    chunk_covered_dense_tensor, dense_multi_gpu_guard, dense_shape_dims, expert_parallel_guard,
    tp_guard, tp_weight_role,
};

#[test]
fn dsv4_3d_attn_output_a_is_checked_as_dense_weight() {
    let cfg = Config {
        deepseek4: true,
        ..Default::default()
    };
    // 3-D GGUF layout `[rows, o_lora_rank, o_group_count]` -> `(in_f = 256, out_f = 128 * 8 = 1024)`.
    let dims = dense_shape_dims(
        &cfg,
        "blk.0.attn_output_a.weight",
        DType::Q4K,
        &[256, 128, 8],
        256 * 128 * 8,
    );
    assert_eq!(dims, Some((256, 1024)));

    let (in_f, out_f) = dims.unwrap();
    // Minimum element cap for in_f = 256 is 64 * 256 + 1 = 16385.
    let mut vk = infr_core::config::VulkanCfg {
        bda_chunk_elems: Some(16384),
        ..Default::default()
    };
    let err = check_bda_dense_chunk_cap("blk.0.attn_output_a.weight", DType::Q4K, in_f, out_f, &vk)
        .expect_err("too-small cap on 3-D DSV4 attn_output_a must be refused");
    let text = err.to_string();
    assert!(text.contains("blk.0.attn_output_a.weight"), "{text}");
    assert!(text.contains("kernels.vulkan.bda_chunk_elems"), "{text}");
    assert!(text.contains("16385"), "{text}");

    vk.bda_chunk_elems = Some(16385);
    check_bda_dense_chunk_cap("blk.0.attn_output_a.weight", DType::Q4K, in_f, out_f, &vk)
        .expect("exact minimum cap on 3-D DSV4 attn_output_a must pass");

    // Non-DSV4 3-D tensors (e.g. MoE expert banks) remain excluded from dense chunk checks.
    assert_eq!(
        dense_shape_dims(
            &cfg,
            "blk.0.ffn_up_exps.weight",
            DType::Q4K,
            &[256, 128, 8],
            256 * 128 * 8,
        ),
        None
    );
}

#[test]
fn dense_chunk_cap_refuses_too_small_caps_at_load_and_accepts_valid() {
    // Covers BOTH lm_head/embed AND ordinary per-layer dense weights (a lowered cap reaches
    // every dense weight).
    let mut vk = infr_core::config::VulkanCfg::default();
    for name in [
        "output.weight",
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_down.weight",
    ] {
        // Default caps accept normal dense weights.
        check_bda_dense_chunk_cap(name, DType::Q4K, 1024, 4096, &vk)
            .expect("default caps must pass");
    }

    // Element cap below 64 * in_f + 1 (= 65537) is refused with an error naming the config key
    // and the minimum required value.
    vk.bda_chunk_elems = Some(65536);
    for name in ["output.weight", "blk.0.ffn_down.weight"] {
        let err = check_bda_dense_chunk_cap(name, DType::Q4K, 1024, 4096, &vk)
            .expect_err("cap below 64-row element minimum must be refused");
        let text = err.to_string();
        assert!(text.contains(name), "{text}");
        assert!(text.contains("kernels.vulkan.bda_chunk_elems"), "{text}");
        assert!(text.contains("65537"), "{text}");
    }
    vk.bda_chunk_elems = Some(65537);
    for name in ["output.weight", "blk.0.ffn_down.weight"] {
        check_bda_dense_chunk_cap(name, DType::Q4K, 1024, 4096, &vk)
            .expect("exact minimum element cap must pass");
    }

    // Byte cap below 64 * row_bytes + 1 (Q4K in_f=1024 -> row_bytes=576 -> min=36865) is
    // refused with an error naming `kernels.vulkan.bda_chunk_bytes` and `36865`.
    vk.bda_chunk_elems = None;
    vk.bda_chunk_bytes = Some(36864);
    let err = check_bda_dense_chunk_cap("blk.0.attn_q.weight", DType::Q4K, 1024, 4096, &vk)
        .expect_err("cap below 64-row byte minimum must be refused");
    let text = err.to_string();
    assert!(text.contains("blk.0.attn_q.weight"), "{text}");
    assert!(text.contains("kernels.vulkan.bda_chunk_bytes"), "{text}");
    assert!(text.contains("36865"), "{text}");

    vk.bda_chunk_bytes = Some(36865);
    check_bda_dense_chunk_cap("blk.0.attn_q.weight", DType::Q4K, 1024, 4096, &vk)
        .expect("exact minimum byte cap must pass");

    // Native EXL3 trellis weights are not row-block GEMVs and are exempted.
    vk.bda_chunk_bytes = Some(2);
    check_bda_dense_chunk_cap("blk.0.attn_q.weight", DType::Exl3, 1024, 4096, &vk)
        .expect("native EXL3 trellis must pass");
}

#[test]
fn chunk_covered_names_are_exactly_lm_head_and_embed() {
    // Only the output projection / embedding tables (chunk-covered, issue #77) may exceed the
    // element cap — the binder skips check_bda_element_cap for exactly these.
    for n in [
        "output.weight",
        "token_embd.weight",
        "per_layer_token_embd.weight",
    ] {
        assert!(chunk_covered_dense_tensor(n), "{n} must be chunk-covered");
    }
    // A per-layer projection / norm / bias is NOT — it keeps the loud whole-tensor element cap
    // (and never breaches anyway: its element count is orders of magnitude under 2^32).
    for n in [
        "blk.0.attn_q.weight",
        "blk.10.ffn_down.weight",
        "output_norm.weight",
        "blk.0.ffn_gate_exps.weight",
    ] {
        assert!(!chunk_covered_dense_tensor(n), "{n} must stay capped");
    }
}

#[test]
fn element_cap_accepts_realistic_and_boundary_below() {
    // A big-but-real per-expert slice (2112 * 5120 ≈ 10.8M elems) and the last legal count
    // both pass — model reality stays well under the cap.
    check_bda_element_cap(
        "blk.0.ffn_gate_exps.weight",
        "per-expert slice",
        2112 * 5120,
    )
    .expect("realistic expert slice must pass");
    check_bda_element_cap("t", "tensor", BDA_ELEMENT_UNIT_MAX - 1)
        .expect("2^32 - 1 elements is the last legal count");
}

#[test]
fn element_cap_rejects_at_and_above_2p32() {
    // At the cap and above it fail LOUDLY (u32 index would wrap) rather than corrupt output.
    assert!(check_bda_element_cap("t", "tensor", BDA_ELEMENT_UNIT_MAX).is_err());
    assert!(check_bda_element_cap("t", "per-expert slice", BDA_ELEMENT_UNIT_MAX + 7).is_err());
}

#[test]
fn element_cap_resident_expert_bank_uses_per_slice() {
    // A RESIDENT stacked expert bank whose WHOLE-bank element count clears 2^32 but whose
    // per-expert slice stays legal: the binder's `moe_role_of(name)` branch checks the
    // per-expert slice (arena kernels index `arena + expert * stride`), NOT the whole bank —
    // the same relaxation the paged path already made. This is the invariant that branch relies
    // on, and the flag-off resident id kernels that once forced the conservative whole-bank
    // count are gone (weights are u64 BDA-addressed only).
    let n_expert = 512usize;
    let slice = 9_000_000usize; // < 2^32
    let whole = n_expert * slice; // 4.608e9 > 2^32
    assert!(whole > BDA_ELEMENT_UNIT_MAX && slice < BDA_ELEMENT_UNIT_MAX);
    // A WHOLE-bank cap would (wrongly) reject this legal resident bank...
    assert!(check_bda_element_cap("blk.0.ffn_up_exps.weight", "tensor", whole).is_err());
    // ...but the per-expert-slice cap the resident-bank path applies accepts it.
    check_bda_element_cap(
        "blk.0.ffn_up_exps.weight",
        "per-expert slice",
        whole / n_expert,
    )
    .expect("resident expert bank per-slice must pass");
}

/// Tensor parallelism shards projection MATRICES only. qwen2's q/k/v biases share their
/// projection's name but are 1-D, so classifying them as column-parallel sent them to the
/// row slicer and failed with a slice-geometry error; they are replicated, and a model that
/// has them is refused up front by name.
#[test]
fn tp_shards_projection_weights_and_refuses_qkv_biases() {
    let cfg = Config {
        n_layer: 1,
        n_head: 2,
        head_dim: 4,
        n_embd: 8,
        n_ff: 16,
        qkv_bias: true,
        ..Default::default()
    };
    assert!(matches!(
        tp_weight_role("blk.0.attn_q.weight", &cfg),
        Some((infr_vulkan::TpRole::Column, 8))
    ));
    assert!(matches!(
        tp_weight_role("blk.0.attn_output.weight", &cfg),
        Some((infr_vulkan::TpRole::Row, 8))
    ));
    for bias in [
        "blk.0.attn_q.bias",
        "blk.0.attn_k.bias",
        "blk.0.attn_v.bias",
    ] {
        assert!(
            tp_weight_role(bias, &cfg).is_none(),
            "{bias} must be replicated"
        );
    }
    let err = tp_guard(&cfg).expect_err("q/k/v biases must be refused under TP");
    assert!(
        err.to_string()
            .starts_with("INFR_TENSOR_PARALLEL does not support attention q/k/v projection biases"),
        "{err}"
    );
    tp_guard(&Config {
        qkv_bias: false,
        ..cfg
    })
    .expect("a bias-free model is not refused");
}

/// A dense model with an attention temperature (Ministral 3) is refused under tensor parallelism
/// before a device opens: the lowering would fail only once a position passes the floor scale.
/// Pipeline mode passes the op through, so the shared dense guard lets it in.
#[test]
fn tensor_parallel_refuses_an_attention_temperature_by_name() {
    let cfg = Config {
        attn_temp_scale: 0.1,
        attn_temp_floor_scale: 16_384,
        ..Default::default()
    };
    dense_multi_gpu_guard(&cfg, "INFR_PIPELINE").expect("pipeline mode is not refused");
    let err = tp_guard(&cfg)
        .expect_err("a temperature must be refused under TP")
        .to_string();
    assert!(
        err.starts_with("INFR_TENSOR_PARALLEL does not support an attention temperature"),
        "{err}"
    );
}

/// gpt-oss's biases are not split with the experts or banded with the projections, so expert,
/// tensor and pipeline parallelism each refuse it by name before any device is opened.
#[test]
fn multi_gpu_refuses_gpt_oss_by_name() {
    let cfg = Config {
        gpt_oss: true,
        moe: Some(crate::MoeConfig {
            n_expert: 4,
            n_used: 1,
            n_ff_exp: 16,
            scale: 1.0,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        }),
        ..Default::default()
    };
    let ep = expert_parallel_guard(&cfg)
        .expect_err("expert parallelism must refuse gpt-oss")
        .to_string();
    assert!(ep.contains("does not support gpt-oss"), "{ep}");
    for label in ["INFR_TENSOR_PARALLEL", "INFR_PIPELINE"] {
        let err = dense_multi_gpu_guard(&cfg, label)
            .expect_err("the dense multi-GPU paths must refuse gpt-oss")
            .to_string();
        assert!(
            err.starts_with(&format!("{label} does not support gpt-oss")),
            "{err}"
        );
    }
}

/// gemma4 MoE is accepted by expert parallelism (dual FFN carries its dense branch across the MoE
/// cut and shards its per-expert scales); diffusion-gemma remains refused.
#[test]
fn expert_parallel_accepts_gemma4_moe_and_refuses_diffusion_gemma() {
    let moe = crate::MoeConfig {
        n_expert: 4,
        n_used: 1,
        n_ff_exp: 16,
        scale: 1.0,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    };
    let qwen3moe = Config {
        n_layer: 1,
        moe: Some(moe),
        ..Default::default()
    };
    expert_parallel_guard(&qwen3moe).expect("routed-only MoE is EP's own case");
    let gemma4_moe = Config {
        gemma4_moe: true,
        ..qwen3moe.clone()
    };
    expert_parallel_guard(&gemma4_moe).expect("gemma4 MoE is accepted by EP");
    let diffusion_gemma = Config {
        diffusion_gemma: true,
        ..qwen3moe
    };
    let err = expert_parallel_guard(&diffusion_gemma).expect_err("diffusion-gemma must be refused");
    assert!(
        err.to_string()
            .starts_with("INFR_EXPERT_PARALLEL does not support diffusion-gemma"),
        "{err}"
    );
}

#[test]
fn tp_pipeline_cap_exempts_chunk_covered_enforces_others() {
    // The TP and pipeline binders gate the whole-tensor cap on `!chunk_covered_dense_tensor`
    // (mirroring EP/resident) — model that exact decision: a >= 2^32-element lm_head / embedding
    // table is EXEMPT (dispatch-chunked reads), a normal huge non-chunk-covered tensor is caught.
    let over_cap = BDA_ELEMENT_UNIT_MAX + 1;
    for chunked in [
        "output.weight",
        "token_embd.weight",
        "per_layer_token_embd.weight",
    ] {
        assert!(chunk_covered_dense_tensor(chunked));
        // The binder's gate: `if !chunk_covered_dense_tensor(name) { check_bda_element_cap(..) }`
        // — chunk-covered means the cap is SKIPPED, so an over-cap table binds fine.
        if !chunk_covered_dense_tensor(chunked) {
            check_bda_element_cap(chunked, "tensor", over_cap).expect("unreachable");
        }
    }
    // A normal (non-chunk-covered) tensor over the cap is still rejected loudly under both.
    assert!(!chunk_covered_dense_tensor("blk.0.attn_q.weight"));
    assert!(check_bda_element_cap("blk.0.attn_q.weight", "tensor", over_cap).is_err());
}
