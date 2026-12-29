//! `config` tests for `bailingmoe3` (`bailingmoe3.rs`): KDA + NORM-RoPE MLA hybrid layout,
//! optional `q_lora_rank`, `kda.safe_gate` / `kda.gate_lower_bound`, dense lead + MoE + shared
//! expert width fallback, optional `rope.dimension_sections`, optional `output.weight`, skipped
//! NextN blocks, and metadata/tensor refusals.

use super::*;
use infr_core::graph::MoeGating;

#[expect(
    clippy::too_many_arguments,
    reason = "bailingmoe3 test fixture toggles KDA/MLA/MoE/NextN combinations"
)]
fn bailingmoe3_fixture(
    dense_lead: u32,
    q_lora_rank: Option<u32>,
    gating_func: Option<u8>,
    shared_count: u32,
    shared_ff: Option<u32>,
    gate_lower_bound: Option<f32>,
    with_output: bool,
    n_nextn: u32,
) -> SyntheticModel {
    let n_trunk = 3u32;
    let n_all = n_trunk + n_nextn;
    let mut head_count_kv = vec![0u32, 1u32, 0u32];
    head_count_kv.extend(std::iter::repeat_n(1u32, n_nextn as usize));

    let mut model = arch_fixture(
        "bailingmoe3",
        &[
            ("block_count", n_all),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("attention.key_length", 16),
            ("attention.key_length_mla", 12),
            ("attention.value_length_mla", 10),
            ("attention.kv_lora_rank", 8),
            ("rope.dimension_count", 4),
            ("ssm.conv_kernel", 4),
            ("kda.head_dim", 8),
            ("feed_forward_length", 48),
            ("leading_dense_block_count", dense_lead),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 24),
            ("expert_shared_count", shared_count),
        ],
    );
    model.meta.extend([
        (
            "bailingmoe3.attention.head_count_kv".into(),
            Meta::U32Arr(head_count_kv),
        ),
        (
            "bailingmoe3.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("bailingmoe3.rope.freq_base".into(), Meta::F32(1e4)),
        ("bailingmoe3.kda.safe_gate".into(), Meta::Bool(true)),
    ]);
    if let Some(qlr) = q_lora_rank {
        model
            .meta
            .push(("bailingmoe3.attention.q_lora_rank".into(), Meta::U32(qlr)));
    }
    if let Some(gf) = gating_func {
        model.meta.push((
            "bailingmoe3.expert_gating_func".into(),
            Meta::U32(u32::from(gf)),
        ));
    }
    if let Some(sff) = shared_ff {
        model.meta.push((
            "bailingmoe3.expert_shared_feed_forward_length".into(),
            Meta::U32(sff),
        ));
    }
    if let Some(lb) = gate_lower_bound {
        model
            .meta
            .push(("bailingmoe3.kda.gate_lower_bound".into(), Meta::F32(lb)));
    }
    if n_nextn > 0 {
        model.meta.push((
            "bailingmoe3.nextn_predict_layers".into(),
            Meta::U32(n_nextn),
        ));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
    ];
    if with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![32, 16],
            Fill::Rand(0.1),
        ));
    }

    let is_kda = [true, false, true];
    for (l, &kda) in is_kda.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![32], Fill::Gain));
        tensors.push(TensorSpec::new(p("ffn_norm.weight"), vec![32], Fill::Gain));
        tensors.push(TensorSpec::new(
            p("attn_output.weight"),
            vec![if kda { 32 } else { 40 }, 32],
            Fill::Rand(0.1),
        ));

        if kda {
            for (name, shape, fill) in [
                ("attn_q.weight", vec![32, 32], Fill::Rand(0.1)),
                ("attn_k.weight", vec![32, 32], Fill::Rand(0.1)),
                ("attn_v.weight", vec![32, 32], Fill::Rand(0.1)),
                ("ssm_conv1d_q.weight", vec![4, 1, 32, 1], Fill::Rand(0.1)),
                ("ssm_conv1d_k.weight", vec![4, 1, 32, 1], Fill::Rand(0.1)),
                ("ssm_conv1d_v.weight", vec![4, 1, 32, 1], Fill::Rand(0.1)),
                ("ssm_f_a.weight", vec![32, 32], Fill::Rand(0.1)),
                ("ssm_beta.weight", vec![32, 4], Fill::Rand(0.1)),
                ("ssm_a", vec![1, 4], Fill::Exact(vec![1.2, 1.4, 1.6, 1.8])),
                ("ssm_dt.bias", vec![32], Fill::Rand(0.05)),
                ("ssm_g_a.weight", vec![32, 32], Fill::Rand(0.1)),
                ("ssm_norm.weight", vec![8], Fill::Gain),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        } else {
            if let Some(qlr) = q_lora_rank.filter(|&r| r > 0) {
                let qlr = qlr as usize;
                tensors.push(TensorSpec::new(
                    p("attn_q_a.weight"),
                    vec![32, qlr],
                    Fill::Rand(0.1),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_q_a_norm.weight"),
                    vec![qlr],
                    Fill::Gain,
                ));
                tensors.push(TensorSpec::new(
                    p("attn_q_b.weight"),
                    vec![qlr, 48],
                    Fill::Rand(0.1),
                ));
            } else {
                tensors.push(TensorSpec::new(
                    p("attn_q.weight"),
                    vec![32, 48],
                    Fill::Rand(0.1),
                ));
            }
            for (name, shape, fill) in [
                ("attn_kv_a_mqa.weight", vec![32, 12], Fill::Rand(0.1)),
                ("attn_kv_a_norm.weight", vec![8], Fill::Gain),
                ("attn_k_b.weight", vec![8, 8, 4], Fill::Rand(0.1)),
                ("attn_v_b.weight", vec![8, 10, 4], Fill::Rand(0.1)),
                ("attn_gate.weight", vec![32, 4], Fill::Rand(0.1)),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }

        if l < dense_lead as usize {
            for (name, shape) in [
                ("ffn_gate.weight", vec![32, 48]),
                ("ffn_up.weight", vec![32, 48]),
                ("ffn_down.weight", vec![48, 32]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
        } else {
            let sff = shared_ff.unwrap_or_else(|| 24 * shared_count.max(1)) as usize;
            for (name, shape) in [
                ("ffn_gate_inp.weight", vec![32, 4]),
                ("exp_probs_b.bias", vec![4]),
                ("ffn_gate_exps.weight", vec![32, 24, 4]),
                ("ffn_up_exps.weight", vec![32, 24, 4]),
                ("ffn_down_exps.weight", vec![24, 32, 4]),
                ("ffn_gate_shexp.weight", vec![32, sff]),
                ("ffn_up_shexp.weight", vec![32, sff]),
                ("ffn_down_shexp.weight", vec![sff, 32]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
        }
    }

    for l in n_trunk..n_all {
        tensors.push(TensorSpec::new(
            format!("blk.{l}.nextn.eh_proj.weight"),
            vec![64, 32],
            Fill::Rand(0.1),
        ));
    }

    model.tensors = tensors;
    model
}

#[test]
fn bailingmoe3_parses_kda_mla_moe_shared_expert_nextn_and_mrope() {
    let model = bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(-5.0), true, 1);
    let cfg = config_from_fixture("bailingmoe3-ok", &model).expect("bailingmoe3 parses");
    assert!(cfg.bailingmoe3 && cfg.is_kda() && cfg.has_mla() && !cfg.is_lite);
    assert!(!cfg.qk_norm && !cfg.permute_qk_neox && cfg.q_lora_rank == 12);
    assert_eq!(cfg.kda_layers, vec![true, false, true]);
    assert_eq!(cfg.kda_head_dim, 8);
    assert_eq!(cfg.kda_gate_lower_bound, Some(-5.0));
    assert_eq!(cfg.head_k_mla, 8);
    assert_eq!(cfg.v_head_dim, 10);
    assert_eq!(cfg.qk_rope_dim, 4);
    assert_eq!(cfg.n_layer, 3);
    assert_eq!(cfg.n_layer_nextn, 1);
    assert_eq!(cfg.n_layer_dense_lead, 1);
    assert_eq!(cfg.shexp_ff, 40);
    assert!(!cfg.is_nope_layer(1));
    let mc = cfg.moe.expect("bailingmoe3 MoE");
    assert_eq!(mc.gating, MoeGating::Sigmoid);
    assert!(!mc.norm_w);

    // Lite MLA (no q_lora_rank), all-MoE (no feed_forward_length), fallback shexp, tied
    // output.weight, absent kda.safe_gate, and VL M-RoPE sections `[1, 1, 0, 0]`.
    let mut lite = bailingmoe3_fixture(0, None, Some(1), 2, None, Some(-3.5), false, 0);
    lite.meta.retain(|(k, _)| {
        k != "bailingmoe3.feed_forward_length" && k != "bailingmoe3.kda.safe_gate"
    });
    lite.meta.push((
        "bailingmoe3.rope.dimension_sections".into(),
        Meta::U32Arr(vec![1, 1, 0, 0]),
    ));
    let cfg_lite = config_from_fixture("bailingmoe3-lite", &lite).expect("lite bailingmoe3 parses");
    assert!(cfg_lite.is_lite && cfg_lite.q_lora_rank == 0);
    assert_eq!(cfg_lite.shexp_ff, 48);
    assert_eq!(cfg_lite.rope_sections, [1, 1, 0, 0]);
    assert_eq!(cfg_lite.moe.expect("MoE").gating, MoeGating::Softmax);
}

#[test]
fn bailingmoe3_refuses_invalid_metadata_and_mismatched_tensors() {
    // Missing `kda.gate_lower_bound`.
    let no_lb = bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), None, true, 0);
    let err_no_lb = config_from_fixture("bm3-no-lb", &no_lb)
        .expect_err("missing gate_lower_bound must fail")
        .to_string();
    assert!(err_no_lb.contains("kda.gate_lower_bound"), "{err_no_lb}");

    // Non-negative `kda.gate_lower_bound`.
    let bad_lb = bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(0.0), true, 0);
    let err_bad_lb = config_from_fixture("bm3-bad-lb", &bad_lb)
        .expect_err("non-negative gate_lower_bound must fail")
        .to_string();
    assert!(
        err_bad_lb.contains("kda.gate_lower_bound") && err_bad_lb.contains("negative"),
        "{err_bad_lb}"
    );

    // `kda.safe_gate = false`.
    let mut unsafe_gate =
        bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(-5.0), true, 0);
    unsafe_gate
        .meta
        .retain(|(k, _)| k != "bailingmoe3.kda.safe_gate");
    unsafe_gate
        .meta
        .push(("bailingmoe3.kda.safe_gate".into(), Meta::Bool(false)));
    let err_sg = config_from_fixture("bm3-unsafe-gate", &unsafe_gate)
        .expect_err("kda.safe_gate = false must fail")
        .to_string();
    assert!(err_sg.contains("kda.safe_gate"), "{err_sg}");

    // Missing `leading_dense_block_count`.
    let mut no_dense_lead =
        bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(-5.0), true, 0);
    no_dense_lead
        .meta
        .retain(|(k, _)| k != "bailingmoe3.leading_dense_block_count");
    let err_dl = config_from_fixture("bm3-no-dl", &no_dense_lead)
        .expect_err("missing leading_dense_block_count must fail")
        .to_string();
    assert!(err_dl.contains("leading_dense_block_count"), "{err_dl}");

    // Missing `expert_gating_func`.
    let no_gf = bailingmoe3_fixture(1, Some(12), None, 1, Some(40), Some(-5.0), true, 0);
    let err_gf = config_from_fixture("bm3-no-gf", &no_gf)
        .expect_err("missing expert_gating_func must fail")
        .to_string();
    assert!(err_gf.contains("expert_gating_func"), "{err_gf}");

    // Group-limited routing > 1.
    let mut grouped = bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(-5.0), true, 0);
    grouped
        .meta
        .push(("bailingmoe3.expert_group_count".into(), Meta::U32(2)));
    let err_grp = config_from_fixture("bm3-grp", &grouped)
        .expect_err("expert_group_count > 1 must fail")
        .to_string();
    assert!(err_grp.contains("expert_group_count"), "{err_grp}");

    // Fourth-stream non-zero M-RoPE section (and mismatched sum vs rope_dim).
    let mut bad_sec = bailingmoe3_fixture(0, None, Some(2), 1, Some(24), Some(-5.0), true, 0);
    bad_sec.meta.push((
        "bailingmoe3.rope.dimension_sections".into(),
        Meta::U32Arr(vec![1, 1, 0, 1]),
    ));
    let err_sec = config_from_fixture("bm3-sec", &bad_sec)
        .expect_err("non-zero 4th rope section must fail")
        .to_string();
    assert!(err_sec.contains("rope.dimension_sections"), "{err_sec}");

    // Forbidden `ssm_f_b.weight` on KDA layer.
    let mut with_fb = bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(-5.0), true, 0);
    with_fb.tensors.push(TensorSpec::new(
        "blk.0.ssm_f_b.weight",
        vec![8, 32],
        Fill::Rand(0.1),
    ));
    let err_fb = config_from_fixture("bm3-fb", &with_fb)
        .expect_err("ssm_f_b on bailingmoe3 must fail")
        .to_string();
    assert!(err_fb.contains("ssm_f_b.weight"), "{err_fb}");

    // Missing `attn_gate.weight` on MLA layer.
    let mut no_gate = bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(-5.0), true, 0);
    no_gate
        .tensors
        .retain(|t| t.name != "blk.1.attn_gate.weight");
    let err_gate = config_from_fixture("bm3-no-gate", &no_gate)
        .expect_err("missing MLA attn_gate.weight must fail")
        .to_string();
    assert!(err_gate.contains("blk.1.attn_gate.weight"), "{err_gate}");

    // Extra unexpected tensor.
    let mut extra = bailingmoe3_fixture(1, Some(12), Some(2), 1, Some(40), Some(-5.0), true, 0);
    extra.tensors.push(TensorSpec::new(
        "blk.1.attn_sinks.weight",
        vec![4],
        Fill::Rand(0.1),
    ));
    let err_extra = config_from_fixture("bm3-extra", &extra)
        .expect_err("unexpected tensor must fail")
        .to_string();
    assert!(err_extra.contains("attn_sinks.weight"), "{err_extra}");
}
