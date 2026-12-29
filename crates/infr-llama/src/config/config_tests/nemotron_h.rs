//! `config`'s tests of `nemotron_h.rs` (`nemotron_h` & `nemotron_h_moe` parsing/refusals).

use super::*;

fn nemotron_h_dense_fixture() -> SyntheticModel {
    // 3 layers: [0] Mamba-2, [1] Attention, [2] Dense FFN.
    let mut m = arch_fixture(
        "nemotron_h",
        &[
            ("block_count", 3),
            ("embedding_length", 16),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", 32),
            ("ssm.state_size", 8),
            ("ssm.time_step_rank", 4),
            ("ssm.group_count", 2),
            ("attention.key_length", 4),
            ("attention.value_length", 4),
        ],
    );
    m.meta.extend([
        (
            "nemotron_h.attention.head_count".into(),
            Meta::U32Arr(vec![0, 4, 0]),
        ),
        (
            "nemotron_h.attention.head_count_kv".into(),
            Meta::U32Arr(vec![0, 2, 0]),
        ),
        (
            "nemotron_h.feed_forward_length".into(),
            Meta::U32Arr(vec![0, 0, 24]),
        ),
        (
            "nemotron_h.attention.layer_norm_epsilon".into(),
            Meta::F32(1e-5),
        ),
    ]);
    let names = [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ssm_in.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_a",
        "blk.0.ssm_d",
        "blk.0.ssm_norm.weight",
        "blk.0.ssm_out.weight",
        "blk.1.attn_norm.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_output.weight",
        "blk.1.attn_output.bias",
        "blk.2.attn_norm.weight",
        "blk.2.ffn_up.weight",
        "blk.2.ffn_down.weight",
        "blk.2.ffn_up.bias",
        "blk.2.ffn_down.bias",
    ];
    m.tensors.extend(
        names
            .into_iter()
            .map(|n| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

fn nemotron_h_moe_fixture(with_latent: bool, n_nextn: usize) -> SyntheticModel {
    // 3 trunk layers ([0] Mamba-2, [1] Attention, [2] MoE) + n_nextn skipped NextN blocks.
    let n_trunk = 3;
    let n_all = n_trunk + n_nextn;
    let mut head_count = vec![0, 4, 0];
    let mut kv_count = vec![0, 2, 0];
    let mut ff_len = vec![0, 0, 12];
    let mut used = vec![0, 0, 2];
    for _ in 0..n_nextn {
        head_count.push(4);
        kv_count.push(2);
        ff_len.push(12);
        used.push(2);
    }
    let mut m = arch_fixture(
        "nemotron_h_moe",
        &[
            ("block_count", n_all as u32),
            ("embedding_length", 16),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", 32),
            ("ssm.state_size", 8),
            ("ssm.time_step_rank", 4),
            ("ssm.group_count", 2),
            ("attention.key_length", 4),
            ("attention.value_length", 4),
            ("expert_count", 4),
            ("expert_feed_forward_length", 6),
            ("expert_shared_feed_forward_length", 8),
        ],
    );
    m.meta.extend([
        (
            "nemotron_h_moe.attention.head_count".into(),
            Meta::U32Arr(head_count),
        ),
        (
            "nemotron_h_moe.attention.head_count_kv".into(),
            Meta::U32Arr(kv_count),
        ),
        (
            "nemotron_h_moe.feed_forward_length".into(),
            Meta::U32Arr(ff_len),
        ),
        (
            "nemotron_h_moe.expert_used_count".into(),
            Meta::U32Arr(used),
        ),
        (
            "nemotron_h_moe.attention.layer_norm_epsilon".into(),
            Meta::F32(1e-5),
        ),
        (
            "nemotron_h_moe.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        (
            "nemotron_h_moe.expert_weights_norm".into(),
            Meta::Bool(true),
        ),
        ("nemotron_h_moe.expert_weights_scale".into(), Meta::F32(2.5)),
    ]);
    if with_latent {
        m.meta
            .push(("nemotron_h_moe.moe_latent_size".into(), Meta::U32(8)));
    }
    if n_nextn > 0 {
        m.meta.push((
            "nemotron_h_moe.nextn_predict_layers".into(),
            Meta::U32(n_nextn as u32),
        ));
    }
    let mut names = vec![
        "output_norm.weight".to_string(),
        "output.weight".to_string(),
        "blk.0.attn_norm.weight".to_string(),
        "blk.0.ssm_in.weight".to_string(),
        "blk.0.ssm_conv1d.weight".to_string(),
        "blk.0.ssm_conv1d.bias".to_string(),
        "blk.0.ssm_dt.bias".to_string(),
        "blk.0.ssm_a".to_string(),
        "blk.0.ssm_d".to_string(),
        "blk.0.ssm_norm.weight".to_string(),
        "blk.0.ssm_out.weight".to_string(),
        "blk.1.attn_norm.weight".to_string(),
        "blk.1.attn_qkv.weight".to_string(),
        "blk.1.attn_output.weight".to_string(),
        "blk.2.attn_norm.weight".to_string(),
        "blk.2.ffn_gate_inp.weight".to_string(),
        "blk.2.exp_probs_b.bias".to_string(),
        "blk.2.ffn_up_exps.weight".to_string(),
        "blk.2.ffn_down_exps.weight".to_string(),
        "blk.2.ffn_up_shexp.weight".to_string(),
        "blk.2.ffn_down_shexp.weight".to_string(),
    ];
    if with_latent {
        names.push("blk.2.ffn_latent_down.weight".into());
        names.push("blk.2.ffn_latent_up.weight".into());
    }
    for l in n_trunk..n_all {
        names.push(format!("blk.{l}.nextn.eh_proj.weight"));
        names.push(format!("blk.{l}.attn_qkv.weight"));
    }
    m.tensors.extend(
        names
            .into_iter()
            .map(|n| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn nemotron_h_dense_parses_layer_roles_and_norm_eps_fallback() {
    let m = nemotron_h_dense_fixture();
    let cfg = config_from_fixture("nh-dense", &m).expect("nemotron_h dense parses");
    assert!(cfg.nemotron_h);
    assert!(!cfg.qk_norm && !cfg.permute_qk_neox && cfg.is_nope_layer(1));
    assert_eq!(cfg.rms_eps, 1e-5);
    assert_eq!(cfg.ffn_act, Some(Activation::ReluSquared));
    assert!(cfg.is_mamba2_layer(0) && cfg.is_recurrent_layer(0));
    assert!(cfg.is_nemotron_attn_layer(1) && !cfg.is_recurrent_layer(1));
    assert!(cfg.is_nemotron_ffn_layer(2) && !cfg.is_moe_layer(2));
    assert_eq!((cfg.n_head, cfg.n_kv, cfg.head_dim), (4, 2, 4));
    assert_eq!(cfg.mamba2_head_dim(), 8);
    assert_eq!(cfg.mamba2_in_proj_dim(), 2 * 32 + 2 * 2 * 8 + 4);
    assert_eq!(
        cfg.recurrent_state_elems(0),
        Some((3 * (32 + 2 * 2 * 8), 32 * 8))
    );
    assert!(cfg.has_unrewindable_state() && !cfg.can_truncate_to_depth());
}

#[test]
fn nemotron_h_moe_parses_latent_sigmoid_moe_and_skips_nextn() {
    let m = nemotron_h_moe_fixture(true, 1);
    let cfg = config_from_fixture("nh-moe", &m).expect("nemotron_h_moe parses");
    assert!(cfg.nemotron_h && cfg.is_moe_layer(2));
    assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (3, 1));
    assert_eq!(cfg.rms_eps, 1e-6);
    assert_eq!((cfg.moe_latent_size, cfg.moe_n_embd()), (8, 8));
    assert_eq!(cfg.shexp_ff, 8);
    let mc = cfg.moe.expect("moe");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 6));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && !mc.weight_before && mc.scale == 2.5);
}

#[test]
fn nemotron_h_refuses_missing_latent_pair_and_heterogeneous_moe() {
    let mut missing_up = nemotron_h_moe_fixture(true, 0);
    missing_up
        .tensors
        .retain(|t| t.name != "blk.2.ffn_latent_up.weight");
    let err = refusal(config_from_fixture("nh-no-latent-up", &missing_up));
    assert!(err.contains("ffn_latent_up.weight"), "{err}");

    let mut hetero = nemotron_h_moe_fixture(false, 0);
    for (k, v) in [
        ("nemotron_h_moe.block_count", Meta::U32(4)),
        (
            "nemotron_h_moe.attention.head_count",
            Meta::U32Arr(vec![0, 4, 0, 0]),
        ),
        (
            "nemotron_h_moe.attention.head_count_kv",
            Meta::U32Arr(vec![0, 2, 0, 0]),
        ),
        (
            "nemotron_h_moe.feed_forward_length",
            Meta::U32Arr(vec![0, 0, 12, 12]),
        ),
        (
            "nemotron_h_moe.expert_used_count",
            Meta::U32Arr(vec![0, 0, 2, 3]),
        ),
    ] {
        hetero.meta.retain(|(mk, _)| mk != k);
        hetero.meta.push((k.into(), v));
    }
    let err = refusal(config_from_fixture("nh-hetero-moe", &hetero));
    assert!(err.contains("heterogeneous"), "{err}");
}
