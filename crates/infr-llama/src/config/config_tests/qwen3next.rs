//! `config` and `wshape` tests for `qwen3next` (`Qwen3-Next-80B-A3B`).

use super::*;
use crate::seam::wshape::check_weight_shape;
use infr_core::WeightSource;

const ARCH: &str = crate::arch::QWEN3NEXT;

fn mk(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn qwen3next_base_keys() -> Vec<(&'static str, u32)> {
    vec![
        ("block_count", 4),
        ("embedding_length", 64),
        ("feed_forward_length", 96),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 16),
        ("attention.value_length", 16),
        ("rope.dimension_count", 8),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 8),
        ("ssm.inner_size", 32),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 32),
        ("expert_shared_feed_forward_length", 48),
    ]
}

fn qwen3next_tensor_names(
    n_layer: usize,
    interval: usize,
    legacy_ssm_in: bool,
    fused_exps: bool,
    with_output: bool,
) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into()];
    if with_output {
        names.push("output.weight".into());
    }
    for l in 0..n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        names.push(p("attn_norm.weight"));
        names.push(p("post_attention_norm.weight"));
        if (l + 1).is_multiple_of(interval) {
            for n in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ] {
                names.push(p(n));
            }
        } else {
            if legacy_ssm_in {
                names.push(p("ssm_in.weight"));
            } else {
                names.push(p("attn_qkv.weight"));
                names.push(p("attn_gate.weight"));
            }
            for n in [
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_ba.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                names.push(p(n));
            }
        }
        names.push(p("ffn_gate_inp.weight"));
        names.push(p("ffn_down_exps.weight"));
        if fused_exps {
            names.push(p("ffn_gate_up_exps.weight"));
        } else {
            names.push(p("ffn_gate_exps.weight"));
            names.push(p("ffn_up_exps.weight"));
        }
        for n in [
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            names.push(p(n));
        }
    }
    names
}

fn qwen3next_fixture(
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture(ARCH, keys);
    if let Some(eps) = rms_eps {
        m.meta
            .push((mk("attention.layer_norm_rms_epsilon"), Meta::F32(eps)));
    }
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

fn qwen3next_full_shape_model(legacy_ssm_in: bool, fused_exps: bool) -> SyntheticModel {
    const NE: usize = 32;
    const VOCAB: usize = 48;
    const N_HEAD: usize = 4;
    const N_KV: usize = 2;
    const HD: usize = 16;
    const ROPE_DIM: usize = 8;
    const D_CONV: usize = 4;
    const D_STATE: usize = 8;
    const N_GROUP: usize = 2;
    const DT_RANK: usize = 4;
    const D_INNER: usize = D_STATE * DT_RANK; // 32
    const CC: usize = D_INNER + 2 * N_GROUP * D_STATE; // 64
    const N_EXP: usize = 4;
    const N_USED: usize = 2;
    const N_FF_EXP: usize = 16;
    const SHEXP_FF: usize = 24;

    let meta = vec![
        ("general.architecture".into(), Meta::Str(ARCH.into())),
        (mk("block_count"), Meta::U32(4)),
        (mk("embedding_length"), Meta::U32(NE as u32)),
        (mk("attention.head_count"), Meta::U32(N_HEAD as u32)),
        (mk("attention.head_count_kv"), Meta::U32(N_KV as u32)),
        (mk("attention.key_length"), Meta::U32(HD as u32)),
        (mk("attention.value_length"), Meta::U32(HD as u32)),
        (mk("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (mk("rope.dimension_count"), Meta::U32(ROPE_DIM as u32)),
        (mk("rope.freq_base"), Meta::F32(10_000_000.0)),
        (mk("ssm.conv_kernel"), Meta::U32(D_CONV as u32)),
        (mk("ssm.state_size"), Meta::U32(D_STATE as u32)),
        (mk("ssm.inner_size"), Meta::U32(D_INNER as u32)),
        (mk("ssm.group_count"), Meta::U32(N_GROUP as u32)),
        (mk("ssm.time_step_rank"), Meta::U32(DT_RANK as u32)),
        (mk("expert_count"), Meta::U32(N_EXP as u32)),
        (mk("expert_used_count"), Meta::U32(N_USED as u32)),
        (
            mk("expert_feed_forward_length"),
            Meta::U32Arr(vec![N_FF_EXP as u32; 4]),
        ),
        (
            mk("expert_shared_feed_forward_length"),
            Meta::U32(SHEXP_FF as u32),
        ),
    ];
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.2)),
        TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
    ];
    for l in 0..4 {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![NE], Fill::Gain));
        tensors.push(TensorSpec::new(
            p("post_attention_norm.weight"),
            vec![NE],
            Fill::Gain,
        ));
        if (l + 1) % 4 == 0 {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![NE, 2 * N_HEAD * HD],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![NE, N_KV * HD],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![NE, N_KV * HD],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("attn_output.weight"),
                vec![N_HEAD * HD, NE],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("attn_q_norm.weight"),
                vec![HD],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("attn_k_norm.weight"),
                vec![HD],
                Fill::Gain,
            ));
        } else {
            if legacy_ssm_in {
                tensors.push(TensorSpec::new(
                    p("ssm_in.weight"),
                    vec![NE, 2 * N_GROUP * D_STATE + 2 * D_INNER],
                    Fill::Rand(0.2),
                ));
            } else {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.weight"),
                    vec![NE, CC],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_gate.weight"),
                    vec![NE, D_INNER],
                    Fill::Rand(0.2),
                ));
            }
            tensors.push(TensorSpec::new(
                p("ssm_conv1d.weight"),
                vec![D_CONV, CC],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_dt.bias"),
                vec![DT_RANK],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_a"),
                vec![DT_RANK],
                Fill::Exact(vec![-0.5; DT_RANK]),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_ba.weight"),
                vec![NE, 2 * DT_RANK],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("ssm_norm.weight"),
                vec![D_STATE],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("ssm_out.weight"),
                vec![D_INNER, NE],
                Fill::Rand(0.2),
            ));
        }
        tensors.push(TensorSpec::new(
            p("ffn_gate_inp.weight"),
            vec![NE, N_EXP],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_exps.weight"),
            vec![N_FF_EXP, NE, N_EXP],
            Fill::Rand(0.2),
        ));
        if fused_exps {
            tensors.push(TensorSpec::new(
                p("ffn_gate_up_exps.weight"),
                vec![NE, 2 * N_FF_EXP, N_EXP],
                Fill::Rand(0.2),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("ffn_gate_exps.weight"),
                vec![NE, N_FF_EXP, N_EXP],
                Fill::Rand(0.2),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_up_exps.weight"),
                vec![NE, N_FF_EXP, N_EXP],
                Fill::Rand(0.2),
            ));
        }
        tensors.push(TensorSpec::new(
            p("ffn_gate_inp_shexp.weight"),
            vec![NE],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_gate_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up_shexp.weight"),
            vec![NE, SHEXP_FF],
            Fill::Rand(0.2),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down_shexp.weight"),
            vec![SHEXP_FF, NE],
            Fill::Rand(0.2),
        ));
    }
    SyntheticModel { meta, tensors }
}

#[test]
fn qwen3next_parses_without_dimension_sections_and_keeps_qwen35_gate_off() {
    let names = qwen3next_tensor_names(4, 4, false, false, true);
    let cfg = config_from_fixture(
        "q3n-parse",
        &qwen3next_fixture(&qwen3next_base_keys(), Some(1e-6), &names),
    )
    .expect("qwen3next fixture must parse");
    assert!(cfg.qwen3next && !cfg.qwen35);
    assert!(cfg.qk_norm && cfg.attn_out_gate && cfg.shexp_gated);
    assert!(!cfg.permute_qk_neox && !cfg.sandwich_norm);
    assert_eq!(cfg.rope_sections, [0; 4]);
    assert_eq!((cfg.n_layer, cfg.full_attn_interval, cfg.n_kv), (4, 4, 2));
    assert_eq!((cfg.head_dim, cfg.rope_dim), (16, 8));
    assert_eq!((cfg.shexp_ff, cfg.ssm_n_group, cfg.ssm_dt_rank), (48, 2, 4));
    assert!(cfg.is_qwen3next_delta_layer(0) && !cfg.is_qwen3next_attn_layer(0));
    assert!(cfg.is_qwen3next_attn_layer(3) && !cfg.is_qwen3next_delta_layer(3));
    assert!(cfg.is_recurrent_layer(0) && !cfg.is_recurrent_layer(3));
    assert!(!cfg.is_qwen35_delta_layer(0) && !cfg.is_qwen35_attn_layer(3));
    let mc = cfg.moe.expect("qwen3next is MoE");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 32));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w && !mc.weight_before && mc.scale == 1.0);
}

#[test]
fn qwen3next_falls_back_expert_and_shared_widths_from_n_ff() {
    let mut keys = qwen3next_base_keys();
    keys.retain(|(k, _)| {
        *k != "expert_feed_forward_length" && *k != "expert_shared_feed_forward_length"
    });
    let names = qwen3next_tensor_names(4, 4, false, false, true);
    let cfg = config_from_fixture(
        "q3n-fallback",
        &qwen3next_fixture(&keys, Some(1e-6), &names),
    )
    .expect("fallback from feed_forward_length must parse");
    assert_eq!(cfg.moe.expect("moe").n_ff_exp, 96 / 2);
    assert_eq!(cfg.shexp_ff, 96);
}

#[test]
fn qwen3next_validates_all_tensor_shapes_for_modern_and_legacy_spellings() {
    for (tag, legacy, fused) in [
        ("q3n-shapes-modern-split", false, false),
        ("q3n-shapes-legacy-fused", true, true),
    ] {
        let model = qwen3next_full_shape_model(legacy, fused);
        let tmp = TempGguf::write(tag, &model);
        let g = Gguf::open(tmp.path()).expect("open");
        let cfg = Config::from_gguf(&g).expect("parse");
        for t in g.tensors() {
            check_weight_shape(&cfg, &t.name, &t.shape)
                .unwrap_or_else(|e| panic!("{tag}: {}: {e}", t.name));
        }
    }
}

#[test]
fn qwen3next_skips_nextn_blocks_and_refuses_bad_hparams_or_tensors() {
    let mut names = qwen3next_tensor_names(4, 4, false, true, false);
    for extra in [
        "blk.4.attn_norm.weight",
        "blk.4.nextn.eh_proj.weight",
        "blk.4.nextn.enorm.weight",
        "blk.5.attn_norm.weight",
        "nextn.embed_tokens.weight",
    ] {
        names.push(extra.into());
    }
    let mut with_mtp = qwen3next_fixture(&qwen3next_base_keys(), Some(1e-6), &names);
    with_mtp
        .meta
        .retain(|(k, _)| k != &mk("block_count") && k != &mk("feed_forward_length"));
    with_mtp.meta.push((mk("block_count"), Meta::U32(6)));
    with_mtp
        .meta
        .push((mk("nextn_predict_layers"), Meta::U32(2)));
    with_mtp.meta.push((
        mk("attention.recurrent_layers"),
        Meta::BoolArr(vec![true, true, true, false, false, false]),
    ));
    let mtp_cfg = config_from_fixture("q3n-mtp", &with_mtp).expect("inline NextN skips");
    assert_eq!((mtp_cfg.n_layer, mtp_cfg.n_layer_nextn), (4, 2));

    // Missing rms_eps is refused.
    let no_eps = qwen3next_fixture(
        &qwen3next_base_keys(),
        None,
        &qwen3next_tensor_names(4, 4, false, false, true),
    );
    assert!(
        refusal(config_from_fixture("q3n-no-eps", &no_eps))
            .contains("attention.layer_norm_rms_epsilon missing")
    );

    // dt_rank not divisible by group_count is refused.
    let mut bad_heads = qwen3next_base_keys();
    bad_heads.retain(|(k, _)| *k != "ssm.group_count" && *k != "ssm.time_step_rank");
    bad_heads.extend([("ssm.group_count", 3), ("ssm.time_step_rank", 4)]);
    let bad_heads_m = qwen3next_fixture(
        &bad_heads,
        Some(1e-6),
        &qwen3next_tensor_names(4, 4, false, false, true),
    );
    assert!(
        refusal(config_from_fixture("q3n-bad-heads", &bad_heads_m))
            .contains("must be a multiple of")
    );

    // Non-periodic attention.recurrent_layers is refused.
    let mut bad_recr = qwen3next_fixture(
        &qwen3next_base_keys(),
        Some(1e-6),
        &qwen3next_tensor_names(4, 4, false, false, true),
    );
    bad_recr.meta.push((
        mk("attention.recurrent_layers"),
        Meta::BoolArr(vec![true, false, true, false]),
    ));
    assert!(
        refusal(config_from_fixture("q3n-bad-recr", &bad_recr))
            .contains("infr places qwen3next layers by full_attention_interval")
    );

    // qwen35-style ssm_alpha/ssm_beta instead of ssm_ba are refused.
    let mut bad_ssm = qwen3next_tensor_names(4, 4, false, false, true);
    bad_ssm.retain(|n| n != "blk.0.ssm_ba.weight");
    bad_ssm.push("blk.0.ssm_alpha.weight".into());
    bad_ssm.push("blk.0.ssm_beta.weight".into());
    let bad_ssm_m = qwen3next_fixture(&qwen3next_base_keys(), Some(1e-6), &bad_ssm);
    assert!(
        refusal(config_from_fixture("q3n-q35-ssm", &bad_ssm_m))
            .contains("blk.0.ssm_ba.weight is missing")
    );

    // Mixing ssm_in and attn_qkv on the same layer is refused.
    let mut mixed_in = qwen3next_tensor_names(4, 4, false, false, true);
    mixed_in.push("blk.0.ssm_in.weight".into());
    let mixed_in_m = qwen3next_fixture(&qwen3next_base_keys(), Some(1e-6), &mixed_in);
    assert!(refusal(config_from_fixture("q3n-mixed-in", &mixed_in_m)).contains("cannot appear"));

    // `.scale` weight scale and QKV biases are refused.
    let mut scaled_names = qwen3next_tensor_names(4, 4, false, false, true);
    scaled_names.push("blk.0.ssm_ba.scale".into());
    let scaled_m = qwen3next_fixture(&qwen3next_base_keys(), Some(1e-6), &scaled_names);
    assert!(refusal(config_from_fixture("q3n-scale", &scaled_m)).contains(".scale"));

    let mut bias_names = qwen3next_tensor_names(4, 4, false, false, true);
    bias_names.push("blk.3.attn_q.bias".into());
    let bias_m = qwen3next_fixture(&qwen3next_base_keys(), Some(1e-6), &bias_names);
    assert!(
        refusal(config_from_fixture("q3n-qkv-bias", &bias_m))
            .contains("carries attention projection biases")
    );
}
