//! `config`'s tests of `ernie.rs`.

use super::*;

/// The `ernie4_5-moe` keys of a six-layer fixture: two leading dense layers and an interleave
/// step of 2, so the reference's rule (`il >= lead && (il + 1) % step == 0`) makes layers 3
/// and 5 MoE, where the dense lead alone would give 2–5 and the step alone 1, 3, 5.
const ERNIE_MOE_KEYS: &[(&str, u32)] = &[
    ("block_count", 6),
    ("embedding_length", 8),
    ("attention.head_count", 2),
    ("attention.head_count_kv", 1),
    ("feed_forward_length", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 8),
    ("expert_shared_feed_forward_length", 8),
    ("leading_dense_block_count", 2),
    ("interleave_moe_layer_step", 2),
];

const ERNIE_MOE_LAYERS: [usize; 2] = [3, 5];

/// The tensor names an `ernie4_5-moe` file with `ERNIE_MOE_KEYS` carries when `moe_layers` are
/// its MoE layers: attention and norms everywhere, the dense trio elsewhere, and the router,
/// expert banks and shared expert on the MoE layers. Listed here rather than derived from the
/// code under test, so the fixture says what the file looks like independently of it.
fn ernie_moe_tensor_names(moe_layers: &[usize]) -> Vec<String> {
    let mut names = vec!["output_norm.weight".to_string()];
    for l in 0..6 {
        let mut layer = vec![
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ];
        if moe_layers.contains(&l) {
            layer.extend([
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ]);
        } else {
            layer.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
        }
        names.extend(layer.into_iter().map(|n| format!("blk.{l}.{n}")));
    }
    names
}

/// An `ernie4_5-moe` fixture with `keys` and exactly the tensors `names` (plus the dummy
/// embedding every fixture carries). Shapes are placeholders: the parse reads names only.
fn ernie_moe_fixture(keys: &[(&str, u32)], names: &[String]) -> SyntheticModel {
    let mut m = arch_fixture("ernie4_5-moe", keys);
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

/// ernie4_5-moe's layer kinds need BOTH of the reference's conditions, and its router is the
/// softmax / renormalized / unscaled one with an optional bias and an ungated shared expert.
#[test]
fn ernie4_5_moe_layer_kind_needs_lead_and_step() {
    let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
    let cfg = config_from_fixture("ernie-moe", &ernie_moe_fixture(ERNIE_MOE_KEYS, &names))
        .expect("ernie4_5-moe fixture must parse");
    let moe: Vec<usize> = (0..cfg.n_layer).filter(|&l| cfg.is_moe_layer(l)).collect();
    assert_eq!(moe, ERNIE_MOE_LAYERS);
    let mc = cfg.moe.expect("ernie4_5-moe is MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w && !mc.weight_before);
    assert_eq!((mc.scale, mc.n_ff_exp), (1.0, 8));
    assert_eq!((mc.n_expert_groups, mc.n_expert_groups_used), (0, 0));
    assert_eq!((cfg.shexp_ff, cfg.shexp_gated), (8, false));
    assert!(cfg.optional_router_bias);
    assert!(!cfg.deepseek && !cfg.deepseek2 && !cfg.llama4 && !cfg.qk_norm);
    assert!(!cfg.permute_qk_neox && !cfg.qkv_bias);
}

/// Every tensor the layout needs is required and anything else is refused, each by name; the
/// router bias is optional per MoE layer and refused on a dense one.
#[test]
fn ernie4_5_moe_tensors_are_checked_by_name() {
    let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
    let parse = |tag: &str, names: &[String]| {
        config_from_fixture(tag, &ernie_moe_fixture(ERNIE_MOE_KEYS, names))
    };
    let refused = |tag: &str, names: &[String]| match parse(tag, names) {
        Ok(_) => panic!("{tag}: must be refused"),
        Err(e) => e.to_string(),
    };

    let mut with_bias = names.clone();
    with_bias.push("blk.3.exp_probs_b.bias".into());
    parse("ernie-moe-bias", &with_bias).expect("a router bias on a MoE layer is optional");

    let missing: Vec<String> = names
        .iter()
        .filter(|n| *n != "blk.5.ffn_up_shexp.weight")
        .cloned()
        .collect();
    let err = refused("ernie-moe-missing", &missing);
    assert_eq!(err, "ernie4_5-moe: blk.5.ffn_up_shexp.weight is missing");

    for extra in [
        "blk.2.exp_probs_b.bias",          // a bias on a dense layer
        "blk.1.ffn_gate_inp.weight",       // a router on the step but inside the dense lead
        "blk.4.ffn_gate_inp.weight",       // a router past the dense lead but off the step
        "blk.3.ffn_gate_inp_shexp.weight", // a shared-expert gate this arch never reads
    ] {
        let mut more = names.clone();
        more.push(extra.into());
        let err = refused(&format!("ernie-moe-extra-{extra}"), &more);
        assert!(
            err.starts_with(&format!("ernie4_5-moe: {extra} is not a tensor")),
            "{err}"
        );
    }
}

/// The reference requires `interleave_moe_layer_step` (and asserts it positive) and sizes
/// every layer's experts from the first `expert_feed_forward_length` entry, so infr takes a
/// scalar or a uniform array and refuses the rest.
#[test]
fn ernie4_5_moe_refuses_what_the_reference_cannot_load() {
    let names = ernie_moe_tensor_names(&ERNIE_MOE_LAYERS);
    let keys_without = |drop: &str| -> Vec<(&str, u32)> {
        ERNIE_MOE_KEYS
            .iter()
            .copied()
            .filter(|(k, _)| *k != drop)
            .collect()
    };
    let parse = |tag: &str, m: &SyntheticModel| config_from_fixture(tag, m);

    let m = ernie_moe_fixture(&keys_without("interleave_moe_layer_step"), &names);
    let err = parse("ernie-moe-nostep", &m).expect_err("the step is required");
    assert_eq!(
        err.to_string(),
        "ernie4_5-moe.interleave_moe_layer_step missing"
    );

    let mut zero = keys_without("interleave_moe_layer_step");
    zero.push(("interleave_moe_layer_step", 0));
    let err = parse("ernie-moe-step0", &ernie_moe_fixture(&zero, &names))
        .expect_err("a zero step is refused");
    assert!(err.to_string().ends_with("must be positive"), "{err}");

    let with_widths = |widths: Vec<u32>| {
        let mut m = ernie_moe_fixture(&keys_without("expert_feed_forward_length"), &names);
        m.meta.push((
            "ernie4_5-moe.expert_feed_forward_length".into(),
            Meta::U32Arr(widths),
        ));
        m
    };
    let cfg = parse("ernie-moe-ffarr", &with_widths(vec![8; 6]))
        .expect("a uniform per-layer width parses");
    assert_eq!(cfg.moe.map(|m| m.n_ff_exp), Some(8));
    let err = parse(
        "ernie-moe-ffarr-mixed",
        &with_widths(vec![8, 8, 8, 8, 8, 16]),
    )
    .expect_err("differing per-layer widths are refused");
    assert!(
        err.to_string()
            .starts_with("ernie4_5-moe.expert_feed_forward_length = [8, 8, 8, 8, 8, 16]"),
        "{err}"
    );
}

/// ernie4_5 is the llama block parsed as written: the head width comes from
/// `attention.key_length` (wider than `n_embd / n_head` in the 0.3B file), Q/K stay in the
/// file's row order (its converter does not permute them and the reference ropes them NORM),
/// and none of the attention extras another arch hangs on this path is switched on.
#[test]
fn ernie4_5_parses_as_the_llama_block() {
    let keys = [
        ("block_count", 2),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("feed_forward_length", 16),
    ];
    let cfg = config_from_fixture("ernie4_5", &arch_fixture("ernie4_5", &keys))
        .expect("ernie4_5 fixture must parse");
    assert_eq!(cfg.n_embd / cfg.n_head, 4);
    assert_eq!((cfg.head_dim, cfg.rope_dim), (8, 8));
    assert!(!cfg.permute_qk_neox && !cfg.qkv_bias && !cfg.qk_norm);
    assert!(!cfg.sub_norm && !cfg.llama4 && !cfg.kq_l2norm && !cfg.rope_freq_factors);
    assert!((0..cfg.n_layer).all(|l| !cfg.is_nope_layer(l)));
}
