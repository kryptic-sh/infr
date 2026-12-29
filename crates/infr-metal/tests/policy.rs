//! The executor's pure selection logic (`src/policy.rs`, `src/exec/embed_kernels.rs`,
//! `src/exec/float_shapes.rs`, `src/exec/moe_grouped.rs`), built here on every target: the crate
//! itself compiles only on macOS, and this is how a run off macOS tests what it decides.

#[path = "../src/exec/embed_kernels.rs"]
mod embed_kernels;
#[path = "../src/exec/float_shapes.rs"]
mod float_shapes;
#[path = "../src/exec/moe_grouped.rs"]
mod moe_grouped;
#[path = "../src/policy.rs"]
mod policy;

use infr_core::config::MetalCfg;
use infr_core::tensor::{DType, EMBED_GATHER_DTYPES};

/// The runner feeds token ids for every format on the shared list, so a format without a kernel
/// fails at the first token.
#[test]
fn every_embed_gather_format_has_a_kernel_in_the_library() {
    let library = include_str!("../shaders/embed_gather.metal");
    for &dt in EMBED_GATHER_DTYPES.iter().chain(&[DType::F32]) {
        let name = embed_kernels::metal_embed_gather_kern(dt)
            .unwrap_or_else(|| panic!("no Metal embed gather kernel for {dt:?}"));
        assert!(
            library.contains(&format!("EMBED_GATHER_KERNEL({name},"))
                || library.contains(&format!("kernel void {name}(")),
            "{name} is not in embed_gather.metal"
        );
    }
}

/// Three different kernels, so that each of the route's dispatches has its own to fail on.
fn mixed_cmm_id_kernels() -> [&'static str; 3] {
    moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q6K, DType::Q4K)
}

#[test]
fn the_grouped_moe_route_names_each_bank_by_its_dtype_and_role() {
    assert_eq!(
        mixed_cmm_id_kernels(),
        [
            "linear_q4k_cmm_id",
            "linear_q6k_cmm_id",
            "linear_q4k_cmm_id_w"
        ]
    );
    assert_eq!(
        moe_grouped::cmm_id_kernels(DType::Q6K, DType::Q4K, DType::Q6K),
        [
            "linear_q6k_cmm_id",
            "linear_q4k_cmm_id",
            "linear_q6k_cmm_id_w"
        ]
    );
}

#[test]
fn the_grouped_moe_route_needs_every_kernel_it_dispatches() {
    let kernels = mixed_cmm_id_kernels();
    let need = moe_grouped::CMM_ID_THREADS;
    let takes = |limit: &dyn Fn(&str) -> Option<usize>| {
        moe_grouped::takes_grouped(16, 256, 256, 8, kernels, limit)
    };
    assert!(takes(&|_| Some(need)));
    for bad in kernels {
        assert!(
            !takes(&|k| Some(if k == bad { need - 1 } else { need })),
            "{bad} too small"
        );
        assert!(!takes(&|k| (k != bad).then_some(need)), "{bad} missing");
    }
}

#[test]
fn the_grouped_moe_route_asks_for_a_shared_gate_and_up_kernel_once() {
    let kernels = moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q4K, DType::Q4K);
    let mut asked = Vec::new();
    assert!(moe_grouped::takes_grouped(16, 256, 256, 8, kernels, |k| {
        asked.push(k);
        Some(moe_grouped::CMM_ID_THREADS)
    }));
    assert_eq!(asked, ["linear_q4k_cmm_id", "linear_q4k_cmm_id_w"]);
}

#[test]
fn the_grouped_moe_route_builds_no_pipeline_for_shapes_it_does_not_take() {
    for (rows, ne, nffx, n_expert) in [
        (15, 256, 256, 8),
        (16, 224, 256, 8),
        (16, 256, 224, 8),
        (16, 256, 256, 1025),
    ] {
        let takes =
            moe_grouped::takes_grouped(rows, ne, nffx, n_expert, mixed_cmm_id_kernels(), |k| {
                panic!("asked for {k}")
            });
        assert!(!takes, "{rows} {ne} {nffx} {n_expert}");
    }
}

/// Which of `(cmm, rt)` a float weight of this shape may take, with the default switches.
fn float_tiles(wdt: DType, m: usize, in_f: usize, out_f: usize) -> (bool, bool) {
    let s = float_shapes::float_shapes(wdt, m, in_f, out_f, &MetalCfg::default());
    (s.f16_cmm || s.bf16_cmm || s.f32_cmm, s.rt.is_some())
}

#[test]
fn a_float_linear_takes_only_the_tiled_kernels_its_width_allows() {
    for wdt in [DType::F16, DType::Bf16, DType::F32] {
        assert_eq!(float_tiles(wdt, 8, 64, 64), (true, true), "{wdt:?}");
        // Whole 16-blocks but not 32: the row tile takes it, the cooperative tile does not.
        assert_eq!(float_tiles(wdt, 8, 80, 64), (false, true), "{wdt:?}");
        for in_f in [8, 72, 100] {
            assert_eq!(
                float_tiles(wdt, 8, in_f, 64),
                (false, false),
                "{wdt:?} {in_f}"
            );
        }
    }
}

#[test]
fn a_float_linear_row_tile_is_its_dtypes_own() {
    for (wdt, kernel) in [
        (DType::F16, "linear_f16_rt"),
        (DType::Bf16, "linear_bf16_rt"),
        (DType::F32, "linear_f32_rt"),
    ] {
        let s = float_shapes::float_shapes(wdt, 4, 64, 64, &MetalCfg::default());
        assert_eq!(s.rt, Some(kernel));
    }
}

#[test]
fn a_float_linear_keeps_its_row_count_and_output_width_rules() {
    for (wdt, cmm_rows) in [(DType::F16, 8), (DType::Bf16, 6), (DType::F32, 8)] {
        assert!(float_tiles(wdt, cmm_rows, 64, 64).0, "{wdt:?}");
        assert!(!float_tiles(wdt, cmm_rows - 1, 64, 64).0, "{wdt:?}");
        assert!(!float_tiles(wdt, cmm_rows, 64, 32).0, "{wdt:?}");
        assert_eq!(float_tiles(wdt, 1, 64, 64), (false, false), "{wdt:?}");
        assert_eq!(
            float_tiles(wdt, 16, 64, 64).1,
            wdt == DType::Bf16,
            "{wdt:?}"
        );
    }
}

#[test]
fn a_float_linear_takes_no_tiled_kernel_its_switch_or_dtype_rules_out() {
    let on = MetalCfg::default;
    // Per dtype: its native read switched off, then its cooperative and row tile alone.
    for (wdt, no_native, no_cmm, no_rt) in [
        (
            DType::F16,
            MetalCfg {
                f16_native: false,
                ..on()
            },
            MetalCfg {
                f16_cmm: false,
                ..on()
            },
            MetalCfg {
                f16_rt: false,
                ..on()
            },
        ),
        (
            DType::Bf16,
            MetalCfg {
                bf16_native: false,
                ..on()
            },
            MetalCfg {
                bf16_cmm: false,
                ..on()
            },
            MetalCfg {
                bf16_rt: false,
                ..on()
            },
        ),
        (
            DType::F32,
            MetalCfg {
                f32_native: false,
                ..on()
            },
            MetalCfg {
                f32_cmm: false,
                ..on()
            },
            MetalCfg {
                f32_rt: false,
                ..on()
            },
        ),
    ] {
        let shapes = |cfg: &MetalCfg| float_shapes::float_shapes(wdt, 8, 64, 64, cfg);
        assert_eq!(
            shapes(&no_native),
            float_shapes::FloatShapes::default(),
            "{wdt:?}"
        );
        let s = shapes(&no_cmm);
        assert!(!(s.f16_cmm || s.bf16_cmm || s.f32_cmm), "{wdt:?}");
        assert!(s.rt.is_some(), "{wdt:?}");
        let s = shapes(&no_rt);
        assert!(s.f16_cmm || s.bf16_cmm || s.f32_cmm, "{wdt:?}");
        assert_eq!(s.rt, None, "{wdt:?}");
    }
    assert_eq!(
        float_shapes::float_shapes(DType::Q4K, 8, 64, 64, &on()),
        float_shapes::FloatShapes::default()
    );
}

/// A code with no arm in the shader's `gated_act` yields NaN there, and two activations on one
/// code would run one of them as the other.
#[test]
fn every_activation_has_its_own_arm_in_the_gated_shader() {
    use infr_core::graph::{Activation, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};
    let library = include_str!("../shaders/rope_ffn.metal");
    let all = [
        Activation::Silu,
        Activation::Gelu,
        Activation::Sigmoid,
        Activation::ReluSquared,
        Activation::GeluErf,
        Activation::SwigluOai,
        Activation::Situ {
            beta: 2.0,
            linear_beta: 0.5,
        },
    ];
    // A new activation does not compile here until it has an arm: add it to `all` with one.
    for act in all {
        match act {
            Activation::Silu
            | Activation::Gelu
            | Activation::Sigmoid
            | Activation::ReluSquared
            | Activation::GeluErf
            | Activation::SwigluOai
            | Activation::Situ { .. } => {}
        }
    }
    let mut codes = std::collections::BTreeSet::new();
    for act in all {
        let code = policy::gated_act_code(act);
        assert!(codes.insert(code), "{act:?} shares code {code}");
        assert!(
            library.contains(&format!("if (act == {code}u)")),
            "{act:?} (code {code}) has no arm in rope_ffn.metal"
        );
    }
    assert_eq!(
        policy::gated_act_extra_params(Activation::SwigluOai),
        (SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)
    );
    assert_eq!(
        policy::gated_act_extra_params(Activation::Situ {
            beta: 2.0,
            linear_beta: 0.5,
        }),
        (2.0, 0.5)
    );
    assert_eq!(policy::gated_act_extra_params(Activation::Silu), (0.0, 0.0));
}

#[test]
fn a_clamp_is_refused_on_activations_that_define_none() {
    use infr_core::graph::{Activation, SwigluClamp};
    for act in [
        Activation::Sigmoid,
        Activation::ReluSquared,
        Activation::SwigluOai,
        Activation::Situ {
            beta: 2.0,
            linear_beta: 0.0,
        },
    ] {
        let why =
            policy::check_gated_clamp("GatedAct", act, Some(SwigluClamp::PreAct(1.0))).unwrap_err();
        assert!(
            why.contains("metal Op::GatedAct: swiglu_clamp is defined for"),
            "{why}"
        );
        assert!(why.contains(&format!("got {act:?}")), "{why}");
        assert_eq!(policy::check_gated_clamp("GatedAct", act, None), Ok(None));
    }
    for bad in [
        Activation::Situ {
            beta: 0.0,
            linear_beta: 0.0,
        },
        Activation::Situ {
            beta: -1.0,
            linear_beta: 0.0,
        },
        Activation::Situ {
            beta: f32::NAN,
            linear_beta: 0.0,
        },
        Activation::Situ {
            beta: 1.0,
            linear_beta: f32::INFINITY,
        },
    ] {
        let why = policy::check_gated_clamp("GatedAct", bad, None).unwrap_err();
        assert!(
            why.contains("Activation::Situ requires finite beta > 0"),
            "{why}"
        );
    }
    for act in [Activation::Silu, Activation::Gelu, Activation::GeluErf] {
        assert_eq!(
            policy::check_gated_clamp("GatedAct", act, Some(SwigluClamp::PreAct(1.0))),
            Ok(Some(SwigluClamp::PreAct(1.0)))
        );
        assert_eq!(
            policy::check_gated_clamp("GatedAct", act, Some(SwigluClamp::PostAct(1.0))),
            Ok(Some(SwigluClamp::PostAct(1.0)))
        );
    }
    assert_eq!(policy::gated_clamp_params(None), (0, 0.0));
    assert_eq!(
        policy::gated_clamp_params(Some(SwigluClamp::PreAct(7.0))),
        (1, 7.0)
    );
    assert_eq!(
        policy::gated_clamp_params(Some(SwigluClamp::PostAct(5.0))),
        (2, 5.0)
    );
}

#[test]
fn every_moe_gating_mode_has_its_own_code() {
    use infr_core::graph::MoeGating;
    assert_eq!(policy::moe_gating_code(MoeGating::Softmax), 0);
    assert_eq!(policy::moe_gating_code(MoeGating::Sigmoid), 1);
    assert_eq!(policy::moe_gating_code(MoeGating::SqrtSoftplus), 2);
    assert_eq!(policy::moe_gating_code(MoeGating::SoftmaxWeight), 3);
}

#[test]
fn supported_activations_are_accepted_and_unimplemented_fields_and_masks_are_refused() {
    use infr_core::graph::{Activation, AttnMask, Graph, MoeGating, Op};
    use infr_core::tensor::{DType, TensorDesc};

    for act in [
        Activation::GeluErf,
        Activation::SwigluOai,
        Activation::Situ {
            beta: 2.0,
            linear_beta: 0.5,
        },
    ] {
        let mut g = Graph::new();
        let gu = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::GatedActFused {
            gu,
            dst,
            rows: 1,
            nff: 4,
            act,
            swiglu_clamp: None,
        });
        assert!(policy::check_supported_graph(&g).is_ok(), "{act:?}");
    }

    let mut g_bias = Graph::new();
    let x = g_bias.input(TensorDesc::new(vec![1, 4], DType::F32));
    let w = g_bias.weight(TensorDesc::new(vec![4, 4], DType::F32));
    let b = g_bias.weight(TensorDesc::new(vec![4], DType::F32));
    let dst = g_bias.output(TensorDesc::new(vec![1, 4], DType::F32));
    g_bias.push(Op::MoeRoute {
        router_x: x,
        router: w,
        exp_probs_b: None,
        router_b: Some(b),
        dst_ids: dst,
        dst_scores: None,
        ne: 4,
        n_expert: 4,
        n_used: 2,
        gating: MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    assert!(
        policy::check_supported_graph(&g_bias)
            .unwrap_err()
            .contains("router_b")
    );

    for mask in [
        AttnMask::BidirectionalSwa(4),
        AttnMask::BidirectionalLeftWindow(4),
        AttnMask::BidirectionalAlibi {
            max_bias_bits: 8.0f32.to_bits(),
        },
    ] {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let k = g.input(TensorDesc::new(vec![4], DType::F16));
        let v = g.input(TensorDesc::new(vec![4], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: k,
            v_cache: v,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 4,
            scale: 0.5,
            mask,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        assert!(
            policy::check_supported_graph(&g).is_ok(),
            "Attention should accept {mask:?}"
        );

        let mut g_mla = Graph::new();
        let q = g_mla.input(TensorDesc::new(vec![1, 8], DType::F32));
        let k = g_mla.input(TensorDesc::new(vec![8], DType::F16));
        let wk = g_mla.weight(TensorDesc::new(vec![16], DType::F32));
        let wv = g_mla.weight(TensorDesc::new(vec![16], DType::F32));
        let dst = g_mla.output(TensorDesc::new(vec![1, 4], DType::F32));
        g_mla.push(Op::Mla {
            q,
            k_cache: k,
            wk_b: wk,
            wv_b: wv,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            q_head_dim: 8,
            kv_lora_rank: 4,
            qk_nope_dim: 4,
            qk_rope_dim: 4,
            v_head_dim: 4,
            scale: 0.5,
            mask,
            pos: 0,
            theta: 10000.0,
            freq_factors: None,
            key_bias: None,
            sinks: None,
        });
        assert!(
            policy::check_supported_graph(&g_mla)
                .unwrap_err()
                .contains("Mla"),
            "Mla should refuse {mask:?}"
        );
    }
}
