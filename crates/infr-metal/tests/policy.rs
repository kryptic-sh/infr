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

/// The device session start asks for the dtype of the resident `token_embd` table, which is any
/// format the gather takes: one without a transpose kernel would silently keep the host build.
#[test]
fn every_embed_gather_format_has_a_transpose_kernel_in_the_library() {
    let library = include_str!("../shaders/embed_transpose.metal");
    for &dt in EMBED_GATHER_DTYPES.iter().chain(&[DType::F32]) {
        let name = embed_kernels::metal_embed_transpose_kern(dt)
            .unwrap_or_else(|| panic!("no Metal embed transpose kernel for {dt:?}"));
        let suffix = name
            .strip_prefix("embed_transpose_")
            .expect("its own family");
        // The instantiation must decode the format its name says.
        assert!(
            library.contains(&format!(
                "EMBED_TRANSPOSE_KERNEL({name}, DEC16_{})",
                suffix.to_uppercase()
            )) || library.contains(&format!("kernel void {name}(")),
            "{name} is not in embed_transpose.metal"
        );
    }
}

/// A refusal keeps the host session start, so each bad table must be refused before any
/// dispatch.
#[test]
fn a_table_the_transpose_kernel_cannot_take_is_refused() {
    let supported = embed_kernels::embed_transpose_supported;
    // The 26B's table, and a vocabulary that is no multiple of anything.
    assert!(supported(DType::Q6K, 2816, 262_144));
    assert!(supported(DType::F16, 96, 1031));
    assert!(!supported(DType::I32, 64, 8), "no kernel");
    assert!(!supported(DType::F16, 48, 8), "part of a 32-element block");
    assert!(
        !supported(DType::Q4K, 128, 8),
        "part of a 256-element block"
    );
    assert!(!supported(DType::F16, 64, 0), "empty");
    // One thread per token and 16-element chunk: 2^30 rows of 64 are 2^32 threads.
    assert!(supported(DType::F16, 64, (1 << 30) - 1));
    assert!(!supported(DType::F16, 64, 1 << 30), "past a u32 grid index");
    assert!(!supported(DType::F16, 64, usize::MAX), "overflows usize");
}

/// Three different kernels, so that each of the route's dispatches has its own to fail on.
fn mixed_cmm_id_kernels() -> [&'static str; 3] {
    moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q6K, DType::Q4K).expect("Q4K/Q6K supported")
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
        Some([
            "linear_q6k_cmm_id",
            "linear_q4k_cmm_id",
            "linear_q6k_cmm_id_w"
        ])
    );
    assert_eq!(
        moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q4K, DType::Q8_0),
        Some([
            "linear_q4k_cmm_id",
            "linear_q4k_cmm_id",
            "linear_q8_0_cmm_id_w"
        ])
    );
    assert_eq!(
        moe_grouped::cmm_id_kernels(DType::Q5K, DType::Q5_0, DType::Q4_0),
        Some([
            "linear_q5k_cmm_id",
            "linear_q5_0_cmm_id",
            "linear_q4_0_cmm_id_w"
        ])
    );

    let library = include_str!("../shaders/moe.metal");
    for (dt, plain, weighted) in [
        (DType::Q4K, "linear_q4k_cmm_id", "linear_q4k_cmm_id_w"),
        (DType::Q6K, "linear_q6k_cmm_id", "linear_q6k_cmm_id_w"),
        (DType::Q8_0, "linear_q8_0_cmm_id", "linear_q8_0_cmm_id_w"),
        (DType::Q5_0, "linear_q5_0_cmm_id", "linear_q5_0_cmm_id_w"),
        (DType::Q5K, "linear_q5k_cmm_id", "linear_q5k_cmm_id_w"),
        (DType::Q4_0, "linear_q4_0_cmm_id", "linear_q4_0_cmm_id_w"),
    ] {
        assert_eq!(
            moe_grouped::cmm_id_kernels(dt, dt, dt),
            Some([plain, plain, weighted]),
            "{dt:?}"
        );
        assert!(
            library.contains(&format!("MOE_CMM_KERNEL({plain},")),
            "{plain} missing from moe.metal"
        );
        assert!(
            library.contains(&format!("MOE_CMM_KERNEL({weighted},")),
            "{weighted} missing from moe.metal"
        );
    }

    for unsupported in [
        DType::F32,
        DType::F16,
        DType::Bf16,
        DType::Mxfp4,
        DType::Q4_1,
    ] {
        assert_eq!(
            moe_grouped::cmm_id_kernels(unsupported, DType::Q4K, DType::Q4K),
            None,
            "gate {unsupported:?}"
        );
        assert_eq!(
            moe_grouped::cmm_id_kernels(DType::Q4K, unsupported, DType::Q4K),
            None,
            "up {unsupported:?}"
        );
        assert_eq!(
            moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q4K, unsupported),
            None,
            "down {unsupported:?}"
        );
    }
}

#[test]
fn the_grouped_moe_route_accepts_fused_gate_up_and_down_scale() {
    use infr_core::graph::{Activation, Graph, MoeGating, Op};
    use infr_core::tensor::TensorDesc;

    // DiffusionGemma / Gemma 4 26B-A4B shape: ne = 2816, nffx = 704 (64-aligned, not 256-aligned),
    // fused_gate_up + down_scale, Q4_K gate/up + Q8_0 down.
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![16, 2816], DType::F32));
    let router = g.weight(TensorDesc::new(vec![128, 2816], DType::F32));
    let gate_up = g.weight(TensorDesc::new(vec![128, 1408, 2816], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![128, 2816, 704], DType::Q8_0));
    let down_scale = g.weight(TensorDesc::new(vec![128], DType::F32));
    let bias = g.weight(TensorDesc::new(vec![128, 704], DType::F32));
    let down_bias = g.weight(TensorDesc::new(vec![128, 2816], DType::F32));
    let dst = g.output(TensorDesc::new(vec![16, 2816], DType::F32));
    let base = Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate_up,
        up_exps: gate_up,
        down_exps: down,
        in_scale: None,
        down_scale: Some(down_scale),
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
        dst,
        ne: 2816,
        n_expert: 128,
        n_used: 8,
        n_ff_exp: 704,
        scale: 1.0,
        act: Activation::Gelu,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    };
    assert!(moe_grouped::moe_ffn_on_device(
        &base,
        &g,
        &MetalCfg::default()
    ));
    let kerns = moe_grouped::moe_grouped_kernels(&base, &g)
        .expect("fused_gate_up + down_scale should be grouped-eligible");
    assert_eq!(
        kerns,
        [
            "linear_q4k_cmm_id",
            "linear_q4k_cmm_id",
            "linear_q8_0_cmm_id_w"
        ]
    );
    assert!(moe_grouped::takes_grouped(
        16,
        2816,
        704,
        128,
        kerns,
        |_| Some(moe_grouped::CMM_ID_THREADS)
    ));

    // Exclusions stay on the chunked GEMV path: ungated, weight_before, and *_exps_b.
    let mut ungated = base.clone();
    if let Op::MoeFfn {
        ungated: u,
        fused_gate_up: f,
        ..
    } = &mut ungated
    {
        *u = true;
        *f = false;
    }
    assert_eq!(moe_grouped::moe_grouped_kernels(&ungated, &g), None);

    let mut wb = base.clone();
    if let Op::MoeFfn { weight_before, .. } = &mut wb {
        *weight_before = true;
    }
    assert_eq!(moe_grouped::moe_grouped_kernels(&wb, &g), None);

    let mut gb = base.clone();
    if let Op::MoeFfn { gate_exps_b, .. } = &mut gb {
        *gate_exps_b = Some(bias);
    }
    assert_eq!(moe_grouped::moe_grouped_kernels(&gb, &g), None);

    let mut ub = base.clone();
    if let Op::MoeFfn { up_exps_b, .. } = &mut ub {
        *up_exps_b = Some(bias);
    }
    assert_eq!(moe_grouped::moe_grouped_kernels(&ub, &g), None);

    let mut db = base;
    if let Op::MoeFfn {
        down_exps_b,
        down_scale: ds,
        ..
    } = &mut db
    {
        *down_exps_b = Some(down_bias);
        *ds = None;
    }
    assert_eq!(moe_grouped::moe_grouped_kernels(&db, &g), None);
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
    let kernels = moe_grouped::cmm_id_kernels(DType::Q4K, DType::Q4K, DType::Q4K).expect("Q4K");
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

/// DiffusionGemma's `[M, vocab] x [vocab, n_embd]` F16 `sc_embT` projection (`in_f = 262144`)
/// routes through Metal's native F16 kernels (`linear_f16_cmm` / `linear_f16_mrv` /
/// `linear_f16_rt` / `linear_f16`) rather than falling back to the F32 dequant cache.
#[test]
fn sc_embt_f16_linear_routes_to_native_f16_kernels_not_f32_fallback() {
    const VOCAB: usize = 262_144;
    const NE: usize = 2816;
    let mcfg = MetalCfg::default();
    let select = |m: usize, out_f: usize, cfg: &MetalCfg, cmm_cap_ok: bool| {
        let shapes = float_shapes::float_shapes(DType::F16, m, VOCAB, out_f, cfg);
        float_shapes::select_float_linear(DType::F16, m, out_f, 0, &shapes, cfg, cmm_cap_ok)
    };

    for m in [8usize, 16, 64, 128] {
        assert_eq!(
            select(m, NE, &mcfg, true),
            float_shapes::FloatLinearPath::Cmm,
            "m={m}"
        );
    }
    for m in [2usize, 4, 7] {
        assert_eq!(
            select(m, NE, &mcfg, true),
            float_shapes::FloatLinearPath::Mrv("linear_f16_mrv"),
            "m={m}"
        );
    }
    assert_eq!(
        select(12, 2800, &mcfg, true),
        float_shapes::FloatLinearPath::Rt("linear_f16_rt")
    );
    assert_eq!(
        select(1, NE, &mcfg, true),
        float_shapes::FloatLinearPath::Native
    );
    assert_eq!(
        select(
            128,
            NE,
            &MetalCfg {
                f16_native: false,
                ..mcfg.clone()
            },
            true
        ),
        float_shapes::FloatLinearPath::FallbackF32
    );
}

#[test]
fn f16_cmm_ksplit_triggers_only_on_deep_k_shapes_within_scratch_budget() {
    // DiffusionGemma sc_embT: [128, 262144] x [262144, 2816] -> ksplit=8, kchunk=32768 (11 MiB).
    let (ksplit, kchunk) = float_shapes::f16_cmm_ksplit(128, 262_144, 2816)
        .expect("sc_embT should engage split-K F16 CMM");
    assert_eq!((ksplit, kchunk), (8, 32_768));
    assert_eq!(kchunk % 32, 0);
    assert!(ksplit * kchunk >= 262_144);
    assert!(ksplit * 128 * 2816 * 4 <= 32 * 1024 * 1024);

    // Threshold deep-K shapes (including non-multiple-of-ksplit k-blocks) keep kchunk % 32 == 0
    // and cover all of in_f.
    for (m, in_f, out_f) in [(16, 32_768, 128), (37, 32_768, 128), (32, 32_800, 128)] {
        let (ks, kc) = float_shapes::f16_cmm_ksplit(m, in_f, out_f)
            .unwrap_or_else(|| panic!("expected split-K for m={m} in_f={in_f} out_f={out_f}"));
        assert!(ks >= 2, "m={m} in_f={in_f}");
        assert_eq!(kc % 32, 0, "m={m} in_f={in_f}");
        assert!(ks * kc >= in_f, "m={m} in_f={in_f}");
        assert!(ks * m * out_f * 4 <= 32 * 1024 * 1024, "m={m} in_f={in_f}");
    }

    // LM head ([128, 2816] x [2816, 262144]) and small-K shapes never split.
    assert_eq!(float_shapes::f16_cmm_ksplit(128, 2816, 262_144), None);
    assert_eq!(float_shapes::f16_cmm_ksplit(128, 16_384, 2816), None);
    assert_eq!(float_shapes::f16_cmm_ksplit(128, 32_736, 2816), None);

    // Unaligned widths or zero dimensions are refused.
    assert_eq!(float_shapes::f16_cmm_ksplit(16, 32_784, 128), None);
    assert_eq!(float_shapes::f16_cmm_ksplit(16, 32_768, 96), None);
    assert_eq!(float_shapes::f16_cmm_ksplit(0, 32_768, 128), None);
    assert_eq!(float_shapes::f16_cmm_ksplit(16, 32_768, 0), None);

    // Large partial planes are capped to <= 32 MiB, and refused once even ksplit=2 would exceed it.
    let (ks_capped, kc_capped) = float_shapes::f16_cmm_ksplit(1024, 32_768, 2048)
        .expect("8 MiB/plane fits ksplit=4 within 32 MiB");
    assert_eq!(ks_capped, 4);
    assert_eq!(kc_capped % 32, 0);
    assert!(ks_capped * kc_capped >= 32_768);
    assert_eq!(float_shapes::f16_cmm_ksplit(2048, 32_768, 2816), None);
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
        policy::check_supported_graph(&g_bias).is_ok(),
        "MoeRoute with router_b is supported on Metal"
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

#[test]
fn every_moe_expert_format_has_its_kernels_in_moe_metal() {
    let library = include_str!("../shaders/moe.metal");
    let expected = [
        DType::Q4K,
        DType::Q6K,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q2K,
        DType::Q3K,
        DType::Q5K,
        DType::Mxfp4,
        DType::Nvfp4,
        DType::Iq4Nl,
        DType::Iq4Xs,
        DType::Iq2S,
        DType::Iq3S,
        DType::Q2_0,
        DType::Pq2_0,
        DType::Tq2_0,
        DType::Q1_0,
        DType::Pq1_0,
        DType::Tq1_0,
        DType::Ptq1_0,
        DType::F16,
        DType::Bf16,
    ];
    for dt in expected {
        let k = moe_grouped::moe_expert_kerns(dt)
            .unwrap_or_else(|| panic!("no Metal MoE expert kernel for {dt:?}"));
        let has_kern = |name: &str| {
            library.contains(&format!("MOE_WRAP({name},"))
                || library.contains(&format!("MOE_DEC16_KERNEL({name},"))
                || library.contains(&format!("kernel void {name}("))
        };
        assert!(
            has_kern(k.plain),
            "{} for {dt:?} is missing from moe.metal",
            k.plain
        );
        if let Some(acc) = k.acc {
            assert!(has_kern(acc), "{acc} for {dt:?} is missing from moe.metal");
        }
    }
    assert!(
        moe_grouped::moe_expert_kerns(DType::F32).is_none(),
        "F32 experts stay on the host fallback"
    );
}

#[test]
fn moe_ffn_biases_are_accepted_at_compile_and_invalid_combinations_are_refused() {
    use infr_core::graph::{Activation, Graph, MoeGating, Op};
    use infr_core::tensor::TensorDesc;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 96], DType::F32));
    let router = g.weight(TensorDesc::new(vec![8, 96], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![8, 192, 96], DType::Mxfp4));
    let down = g.weight(TensorDesc::new(vec![8, 96, 96], DType::Mxfp4));
    let router_b = g.weight(TensorDesc::new(vec![8], DType::F32));
    let gate_b = g.weight(TensorDesc::new(vec![8, 96], DType::F32));
    let up_b = g.weight(TensorDesc::new(vec![8, 96], DType::F32));
    let down_b = g.weight(TensorDesc::new(vec![8, 96], DType::F32));
    let dst = g.output(TensorDesc::new(vec![1, 96], DType::F32));
    let op = Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: gate,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
        dst,
        ne: 96,
        n_expert: 8,
        n_used: 4,
        n_ff_exp: 96,
        scale: 1.0,
        act: Activation::SwigluOai,
        gating: MoeGating::SoftmaxWeight,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: Some(router_b),
        gate_exps_b: Some(gate_b),
        up_exps_b: Some(up_b),
        down_exps_b: Some(down_b),
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    };
    g.push(op.clone());
    assert!(policy::check_supported_graph(&g).is_ok());
    assert!(policy::check_moe_routing(&op).is_ok());
    assert!(moe_grouped::moe_ffn_on_device(
        &op,
        &g,
        &MetalCfg::default()
    ));

    // Non-256-multiple dims, n_used > 16, ungated, weight_before, down_scale all stay on device.
    let mut g_shapes = Graph::new();
    let xs = g_shapes.input(TensorDesc::new(vec![1, 96], DType::F32));
    let rs = g_shapes.weight(TensorDesc::new(vec![24, 96], DType::F32));
    let gu = g_shapes.weight(TensorDesc::new(vec![24, 96, 96], DType::Q8_0));
    let ds = g_shapes.weight(TensorDesc::new(vec![24], DType::F32));
    let f32_dummy = g_shapes.weight(TensorDesc::new(vec![1], DType::F32));
    let dst_s = g_shapes.output(TensorDesc::new(vec![1, 96], DType::F32));
    let base_op = Op::MoeFfn {
        x: xs,
        router_x: xs,
        router: rs,
        gate_exps: gu,
        up_exps: gu,
        down_exps: gu,
        in_scale: None,
        down_scale: Some(ds),
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
        dst: dst_s,
        ne: 96,
        n_expert: 24,
        n_used: 18,
        n_ff_exp: 96,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    };
    assert!(moe_grouped::moe_ffn_on_device(
        &base_op,
        &g_shapes,
        &MetalCfg::default()
    ));

    let mut ungated_op = base_op.clone();
    if let Op::MoeFfn {
        gate_exps,
        fused_gate_up,
        ungated,
        down_scale,
        weight_before,
        ..
    } = &mut ungated_op
    {
        *gate_exps = f32_dummy;
        *fused_gate_up = false;
        *ungated = true;
        *down_scale = None;
        *weight_before = true;
    }
    assert!(moe_grouped::moe_ffn_on_device(
        &ungated_op,
        &g_shapes,
        &MetalCfg::default()
    ));

    // Misaligned quantized inner dim falls back to host; F16/BF16 accept arbitrary dims.
    let mut misaligned = base_op.clone();
    if let Op::MoeFfn { ne, .. } = &mut misaligned {
        *ne = 80;
    }
    assert!(!moe_grouped::moe_ffn_on_device(
        &misaligned,
        &g_shapes,
        &MetalCfg::default()
    ));
    let f16_w = g_shapes.weight(TensorDesc::new(vec![24, 50, 35], DType::F16));
    let bf16_w = g_shapes.weight(TensorDesc::new(vec![24, 35, 50], DType::Bf16));
    let mut odd_float = base_op.clone();
    if let Op::MoeFfn {
        gate_exps,
        up_exps,
        down_exps,
        fused_gate_up,
        ne,
        n_ff_exp,
        ..
    } = &mut odd_float
    {
        *gate_exps = f16_w;
        *up_exps = f16_w;
        *down_exps = bf16_w;
        *fused_gate_up = false;
        *ne = 35;
        *n_ff_exp = 50;
    }
    assert!(moe_grouped::moe_ffn_on_device(
        &odd_float,
        &g_shapes,
        &MetalCfg::default()
    ));

    // Invalid bias / scale / weight_before combinations are refused by check_moe_routing.
    let mut bad_down = op.clone();
    if let Op::MoeFfn { down_scale, .. } = &mut bad_down {
        *down_scale = Some(router_b);
    }
    assert!(
        policy::check_moe_routing(&bad_down)
            .unwrap_err()
            .contains("down_scale with down_exps_b")
    );
    let mut bad_wb = op.clone();
    if let Op::MoeFfn { weight_before, .. } = &mut bad_wb {
        *weight_before = true;
    }
    assert!(
        policy::check_moe_routing(&bad_wb)
            .unwrap_err()
            .contains("weight_before")
    );
    let mut bad_ungated = op;
    if let Op::MoeFfn {
        fused_gate_up,
        ungated,
        ..
    } = &mut bad_ungated
    {
        *fused_gate_up = false;
        *ungated = true;
    }
    assert!(
        policy::check_moe_routing(&bad_ungated)
            .unwrap_err()
            .contains("gate_exps_b")
    );
}

#[test]
fn every_dyn_replay_kernel_exists_in_the_msl_library() {
    let kv = include_str!("../shaders/kv_cache.metal");
    for kern in [
        "writekv_dyn_f16",
        "writekv_dyn_f32",
        "writekv_dyn_bf16",
        "writekv_dyn_q8",
        "writekv_dyn_q4_0",
        "writekv_dyn_q4_1",
        "writekv_dyn_q5_0",
        "writekv_dyn_q5_1",
        "writekv_dyn_iq4_nl",
    ] {
        assert!(
            kv.contains(&format!("kernel void {kern}(")),
            "{kern} is missing from kv_cache.metal"
        );
    }

    let elem = include_str!("../shaders/elementwise_norms.metal");
    for kern in [
        "attn_temp_f32_dyn",
        "ssmax_f32_dyn",
        "penalties_f32",
        "penalties_f32_dyn",
        "hist_log_f32",
        "argmax_f32",
        "argmax_f32_stage1",
        "argmax_f32_stage2",
        "argmax_prob_f32",
        "argmax_prob_f32_stage1",
        "argmax_prob_f32_stage2",
    ] {
        assert!(
            elem.contains(&format!("kernel void {kern}(")),
            "{kern} is missing from elementwise_norms.metal"
        );
    }

    let rope = include_str!("../shaders/rope_ffn.metal");
    assert!(
        rope.contains("kernel void rope_f32_dyn("),
        "rope_f32_dyn is missing from rope_ffn.metal"
    );

    let moe = include_str!("../shaders/moe.metal");
    assert!(
        moe.contains("kernel void moe_route("),
        "moe_route is missing from moe.metal"
    );

    let attn = include_str!("../shaders/attention.metal");
    for kern in [
        "mla_f16kv_dyn",
        "mla_f16kv_ff_dyn",
        "mla_f16kv_bias_dyn",
        "mla_f16kv_ff_bias_dyn",
        "topk_mask_fill_f32_dyn",
        "topk_mask_set_f32_dyn",
        "lightning_indexer_f16kv_dyn",
        "lightning_indexer_cand_src_f16kv_dyn",
        "lightning_indexer_cand_dst_f16kv_dyn",
        "index_pool_select_f32_dyn",
        "attnvec_split_reduce_f32",
    ] {
        assert!(
            attn.contains(&format!("kernel void {kern}(")),
            "{kern} is missing from attention.metal"
        );
    }
    assert!(
        attn.contains("host_name(\"attnvec_dyn_split_f16kv_hd256\")"),
        "attnvec_dyn_split_f16kv_hd256 is missing from attention.metal"
    );
    for macro_call in [
        "MSA_INDEXER_DYN_KERNEL(msa_indexer_f32_dyn,",
        "MSA_INDEXER_DYN_KERNEL(msa_indexer_f16kv_dyn,",
        "MSA_ATTN_DYN_KERNEL(msa_attention_f32_dyn,",
        "MSA_ATTN_DYN_KERNEL(msa_attention_f16kv_dyn,",
    ] {
        assert!(
            attn.contains(macro_call),
            "{macro_call} is missing from attention.metal"
        );
    }
}

#[test]
fn swa_ring_kv_decode_position_and_plain_rope_static_walk_rules() {
    use infr_core::graph::{AttnMask, Graph, Op};
    use infr_core::tensor::TensorDesc;

    let hd = 64usize;
    let build_swa = |cap_rows: usize, window: usize, extra_causal_cap: Option<usize>| {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let q = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
        let k = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, 1, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, 1, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, 1, hd], DType::F32));
        g.push(Op::Rope {
            x,
            positions: pos,
            dst: q,
            rows: 1,
            n_head: 1,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox: false,
            backward: false,
        });
        g.push(Op::Rope {
            x,
            positions: pos,
            dst: k,
            rows: 1,
            n_head: 1,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            bias: None,
            neox: true,
            backward: false,
        });
        g.push(Op::WriteKv {
            src: k,
            cache: kc,
            rows: 1,
            row_stride: hd as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: hd as u32,
            scale: 0.125,
            mask: AttnMask::SlidingWindow(window),
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        if let Some(ccap) = extra_causal_cap {
            let ckc = g.input(TensorDesc::new(vec![ccap, 1, hd], DType::F16));
            let cvc = g.input(TensorDesc::new(vec![ccap, 1, hd], DType::F16));
            let cdst = g.output(TensorDesc::new(vec![1, 1, hd], DType::F32));
            g.push(Op::WriteKv {
                src: k,
                cache: ckc,
                rows: 1,
                row_stride: hd as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::Attention {
                q,
                k_cache: ckc,
                v_cache: cvc,
                dst: cdst,
                rows: 1,
                kv_len: 1,
                n_head: 1,
                n_kv: 1,
                head_dim: hd as u32,
                scale: 0.125,
                mask: AttnMask::Causal,
                pos: 0,
                sinks: None,
                key_bias: None,
                comp: None,
            });
        }
        (g, pos)
    };

    // Pure SWA ring (cap_rows=16 >= window=8): plain Rope static walk + wrap past cap_rows.
    let (g_ring, pos_id) = build_swa(16, 8, None);
    assert_eq!(policy::static_walk_live_positions(&g_ring), Ok(pos_id));
    assert!(policy::one_positions_tensor(&g_ring));
    assert!(policy::check_decode_position(&g_ring, 0, 1).is_ok());
    assert!(policy::check_decode_position(&g_ring, 16, 1).is_ok());
    assert!(policy::check_decode_position(&g_ring, 512, 32).is_ok());
    assert!(policy::check_decode_position(&g_ring, -1, 1).is_err());

    // Undersized SWA cache (cap_rows=8 < window=16): cannot wrap past cap_rows.
    let (g_short, _) = build_swa(8, 16, None);
    assert!(policy::check_decode_position(&g_short, 7, 1).is_ok());
    assert!(policy::check_decode_position(&g_short, 8, 1).is_err());

    // Hybrid SWA ring (cap=16, window=8) + causal layer (cap=32): wraps SWA, bounded by causal.
    let (g_hybrid, _) = build_swa(16, 8, Some(32));
    assert!(policy::check_decode_position(&g_hybrid, 20, 1).is_ok());
    assert!(policy::check_decode_position(&g_hybrid, 31, 1).is_ok());
    assert!(policy::check_decode_position(&g_hybrid, 32, 1).is_err());
}

#[test]
fn metal_advertises_exl3_dense_f16_unpadded() {
    assert_eq!(
        policy::EXL3_WEIGHTS,
        infr_core::Exl3Weights::DenseF16Unpadded
    );
}

#[test]
fn rope_sincos_max_matches_core_rope_angle_max_and_no_shader_uses_pow_on_theta() {
    let common = include_str!("../shaders/common.metal");
    let line = common
        .lines()
        .find(|l| l.contains("ROPE_SINCOS_MAX ="))
        .expect("ROPE_SINCOS_MAX definition in common.metal");
    let val_str = line
        .split('=')
        .nth(1)
        .expect("ROPE_SINCOS_MAX RHS")
        .trim()
        .trim_end_matches(';')
        .trim_end_matches('f');
    let parsed: f32 = val_str.parse().expect("parse ROPE_SINCOS_MAX");
    assert_eq!(
        parsed.to_bits(),
        infr_core::math::ROPE_ANGLE_MAX.to_bits(),
        "ROPE_SINCOS_MAX in common.metal drifted from infr_core::math::ROPE_ANGLE_MAX"
    );

    let rope_ffn = include_str!("../shaders/rope_ffn.metal");
    let attn = include_str!("../shaders/attention.metal");
    assert!(
        !rope_ffn.contains("pow(p.theta"),
        "rope_ffn.metal must read host rope_freqs instead of shader pow(p.theta, ...)"
    );
    assert!(
        !attn.contains("pow(p.theta"),
        "attention.metal must read host rope_freqs instead of shader pow(p.theta, ...)"
    );
}

/// Read a `constant [constexpr] uint <name> = <integer>[u];` back out of MSL source. Panics when
/// the declaration is missing or malformed so shader drift fails the test instead of passing
/// silently.
fn msl_const_u32(src: &str, name: &str) -> u32 {
    for line in src.lines() {
        let code = line.split("//").next().unwrap_or("").trim();
        let Some(rest) = code.strip_prefix("constant ") else {
            continue;
        };
        let rest = rest.strip_prefix("constexpr ").unwrap_or(rest).trim_start();
        let Some(rest) = rest.strip_prefix("uint ") else {
            continue;
        };
        let Some((lhs, rhs)) = rest.split_once('=') else {
            continue;
        };
        if lhs.trim() == name {
            let val = rhs.trim().trim_end_matches(';').trim();
            return val
                .strip_suffix('u')
                .unwrap_or(val)
                .parse()
                .unwrap_or_else(|e| panic!("`{name} = {val}` is not a u32: {e}"));
        }
    }
    panic!("`constant [constexpr] uint {name}` not found in the shader source");
}

/// `elementwise_norms.metal` uses `HC_MAX` in two kernels guarded by `HYPER_CONNECT_MAX_MULT` on
/// the host: `hyper_mix_one` has no bounds check on `m[HC_MAX*HC_MAX]` (wider admitted streams
/// read/write past the private array), whereas `altup_predict_f32` guards `xv[HC_MAX]` with
/// `if (p.n_altup <= HC_MAX)` so raising the host bound without `HC_MAX` silently sends
/// `HC_MAX < n_altup <= HYPER_CONNECT_MAX_MULT` into the non-in-place-safe `else` branch and
/// corrupts `dst == x`.
#[test]
fn hyper_mix_bound_matches_host() {
    let src = include_str!("../shaders/elementwise_norms.metal");
    assert_eq!(
        msl_const_u32(src, "HC_MAX"),
        infr_core::graph::HYPER_CONNECT_MAX_MULT,
        "elementwise_norms.metal's HC_MAX drifted from HYPER_CONNECT_MAX_MULT"
    );
    assert!(
        src.contains("float m[HC_MAX*HC_MAX];"),
        "elementwise_norms.metal's hyper_mix matrix is no longer sized by HC_MAX"
    );
    assert!(
        src.contains("float xv[HC_MAX];"),
        "elementwise_norms.metal's altup_predict cache is no longer sized by HC_MAX"
    );
}
