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
    for &dt in EMBED_GATHER_DTYPES {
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
