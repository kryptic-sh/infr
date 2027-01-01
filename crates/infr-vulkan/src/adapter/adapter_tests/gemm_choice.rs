//! The GEMM kernel choosers' and routing predicates, and the split-K plans.

use super::*;

/// `lower_op` sends an F16/F32 `Op::Linear` to `float_linear` ahead of the multi-row GEMV, the
/// int8 coopmat tier and the native GEMV/GEMM arms. `F16` now carries a `_cm8` build wired
/// directly into `float_linear` / `fused_prefill_gemm`, while `F32` has none and neither float
/// format has a build in the quantized-only tiers below.
#[test]
fn float_weights_skip_native_tiers() {
    use infr_core::DType::{F16, F32};
    for dt in [F16, F32] {
        assert!(!native_dense_supported(dt), "{dt:?}");
        assert!(
            crate::kernels::native_mrow_kernel_name(dt).is_none(),
            "{dt:?}"
        );
        assert!(
            crate::kernels::native_mmv_mrow_kernel_name(dt).is_none(),
            "{dt:?}"
        );
        assert!(
            i8cm_kq_choice(dt, 512, 4096, 4096, 0, 96, 2).is_none(),
            "{dt:?}"
        );
        assert!(crate::linear::dense_stream_supported(dt), "{dt:?}");
    }
    assert!(
        crate::kernels::native_gemm_warp_cm8_build_spv(F16).is_some(),
        "F16 has a _cm8 build routed through float_linear"
    );
    assert!(
        crate::kernels::native_gemm_warp_cm8_build_spv(F32).is_none(),
        "F32 has no _cm8 build"
    );
}

/// The 8x8x16 `_cm8` cooperative-matrix tier (Intel Arc/Xe2 XMX) covers all 21 supported formats
/// with paired plain + `_res` SPIR-V modules, and `cm8_gemm_ok` gates on `gemm.cm8`, 8x8x16
/// capability, resident weight buffer, `route_caps`, shape divisibility (`in_f % 64`,
/// `out_f % 128`), and supported dtype without needing an Xe2 GPU.
#[test]
fn cm8_gemm_ok_routes_all_supported_formats_and_gates_caps_and_shape() {
    use infr_core::DType::*;
    use infr_core::backend::{COOPMAT_TILE_8, COOPMAT_TILE_16, Capabilities};

    let supported = [
        (F16, "native_gemm_warp_f16_cm8"),
        (Bf16, "native_gemm_warp_bf16_cm8"),
        (Q4_0, "native_gemm_warp_q4_0_cm8"),
        (Q5_0, "native_gemm_warp_q5_0_cm8"),
        (Q5_1, "native_gemm_warp_q5_1_cm8"),
        (Q2K, "native_gemm_warp_q2k_cm8"),
        (Q3K, "native_gemm_warp_q3k_cm8"),
        (Q4K, "native_gemm_warp_q4k_cm8"),
        (Q5K, "native_gemm_warp_q5k_cm8"),
        (Q6K, "native_gemm_warp_q6k_cm8"),
        (Q8_0, "native_gemm_warp_q8_0_cm8"),
        (Iq4Nl, "native_gemm_warp_iq4nl_cm8"),
        (Iq4Xs, "native_gemm_warp_iq4xs_cm8"),
        (Mxfp4, "native_gemm_warp_mxfp4_cm8"),
        (Nvfp4, "native_gemm_warp_nvfp4_cm8"),
        (Q2_0, "native_gemm_warp_q2_0_cm8"),
        (Pq2_0, "native_gemm_warp_pq2_0_cm8"),
        (Q1_0, "native_gemm_warp_q1_0_cm8"),
        (Pq1_0, "native_gemm_warp_pq1_0_cm8"),
        (Tq1_0, "native_gemm_warp_tq1_0_cm8"),
        (Ptq1_0, "native_gemm_warp_ptq1_0_cm8"),
    ];
    let unsupported = [
        F32, Q4_1, Tq2_0, Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S,
    ];

    let caps_cm8 = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_8),
        ..Capabilities::default()
    };
    let caps_cm16 = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_16),
        ..Capabilities::default()
    };
    let caps_none = Capabilities::default();
    let on = crate::tuning::Tuning {
        gemm_cm8: true,
        ..Default::default()
    };
    let off = crate::tuning::Tuning {
        gemm_cm8: false,
        ..Default::default()
    };

    for (dt, expected_stem) in supported {
        let (name, spv) = crate::kernels::native_gemm_warp_cm8_build_spv(dt)
            .unwrap_or_else(|| panic!("{dt:?} missing _cm8 build"));
        assert_eq!(name, expected_stem, "{dt:?}");
        assert!(!spv.is_empty(), "{dt:?} _cm8 spv empty");

        let (res_name, res_spv) = crate::kernels::native_gemm_warp_cm8_res_build_spv(dt)
            .unwrap_or_else(|| panic!("{dt:?} missing _cm8_res build"));
        assert_eq!(res_name, format!("{expected_stem}_res"), "{dt:?}");
        assert!(!res_spv.is_empty(), "{dt:?} _cm8_res spv empty");

        let route_on = gemm_route_caps(&caps_cm8, dt, true, true, true);
        assert!(route_on.is_none(), "{dt:?}");
        assert!(
            cm8_gemm_ok(&caps_cm8, &on, &route_on, dt, true, true, 256, 256),
            "{dt:?} should route to _cm8 on 8x8x16 caps"
        );
        // The tile alone, which another parameter may have asked for, is not enough.
        assert!(!cm8_gemm_ok(
            &caps_cm8, &off, &None, dt, true, true, 256, 256
        ));
        // Rejects 16x16x16, non-coopmat, streamed weight, gemm_ok=false, and unaligned shapes.
        assert!(!cm8_gemm_ok(
            &caps_cm16, &on, &None, dt, true, true, 256, 256
        ));
        assert!(!cm8_gemm_ok(
            &caps_none, &on, &None, dt, true, true, 256, 256
        ));
        assert!(!cm8_gemm_ok(
            &caps_cm8, &on, &None, dt, true, false, 256, 256
        ));
        assert!(!cm8_gemm_ok(
            &caps_cm8, &on, &None, dt, false, true, 256, 256
        ));
        assert!(!cm8_gemm_ok(&caps_cm8, &on, &None, dt, true, true, 96, 256));
        assert!(!cm8_gemm_ok(
            &caps_cm8, &on, &None, dt, true, true, 256, 192
        ));

        // Respects gemm.float_coopmat / gemm.quant_coopmat / coopmat=false via route_caps.
        let is_float = matches!(dt, F16 | Bf16);
        let route_off = gemm_route_caps(&caps_cm8, dt, !is_float, is_float, true);
        assert!(route_off.is_some(), "{dt:?}");
        assert!(
            !cm8_gemm_ok(&caps_cm8, &on, &route_off, dt, true, true, 256, 256),
            "{dt:?} must respect route_caps disable"
        );
        let route_no_coopmat = gemm_route_caps(&caps_cm8, dt, true, true, false);
        assert!(!cm8_gemm_ok(
            &caps_cm8,
            &on,
            &route_no_coopmat,
            dt,
            true,
            true,
            256,
            256
        ));
    }

    for dt in unsupported {
        assert!(
            crate::kernels::native_gemm_warp_cm8_build_spv(dt).is_none(),
            "{dt:?} should not have a _cm8 build"
        );
        assert!(
            crate::kernels::native_gemm_warp_cm8_res_build_spv(dt).is_none(),
            "{dt:?} should not have a _cm8_res build"
        );
        assert!(
            !cm8_gemm_ok(&caps_cm8, &on, &None, dt, true, true, 256, 256),
            "{dt:?} should not route to _cm8"
        );
    }
}

/// The int8 coopmat K-quant tile: the large tile once its own grid fills the device, the
/// medium one below that, and nothing for a dtype, k, weight offset or width off every tile
/// or a grid a 1-D workgroup id cannot reach.
#[test]
fn i8cm_kq_choice_picks_by_fill_and_shape() {
    use crate::kernels::I8cmTile::{L, M};
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Mxfp4, Pq2_0, Q2_0, Q2K, Q3K, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K, Q6K, Q8_0,
    };
    const CU: u32 = 96;
    // The large tile's fill per CU, as the 7900 XTX resolves it.
    let l = crate::tuning::tests::fixture_tuning("rx7900xtx-amdwin").i8cm_kq_l_fill_per_cu;
    // Qwen3-1.7B at pp512: the fused gate/up fills the device with the large tile; the
    // 2048-wide projections and the narrow K/V ones do not.
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 12288, 0, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2048, 0, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Q6K, 512, 6144, 2048, 0, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Q5K, 512, 2048, 1024, 0, CU, l), Some(M));
    for dt in [Q3K, Q2K, Iq4Xs] {
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 12288, 0, CU, l), Some(L));
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 2048, 0, CU, l), Some(M));
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 2048, 128, CU, l), None);
    }
    assert_eq!(i8cm_kq_choice(Q2_0, 512, 2048, 12288, 0, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Q2_0, 512, 2048, 2048, 0, CU, l), Some(M));
    // Q2_0 block alignment is 64: an odd 64-multiple of k (192) is off M's BK_STEP=4 (128),
    // so it falls back to L when out_f % 128 == 0 and returns None otherwise; w_off % 64 == 0
    // is accepted while 32 is rejected.
    assert_eq!(i8cm_kq_choice(Q2_0, 128, 192, 128, 64, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Q2_0, 128, 192, 64, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q2_0, 128, 256, 128, 32, CU, l), None);
    // PQ2_0 block alignment is 128: k and w_off must be multiples of 128; 64/192 are rejected.
    assert_eq!(i8cm_kq_choice(Pq2_0, 512, 2048, 12288, 0, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Pq2_0, 512, 2048, 2048, 0, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Pq2_0, 128, 256, 64, 128, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Pq2_0, 128, 192, 128, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Pq2_0, 128, 256, 128, 64, CU, l), None);
    // 32-element formats (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4): 32-element block alignment
    // accepts odd 32-multiple w_off (32); odd 64-multiple k (192) falls back to L (BK_STEP=2);
    // odd 32-multiple k (96) is off both tiles and returns None.
    for dt in [Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Iq4Nl, Mxfp4] {
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 12288, 0, CU, l), Some(L));
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 2048, 0, CU, l), Some(M));
        assert_eq!(i8cm_kq_choice(dt, 128, 256, 64, 32, CU, l), Some(M));
        assert_eq!(i8cm_kq_choice(dt, 128, 192, 128, 32, CU, l), Some(L));
        assert_eq!(i8cm_kq_choice(dt, 128, 192, 64, 0, CU, l), None);
        assert_eq!(i8cm_kq_choice(dt, 128, 96, 128, 0, CU, l), None);
    }
    // NVFP4 (64-element block alignment): same tile rules as Q2_0.
    assert_eq!(
        i8cm_kq_choice(infr_core::DType::Nvfp4, 512, 2048, 12288, 0, CU, l),
        Some(L)
    );
    assert_eq!(
        i8cm_kq_choice(infr_core::DType::Nvfp4, 512, 2048, 2048, 0, CU, l),
        Some(M)
    );
    assert_eq!(
        i8cm_kq_choice(infr_core::DType::Nvfp4, 128, 256, 128, 32, CU, l),
        None
    );
    // The threshold scales with the device.
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2048, 0, 32, l), Some(L));
    // A width the large tile cannot cover takes the medium one even when it would fill.
    assert_eq!(i8cm_kq_choice(Q4K, 4096, 2048, 64 * 401, 0, CU, l), Some(M));
    assert_eq!(
        i8cm_kq_choice(infr_core::DType::Tq2_0, 512, 2048, 2048, 0, CU, l),
        None
    );
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2080, 2048, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2048, 128, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2016, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q4K, 8192, 2048, 151_936, 0, CU, l), None);
}

/// The dp4a K-quant GEMM takes a K-quant Linear past one half token tile whose k, weight
/// offset and width fit its tile and whose grid a 1-D workgroup id reaches; everything else
/// keeps the per-dtype mmq tile, as does every shape with `gemm.dp4a_kq` off.
#[test]
fn dp4a_kq_ok_gates_dtype_shape_and_rows() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::{Q4K, Q5K, Q6K, Q8_0};
    let on = fixture_tuning("unknown");
    assert!(dp4a_kq_ok(&on, Q4K, 128, 2048, 12288, 0));
    assert!(dp4a_kq_ok(&on, Q5K, 512, 2048, 1024, 0));
    assert!(dp4a_kq_ok(&on, Q6K, 128, 6144, 2048, 0));
    assert!(dp4a_kq_ok(&on, Q4K, 65, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 64, 2048, 2048, 0));
    let low = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.dp4a_kq_min_rows=32")]);
    assert!(dp4a_kq_ok(&low, Q4K, 33, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&low, Q4K, 32, 2048, 2048, 0));
    let high = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.dp4a_kq_min_rows=128")]);
    assert!(!dp4a_kq_ok(&high, Q4K, 128, 2048, 2048, 0));
    assert!(dp4a_kq_ok(&high, Q4K, 129, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q8_0, 128, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 128, 2080, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 128, 2048, 2048, 128));
    assert!(!dp4a_kq_ok(&on, Q4K, 128, 2048, 2016, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 128 * 1024, 2048, 151_936, 0));
    let off = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.dp4a_kq=false")]);
    assert!(!dp4a_kq_ok(&off, Q4K, 128, 2048, 12288, 0));
}

/// `mmq_wide_ok` gates on `gemm.mmq_wide` (`off` / `128x64` / `128x128`), `gemm.mmq_wide_min_m`,
/// supported dtypes, `in_f % 64`, `out_f % bn`, format-specific `w_off` alignment, and the
/// device's shared-memory budget (both plain and `lo`).
#[test]
fn mmq_wide_ok_gates_tile_min_m_dtype_shape_and_shared() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Mxfp4, Pq2_0, Q2_0, Q2K, Q4_0, Q4K, Q5_0, Q5_1, Q5K, Q6K, Q8_0,
    };
    const SH32K: usize = 32 * 1024;

    let off = fixture_tuning("unknown");
    assert!(!mmq_wide_ok(&off, SH32K, Q4K, false, 128, 2048, 2048, 0));

    let t64 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.mmq_wide=128x64")]);
    for dt in [
        Q4K, Q5K, Q6K, Q5_0, Q5_1, Q8_0, Q4_0, Iq4Nl, Iq4Xs, Mxfp4, Q2_0, Pq2_0,
    ] {
        for lo in [false, true] {
            assert!(mmq_wide_ok(&t64, SH32K, dt, lo, 65, 256, 64, 0));
            assert!(!mmq_wide_ok(&t64, SH32K, dt, lo, 64, 256, 64, 0));
        }
    }
    // Unsupported dtype, zero or unaligned k/n/w_off, and insufficient shared memory.
    assert!(!mmq_wide_ok(&t64, SH32K, Q2K, false, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 0, 128, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 256, 0, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q8_0, false, 128, 96, 128, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 256, 96, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 256, 128, 32));
    assert!(!mmq_wide_ok(&t64, SH32K, Q6K, false, 128, 256, 128, 128));
    assert!(mmq_wide_ok(&t64, SH32K, Q5_0, false, 128, 1152, 64, 32));
    assert!(mmq_wide_ok(&t64, SH32K, Q5_1, true, 128, 1152, 64, 32));
    assert!(mmq_wide_ok(&t64, SH32K, Q8_0, true, 128, 1152, 64, 32));
    assert!(mmq_wide_ok(&t64, SH32K, Q4_0, true, 128, 1152, 64, 32));
    assert!(mmq_wide_ok(&t64, SH32K, Iq4Nl, true, 128, 1152, 64, 32));
    assert!(mmq_wide_ok(&t64, SH32K, Mxfp4, true, 128, 1152, 64, 32));
    assert!(mmq_wide_ok(&t64, SH32K, Iq4Xs, true, 128, 512, 64, 256));
    assert!(!mmq_wide_ok(&t64, SH32K, Iq4Xs, false, 128, 128, 64, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Iq4Xs, false, 128, 512, 64, 128));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4_0, false, 128, 1152, 64, 16));
    assert!(!mmq_wide_ok(&t64, SH32K, Iq4Nl, false, 128, 1152, 64, 16));
    assert!(!mmq_wide_ok(&t64, SH32K, Mxfp4, false, 128, 1152, 64, 16));
    assert!(!mmq_wide_ok(&t64, SH32K, Q5_0, false, 128, 1152, 64, 16));
    assert!(!mmq_wide_ok(&t64, SH32K, Q5_1, false, 128, 1152, 64, 16));
    assert!(mmq_wide_ok(&t64, SH32K, Q2_0, false, 128, 1152, 64, 64));
    assert!(mmq_wide_ok(&t64, SH32K, Q2_0, true, 128, 1152, 64, 128));
    assert!(!mmq_wide_ok(&t64, SH32K, Q2_0, false, 128, 1152, 64, 32));
    assert!(!mmq_wide_ok(&t64, SH32K, Q2_0, true, 128, 96, 64, 0));
    assert!(mmq_wide_ok(&t64, SH32K, Pq2_0, false, 128, 1152, 64, 128));
    assert!(mmq_wide_ok(&t64, SH32K, Pq2_0, true, 128, 1152, 64, 256));
    assert!(!mmq_wide_ok(&t64, SH32K, Pq2_0, false, 128, 1152, 64, 64));
    assert!(!mmq_wide_ok(&t64, SH32K, Pq2_0, true, 128, 192, 64, 0));
    // Q5_K: its 256-element superblock gives it Q4_K's 64-element k and 256-element weight-offset
    // alignment, and its 128x64 builds the same shared-memory sizes.
    assert!(mmq_wide_ok(&t64, SH32K, Q5K, false, 128, 256, 128, 0));
    assert!(mmq_wide_ok(&t64, SH32K, Q5K, true, 128, 256, 64, 256));
    assert!(!mmq_wide_ok(&t64, SH32K, Q5K, false, 128, 256, 64, 128));
    assert!(!mmq_wide_ok(&t64, SH32K, Q5K, false, 128, 512, 64, 192));
    assert!(!mmq_wide_ok(&t64, SH32K, Q5K, false, 128, 96, 64, 0));
    // Plain 128x64 (15,360 B) fits 16 KB, its split two-code build (24,576 B) does not.
    assert!(mmq_wide_ok(&t64, 16 * 1024, Q5K, false, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&t64, 16 * 1024, Q5K, true, 128, 256, 128, 0));

    let t128 = fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "gemm.mmq_wide=128x128,gemm.mmq_wide_min_m=128")],
    );
    assert!(mmq_wide_ok(&t128, SH32K, Q4K, true, 128, 256, 128, 256));
    assert!(!mmq_wide_ok(&t128, SH32K, Q4K, true, 127, 256, 128, 256));
    assert!(!mmq_wide_ok(&t128, SH32K, Q4K, false, 128, 256, 64, 0));
    // Tight shared-memory cap allows plain 128x128 (20,480 B) but rejects lo (29,696 B).
    assert!(mmq_wide_ok(&t128, 24 * 1024, Q4K, false, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&t128, 24 * 1024, Q4K, true, 128, 256, 128, 0));
    assert!(mmq_wide_ok(&t128, SH32K, Q5K, true, 128, 256, 128, 256));
    assert!(!mmq_wide_ok(&t128, 24 * 1024, Q5K, true, 128, 256, 128, 0));
    // The joint two-code build (`gemm.mmq_lo_joint`) stages half as much, so it fits where the
    // split one (24,576 B) does not; one code is not affected, and a format without a joint build
    // is held to its split one (22,016 B).
    const SH12K: usize = 12 * 1024;
    let joint = fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "gemm.mmq_wide=128x64,gemm.mmq_lo_joint=true")],
    );
    assert!(!mmq_wide_ok(&t64, SH12K, Q4K, true, 128, 256, 128, 0));
    assert!(mmq_wide_ok(&joint, SH12K, Q4K, true, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&joint, SH12K, Q4K, false, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&t64, SH12K, Q5K, true, 128, 256, 128, 0));
    assert!(mmq_wide_ok(&joint, SH12K, Q5K, true, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&joint, SH12K, Q5K, false, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&joint, SH12K, Q2_0, true, 128, 256, 128, 0));
    assert!(mmq_wide_ok(&joint, SH32K, Q2_0, true, 128, 256, 128, 0));
}

/// `gemm.mmq_lo_joint` picks the joint form only where a joint build exists: every format
/// with a 64x64 `_lo` build resolves to a build, Q4_0 and IQ4_XS fall back to Split, and the
/// other formats (with no `_lo` build) stay on Split.
#[test]
fn lo_form_picks_joint_only_where_a_joint_build_exists() {
    use crate::kernels::{LoForm, native_gemm_mmq_lo_spv};
    use crate::tuning::tests::fixture_tuning_env;
    use infr_core::DType::{Iq4Xs, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K, Q6K, Q8_0};
    let joint = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.mmq_lo_joint=true")]);
    for dt in [Q4K, Q6K, Q5_0, Q5_1, Q8_0, Q4_1, Q5K] {
        assert_eq!(lo_form(&joint, dt), LoForm::Joint, "{dt:?}");
        assert!(
            native_gemm_mmq_lo_spv(dt, LoForm::Joint).is_some(),
            "{dt:?}"
        );
    }
    for dt in [Q4_0, Iq4Xs] {
        assert_eq!(lo_form(&joint, dt), LoForm::Split, "{dt:?}");
        assert!(
            native_gemm_mmq_lo_spv(dt, LoForm::Split).is_some(),
            "{dt:?}: two-code build"
        );
    }
    for dt in crate::tuning::MMQ_DTYPES.iter().map(|&(_, dt)| dt) {
        let form = lo_form(&joint, dt);
        if native_gemm_mmq_lo_spv(dt, LoForm::Split).is_some() {
            assert!(
                native_gemm_mmq_lo_spv(dt, form).is_some(),
                "{dt:?}: lo_form chose {form:?} without a build"
            );
        } else {
            assert_eq!(form, LoForm::Split, "{dt:?}: no build to choose");
        }
    }
    let split = fixture_tuning_env("unknown", &[]);
    for dt in crate::tuning::MMQ_DTYPES.iter().map(|&(_, dt)| dt) {
        assert_eq!(lo_form(&split, dt), LoForm::Split, "{dt:?}");
    }
}

/// [`split_k_window`] for `cu` compute units at the defaults, with the CU scaling on (`true`,
/// as the `amd-proprietary-split-k` row sets it) or off (every other driver).
fn window(cu: u32, scale: bool) -> usize {
    let mut t = crate::tuning::tests::fixture_tuning("unknown");
    t.split_k_scale_by_cu = scale;
    split_k_window(&t, cu)
}

/// With the compute-unit count known, the window scales with it: on a 96-CU part the
/// 128-wg pp512 projections the fixed window left on the plain tile now split, and a filled
/// grid still does not.
#[test]
fn split_k_plan_scales_with_compute_units() {
    // (m, in_f, out_f) → splits on 96 CUs: Qwen3-30B-A3B attn_output, SmolLM3 ffn_down,
    // ERNIE-4.5 shared-expert up (192 wgs), and a filled 384-wg grid.
    assert_eq!(
        split_k_plan(512, 4096, 2048, window(96, true), 1024, 8, 0),
        8
    );
    assert_eq!(
        split_k_plan(512, 11008, 2048, window(96, true), 1024, 8, 0),
        8
    );
    assert_eq!(
        split_k_plan(512, 2560, 3072, window(96, true), 1024, 8, 0),
        4
    );
    assert_eq!(
        split_k_plan(512, 2048, 6144, window(96, true), 1024, 8, 0),
        1
    );
    // The fixed window leaves the 128-wg shape whole.
    assert_eq!(
        split_k_plan(512, 4096, 2048, window(0, true), 1024, 8, 0),
        1
    );
    // `split_k.min_k` and `split_k.max_splits` overrides change the floor and cap cleanly.
    let tuned_min_k = crate::tuning::tests::fixture_tuning_env(
        "rx7900xtx-amdwin",
        &[("INFR_TUNE", "split_k.min_k=4096,split_k.max_splits=16")],
    );
    assert_eq!(split_k_plan_for(&tuned_min_k, 96, 512, 2560, 2048), 1);
    assert_eq!(split_k_plan_for(&tuned_min_k, 96, 64, 4096, 1024), 16);
    let disabled = crate::tuning::tests::fixture_tuning_env(
        "rx7900xtx-amdwin",
        &[("INFR_TUNE", "split_k.max_splits=1")],
    );
    assert_eq!(split_k_plan_for(&disabled, 96, 512, 4096, 2048), 1);
}

/// A small or unknown CU count never narrows the window below the fixed one: every shape
/// splits exactly as the fixed window splits it (the 2-CU iGPU and the unknown-count case
/// behave as before the count was used).
#[test]
fn split_k_plan_small_or_unknown_cu_is_the_fixed_window() {
    for cu in [0u32, 1, 2, 16, 31, 32] {
        for &m in &[1usize, 16, 64, 256, 512, 1024] {
            for &(in_f, out_f) in &[(4096usize, 2048usize), (2048, 512), (262144, 2816)] {
                assert_eq!(
                    split_k_plan(m, in_f, out_f, window(cu, true), 1024, 8, 0),
                    split_k_plan(m, in_f, out_f, window(0, true), 1024, 8, 0),
                    "cu={cu} m={m} in_f={in_f} out_f={out_f}"
                );
            }
        }
    }
    // The DiffusionGemma soft-embedding shape (m=256, k=262144, n=2816 → 88 wgs) keeps its
    // split on 2 CUs — a narrower window would drop it to the slow `matmul_proj` tile.
    assert_eq!(
        split_k_plan(256, 262144, 2816, window(2, true), 1024, 8, 0),
        2
    );
}

/// Only the measured driver gets the scaled window: with `split_k.scale_by_cu` off (every
/// driver but the AMD proprietary one) the CU count is ignored, and the two local devices
/// resolve the scaling exactly as the old driver rule did.
#[test]
fn split_k_scaling_is_limited_to_the_measured_driver() {
    assert_eq!(window(96, true), 384);
    assert_eq!(window(96, false), 128);
    assert_eq!(
        split_k_plan(512, 4096, 2048, window(96, false), 1024, 8, 0),
        1,
        "an unmeasured driver must keep the fixed window"
    );
    for (fixture, scaled) in [
        ("rx7900xtx-amdwin", true),
        ("raphael-igpu-amdwin", true),
        ("rx7900xtx-radv", false),
        ("nvidia-rtx2080ti", false),
        ("intel-arc-a770-anv", false),
        ("unknown", false),
    ] {
        let t = crate::tuning::tests::fixture_tuning(fixture);
        assert_eq!(t.split_k_scale_by_cu, scaled, "{fixture}");
    }
}

/// The DiffusionGemma SC soft-embedding GEMM (`m = 256`, `in_f = 262144`, `out_f = 2816`, the
/// `lin_vocab_in` profile label) on the RADV RDNA3 fixture: `gemm.float_coopmat` is off there
/// (`radv-rdna3-float-coopmat-off`), so the Linear takes the non-coopmat wide float FMA tile
/// (`native_gemm_fma_wide_f16_t64`, f32 activations) instead of the coopmat split-K warptile
/// `split_k_plan` would pick. That is the measured route: the coopmat warptile took ~36 ms/step
/// at 2 splits against the FMA tile's ~20 ms, and the FMA tile's own slice count is flat (1, 2,
/// 4 and 8 slices each ~20 ms), so the window stays at 2 splits and the FMA plan at BN=64 with
/// `gemm_kq_fma.split_k_per_cu` slices.
#[test]
fn diffusion_gemma_sc_embt_routes_to_the_fma_wide_tile_on_radv() {
    use infr_core::DType::F16;
    use infr_core::backend::{COOPMAT_TILE_16, Capabilities};

    let t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    // The fixture's own facts (tuning/fixtures.toml: 96 CUs, 64 KB shared memory, 16x16x16 f16
    // coopmat) and its resolved fill knobs.
    let facts = crate::tuning::tests::fixture("rx7900xtx-radv");
    let (cu, shared) = (facts.compute_units as usize, facts.max_shared_memory);
    let max_x = crate::recorder::Recorder::MAX_GROUP_COUNT_X;
    assert_eq!((cu, shared), (96, 64 * 1024));
    assert_eq!(t.gemm_kq_fma_split_k_per_cu, 8);
    assert_eq!(t.gemm_kq_fma_wide_fill_per_cu, 1);
    assert_eq!(
        split_k_plan_for(&t, facts.compute_units, 256, 262144, 2816),
        2
    );
    assert!(
        !t.gemm_float_coopmat,
        "the RADV RDNA3 row routes float Linears to the non-coopmat FMA tile"
    );
    assert_eq!(
        fma_wide_plan(
            256,
            262144,
            2816,
            cu,
            shared,
            max_x,
            KqFmaFill::fma_wide(&t)
        ),
        Some((64, 8)),
        "the unmodified RADV fixture takes the FMA-wide tile at BN=64 with 8 slices"
    );
    let caps = Capabilities {
        compute_units: facts.compute_units,
        max_shared_memory_bytes: shared,
        coopmat_f16: facts.matrix_units.then_some(COOPMAT_TILE_16),
        i8_dot: facts.dot_accelerated,
        ..Capabilities::default()
    };
    assert!(caps.f16_coopmat());
    let route_caps = gemm_route_caps(&caps, F16, t.gemm_float_coopmat, t.gemm_quant_coopmat, true)
        .expect("gemm.float_coopmat is off on this fixture");
    let vk = infr_core::config::VulkanCfg::default();
    let tier = NcTier {
        caps: &route_caps,
        vk: &vk,
        tuning: &t,
        max_x,
        demote_int8_mrow: false,
    };
    assert_eq!(
        nc_gemm_choice(tier, &Graph::new(), F16, true, 256, 262144, 2816, 0),
        Some(NcGemm::FmaWide { bn: 64, splits: 8 })
    );

    let plan = |per_cu: usize, wide_fill_per_cu: usize| {
        let mut t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
        t.gemm_kq_fma_split_k_per_cu = per_cu;
        t.gemm_kq_fma_wide_fill_per_cu = wide_fill_per_cu;
        fma_wide_plan(
            256,
            262144,
            2816,
            cu,
            shared,
            max_x,
            KqFmaFill::fma_wide(&t),
        )
    };
    // The measured slice sweep: per_cu 0, 1, 2, 4 and 8 give 1, 2, 4, 8 and 8 slices.
    assert_eq!(plan(0, 1), Some((64, 1)));
    assert_eq!(plan(1, 1), Some((64, 2)));
    assert_eq!(plan(2, 1), Some((64, 4)));
    assert_eq!(plan(4, 1), Some((64, 8)));
    assert_eq!(plan(8, 1), Some((64, 8)));
    // `wide_fill_per_cu = 0` takes the BN=128 tile (measured 11.5% faster on this shape, but it
    // regresses small-m F16/F32 prefill on the same card, so the default stays 1).
    assert_eq!(plan(8, 0), Some((128, 8)));
}

/// #6: the extracted `split_k_plan` must reproduce the copy-pasted narrow-grid/splits formula
/// exactly (it fed the resident native-quant arm, the F16 split-K arm, and the streamed route)
/// when the compute-unit count is unknown.
#[test]
fn split_k_plan_matches_inline_formula() {
    let inline = |m: usize, in_f: usize, out_f: usize| -> usize {
        let narrow_grid = m.div_ceil(64) * (out_f / 128).max(1);
        if out_f.is_multiple_of(128) && in_f >= 1024 && narrow_grid < 128 {
            (256 / narrow_grid).next_power_of_two().clamp(1, 8)
        } else {
            1
        }
    };
    for &m in &[1usize, 16, 17, 64, 128, 256, 512, 1024] {
        for &in_f in &[256usize, 512, 1024, 2048, 4096, 6144, 262144] {
            for &out_f in &[128usize, 256, 512, 1024, 1152, 2048, 2816, 4096, 6144, 8192] {
                assert_eq!(
                    split_k_plan(m, in_f, out_f, window(0, true), 1024, 8, 0),
                    inline(m, in_f, out_f),
                    "split_k_plan mismatch at m={m} in_f={in_f} out_f={out_f}"
                );
            }
        }
    }
}

/// `split_k.min_k_per_split` gates a half-filled grid (above half the window) on the per-split
/// depth `k / splits`; a grid at or below half the window keeps its split regardless (filling
/// the device wins) and `0` accepts every split.
#[test]
fn split_k_depth_gate_refuses_half_filled_grids_only() {
    // 88-wg grids (m=256, n=2816) split 2 ways: k=2112 leaves 1056 per split (below 2048, so
    // the direct tile), k=4096 leaves exactly 2048 and k=8192 keeps its 2-way split.
    assert_eq!(split_k_plan(256, 2112, 2816, 128, 1024, 8, 2048), 1);
    assert_eq!(split_k_plan(256, 4096, 2816, 128, 1024, 8, 2048), 2);
    assert_eq!(split_k_plan(256, 8192, 2816, 128, 1024, 8, 2048), 2);
    // A 64-wg grid is half the window: the 4-way split fills the device and is exempt even
    // though each split is only 704 deep.
    assert_eq!(split_k_plan(256, 2816, 2048, 128, 1024, 8, 2048), 4);
    // The 66-wg gate band (m=128, n=4224) splits 4 ways: k=2816 leaves 704 per split and stops
    // splitting, k=8192 leaves exactly 2048 and keeps its 4 splits.
    assert_eq!(split_k_plan(128, 2816, 4224, 128, 1024, 8, 2048), 1);
    assert_eq!(split_k_plan(128, 8192, 4224, 128, 1024, 8, 2048), 4);
    // `min_k_per_split = 0` accepts every split; `max_splits = 1` still disables split-K.
    assert_eq!(split_k_plan(256, 2112, 2816, 128, 1024, 8, 0), 2);
    assert_eq!(split_k_plan(256, 2112, 2816, 128, 1024, 1, 2048), 1);
}

/// The fp32 K-quant tile's split-K plan fills the device at a small grid, and backs off to a
/// smaller slice count rather than cut k off a 256-element block boundary.
#[test]
fn kq_fma_split_plan_fills_the_grid_and_keeps_k_block_aligned() {
    // A grid that already fills the device takes no slices; a tiny one takes the maximum.
    assert_eq!(kq_fma_split_plan(4096, 4096, 8192, 64, 36, 8, 256), 1);
    assert_eq!(kq_fma_split_plan(2, 4096, 256, 64, 36, 8, 256), 8);
    // k must stay a whole number of 256-element blocks per slice: 768 is three blocks, which
    // cannot halve, so the plan backs all the way off to the direct tile.
    assert_eq!(kq_fma_split_plan(2, 768, 256, 64, 36, 8, 256), 1);
    assert_eq!(kq_fma_split_plan(2, 1024, 256, 64, 36, 8, 256), 4);
    // Below one full slice there is nothing to split.
    assert_eq!(kq_fma_split_plan(2, 256, 256, 64, 36, 8, 256), 1);
    // The wide tile halves the grid, so it needs more slices to fill the same device.
    assert_eq!(kq_fma_split_plan(2, 4096, 512, 64, 1, 8, 256), 1);
    assert_eq!(kq_fma_split_plan(2, 4096, 512, 128, 1, 8, 256), 2);
}

/// The fp32 K-quant tile is planned against the device, so the tier never picks a build it
/// cannot create or a grid it cannot dispatch: the wide tile needs its own shared memory, the
/// narrow one its smaller budget, and a grid past `maxComputeWorkGroupCount[0]` declines the
/// kernel (the caller then takes the arms it had before), where recording it would fail.
#[test]
fn kq_fma_plan_fits_the_device() {
    use crate::kernels::native_gemm_kq_fma_shared_bytes as need;
    let def = crate::tuning::tests::fixture_tuning("unknown");
    let fill = KqFmaFill::of(&def, infr_core::DType::Q4K);
    let spec_min = Recorder::MAX_GROUP_COUNT_X;
    let big = 64 * 1024;
    // A tall prefill of a wide output: the wide tile fills the device at one slice
    // (4 row tiles x 32 column tiles, 8 groups per compute unit).
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, big, spec_min, fill),
        Some((128, 1))
    );
    // Shared memory for the narrow tile only: the narrow one, still filling the device.
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, need(128) - 1, spec_min, fill),
        Some((64, 1))
    );
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, need(64), spec_min, fill),
        Some((64, 1))
    );
    // Below the narrow tile's budget no build can be created.
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, need(64) - 1, spec_min, fill),
        None
    );
    // A 262k-vocab head at a 4096-row chunk: 32 row tiles x 2048 column tiles is past the
    // guaranteed minimum, and fits a device that reports a wider limit.
    assert_eq!(
        kq_fma_plan(4096, 4096, 262_144, 16, big, spec_min, fill),
        None
    );
    assert_eq!(
        kq_fma_plan(4096, 4096, 262_144, 16, big, 65_536, fill),
        Some((128, 1))
    );
    // Without the wide tile's memory the same head needs twice the groups.
    assert_eq!(
        kq_fma_plan(4096, 4096, 262_144, 16, need(64), 65_536, fill),
        None
    );
    // The k slices count against the limit too, and are halved before the kernel is declined.
    // (One row tile x four column tiles x eight slices.)
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 32, fill), Some((64, 8)));
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 31, fill), Some((64, 4)));
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 4, fill), Some((64, 1)));
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 3, fill), None);
    // `gemm_kq_fma.wide_fill_per_cu` raises the wide tile's grid floor (its 128 groups no
    // longer give 16 CUs 17 each), and `gemm_kq_fma.split_k_per_cu` lowers the split aim.
    let tuned = |tune: &str| {
        KqFmaFill::of(
            &crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", tune)]),
            infr_core::DType::Q4K,
        )
    };
    let wide17 = tuned("gemm_kq_fma.wide_fill_per_cu=17");
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, big, spec_min, wide17),
        Some((64, 1))
    );
    let split1 = tuned("gemm_kq_fma.split_k_per_cu=1");
    assert_eq!(
        kq_fma_plan(2, 4096, 256, 16, big, 32, split1),
        Some((64, 4))
    );
}

/// The one shape `quant_linear` keeps off the tiled GEMMs: a weight at the u32 addressing cap
/// (`bda_weight_breaches`, lowered here through `bda_chunk_elems`). A grid past the x limit is
/// not one of them any more: those GEMMs record through `dispatch_wide`.
#[test]
fn tiled_gemms_refuse_only_a_breaching_weight() {
    let (dt, in_f, out_f) = (DType::Q8_0, 256, 128);
    let mut vk = infr_core::config::Config::default().kernels.vulkan;
    assert!(!crate::recorder::bda_weight_breaches(dt, in_f, out_f, &vk));
    vk.bda_chunk_elems = Some((in_f * out_f) as u64);
    assert!(crate::recorder::bda_weight_breaches(dt, in_f, out_f, &vk));
}

/// `f16_native_gemv_choice` and `f16_fused_add_native_ok` route F16 decode (`m = 1`) and small
/// multi-row (`m = 2..=16`) to `native_gemv_bf16.comp` (`linear_native_at` /
/// `linear_add_native_at` / `linear_native_mrow_at`), while keeping the fallback for `in_f % 32 != 0`,
/// `m > 16`, opt-in `gemv.coopvec`, `vk.mrow == false`, breaching weights at `m = 2..=16`, and
/// devices that cannot pin a subgroup width of 32 or 64.
#[test]
fn f16_native_gemv_routing_and_subgroup_guard() {
    let mut caps = infr_core::backend::Capabilities {
        f16: true,
        subgroup_min: 32,
        subgroup_max: 64,
        ..Default::default()
    };
    let mut vk = infr_core::config::Config::default().kernels.vulkan;
    let mut tuning = crate::tuning::tests::fixture_tuning("unknown");

    // Decode (m=1) and small multi-row (m=2..=16) with in_f % 32 == 0 take the native F16 builds.
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 1, 1024, 3072, 0x1000),
        Some(F16NativeGemv::OneRow)
    );
    assert!(f16_fused_add_native_ok(
        &caps, &tuning, 1, 1024, 3072, 0x1000
    ));
    for m in 2..=crate::recorder::GEMV_MROW_M16_ROWS {
        assert_eq!(
            f16_native_gemv_choice(&caps, &vk, &tuning, m, 1024, 3072, 0x1000),
            Some(F16NativeGemv::MultiRow),
            "m={m}"
        );
        // Fused residual is decode-only (m=1).
        assert!(!f16_fused_add_native_ok(
            &caps, &tuning, m, 1024, 3072, 0x1000
        ));
    }

    // Prefill (m > 16) and non-multiple-of-32 in_f stay off the native F16 GEMV path.
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 17, 1024, 3072, 0x1000),
        None
    );
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 64, 1024, 3072, 0x1000),
        None
    );
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 1, 1000, 3072, 0x1000),
        None
    );
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 4, 1000, 3072, 0x1000),
        None
    );
    assert!(!f16_fused_add_native_ok(
        &caps, &tuning, 1, 1000, 3072, 0x1000
    ));

    // `vk.mrow == false` (INFR_MROW=0) disables m=2..=16 while keeping m=1.
    vk.mrow = false;
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 1, 1024, 3072, 0x1000),
        Some(F16NativeGemv::OneRow)
    );
    for m in [4, 12] {
        assert_eq!(
            f16_native_gemv_choice(&caps, &vk, &tuning, m, 1024, 3072, 0x1000),
            None
        );
    }
    vk.mrow = true;

    // A weight breaching the BDA chunk cap still takes OneRow (linear_native_at chunks),
    // but skips MultiRow (linear_native_mrow_at does not chunk).
    vk.bda_chunk_elems = Some((1024 * 3072) as u64);
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 1, 1024, 3072, 0x1000),
        Some(F16NativeGemv::OneRow)
    );
    for m in [4, 12] {
        assert_eq!(
            f16_native_gemv_choice(&caps, &vk, &tuning, m, 1024, 3072, 0x1000),
            None
        );
    }
    vk.bda_chunk_elems = None;

    // Opt-in `gemv.coopvec` at m=1 takes precedence over OneRow (plain and fused),
    // leaving m=2..=16 on MultiRow.
    caps.coopvec_f16_f32 = true;
    tuning.gemv_coopvec = true;
    assert_eq!(
        f16_native_gemv_choice(&caps, &vk, &tuning, 1, 1024, 3072, 0x1000),
        None
    );
    assert!(!f16_fused_add_native_ok(
        &caps, &tuning, 1, 1024, 3072, 0x1000
    ));
    for m in [4, 12] {
        assert_eq!(
            f16_native_gemv_choice(&caps, &vk, &tuning, m, 1024, 3072, 0x1000),
            Some(F16NativeGemv::MultiRow)
        );
    }
    tuning.gemv_coopvec = false;

    // Subgroup width guard: every range that can pin 32 or 64 passes (including 4..=32, which
    // pins 32 rather than letting the driver pick 4); ranges that cannot pin 32 or 64 stay on
    // the fallback kernel.
    for (min, max, ok) in [
        (32, 64, true),
        (64, 64, true),
        (32, 32, true),
        (8, 32, true),
        (4, 32, true),
        (0, 0, false),
        (4, 4, false),
        (8, 16, false),
    ] {
        caps.subgroup_min = min;
        caps.subgroup_max = max;
        assert_eq!(f16_native_gemv_sg_ok(&caps), ok, "[{min}, {max}]");
        assert_eq!(
            f16_native_gemv_choice(&caps, &vk, &tuning, 1, 1024, 3072, 0x1000).is_some(),
            ok,
            "m=1 [{min}, {max}]"
        );
        assert_eq!(
            f16_native_gemv_choice(&caps, &vk, &tuning, 4, 1024, 3072, 0x1000).is_some(),
            ok,
            "m=4 [{min}, {max}]"
        );
        assert_eq!(
            f16_fused_add_native_ok(&caps, &tuning, 1, 1024, 3072, 0x1000),
            ok,
            "fused [{min}, {max}]"
        );
    }
}

/// Every `native_gemv_bf16.comp` build (F16 and BF16, one-row, residual and multi-row) takes
/// `Shape::Params(KernelParams::multi(sg, 64 / sg))` across all subgroup widths `[4, 8, 16, 32,
/// 64]` on native devices, and pins full 64-lane subgroups on wave64 (both native 64 and emulated
/// 32).
#[test]
fn native_gemv_bf16_params_pin_full_subgroups_at_every_width() {
    use crate::ops::SubgroupPin;
    use crate::spec::{KernelParams, Shape};
    for (_, spv) in [
        crate::kernels::native_f16_build_spv(1, false),
        crate::kernels::native_f16_build_spv(2, true),
        crate::kernels::native_mrow_f16_spv(4),
        crate::kernels::native_mrow_f16_m16_spv(),
        crate::kernels::native_bf16_build_spv(crate::kernels::Bf16GemvVariant::Default, false),
        crate::kernels::native_bf16_build_spv(
            crate::kernels::Bf16GemvVariant::SubgroupRotate,
            true,
        ),
        crate::kernels::native_mrow_bf16_spv(crate::kernels::Bf16GemvVariant::Bf16Dot),
    ] {
        for sg in [4, 8, 16, 32, 64] {
            let native = Shape::Params(KernelParams::multi(sg, 64 / sg)).pin(false, spv);
            assert_eq!(
                native,
                Some(SubgroupPin {
                    size: sg,
                    full: true
                }),
                "sg={sg}"
            );
        }
        let wave64_native = Shape::Params(KernelParams::multi(64, 1)).pin(true, spv);
        assert_eq!(
            wave64_native,
            Some(SubgroupPin {
                size: 64,
                full: true
            })
        );
    }
}

/// The fused self-conditioning softmax GEMM (`Op::SoftmaxLinear`,
/// `Backend::sc_softmax_linear`): on the RADV RDNA3 fixture the DiffusionGemma SC shape
/// (`m = 256`, `vocab = 262144`, `ne = 2816`, the f16 `sc_embT` weight) takes the wide float FMA
/// tile the `sc_embT` projection routes to, at BN=64 with 8 k slices — the tile the fused
/// `-DSC_SOFT` build exists for. A shape whose `ne` or `vocab` breaks the tile's alignment, a
/// small-row f16 GEMV shape, and a device with the 16x16x16 coopmat tier on (no fused build) answer
/// none. An 8x8x16 device keeps the fused build until `gemm.float_cm8` takes the projection.
#[test]
fn the_fused_softmax_gemm_plans_the_sc_embt_tile_on_radv() {
    use infr_core::backend::{COOPMAT_TILE_8, COOPMAT_TILE_16, Capabilities};

    let t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    let facts = crate::tuning::tests::fixture("rx7900xtx-radv");
    let (cu, shared) = (facts.compute_units as usize, facts.max_shared_memory);
    let max_x = crate::recorder::Recorder::MAX_GROUP_COUNT_X;
    let caps = Capabilities {
        compute_units: facts.compute_units,
        max_shared_memory_bytes: shared,
        coopmat_f16: facts.matrix_units.then_some(COOPMAT_TILE_16),
        i8_dot: facts.dot_accelerated,
        ..Capabilities::default()
    };
    let vk = infr_core::config::VulkanCfg::default();
    let plan = |caps: &Capabilities, t: &crate::tuning::Tuning, rows, vocab, ne| {
        super::super::linear_route::sc_softmax_linear_plan(caps, &vk, t, max_x, rows, vocab, ne)
    };
    assert_eq!(
        plan(&caps, &t, 256, 262144, 2816),
        Some((64, 8)),
        "the SC soft-embedding shape takes the FMA-wide tile at BN=64 with 8 slices"
    );
    assert_eq!(
        plan(&caps, &t, 256, 262144, 2816),
        fma_wide_plan(
            256,
            262144,
            2816,
            cu,
            shared,
            max_x,
            KqFmaFill::fma_wide(&t)
        ),
        "the fused plan is the sc_embT projection's own"
    );
    // Shapes the wide tile cannot take: a ragged `ne`, a ragged `vocab`, a single row.
    assert_eq!(plan(&caps, &t, 256, 262144, 2810), None);
    assert_eq!(plan(&caps, &t, 256, 262100, 2816), None);
    assert_eq!(plan(&caps, &t, 1, 262144, 2816), None);
    // A device whose coopmat tier owns the shape (float coopmat on) has no fused build.
    let mut coopmat_on = t.clone();
    coopmat_on.gemm_float_coopmat = true;
    assert_eq!(plan(&caps, &coopmat_on, 256, 262144, 2816), None);
    // An 8x8x16 device keeps the fused build, unless `gemm.float_cm8` takes the projection.
    let tile_8 = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_8),
        ..caps
    };
    assert_eq!(plan(&tile_8, &coopmat_on, 256, 262144, 2816), Some((64, 8)));
    let mut float_cm8 = coopmat_on.clone();
    float_cm8.gemm_float_cm8 = true;
    assert_eq!(plan(&tile_8, &float_cm8, 256, 262144, 2816), None);
}
