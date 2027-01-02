//! How a `Linear`, or a DeltaNet block, is routed.

use super::*;

/// The non-coopmat prefill tier's choice over plain device facts, so a test needs no Vulkan
/// device: capability bits, kernel switches and tuning are values, not a backend.
fn nc_tier<'a>(
    caps: &'a infr_core::backend::Capabilities,
    vk: &'a infr_core::config::VulkanCfg,
    tuning: &'a crate::tuning::Tuning,
) -> NcTier<'a> {
    NcTier {
        caps,
        vk,
        tuning,
        max_x: Recorder::MAX_GROUP_COUNT_X,
        demote_int8_mrow: false,
    }
}

/// The tuning profile with `gemm.kq_fma` on and the host dispatch thresholds at their shipped
/// defaults (`Tuning::default()` leaves every field zeroed, so `gemm_float_coopmat` is off
/// here, unlike the resolved default), except `mmv_mw_min_elems` (`2 << 20`),
/// `mmv_mrow_min_elems` (`8 << 20`), and `mmv_mrow_min_m` (`3`), which stay pinned to the
/// legacy floors so the `kq_fma` tests continue exercising the below-floor and `m = 2`
/// branches.
fn kq_tuning() -> crate::tuning::Tuning {
    crate::tuning::Tuning {
        gemm_kq_fma: true,
        gemm_kq_fma_wide_fill_per_cu: 1,
        gemm_kq_fma_split_k_per_cu: 8,
        gemv_kq_fma_min_wg_per_cu: 4,
        gemm_proj_warp_min_m: 768,
        gemv_sg_rows: 2,
        gemv_sg_min_out: 2048,
        gemv_sg_max_out: 8192,
        gemv_id_sg_rows: 2,
        gemv_id_sg_min_out: 2048,
        gemv_id_sg_max_out: 8192,
        moe_small_m: 8,
        moe_int8_experts: true,
        gemm_mmq: true,
        gemm_mmq_fallback: true,
        gemm_warp_enabled: true,
        gemm_fma_wide_min_m: 65,
        mmv_mrow_enabled: true,
        mmv_mrow_m4: true,
        mmv_mrow_m16: true,
        mmv_decode_enabled: true,
        mmv_decode_min_elems: 48 << 20,
        mmv_mw_min_elems: 2 << 20,
        mmv_mrow_min_elems: 8 << 20,
        mmv_mrow_min_m: 3,
        mmv_mrow_narrow_max_m: 4,
        mmv_mrow_max_m: 16,
        mmv_mrow_max_out_f: 65536,
        mmv_mrow_wide_out_f_max: 65536,
        mmv_mrow_m16_wide_out_f_max: 65536,
        mmv_mrow_prefill_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        ..Default::default()
    }
}

/// A graph holding one `Op::Linear` per `(dtype, m, in_f, out_f)`, in order.
fn prefill_graph(linears: &[(DType, usize, usize, usize)]) -> Graph {
    let mut g = Graph::new();
    for &(dt, m, in_f, out_f) in linears {
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let y = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst: y,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
    }
    g
}

/// The route a `dt` prefill Linear (64 x 256 x 256) takes on a coopmat device under the two
/// switches and the caller's coopmat flag: whether its capabilities lost f16 coopmat, and the
/// non-coopmat arm `nc_gemm_choice` then picks.
fn coopmat_switch_choice(
    dt: DType,
    float_coopmat: bool,
    quant_coopmat: bool,
    coopmat: bool,
) -> (bool, Option<NcGemm>) {
    let caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        ..nc_caps(true)
    };
    assert!(caps.f16_coopmat());
    let (vk, tuning) = (infr_core::config::VulkanCfg::default(), kq_tuning());
    let seen = gemm_route_caps(&caps, dt, float_coopmat, quant_coopmat, coopmat);
    let t = NcTier {
        caps: seen.as_ref().unwrap_or(&caps),
        ..nc_tier(&caps, &vk, &tuning)
    };
    let g = prefill_graph(&[(dt, 64, 256, 256)]);
    (
        seen.as_ref().is_some_and(|c| !c.f16_coopmat()),
        nc_gemm_choice(t, &g, dt, true, 64, 256, 256, 0),
    )
}

/// `gemm.float_coopmat` and the caller's coopmat flag decide the capabilities a Linear's route
/// choice sees: F16, BF16 and F32 lose f16 coopmat only when the switch is off (and so resolve to
/// the fma GEMM on a coopmat device), K-quant weights never follow the switch, and a caller that
/// turned coopmat off drops it for every dtype.
#[test]
fn float_coopmat_off_sends_f16_and_bf16_to_the_fma_gemm() {
    for dt in [DType::F16, DType::Bf16, DType::F32] {
        assert_eq!(
            coopmat_switch_choice(dt, true, true, true),
            (false, None),
            "{dt:?} default"
        );
        assert_eq!(
            coopmat_switch_choice(dt, false, true, true),
            (true, Some(NcGemm::Fma)),
            "{dt:?} switch off"
        );
    }
    assert_eq!(
        coopmat_switch_choice(DType::Q4K, false, true, true),
        (false, None),
        "Q4K switch off"
    );
    for dt in [DType::F16, DType::Bf16, DType::Q4K, DType::F32] {
        assert!(
            coopmat_switch_choice(dt, true, true, false).0,
            "{dt:?} caller off"
        );
    }
}

/// `f32_small_mrow_ok` keeps `m = 2..=8` F32 Linears on the row-tiled GEMV when `vk.mrow` is on
/// and alignment holds, while `gemm.fma_wide_min_m` governs the crossover between `NcGemm::Fma`
/// and `NcGemm::FmaWide` for F32 (`m >= 9`) and F16 (`m >= 17`) on the non-coopmat float tier.
#[test]
fn f32_small_mrow_and_fma_wide_threshold_routing() {
    let mut vk = infr_core::config::VulkanCfg::default();
    assert!(!f32_small_mrow_ok(&vk, 1, 256, 0));
    for m in 2..=8 {
        assert!(f32_small_mrow_ok(&vk, m, 256, 0), "m={m}");
    }
    assert!(!f32_small_mrow_ok(&vk, 9, 256, 0));
    assert!(!f32_small_mrow_ok(&vk, 16, 256, 0));
    assert!(!f32_small_mrow_ok(&vk, 4, 254, 0));
    assert!(!f32_small_mrow_ok(&vk, 4, 256, 128));
    vk.mrow = false;
    assert!(!f32_small_mrow_ok(&vk, 4, 256, 0));
    vk.mrow = true;

    let caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        compute_units: 96,
        max_shared_memory_bytes: 64 * 1024,
        ..nc_caps(true)
    };
    let mut tuning = kq_tuning();
    tuning.gemm_float_coopmat = false;
    tuning.gemm_kq_fma_split_k = true;
    tuning.gemm_fma_wide_min_m = 9;

    for (dt, m, expect_wide) in [
        (DType::F32, 8, false),
        (DType::F32, 9, true),
        (DType::F32, 32, true),
        (DType::F32, 64, true),
        (DType::F16, 17, true),
        (DType::F16, 64, true),
    ] {
        let seen = gemm_route_caps(&caps, dt, tuning.gemm_float_coopmat, true, true);
        let t = NcTier {
            caps: seen.as_ref().unwrap_or(&caps),
            ..nc_tier(&caps, &vk, &tuning)
        };
        let g = prefill_graph(&[(dt, m, 256, 256)]);
        let got = nc_gemm_choice(t, &g, dt, true, m, 256, 256, 0);
        assert_eq!(
            matches!(got, Some(NcGemm::FmaWide { .. })),
            expect_wide,
            "{dt:?} m={m} with fma_wide_min_m=9: {got:?}"
        );
    }

    // With default `gemm_fma_wide_min_m = 65`, m=64 stays on `NcGemm::Fma` and m=65 takes `FmaWide`.
    tuning.gemm_fma_wide_min_m = 65;
    for (dt, m, expect_wide) in [
        (DType::F32, 64, false),
        (DType::F32, 65, true),
        (DType::F16, 64, false),
        (DType::F16, 65, true),
    ] {
        let seen = gemm_route_caps(&caps, dt, tuning.gemm_float_coopmat, true, true);
        let t = NcTier {
            caps: seen.as_ref().unwrap_or(&caps),
            ..nc_tier(&caps, &vk, &tuning)
        };
        let g = prefill_graph(&[(dt, m, 256, 256)]);
        let got = nc_gemm_choice(t, &g, dt, true, m, 256, 256, 0);
        assert_eq!(
            matches!(got, Some(NcGemm::FmaWide { .. })),
            expect_wide,
            "{dt:?} m={m} with fma_wide_min_m=65: {got:?}"
        );
    }
}

/// `gemm.quant_coopmat` off drops f16 coopmat for every quantized weight (so the Linear takes
/// the non-coopmat tier: the dp4a mmq GEMM for the formats it covers, nothing for one it does
/// not, which then falls to the scalar GEMV), and leaves F16, BF16 and F32 alone; on is the
/// coopmat route.
#[test]
fn quant_coopmat_off_sends_quantized_weights_to_the_non_coopmat_tier() {
    // `kq_tuning` has `gemm.kq_fma` on, so the formats the fp32 K-quant tile covers take it
    // and the others the dp4a mmq GEMM.
    let kq = Some(NcGemm::KqFma { bn: 64, splits: 1 });
    for (dt, off) in [
        (DType::Q4K, kq),
        (DType::Q5K, kq),
        (DType::Q6K, kq),
        (DType::Q3K, kq),
        (DType::Q2K, kq),
        (DType::Iq4Xs, kq),
        (DType::Q4_0, kq),
        (DType::Q8_0, kq),
        (DType::Mxfp4, Some(NcGemm::Mmq)),
    ] {
        assert_eq!(
            coopmat_switch_choice(dt, true, true, true),
            (false, None),
            "{dt:?} default"
        );
        assert_eq!(
            coopmat_switch_choice(dt, true, false, true),
            (true, off),
            "{dt:?} switch off"
        );
        // The float switch does not move a quantized weight.
        assert_eq!(
            coopmat_switch_choice(dt, false, true, true),
            (false, None),
            "{dt:?} float switch off"
        );
    }
    for dt in [
        DType::Iq1S,
        DType::Iq1M,
        DType::Iq2Xxs,
        DType::Iq2Xs,
        DType::Iq3Xxs,
        DType::Tq2_0,
    ] {
        assert_eq!(
            coopmat_switch_choice(dt, true, false, true),
            (true, Some(NcGemm::Mmq)),
            "{dt:?} now routes to dense mmq"
        );
    }
    // No dp4a mmq build and no kq_fma tile: the tier has no GEMM for it.
    assert_eq!(
        coopmat_switch_choice(DType::U32, true, false, true),
        (true, None)
    );
    for dt in [DType::F16, DType::Bf16, DType::F32] {
        assert_eq!(
            coopmat_switch_choice(dt, true, false, true),
            (false, None),
            "{dt:?} quant switch off"
        );
    }
}

/// A device without an accelerated int8 dot takes the fp32 tile for `Q2_0` and `PQ2_0` prefill, at
/// each format's block alignment and no finer. Where the dot is there and `gemm.kq_fma` is off,
/// the same Linears keep the dp4a mmq tile.
#[test]
fn ternary_weights_take_the_fp32_tile_without_an_int8_dot() {
    let vk = infr_core::config::VulkanCfg::default();
    // The resolved tuning of a GCN card, whose int8 dot is emulated: `gemm.kq_fma` is on there
    // by its default rule.
    let on = crate::tuning::tests::fixture_tuning("rx580-gcn-radv");
    let off = crate::tuning::Tuning {
        gemm_kq_fma: false,
        ..kq_tuning()
    };
    let (no_dot, dot) = (nc_caps(false), nc_caps(true));
    for (dt, block) in [(DType::Q2_0, 64), (DType::Pq2_0, 128)] {
        let choice = |t: NcTier<'_>, in_f: usize| {
            let g = prefill_graph(&[(dt, 32, in_f, 256)]);
            nc_gemm_choice(t, &g, dt, true, 32, in_f, 256, 0)
        };
        for caps in [&no_dot, &dot] {
            let t = nc_tier(caps, &vk, &on);
            for in_f in [128, 256, 2048] {
                assert!(
                    matches!(choice(t, in_f), Some(NcGemm::KqFma { splits, .. })
                        if in_f % (block * splits) == 0),
                    "{dt:?} in_f={in_f} i8_dot={}: {:?}",
                    caps.i8_dot,
                    choice(t, in_f)
                );
            }
        }
        // Half a block is no width for the tile, and the tier has no other GEMM for it.
        assert_eq!(
            choice(nc_tier(&no_dot, &vk, &on), block / 2),
            None,
            "{dt:?} in_f={}",
            block / 2
        );
        assert_eq!(
            choice(nc_tier(&dot, &vk, &off), 2048),
            Some(NcGemm::Mmq),
            "{dt:?} with the int8 dot"
        );
    }
}

/// `gemm.kq_fma` may be chosen only when the whole prefill is f32: a graph of Q4_K Linears the
/// fp32 tile covers takes the tile; the same graph with one MXFP4 Linear the tile cannot cover
/// (it falls to the int8 `mmq` tile) takes the int8 `mmq` for every Linear instead, the Q4_K
/// ones included. On a device without the packed int8 dot that MXFP4 Linear has no int8 arm, so
/// the phase stays f32 and the Q4_K Linears keep the tile.
#[test]
fn the_fp32_kq_tile_is_chosen_only_into_an_f32_prefill() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // Q4_K with in_f a multiple of 256: covered, so nothing here runs int8.
    let covered = prefill_graph(&[(DType::Q4K, 32, 1024, 1024)]);
    assert!(prefill_is_f32_only(t, &covered));
    assert!(matches!(
        nc_gemm_choice(t, &covered, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::KqFma { .. })
    ));
    // MXFP4 has no fp32 tile, so it takes the int8 `mmq` tile. The Q4_K Linear beside it must
    // not take the fp32 tile into the same phase.
    let mixed = prefill_graph(&[(DType::Q4K, 32, 1024, 1024), (DType::Mxfp4, 32, 1280, 1280)]);
    assert!(!prefill_is_f32_only(t, &mixed));
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::Mmq)
    );
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::Mxfp4, true, 32, 1280, 1280, 0),
        Some(NcGemm::Mmq)
    );
    // The Q1 formats have dense dp4a mmq builds without a MoE mmq gate (`Q1_0`, `PQ1_0`,
    // `TQ1_0`, `PTQ1_0`): the same mixture with one of them takes the int8 tile and must
    // refuse the fp32 tile beside it too.
    for dt in [DType::Q1_0, DType::Pq1_0, DType::Tq1_0, DType::Ptq1_0] {
        let mixed_q1 = prefill_graph(&[(DType::Q4K, 32, 1024, 1024), (dt, 32, 1024, 1024)]);
        assert!(!prefill_is_f32_only(t, &mixed_q1), "{dt:?} mixed Q1 phase");
        assert_eq!(
            nc_gemm_choice(t, &mixed_q1, DType::Q4K, true, 32, 1024, 1024, 0),
            Some(NcGemm::Mmq),
            "{dt:?} mixed Q1 phase"
        );
        assert_eq!(
            nc_gemm_choice(t, &mixed_q1, dt, true, 32, 1024, 1024, 0),
            Some(NcGemm::Mmq),
            "{dt:?} mixed Q1 phase"
        );
    }
    // Without the packed int8 dot MXFP4 has no int8 arm: the phase is f32 and the tile stays.
    let no_dot = nc_caps(false);
    let t = nc_tier(&no_dot, &vk, &tuning);
    assert!(prefill_is_f32_only(t, &mixed));
    assert!(matches!(
        nc_gemm_choice(t, &mixed, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::KqFma { .. })
    ));
    // `gemm.mmq` off is the same phase: no Linear takes the int8 mmq tile, so the prefill is
    // f32 and the Q4_K Linear takes the fp32 tile beside it. A weight that tile does not cover
    // (MXFP4) has no int8 arm and no fma tile, so it keeps the scalar GEMV.
    let mmq_off = crate::tuning::Tuning {
        gemm_mmq: false,
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &mmq_off);
    assert!(prefill_is_f32_only(t, &mixed));
    assert!(matches!(
        nc_gemm_choice(t, &mixed, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::KqFma { .. })
    ));
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::Mxfp4, true, 32, 1280, 1280, 0),
        None
    );
    // `gemm.mmq_fallback` off disables every non-coopmat tile (KqFma, Mmq, Fma) and stops
    // Linears from counting as int8 for `mmq` in `prefill_is_f32_only`.
    let fallback_off = crate::tuning::Tuning {
        gemm_mmq_fallback: false,
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &fallback_off);
    assert!(prefill_is_f32_only(t, &mixed));
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::Q4K, true, 32, 1024, 1024, 0),
        None
    );
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::F16, true, 32, 1024, 1024, 0),
        None
    );
}

/// An int8-activation multi-row GEMV is an int8 phase, which `prefill_is_f32_only` reports and
/// `mrow_arm` takes on its own: Q4_K at 4 rows, 4096x4096 (16.7M elements — past the int8
/// kernel's 8M floor) takes `native_mmv_mrow` on int8 activations. Where `gemm.kq_fma` asks
/// for the fp32 tile, `quant_linear` demotes that arm (`mrow_tier_of`): the f32 multi-row GEMV
/// runs at 4 rows, and the tile from 9 rows up; `gemm.kq_fma` off keeps the int8 phase and the
/// `mmq` tile. At 2 rows the int8 gate does not apply (`m >= 3` and the output-identical
/// verify rule), the f32 dequant mrow runs, and the phase stays f32.
#[test]
fn an_int8_multi_row_gemv_is_an_int8_phase_the_fp32_tile_demotes() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    let int8 = prefill_graph(&[(DType::Q4K, 4, 4096, 4096)]);
    assert_eq!(
        mrow_arm(t, &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert!(!prefill_is_f32_only(t, &int8));
    assert!(prefill_is_f32_only(t.demoting_int8_mrow(), &int8));
    assert!(kq_f32_prefill(t, &int8));
    assert_eq!(
        mrow_arm(mrow_tier_of(t, &int8, 4), &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert!(matches!(
        nc_gemm_choice(t, &int8, DType::Q4K, true, 4, 4096, 4096, 0),
        Some(NcGemm::KqFma { .. })
    ));
    let kq_off = crate::tuning::Tuning {
        gemm_kq_fma: false,
        ..kq_tuning()
    };
    let t_off = nc_tier(&caps, &vk, &kq_off);
    assert!(!kq_f32_prefill(t_off, &int8));
    assert_eq!(
        mrow_arm(
            mrow_tier_of(t_off, &int8, 4),
            &int8,
            DType::Q4K,
            4,
            4096,
            4096
        ),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        nc_gemm_choice(t_off, &int8, DType::Q4K, true, 4, 4096, 4096, 0),
        Some(NcGemm::Mmq)
    );
    let f32_row = prefill_graph(&[(DType::Q4K, 2, 4096, 4096)]);
    assert_eq!(
        mrow_arm(t, &f32_row, DType::Q4K, 2, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert!(prefill_is_f32_only(t, &f32_row));
    assert!(matches!(
        nc_gemm_choice(t, &f32_row, DType::Q4K, true, 2, 4096, 4096, 0),
        Some(NcGemm::KqFma { .. })
    ));
    // `mmv_mrow.enabled` off takes the int8 arm away and leaves the f32 one, so the same 4-row
    // prefill phase is f32 and the fp32 tile is chosen into it.
    let mrow_off = crate::tuning::Tuning {
        mmv_mrow_enabled: false,
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &mrow_off);
    assert_eq!(
        mrow_arm(t, &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert!(prefill_is_f32_only(t, &int8));
    assert!(matches!(
        nc_gemm_choice(t, &int8, DType::Q4K, true, 4, 4096, 4096, 0),
        Some(NcGemm::KqFma { .. })
    ));

    // `mmv_mrow.m16` off disables both the int8 and f32 `9..=16` multi-row band while keeping
    // `m = 2..=8` on the multi-row GEMV.
    let m16_off = crate::tuning::Tuning {
        mmv_mrow_m16: false,
        ..kq_tuning()
    };
    let t_m16_off = nc_tier(&caps, &vk, &m16_off);
    assert_eq!(mrow_arm(t_m16_off, &int8, DType::Q4K, 12, 4096, 4096), None);
    assert_eq!(
        mrow_arm(t_m16_off, &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    let f32_no_dot = nc_caps(false);
    let t_f32_m16_off = nc_tier(&f32_no_dot, &vk, &m16_off);
    assert_eq!(
        mrow_arm(t_f32_m16_off, &int8, DType::Q4K, 12, 4096, 4096),
        None
    );
    assert_eq!(
        mrow_arm(t_f32_m16_off, &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::F32)
    );
}

/// The tuning an int8 prefill on a device without a tiled path for the weight runs: the int8
/// multi-row GEMV with no element floor and a `min_m` row floor.
fn untiled_tuning(untiled_int8: bool, min_m: usize) -> crate::tuning::Tuning {
    crate::tuning::Tuning {
        mmv_mrow_min_elems: 0,
        mmv_mrow_min_m: min_m,
        mmv_mrow_untiled_int8: untiled_int8,
        ..kq_tuning()
    }
}

/// A Q8_0 `Linear` of 16 outputs (Qwen3.5's `ssm_alpha`/`ssm_beta`) past the multi-row bands
/// takes the int8 multi-row GEMV in chunks of the band maximum, covering every row once; with
/// `mmv_mrow.untiled_int8` off it has no chunk, and a shape the tiled tier takes never does.
#[test]
fn an_untiled_linear_past_the_bands_takes_the_int8_gemv_in_chunks() {
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    let (on, off) = (untiled_tuning(true, 2), untiled_tuning(false, 2));
    let (t_on, t_off) = (nc_tier(&caps, &vk, &on), nc_tier(&caps, &vk, &off));
    let g = prefill_graph(&[(DType::Q8_0, 64, 1024, 16)]);
    assert_eq!(
        untiled_int8_chunk(t_on, &g, DType::Q8_0, 64, 1024, 16),
        Some(16)
    );
    assert_eq!(
        untiled_int8_chunk(t_off, &g, DType::Q8_0, 64, 1024, 16),
        None
    );
    // The same Linear inside the bands is `mrow_arm`'s, and a tileable one is the tiled tier's.
    assert_eq!(
        untiled_int8_chunk(t_on, &g, DType::Q8_0, 12, 1024, 16),
        None
    );
    assert_eq!(
        untiled_int8_chunk(t_on, &g, DType::Q8_0, 64, 1024, 64),
        None
    );
    // Chunking covers every row once: a one-row tail (33), a full last chunk (64) and a four-row
    // tail (180).
    for (m, tail) in [(33, 1), (64, 16), (180, 4)] {
        assert_eq!(
            untiled_int8_chunk(t_on, &g, DType::Q8_0, m, 1024, 16),
            Some(16)
        );
        let chunks: Vec<_> = crate::recorder::row_chunks(m, 16).collect();
        assert_eq!(chunks.last().map(|c| c.1), Some(tail), "m = {m}");
        let mut next = 0;
        for (row0, rows) in chunks {
            assert_eq!(row0, next, "m = {m}: chunks leave a gap or overlap");
            assert!((1..=16).contains(&rows), "m = {m}");
            next += rows;
        }
        assert_eq!(next, m);
    }
    // The row floor binds the full chunk only: a tail below it (1 and 2 rows at 33 and 34)
    // still takes the int8 arm, and a floor past the chunk takes the route away.
    for min_m in [3, 8] {
        let tuning = untiled_tuning(true, min_m);
        let t = nc_tier(&caps, &vk, &tuning);
        for m in [33, 34] {
            assert_eq!(
                untiled_int8_chunk(t, &g, DType::Q8_0, m, 1024, 16),
                Some(16),
                "min_m = {min_m}, m = {m}"
            );
        }
    }
    let past_chunk = untiled_tuning(true, 17);
    let t = nc_tier(&caps, &vk, &past_chunk);
    assert_eq!(untiled_int8_chunk(t, &g, DType::Q8_0, 33, 1024, 16), None);
    // Chunk offsets that would break the offset alignment keep the per-row GEMV: `in_f = 96`
    // puts a chunk's scales at 16 * 3 * 2 = 96 bytes.
    assert_eq!(untiled_int8_chunk(t_on, &g, DType::Q8_0, 64, 96, 16), None);
}

/// Two activation codes reach an untiled Linear with `gemm.mmq_lo` of its own format only, and only
/// where the format has a row-tile build.
#[test]
fn an_untiled_linear_takes_two_codes_by_its_own_format() {
    let with = |dts: &[DType]| crate::tuning::Tuning {
        gemm_mmq_lo: std::array::from_fn(|i| dts.contains(&crate::tuning::MMQ_DTYPES[i].1)),
        ..untiled_tuning(true, 2)
    };
    let on = with(&[DType::Q8_0, DType::Q4K, DType::Q4_0]);
    assert!(untiled_int8_two_code(&on, DType::Q8_0));
    for dt in [DType::Q4K, DType::Q4_0] {
        assert!(!untiled_int8_two_code(&on, dt), "{dt:?}");
    }
    assert!(!untiled_int8_two_code(&with(&[DType::Q4K]), DType::Q8_0));
}

/// An int8 prefill phase holding such a Linear is not f32-only, so the fp32 K-quant tile is
/// never chosen into it; with `mmv_mrow.untiled_int8` off, or with the int8 arm demoted, the
/// Linear is f32 and the phase stays f32.
#[test]
fn an_untiled_int8_linear_makes_its_prefill_phase_int8() {
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    let (on, off) = (untiled_tuning(true, 2), untiled_tuning(false, 2));
    let (t_on, t_off) = (nc_tier(&caps, &vk, &on), nc_tier(&caps, &vk, &off));
    let g = prefill_graph(&[(DType::Q8_0, 64, 1024, 16)]);
    // With `gemm.kq_fma` on, this graph's only Linear is the one the phase's f32-ness turns
    // on, so the fp32 tile's demotion takes the route away; off, the chunks run.
    let no_kq = crate::tuning::Tuning {
        gemm_kq_fma: false,
        ..untiled_tuning(true, 2)
    };
    assert_eq!(
        prefill_route(nc_tier(&caps, &vk, &no_kq), &g, DType::Q8_0, 64, 1024, 16),
        PrefillRoute::MrowInt8Chunked
    );
    assert_eq!(
        prefill_route(t_off, &g, DType::Q8_0, 64, 1024, 16),
        PrefillRoute::Gemm(None)
    );
    assert_eq!(
        prefill_route(t_on, &g, DType::Q8_0, 64, 1024, 16),
        PrefillRoute::Gemm(None)
    );
    assert!(!prefill_is_f32_only(t_on, &g));
    assert!(prefill_is_f32_only(t_off, &g));
    assert!(prefill_is_f32_only(t_on.demoting_int8_mrow(), &g));
}

/// What `quant_linear` dispatches for a `dt` Linear of `m` rows on `t`'s device: the multi-row
/// GEMV arm `mrow_arm` gives it under `mrow_tier_of`, else the tiled GEMM `nc_gemm_choice`
/// picks.
#[derive(Debug, PartialEq, Eq)]
enum PrefillRoute {
    MrowInt8,
    /// `untiled_int8_chunk`'s chunked int8 multi-row GEMV, past the bands.
    MrowInt8Chunked,
    MrowF32,
    Gemm(Option<NcGemm>),
}

fn prefill_route(
    t: NcTier<'_>,
    graph: &Graph,
    dt: DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> PrefillRoute {
    let mrow_tier = mrow_tier_of(t, graph, m);
    match mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
        Some(MrowArm::Int8) => PrefillRoute::MrowInt8,
        Some(MrowArm::F32) => PrefillRoute::MrowF32,
        None if untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f).is_some() => {
            PrefillRoute::MrowInt8Chunked
        }
        None => PrefillRoute::Gemm(nc_gemm_choice(
            t,
            graph,
            dt,
            m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32),
            m,
            in_f,
            out_f,
            0,
        )),
    }
}

/// With `gemm.kq_fma` on, no Linear of a prefill the fp32 tile covers runs int8 at any row
/// count: the rows the int8 multi-row GEMV took (`m = 3..=16` on a weight past
/// `mmv_mrow.min_elems`) take the f32 dequant multi-row GEMV up to the 2..=8 band and the tile
/// above it — the 12-token prompt that ran `mmvr_streamed` and `native_gemm_mmq_*_streamed`.
/// With the parameter off every route is today's. Any Linear still int8 after the demotion
/// keeps the whole graph on today's routes: an MXFP4 weight (`in_f = 1280`, past the 8M floor)
/// the tile cannot cover does so from 9 rows up, where it has no f32 multi-row arm; up to 8
/// rows it loses its int8 multi-row arm too and the graph is f32.
#[test]
fn kq_fma_takes_every_row_count_of_a_covered_prefill_off_the_int8_arms() {
    use PrefillRoute::{Gemm, MrowF32, MrowInt8};
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    let kq_on = kq_tuning();
    let kq_off = crate::tuning::Tuning {
        gemm_kq_fma: false,
        ..kq_tuning()
    };
    // A Linear past the int8 kernel's 8M-element floor, and two below it.
    const SHAPES: [(usize, usize); 3] = [(2048, 8192), (2048, 2048), (2048, 512)];
    // The tile's plan depends on the shape; the route is judged by its arm.
    let arm = |r: PrefillRoute| match r {
        Gemm(Some(NcGemm::KqFma { .. })) => Gemm(Some(NcGemm::KqFma { bn: 0, splits: 0 })),
        other => other,
    };
    for m in [1usize, 2, 3, 8, 9, 12, 16, 17, 64] {
        let covered = prefill_graph(&SHAPES.map(|(i, o)| (DType::Q4K, m, i, o)));
        let with_mxfp4 = prefill_graph(
            &[(DType::Mxfp4, m, 1280, 8192)]
                .into_iter()
                .chain(SHAPES.map(|(i, o)| (DType::Q4K, m, i, o)))
                .collect::<Vec<_>>(),
        );
        for (i, &(in_f, out_f)) in SHAPES.iter().enumerate() {
            let what = format!("m={m} {in_f}x{out_f}");
            let big = i == 0;
            // Today's route for this Linear.
            let today = match m {
                1 => Gemm(None),
                2 => MrowF32,
                3..=16 if big => MrowInt8,
                3..=8 => MrowF32,
                _ => Gemm(Some(NcGemm::Mmq)),
            };
            let route = |t: &crate::tuning::Tuning, g: &Graph| {
                arm(prefill_route(
                    nc_tier(&caps, &vk, t),
                    g,
                    DType::Q4K,
                    m,
                    in_f,
                    out_f,
                ))
            };
            assert_eq!(route(&kq_off, &covered), today, "kq_fma off, {what}");
            // Every row count the tile covers leaves the int8 arms.
            let on = match m {
                1 => Gemm(None),
                2..=16 => MrowF32,
                _ => Gemm(Some(NcGemm::KqFma { bn: 0, splits: 0 })),
            };
            assert_eq!(route(&kq_on, &covered), on, "kq_fma on, {what}");
            // One Linear the tile cannot cover and that runs int8: from 17 rows up, past the f32
            // multi-row bands (m = 2..=16), every Linear keeps today's routes. Up to 16 rows that
            // Linear has an f32 multi-row arm too, so the whole graph is f32 there.
            let mixed = if m <= 16 { &on } else { &today };
            assert_eq!(
                &route(&kq_on, &with_mxfp4),
                mixed,
                "uncovered Linear, {what}"
            );
        }
        // The MXFP4 Linear's own route: today's int8 arms, which under `gemm.kq_fma` it loses
        // up to 16 rows (no int8 multi-row arm in an f32 graph) and keeps beyond them.
        let mxfp4 = |t: &crate::tuning::Tuning| {
            prefill_route(
                nc_tier(&caps, &vk, t),
                &with_mxfp4,
                DType::Mxfp4,
                m,
                1280,
                8192,
            )
        };
        let mxfp4_today = match m {
            1 => Gemm(None),
            2 => MrowF32,
            3..=16 => MrowInt8,
            _ => Gemm(Some(NcGemm::Mmq)),
        };
        let mxfp4_on = match m {
            2..=16 => MrowF32,
            1 => Gemm(None),
            _ => Gemm(Some(NcGemm::Mmq)),
        };
        assert_eq!(mxfp4(&kq_off), mxfp4_today, "MXFP4 kq_fma off, m={m}");
        assert_eq!(mxfp4(&kq_on), mxfp4_on, "MXFP4 kq_fma on, m={m}");
    }
}

/// An MTP verify graph is never demoted: its Q4_K int8 multi-row GEMV is the arm m = 1 decode
/// runs on the same weight (`mrow_int8_dtype_ok`, the decode set), so verify keeps today's
/// routes whole under `gemm.kq_fma` — the big Linear stays `Int8` and the small ones beside it
/// stay on `mmq`, with no f32 Linear in the phase.
#[test]
fn kq_fma_leaves_an_mtp_verify_graph_on_its_int8_routes() {
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    // Q4_K takes the decode int8 arm, which verify follows (`mmv_mw.decode_int8`).
    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &tuning);
    let mut g = prefill_graph(&[(DType::Q4K, 4, 4096, 4096), (DType::Q4K, 12, 1024, 1024)]);
    g.mtp_verify = true;
    assert_eq!(
        mrow_arm(t, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert!(!kq_f32_prefill(t, &g));
    assert_eq!(
        mrow_arm(mrow_tier_of(t, &g, 4), &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        nc_gemm_choice(t, &g, DType::Q4K, true, 12, 1024, 1024, 0),
        Some(NcGemm::Mmq)
    );
    // The same graph outside verify is demoted.
    g.mtp_verify = false;
    assert!(kq_f32_prefill(t, &g));
}

/// A routed-expert prefill past `moe.small_m` can run its batched expert GEMMs on int8
/// activations, so it is not an f32-only prefill; at or below the threshold the small-batch
/// path's dequantising GEMVs are f32, and on a device without the packed int8 dot no expert
/// arm is int8. Decode rows (`rows == 1`) are not a prefill phase.
#[test]
fn a_routed_expert_prefill_past_the_small_batch_threshold_is_not_f32_only() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // The threshold itself and every row down to decode's one is the small-m path.
    assert!(!moe_prefill_runs_int8(t, 8));
    assert!(!moe_prefill_runs_int8(t, 1));
    assert!(moe_prefill_runs_int8(t, 9));
    assert!(moe_prefill_runs_int8(t, 512));
    let no_dot = nc_caps(false);
    let t = nc_tier(&no_dot, &vk, &tuning);
    assert!(!moe_prefill_runs_int8(t, 512));
    // `moe.int8_experts` off keeps the small-batch path past the threshold, so the phase is not
    // an int8 one and the fp32 tile may be chosen into it.
    let experts_off = crate::tuning::Tuning {
        moe_int8_experts: false,
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &experts_off);
    assert!(!moe_prefill_runs_int8(t, 512));
    assert!(prefill_is_f32_only(t, &routed_prefill_graph(512, 1024)));
}

/// A prefill graph holding one `Op::MoeFfn` over `rows` tokens of width `ne`, with `x` the
/// seam's FLAT `[rows * ne]` activation (the shape production builds — a 2-D `[rows, ne]`
/// would make `shape.first()` look like the row count and hide the bug this guards).
fn routed_prefill_graph(rows: usize, ne: usize) -> Graph {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows * ne], DType::F32));
    let y = g.output(TensorDesc::new(vec![rows * ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router: x,
        gate_exps: x,
        up_exps: x,
        down_exps: x,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: y,
        ne: ne as u32,
        n_expert: 128,
        n_used: 8,
        n_ff_exp: 256,
        scale: 1.0,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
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
        ungated: false,
        router_ne: 0,
    });
    g
}

/// The routed prefill's row count is its token count, not its flat activation width: four
/// tokens over 128 experts is the small-batch (f32) path even though the flat width is 512,
/// and 512 tokens is not. Reading `shape.first()` would call every real routed prefill int8.
#[test]
fn a_routed_prefill_is_judged_by_its_token_rows_not_its_flat_width() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    assert!(prefill_is_f32_only(t, &routed_prefill_graph(4, 128)));
    assert!(!prefill_is_f32_only(t, &routed_prefill_graph(512, 128)));
}

/// A `rows`-token `Op::MoeFfn` over Q4_K gate/up/down expert banks (`ne = nff = 256`).
fn q4k_moe_graph(rows: usize) -> Graph {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows * 256], DType::F32));
    let w = g.weight(TensorDesc::new(vec![4, 256, 256], DType::Q4K));
    let y = g.output(TensorDesc::new(vec![rows * 256], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router: x,
        gate_exps: w,
        up_exps: w,
        down_exps: w,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: y,
        ne: 256,
        n_expert: 4,
        n_used: 2,
        n_ff_exp: 256,
        scale: 1.0,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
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
        ungated: false,
        router_ne: 0,
    });
    g
}

/// A small-batch (`rows = 2..=moe.small_m`) `Op::MoeFfn` with a `Q4_K` expert bank takes the
/// multi-row int8 `dp4a` id-GEMV when `caps.i8_dot && moe.int8_experts`, so `prefill_is_f32_only`
/// must refuse the fp32 K-quant tile there, while decode (`rows == 1`) or `moe.int8_experts =
/// false` stays f32-only; past `moe.small_m` the batched arm still runs its int8 expert GEMMs.
#[test]
fn a_small_m_q4k_moe_prefill_is_not_f32_only() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    assert!(!prefill_is_f32_only(t, &q4k_moe_graph(4)));
    assert!(prefill_is_f32_only(t, &q4k_moe_graph(1)));
    // Past `moe.small_m` the batched arm still runs its int8 expert GEMMs.
    assert!(!prefill_is_f32_only(t, &q4k_moe_graph(512)));
    let no_dot = nc_caps(false);
    assert!(prefill_is_f32_only(
        nc_tier(&no_dot, &vk, &tuning),
        &q4k_moe_graph(4)
    ));
    let experts_off = crate::tuning::Tuning {
        moe_int8_experts: false,
        ..kq_tuning()
    };
    assert!(prefill_is_f32_only(
        nc_tier(&caps, &vk, &experts_off),
        &q4k_moe_graph(4)
    ));
}

/// A graph PART of a routed forward can hold the Linears and not the `MoeFfn` (a multi-GPU
/// segment, a layer span), while the model's experts still run the int8 expert GEMMs beside
/// it. A part carries no expert dtype, so past decode (`rows > 1`) it is refused whenever
/// `caps.i8_dot && moe.int8_experts` are on, while decode (`rows == 1`) and
/// `moe.int8_experts = false` keep the tile available.
#[test]
fn a_linear_part_of_a_routed_forward_is_judged_by_its_own_rows() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // A Q4_K `[1000, 1152]` at 512 rows is f32 by itself: its weight is under the int8
    // multi-row floor and `out_f` is not a 64-multiple, so neither the mrow int8 arm nor the
    // mmq tile takes it. Only the routed-forward rule can refuse it here.
    let plain = prefill_graph(&[(DType::Q4K, 512, 1152, 1000)]);
    assert!(prefill_is_f32_only(t, &plain));
    let mut part = prefill_graph(&[(DType::Q4K, 512, 1152, 1000)]);
    part.part_of_routed = true;
    assert!(!prefill_is_f32_only(t, &part));
    // At or below `moe.small_m`, a `rows > 1` part is refused too: its experts may be a Q4_K
    // small-m int8 bank (`native_mmv_id_multi`).
    let mut small = prefill_graph(&[(DType::Q4K, 4, 1152, 1000)]);
    small.part_of_routed = true;
    assert!(!prefill_is_f32_only(t, &small));
    // Decode rows (`rows == 1`) stay f32-only.
    let mut decode = prefill_graph(&[(DType::Q4K, 1, 1152, 1000)]);
    decode.part_of_routed = true;
    assert!(prefill_is_f32_only(t, &decode));
    // With `moe.int8_experts` off no int8 expert arm runs, so the part is f32-only again.
    let experts_off = crate::tuning::Tuning {
        moe_int8_experts: false,
        ..kq_tuning()
    };
    let t_off = nc_tier(&caps, &vk, &experts_off);
    assert!(prefill_is_f32_only(t_off, &small));
}

/// gemma-3-1b's mixture of prefill weights, Q4_K beside 1152-wide Q5_0 and Q8_0, is covered by
/// the fp32 tile whole, so the phase is f32 and every Linear takes it.
#[test]
fn a_prefill_of_gemma3s_formats_takes_the_fp32_tile_for_every_linear() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    const LINEARS: [(DType, usize, usize, usize); 3] = [
        (DType::Q4K, 32, 1024, 1024),
        (DType::Q5_0, 32, 1152, 1152),
        (DType::Q8_0, 32, 1152, 1152),
    ];
    let g = prefill_graph(&LINEARS);
    assert!(prefill_is_f32_only(t, &g));
    for (dt, m, in_f, out_f) in LINEARS {
        let choice = nc_gemm_choice(t, &g, dt, true, m, in_f, out_f, 0);
        assert!(
            matches!(choice, Some(NcGemm::KqFma { .. })),
            "{dt:?}: {choice:?}"
        );
    }
}

/// A multi-row `Linear` the routing sends to the f32 dequant GEMV (a weight under the int8
/// floor) does not refuse the tile even where the tile cannot cover it: the phase is f32.
#[test]
fn an_f32_multi_row_gemv_does_not_refuse_the_tile() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // An MXFP4 `[1280, 1152]` at m = 4: under the int8 multi-row floor, and a format the fp32
    // tile has no build for, so only the f32 multi-row arm keeps the phase f32. The int8 `mmq`
    // test further down would refuse it.
    let g = prefill_graph(&[(DType::Mxfp4, 4, 1280, 1152)]);
    assert_eq!(
        mrow_arm(t, &g, DType::Mxfp4, 4, 1280, 1152),
        Some(MrowArm::F32)
    );
    assert_eq!(crate::kernels::native_gemm_kq_fma_block(DType::Mxfp4), None);
    assert!(prefill_is_f32_only(t, &g));
}

/// `prefill_is_f32_only` must return `false` whenever `q2_warp_choice` routes a `Q2_0`
/// `mtp_verify` Linear to int8 `native_mmv_q2_warp_mrow`, even when `mrow_arm` returns `F32`
/// (`m = 2 < mmv_mrow.min_m`) or `None` (`m = 9..=16` past `m16_wide_out_f_max`), and return
/// `true` on the same graphs when `mmv_mw.q2_warp = off`.
#[test]
fn q2_warp_verify_refuses_f32_only_prefill() {
    let caps = nc_caps(true);
    let vk = infr_core::config::VulkanCfg::default();
    let off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "linear.lineup=auto,mmv_mrow.min_m=3")],
    );
    let nr2 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "linear.lineup=auto,mmv_mw.q2_warp=nr2,mmv_mrow.min_m=3",
        )],
    );

    // Case 1: `mrow_arm` returns `Some(MrowArm::F32)` (`m = 2 < min_m = 3`), while
    // `q2_warp_choice` fires on `mtp_verify = true` (`4M >= mmv_mw.min_elems = 0`).
    let mut g_m2 = prefill_graph(&[(DType::Q2_0, 2, 2048, 2048)]);
    g_m2.mtp_verify = true;
    let t_off = nc_tier(&caps, &vk, &off);
    let t_nr2 = nc_tier(&caps, &vk, &nr2);
    assert_eq!(
        mrow_arm(t_off, &g_m2, DType::Q2_0, 2, 2048, 2048),
        Some(MrowArm::F32)
    );
    assert!(prefill_is_f32_only(t_off, &g_m2));
    assert_eq!(
        mrow_arm(t_nr2, &g_m2, DType::Q2_0, 2, 2048, 2048),
        Some(MrowArm::F32)
    );
    assert!(!prefill_is_f32_only(t_nr2, &g_m2));
    // Ordinary prefill (`mtp_verify = false`) never takes `q2_warp`.
    g_m2.mtp_verify = false;
    assert!(prefill_is_f32_only(t_nr2, &g_m2));

    // Case 2: `mrow_arm` returns `None` (`m = 12`, `out_f = 12288 > m16_wide_out_f_max = 8192`),
    // with `gemm.mmq_fallback = false` so only `q2_warp_choice` distinguishes int8 vs f32.
    let off_cap = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "linear.lineup=auto,mmv_mrow.m16_wide_out_f_max=8192,gemm.mmq_fallback=false",
        )],
    );
    let k16_cap = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "linear.lineup=auto,mmv_mw.q2_warp=k16_nr1,mmv_mrow.m16_wide_out_f_max=8192,\
             gemm.mmq_fallback=false",
        )],
    );
    let mut g_m12 = prefill_graph(&[(DType::Q2_0, 12, 2048, 12288)]);
    g_m12.mtp_verify = true;
    let t_off_nommq = nc_tier(&caps, &vk, &off_cap);
    let t_k16_nommq = nc_tier(&caps, &vk, &k16_cap);
    assert_eq!(
        mrow_arm(t_off_nommq, &g_m12, DType::Q2_0, 12, 2048, 12288),
        None
    );
    assert!(prefill_is_f32_only(t_off_nommq, &g_m12));
    assert_eq!(
        mrow_arm(t_k16_nommq, &g_m12, DType::Q2_0, 12, 2048, 12288),
        None
    );
    assert!(!prefill_is_f32_only(t_k16_nommq, &g_m12));
}

/// `prefill_is_f32_only` must return `false` whenever `kq_warp_choice` routes a `Q4_K` or `Q6_K`
/// `mtp_verify` Linear to the int8 `exp_native_gemv_kq_warp_mrow_i8_*` twin
/// (`gemv.kq_warp_act = exp_int8`), even when `mrow_arm` returns `F32` (`m = 2 < mmv_mrow.min_m`)
/// or `None` (`m = 9..=16` past `m16_wide_out_f_max`), and return `true` on the same graphs with
/// `gemv.kq_warp_act = f32` and on ordinary prefill.
#[test]
fn exp_int8_kq_warp_verify_refuses_f32_only_prefill() {
    let caps = nc_caps(true);
    let vk = infr_core::config::VulkanCfg::default();
    let tune = |act: &str, extra: &str| {
        crate::tuning::tests::fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                &format!("linear.lineup=auto,gemv.kq_warp=true,gemv.kq_warp_act={act},{extra}"),
            )],
        )
    };
    for dt in [DType::Q4K, DType::Q6K] {
        // Case 1: `mrow_arm` returns `Some(MrowArm::F32)` (`m = 2 < min_m = 3`).
        let f32_m2 = tune("f32", "mmv_mrow.min_m=3");
        let int8_m2 = tune("exp_int8", "mmv_mrow.min_m=3");
        let mut g_m2 = prefill_graph(&[(dt, 2, 2048, 2048)]);
        g_m2.mtp_verify = true;
        let t_f32 = nc_tier(&caps, &vk, &f32_m2);
        let t_int8 = nc_tier(&caps, &vk, &int8_m2);
        assert_eq!(
            mrow_arm(t_int8, &g_m2, dt, 2, 2048, 2048),
            Some(MrowArm::F32),
            "{dt:?}"
        );
        assert!(prefill_is_f32_only(t_f32, &g_m2), "{dt:?} f32 m=2");
        assert!(!prefill_is_f32_only(t_int8, &g_m2), "{dt:?} exp_int8 m=2");
        // Ordinary prefill (`mtp_verify = false`) never takes the verify twin.
        g_m2.mtp_verify = false;
        assert!(prefill_is_f32_only(t_int8, &g_m2), "{dt:?} prefill m=2");

        // Case 2: `mrow_arm` returns `None` (`m = 12`, `out_f = 12288 > m16_wide_out_f_max`),
        // with `gemm.mmq_fallback = false` so only the `exp_int8` branch tells int8 from f32.
        let cap = "mmv_mrow.m16_wide_out_f_max=8192,gemm.mmq_fallback=false";
        let f32_m12 = tune("f32", cap);
        let int8_m12 = tune("exp_int8", cap);
        let mut g_m12 = prefill_graph(&[(dt, 12, 2048, 12288)]);
        g_m12.mtp_verify = true;
        let t_f32 = nc_tier(&caps, &vk, &f32_m12);
        let t_int8 = nc_tier(&caps, &vk, &int8_m12);
        assert_eq!(
            mrow_arm(t_int8, &g_m12, dt, 12, 2048, 12288),
            None,
            "{dt:?}"
        );
        assert!(prefill_is_f32_only(t_f32, &g_m12), "{dt:?} f32 m=12");
        assert!(!prefill_is_f32_only(t_int8, &g_m12), "{dt:?} exp_int8 m=12");
        g_m12.mtp_verify = false;
        assert!(prefill_is_f32_only(t_int8, &g_m12), "{dt:?} prefill m=12");
    }
}

/// `mrow_arm` honors `mmv_mrow.min_elems`, `mmv_mrow.min_m`, `mmv_mrow.max_out_f`,
/// `mmv_mrow.wide_out_f_max`, and `mmv_mrow.m16_wide_out_f_max`: shipped defaults are
/// `0`, `2`, `65536`, `65536`, `65536`; overrides admit or narrow `m = 2`, small
/// weights, wide outputs, and 5..=8 / 9..=16 wide projections independently to
/// `MrowArm::Int8` only when `caps.i8_dot` is true, `MROW16_BAND` falls through to `None` when
/// `m < mmv_mrow.min_m` or `out_f >= max_out_f`, and `Graph::mtp_verify` keeps its
/// decode-dtype and MoE-float symmetry invariants.
#[test]
fn mrow_arm_follows_mmv_mrow_threshold_tuning_params() {
    let vk = infr_core::config::VulkanCfg::default();
    let dot = nc_caps(true);
    let no_dot = nc_caps(false);
    let g = Graph::new();

    let unknown_auto = |extra: &str| {
        let tune = if extra.is_empty() {
            "linear.lineup=auto".to_string()
        } else {
            format!("linear.lineup=auto,{extra}")
        };
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", &tune)])
    };

    // Shipped defaults.
    let def = unknown_auto("");
    assert_eq!(
        (
            def.mmv_mrow_min_elems,
            def.mmv_mrow_min_m,
            def.mmv_mrow_max_out_f,
            def.mmv_mrow_wide_out_f_max,
            def.mmv_mrow_m16_wide_out_f_max,
        ),
        (0, 2, 65536, 65536, 65536)
    );
    let t_def = nc_tier(&dot, &vk, &def);
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 2, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 3, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 1024, 1024),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 65536),
        Some(MrowArm::F32)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 65504),
        Some(MrowArm::Int8)
    );
    // Raising `min_elems` and `min_m` gates small weights and `m = 2` back to `F32`.
    let floored = unknown_auto("mmv_mrow.min_elems=8388608,mmv_mrow.min_m=3");
    let t_floored = nc_tier(&dot, &vk, &floored);
    assert_eq!(
        mrow_arm(t_floored, &g, DType::Q4K, 2, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert_eq!(
        mrow_arm(t_floored, &g, DType::Q4K, 4, 1024, 1024),
        Some(MrowArm::F32)
    );
    // At defaults (`65536`, `65536`), m = 8 and m = 16 at out_f = 12288 take `MrowArm::Int8`,
    // while out_f = 65536 still obeys `mmv_mrow.max_out_f` (strict `< 65536`: `F32` at m = 8,
    // `None` at m = 16), and out_f = 65568 falls through to tiled GEMM (`None`) while m = 4
    // ignores the wide ceiling (`narrow_max_m = 4`) and falls back to `F32`.
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 8, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 16, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 8, 2048, 65536),
        Some(MrowArm::F32)
    );
    assert_eq!(mrow_arm(t_def, &g, DType::Q4K, 16, 2048, 65536), None);
    assert_eq!(mrow_arm(t_def, &g, DType::Q4K, 8, 2048, 65568), None);
    assert_eq!(mrow_arm(t_def, &g, DType::Q4K, 16, 2048, 65568), None);
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 65568),
        Some(MrowArm::F32)
    );

    // Narrowing ONLY `mmv_mrow.m16_wide_out_f_max` (MX550 opt-out) keeps m = 5..=8 at
    // `wide_out_f_max = 65536` (`Int8` at 12288) while sending m = 9..=16 at out_f = 12288
    // to tiled GEMM (`None`), with out_f = 8192 still included (`<=`).
    let narrow_m16 = unknown_auto("mmv_mrow.m16_wide_out_f_max=8192");
    let t_narrow_m16 = nc_tier(&dot, &vk, &narrow_m16);
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 8, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 16, 2048, 12288),
        None
    );
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 16, 2048, 8192),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 8, 2048, 65536),
        Some(MrowArm::F32)
    );

    // Narrowing ONLY `mmv_mrow.wide_out_f_max` sends m = 5..=8 at out_f = 12288 to tiled GEMM
    // (`None`) while keeping m = 9..=16 at `m16_wide_out_f_max = 65536` (`Int8` at 12288),
    // with out_f = 8192 still included (`<=`).
    let narrow_m8 = unknown_auto("mmv_mrow.wide_out_f_max=8192");
    let t_narrow_m8 = nc_tier(&dot, &vk, &narrow_m8);
    assert_eq!(mrow_arm(t_narrow_m8, &g, DType::Q4K, 8, 2048, 12288), None);
    assert_eq!(
        mrow_arm(t_narrow_m8, &g, DType::Q4K, 8, 2048, 8192),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_m8, &g, DType::Q4K, 16, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_narrow_m8, &g, DType::Q4K, 16, 2048, 65536), None);

    // Narrowing both to `8192` sends both m = 8 and m = 16 at out_f = 12288 to tiled GEMM
    // (`None`) while keeping m = 4 (`narrow_max_m = 4`) and out_f = 8192 (`<=`) on Int8.
    let narrow_both = unknown_auto("mmv_mrow.wide_out_f_max=8192,mmv_mrow.m16_wide_out_f_max=8192");
    let t_narrow_both = nc_tier(&dot, &vk, &narrow_both);
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 8, 2048, 12288),
        None
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 16, 2048, 12288),
        None
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 4, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 8, 2048, 8192),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 16, 2048, 8192),
        Some(MrowArm::Int8)
    );

    // Zeroing each band ceiling independently: `wide_out_f_max = 0` sends m = 5..=8 to tiled
    // GEMM while keeping m = 2..=4 (`narrow_max_m = 4`) and m = 9..=16; `m16_wide_out_f_max =
    // 0` sends m = 9..=16 to tiled GEMM while keeping m = 5..=8.
    let wide_zero = unknown_auto("mmv_mrow.wide_out_f_max=0");
    let t_wide_zero = nc_tier(&dot, &vk, &wide_zero);
    assert_eq!(
        mrow_arm(t_wide_zero, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );

    // `mmv_mrow.max_m` caps the admitted mrows (setting 8 disables the 9..=16 band cleanly).
    let cap8 = unknown_auto("mmv_mrow.max_m=8");
    let t_cap8 = nc_tier(&dot, &vk, &cap8);
    assert_eq!(
        mrow_arm(t_cap8, &g, DType::Q4K, 8, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_cap8, &g, DType::Q4K, 9, 4096, 4096), None);
    let cap4 = unknown_auto("mmv_mrow.max_m=4");
    let t_cap4 = nc_tier(&dot, &vk, &cap4);
    assert_eq!(
        mrow_arm(t_cap4, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_cap4, &g, DType::Q4K, 5, 4096, 4096), None);

    // `mmv_mrow.narrow_max_m` shifts where `wide_out_f_max` takes effect.
    let narrow2 = unknown_auto("mmv_mrow.narrow_max_m=2,mmv_mrow.wide_out_f_max=8192");
    let t_narrow2 = nc_tier(&dot, &vk, &narrow2);
    assert_eq!(
        mrow_arm(t_narrow2, &g, DType::Q4K, 2, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_narrow2, &g, DType::Q4K, 3, 2048, 12288), None);
    let narrow6 = unknown_auto("mmv_mrow.narrow_max_m=6,mmv_mrow.wide_out_f_max=8192");
    let t_narrow6 = nc_tier(&dot, &vk, &narrow6);
    assert_eq!(
        mrow_arm(t_narrow6, &g, DType::Q4K, 6, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_narrow6, &g, DType::Q4K, 7, 2048, 12288), None);
    assert_eq!(mrow_arm(t_wide_zero, &g, DType::Q4K, 5, 4096, 4096), None);
    assert_eq!(
        mrow_arm(t_wide_zero, &g, DType::Q4K, 12, 4096, 4096),
        Some(MrowArm::Int8)
    );
    let m16_zero = unknown_auto("mmv_mrow.m16_wide_out_f_max=0");
    let t_m16_zero = nc_tier(&dot, &vk, &m16_zero);
    assert_eq!(
        mrow_arm(t_m16_zero, &g, DType::Q4K, 8, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_m16_zero, &g, DType::Q4K, 12, 4096, 4096), None);

    // Overriding all three routes m = 2, 1024x1024, and out_f = 151936 to Int8 when
    // `caps.i8_dot` is true, and keeps F32 when `caps.i8_dot` is false.
    let open = unknown_auto("mmv_mrow.min_elems=0,mmv_mrow.min_m=2,mmv_mrow.max_out_f=max");
    let t_open = nc_tier(&dot, &vk, &open);
    let t_open_nodot = nc_tier(&no_dot, &vk, &open);
    for (m, in_f, out_f) in [(2, 4096, 4096), (4, 1024, 1024), (4, 1024, 151936)] {
        assert_eq!(
            mrow_arm(t_open, &g, DType::Q4K, m, in_f, out_f),
            Some(MrowArm::Int8),
            "i8_dot=true shape=({m},{in_f},{out_f})"
        );
        assert_eq!(
            mrow_arm(t_open_nodot, &g, DType::Q4K, m, in_f, out_f),
            Some(MrowArm::F32),
            "i8_dot=false shape=({m},{in_f},{out_f})"
        );
    }
    // `prefill_is_f32_only` shares `mrow_arm`, so raising `min_m` to 3 flips m=2 prefill back.
    let m2_graph = prefill_graph(&[(DType::Q4K, 2, 4096, 4096)]);
    assert!(prefill_is_f32_only(t_floored, &m2_graph));
    assert!(!prefill_is_f32_only(t_def, &m2_graph));
    assert!(!prefill_is_f32_only(t_open, &m2_graph));

    // Explicit numeric `max_out_f` enforces strict `<`.
    let cap_exact = unknown_auto("mmv_mrow.min_elems=0,mmv_mrow.max_out_f=151936");
    let cap_above = unknown_auto("mmv_mrow.min_elems=0,mmv_mrow.max_out_f=151937");
    assert_eq!(
        mrow_arm(
            nc_tier(&dot, &vk, &cap_exact),
            &g,
            DType::Q4K,
            4,
            1024,
            151936
        ),
        Some(MrowArm::F32)
    );
    assert_eq!(
        mrow_arm(
            nc_tier(&dot, &vk, &cap_above),
            &g,
            DType::Q4K,
            4,
            1024,
            151936
        ),
        Some(MrowArm::Int8)
    );

    // `max_out_f = 0` disables `MrowArm::Int8`: `MROW_BAND` keeps `MrowArm::F32` and
    // `MROW16_BAND` falls through to `None` (tiled GEMM).
    let cap_zero = unknown_auto("mmv_mrow.min_elems=0,mmv_mrow.max_out_f=0");
    let t_zero = nc_tier(&dot, &vk, &cap_zero);
    assert_eq!(
        mrow_arm(t_zero, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert_eq!(mrow_arm(t_zero, &g, DType::Q4K, 12, 4096, 4096), None);

    // `MROW16_BAND` (m = 9..=16) has no f32 fallback: raising `min_m` past `m` must fall
    // through to `None` (tiled GEMM), never `Some(MrowArm::F32)`.
    let high_min_m = unknown_auto("mmv_mrow.min_m=12");
    let t_high = nc_tier(&dot, &vk, &high_min_m);
    assert_eq!(mrow_arm(t_high, &g, DType::Q4K, 10, 4096, 4096), None);
    assert_eq!(
        mrow_arm(t_high, &g, DType::Q4K, 12, 4096, 4096),
        Some(MrowArm::Int8)
    );

    // `Graph::mtp_verify` still obeys `mmv_mw.decode_int8` and `mmv_mw.moe_float` at m = 2.
    let mut verify = Graph::new();
    verify.mtp_verify = true;
    assert_eq!(
        mrow_arm(t_open, &verify, DType::Q4K, 2, 1024, 1024),
        Some(MrowArm::Int8)
    );
    let open_q5k_off =
        unknown_auto("mmv_mrow.min_elems=0,mmv_mrow.min_m=2,mmv_mw.decode_int8@q5_k=false");
    let t_open_q5k_off = nc_tier(&dot, &vk, &open_q5k_off);
    assert_eq!(
        mrow_arm(t_open_q5k_off, &verify, DType::Q5K, 2, 1024, 1024),
        Some(MrowArm::F32)
    );
    verify.part_of_routed = true;
    assert_eq!(
        mrow_arm(t_open, &verify, DType::Q4K, 2, 1024, 1024),
        Some(MrowArm::F32)
    );
    // At m = 9..=16 (past `linear_native_mrow_at`'s 8-row limit), `mrow_arm` returns `None`, and
    // `moe_verify_keep_float` keeps the verify batch off the tiled int8 `mmq` tier so MoE verify
    // matches one-row float decode.
    assert_eq!(mrow_arm(t_open, &verify, DType::Q4K, 12, 1024, 1024), None);
    assert!(
        moe_verify_keep_float(&open, &verify, 12),
        "routed MTP verify at m=12 with mmv_mw.moe_float must stay off tiled int8 GEMM"
    );
    let moe_float_off = unknown_auto("mmv_mw.moe_float=false");
    assert!(
        !moe_verify_keep_float(&moe_float_off, &verify, 12),
        "mmv_mw.moe_float=false releases the float verify guard"
    );
    let mut non_verify = Graph::new();
    non_verify.part_of_routed = true;
    assert!(
        !moe_verify_keep_float(&open, &non_verify, 12),
        "ordinary prefill on a routed graph still uses tiled GEMM"
    );

    // Without native int8 (`!i8_dot`), or when `demote_int8_mrow` is active (all-float prefill),
    // every quantized format takes `MrowArm::F32` across both `MROW_BAND` (m = 2..=8) and
    // `MROW16_BAND` (m = 9..=16), including TQ2_0 and the grid i-quants.
    let no_dot = infr_core::backend::Capabilities::default();
    let t_no_dot = nc_tier(&no_dot, &vk, &open);
    let t_demoted = t_open.demoting_int8_mrow();
    for dt in [
        DType::Q4K,
        DType::Q6K,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q5_0,
        DType::Tq2_0,
        DType::Iq2Xxs,
        DType::Iq2Xs,
        DType::Iq2S,
        DType::Iq3Xxs,
        DType::Iq3S,
        DType::Iq1S,
        DType::Iq1M,
    ] {
        for m in [2usize, 4, 8, 9, 16] {
            assert_eq!(
                mrow_arm(t_no_dot, &g, dt, m, 1024, 1024),
                Some(MrowArm::F32),
                "!i8_dot {dt:?} m={m}"
            );
            assert_eq!(
                mrow_arm(t_demoted, &g, dt, m, 1024, 1024),
                Some(MrowArm::F32),
                "demoted {dt:?} m={m}"
            );
        }
    }
}

/// `deltanet.prefill_mode` picks the batched DeltaNet kernels, each mode falling down the list
/// past a kernel that cannot serve the shape, and one row always takes the recurrence.
#[test]
fn deltanet_route_follows_prefill_mode() {
    use crate::tuning::DeltaNetPrefill as Mode;
    use DeltaNetRoute as R;
    let ncol = crate::recorder::DN_SEQ_NCOL;
    // (mode, rows, head_k, head_v) -> route
    let cases = [
        (Mode::Seq, 1, 128, 128, R::Serial),
        (Mode::Seq, 2, 128, 128, R::Seq),
        (Mode::Seq, 512, 128, 128, R::Seq),
        (Mode::Seq, 512, 64, 128, R::ChunkedSplit),
        (Mode::Seq, 512, 128, ncol + 1, R::ChunkedSplit),
        (Mode::ChunkedSplit, 512, 128, 128, R::ChunkedSplit),
        (Mode::ChunkedSplit, 512, 64, 128, R::ChunkedSplit),
        (Mode::ChunkedSplit, 1, 128, 128, R::Serial),
        (Mode::Chunked, 512, 128, 128, R::Chunked),
        (Mode::Chunked, 1, 128, 128, R::Serial),
        (Mode::Serial, 512, 128, 128, R::Serial),
    ];
    for (mode, rows, kd, vd, want) in cases {
        assert_eq!(
            deltanet_route(mode, rows, kd, vd),
            want,
            "{mode:?} rows={rows} kd={kd} vd={vd}"
        );
    }

    // Fused Q8 eligibility respects per-route workgroup/shared-memory requirements.
    assert!(deltanet_q8_kernel_ok(
        R::Seq,
        8,
        128,
        128,
        32_768,
        true,
        true
    ));
    assert!(!deltanet_q8_kernel_ok(
        R::Seq,
        8,
        128,
        128,
        32_768,
        true,
        false
    ));
    assert!(deltanet_q8_kernel_ok(
        R::ChunkedSplit,
        8,
        64,
        128,
        crate::recorder::DELTANET_SCAN_Q8_SHARED_BYTES,
        true,
        false
    ));
    assert!(!deltanet_q8_kernel_ok(
        R::ChunkedSplit,
        8,
        64,
        128,
        crate::recorder::DELTANET_SCAN_Q8_SHARED_BYTES - 1,
        true,
        true
    ));
    assert!(deltanet_q8_kernel_ok(
        R::Chunked,
        8,
        64,
        128,
        crate::recorder::DELTANET_CHUNKED_SHARED_BYTES,
        true,
        false
    ));
    assert!(!deltanet_q8_kernel_ok(
        R::Chunked,
        8,
        64,
        128,
        32_768,
        true,
        true
    ));
    assert!(deltanet_q8_kernel_ok(
        R::Serial,
        1,
        128,
        128,
        16_384,
        false,
        true
    ));
    assert!(!deltanet_q8_kernel_ok(
        R::Serial,
        1,
        128,
        128,
        16_384,
        true,
        false
    ));
    assert!(deltanet_q8_kernel_ok(
        R::Serial,
        1,
        64,
        128,
        16_384,
        true,
        false
    ));
}

/// `deltanet.prefill_mode` picks the KDA tiers (`Seq`, `Chunked`, `Serial`), falling back when
/// `kda_seq`'s `kd == 128` / `NCOL | vd` constraints do not hold, and routing single-row decode to
/// `Serial`.
#[test]
fn kda_route_follows_prefill_mode() {
    use crate::tuning::DeltaNetPrefill as Mode;
    use KdaRoute as R;
    let ncol = crate::recorder::DN_SEQ_NCOL;
    let cases = [
        (Mode::Seq, 1, 128, 128, R::Serial),
        (Mode::Seq, 2, 128, 128, R::Seq),
        (Mode::Seq, 512, 128, 128, R::Seq),
        (Mode::Seq, 512, 64, 128, R::Chunked),
        (Mode::Seq, 512, 128, ncol + 1, R::Chunked),
        (Mode::ChunkedSplit, 512, 128, 128, R::Chunked),
        (Mode::Chunked, 512, 128, 128, R::Chunked),
        (Mode::Chunked, 1, 128, 128, R::Serial),
        (Mode::Serial, 512, 128, 128, R::Serial),
    ];
    for (mode, rows, kd, vd, want) in cases {
        assert_eq!(
            kda_route(mode, rows, kd, vd),
            want,
            "{mode:?} rows={rows} kd={kd} vd={vd}"
        );
    }
}

/// A fused prefill `Linear + Add` (`m > 1`, `is_fused_add = true`) consumes the same int8
/// activation memo as its unfused route: the fused `_res` twin or the unfused fallback both run
/// the same `mrow` route and quantize `x` into the `mmvr` pool. Regression: rejecting every
/// `is_fused_add` Linear at `m > 1` killed int8 producer fusion (`silu_mul_fused_q8` etc.) on
/// prefill `down_proj`.
#[test]
fn a_fused_prefill_add_linear_consumes_the_mmvr_q8_memo() {
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    let tuning = crate::tuning::Tuning {
        gemm_kq_fma: false,
        mmv_mrow_min_m: 2,
        ..kq_tuning()
    };
    for dt in [DType::Q4K, DType::Q6K] {
        for m in [2, 4, 8] {
            let g = prefill_graph(&[(dt, m, 4096, 4096)]);
            for resident_buf in [true, false] {
                assert_eq!(
                    linear_q8_consumer_for(
                        &caps,
                        &vk,
                        &tuning,
                        Recorder::MAX_GROUP_COUNT_X,
                        false,
                        false,
                        &g,
                        dt,
                        resident_buf,
                        m,
                        4096,
                        4096,
                        0,
                        true,
                    ),
                    Some(Q8Consumer {
                        tags: Q8_TAGS_VERIFY,
                        lo_tags: None,
                        memo_tag: "mmvr",
                        alloc_rows: m,
                    }),
                    "{dt:?} m={m} resident_buf={resident_buf}"
                );
            }
        }
        // Decode `m == 1` with a fused add and `w_off != 0`: the fused residual epilogue is
        // skipped, so the Q8 consumer matches the unfused decode prediction for the same offset.
        let mut decode = prefill_graph(&[(dt, 1, 4096, 4096)]);
        if let Op::Linear { w_off, .. } = &mut decode.ops[0] {
            *w_off = 4096;
        }
        for resident_buf in [true, false] {
            let consumer = |is_fused_add: bool| {
                linear_q8_consumer_for(
                    &caps,
                    &vk,
                    &tuning,
                    Recorder::MAX_GROUP_COUNT_X,
                    false,
                    false,
                    &decode,
                    dt,
                    resident_buf,
                    1,
                    4096,
                    4096,
                    4096,
                    is_fused_add,
                )
            };
            assert_eq!(
                consumer(true),
                consumer(false),
                "{dt:?} m=1 w_off=4096 resident_buf={resident_buf}"
            );
        }
    }
}

/// `Op::AddBias` preserves `mmv_memo` for a memoized input tensor `hn` when its destination is a
/// different tensor (such as Qwen2's `q += qb` between `Linear(hn -> q)` and `Linear(hn -> k)`),
/// and invalidates it whenever `dst == hn`.
#[test]
fn add_bias_on_distinct_dst_preserves_mmv_memo() {
    let (hn, q, qb) = (TensorId(0), TensorId(1), TensorId(2));

    // Distinct destination (Qwen2 `q += qb` after `Linear(hn -> q)`): preserved.
    let q_bias = Op::AddBias {
        x: q,
        bias: qb,
        dst: q,
        rows: 1,
        n: 1536,
    };
    assert!(preserves_mmv_memo(&q_bias, hn));

    // Out-of-place read of `hn` into `q`: `hn` is not written, so still preserved.
    let out_of_place = Op::AddBias {
        x: hn,
        bias: qb,
        dst: q,
        rows: 1,
        n: 1536,
    };
    assert!(preserves_mmv_memo(&out_of_place, hn));

    // In-place on `hn`: `hn` is overwritten, so the memo must be cleared.
    let in_place_hn = Op::AddBias {
        x: hn,
        bias: qb,
        dst: hn,
        rows: 1,
        n: 1536,
    };
    assert!(!preserves_mmv_memo(&in_place_hn, hn));

    // Out-of-place write into `hn`: `hn` is overwritten, so the memo must be cleared.
    let overwrite_hn = Op::AddBias {
        x: q,
        bias: qb,
        dst: hn,
        rows: 1,
        n: 1536,
    };
    assert!(!preserves_mmv_memo(&overwrite_hn, hn));
}

/// Ops other than non-aliasing `Op::AddBias` do not preserve `mmv_memo` (even when their `dst`
/// differs from the memoized tensor); `Op::Linear` manages the memo explicitly via `memo_prev`.
#[test]
fn non_add_bias_ops_invalidate_mmv_memo() {
    let (hn, q, w, pos, dst) = (
        TensorId(0),
        TensorId(1),
        TensorId(2),
        TensorId(3),
        TensorId(4),
    );
    let ops = [
        Op::RmsNorm {
            x: q,
            weight: w,
            dst,
            rows: 1,
            dim: 1536,
            eps: 1e-6,
        },
        Op::Rope {
            x: q,
            positions: pos,
            dst,
            rows: 1,
            n_head: 12,
            head_dim: 128,
            rope_dim: 128,
            theta: 1_000_000.0,
            freq_factors: None,
            x_stride: 0,
            neox: true,
            backward: false,
            x_off: 0,
            bias: None,
        },
        Op::GatedAct {
            gate: q,
            up: w,
            dst,
            rows: 1,
            nff: 8960,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        },
        Op::Linear {
            x: hn,
            weight: w,
            dst,
            m: 1,
            in_f: 1536,
            out_f: 1536,
            w_off: 0,
        },
        Op::Add {
            a: q,
            b: w,
            dst,
            n: 1536,
        },
        Op::Scale {
            x: q,
            dst,
            s: 0.5,
            n: 1536,
        },
    ];
    for op in &ops {
        assert!(
            !preserves_mmv_memo(op, hn),
            "expected {op:?} to invalidate mmv_memo"
        );
    }
}

/// Class (a) (`!i8_dot`, no coopmat) and class (b) (emulated `i8_dot = true`, `!dot_accelerated`,
/// with or without f16 coopmat) resolve to the all-float lineup out of the box with zero int8
/// routes across prefill, decode, multi-row (`m = 2..=16`), MTP verify, and MoE. Class (c)
/// (`dot_accelerated = true`) keeps its existing default routing unchanged, and explicit
/// `linear.lineup` overrides win cleanly in both directions.
#[test]
fn lineup_rule_routes_class_a_b_c_and_overrides_cleanly() {
    let vk = infr_core::config::VulkanCfg::default();
    let kq_formats = [
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Q3K,
        DType::Q2K,
        DType::Iq4Xs,
        DType::Q4_0,
        DType::Q5_0,
        DType::Q8_0,
        DType::Q4_1,
        DType::Q5_1,
        DType::Iq4Nl,
        DType::Q2_0,
        DType::Pq2_0,
    ];
    let uncovered_formats = [DType::Mxfp4, DType::Iq2S, DType::Iq3S];

    // Class (a): `!i8_dot`, no coopmat (GCN / Polaris / Vega / unknown).
    // Class (b): emulated `i8_dot = true` on `!dot_accelerated`, both without and with coopmat.
    let class_a_caps = nc_caps(false);
    let class_b_nc_caps = nc_caps(true);
    let class_b_cm_caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::COOPMAT_TILE_16),
        ..nc_caps(true)
    };
    let rx580 = crate::tuning::tests::fixture_tuning("rx580-gcn-radv");
    let unknown = crate::tuning::tests::fixture_tuning("unknown");

    for (label, caps, tuning) in [
        ("class-a rx580", &class_a_caps, &rx580),
        ("class-a unknown", &class_a_caps, &unknown),
        ("class-b rx580 nc", &class_b_nc_caps, &rx580),
        ("class-b rx580 cm", &class_b_cm_caps, &rx580),
    ] {
        assert!(tuning.float_lineup(caps), "{label}: must be float lineup");
        assert!(
            !tuning.int8_dot_active(caps),
            "{label}: int8 dot must be gated off"
        );
        assert!(
            !tuning.int8_coopmat_allowed(),
            "{label}: int8 coopmat must be gated off"
        );
        let t = NcTier {
            caps,
            vk: &vk,
            tuning,
            max_x: Recorder::MAX_GROUP_COUNT_X,
            demote_int8_mrow: false,
        };
        // Mixed-quant graph (covered + uncovered) stays 100% f32 — never mixes int8 and f32.
        let mixed = prefill_graph(&[
            (DType::Q4K, 64, 1024, 1024),
            (DType::Q5_0, 64, 1024, 1024),
            (DType::Mxfp4, 64, 1024, 1024),
        ]);
        assert!(
            prefill_is_f32_only(t, &mixed),
            "{label}: mixed prefill must stay f32-only"
        );
        assert!(
            !moe_prefill_runs_int8(t, 64),
            "{label}: MoE prefill must not run int8"
        );

        // Prefill: non-coopmat picks `KqFma` for all 14 covered formats, never `Mmq`.
        if !caps.f16_coopmat() {
            for dt in kq_formats {
                let g = prefill_graph(&[(dt, 64, 1024, 1024)]);
                assert!(
                    matches!(
                        nc_gemm_choice(t, &g, dt, true, 64, 1024, 1024, 0),
                        Some(NcGemm::KqFma { .. })
                    ),
                    "{label} {dt:?}: expected KqFma prefill tile"
                );
            }
            for dt in uncovered_formats {
                let g = prefill_graph(&[(dt, 64, 1024, 1024)]);
                assert_ne!(
                    nc_gemm_choice(t, &g, dt, true, 64, 1024, 1024, 0),
                    Some(NcGemm::Mmq),
                    "{label} {dt:?}: must never drop into int8 Mmq"
                );
            }
        }

        // Multi-row (`m = 2..=16`): every format takes `MrowArm::F32`, never `MrowArm::Int8`.
        for dt in kq_formats.into_iter().chain(uncovered_formats) {
            for m in [2usize, 8, 9, 16] {
                let g = prefill_graph(&[(dt, m, 1024, 1024)]);
                assert_eq!(
                    mrow_arm(t, &g, dt, m, 1024, 1024),
                    Some(MrowArm::F32),
                    "{label} {dt:?} m={m}: expected MrowArm::F32"
                );
                assert!(
                    linear_q8_consumer_for(
                        caps,
                        &vk,
                        tuning,
                        Recorder::MAX_GROUP_COUNT_X,
                        true,
                        true,
                        &g,
                        dt,
                        true,
                        m,
                        1024,
                        1024,
                        0,
                        false,
                    )
                    .is_none(),
                    "{label} {dt:?} m={m}: must not consume int8 Q8 memo"
                );
            }
            // Decode (`m = 1`): zero int8 routes.
            let dec = prefill_graph(&[(dt, 1, 1024, 1024)]);
            assert!(
                !mmv_mw_choice(caps, tuning, dt, 1024, 1024, false),
                "{label} {dt:?}: mmv_mw_choice must be off"
            );
            assert!(
                !decode_linear_uses_q8_memo_for(caps, &vk, tuning, &dec, dt, 1024, 1024, 0, false),
                "{label} {dt:?}: decode must not use Q8 memo"
            );
        }
    }

    // Class (c): `dot_accelerated = true` keeps existing int8 defaults unchanged.
    for id in ["rx7900xtx-radv", "intel-arc-a750-anv", "mx550-nvidia"] {
        let t_def = crate::tuning::tests::fixture_tuning(id);
        let c_caps = nc_caps(true);
        assert!(
            !t_def.float_lineup(&c_caps) && t_def.int8_dot_active(&c_caps),
            "{id}: class (c) must keep int8 active by default"
        );
        let tier = NcTier {
            caps: &c_caps,
            vk: &vk,
            tuning: &t_def,
            max_x: Recorder::MAX_GROUP_COUNT_X,
            demote_int8_mrow: false,
        };
        let g = prefill_graph(&[(DType::Q4K, 64, 1024, 1024)]);
        assert_eq!(
            nc_gemm_choice(tier, &g, DType::Q4K, true, 64, 1024, 1024, 0),
            Some(NcGemm::Mmq),
            "{id}: class (c) non-coopmat default must remain Mmq"
        );
        let g4 = prefill_graph(&[(DType::Q4K, 4, 1024, 1024)]);
        assert_eq!(
            mrow_arm(tier, &g4, DType::Q4K, 4, 1024, 1024),
            Some(MrowArm::Int8),
            "{id}: class (c) mrow default must remain Int8"
        );

        // Explicit `linear.lineup=float` on class (c) flips cleanly to all-float.
        let t_float =
            crate::tuning::tests::fixture_tuning_env(id, &[("INFR_TUNE", "linear.lineup=float")]);
        let tier_f = NcTier {
            tuning: &t_float,
            ..tier
        };
        assert!(matches!(
            nc_gemm_choice(tier_f, &g, DType::Q4K, true, 64, 1024, 1024, 0),
            Some(NcGemm::KqFma { .. })
        ));
        assert_eq!(
            mrow_arm(tier_f, &g4, DType::Q4K, 4, 1024, 1024),
            Some(MrowArm::F32)
        );
    }

    // Explicit `linear.lineup=int8` on class (b) restores int8 when `caps.i8_dot` is true.
    let rx580_i8 = crate::tuning::tests::fixture_tuning_env(
        "rx580-gcn-radv",
        &[("INFR_TUNE", "linear.lineup=int8")],
    );
    assert!(rx580_i8.int8_dot_active(&class_b_nc_caps));
    assert!(!rx580_i8.int8_dot_active(&class_a_caps));
}

/// Every int8-dot gate in the adapter lowering must route through `Tuning::int8_dot_active` so
/// `linear.lineup = float` cannot be bypassed by a bare `.i8_dot` read.
#[test]
fn adapter_lowering_has_no_bare_i8_dot_reads() {
    use std::path::Path;

    fn scan(dir: &Path, hits: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).expect("read adapter dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n == "adapter_tests") {
                    continue;
                }
                scan(&path, hits);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs")
                || path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_tests.rs"))
            {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read source");
            let mut in_test_mod = false;
            for (i, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed == "#[cfg(test)]" {
                    in_test_mod = true;
                }
                if in_test_mod || trimmed.starts_with("//") {
                    continue;
                }
                let code = trimmed.split("//").next().unwrap_or("");
                if code.contains(".i8_dot") {
                    hits.push(format!("{}:{}: {trimmed}", path.display(), i + 1));
                }
            }
        }
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/adapter");
    let mut hits = Vec::new();
    scan(&root, &mut hits);
    assert!(
        hits.is_empty(),
        "bare `.i8_dot` reads in adapter lowering bypass `Tuning::int8_dot_active`:\n{}",
        hits.join("\n")
    );
}

/// `mmv_decode_admits` honors `mmv_decode.min_elems` (default 48 Mi weight elements, and
/// configurable down to 0 or above 48 Mi) without touching `mmv_mrow.min_elems`.
#[test]
fn mmv_decode_admits_honors_min_elems_threshold() {
    let caps = infr_core::backend::Capabilities {
        i8_dot: true,
        ..Default::default()
    };
    let vk = infr_core::config::VulkanCfg::default();
    let base = kq_tuning();
    assert_eq!(base.mmv_decode_min_elems, 48 << 20);
    // 4096 * 4096 = 16 Mi < 48 Mi -> rejected at default, admitted when floored to 0.
    assert!(!crate::adapter::mmv_decode_admits(
        &vk,
        &caps,
        &base,
        DType::Q4K,
        4096,
        4096,
        false,
    ));
    // 12288 * 4096 = 48 Mi -> admitted at default.
    assert!(crate::adapter::mmv_decode_admits(
        &vk,
        &caps,
        &base,
        DType::Q4K,
        12288,
        4096,
        false,
    ));
    let zero_floor = crate::tuning::Tuning {
        mmv_decode_min_elems: 0,
        ..base.clone()
    };
    assert!(crate::adapter::mmv_decode_admits(
        &vk,
        &caps,
        &zero_floor,
        DType::Q4K,
        4096,
        4096,
        false,
    ));
    let high_floor = crate::tuning::Tuning {
        mmv_decode_min_elems: 64 << 20,
        ..base
    };
    assert!(!crate::adapter::mmv_decode_admits(
        &vk,
        &caps,
        &high_floor,
        DType::Q4K,
        12288,
        4096,
        false,
    ));
}
