use super::*;

/// The generic defaults and rows reproduce, on every fixture, exactly the value each migrated
/// rule computed before the table existed (copied here from the pre-table code), except the int8
/// coopmat K-quant GEMM on RDNA4 under the AMD proprietary driver, which a later row keeps off,
/// the discrete RADV RDNA3 rows `radv-rdna3-flash-few-rows` and `radv-rdna3-mrows-gqa4`, and
/// `intel-xe1-discrete-mrow-untiled-int8`, which turns `mmv_mrow.untiled_int8` on for discrete
/// Intel Xe1 under Mesa ANV.
#[test]
fn defaults_are_the_pre_table_rules() {
    for (id, f) in fixtures() {
        let t = fixture_tuning(&id);
        // Hardware-matched sg_pref default: 64 on wave64-only (GCN), 16 on Intel, 32 elsewhere.
        let sg = if f.wave64 {
            64
        } else if f.subgroup_min > 0 && f.subgroup_min <= 16 && f.subgroup_max >= 16 {
            16
        } else if f.subgroup_max > 0 && f.subgroup_max < 32 {
            f.subgroup_max
        } else {
            32
        };
        assert_eq!(t.sg_pref, sg, "{id}");
        // Under the AMD proprietary driver only: split-K scales with the compute units, and the
        // int8 coopmat KQ path is on (`i8cm_kq_wanted`'s gate).
        let amd_prop = f.driver.as_deref() == Some("AMD_PROPRIETARY");
        assert_eq!(t.split_k_scale_by_cu, amd_prop, "{id}");
        // Except on RDNA4, where `amd-proprietary-rdna4-i8cm-kq-off` (added after the table)
        // keeps the int8 coopmat KQ path off there.
        assert_eq!(t.i8cm_kq_enabled, amd_prop && f.arch != "AmdRdna4", "{id}");
        assert_eq!(
            (t.split_k_fixed_grid, t.split_k_fill_per_cu),
            (128, 4),
            "{id}"
        );
        assert_eq!(t.i8cm_kq_l_fill_per_cu, 2, "{id}");
        // the recorder's mmv_o4 and the adapter's mmv_mw / mrow_arm int8 entry thresholds.
        assert_eq!(t.mmv_mw_min_elems, 0, "{id}");
        assert_eq!(
            (
                t.mmv_mrow_min_elems,
                t.mmv_mrow_min_m,
                t.mmv_mrow_max_out_f,
                t.mmv_mrow_wide_out_f_max,
                t.mmv_mrow_m16_wide_out_f_max,
            ),
            (
                0,
                2,
                65536,
                65536,
                if id == "mx550-nvidia" { 8192 } else { 65536 },
            ),
            "{id}"
        );
        assert_eq!(
            (t.mmv_o4_max_in_f, t.mmv_o4_all_widths),
            (2048, f.integrated),
            "{id}"
        );
        // The per-format int8 decode set defaults to all 12 formats (`DEFAULT_DECODE_INT8`),
        // except where `radv-rdna4-q4k-decode-float` turns Q4_K off on RDNA4 under RADV.
        assert_eq!(
            decode_int8_set(&t),
            if id == "rx9060xt-radv" {
                DEFAULT_DECODE_INT8_NO_Q4K.to_vec()
            } else {
                DEFAULT_DECODE_INT8.to_vec()
            },
            "{id}"
        );
        // The defaults the old read sites used, which their config fields held.
        assert_eq!(t.gemv_variant.as_deref(), Some("reg"), "{id}");
        assert_eq!(
            t.gemv_reg_single_max_in_f,
            (t.sg_pref * crate::kernels::GEMV_RM_V2_SUBBLOCK_WEIGHTS) as usize,
            "{id}"
        );
        assert!(t.gemv_rm_enabled, "{id}");
        assert_eq!(
            (t.gemv_rm_rows, t.gemv_rm_min_out, t.gemv_rm_max_out),
            (2, 2048, usize::MAX),
            "{id}"
        );
        assert!(t.gemv_sg_enabled && t.gemv_id_sg_enabled, "{id}");
        assert_eq!(
            (t.gemv_sg_rows, t.gemv_sg_min_out, t.gemv_sg_max_out),
            (2, 2048, 8192),
            "{id}"
        );
        // The family default holds on every device, integrated RADV included: no row moves it.
        let xe1_anv_igpu = f.arch == "IntelXe1"
            && f.driver.as_deref() == Some("INTEL_OPEN_SOURCE_MESA")
            && f.integrated;
        let rdna2_amdwin_igpu =
            f.arch == "AmdRdna2" && f.driver.as_deref() == Some("AMD_PROPRIETARY") && f.integrated;
        let mx550 = f.driver.as_deref() == Some("NVIDIA_PROPRIETARY") && f.device_id == 0x1f9f;
        // `radv-rdna3-flash-few-rows` lowers flash admission to 4 rows and 16 rows * KV heads (and
        // `radv-rdna3-mrows-gqa4` takes 4-head KV sharing) on discrete RDNA3 under RADV.
        let rdna3_radv =
            f.arch == "AmdRdna3" && f.driver.as_deref() == Some("MESA_RADV") && !f.integrated;
        assert_eq!(t.flash_min_rows, if rdna3_radv { 4 } else { 8 }, "{id}");
        assert_eq!(
            t.flash_min_head_rows,
            if rdna3_radv { 16 } else { 64 },
            "{id}"
        );
        // Off by default; `radv-rdna3-split-k-depth` gates half-filled split-K grids on the
        // per-split depth on discrete RDNA3 under RADV.
        assert_eq!(
            t.split_k_min_k_per_split,
            if rdna3_radv { 1152 } else { 0 },
            "{id}"
        );
        assert_eq!(
            t.flash_min_kv_deep,
            if xe1_anv_igpu || rdna2_amdwin_igpu {
                1024
            } else {
                8192
            },
            "{id}"
        );
        assert!(t.mmv_q4k_packed_meta, "{id}");
        assert_eq!(t.attn_nc_fa_gqa_heads, 2, "{id}");
        assert_eq!(t.attn_nc_fa_rows, 32, "{id}");
        // Off by default; `radv-rdna3-canvas-attn-tile` turns it on for discrete RDNA3 under RADV.
        assert_eq!(t.attn_nc_fa_canvas_tile, rdna3_radv, "{id}");
        // On for a discrete Xe1 under ANV alone (`intel-xe1-discrete-decode-short-pipeline`).
        let xe1_anv_discrete = f.arch == "IntelXe1"
            && f.driver.as_deref() == Some("INTEL_OPEN_SOURCE_MESA")
            && !f.integrated;
        let short = if xe1_anv_discrete {
            super::ShortPipeline::Hd128
        } else {
            super::ShortPipeline::Off
        };
        assert_eq!(t.attn_decode_short_pipeline, short, "{id}");
        // Off by default; on for Xe1 under ANV, integrated and discrete (their two table rows).
        assert_eq!(
            t.mmv_mrow_untiled_int8,
            xe1_anv_igpu || xe1_anv_discrete,
            "{id}"
        );
        // The discrete ones alone (`intel-xe1-discrete-one-row-decode`,
        // `intel-xe1-discrete-decode-g4-rowsplit` and
        // `intel-xe1-discrete-decode-combine-fast`).
        assert_eq!(t.attn_combine_fast, xe1_anv_discrete, "{id}");
        assert_eq!(t.mmv_m1_decode, xe1_anv_discrete, "{id}");
        assert_eq!(t.attn_decode_g4_rowsplit, xe1_anv_discrete, "{id}");
        assert_eq!(t.attn_mrows_mode, super::AttnMrowsMode::Auto, "{id}");
        assert_eq!(
            t.attn_mrows_gqa_heads,
            if rdna3_radv { 4 } else { 1 },
            "{id}"
        );
        assert_eq!(
            t.attn_mrows_subgroup,
            if f.wave64 {
                64
            } else if xe1_anv_igpu || xe1_anv_discrete {
                16
            } else {
                32
            },
            "{id}"
        );
        assert_eq!(t.mla_sg_width, if f.wave64 { 64 } else { 32 }, "{id}");
        assert_eq!(
            (t.attn_mrows_min_rows, t.attn_mrows_min_kv),
            if xe1_anv_igpu || xe1_anv_discrete {
                (2, 2048)
            } else if rdna2_amdwin_igpu {
                (4, 2048)
            } else if mx550 {
                (2, 1024)
            } else {
                (12, 8192)
            },
            "{id}"
        );
        // The same cards (`intel-xe1-discrete-attn-flash-cm8`).
        assert_eq!(t.flash_cm8, xe1_anv_discrete, "{id}");
        // the recorder's flash tile pick; the row `radv-rdna4-flash-bm32` forces 32 rows there.
        let rdna4_radv = f.arch == "AmdRdna4" && f.driver.as_deref() == Some("MESA_RADV");
        assert_eq!(t.flash_force_bm32, rdna4_radv, "{id}");
        // `radv-rdna4-flash-sg-rows` (RDNA4 RADV), `radv-rdna3-flash-sg-rows` (discrete RDNA3
        // RADV) and `amd-proprietary-rdna3-flash-sg-rows` (discrete RDNA3 AMD Windows) take
        // attn_flash_sg; `radv-rdna3-flash-gqa-fold` and `amd-proprietary-rdna3-flash-gqa-fold`
        // take GQA-folded flash prefill on discrete RDNA3.
        let rdna3_discrete = f.arch == "AmdRdna3"
            && matches!(f.driver.as_deref(), Some("MESA_RADV" | "AMD_PROPRIETARY"))
            && !f.integrated;
        assert_eq!(t.flash_sg_rows, rdna4_radv || rdna3_discrete, "{id}");
        assert_eq!(t.flash_gqa_fold, rdna3_discrete, "{id}");
        // The family default; `radv-rdna3-flash-row-own` (RADV) and
        // `amd-proprietary-rdna3-flash-row-own` (the AMD Windows driver) take the accumulator-O
        // prefill on the discrete RDNA3 parts they were measured on (bit-identical output).
        assert_eq!(t.flash_row_own, rdna3_discrete, "{id}");
        assert!(t.flash_hd256, "{id}");
        assert_eq!(t.moe_small_m, 8, "{id}");
        // The three default-on per-route int8 switches turn a route off alone; `mmv_decode.enabled`
        // defaults off (opt-in, folded from `kernels.vulkan.mmv_decode`).
        assert!(t.gemm_mmq, "{id}");
        assert!(t.gemm_mmq_fallback, "{id}");
        assert!(t.gemm_warp_enabled, "{id}");
        assert!(t.gemv_f32_mrow, "{id}");
        assert!(t.gemv_f32_v4, "{id}");
        assert!(t.mmv_mrow_enabled, "{id}");
        assert!(t.mmv_mrow_m4, "{id}");
        assert!(t.mmv_mrow_m16, "{id}");
        assert!(t.moe_int8_experts, "{id}");
        assert_eq!(t.moe_coopmat_experts, rdna3_radv, "{id}");
        assert!(!t.moe_coopmat_mxfp4, "{id}");
        // `radv-rdna3-moe-coopmat-legacy` on the same cards.
        assert_eq!(t.moe_coopmat_q5_0_q8_0, rdna3_radv, "{id}");
        assert!(!t.moe_paged_decode_handoff, "{id}");
        assert!(!t.mmv_decode_enabled, "{id}");
        assert_eq!(t.mmv_decode_min_elems, 48 << 20, "{id}");
        assert!(t.attn_split_hd_spec, "{id}");
        assert!(!t.kv_inline_decode, "{id}");
        assert_eq!(t.canvas_chunks, 3, "{id}");
        assert_eq!((t.flash.splits, t.pv.splits), (0, 0));
        assert!(
            t.rmsnorm_wide
                && t.rmsnorm_wide_min_dim == 2048
                && t.rmsnorm_fuse_q8
                && t.rmsnorm_fuse_q8_max_dim == 8192
                && t.rmsnorm_fuse_q8_wide_min_rows == 32
        );
        let expected_max_rows = if id == "rx7900xtx-radv" {
            1
        } else {
            usize::MAX
        };
        assert_eq!(t.rmsnorm_fuse_q8_max_rows, expected_max_rows, "{id}");
    }
}

/// `AttnSplit::count` at the defaults is the pre-table flash and PV split formulas, at every
/// shape in a sweep that crosses each of their thresholds.
#[test]
fn split_policy_matches_the_pre_table_formulas() {
    let t = fixture_tuning("rx7900xtx-amdwin");
    let old_flash = |base_wg: u32, kv_len: usize| -> u32 {
        if base_wg >= 1024 || kv_len < 4096 {
            1u32
        } else {
            (2048 / base_wg.max(1))
                .clamp(2, 8)
                .min((kv_len / 2048).max(1) as u32)
        }
    };
    let old_pv = |pv_base_wg: u32, kv_pad: u32| -> u32 {
        if pv_base_wg >= 1024 || kv_pad < 4096 {
            1u32
        } else {
            (2048 / pv_base_wg.max(1))
                .clamp(2, 8)
                .min(kv_pad / 2048)
                .max(1)
        }
    };
    for base in [0u32, 1, 2, 7, 64, 255, 256, 257, 511, 1023, 1024, 4096] {
        for kv in [
            0u32,
            1,
            2047,
            2048,
            4095,
            4096,
            4097,
            6144,
            8192,
            16384,
            65536,
            1 << 20,
        ] {
            assert_eq!(
                t.flash.count(base, kv),
                old_flash(base, kv as usize),
                "{base} {kv}"
            );
            assert_eq!(t.pv.count(base, kv), old_pv(base, kv), "{base} {kv}");
        }
    }
    // A fixed count wins over the policy.
    let fixed = super::AttnSplit {
        splits: 3,
        ..t.flash
    };
    assert_eq!(fixed.count(1, 1), 3);
}

/// A norm quantizes in its own dispatch up to `rmsnorm.fuse_q8_max_rows` rows, and up to
/// `rmsnorm.fuse_q8_max_dim` at any row count within that ceiling (or a wider row from
/// `rmsnorm.fuse_q8_wide_min_rows` rows on).
#[test]
fn a_wide_row_fuses_q8_only_from_the_row_limit() {
    let t = crate::tuning::Tuning {
        rmsnorm_fuse_q8_max_dim: 1024,
        rmsnorm_fuse_q8_max_rows: usize::MAX,
        rmsnorm_fuse_q8_wide_min_rows: 32,
        ..Default::default()
    };
    for (rows, dim, fuses) in [
        (1, 1024, true),
        (1, 1056, false),
        (31, 2048, false),
        (32, 2048, true),
        (33, 2048, true),
        (2, 992, true),
        (2, 1024, true),
        (2, 1056, false),
        (32, 1024, true),
    ] {
        assert_eq!(
            t.rmsnorm_q8_width_fuses(rows, dim),
            fuses,
            "rows {rows} dim {dim}"
        );
    }

    let capped = crate::tuning::Tuning {
        rmsnorm_fuse_q8_max_dim: 8192,
        rmsnorm_fuse_q8_max_rows: 1,
        rmsnorm_fuse_q8_wide_min_rows: 32,
        ..Default::default()
    };
    for (rows, dim, fuses) in [
        (1, 1024, true),
        (1, 4096, true),
        (2, 1024, false),
        (16, 4096, false),
        (32, 4096, false),
    ] {
        assert_eq!(
            capped.rmsnorm_q8_width_fuses(rows, dim),
            fuses,
            "capped rows {rows} dim {dim}"
        );
    }
}
