use super::*;

/// A row's driver must be a Vulkan driver id name (a typo would silently match nothing); the
/// vendor and arch were already checked.
#[test]
fn row_match_values_are_checked() {
    let bad = |m: &str| {
        table::parse(&format!("[[row]]\nid = \"x\"\nmatch = {{ {m} }}\n"), "t").unwrap_err()
    };
    assert!(bad("vendor = \"amd\", driver = \"AMD_PROPIETARY\"").contains("driver id name"));
    assert!(bad("vendor = \"amd\", arch = \"Rdna3\"").contains("architecture"));
    assert!(bad("vendor = \"ati\"").contains("vendor"));
    for ok in [
        "AMD_PROPRIETARY",
        "MESA_RADV",
        "NVIDIA_PROPRIETARY",
        "unreported",
    ] {
        table::parse(
            &format!("[[row]]\nid = \"x\"\nmatch = {{ vendor = \"amd\", driver = \"{ok}\" }}\n"),
            "t",
        )
        .unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
}

/// The structural tie check over the rows themselves: no two built-in rows that one device could
/// both match, at the same level and specificity, set a parameter differently — whether or not
/// any fixture is that device.
#[test]
fn no_structural_ties_in_the_table() {
    let c = table::conflicts(table::builtin());
    assert!(c.is_empty(), "{c:#?}");
}

/// The structural check catches a tie no fixture exercises, and leaves rows that cannot meet.
#[test]
fn the_structural_tie_check_can_fail() {
    let rows = |a: &str, b: &str| {
        table::parse(
            &format!(
                "[[row]]\nid = \"a\"\nmatch = {{ {a} }}\nparams = {{ \"gemv_sg.rows\" = 4 }}\n\
                 [[row]]\nid = \"b\"\nmatch = {{ {b} }}\nparams = {{ \"gemv_sg.rows\" = 8 }}\n"
            ),
            "t",
        )
        .unwrap()
    };
    // No fixture is an integrated AMD on RADV with 40+ CUs, but one device could be both.
    assert_eq!(
        table::conflicts(&rows(
            "vendor = \"amd\", driver = \"MESA_RADV\"",
            "vendor = \"amd\", cu_min = 40"
        ))
        .len(),
        1
    );
    // Different drivers can never meet; different specificity is ordered, not tied.
    assert!(
        table::conflicts(&rows(
            "vendor = \"amd\", driver = \"MESA_RADV\"",
            "vendor = \"amd\", driver = \"AMD_PROPRIETARY\""
        ))
        .is_empty()
    );
    assert!(
        table::conflicts(&rows(
            "vendor = \"amd\", driver = \"MESA_RADV\"",
            "vendor = \"amd\", driver = \"MESA_RADV\", integrated = true"
        ))
        .is_empty()
    );
    assert!(
        table::conflicts(&rows(
            "vendor = \"amd\", cu_min = 40",
            "vendor = \"amd\", cu_max = 20"
        ))
        .is_empty()
    );
    // Same-stage device rows with equal specificity conflict; device vs class do not.
    assert_eq!(
        table::conflicts(&rows("name = \"7900\"", "device_id = 0x744c")).len(),
        1
    );
    assert!(table::conflicts(&rows("vendor = \"amd\"", "device_id = 0x744c")).is_empty());
}

/// Inside a user's tuning file, a device row beats a class row regardless of row order or how many
/// match fields the class row names (matching built-in `ClassRow < DeviceRow`), while a user class
/// row still beats a built-in device row.
#[test]
fn user_tuning_file_device_row_beats_class_row_in_either_order() {
    let facts = fixture("rx7900xtx-amdwin");
    let builtin = rows(
        r#"
[[row]]
id = "builtin-dev"
match = { vendor = "amd", device_id = 0x744c }
params = { "gemv_sg.rows" = 8, "moe.small_m" = 16 }
"#,
    );
    let dev_row = r#"
[[row]]
id = "file-dev"
match = { device_id = 0x744c }
params = { "gemv_sg.rows" = 2 }
"#;
    // Class row names MORE match fields than `file-dev` — device stage still wins over class.
    let class_row = r#"
[[row]]
id = "file-class"
match = { vendor = "amd", arch = "AmdRdna3", integrated = false }
params = { "gemv_sg.rows" = 4, "moe.small_m" = 32 }
"#;
    let path = Path::new("user.toml");
    for file_toml in [
        format!("{dev_row}\n{class_row}"),
        format!("{class_row}\n{dev_row}"),
    ] {
        let file = rows(&file_toml);
        assert!(
            table::conflicts(&file).is_empty(),
            "device vs class rows in a user file are ordered, not tied"
        );
        let r = resolve_with(&facts, &Config::default(), &builtin, Some((path, file))).unwrap();
        assert_eq!(
            value_of(&r, "gemv_sg.rows"),
            (
                "2".into(),
                "tuning file user.toml device row file-dev".into()
            )
        );
        // The file's class row still overrides the built-in device row for params `file-dev` omits.
        assert_eq!(
            value_of(&r, "moe.small_m"),
            ("32".into(), "tuning file user.toml row file-class".into())
        );
    }
}

/// `rows = false` is "generic defaults only": on AMD's proprietary driver it also turns off the
/// two rows that driver's GEMM choices come from, and the report says so.
#[test]
fn rows_off_drops_the_driver_rows_and_says_so() {
    let mut cfg = Config::default();
    cfg.kernels.vulkan.tuning.rows = false;
    let r = resolve_fixture("rx7900xtx-amdwin", &cfg);
    assert!(!r.tuning.i8cm_kq_enabled && !r.tuning.split_k_scale_by_cu);
    assert!(r.report.rows_off);
    let text = r.report.show();
    assert!(
        text.contains("rows: off") && text.contains("int8 cooperative-matrix"),
        "{text}"
    );
    assert!(r.report.list(None).contains("INFR_TUNE_ROWS"));
}

/// The kernel-shape parameters resolve to their prior hardcoded defaults on every fixture device,
/// and `INFR_TUNE` overrides round-trip into `Tuning`.
#[test]
fn kernel_shape_params_default_to_the_prior_values_and_take_overrides() {
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(t.gemm_warp_bm32_max_m, 24, "{id}");
        assert_eq!(t.gemm_warp_bm16_max_m, 16, "{id}");
        assert_eq!(t.gemm_warp_wide_min_grid, 128, "{id}");
        assert!(!t.gemm_warp_wide_tile, "{id}");
        assert!(!t.gemm_warp_direct_a, "{id}");
        assert_eq!(t.gemm_dp4a_kq_min_rows, 64, "{id}");
        assert_eq!(t.mmv_mrow_narrow_max_m, 4, "{id}");
        assert_eq!(t.mmv_mrow_max_m, 16, "{id}");
        assert_eq!(t.moe_mmq_bm32_max_avg_rows, 24, "{id}");
        assert_eq!(t.moe_mmq_wide_bn_max_k, 1024, "{id}");
        assert!(t.moe_mmq_wide_bn_small_tile, "{id}");
        assert_eq!(t.split_k_min_k, 1024, "{id}");
        assert_eq!(t.split_k_max_splits, 8, "{id}");
        // Off by default; `radv-rdna3-split-k-depth` sets it on the RX 7900 XTX RADV fixture.
        assert_eq!(
            t.split_k_min_k_per_split,
            if id == "rx7900xtx-radv" { 1152 } else { 0 },
            "{id}"
        );
    }

    let t = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "gemm_warp.bm32_max_m=32,gemm_warp.bm16_max_m=8,gemm_warp.wide_min_grid=64,\
             gemm_warp.wide_tile=true,gemm_warp.direct_a=true,gemm_warp.q5_0_ag=true,\
             gemm.dp4a_kq_min_rows=32,\
             mmv_mrow.narrow_max_m=6,mmv_mrow.max_m=8,moe_mmq.bm32_max_avg_rows=16,\
             moe_mmq.wide_bn_max_k=2048,moe_mmq.wide_bn_small_tile=false,\
             split_k.min_k=2048,split_k.max_splits=16,\
             split_k.min_k_per_split=2048",
        )],
    );
    assert_eq!(t.gemm_warp_bm32_max_m, 32);
    assert_eq!(t.gemm_warp_bm16_max_m, 8);
    assert_eq!(t.gemm_warp_wide_min_grid, 64);
    assert!(t.gemm_warp_wide_tile);
    assert!(t.gemm_warp_direct_a);
    assert!(t.gemm_warp_q5_0_ag);
    assert_eq!(t.gemm_dp4a_kq_min_rows, 32);
    assert_eq!(t.mmv_mrow_narrow_max_m, 6);
    assert_eq!(t.mmv_mrow_max_m, 8);
    assert_eq!(t.moe_mmq_bm32_max_avg_rows, 16);
    assert_eq!(t.moe_mmq_wide_bn_max_k, 2048);
    assert!(!t.moe_mmq_wide_bn_small_tile);
    assert_eq!(t.split_k_min_k, 2048);
    assert_eq!(t.split_k_max_splits, 16);
    assert_eq!(t.split_k_min_k_per_split, 2048);
}

/// The attention / flash / MLA parameters resolve to the behaviour each site had before they were
/// exposed on every fixture device, and `INFR_TUNE` overrides round-trip into `Tuning`.
#[test]
fn attention_params_default_to_todays_values_and_take_overrides() {
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(t.flash_fold_max_splits, 32, "{id}");
        assert_eq!(t.flash_fold_kv_per_split, 256, "{id}");
        assert!(t.flash_warp, "{id}");
        assert!(!t.flash_kv_bda, "{id}");
        assert!(!t.flash_stage, "{id}");
        assert!(!t.flash_dequant, "{id}");
        assert!(t.nonfa_qk_warp, "{id}");
        assert!(t.nonfa_pv_warp, "{id}");
        assert!(t.attn_nc_fa_enabled, "{id}");
        assert!(t.mla_sg_enabled, "{id}");
    }

    let t = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "attn_flash.fold_max_splits=16,attn_flash.fold_kv_per_split=1024,\
             attn_flash.warp=false,attn_flash.kv_bda=true,attn_flash.stage=true,\
             attn_flash.dequant=true,attn_nonfa.qk_warp=false,attn_nonfa.pv_warp=false,\
             attn_nc_fa.enabled=false,mla.sg_enabled=false",
        )],
    );
    assert_eq!(t.flash_fold_max_splits, 16);
    assert_eq!(t.flash_fold_kv_per_split, 1024);
    assert!(!t.flash_warp);
    assert!(t.flash_kv_bda);
    assert!(t.flash_stage);
    assert!(t.flash_dequant);
    assert!(!t.nonfa_qk_warp);
    assert!(!t.nonfa_pv_warp);
    assert!(!t.attn_nc_fa_enabled);
    assert!(!t.mla_sg_enabled);
}

/// The GEMM / GEMV shape parameters resolve to the values their sites hardcoded on every fixture
/// device, and `INFR_TUNE` overrides round-trip into `Tuning`.
#[test]
fn gemm_and_gemv_params_default_to_todays_values_and_take_overrides() {
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(t.gemm_kq_fma_wide_fill_per_cu, 1, "{id}");
        assert_eq!(t.gemm_kq_fma_split_k_per_cu, 8, "{id}");
        assert_eq!(t.gemm_proj_warp_min_m, 768, "{id}");
        assert_eq!(t.gemv_kq_fma_rows, 0, "{id}");
        assert_eq!(t.gemv_kq_fma_min_wg_per_cu, 4, "{id}");
        assert_eq!(t.gemv_id_sg_rows, t.gemv_sg_rows, "{id}");
        assert_eq!(t.gemv_id_sg_min_out, t.gemv_sg_min_out, "{id}");
        assert_eq!(t.gemv_id_sg_max_out, t.gemv_sg_max_out, "{id}");
        assert_eq!(t.gemv_f32_mo_tpo_log2, None, "{id}");
        assert!(!t.mmv_mw_fuse_quant, "{id}");
        assert!(!t.gemm_i8_coopmat_q8, "{id}");
        // RDNA3 under RADV (`radv-rdna3-float-coopmat-off`) and RDNA4 under RADV and the AMD
        // Windows driver (`radv-rdna4-float-coopmat-off`,
        // `amd-proprietary-rdna4-float-coopmat-off`) run the fma GEMM for float weights.
        assert_eq!(
            t.gemm_float_coopmat,
            !matches!(&*id, "rx7900xtx-radv" | "rx9060xt-radv" | "rx9060xt-amdwin"),
            "{id}"
        );
        // No row moves it: the default keeps every device's routing.
        assert!(t.gemm_quant_coopmat, "{id}");
        // Only RDNA4 under RADV runs the fresh-accumulator twins
        // (`radv-rdna4-coopmat-fresh-acc`); the AMD Windows driver on the same card is unmeasured.
        assert_eq!(t.gemm_coopmat_fresh_acc, id == "rx9060xt-radv", "{id}");
        for &(_, dt) in super::MMV_MW_DTYPES {
            assert!(t.mmv_prefill_int8(dt), "{id} {dt:?}");
        }
    }

    let t = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "gemm_kq_fma.wide_fill_per_cu=2,gemm_kq_fma.split_k_per_cu=4,\
             gemm_proj.warp_min_m=512,gemv_kq_fma.rows=8,gemv_kq_fma.min_wg_per_cu=2,\
             gemv_id_sg.rows=4,gemv_id_sg.min_out=1024,gemv_id_sg.max_out=4096,\
             gemv_f32.mo_tpo_log2=5,mmv_mw.fuse_quant=true,gemm.i8_coopmat_q8=true,\
             mmv_mrow.prefill_int8@q6_k=false",
        )],
    );
    assert_eq!(t.gemm_kq_fma_wide_fill_per_cu, 2);
    assert_eq!(t.gemm_kq_fma_split_k_per_cu, 4);
    assert_eq!(t.gemm_proj_warp_min_m, 512);
    assert_eq!(t.gemv_kq_fma_rows, 8);
    assert_eq!(t.gemv_kq_fma_min_wg_per_cu, 2);
    assert_eq!(t.gemv_id_sg_rows, 4);
    assert_eq!(t.gemv_id_sg_min_out, 1024);
    assert_eq!(t.gemv_id_sg_max_out, 4096);
    assert_eq!(t.gemv_f32_mo_tpo_log2, Some(5));
    assert!(t.mmv_mw_fuse_quant);
    assert!(t.gemm_i8_coopmat_q8);
    assert!(
        !fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.float_coopmat=false")])
            .gemm_float_coopmat
    );
    assert!(
        fixture_tuning_env("rx9060xt-radv", &[("INFR_TUNE", "gemm.float_coopmat=true")])
            .gemm_float_coopmat
    );
    assert!(
        fixture_tuning_env(
            "rx7900xtx-radv",
            &[("INFR_TUNE", "gemm.float_coopmat=true")]
        )
        .gemm_float_coopmat
    );
    assert!(
        !fixture_tuning_env(
            "rx9060xt-radv",
            &[("INFR_TUNE", "gemm.quant_coopmat=false")]
        )
        .gemm_quant_coopmat
    );
    assert!(
        !fixture_tuning_env(
            "rx9060xt-radv",
            &[("INFR_TUNE", "gemm.coopmat_fresh_acc=false")]
        )
        .gemm_coopmat_fresh_acc
    );
    assert!(
        fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.coopmat_fresh_acc=true")])
            .gemm_coopmat_fresh_acc
    );
    assert!(!t.mmv_prefill_int8(infr_core::DType::Q6K));
    assert!(t.mmv_prefill_int8(infr_core::DType::Q4K));
}
