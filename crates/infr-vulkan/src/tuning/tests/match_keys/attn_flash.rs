use super::*;

/// `attn_flash.min_rows` (default 8, lowered to 4 on discrete AMD RDNA3 under Mesa RADV),
/// `attn_flash.min_head_rows` (default 64, lowered to 16 on discrete AMD RDNA3 under Mesa RADV) and
/// `attn_flash.min_kv_deep` (default 8192, lowered to 1024 on integrated Intel Xe1 under Mesa ANV
/// and integrated AMD RDNA2 under `AMD_PROPRIETARY`) resolve per fixture, restore generic defaults
/// under `rows = false`, and honor overrides from `INFR_TUNE`, `[kernels.vulkan.tune]`, and
/// `--set` (including `0` and `max`). So does `attn_nc_fa.min_head_rows` (default 24, lowered to
/// 16 on integrated Intel Xe1 under Mesa ANV and raised to 28 on the NVIDIA MX550).
#[test]
fn attn_flash_depth_and_head_thresholds_default_and_override() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    const RAPHAEL_WIN: &str = "raphael-igpu-amdwin";
    const XTX_RADV: &str = "rx7900xtx-radv";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_min_rows, want_head_rows, want_flash_src) = match id.as_str() {
            XTX_RADV => (4, 16, "row radv-rdna3-flash-few-rows"),
            _ => (8, 64, "default"),
        };
        let (want_kv_deep, want_kv_src) = match id.as_str() {
            IGPU => (1024, "row intel-xe-lp-anv-integrated-attn-depth-short"),
            RAPHAEL_WIN => (
                1024,
                "row amd-proprietary-rdna2-integrated-attn-depth-short",
            ),
            _ => (8192, "default"),
        };
        assert_eq!(
            (
                r.tuning.flash_min_rows,
                r.tuning.flash_min_head_rows,
                r.tuning.flash_min_kv_deep,
                r.tuning.attn_nc_fa_gqa_heads,
            ),
            (want_min_rows, want_head_rows, want_kv_deep, 2),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_flash.min_rows"),
            (want_min_rows.to_string(), want_flash_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_flash.min_head_rows"),
            (want_head_rows.to_string(), want_flash_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_flash.min_kv_deep"),
            (want_kv_deep.to_string(), want_kv_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_nc_fa.gqa_heads"),
            ("2".into(), "default".into()),
            "{id}"
        );
        let want_nc_fa_head_rows = match id.as_str() {
            IGPU => ("16", "row intel-xe-lp-anv-integrated-nc-fa-head-rows"),
            MX550 => ("28", "device row nvidia-mx550-nc-fa-head-rows"),
            _ => ("24", "default"),
        };
        assert_eq!(
            value_of(&r, "attn_nc_fa.min_head_rows"),
            (want_nc_fa_head_rows.0.into(), want_nc_fa_head_rows.1.into()),
            "{id}"
        );
    }

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in [IGPU, MX550, RAPHAEL_WIN, XTX_RADV] {
        let t = resolve_fixture(id, &no_rows).tuning;
        assert_eq!(
            (
                t.flash_min_rows,
                t.flash_min_head_rows,
                t.flash_min_kv_deep,
                t.attn_nc_fa_gqa_heads
            ),
            (8, 64, 8192, 2),
            "{id} rows=false"
        );
        assert_eq!(t.attn_nc_fa_min_head_rows, 24, "{id} rows=false");
    }

    let env = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[(
            "INFR_TUNE",
            "attn_flash.min_rows=0,attn_flash.min_head_rows=0,attn_flash.min_kv_deep=max",
        )]),
    );
    assert_eq!(
        (
            env.tuning.flash_min_rows,
            env.tuning.flash_min_head_rows,
            env.tuning.flash_min_kv_deep
        ),
        (0, 0, usize::MAX)
    );
    assert_eq!(value_of(&env, "attn_flash.min_rows").0, "0");
    assert_eq!(value_of(&env, "attn_flash.min_head_rows").0, "0");
    assert_eq!(value_of(&env, "attn_flash.min_kv_deep").0, "max");

    let max = resolve_fixture(
        XTX_RADV,
        &env_cfg(&[("INFR_TUNE", "attn_flash.min_rows=max")]),
    );
    assert_eq!(max.tuning.flash_min_rows, usize::MAX);
    assert_eq!(value_of(&max, "attn_flash.min_rows").0, "max");

    let file = resolve_fixture(
        IGPU,
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"attn_flash.min_rows\" = 32\n\
             \"attn_flash.min_head_rows\" = 32\n\
             \"attn_flash.min_kv_deep\" = 4096\n\
             \"attn_nc_fa.min_head_rows\" = 8\n",
        )]),
    );
    assert_eq!(
        (
            file.tuning.flash_min_rows,
            file.tuning.flash_min_head_rows,
            file.tuning.flash_min_kv_deep,
            file.tuning.attn_nc_fa_min_head_rows
        ),
        (32, 32, 4096, 8)
    );

    let cli = resolve_fixture(
        MX550,
        &Config::load_from_layers(&[cli_layer(&[
            "kernels.vulkan.tune.attn_flash.min_rows=16",
            "kernels.vulkan.tune.attn_flash.min_head_rows=16",
            "kernels.vulkan.tune.attn_flash.min_kv_deep=2048",
            "kernels.vulkan.tune.attn_nc_fa.min_head_rows=64",
        ])]),
    );
    assert_eq!(
        (
            cli.tuning.flash_min_rows,
            cli.tuning.flash_min_head_rows,
            cli.tuning.flash_min_kv_deep,
            cli.tuning.attn_nc_fa_min_head_rows
        ),
        (16, 16, 2048, 64)
    );
}

/// `attn_nc_fa.enabled` defaults to `true` on every fixture device (including with `rows = false`)
/// and honors overrides from `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set`.
#[test]
fn attn_nc_fa_enabled_defaults_true_and_takes_overrides() {
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert!(r.tuning.attn_nc_fa_enabled, "{id}");
        assert_eq!(
            value_of(&r, "attn_nc_fa.enabled"),
            ("true".into(), "default".into()),
            "{id}"
        );
    }

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for (id, _) in fixtures() {
        assert!(
            resolve_fixture(&id, &no_rows).tuning.attn_nc_fa_enabled,
            "{id}"
        );
    }

    let env = resolve_fixture(
        "intel-rplu-igpu-anv",
        &env_cfg(&[("INFR_TUNE", "attn_nc_fa.enabled=false")]),
    );
    assert!(!env.tuning.attn_nc_fa_enabled);
    assert_eq!(value_of(&env, "attn_nc_fa.enabled").0, "false");

    let file = resolve_fixture(
        "mx550-nvidia",
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"attn_nc_fa.enabled\" = false\n",
        )]),
    );
    assert!(!file.tuning.attn_nc_fa_enabled);

    let cli = resolve_fixture(
        "rx7900xtx-radv",
        &Config::load_from_layers(&[cli_layer(&["kernels.vulkan.tune.attn_nc_fa.enabled=false"])]),
    );
    assert!(!cli.tuning.attn_nc_fa_enabled);
}
