use super::*;

fn set(facts: &DeviceFacts, kv: &str) -> Result<Resolved, String> {
    resolve_with(facts, &env_cfg(&[("INFR_TUNE", kv)]), &[], None)
}

/// Left alone, `gemv_sg.width` is what `device.sg_pref` resolved to (a user's `sg_pref`
/// included), except on the wave64 path, where the kernel takes the whole wave.
#[test]
fn the_width_follows_sg_pref_and_takes_the_wave_on_wave64() {
    for (id, _) in fixtures() {
        let facts = fixture(&id);
        let t = resolve_fixture(&id, &Config::default()).tuning;
        let want = if facts.wave64 { 64 } else { t.sg_pref };
        assert_eq!(t.gemv_sg_width, want, "{id}");
    }
    assert!(
        fixtures().iter().any(|(id, _)| fixture(id).wave64),
        "no wave64 fixture"
    );
    let arc = fixture("intel-arc-a770-anv");
    for width in [16, 32] {
        let t = set(&arc, &format!("device.sg_pref={width}"))
            .unwrap()
            .tuning;
        assert_eq!(t.gemv_sg_width, width);
    }
    // The report names where a followed width came from.
    let r = set(&arc, "device.sg_pref=32").unwrap();
    let (v, src) = value_of(&r, "gemv_sg.width");
    assert_eq!(v, "32");
    assert!(
        src.starts_with("follows device.sg_pref: ") && src.contains("INFR_TUNE"),
        "{src}"
    );
    let plain = resolve_with(&arc, &Config::default(), &[], None).unwrap();
    assert_eq!(value_of(&plain, "gemv_sg.width").1, "default");
    let t = set(&arc, "gemv_sg.width=8").unwrap().tuning;
    assert_eq!((t.gemv_sg_width, t.sg_pref), (8, 16));
}

/// Left alone, `gemv.reg_single_max_in_f` is what one subgroup covers at the width
/// `device.sg_pref` resolved to; a value somebody set, `0` and `max` included, stays.
#[test]
fn the_one_subgroup_row_width_follows_sg_pref_until_it_is_set() {
    let forced_wave64 = DeviceFacts {
        wave64: true,
        subgroup_min: 64,
        subgroup_max: 64,
        ..fixture("rx9060xt-radv")
    };
    for (facts, sg_pref, want) in [
        (fixture("rx9060xt-radv"), "", 1024),
        (fixture("rx9060xt-radv"), "device.sg_pref=64", 2048),
        (fixture("intel-arc-a770-anv"), "", 512),
        (fixture("intel-arc-a770-anv"), "device.sg_pref=8", 256),
        (fixture("intel-arc-a770-anv"), "device.sg_pref=32", 1024),
        (fixture("rx580-gcn-radv"), "", 2048),
        (forced_wave64, "", 2048),
    ] {
        let r = set(&facts, sg_pref).unwrap();
        assert_eq!(
            r.tuning.gemv_reg_single_max_in_f, want,
            "{} {sg_pref}",
            facts.name
        );
        let src = value_of(&r, "gemv.reg_single_max_in_f").1;
        if sg_pref.is_empty() {
            assert_eq!(src, "default", "{}", facts.name);
        } else {
            assert!(src.starts_with("follows device.sg_pref: "), "{src}");
        }
        for (written, kept) in [("0", 0), ("768", 768), ("max", usize::MAX)] {
            let kv = [sg_pref, &format!("gemv.reg_single_max_in_f={written}")].join(",");
            let t = set(&facts, kv.trim_start_matches(',')).unwrap().tuning;
            assert_eq!(t.gemv_reg_single_max_in_f, kept, "{} {kv}", facts.name);
        }
    }
}

/// A user's width the device cannot pin is refused, naming the key: there is no falling back to
/// another width.
#[test]
fn a_users_unpinnable_width_is_refused() {
    for (id, width, ok) in [
        ("rx7900xtx-amdwin", 16, false),
        ("rx7900xtx-amdwin", 64, true),
        ("intel-arc-a770-anv", 64, false),
        ("intel-arc-a770-anv", 8, true),
        ("rx580-gcn-radv", 16, false),
        ("rx580-gcn-radv", 32, false),
        ("rx580-gcn-radv", 64, true),
    ] {
        match set(&fixture(id), &format!("gemv_sg.width={width}")) {
            Ok(r) => {
                assert!(ok, "{id}: {width} was accepted");
                assert_eq!(r.tuning.gemv_sg_width, width, "{id}");
            }
            Err(e) => {
                assert!(!ok, "{id}: {width} was refused: {e}");
                assert!(e.contains("gemv_sg.width") && e.contains("lanes"), "{e}");
            }
        }
    }
    let e = set(&fixture("rx7900xtx-amdwin"), "gemv_sg.width=24").unwrap_err();
    assert!(
        e.contains("gemv_sg.width") && e.contains("4|8|16|32|64"),
        "{e}"
    );
}

/// A built-in row's width the device cannot pin is dropped and the default stands.
#[test]
fn a_rows_unpinnable_width_is_dropped() {
    let row = rows(
        r#"
[[row]]
id = "narrow"
match = { vendor = "amd", arch = "AmdRdna3" }
params = { "gemv_sg.width" = 16 }
"#,
    );
    let r = resolve_with(&fixture("rx7900xtx-amdwin"), &Config::default(), &row, None).unwrap();
    assert_eq!(
        value_of(&r, "gemv_sg.width"),
        ("32".into(), "default".into())
    );
    assert!(r.report.rows[0].params.is_empty());
}

/// Hardware-matched subgroup-width defaults across GCN wave64-only, RDNA, NVIDIA, Intel Xe1, and
/// narrow-only (16, 8, 4) synthetic device fixtures.
#[test]
fn per_family_width_defaults_match_hardware_class() {
    // GCN wave64-only: native 64 across sg_pref, gemv_sg.width, and attn_mrows.subgroup.
    let gcn = resolve_fixture("rx580-gcn-radv", &Config::default()).tuning;
    assert_eq!(
        (gcn.sg_pref, gcn.gemv_sg_width, gcn.attn_mrows_subgroup),
        (64, 64, 64)
    );

    // RDNA & NVIDIA: 32 across all three.
    for id in [
        "rx7900xtx-radv",
        "rx7900xtx-amdwin",
        "rx9060xt-radv",
        "raphael-igpu-radv",
        "mx550-nvidia",
        "nvidia-rtx2080ti",
    ] {
        let t = resolve_fixture(id, &Config::default()).tuning;
        assert_eq!(
            (t.sg_pref, t.gemv_sg_width, t.attn_mrows_subgroup),
            (32, 32, 32),
            "{id}"
        );
    }

    // Intel Xe1: 16 for sg_pref, gemv_sg.width, and attn_mrows.subgroup on both iGPU and discrete ANV (table rows).
    let igpu = resolve_fixture("intel-rplu-igpu-anv", &Config::default()).tuning;
    assert_eq!(
        (igpu.sg_pref, igpu.gemv_sg_width, igpu.attn_mrows_subgroup),
        (16, 16, 16)
    );
    let arc = resolve_fixture("intel-arc-a750-anv", &Config::default()).tuning;
    assert_eq!(
        (arc.sg_pref, arc.gemv_sg_width, arc.attn_mrows_subgroup),
        (16, 16, 16)
    );

    // Narrow-only synthetic fixtures ([8, 16], [8, 8], [4, 4]): resolve to their largest width.
    for (lo, hi, want) in [(8, 16, 16), (16, 16, 16), (4, 8, 8), (8, 8, 8), (4, 4, 4)] {
        let mut narrow = fixture("unknown");
        narrow.subgroup_min = lo;
        narrow.subgroup_max = hi;
        let t = resolve_with(&narrow, &Config::default(), table::builtin(), None)
            .unwrap()
            .tuning;
        assert_eq!(
            (t.sg_pref, t.gemv_sg_width, t.attn_mrows_subgroup),
            (want, want, want),
            "narrow [{lo}, {hi}]"
        );
        // Asking for 32 on a narrow-only device falls back to `want` for sg_pref and attn_mrows.
        let r = set(&narrow, "device.sg_pref=32,attn_mrows.subgroup=32").unwrap();
        assert_eq!(
            (r.tuning.sg_pref, r.tuning.attn_mrows_subgroup),
            (want, want),
            "narrow [{lo}, {hi}] fallback from 32"
        );
    }
}

/// `mla.sg_width` defaults to native 64 on wave64-only GCN, `subgroup_max` on narrow-only
/// devices, and 32 elsewhere (never following `device.sg_pref` to 16 on Intel Xe1); user
/// overrides in the device's subgroup range are accepted and unpinnable widths are refused.
#[test]
fn mla_sg_width_defaults_to_native_width_and_validates_device_range() {
    for (id, _) in fixtures() {
        let f = fixture(&id);
        let r = resolve_fixture(&id, &Config::default());
        let want = if f.wave64 { 64 } else { 32 };
        assert_eq!(r.tuning.mla_sg_width, want, "{id}");
        assert_eq!(
            value_of(&r, "mla.sg_width"),
            (want.to_string(), "default".into()),
            "{id}"
        );
    }
    // Changing `device.sg_pref` leaves `mla.sg_width` at its own default (does not follow).
    let arc = fixture("intel-arc-a770-anv");
    let r = set(&arc, "device.sg_pref=16").unwrap();
    assert_eq!(r.tuning.mla_sg_width, 32);
    assert_eq!(value_of(&r, "mla.sg_width").1, "default");

    for (id, width, ok) in [
        ("rx7900xtx-amdwin", 32, true),
        ("rx7900xtx-amdwin", 64, true),
        ("rx7900xtx-amdwin", 16, false),
        ("intel-arc-a770-anv", 8, true),
        ("intel-arc-a770-anv", 16, true),
        ("intel-arc-a770-anv", 32, true),
        ("intel-arc-a770-anv", 4, false),
        ("intel-arc-a770-anv", 64, false),
        ("mx550-nvidia", 32, true),
        ("mx550-nvidia", 16, false),
        ("rx580-gcn-radv", 64, true),
        ("rx580-gcn-radv", 32, false),
        ("rx580-gcn-radv", 16, false),
    ] {
        match set(&fixture(id), &format!("mla.sg_width={width}")) {
            Ok(r) => {
                assert!(ok, "{id}: mla.sg_width={width} was accepted");
                assert_eq!(r.tuning.mla_sg_width, width, "{id}");
            }
            Err(e) => {
                assert!(!ok, "{id}: mla.sg_width={width} was refused: {e}");
                assert!(e.contains("mla.sg_width") && e.contains("lanes"), "{e}");
            }
        }
    }
    let e = set(&fixture("rx7900xtx-amdwin"), "mla.sg_width=24").unwrap_err();
    assert!(
        e.contains("mla.sg_width") && e.contains("4|8|16|32|64"),
        "{e}"
    );

    for (lo, hi, want) in [(8, 16, 16), (4, 8, 8), (4, 4, 4)] {
        let mut narrow = fixture("unknown");
        narrow.subgroup_min = lo;
        narrow.subgroup_max = hi;
        let t = resolve_with(&narrow, &Config::default(), table::builtin(), None)
            .unwrap()
            .tuning;
        assert_eq!(t.mla_sg_width, want, "narrow [{lo}, {hi}]");
    }
}
