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
        ("rx580-gcn-radv", 32, true),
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
        e.contains("gemv_sg.width") && e.contains("8|16|32|64"),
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
