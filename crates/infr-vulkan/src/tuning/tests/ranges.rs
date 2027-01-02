use super::*;

/// Every bounded parameter refuses the first value past its bound, naming the key: the bounds
/// are what the code after it can hold (the 8-split partials scratch, the watchdog-safe MoE
/// small-batch ceiling, divisors that must not be 0, the builds that exist).
#[test]
fn values_past_each_bound_are_refused() {
    let facts = fixture("rx7900xtx-amdwin");
    let cases: &[(&str, &str, &str)] = &[
        ("attn_flash.splits", "9", "0..=8"),
        ("attn_pv.splits", "9", "0..=8"),
        ("attn_flash.max_splits", "9", "2..=8"),
        ("attn_pv.max_splits", "9", "2..=8"),
        ("attn_pv.max_splits", "64", "2..=8"),
        ("attn_flash.max_splits", "1", "2..=8"),
        ("attn_pv.max_splits", "1", "2..=8"),
        ("attn_flash.kv_per_split", "0", "1..="),
        ("attn_pv.kv_per_split", "0", "1..="),
        ("attn_canvas.chunks", "0", "1..="),
        ("moe.small_m", "65", "0..=64"),
        ("memory.wddm_budget_pct", "0", "1..=100"),
        ("memory.wddm_budget_pct", "101", "1..=100"),
        ("memory.guard_headroom_mib", "4097", "0..=4096"),
        ("memory.post_kv_reserve_mib", "4097", "0..=4096"),
        ("memory.weight_overhead_bp", "10001", "0..=10000"),
        ("memory.block_min_mib", "0", "1..=4096"),
        ("memory.block_max_mib", "4097", "1..=4096"),
        ("memory.retain_mib", "65537", "0..=65536"),
        ("device.sg_pref", "24", "4|8|16|32|64"),
        ("mmv_mw.decode_int8", "2", "true or false"),
        ("mmv_mw.decode_int8@q4_k", "maybe", "true or false"),
        ("gemv.variant", "bogus", "reg|sg|dbuf|wg128|none"),
        ("gemv.variant", "REG", "reg|sg|dbuf|wg128|none"),
    ];
    for (key, bad, range) in cases {
        let e = resolve_with(
            &facts,
            &env_cfg(&[("INFR_TUNE", &format!("{key}={bad}"))]),
            &[],
            None,
        )
        .err()
        .unwrap_or_else(|| panic!("`{key}={bad}` was accepted"));
        assert!(e.contains(key) && e.contains(range), "{key}={bad}: {e}");
    }
    // The values at each bound are accepted.
    for ok in [
        "attn_flash.splits=8",
        "attn_pv.splits=8",
        "attn_pv.max_splits=8",
        "moe.small_m=64",
        "memory.wddm_budget_pct=1",
        "memory.wddm_budget_pct=100",
        "memory.guard_headroom_mib=0",
        "memory.guard_headroom_mib=4096",
        "memory.post_kv_reserve_mib=0",
        "memory.post_kv_reserve_mib=4096",
        "memory.block_min_mib=1",
        "memory.block_max_mib=4096",
        "memory.retain_mib=0",
        "memory.retain_mib=65536",
        "mmv_mw.decode_int8@iq4_nl=off",
        "gemv.variant=none",
        "gemv.variant=wg128",
    ] {
        resolve_with(&facts, &env_cfg(&[("INFR_TUNE", ok)]), &[], None)
            .unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    // The split bounds ARE the scratch the adapter sizes.
    for key in ["attn_flash.splits", "attn_pv.splits"] {
        assert_eq!(
            families::find(key).unwrap().ty.describe(),
            format!("0..={}", super::ATTN_PREFILL_MAX_SPLITS)
        );
    }
}

/// With every parameter at its most aggressive in-range value, the split policy still never
/// asks for more partials than the scratch holds (the review's `max_splits=64,target_wg=100000`
/// is now refused, and the largest accepted set stays inside).
#[test]
fn split_policy_stays_inside_the_scratch_at_the_extremes() {
    let cfg = env_cfg(&[(
        "INFR_TUNE",
        "attn_pv.max_splits=8,attn_pv.target_wg=4294967295,attn_pv.min_kv=0,attn_pv.kv_per_split=1,\
         attn_pv.full_wg=4294967295,attn_flash.max_splits=8,attn_flash.target_wg=4294967295",
    )]);
    let t = resolve_with(&fixture("unknown"), &cfg, &[], None)
        .unwrap()
        .tuning;
    for base in [0u32, 1, 2, 100, 1 << 20] {
        for kv in [0u32, 1, 4096, 1 << 30] {
            assert!(t.pv.count(base, kv) <= super::ATTN_PREFILL_MAX_SPLITS);
            assert!(t.flash.count(base, kv) <= super::ATTN_PREFILL_MAX_SPLITS);
        }
    }
    let e = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[(
            "INFR_TUNE",
            "attn_pv.max_splits=64,attn_pv.target_wg=100000",
        )]),
        &[],
        None,
    )
    .unwrap_err();
    assert!(e.contains("attn_pv.max_splits"), "{e}");
}

/// The dispatch-side guard: a split count past the scratch panics instead of writing past it.
#[test]
#[should_panic(expected = "outside 1..=8")]
fn a_split_count_past_the_scratch_panics() {
    let t = fixture_tuning("unknown");
    super::AttnSplit {
        splits: super::ATTN_PREFILL_MAX_SPLITS + 1,
        ..t.flash
    }
    .count(1, 1);
}

/// The subgroup width the report (and its hash) carries is the one IN USE:
/// `INFR_TUNE=device.sg_pref=16` on a device that cannot pin 16 resolves to 32, and says why; where
/// 16 is pinnable it stays 16.
#[test]
fn an_unpinnable_sg_pref_reports_the_width_in_use() {
    let r = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[("INFR_TUNE", "device.sg_pref=16")]),
        &[],
        None,
    )
    .unwrap();
    let (v, src) = value_of(&r, "device.sg_pref");
    assert_eq!(v, "32");
    assert!(
        src.contains("INFR_TUNE") && src.contains("cannot pin 16"),
        "{src}"
    );
    assert_eq!(r.tuning.sg_pref, 32);
    let plain = resolve_with(&fixture("unknown"), &Config::default(), &[], None).unwrap();
    assert_eq!(
        r.report.hash(),
        plain.report.hash(),
        "the hash is of the width in use"
    );
    let r = resolve_with(
        &fixture("intel-arc-a770-anv"),
        &env_cfg(&[("INFR_TUNE", "device.sg_pref=16")]),
        &[],
        None,
    )
    .unwrap();
    assert_eq!(value_of(&r, "device.sg_pref").0, "16");
}

/// `attn_mrows.subgroup` 16 is the width in use only where the device can pin 16: the Intel parts
/// do, the NVIDIA MX550 (fixed 32), the wave64-only RX 580 (range [64, 64]) and a device with no
/// known range do not, and take 32 whatever the setting, with the reason in the source. A device
/// that claims a pinnable range but runs the wave64 path takes 32 too, since that path pins 64 for
/// every pipeline. With no rows every device resolves 32; with the built-in table Intel Xe1
/// under Mesa ANV (integrated and discrete) takes 16 from `intel-xe-lp-anv-integrated-mrows-sg16`
/// and `intel-xe1-discrete-attn-mrows` (overridable to 32), and every other fixture stays at 32.
#[test]
fn attn_mrows_subgroup_16_falls_back_where_it_cannot_be_pinned() {
    let ask = |facts: &DeviceFacts| {
        resolve_with(
            facts,
            &env_cfg(&[("INFR_TUNE", "attn_mrows.subgroup=16")]),
            &[],
            None,
        )
        .unwrap()
    };
    for (id, want) in [
        ("intel-rplu-igpu-anv", 16),
        ("intel-arc-a770-anv", 16),
        ("mx550-nvidia", 32),
        ("rx580-gcn-radv", 64),
        ("unknown", 32),
    ] {
        let r = ask(&fixture(id));
        assert_eq!(r.tuning.attn_mrows_subgroup, want, "{id}");
        let (v, src) = value_of(&r, "attn_mrows.subgroup");
        assert_eq!(v, want.to_string(), "{id}");
        assert_eq!(src.contains("cannot pin 16"), want != 16, "{id}: {src}");
        let plain = resolve_with(&fixture(id), &Config::default(), &[], None).unwrap();
        let plain_want = if fixture(id).wave64 { 64 } else { 32 };
        assert_eq!(plain.tuning.attn_mrows_subgroup, plain_want, "{id}");
        let builtin = resolve_fixture(id, &Config::default());
        let builtin_want = if fixture(id).wave64 {
            64
        } else if matches!(id, "intel-rplu-igpu-anv" | "intel-arc-a770-anv") {
            16
        } else {
            32
        };
        assert_eq!(builtin.tuning.attn_mrows_subgroup, builtin_want, "{id}");
        let (bv, bsrc) = value_of(&builtin, "attn_mrows.subgroup");
        assert_eq!(bv, builtin_want.to_string(), "{id}");
        if id == "intel-rplu-igpu-anv" {
            assert_eq!(bsrc, "row intel-xe-lp-anv-integrated-mrows-sg16", "{id}");
        } else if id == "intel-arc-a770-anv" {
            assert_eq!(bsrc, "row intel-xe1-discrete-attn-mrows", "{id}");
        }
    }
    let back_to_32 = resolve_fixture(
        "intel-rplu-igpu-anv",
        &env_cfg(&[("INFR_TUNE", "attn_mrows.subgroup=32")]),
    );
    assert_eq!(back_to_32.tuning.attn_mrows_subgroup, 32);
    let mut no_range = fixture("intel-rplu-igpu-anv");
    no_range.subgroup_min = 0;
    no_range.subgroup_max = 0;
    let r = resolve_with(&no_range, &Config::default(), table::builtin(), None).unwrap();
    assert_eq!(r.tuning.attn_mrows_subgroup, 32, "no subgroup range (row)");
    let (v, src) = value_of(&r, "attn_mrows.subgroup");
    assert_eq!(v, "32", "no subgroup range (row)");
    assert!(
        src.contains("[0, 0] cannot pin 16"),
        "no subgroup range (row): {src}"
    );
    let r = ask(&no_range);
    assert_eq!(r.tuning.attn_mrows_subgroup, 32, "no subgroup range");
    let (v, src) = value_of(&r, "attn_mrows.subgroup");
    assert_eq!(v, "32", "no subgroup range");
    assert!(
        src.contains("[0, 0] cannot pin 16"),
        "no subgroup range: {src}"
    );
    let mut wave64 = fixture("intel-rplu-igpu-anv");
    wave64.wave64 = true;
    let r = ask(&wave64);
    assert_eq!(r.tuning.attn_mrows_subgroup, 64, "wave64");
    let (v, src) = value_of(&r, "attn_mrows.subgroup");
    assert_eq!(v, "64", "wave64");
    assert!(
        src.contains("native wave64") && src.contains("cannot pin 16"),
        "wave64: {src}"
    );
}

/// `attn_decode.g4_rowsplit` requires 4 pinned 32-lane subgroups in 128 invocations, so a device
/// that cannot pin 32 (range excluding 32, no subgroup range, or the wave64 path which pins 64
/// for every pipeline) resolves `g4_rowsplit = true` back to `false` with the reason.
#[test]
fn attn_decode_g4_rowsplit_falls_back_where_32_cannot_be_pinned() {
    let ask = |facts: &DeviceFacts| {
        resolve_with(
            facts,
            &env_cfg(&[("INFR_TUNE", "attn_decode.g4_rowsplit=true")]),
            &[],
            None,
        )
        .unwrap()
    };
    for (id, want) in [
        ("intel-arc-a750-anv", true),
        ("intel-arc-a770-anv", true),
        ("intel-rplu-igpu-anv", true),
        ("rx7900xtx-radv", true),
        ("rx9060xt-radv", true),
        ("raphael-igpu-radv", true),
        ("mx550-nvidia", true),
        ("nvidia-rtx2080ti", true),
        ("unknown", true),
        ("rx580-gcn-radv", false),
    ] {
        let r = ask(&fixture(id));
        assert_eq!(r.tuning.attn_decode_g4_rowsplit, want, "{id}");
        let (v, src) = value_of(&r, "attn_decode.g4_rowsplit");
        assert_eq!(v, want.to_string(), "{id}");
        assert_eq!(src.contains("cannot pin 32"), !want, "{id}: {src}");
    }
    let mut no_range = fixture("intel-arc-a770-anv");
    no_range.subgroup_min = 0;
    no_range.subgroup_max = 0;
    let r = ask(&no_range);
    assert!(!r.tuning.attn_decode_g4_rowsplit, "no subgroup range");
    let (v, src) = value_of(&r, "attn_decode.g4_rowsplit");
    assert_eq!(v, "false");
    assert!(src.contains("[0, 0] cannot pin 32"), "no range: {src}");

    let mut narrow = fixture("intel-arc-a770-anv");
    narrow.subgroup_min = 8;
    narrow.subgroup_max = 16;
    let r = ask(&narrow);
    assert!(!r.tuning.attn_decode_g4_rowsplit, "max subgroup 16");
    let (v, src) = value_of(&r, "attn_decode.g4_rowsplit");
    assert_eq!(v, "false");
    assert!(src.contains("[8, 16] cannot pin 32"), "narrow: {src}");

    let mut wave64 = fixture("intel-arc-a770-anv");
    wave64.wave64 = true;
    let r = ask(&wave64);
    assert!(!r.tuning.attn_decode_g4_rowsplit, "wave64");
    let (v, src) = value_of(&r, "attn_decode.g4_rowsplit");
    assert_eq!(v, "false");
    assert!(
        src.contains("native wave64") && src.contains("cannot pin 32"),
        "wave64: {src}"
    );
}
