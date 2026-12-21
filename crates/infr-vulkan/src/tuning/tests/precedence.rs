use super::*;

/// The resolver and `TuneMap::value_for` (which `infr tune check` reads the user's tuning with)
/// apply the same entries in the same order: for configs that mix levels, qualified and
/// unqualified keys, and repeated keys within one level, every slot an entry reaches resolves to
/// the value `value_for` reads for it.
#[test]
fn the_resolver_and_value_for_agree() {
    let pin = |cfg: &mut Config, key: &str, value: &str| cfg.kernels.vulkan.tune.pin(key, value);
    let mut mixed = Config::load_from_layers(&[
        file_layer(
            "[kernels.vulkan.tune]
\"mmv_mw.decode_int8@q6_k\" = false
\"mmv_mw.decode_int8\" = false
",
        ),
        env_layer(&[(
            "INFR_TUNE",
            "mmv_mw.decode_int8=true,moe.small_m=4,moe.small_m=16,attn_flash.splits=4",
        )]),
        cli_layer(&["kernels.vulkan.tune.mmv_mw.decode_int8@q4_k=false"]),
    ]);
    pin(&mut mixed, "attn_flash.splits", "2");
    // Within one level a qualified key applies after an unqualified one, wherever it is listed.
    let same_level = env_cfg(&[(
        "INFR_TUNE",
        "mmv_mw.decode_int8@q6_k=false,mmv_mw.decode_int8=true",
    )]);
    // A pin listed before a command-line setting still wins, by its level.
    let mut pin_first = Config::default();
    pin(&mut pin_first, "mmv_mw.decode_int8", "false");
    pin_first.kernels.vulkan.tune.entries.extend(
        cli_layer(&["kernels.vulkan.tune.mmv_mw.decode_int8=true"])
            .kernels
            .vulkan
            .tune
            .unwrap()
            .entries,
    );
    let mut compared = 0;
    for cfg in [&mixed, &same_level, &pin_first] {
        let r = resolve_with(&fixture("unknown"), cfg, &[], None).unwrap();
        for p in &r.report.params {
            if let Some(want) = cfg.kernels.vulkan.tune.value_for(&p.key) {
                assert_eq!(p.value, want, "{}: {:?}", p.key, cfg.kernels.vulkan.tune);
                compared += 1;
            }
        }
    }
    assert!(compared >= 10, "only {compared} slots compared");
    // The cases the configs exist for, read the same way both sides.
    assert_eq!(
        mixed
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q6_k"),
        Some("true")
    );
    assert_eq!(
        mixed
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q4_k"),
        Some("false")
    );
    assert_eq!(
        mixed.kernels.vulkan.tune.value_for("moe.small_m"),
        Some("16")
    );
    assert_eq!(
        mixed.kernels.vulkan.tune.value_for("attn_flash.splits"),
        Some("2")
    );
    assert_eq!(
        same_level
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q6_k"),
        Some("false")
    );
    assert_eq!(
        pin_first
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q4_k"),
        Some("false")
    );
}

/// A code pin (`TuneMap::pin`, as the tolerance gate's float runs write `gemm_i8cm_kq.enabled =
/// false`) wins over the same parameter from `INFR_TUNE` and from `--set`, and over the table row
/// that turns it on, and is labelled as a pin.
#[test]
fn a_code_pin_wins_over_every_user_level() {
    let mut cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_TUNE", "gemm_i8cm_kq.enabled=true")]),
        cli_layer(&["kernels.vulkan.tune.gemm_i8cm_kq.enabled=true"]),
    ]);
    assert!(
        resolve_fixture("rx7900xtx-amdwin", &cfg)
            .tuning
            .i8cm_kq_enabled
    );
    // The pin goes FIRST in the list, so it can only win by its level, not by coming last.
    let mut pinned = infr_core::config::TuneMap::default();
    pinned.pin("gemm_i8cm_kq.enabled", "false");
    pinned.entries.append(&mut cfg.kernels.vulkan.tune.entries);
    cfg.kernels.vulkan.tune = pinned;
    let r = resolve_fixture("rx7900xtx-amdwin", &cfg);
    assert!(!r.tuning.i8cm_kq_enabled);
    assert_eq!(
        value_of(&r, "gemm_i8cm_kq.enabled"),
        ("false".into(), "code pin gemm_i8cm_kq.enabled".into())
    );
}

/// Within one command line the whole-map spelling and per-key spellings of `tune` merge.
#[test]
fn tune_spellings_on_one_command_line_merge() {
    let cfg = Config::load_from_layers(&[cli_layer(&[
        "kernels.vulkan.tune.gemv_sg.rows=8",
        "kernels.vulkan.tune=moe.small_m=4",
    ])]);
    let r = resolve_with(&fixture("unknown"), &cfg, &[], None).unwrap();
    assert_eq!(value_of(&r, "gemv_sg.rows").0, "8");
    assert_eq!(value_of(&r, "moe.small_m").0, "4");
}
