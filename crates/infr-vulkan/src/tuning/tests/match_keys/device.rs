use super::*;

/// `device.llc_bytes` resolves a setting over a row over the default, 0, which stands for the
/// measured figure (settled on first read, `crate::llc`): a device row gives the card's published
/// figure and `INFR_TUNE` wins over it.
#[test]
fn llc_bytes_takes_a_setting_then_the_row_then_the_default() {
    let llc = |f: &DeviceFacts, cfg: &Config| {
        let r = resolve_with(f, cfg, table::builtin(), None).expect("resolves");
        let p = r
            .report
            .params
            .iter()
            .find(|p| p.key == "device.llc_bytes")
            .expect("reported");
        assert_eq!(p.value, r.tuning.llc_bytes.to_string());
        (r.tuning.llc_bytes, p.source.clone())
    };
    let none = Config::default();
    let default = (0, "default".to_string());

    // No row: the default, for the measurement to settle.
    assert_eq!(llc(&fixture("raphael-igpu-amdwin"), &none), default);
    // A row: the published figure.
    let row = "device row amd-proprietary-rx7900xtx-llc".to_string();
    assert_eq!(llc(&fixture("rx7900xtx-amdwin"), &none), (96 << 20, row));
    // The row bypassed: the default again.
    let mut off = Config::default();
    off.kernels.vulkan.tuning.disable = vec!["amd-proprietary-rx7900xtx-llc".to_string()];
    assert_eq!(llc(&fixture("rx7900xtx-amdwin"), &off), default);
    // A setting wins over a row and over the default.
    let set = env_cfg(&[("INFR_TUNE", "device.llc_bytes=12345")]);
    for id in ["rx7900xtx-amdwin", "raphael-igpu-amdwin"] {
        assert_eq!(
            llc(&fixture(id), &set),
            (12345, "env INFR_TUNE (device.llc_bytes)".to_string()),
            "{id}"
        );
    }

    // Each published row gives its card its figure on both drivers.
    for (id, want) in [
        ("rx7900xtx-amdwin", 96u64 << 20),
        ("rx7900xtx-radv", 96 << 20),
        ("rx9060xt-amdwin", 32 << 20),
        ("rx9060xt-radv", 32 << 20),
    ] {
        assert_eq!(llc(&fixture(id), &none).0, want, "{id}");
    }
    // The RX 7900 XT shares the XTX's PCI id with 84 CUs and a smaller cache, and the RX 9060 the
    // 9060 XT's with 28: neither takes the other card's figure.
    for (id, cus) in [("rx7900xtx-amdwin", 84), ("rx9060xt-radv", 28)] {
        let f = DeviceFacts {
            compute_units: cus,
            ..fixture(id)
        };
        assert_eq!(llc(&f, &none), default, "{id} at {cus} CUs");
    }
}

/// The tuning hash leaves out a measured figure at its default, so the same card, driver and
/// settings hash alike however the measurement came out, and covers it once a row or setting
/// gives it.
#[test]
fn the_hash_leaves_out_a_measured_figure() {
    let mut r = resolve_fixture("raphael-igpu-amdwin", &Config::default()).report;
    let before = r.hash();
    r.settle(
        "device.llc_bytes",
        "423332",
        "measured by the bandwidth sweep",
    );
    assert_eq!(r.hash(), before, "a measurement moved the hash");
    let set = resolve_fixture(
        "raphael-igpu-amdwin",
        &env_cfg(&[("INFR_TUNE", "device.llc_bytes=423332")]),
    )
    .report;
    assert_ne!(set.hash(), before, "a setting of the figure is not hashed");
    assert_eq!(families::MEASURED, &["device.llc_bytes"]);
}
