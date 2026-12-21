use super::*;

/// `logits.decode_row` is `direct` on the RX 7900 XTX under RADV (`radv-rx7900xtx-logits-direct`)
/// and `auto` on every other fixture, the XTX under the AMD Windows driver and the RX 9060 XT
/// under RADV among them; rows off gives `auto` everywhere, and the three user surfaces set it.
#[test]
fn logits_decode_row_is_direct_only_on_the_radv_xtx() {
    use super::LogitsDecodeRow::{Auto, Direct};
    const XTX_RADV: &str = "rx7900xtx-radv";
    let mut seen_xtx = false;
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        let (want, value, source) = if id == XTX_RADV {
            seen_xtx = true;
            (Direct, "direct", "device row radv-rx7900xtx-logits-direct")
        } else {
            (Auto, "auto", "default")
        };
        assert_eq!(r.tuning.logits_decode_row, want, "{id}");
        assert_eq!(
            value_of(&r, "logits.decode_row"),
            (value.into(), source.into()),
            "{id}"
        );
    }
    assert!(seen_xtx, "the RADV XTX fixture ran");

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert_eq!(
        resolve_fixture(XTX_RADV, &no_rows).tuning.logits_decode_row,
        Auto
    );

    let resolve = |id: &str, layer: PartialConfig| {
        resolve_with(
            &fixture(id),
            &Config::load_from_layers(&[layer]),
            table::builtin(),
            None,
        )
    };
    let env = env_layer(&[("INFR_TUNE", "logits.decode_row=direct")]);
    assert_eq!(
        resolve("rx9060xt-radv", env)
            .unwrap()
            .tuning
            .logits_decode_row,
        Direct
    );
    let file = file_layer("[kernels.vulkan.tune]\n\"logits.decode_row\" = \"auto\"\n");
    assert_eq!(
        resolve(XTX_RADV, file).unwrap().tuning.logits_decode_row,
        Auto
    );
    let bad = env_layer(&[("INFR_TUNE", "logits.decode_row=device")]);
    assert!(resolve(XTX_RADV, bad).is_err_and(|e| e.to_string().contains("logits.decode_row")));
}
