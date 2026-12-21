use super::*;

/// `deltanet.prefill_mode` defaults to `seq` on every fixture and takes each of its spellings.
#[test]
fn deltanet_prefill_mode_defaults_to_seq_and_takes_overrides() {
    use super::DeltaNetPrefill;
    for (id, _) in fixtures() {
        assert_eq!(
            fixture_tuning(&id).deltanet_prefill,
            DeltaNetPrefill::Seq,
            "{id}"
        );
    }
    for (name, want) in DeltaNetPrefill::ALL {
        let tune = format!("deltanet.prefill_mode={name}");
        let t = fixture_tuning_env("unknown", &[("INFR_TUNE", &tune)]);
        assert_eq!(t.deltanet_prefill, want, "{name}");
    }
}
