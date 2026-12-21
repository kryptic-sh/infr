use super::*;

/// `queue.family` is `auto` by default on every discrete device, so inference leaves the ring
/// the compositor renders on wherever a usable compute-only family exists. An integrated GPU is
/// `graphics` by rule (the compute ring's hang budget measured tighter there under RADV,
/// `docs/backends/igpu.md`) and `auto` only through the row of a driver it was measured on.
#[test]
fn queue_family_follows_the_device_facts() {
    use super::QueueFamily::{Auto, Compute, Graphics};
    let of = |id: &str| fixture_tuning(id).queue_family;
    for discrete in [
        "rx580-gcn-radv",
        "rx7900xtx-amdwin",
        "rx7900xtx-radv",
        "nvidia-rtx2080ti",
        "intel-arc-a770-anv",
        "unknown",
    ] {
        assert_eq!(of(discrete), Auto, "{discrete}");
    }
    // The integrated GPU: `auto` by the AMD Windows driver's row, `graphics` without the rows
    // and under any other driver.
    let r = resolve_fixture("raphael-igpu-amdwin", &Config::default());
    assert_eq!(r.tuning.queue_family, Auto);
    assert_eq!(
        value_of(&r, "queue.family"),
        (
            "auto".into(),
            "row amd-proprietary-integrated-compute-queue".into()
        )
    );
    let igpu = fixture("raphael-igpu-amdwin");
    let r = resolve_with(&igpu, &Config::default(), &[], None).unwrap();
    assert_eq!(r.tuning.queue_family, Graphics);
    let mut radv = igpu.clone();
    radv.driver = Some("MESA_RADV".to_string());
    let r = resolve_with(&radv, &Config::default(), table::builtin(), None).unwrap();
    assert_eq!(r.tuning.queue_family, Graphics);
    // A user's value, on a discrete device and on an integrated one.
    let r = resolve_fixture(
        "rx580-gcn-radv",
        &env_cfg(&[("INFR_TUNE", "queue.family=graphics")]),
    );
    assert_eq!(r.tuning.queue_family, Graphics);
    let r = resolve_with(
        &radv,
        &env_cfg(&[("INFR_TUNE", "queue.family=compute")]),
        table::builtin(),
        None,
    )
    .unwrap();
    assert_eq!(r.tuning.queue_family, Compute);
}

/// The three surfaces a user sets `queue.family` from all reach the resolver, each labelled
/// with where it came from and the later one winning: the config file's `[kernels.vulkan.tune]`
/// table, `INFR_TUNE`, and `--set kernels.vulkan.tune.queue.family=...` on the command line.
#[test]
fn queue_family_is_set_from_config_env_and_command_line() {
    use super::QueueFamily::{Compute, Graphics};
    let facts = fixture("rx7900xtx-amdwin");
    let file = file_layer("[kernels.vulkan.tune]\n\"queue.family\" = \"graphics\"\n");
    let env = env_layer(&[("INFR_TUNE", "queue.family=compute")]);
    let cli = cli_layer(&["kernels.vulkan.tune.queue.family=graphics"]);
    let resolve = |layers: &[PartialConfig]| {
        resolve_with(
            &facts,
            &Config::load_from_layers(layers),
            table::builtin(),
            None,
        )
        .unwrap()
    };
    let r = resolve(std::slice::from_ref(&file));
    assert_eq!(r.tuning.queue_family, Graphics);
    assert!(
        value_of(&r, "queue.family").1.starts_with("config"),
        "{:?}",
        value_of(&r, "queue.family")
    );
    let r = resolve(&[file.clone(), env.clone()]);
    assert_eq!(r.tuning.queue_family, Compute);
    assert!(
        value_of(&r, "queue.family").1.starts_with("env INFR_TUNE"),
        "{:?}",
        value_of(&r, "queue.family")
    );
    let r = resolve(&[file, env, cli]);
    assert_eq!(r.tuning.queue_family, Graphics);
    assert!(
        value_of(&r, "queue.family").1.starts_with("cli --set"),
        "{:?}",
        value_of(&r, "queue.family")
    );
}

/// `queue.family` takes exactly its three words: every one parses to its value and prints back
/// as itself, and anything else (the old on/off spellings, `none`, another case) is an error
/// that names the three.
#[test]
fn queue_family_takes_its_three_words_only() {
    let facts = fixture("rx7900xtx-amdwin");
    for (word, value) in super::QueueFamily::ALL {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("queue.family={word}"))]);
        let r = resolve_with(&facts, &cfg, &[], None).unwrap();
        assert_eq!(r.tuning.queue_family, value, "{word}");
        assert_eq!(value_of(&r, "queue.family").0, word);
        assert_eq!(value.name(), word);
        assert_eq!(super::QueueFamily::from_name(word), Some(value));
    }
    assert_eq!(super::QueueFamily::from_name("gfx"), None);
    for bad in ["true", "on", "none", "Auto", "gfx"] {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("queue.family={bad}"))]);
        let e = resolve_with(&facts, &cfg, &[], None).unwrap_err();
        assert!(
            e.contains("queue.family") && e.contains("auto|compute|graphics"),
            "{bad:?}: {e}"
        );
    }
}
