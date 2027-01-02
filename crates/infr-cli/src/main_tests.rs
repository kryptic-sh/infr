use super::*;
use crate::cli::DeviceOpts;

/// The exit report is armed with `prof.ops` on, for the commands that can run a model here,
/// and for no other, so an exported `INFR_PROF_OPS=1` does not make `infr pull` report that it
/// timed nothing.
#[test]
fn only_commands_that_run_a_model_arm_the_device_report() {
    let mut on = Config::default();
    on.prof.ops = true;
    let off = Config::default();
    let arms = |cfg: &Config, argv: &[&str]| {
        let cli = Cli::try_parse_from(["infr"].iter().chain(argv)).expect("parses");
        wants_device_report(cfg, &cli.cmd.expect("a subcommand"))
    };
    for argv in [
        &["run", "m.gguf"][..],
        &["serve", "m.gguf"],
        &["launch", "claude", "m.gguf"],
        &["launch", "codex", "m.gguf"],
        &["launch", "hrdr", "m.gguf"],
        &["launch", "opencode", "m.gguf"],
        &["multi", "a.gguf", "b.gguf"],
        &["bench", "m.gguf"],
        &["tune", "check", "m.gguf"],
    ] {
        assert!(arms(&on, argv), "{argv:?} runs a model");
        assert!(!arms(&off, argv), "{argv:?} with prof.ops off");
    }
    for argv in [
        &["pull", "m.gguf"][..],
        &["devices"],
        &["doctor"],
        &["tune", "show"],
        &["tune", "list"],
        &["compare", "m.gguf"],
    ] {
        assert!(!arms(&on, argv), "{argv:?} runs no model in this process");
    }
}

/// A synthetic `INFR_*` environment, driven through the config env layer's INJECTED reader.
///
/// This is what replaced the module's old `static ENV_LOCK: Mutex<()>`: the tests that used to
/// mutate the real process environment — and therefore had to serialise
/// against each other and restore afterwards — now build a `Config` from a `HashMap` and assert
/// on the resolved value. Nothing here touches the process environment, so it all runs in
/// parallel with everything else in the binary.
fn env_layer(pairs: &[(&str, &str)]) -> PartialConfig {
    let map: std::collections::HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    infr_core::config::env::parse(&|k| map.get(k).cloned())
        .expect("the env layer rejected a synthetic environment")
}

/// The layers a real invocation folds, minus the config file: `Default` < env < flags/`--set`.
pub fn resolve_cfg(env: &[(&str, &str)], flags: PartialConfig, sets: &[&str]) -> Config {
    let cli = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
        sets: sets.iter().map(|s| (*s).to_string()).collect(),
        flags,
        ..Default::default()
    })
    .expect("the cli layer rejected a valid override");
    Config::load_from_layers(&[env_layer(env), cli])
}

pub fn device_opts(dev: Option<&str>) -> DeviceOpts {
    DeviceOpts {
        dev: dev.map(str::to_string),
        ctx: None,
        ubatch: None,
        threads: None,
    }
}

// ── local `.gguf` FILE vs HF ref classifier ──────────────────────────────────────
#[test]
fn is_local_gguf_requires_an_existing_gguf_file() {
    // Unique scratch dir (no tempfile dep); cleaned at the end.
    let dir = std::env::temp_dir().join(format!(
        "infr-cli-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let gguf = dir.join("model.gguf");
    std::fs::write(&gguf, b"x").unwrap();
    assert!(is_local_gguf(&gguf), "an existing .gguf file is local");
    // Case-insensitive extension.
    let gguf_up = dir.join("model.GGUF");
    std::fs::write(&gguf_up, b"x").unwrap();
    assert!(is_local_gguf(&gguf_up));

    // A directory (even named `*.gguf`) is NOT local → falls through to the HF ref path.
    let dir_gguf = dir.join("weights.gguf");
    std::fs::create_dir_all(&dir_gguf).unwrap();
    assert!(!is_local_gguf(&dir_gguf));
    // A non-.gguf file is not local.
    let bin = dir.join("model.bin");
    std::fs::write(&bin, b"x").unwrap();
    assert!(!is_local_gguf(&bin));
    // A missing path is not local (a typo'd path → clearer error, not a network pull).
    assert!(!is_local_gguf(&dir.join("nope.gguf")));
    // An `org/repo` HF ref is obviously not a local file.
    assert!(!is_local_gguf(Path::new("qwen/Qwen3-8B")));

    std::fs::remove_dir_all(&dir).ok();
}

pub struct ScratchDir(pub(super) std::path::PathBuf);

impl ScratchDir {
    pub(super) fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("infr-cli-{tag}-{}-{seq}", std::process::id()));
        infr_plat::test_support::retry_denied(|| std::fs::create_dir_all(&dir))
            .expect("create temp dir");
        Self(dir)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A command's error keeps the hub's own, so what caused it is not reduced to a line of text.
#[test]
fn a_refused_model_reference_keeps_its_source() {
    // A repo id the hub refuses before any request.
    let err = cmd_pull("org/re po", &Config::default()).expect_err("not a repo id");
    assert!(
        err.chain().any(|cause| cause.is::<infr_core::Error>()),
        "{err:?}"
    );
}

#[test]
fn man_dir_writes_root_and_every_subcommand_page() {
    use clap::CommandFactory;
    use std::collections::BTreeSet;

    let parsed = Cli::try_parse_from(["infr", "--man-dir", "out"]).expect("parses --man-dir");
    assert_eq!(parsed.man_dir, Some(PathBuf::from("out")));

    let scratch = ScratchDir::new("man-dir");
    let out_dir = scratch.0.join("nested");
    write_man_pages(&out_dir).expect("write man pages");

    fn collect_pages(cmd: &clap::Command, prefix: &str, out: &mut Vec<String>) {
        out.push(format!("{prefix}.1"));
        for sub in cmd.get_subcommands().filter(|s| !s.is_hide_set()) {
            let next = format!("{prefix}-{}", sub.get_name());
            collect_pages(sub, &next, out);
        }
    }

    let mut root_cmd = Cli::command().disable_help_subcommand(true);
    root_cmd.build();
    let mut expected = Vec::new();
    collect_pages(&root_cmd, root_cmd.get_name(), &mut expected);

    let unique: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    assert_eq!(
        unique.len(),
        expected.len(),
        "duplicate man page names in command tree: {expected:?}"
    );

    let mut actual = BTreeSet::new();
    for entry in std::fs::read_dir(&out_dir).expect("read man dir") {
        let path = entry.expect("dir entry").path();
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .expect("utf-8 file name")
            .to_string();
        let meta = std::fs::metadata(&path).expect("stat man page");
        assert!(meta.len() > 0, "man page {name} is empty");
        actual.insert(name);
    }
    let expected_set: BTreeSet<String> = expected.into_iter().collect();
    assert_eq!(actual, expected_set, "generated man page set");

    let run_man = std::fs::read_to_string(out_dir.join("infr-run.1"))
        .expect("read infr-run.1")
        .replace("\\-", "-");
    assert!(
        run_man.contains("--max-new"),
        "infr-run.1 should document --max-new"
    );

    let root_man = std::fs::read_to_string(out_dir.join("infr.1"))
        .expect("read infr.1")
        .replace("\\-", "-");
    let mut refs = Vec::new();
    let mut rest = root_man.as_str();
    while let Some(idx) = rest.find("infr-") {
        let candidate = &rest[idx..];
        let end = candidate
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
            .unwrap_or(candidate.len());
        let page = &candidate[..end];
        if candidate[end..].starts_with("(1)") {
            refs.push(page.to_string());
        }
        rest = &candidate[end.max(1)..];
    }
    assert!(
        !refs.is_empty(),
        "infr.1 should reference at least one infr-<sub>(1) page"
    );
    for page in &refs {
        let filename = format!("{page}.1");
        assert!(
            out_dir.join(&filename).is_file(),
            "infr.1 references {page}(1), but {filename} was not written"
        );
    }
}
