//! What `cargo test` and `cargo nextest` ask of a test binary, for the ones whose `main` has to come
//! before the standard harness.

/// The arguments of the standard harness that change nothing here: the cases run one after another
/// and print as they go, and none is ignored.
const WITHOUT_EFFECT: &[&str] = &[
    "--nocapture",
    "--no-capture",
    "--show-output",
    "--include-ignored",
    "--quiet",
    "-q",
    "--test",
];

/// Those of them that a value follows, after a `=` or as the next argument.
const WITHOUT_EFFECT_WITH_VALUE: &[&str] =
    &["--test-threads", "--format", "--color", "--logfile", "-Z"];

#[derive(Default)]
struct Args {
    names: Vec<String>,
    skipped: Vec<String>,
    exact: bool,
    ignored_only: bool,
    list: bool,
}

impl Args {
    /// One that is not known is an error: it could be meant to choose what runs.
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut parsed = Self::default();
        while let Some(arg) = args.next() {
            if !arg.starts_with('-') {
                parsed.names.push(arg);
                continue;
            }
            let (flag, value) = match arg.split_once('=') {
                Some((flag, value)) => (flag, Some(value.to_owned())),
                None => (arg.as_str(), None),
            };
            let mut value = || {
                value
                    .clone()
                    .or_else(|| args.next())
                    .ok_or_else(|| format!("{flag} needs a value"))
            };
            match flag {
                "--exact" => parsed.exact = true,
                "--ignored" => parsed.ignored_only = true,
                "--list" => parsed.list = true,
                "--skip" => parsed.skipped.push(value()?),
                _ if WITHOUT_EFFECT.contains(&flag) => {}
                _ if WITHOUT_EFFECT_WITH_VALUE.contains(&flag) => drop(value()?),
                _ => return Err(format!("unknown argument {arg}")),
            }
        }
        Ok(parsed)
    }

    fn choose(&self, name: &str) -> bool {
        let is_in = |filters: &[String]| {
            filters.iter().any(|filter| {
                if self.exact {
                    name == filter
                } else {
                    name.contains(filter.as_str())
                }
            })
        };
        !self.ignored_only && (self.names.is_empty() || is_in(&self.names)) && !is_in(&self.skipped)
    }
}

/// List or run `cases`, each a name and its test, as the arguments of this process ask.
pub fn run(cases: &[(&str, fn())]) {
    let args = Args::parse(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let chosen: Vec<_> = cases.iter().filter(|(name, _)| args.choose(name)).collect();
    if args.list {
        for (name, _) in chosen {
            println!("{name}: test");
        }
        return;
    }
    println!("running {} tests", chosen.len());
    for (name, case) in &chosen {
        case();
        println!("test {name} ... ok");
    }
    println!(
        "test result: ok. {} passed; {} filtered out",
        chosen.len(),
        cases.len() - chosen.len()
    );
}

/// The processes the main thread of process `parent` started.
#[cfg(target_os = "linux")]
pub fn children(parent: u32) -> Vec<String> {
    let children =
        std::fs::read_to_string(format!("/proc/{parent}/task/{parent}/children")).unwrap();
    children.split_whitespace().map(str::to_owned).collect()
}

/// End `worker`, one of this process's [`children`].
#[cfg(target_os = "linux")]
pub fn kill(worker: &str) {
    // Unlike the link to its program, a process that is not dumpable shows its name too.
    let name = std::fs::read_to_string(format!("/proc/{worker}/comm")).unwrap();
    assert_eq!(name, "chat-templates\n", "not a worker");
    let killed = std::process::Command::new("kill")
        .args(["-KILL", worker])
        .status();
    assert!(killed.unwrap().success());
}
