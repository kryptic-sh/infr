//! No doc, source comment or tuning row cites a file that is not in the repo (`AGENTS.md`, "How
//! the docs are organized"): such a file lives on one machine, does not persist, and nobody else
//! can open it.
//!
//! Scanned: the markdown, Rust sources (build scripts included), shaders, shell and python
//! scripts, TOML and YAML in the repo root and under [`ROOTS`]. Only those directories are walked,
//! so untracked trees at the root (`ref/`, `target/`, `.claude/`) are never read and git is not
//! needed. Untracked files inside them are read; dot-files are not. Other files, a test's frozen
//! prompt text among them (`.txt`), are not scanned.
//!
//! What counts as a citation is in [`citations`]. A bare log file name counts only in comments and
//! literals of a Rust source, where code such as `cache.log` is a field, and not at all in YAML,
//! whose workflows write logs on their own runner. The patterns match text, not meaning: a path
//! infr or another tool uses, a placeholder the user replaces and test data all match too, and each
//! is listed in [`EXEMPTIONS`] with its reason. This file is skipped ([`SELF`]), since its
//! patterns, exemptions and planted test strings are all matches.

use std::ops::Range;
use std::path::{Path, PathBuf};

#[path = "scan_support/blank_code.rs"]
mod blank_code;

/// The top-level directories walked, each of which must hold a scanned file. Files directly in the
/// repo root are scanned as well.
const ROOTS: &[&str] = &[".cargo", ".config", ".github", "crates", "docs", "scripts"];

/// The directories of build output, skipped wherever they are.
const BUILD_DIRS: &[&str] = &["target", "target-prof"];

const TUNING_TABLE: &str = "crates/infr-vulkan/src/tuning/table.toml";

/// This file, relative to the repo root.
const SELF: &str = "crates/infr-core/tests/no_local_file_citations.rs";

/// Text that is a citation wherever it appears. A path through one of these is one machine's.
/// Written as [`fold`] leaves a line.
const LITERALS: &[&str] = &[
    "infr-logs",
    ".cache/infr-",
    "/tmp/",
    "scratchpad/",
    "/scratchpad",
];

/// The spellings of the home directory, as [`fold`] leaves them.
const HOMES: &[&str] = &["~/", "$home/", "${home}/", "%userprofile%/"];

/// A match that is not a citation: `text` in `file`, and why. A match is exempt only when it lies
/// inside an occurrence of `text`, and an entry that exempts nothing fails the test.
struct Exemption {
    file: &'static str,
    text: &'static str,
    reason: &'static str,
}

const fn exempt(file: &'static str, text: &'static str, reason: &'static str) -> Exemption {
    Exemption { file, text, reason }
}

const MANIFEST_EXAMPLE: &str = "example value of a path setting in the config manifest";
const PARSED_VALUE: &str = "value a config test sets and reads back; no file is opened";

const EXEMPTIONS: &[Exemption] = &[
    exempt(
        "AGENTS.md",
        "~/infr-logs`",
        "the rule itself, naming a place that must not be cited",
    ),
    exempt(
        "crates/infr-chat/src/tools_tests.rs",
        "/tmp/x.txt",
        "tool-call argument in parser test data",
    ),
    exempt(
        "crates/infr-cli/src/compare.rs",
        "~/Projects/mxaddict/llama.cpp-dg",
        "a directory `infr compare` itself searches for `llama-diffusion-cli`",
    ),
    exempt(
        "crates/infr-cli/src/compare/diffusion.rs",
        "~/Projects/mxaddict/llama.cpp-dg",
        "a directory `infr compare` itself searches for `llama-diffusion-cli`",
    ),
    exempt(
        "crates/infr-core/src/config/manifest.rs",
        "/tmp/p.trace",
        MANIFEST_EXAMPLE,
    ),
    exempt(
        "crates/infr-core/src/config/manifest.rs",
        "/tmp/tune.toml",
        MANIFEST_EXAMPLE,
    ),
    exempt(
        "crates/infr-core/src/config/manifest.rs",
        "/tmp/d.gguf",
        MANIFEST_EXAMPLE,
    ),
    exempt(
        "crates/infr-core/src/config/manifest.rs",
        "/tmp/p.json",
        MANIFEST_EXAMPLE,
    ),
    exempt(
        "crates/infr-core/src/config/manifest.rs",
        "/tmp/h.txt",
        MANIFEST_EXAMPLE,
    ),
    exempt(
        "crates/infr-core/src/config/tests.rs",
        "/tmp/draft.gguf",
        PARSED_VALUE,
    ),
    exempt(
        "crates/infr-core/src/config/tests.rs",
        "/tmp/p.json",
        PARSED_VALUE,
    ),
    exempt(
        "crates/infr-hub/src/model_ref.rs",
        "~/m.gguf",
        "model reference a parser test reads; no file is opened",
    ),
    exempt(
        "crates/infr-metal/src/pcache.rs",
        "/tmp/infr/metal-pipelines-applem2.bin",
        "made-up path a test derives temp file names from",
    ),
    exempt(
        "crates/infr-prof-rt/src/lib_tests.rs",
        "/tmp/infr-profile.json",
        "value a test sets and reads back; no file is written",
    ),
    exempt(
        "crates/infr-vulkan/tests/gpuav_support/mod.rs",
        "infr-vk-{name}-{}.log",
        "a test's own log, created in the system temp directory",
    ),
    exempt(
        "docs/backlog.md",
        "spread-d16384-ub2-def.killed.log",
        "a file committed on the parked branch the entry names",
    ),
    exempt(
        "docs/config.md",
        "/home/you/",
        "sample of infr's own diagnostics line, with a placeholder user",
    ),
    exempt(
        "infr.example.toml",
        "/tmp/infr-profile.json",
        "example value the user replaces",
    ),
];

/// A line as the patterns read it: ASCII lowercased, and each run of backslashes one `/`, so a
/// Windows path and its escaped spelling read like any other.
struct Folded {
    text: String,
    /// The byte of the line that each byte of `text` came from, and then the line's length.
    at: Vec<usize>,
}

impl Folded {
    /// The range of the line that `range` of `text` came from.
    fn original(&self, range: Range<usize>) -> Range<usize> {
        self.at[range.start]..self.at[range.end]
    }
}

fn fold(line: &str) -> Folded {
    let mut text = String::with_capacity(line.len());
    let mut at = Vec::with_capacity(line.len() + 1);
    let mut in_backslashes = false;
    for (i, c) in line.char_indices() {
        if c != '\\' {
            text.push(c.to_ascii_lowercase());
            at.extend(i..i + c.len_utf8());
        } else if !in_backslashes {
            text.push('/');
            at.push(i);
        }
        in_backslashes = c == '\\';
    }
    at.push(line.len());
    Folded { text, at }
}

/// Where on a line a bare log file name counts.
#[derive(Clone, Copy)]
enum LogNames<'a> {
    Everywhere,
    Nowhere,
    /// In comments and literals only: this is the line with both blanked to spaces.
    CommentsAndLiterals(&'a str),
}

/// The byte ranges of `line` that cite a file outside the repo, in order, overlaps merged.
fn citations(line: &str, logs: LogNames) -> Vec<Range<usize>> {
    let folded = fold(line);
    let text = folded.text.as_str();
    let mut found: Vec<Range<usize>> = LITERALS
        .iter()
        .flat_map(|pat| text.match_indices(pat).map(|(i, m)| i..i + m.len()))
        .chain(home_paths(text))
        .chain(home_directories(text))
        .map(|r| folded.original(r))
        .collect();
    found.extend(
        log_names(text)
            .into_iter()
            .map(|r| folded.original(r))
            .filter(|r| match logs {
                LogNames::Everywhere => true,
                LogNames::Nowhere => false,
                LogNames::CommentsAndLiterals(code) => code.as_bytes().get(r.start) == Some(&b' '),
            }),
    );
    found.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<usize>> = Vec::new();
    for r in found {
        match merged.last_mut() {
            Some(last) if r.start < last.end => last.end = last.end.max(r.end),
            _ => merged.push(r),
        }
    }
    merged
}

/// A path under the home directory, up to where it ends. Not a dot directory, where tools keep
/// their own files, nor `Library/`, where macOS does.
fn home_paths(text: &str) -> Vec<Range<usize>> {
    let ends_path = |c: char| c.is_whitespace() || "\"'`,;)]|".contains(c);
    HOMES
        .iter()
        .flat_map(|home| {
            text.match_indices(home).filter_map(move |(start, _)| {
                let rest = &text[start + home.len()..];
                let len = rest.find(ends_path).unwrap_or(rest.len());
                let own = rest.starts_with('.') || rest.starts_with("library/");
                (len > 0 && !own).then(|| start..start + home.len() + len)
            })
        })
        .collect()
}

/// `/home/<user>/`, and `/Users/<user>/` as macOS and Windows spell it, whoever the user is.
fn home_directories(text: &str) -> Vec<Range<usize>> {
    ["/home/", "/users/"]
        .iter()
        .flat_map(|parent| {
            text.match_indices(parent).filter_map(|(start, _)| {
                let rest = &text[start + parent.len()..];
                let user =
                    rest.find(|c: char| c == '/' || c.is_whitespace() || "\"'`".contains(c))?;
                (user > 0 && rest[user..].starts_with('/'))
                    .then(|| start..start + parent.len() + user + 1)
            })
        })
        .collect()
}

/// A file name ending in `.log`, or in a rotated or compressed form of it (`.log.1`, `.log.gz`).
/// Not one: a method call (`x.log(`) or a longer word or extension (`.log2`, `.logs`,
/// `cfg.log.level`).
fn log_names(text: &str) -> Vec<Range<usize>> {
    const EXT: &str = ".log";
    const COMPRESSED: &[&str] = &["bz2", "gz", "xz", "zip", "zst"];
    let in_name = |c: char| c.is_alphanumeric() || "_-.*{}<>$%".contains(c);
    // Where a copy number such as `(1)` ending `head` opens.
    let copy_number = |head: &str| {
        let inner = head.strip_suffix(')')?;
        let open = inner.rfind('(')?;
        let digits = &inner[open + 1..];
        (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(open)
    };
    text.match_indices(EXT)
        .filter_map(|(dot, _)| {
            let mut end = dot + EXT.len();
            while let Some(next) = text[end..].strip_prefix('.') {
                let len = next
                    .find(|c: char| !c.is_ascii_alphanumeric())
                    .unwrap_or(next.len());
                let part = &next[..len];
                let number = !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
                if !number && !COMPRESSED.contains(&part) {
                    break;
                }
                end += 1 + len;
            }
            let mut after = text[end..].chars();
            match after.next() {
                Some(c) if c.is_alphanumeric() || c == '_' || c == '(' => return None,
                Some('.') if after.next().is_some_and(char::is_alphanumeric) => return None,
                _ => {}
            }
            let mut start = dot;
            loop {
                let head = &text[..start];
                if let Some(c) = head.chars().next_back().filter(|&c| in_name(c)) {
                    start -= c.len_utf8();
                } else if let Some(open) = copy_number(head) {
                    start = open;
                } else {
                    break;
                }
            }
            (start < dot).then_some(start..end)
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Markdown,
    Rust,
    BuildScript,
    Shader,
    Shell,
    Python,
    Toml,
    TuningTable,
    Yaml,
}

const KINDS: &[Kind] = &[
    Kind::Markdown,
    Kind::Rust,
    Kind::BuildScript,
    Kind::Shader,
    Kind::Shell,
    Kind::Python,
    Kind::Toml,
    Kind::TuningTable,
    Kind::Yaml,
];

/// The kind of the file at `rel` (repo-relative, `/`-separated), or `None` if it is not scanned.
fn kind(rel: &str) -> Option<Kind> {
    if rel == TUNING_TABLE {
        return Some(Kind::TuningTable);
    }
    let name = rel.rsplit('/').next()?;
    if name.starts_with('.') {
        return None;
    }
    if name == "build.rs" {
        return Some(Kind::BuildScript);
    }
    match name.rsplit_once('.')?.1 {
        "md" => Some(Kind::Markdown),
        "rs" => Some(Kind::Rust),
        "comp" | "glsl" | "metal" => Some(Kind::Shader),
        "sh" => Some(Kind::Shell),
        "py" => Some(Kind::Python),
        "toml" => Some(Kind::Toml),
        "yml" | "yaml" => Some(Kind::Yaml),
        _ => None,
    }
}

/// Every file under `dir`, skipping build output and hidden directories.
fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read a repo directory") {
        let entry = entry.expect("directory entry");
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if !name.starts_with('.') && !BUILD_DIRS.contains(&name.as_str()) {
                walk(&path, out);
            }
        } else {
            out.push(path);
        }
    }
}

/// The scanned files as `(repo-relative path, kind, path)`.
fn scanned_files(root: &Path) -> Vec<(String, Kind, PathBuf)> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(root)
        .expect("read the repo root")
        .map(|e| e.expect("directory entry").path())
        .filter(|p| p.is_file())
        .collect();
    for dir in ROOTS {
        walk(&root.join(dir), &mut paths);
    }
    let mut files: Vec<(String, Kind, PathBuf)> = paths
        .into_iter()
        .filter_map(|path| {
            let rel = path
                .strip_prefix(root)
                .expect("a path under the root")
                .to_string_lossy()
                .replace('\\', "/");
            let kind = kind(&rel)?;
            (rel != SELF).then_some((rel, kind, path))
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

/// Scan one file's `text`: push `path:line: match` for each citation no exemption covers, and mark
/// the exemptions that covered one in `used`.
fn scan_text(
    rel: &str,
    text: &str,
    exemptions: &[Exemption],
    used: &mut [bool],
    offenders: &mut Vec<String>,
) {
    let kind = kind(rel).expect("a scanned kind of file");
    let code = matches!(kind, Kind::Rust | Kind::BuildScript)
        .then(|| blank_code::blank_comments_and_literals(text));
    let code: Option<Vec<&str>> = code.as_deref().map(|c| c.lines().collect());
    for (n, line) in text.lines().enumerate() {
        let logs = match &code {
            Some(code) => LogNames::CommentsAndLiterals(code[n]),
            None if kind == Kind::Yaml => LogNames::Nowhere,
            None => LogNames::Everywhere,
        };
        for hit in citations(line, logs) {
            let folded = fold(line);
            let mut exempted = false;
            for (e, used) in exemptions.iter().zip(used.iter_mut()) {
                let allowed = fold(e.text).text;
                let covers = e.file == rel
                    && folded.text.match_indices(&allowed).any(|(i, t)| {
                        let at = folded.original(i..i + t.len());
                        at.start <= hit.start && hit.end <= at.end
                    });
                if covers {
                    *used = true;
                    exempted = true;
                }
            }
            if !exempted {
                offenders.push(format!("{rel}:{}: {}", n + 1, &line[hit]));
            }
        }
    }
}

#[test]
fn no_scanned_file_cites_a_file_outside_the_repo() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut used = vec![false; EXEMPTIONS.len()];
    let mut offenders = Vec::new();
    let mut files = [0usize; KINDS.len()];
    let mut lines = [0usize; KINDS.len()];
    let scanned = scanned_files(&root);
    for dir in ROOTS {
        assert!(
            scanned
                .iter()
                .any(|(rel, ..)| rel.split('/').next() == Some(*dir)),
            "scanned no file under {dir}/"
        );
    }
    for (rel, kind, path) in scanned {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        files[kind as usize] += 1;
        lines[kind as usize] += text.lines().count();
        scan_text(&rel, &text, EXEMPTIONS, &mut used, &mut offenders);
    }

    // The scan must have RUN over every kind: a moved directory would otherwise pass unread.
    for &kind in KINDS {
        let (files, lines) = (files[kind as usize], lines[kind as usize]);
        assert!(
            files > 0 && lines > 0,
            "scanned {files} {kind:?} files and {lines} lines; the scanner matches nothing"
        );
    }
    assert!(
        offenders.is_empty(),
        "these cite a file that is not in the repo. State what it showed (figures, command, commit, \
         device) or name a public source; a path a tool itself uses goes in `EXEMPTIONS` in {SELF} \
         with its reason:\n{}",
        offenders.join("\n")
    );
    let stale: Vec<String> = EXEMPTIONS
        .iter()
        .zip(&used)
        .filter(|(_, used)| !**used)
        .map(|(e, _)| format!("{}: {} ({})", e.file, e.text, e.reason))
        .collect();
    assert!(
        stale.is_empty(),
        "these exemptions no longer cover anything; delete them from {SELF}:\n{}",
        stale.join("\n")
    );
}

fn matched(line: &str) -> Vec<&str> {
    citations(line, LogNames::Everywhere)
        .into_iter()
        .map(|r| &line[r])
        .collect()
}

#[test]
fn every_kind_of_local_citation_is_caught() {
    for (line, hit) in [
        ("see ~/.cache/infr-ab/run", ".cache/infr-"),
        ("see $HOME/.cache/infr-ab", ".cache/infr-"),
        (r"see %USERPROFILE%\.cache\infr-ab", r".cache\infr-"),
        (r"D:\\w\\.cache\\infr-ab", r".cache\\infr-"),
        ("kept in ~/infr-logs", "~/infr-logs"),
        (r"%LOCALAPPDATA%\infr-logs\a", "infr-logs"),
        ("%LOCALAPPDATA%/infr-logs/a", "infr-logs"),
        ("run ~/Projects/x.sh", "~/Projects/x.sh"),
        ("run ~/projects/x", "~/projects/x"),
        (r"run ~\\Projects\\x", r"~\\Projects\\x"),
        ("run ~/bench/speed.sh, then", "~/bench/speed.sh"),
        ("run $HOME/bench/run.sh", "$HOME/bench/run.sh"),
        ("run `${HOME}/x/a.py`", "${HOME}/x/a.py"),
        ("output in /tmp/out", "/tmp/"),
        ("in /home/someone/x", "/home/someone/"),
        ("in /home/<user>/x", "/home/<user>/"),
        ("run /Users/me/bench/x.sh", "/Users/me/"),
        (r"run C:\Users\me\bench\x.sh", r"\Users\me\"),
        (
            r"run %USERPROFILE%\bench\x.ps1",
            r"%USERPROFILE%\bench\x.ps1",
        ),
        ("the scratchpad/probe.py script", "scratchpad/"),
        ("under /run/scratchpad", "/scratchpad"),
        ("from bench.log.", "bench.log"),
        ("(see run-2.killed.log)", "run-2.killed.log"),
        ("`gate_d0.log`", "gate_d0.log"),
        ("every *.log there", "*.log"),
        ("é <name>.log", "<name>.log"),
        ("in run.log.gz", "run.log.gz"),
        ("in run.log.1", "run.log.1"),
        ("in RUN.LOG", "RUN.LOG"),
        ("in run(1).log", "run(1).log"),
        ("in ü.log", "ü.log"),
    ] {
        assert_eq!(matched(line), [hit], "{line}");
    }
}

#[test]
fn near_misses_are_not_citations() {
    for line in [
        "self.log(&message)",
        "let y = x.log2();",
        "x.log(2.0)",
        "set cfg.log.level",
        "the server.logs table",
        "write log.txt",
        "the `.log` extension",
        "models in ~/.cache/huggingface/hub",
        r"on Windows `%USERPROFILE%\.cache\huggingface\hub`",
        "pipelines in ~/Library/Caches/infr",
        r#"path.strip_prefix("~/")"#,
        r"infr's own %LOCALAPPDATA%\infr\ directory",
        "~/.cache/infr/pipelines",
        "a `/tmp` on tmpfs, or a scratchpad",
        "under /home/ on Linux",
    ] {
        assert_eq!(matched(line), Vec::<&str>::new(), "{line}");
    }
}

/// The offenders of one file under no exemptions.
fn offenders_in(rel: &str, text: &str) -> Vec<String> {
    let mut offenders = Vec::new();
    scan_text(rel, text, &[], &mut [], &mut offenders);
    offenders
}

#[test]
fn a_log_name_in_rust_counts_only_in_comments_and_literals() {
    let text =
        "let l = &cache.log;\r\n(self.log)(&m);\r\n// see bench.log\r\nopen(\"gate.log\");\r\n";
    assert_eq!(
        offenders_in("a.rs", text),
        ["a.rs:3: bench.log", "a.rs:4: gate.log"]
    );
}

#[test]
fn a_workflow_may_name_its_own_logs_but_no_machines_paths() {
    assert_eq!(
        offenders_in("a.yml", "tee run.log\nbash ~/bench/x.sh\n"),
        ["a.yml:2: ~/bench/x.sh"]
    );
}

#[test]
fn an_exemption_covers_only_its_text_in_its_file() {
    let exemptions = [exempt("a.md", "/tmp/ok", "test")];
    let mut used = [false];
    let mut offenders = Vec::new();
    scan_text(
        "b.md",
        "/tmp/ok\r\n",
        &exemptions,
        &mut used,
        &mut offenders,
    );
    assert_eq!(used, [false]);
    scan_text(
        "a.md",
        "\n/tmp/ok and /tmp/no\r\n",
        &exemptions,
        &mut used,
        &mut offenders,
    );
    assert_eq!(used, [true]);
    assert_eq!(offenders, ["b.md:1: /tmp/", "a.md:2: /tmp/"]);
}
