//! **The B9 guard**: no bare `print!`/`println!`/`eprint!`/`eprintln!` in production code.
//!
//! Diagnostics belong on `tracing` — a library must never write to the process's streams
//! directly, and a bare print carries no level, no fields and no filter, so `RUST_LOG` cannot
//! turn it up or down and `infr serve`'s request log has nothing to interleave it with.
//!
//! Five categories are sanctioned, and this test knows all five:
//!
//! 1. **In-crate `#[cfg(test)]` code.** Every item, statement, field, or block decorated by
//!    `#[cfg(test)]` (or `#[cfg(all(..., test, ...))]`) is skipped individually — never by cutting
//!    the rest of the file — and any out-of-line module file declared under one (plus its own
//!    submodules) is skipped as test-only. `#[cfg(any(test, …))]` and `#[cfg(not(test))]` still
//!    compile in non-test builds and are still scanned.
//! 2. **`build.rs`.** `cargo:rerun-if-changed` is a build protocol, not logging. Not scanned.
//! 3. **Program OUTPUT**, marked at the site with a `// print-ok: <reason>` comment: generated
//!    tokens, `infr bench` / `infr compare` tables, `--json`, `infr devices`, the serve banner.
//!    This is the CLI's contract — users pipe it, and a filterable logger would break it.
//! 4. **Profiling REPORTS**, same marker, but only in [`REPORT_FILES`]: column-aligned tables the
//!    user asked for by building with `--features profile` or setting `INFR_PROF_OPS`, which a
//!    per-line `tracing` prefix would destroy, and which partly run from a C `atexit` hook where no
//!    subscriber is left.
//! 5. **Test-harness diagnostics**, same marker, but only in [`HARNESS_FILES`]: code only a
//!    `#[test]` reaches, where no `tracing` subscriber is installed, so a `tracing` line would
//!    never show.
//!
//! The marker is deliberately per-SITE. A library crate cannot exempt itself with it: outside
//! [`REPORT_FILES`], [`HARNESS_FILES`] and [`OUTPUT_CRATES`] the marker is ignored and the print
//! still fails the test. Adding a file to any list is a visible edit to this test, which is the
//! point.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};

/// Crates whose job IS writing to the process's streams: the binaries the user invokes. A
/// `// print-ok:` marker is honoured anywhere in these; everywhere else it is not.
const OUTPUT_CRATES: &[&str] = &["infr-cli"];

/// Library files allowed to carry `// print-ok:` markers, each for one named reason. Exact paths,
/// crate-relative — never a whole crate.
const REPORT_FILES: &[&str] = &[
    // The `profile` feature / `INFR_PROF_OPS` exit report. Runs from a C `atexit` hook.
    "infr-prof-rt/src/lib.rs",
    // `OpProf::flush`'s per-op table, which feeds the report above.
    "infr-core/src/prof.rs",
    // infr-metal's `prof.stages` table and its pipeline-cache summary line.
    "infr-metal/src/profile.rs",
    "infr-metal/src/shaders.rs",
];

/// Test-harness files allowed to carry `// print-ok:` markers: code only a `#[test]` reaches, where
/// no `tracing` subscriber is installed. Exact paths, crate-relative — never a whole crate.
const HARNESS_FILES: &[&str] = &[
    // The shared TEST harness: every caller of `SweepReport::assert_ok` is a `#[test]`.
    "infr-testkit/src/lib.rs",
    // Its settle, whose every caller is a GPU `#[test]`: the line names the figure it waited on.
    "infr-testkit/src/settle.rs",
    // The harness's synthetic-GGUF directory: one line when it falls back to the system temp
    // directory, which only a `#[test]` reaches and which no subscriber is installed to show.
    "infr-testkit/src/gguf.rs",
];

/// The four macros. `write!`/`writeln!` to an explicit stream are fine — they name their sink.
const MACROS: &[&str] = &["println!", "eprintln!", "print!", "eprint!"];

const MARKER: &str = "print-ok:";

#[test]
fn no_bare_print_outside_the_sanctioned_categories() {
    let Some(crates) = repo_crates_dir() else {
        return; // packaged/vendored build — no `crates/` to scan
    };
    let mut offenders: Vec<String> = Vec::new();
    let mut marked = 0usize;
    let test_only = collect_test_only_files(&crates);
    for entry in std::fs::read_dir(&crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        let Some(crate_name) = dir.file_name().and_then(|n| n.to_str()).map(str::to_string) else {
            continue;
        };
        scan_dir(
            &dir.join("src"),
            &crate_name,
            &crates,
            &test_only,
            &mut offenders,
            &mut marked,
        );
    }
    offenders.sort_unstable();

    // The scan must have RUN. A refactor that renames `crates/`, moves the sources, or breaks the
    // marker convention would otherwise turn this test into a green light wired to nothing.
    assert!(
        marked >= 40,
        "the scanner found only {marked} `// {MARKER}` markers — it expects the sanctioned CLI \
         output and profile-report sites (54 in infr-cli plus the report tables). Either the \
         marker convention changed or the scan matched nothing; fix the scanner, do not lower \
         this floor."
    );

    assert!(
        offenders.is_empty(),
        "these production sites print straight to the process's streams. Route the diagnostic \
         through `tracing` (`warn!` for a degradation, `info!` for lifecycle, `debug!`/`trace!` \
         for anything per-layer or per-token), or — if it is genuinely program OUTPUT — mark the \
         site with a `// {MARKER} <reason>` comment on the line above. See this test's module doc \
         for the five sanctioned categories:\n{}",
        offenders.join("\n")
    );
}

/// `<repo>/crates`, or `None` when we are not building from the repo.
fn repo_crates_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")) // …/crates/infr-core
        .parent()?
        .to_path_buf();
    dir.is_dir().then_some(dir)
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Collect every `.rs` file under `<crates_root>/*/src` that is compiled only under `cfg(test)`
/// (either via an inner `#![cfg(test)]` attribute, via a parent `#[cfg(test)] mod name;`
/// declaration, or transitively as a submodule of one).
fn collect_test_only_files(crates_root: &Path) -> HashSet<PathBuf> {
    let mut all_files = Vec::new();
    if let Ok(entries) = std::fs::read_dir(crates_root) {
        for entry in entries.flatten() {
            collect_rs_files(&entry.path().join("src"), &mut all_files);
        }
    }
    collect_test_only_in_files(&all_files)
}

fn collect_test_only_in_files(files: &[PathBuf]) -> HashSet<PathBuf> {
    let mut test_only: HashSet<PathBuf> = HashSet::new();
    let mut queue: VecDeque<PathBuf> = VecDeque::new();

    for path in files {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        let analysis = analyze_cfg_test(&text);
        if analysis.whole_file_test_only {
            let key = canonical_or_owned(path);
            if test_only.insert(key) {
                queue.push_back(path.clone());
            }
        }
        for m in analysis.cfg_test_out_of_line_mods {
            if let Some(child) = resolve_mod_file(path, &m.name, m.path_attr.as_deref()) {
                let key = canonical_or_owned(&child);
                if test_only.insert(key) {
                    queue.push_back(child);
                }
            }
        }
    }

    // Transitively mark submodules declared inside already-test-only files.
    while let Some(parent) = queue.pop_front() {
        let Ok(text) = std::fs::read_to_string(&parent) else {
            continue;
        };
        for m in find_all_out_of_line_mods(&text) {
            if let Some(child) = resolve_mod_file(&parent, &m.name, m.path_attr.as_deref()) {
                let key = canonical_or_owned(&child);
                if test_only.insert(key) {
                    queue.push_back(child);
                }
            }
        }
    }

    test_only
}

fn resolve_mod_file(parent: &Path, mod_name: &str, path_attr: Option<&str>) -> Option<PathBuf> {
    let parent_dir = parent.parent()?;
    if let Some(explicit) = path_attr {
        let candidate = parent_dir.join(explicit);
        return candidate.is_file().then_some(candidate);
    }
    let file_name = parent.file_name()?.to_str()?;
    let search_dir = if matches!(file_name, "lib.rs" | "main.rs" | "mod.rs") {
        parent_dir.to_path_buf()
    } else {
        parent_dir.join(parent.file_stem()?)
    };
    let direct = search_dir.join(format!("{mod_name}.rs"));
    if direct.is_file() {
        return Some(direct);
    }
    let nested = search_dir.join(mod_name).join("mod.rs");
    if nested.is_file() {
        return Some(nested);
    }
    None
}

fn scan_dir(
    dir: &Path,
    crate_name: &str,
    root: &Path,
    test_only: &HashSet<PathBuf>,
    out: &mut Vec<String>,
    marked: &mut usize,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_dir(&path, crate_name, root, test_only, out, marked);
        } else if path.extension().is_some_and(|e| e == "rs") {
            if test_only.contains(&canonical_or_owned(&path)) {
                continue;
            }
            scan_file(&path, crate_name, root, out, marked);
        }
    }
}

fn scan_file(
    path: &Path,
    crate_name: &str,
    root: &Path,
    out: &mut Vec<String>,
    marked: &mut usize,
) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let rel = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    // Category 3/4/5: whether a `// print-ok:` marker is honoured HERE at all.
    let marker_honoured = OUTPUT_CRATES.contains(&crate_name)
        || REPORT_FILES.contains(&&*rel)
        || HARNESS_FILES.contains(&&*rel);
    scan_text(&text, &rel, crate_name, marker_honoured, out, marked);
}

fn scan_text(
    text: &str,
    rel: &str,
    crate_name: &str,
    marker_honoured: bool,
    out: &mut Vec<String>,
    marked: &mut usize,
) {
    let stripped = strip_cfg_test(text);
    let lines: Vec<&str> = stripped.lines().collect();

    for (i, line) in lines.iter().enumerate() {
        let code = line.trim_start();
        // A doc comment or prose naming a macro is not a call.
        if code.starts_with("//") {
            continue;
        }
        let Some(mac) = MACROS.iter().find(|m| contains_macro_call(code, m)) else {
            continue;
        };
        // The marker may sit on the call's own line, or anywhere in the contiguous `//` comment
        // block directly above it (the reasons run to two or three lines).
        let has_marker = code.contains(MARKER) || {
            let mut j = i;
            let mut found = false;
            while j > 0 {
                let above = lines[j - 1].trim_start();
                if !above.starts_with("//") {
                    break;
                }
                found |= above.contains(MARKER);
                j -= 1;
            }
            found
        };
        if has_marker {
            if marker_honoured {
                *marked += 1;
                continue;
            }
            out.push(format!(
                "{}:{}: `{mac}` carries a `{MARKER}` marker, but {crate_name} is a LIBRARY — the \
                 marker is only honoured in {OUTPUT_CRATES:?} and in this test's REPORT_FILES and \
                 HARNESS_FILES",
                rel,
                i + 1
            ));
            continue;
        }
        out.push(format!("{}:{}: bare `{mac}`", rel, i + 1));
    }
}

/// Blank out every `#[cfg(test)]` / `#[cfg(all(..., test, ...))]` item, statement, field, or
/// block with spaces while preserving `\n`, so line numbers stay exact and production code below
/// out-of-line `#[cfg(test)] mod foo;` or inline `#[cfg(test)]` helpers is still scanned.
fn strip_cfg_test(text: &str) -> String {
    let analysis = analyze_cfg_test(text);
    if analysis.whole_file_test_only {
        return String::new();
    }
    if analysis.skip_spans.is_empty() {
        return text.to_string();
    }
    let mut bytes = text.as_bytes().to_vec();
    let len = bytes.len();
    for (start, end) in analysis.skip_spans {
        for b in &mut bytes[start..end.min(len)] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
    }
    // Every replaced byte is ASCII space; newlines and all untouched UTF-8 spans remain valid.
    String::from_utf8(bytes).expect("blanking ASCII spans preserves UTF-8")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokKind {
    Ident,
    Str,
    Punct,
}

#[derive(Debug, Clone, Copy)]
struct Tok {
    kind: TokKind,
    start: usize,
    end: usize,
}

impl Tok {
    fn text(self, src: &str) -> &str {
        &src[self.start..self.end]
    }
}

struct OutOfLineMod {
    name: String,
    path_attr: Option<String>,
}

struct CfgTestAnalysis {
    whole_file_test_only: bool,
    skip_spans: Vec<(usize, usize)>,
    cfg_test_out_of_line_mods: Vec<OutOfLineMod>,
}

/// Lex Rust enough to locate `#[cfg(...)]` attributes, balanced delimiters, comments, strings, and
/// char literals without being fooled by braces or attributes inside comments or literals.
fn tokenize(src: &str) -> Vec<Tok> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut toks = Vec::new();
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        // Whitespace.
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment.
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment.
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < n && depth > 0 {
                if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Raw string: `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`.
        if let Some(end) = try_lex_raw_string(bytes, i) {
            toks.push(Tok {
                kind: TokKind::Str,
                start: i,
                end,
            });
            i = end;
            continue;
        }
        // Raw identifier: `r#ident`.
        if b == b'r'
            && i + 2 < n
            && bytes[i + 1] == b'#'
            && (bytes[i + 2].is_ascii_alphabetic() || bytes[i + 2] == b'_')
        {
            let start = i;
            i += 2;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok {
                kind: TokKind::Ident,
                start,
                end: i,
            });
            continue;
        }
        // Normal / byte / C string: `"..."`, `b"..."`, `c"..."`.
        if b == b'"' || ((b == b'b' || b == b'c') && i + 1 < n && bytes[i + 1] == b'"') {
            let start = i;
            i += if b == b'"' { 1 } else { 2 };
            while i < n {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(n);
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            toks.push(Tok {
                kind: TokKind::Str,
                start,
                end: i,
            });
            continue;
        }
        // Byte literal: `b'...'`.
        if b == b'b' && i + 1 < n && bytes[i + 1] == b'\'' {
            let start = i;
            i += 2;
            while i < n {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(n);
                } else if bytes[i] == b'\'' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            toks.push(Tok {
                kind: TokKind::Str,
                start,
                end: i,
            });
            continue;
        }
        // Char literal vs lifetime.
        if b == b'\'' {
            let start = i;
            if i + 1 < n && bytes[i + 1] == b'\\' {
                i += 1;
                while i < n && bytes[i] != b'\'' {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(n);
                    } else {
                        i += 1;
                    }
                }
                if i < n {
                    i += 1;
                }
                toks.push(Tok {
                    kind: TokKind::Str,
                    start,
                    end: i,
                });
                continue;
            }
            if let Some(ch) = src[i + 1..].chars().next() {
                let after = i + 1 + ch.len_utf8();
                if after < n && bytes[after] == b'\'' {
                    i = after + 1;
                    toks.push(Tok {
                        kind: TokKind::Str,
                        start,
                        end: i,
                    });
                    continue;
                }
            }
            toks.push(Tok {
                kind: TokKind::Punct,
                start,
                end: i + 1,
            });
            i += 1;
            continue;
        }
        // Identifier or keyword.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok {
                kind: TokKind::Ident,
                start,
                end: i,
            });
            continue;
        }
        // Two-char punctuation needed for match arms (`=>`).
        if b == b'=' && i + 1 < n && bytes[i + 1] == b'>' {
            toks.push(Tok {
                kind: TokKind::Punct,
                start: i,
                end: i + 2,
            });
            i += 2;
            continue;
        }
        // Single-byte punctuation or digit/non-ASCII byte.
        let ch_len = src[i..].chars().next().map_or(1, char::len_utf8);
        toks.push(Tok {
            kind: TokKind::Punct,
            start: i,
            end: i + ch_len,
        });
        i += ch_len;
    }

    toks
}

fn try_lex_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    let mut i = start;
    if bytes[i] == b'b' || bytes[i] == b'c' {
        i += 1;
    }
    if i >= n || bytes[i] != b'r' {
        return None;
    }
    i += 1;
    let mut hashes = 0usize;
    while i < n && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if i >= n || bytes[i] != b'"' {
        return None;
    }
    i += 1;
    while i < n {
        if bytes[i] == b'"' {
            let mut h = 0usize;
            while h < hashes && i + 1 + h < n && bytes[i + 1 + h] == b'#' {
                h += 1;
            }
            if h == hashes {
                return Some(i + 1 + hashes);
            }
        }
        i += 1;
    }
    Some(n)
}

/// Parse an outer (`#[...]`) or inner (`#![...]`) attribute starting at `idx`.
/// Returns `(is_inner, end_exclusive, inner_tokens)`.
fn parse_attr<'a>(toks: &'a [Tok], src: &str, idx: usize) -> Option<(bool, usize, &'a [Tok])> {
    if idx + 1 >= toks.len() || toks[idx].text(src) != "#" {
        return None;
    }
    let (is_inner, bracket) = if toks[idx + 1].text(src) == "[" {
        (false, idx + 1)
    } else if idx + 2 < toks.len()
        && toks[idx + 1].text(src) == "!"
        && toks[idx + 2].text(src) == "["
    {
        (true, idx + 2)
    } else {
        return None;
    };
    let end = skip_balanced(toks, src, bracket, "[", "]");
    let inner_end = end.saturating_sub(1).max(bracket + 1);
    Some((is_inner, end, &toks[bracket + 1..inner_end]))
}

/// True for `cfg(test)` and `cfg(all(..., test, ...))`; false for `cfg(any(test, ...))` and
/// `cfg(not(test))` which compile in non-test builds.
fn is_cfg_test_attr(inner: &[Tok], src: &str) -> bool {
    if inner.len() < 4
        || inner[0].text(src) != "cfg"
        || inner[1].text(src) != "("
        || inner[inner.len() - 1].text(src) != ")"
    {
        return false;
    }
    let args = &inner[2..inner.len() - 1];
    if args.len() == 1 && args[0].text(src) == "test" {
        return true;
    }
    if args.len() >= 4
        && args[0].text(src) == "all"
        && args[1].text(src) == "("
        && args[args.len() - 1].text(src) == ")"
    {
        let mut depth = 0usize;
        let mut cur: Vec<&str> = Vec::new();
        for tok in &args[2..args.len() - 1] {
            let t = tok.text(src);
            if matches!(t, "(" | "[" | "{") {
                depth += 1;
                cur.push(t);
            } else if matches!(t, ")" | "]" | "}") {
                depth = depth.saturating_sub(1);
                cur.push(t);
            } else if t == "," && depth == 0 {
                if cur == ["test"] {
                    return true;
                }
                cur.clear();
            } else {
                cur.push(t);
            }
        }
        return cur == ["test"];
    }
    false
}

/// Extract the string value from `#[path = "..."]`.
fn parse_path_attr(inner: &[Tok], src: &str) -> Option<String> {
    if inner.len() == 3
        && inner[0].text(src) == "path"
        && inner[1].text(src) == "="
        && inner[2].kind == TokKind::Str
    {
        return unquote_str_literal(inner[2].text(src));
    }
    None
}

fn unquote_str_literal(lit: &str) -> Option<String> {
    if let Some(rest) = lit.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Some(rest.to_string());
    }
    if let Some(rest) = lit.strip_prefix('r') {
        let hashes = rest.bytes().take_while(|&b| b == b'#').count();
        let after = &rest[hashes..];
        if let Some(inner) = after.strip_prefix('"') {
            let suffix = format!("\"{}", "#".repeat(hashes));
            if let Some(val) = inner.strip_suffix(&suffix) {
                return Some(val.to_string());
            }
        }
    }
    None
}

fn skip_balanced(toks: &[Tok], src: &str, open_idx: usize, open: &str, close: &str) -> usize {
    let mut depth = 1usize;
    let mut j = open_idx + 1;
    while j < toks.len() && depth > 0 {
        let t = toks[j].text(src);
        if t == open {
            depth += 1;
        } else if t == close {
            depth -= 1;
        }
        j += 1;
    }
    j
}

fn skip_any_delim(toks: &[Tok], src: &str, idx: usize) -> Option<usize> {
    match toks.get(idx)?.text(src) {
        "(" => Some(skip_balanced(toks, src, idx, "(", ")")),
        "[" => Some(skip_balanced(toks, src, idx, "[", "]")),
        "{" => Some(skip_balanced(toks, src, idx, "{", "}")),
        _ => None,
    }
}

/// Skip the single Rust item, statement, field, match arm, or block decorated by the outer
/// `#[cfg(test)]` attribute ending at `idx`. Returns `(end_tok_exclusive, out_of_line_mod)`.
fn skip_decorated(
    toks: &[Tok],
    src: &str,
    idx: usize,
    initial_path: Option<String>,
) -> (usize, Option<OutOfLineMod>) {
    let mut j = idx;
    let mut path_attr = initial_path;
    // Skip any stacked outer attributes between `#[cfg(test)]` and the item.
    while let Some((false, end, inner)) = parse_attr(toks, src, j) {
        if let Some(p) = parse_path_attr(inner, src) {
            path_attr = Some(p);
        }
        j = end;
    }
    if j >= toks.len() {
        return (j, None);
    }

    // Skip visibility and qualifiers to classify the construct.
    let mut k = j;
    while k < toks.len() {
        let t = toks[k].text(src);
        if t == "pub" {
            k += 1;
            if k < toks.len() && toks[k].text(src) == "(" {
                k = skip_balanced(toks, src, k, "(", ")");
            }
        } else if matches!(t, "unsafe" | "async" | "default")
            || (t == "const"
                && k + 1 < toks.len()
                && matches!(toks[k + 1].text(src), "fn" | "unsafe" | "extern"))
        {
            k += 1;
        } else if t == "extern" && k + 1 < toks.len() && toks[k + 1].kind == TokKind::Str {
            // `extern "C" fn ...` or `extern "C" { ... }` — leave `extern` only if `{` follows
            // right after the ABI string; if `fn` follows, skipping lands on `fn`.
            if k + 2 < toks.len() && toks[k + 2].text(src) == "fn" {
                k += 2;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    if k >= toks.len() {
        return (k, None);
    }
    let head = toks[k].text(src);

    // Out-of-line module declaration: `mod foo;`.
    if head == "mod"
        && k + 2 < toks.len()
        && toks[k + 1].kind == TokKind::Ident
        && toks[k + 2].text(src) == ";"
    {
        return (
            k + 3,
            Some(OutOfLineMod {
                name: toks[k + 1].text(src).to_string(),
                path_attr,
            }),
        );
    }

    // Constructs that always terminate at a depth-0 `;` (even when their RHS contains `{ ... }`).
    let is_semicolon_only = matches!(head, "use" | "let" | "const" | "static" | "type")
        || (head == "extern" && k + 1 < toks.len() && toks[k + 1].text(src) == "crate");
    if is_semicolon_only {
        let mut depth = 0usize;
        while k < toks.len() {
            let t = toks[k].text(src);
            if matches!(t, "(" | "[" | "{") {
                depth += 1;
            } else if matches!(t, ")" | "]" | "}") {
                if depth == 0 {
                    return (k, None);
                }
                depth -= 1;
            } else if t == ";" && depth == 0 {
                return (k + 1, None);
            }
            k += 1;
        }
        return (k, None);
    }

    // `if ... { ... } [else if ... { ... }]* [else { ... }]`.
    if head == "if" {
        loop {
            k = skip_cond_and_block(toks, src, k);
            if k < toks.len() && toks[k].text(src) == "else" {
                k += 1;
                continue;
            }
            return (k, None);
        }
    }

    // `while [let ...] ... { ... }`.
    if head == "while" {
        return (skip_cond_and_block(toks, src, k), None);
    }

    // Items / control flow terminated by a depth-0 `{ ... }` block (or `;` for bodyless decls).
    let is_brace_item = matches!(
        head,
        "mod"
            | "fn"
            | "impl"
            | "struct"
            | "enum"
            | "union"
            | "trait"
            | "extern"
            | "macro_rules"
            | "match"
            | "for"
            | "loop"
            | "{"
    );
    if is_brace_item {
        let mut depth = 0usize;
        while k < toks.len() {
            let t = toks[k].text(src);
            if t == "{" && depth == 0 {
                return (skip_balanced(toks, src, k, "{", "}"), None);
            } else if t == ";" && depth == 0 {
                return (k + 1, None);
            } else if matches!(t, "(" | "[" | "{") {
                depth += 1;
            } else if matches!(t, ")" | "]" | "}") {
                if depth == 0 {
                    return (k, None);
                }
                depth -= 1;
            }
            k += 1;
        }
        return (k, None);
    }

    // General case: macro call (`thread_local! { ... }`, `foo!(...);`), struct/enum/literal field
    // (`field: T,`), match arm (`Pat => expr,` or `Pat => { ... }`), or expression statement
    // (`self.x.fetch_add(...);`).
    let mut depth = 0usize;
    let mut saw_arrow = false;
    while k < toks.len() {
        let t = toks[k].text(src);
        if t == "!" && depth == 0 && k + 1 < toks.len() && toks[k + 1].text(src) == "{" {
            return (skip_balanced(toks, src, k + 1, "{", "}"), None);
        }
        if t == "=>" && depth == 0 {
            saw_arrow = true;
        }
        if t == "{" && depth == 0 && saw_arrow {
            let mut end = skip_balanced(toks, src, k, "{", "}");
            if end < toks.len() && toks[end].text(src) == "," {
                end += 1;
            }
            return (end, None);
        }
        if matches!(t, "(" | "[" | "{") {
            depth += 1;
        } else if matches!(t, ")" | "]" | "}") {
            if depth == 0 {
                // Closing delimiter of enclosing struct/match/call when trailing comma was omitted.
                return (k, None);
            }
            depth -= 1;
        } else if matches!(t, ";" | ",") && depth == 0 {
            return (k + 1, None);
        }
        k += 1;
    }
    (k, None)
}

/// Skip an `if`/`while` head (handling `let Pat { ... } = expr` struct patterns) and its `{ ... }`
/// body. Also handles bare `else { ... }` where `toks[start]` is already `{`.
fn skip_cond_and_block(toks: &[Tok], src: &str, start: usize) -> usize {
    let mut k = start;
    if k < toks.len() && toks[k].text(src) == "{" {
        return skip_balanced(toks, src, k, "{", "}");
    }
    let mut depth = 0usize;
    let mut in_let_pattern = false;
    while k < toks.len() {
        let t = toks[k].text(src);
        if depth == 0 && t == "let" {
            in_let_pattern = true;
            k += 1;
            continue;
        }
        if depth == 0 && in_let_pattern && t == "=" {
            in_let_pattern = false;
            k += 1;
            continue;
        }
        if t == "{" && depth == 0 && !in_let_pattern {
            return skip_balanced(toks, src, k, "{", "}");
        }
        if matches!(t, "(" | "[" | "{") {
            depth += 1;
        } else if matches!(t, ")" | "]" | "}") {
            depth = depth.saturating_sub(1);
        }
        k += 1;
    }
    k
}

fn analyze_cfg_test(src: &str) -> CfgTestAnalysis {
    let toks = tokenize(src);
    let mut skip_spans = Vec::new();
    let mut cfg_test_out_of_line_mods = Vec::new();
    let mut brace_depth = 0usize;
    let mut pending_path: Option<String> = None;
    let mut i = 0usize;

    while i < toks.len() {
        if let Some((is_inner, attr_end, inner)) = parse_attr(&toks, src, i) {
            if is_cfg_test_attr(inner, src) {
                if is_inner {
                    if brace_depth == 0 {
                        return CfgTestAnalysis {
                            whole_file_test_only: true,
                            skip_spans: Vec::new(),
                            cfg_test_out_of_line_mods: Vec::new(),
                        };
                    }
                    // Inner `#![cfg(test)]` inside a module or block: skip only up to the
                    // enclosing closing `}` so production code after that block is still scanned.
                    let mut depth = 0usize;
                    let mut j = attr_end;
                    while j < toks.len() {
                        let t = toks[j].text(src);
                        if t == "{" {
                            depth += 1;
                        } else if t == "}" {
                            if depth == 0 {
                                break;
                            }
                            depth -= 1;
                        }
                        j += 1;
                    }
                    let span_end = if j < toks.len() {
                        toks[j].start
                    } else {
                        src.len()
                    };
                    skip_spans.push((toks[i].start, span_end));
                    pending_path = None;
                    i = j;
                    continue;
                }
                let (item_end, out_mod) = skip_decorated(&toks, src, attr_end, pending_path.take());
                if item_end > i {
                    skip_spans.push((toks[i].start, toks[item_end - 1].end));
                }
                if let Some(m) = out_mod {
                    cfg_test_out_of_line_mods.push(m);
                }
                i = item_end;
                continue;
            }
            if !is_inner {
                if let Some(p) = parse_path_attr(inner, src) {
                    pending_path = Some(p);
                }
            }
            i = attr_end;
            continue;
        }
        pending_path = None;
        let t = toks[i].text(src);
        if t == "{" {
            brace_depth += 1;
        } else if t == "}" {
            brace_depth = brace_depth.saturating_sub(1);
        }
        i += 1;
    }

    CfgTestAnalysis {
        whole_file_test_only: false,
        skip_spans,
        cfg_test_out_of_line_mods,
    }
}

/// Find every top-level out-of-line `mod <name>;` declaration in a test-only file so its
/// submodules are marked test-only too.
fn find_all_out_of_line_mods(src: &str) -> Vec<OutOfLineMod> {
    let toks = tokenize(src);
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut pending_path: Option<String> = None;

    while i < toks.len() {
        if let Some((is_inner, attr_end, inner)) = parse_attr(&toks, src, i) {
            if !is_inner {
                if let Some(p) = parse_path_attr(inner, src) {
                    pending_path = Some(p);
                }
            }
            i = attr_end;
            continue;
        }
        let t = toks[i].text(src);
        if t == "pub" {
            i += 1;
            if i < toks.len() && toks[i].text(src) == "(" {
                i = skip_balanced(&toks, src, i, "(", ")");
            }
            continue;
        }
        if t == "mod"
            && i + 2 < toks.len()
            && toks[i + 1].kind == TokKind::Ident
            && toks[i + 2].text(src) == ";"
        {
            out.push(OutOfLineMod {
                name: toks[i + 1].text(src).to_string(),
                path_attr: pending_path.take(),
            });
            i += 3;
            continue;
        }
        pending_path = None;
        if let Some(next) = skip_any_delim(&toks, src, i) {
            i = next;
        } else {
            i += 1;
        }
    }
    out
}

/// `mac` appears as a macro CALL, not as the tail of a longer name (`println!` inside `eprintln!`,
/// or a hypothetical `my_print!`). The char before must not be an identifier char.
fn contains_macro_call(code: &str, mac: &str) -> bool {
    let bytes = code.as_bytes();
    let mut from = 0;
    while let Some(rel) = code[from..].find(mac) {
        let at = from + rel;
        let ok = at == 0 || {
            let p = bytes[at - 1];
            !(p.is_ascii_alphanumeric() || p == b'_')
        };
        if ok {
            return true;
        }
        from = at + 1;
    }
    false
}

#[test]
fn bare_print_after_out_of_line_cfg_test_mod_is_caught() {
    let src = "\
#[cfg(test)]
mod external_tests;

pub fn prod() {
    eprintln!(\"oops\");
}
";
    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_text(
        src,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders, vec!["demo/src/lib.rs:5: bare `eprintln!`"]);
}

#[test]
fn bare_print_after_closed_inline_cfg_test_mod_is_caught() {
    let src = "\
#[cfg(test)]
mod inline_tests {
    fn ok() {
        eprintln!(\"allowed inside test module\");
    }
}

pub fn prod() {
    eprintln!(\"oops after inline test module\");
}
";
    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_text(
        src,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders, vec!["demo/src/lib.rs:9: bare `eprintln!`"]);
}

#[test]
fn bare_print_inside_cfg_test_items_is_allowed_while_following_prod_code_is_scanned() {
    let src = "\
#[cfg(test)]
mod inline_tests {
    fn tricky_braces() {
        let _s = \"}\";
        let _r = r#\"}\"#;
        let _c = '}';
        // }
        /* } /* } */ */
        eprintln!(\"allowed in test mod\");
    }
}

#[cfg(test)]
fn helper() {
    println!(\"allowed in test helper\");
}

#[cfg(all(test, unix))]
fn unix_helper() {
    eprint!(\"allowed in cfg(all(test, ...))\");
}

struct S {
    #[cfg(test)]
    test_only: usize,
    prod: usize,
}

fn prod_with_test_stmt(x: Option<usize>) {
    #[cfg(test)]
    if let Some(v) = x {
        eprintln!(\"debug {v}\");
    } else {
        eprintln!(\"none\");
    }
    let _ = x;
}
";
    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_text(
        src,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert!(offenders.is_empty(), "{offenders:?}");

    // Production code after those skipped items is still scanned.
    let with_prod_print = format!("{src}\nfn tail() {{ println!(\"leak\"); }}\n");
    scan_text(
        &with_prod_print,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders.len(), 1, "{offenders:?}");
    assert!(offenders[0].contains("bare `println!`"), "{offenders:?}");
}

#[test]
fn cfg_any_test_and_cfg_not_test_are_still_scanned() {
    let src = "\
#[cfg(any(test, target_os = \"macos\"))]
fn macos_or_test() {
    eprintln!(\"compiles in non-test builds\");
}

#[cfg(not(test))]
fn prod_only() {
    println!(\"compiles in non-test builds\");
}
";
    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_text(
        src,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(
        offenders,
        vec![
            "demo/src/lib.rs:3: bare `eprintln!`",
            "demo/src/lib.rs:8: bare `println!`",
        ]
    );
}

#[test]
fn out_of_line_cfg_test_mod_files_are_skipped_transitively() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("demo/src");
    std::fs::create_dir_all(src.join("suite")).unwrap();
    let lib = src.join("lib.rs");
    let suite_mod = src.join("suite/mod.rs");
    let suite_sub = src.join("suite/sub.rs");
    std::fs::write(
        &lib,
        "#[cfg(test)]\nmod suite;\npub fn prod() {\n    eprintln!(\"oops\");\n}\n",
    )
    .unwrap();
    std::fs::write(&suite_mod, "mod sub;\nfn m() { eprintln!(\"ok\"); }\n").unwrap();
    std::fs::write(&suite_sub, "fn s() { println!(\"ok\"); }\n").unwrap();

    let test_only = collect_test_only_files(dir.path());
    assert!(!test_only.contains(&canonical_or_owned(&lib)));
    assert!(test_only.contains(&canonical_or_owned(&suite_mod)));
    assert!(test_only.contains(&canonical_or_owned(&suite_sub)));

    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_dir(
        &src,
        "demo",
        dir.path(),
        &test_only,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders, vec!["demo/src/lib.rs:4: bare `eprintln!`"]);
}

#[test]
fn escaped_char_and_byte_literals_do_not_corrupt_tokenization() {
    let src = "\
pub fn before(c: char, b: u8) -> bool {
    let _bs = '\\\\';
    let _sq = '\\'';
    let _bbs = b'\\\\';
    let _bsq = b'\\'';
    matches!(c, '\\'' | '}') && b == b'\\\\'
}

#[cfg(test)]
mod tests {
    fn t(c: char, b: u8) {
        let _ = ('\\\\', '\\'', b'\\\\', b'\\'');
        let _ = matches!(c, '\\'' | '}');
        let _ = b;
        eprintln!(\"allowed inside tests\");
    }
}

pub fn after() {
    eprintln!(\"must still be caught after escaped char literals\");
}
";
    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_text(
        src,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders, vec!["demo/src/lib.rs:20: bare `eprintln!`"]);
}

#[test]
fn cfg_test_macro_rules_does_not_swallow_following_prod_code() {
    let src = "\
#[cfg(test)]
macro_rules! test_log {
    ($($t:tt)*) => {
        eprintln!($($t)*);
    };
}

pub fn prod() {
    eprintln!(\"must still be caught after cfg(test) macro_rules\");
}
";
    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_text(
        src,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders, vec!["demo/src/lib.rs:9: bare `eprintln!`"]);
}

#[test]
fn inner_cfg_test_inside_inline_module_does_not_skip_rest_of_file() {
    let src = "\
mod tests {
    #![cfg(test)]
    fn t() {
        eprintln!(\"ok\");
    }
}

pub fn prod() {
    eprintln!(\"leak\");
}
";
    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_text(
        src,
        "demo/src/lib.rs",
        "demo",
        false,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders, vec!["demo/src/lib.rs:9: bare `eprintln!`"]);
}

#[test]
fn path_attr_before_cfg_test_resolves_out_of_line_test_module() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("demo/src");
    std::fs::create_dir_all(&src).unwrap();
    let lib = src.join("lib.rs");
    let alt = src.join("alt_suite.rs");
    std::fs::write(
        &lib,
        "#[path = \"alt_suite.rs\"]\n#[cfg(test)]\nmod suite;\npub fn prod() {\n    eprintln!(\"oops\");\n}\n",
    )
    .unwrap();
    std::fs::write(&alt, "fn t() { eprintln!(\"ok\"); }\n").unwrap();

    let test_only = collect_test_only_files(dir.path());
    assert!(!test_only.contains(&canonical_or_owned(&lib)));
    assert!(test_only.contains(&canonical_or_owned(&alt)));

    let mut offenders = Vec::new();
    let mut marked = 0;
    scan_dir(
        &src,
        "demo",
        dir.path(),
        &test_only,
        &mut offenders,
        &mut marked,
    );
    assert_eq!(offenders, vec!["demo/src/lib.rs:5: bare `eprintln!`"]);
}
