//! **No environment mutation in production code.** Mutating the process environment
//! (`std::env::set_var` / `std::env::remove_var`) races any C library reading it outside `std`'s
//! private lock — in particular `infr_plat::localtime::strftime_local`, which reads `TZ` through
//! `localtime_r` / `localtime_s`. Values are passed across APIs (e.g. `Config`,
//! `rayon::ThreadPoolBuilder::build_global`, `infr_prof_rt::set_profile_out`), never written back
//! into the environment.
//!
//! **What it scans:** the production source of every workspace crate — `crates/<crate>/src/**` —
//! minus `#[cfg(test)]` code: each `#[cfg(test)]` / `#[cfg(all(.., test, ..))]` element and every
//! file declared under one (via `scan_support/test_only.rs`). Comments and string/char literals
//! are blanked before scanning.
//!
//! **What counts as a mutation**, for `set_var` and `remove_var`:
//! - a path ending in `::set_var` or `::remove_var` (spaces allowed around `::`), which catches
//!   `std::env::set_var(...)`, `env::remove_var(...)`, `use std::env::set_var;`, and function
//!   pointers;
//! - a bare call `set_var(` or `remove_var(` (spaces allowed before `(`) not preceded by `.`,
//!   which catches an already-imported call while ignoring a method `map.set_var(...)`.
//!
//! **No exceptions.** Integration tests under `tests/` and `#[cfg(test)]` code are outside the
//! scan; production `src/` has zero calls.

use std::path::{Path, PathBuf};

#[path = "scan_support/test_only.rs"]
mod test_only;

use test_only::blank_code::blank_comments_and_literals;

/// The `std::env` functions that mutate the process environment.
const FORBIDDEN: &[&str] = &["set_var", "remove_var"];

#[test]
fn no_env_mutation_in_production_code() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .to_path_buf();
    let report = scan(&crates);
    // The scan must have RUN: a moved `crates/` would otherwise pass with nothing scanned.
    assert!(
        report.scanned >= 100,
        "scanned only {} production files; the scanner matches nothing",
        report.scanned
    );
    assert!(
        report.offenders.is_empty(),
        "production code must not mutate the process environment (`set_var` / `remove_var` races \
         C library reads such as `infr_plat::localtime::strftime_local`; pass values explicitly \
         instead):\n{}",
        report.offenders.join("\n")
    );
}

/// What a scan of a `crates/` directory found.
struct Report {
    scanned: usize,
    offenders: Vec<String>,
}

/// Scan `crates/<crate>/src/**` under `crates`.
fn scan(crates: &Path) -> Report {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(crates).expect("read crates/").flatten() {
        let src = entry.path().join("src");
        if src.is_dir() {
            collect_rs(&src, &mut files);
        }
    }
    let test_files = test_only::test_only_files(&files);
    let mut offenders = Vec::new();
    let mut scanned = 0usize;
    for path in &files {
        if test_files.contains(path) {
            continue;
        }
        scanned += 1;
        let rel = path
            .strip_prefix(crates)
            .expect("path under crates/")
            .to_string_lossy()
            .replace('\\', "/");
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        offenders.append(&mut Source::parse(&text).check(&rel));
    }
    offenders.sort();
    Report { scanned, offenders }
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// A source file split into its production code (comments and literals blanked, `#[cfg(test)]`
/// elements removed, line structure kept).
struct Source {
    code: Vec<String>,
}

impl Source {
    fn parse(text: &str) -> Self {
        let blank = blank_comments_and_literals(text);
        let code = remove_cfg_test_items(&blank);
        Self {
            code: code.lines().map(str::to_owned).collect(),
        }
    }

    /// `(line, name)` of every forbidden `set_var` / `remove_var` reference, in order.
    fn calls(&self) -> Vec<(usize, &'static str)> {
        let mut out = Vec::new();
        for (i, line) in self.code.iter().enumerate() {
            let b = line.as_bytes();
            let mut k = 0;
            while k < b.len() {
                if let Some((name, end)) = forbidden_at(b, k) {
                    out.push((i, name));
                    k = end;
                } else {
                    k += 1;
                }
            }
        }
        out
    }

    /// One diagnostic per forbidden reference.
    fn check(&self, rel: &str) -> Vec<String> {
        self.calls()
            .into_iter()
            .map(|(line, name)| format!("{rel}:{}: `{name}`", line + 1))
            .collect()
    }
}

/// If a forbidden `set_var` / `remove_var` reference starts at byte `k` of a code line, return
/// its name and the byte offset just past the identifier.
fn forbidden_at(b: &[u8], k: usize) -> Option<(&'static str, usize)> {
    if k > 0 && is_ident(b[k - 1]) {
        return None;
    }
    let (ident, end) = ident_at(b, k)?;
    let &name = FORBIDDEN.iter().find(|&&f| f == ident)?;

    let before = skip_ws_back(b, k);
    let path_qualified = before >= 2 && b[before - 2] == b':' && b[before - 1] == b':';
    if path_qualified {
        return Some((name, end));
    }

    let method_call = before > 0 && b[before - 1] == b'.';
    if method_call {
        return None;
    }

    let after = skip_ws(b, end);
    if b.get(after) == Some(&b'(') {
        return Some((name, end));
    }
    None
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

fn skip_ws(b: &[u8], mut k: usize) -> usize {
    while k < b.len() && b[k].is_ascii_whitespace() {
        k += 1;
    }
    k
}

/// The index after skipping whitespace backwards from just before `k`.
fn skip_ws_back(b: &[u8], mut k: usize) -> usize {
    while k > 0 && b[k - 1].is_ascii_whitespace() {
        k -= 1;
    }
    k
}

/// The identifier starting at `k`, and the index after it.
fn ident_at(b: &[u8], k: usize) -> Option<(&str, usize)> {
    let mut e = k;
    while e < b.len() && is_ident(b[e]) {
        e += 1;
    }
    (e > k && !b[k].is_ascii_digit()).then(|| (std::str::from_utf8(&b[k..e]).unwrap(), e))
}

/// Item keywords whose item ends at its body's closing brace (or a `;` before any body).
const BRACE_ITEMS: &[&str] = &[
    "fn",
    "mod",
    "impl",
    "struct",
    "enum",
    "union",
    "trait",
    "extern",
    "macro_rules",
];
/// Item and statement keywords that end at a `;`.
const SEMI_ITEMS: &[&str] = &["const", "static", "use", "type", "let"];
/// Words that may precede an item keyword.
const QUALIFIERS: &[&str] = &["pub", "unsafe", "async", "default", "const"];

/// `code` (a source with comments and literals blanked) with every `#[cfg(test)]` (and
/// `#[cfg(all(.., test, ..))]`) element blanked. Out-of-line `#[cfg(test)] mod x;` files are
/// `test_only`'s business.
fn remove_cfg_test_items(code: &str) -> String {
    let mut b: Vec<u8> = code.as_bytes().to_vec();
    let mut i = 0;
    while i < b.len() {
        let Some(end) = match_cfg_test(&b, i) else {
            i += 1;
            continue;
        };
        // Further attributes on the same element.
        let mut k = skip_ws(&b, end);
        while k < b.len() && b[k] == b'#' {
            let close = matching(&b, skip_ws(&b, k + 1)).map_or(b.len(), |e| e + 1);
            k = skip_ws(&b, close);
        }
        let stop = element_end(&b, k);
        for ch in &mut b[i..stop] {
            if *ch != b'\n' {
                *ch = b' ';
            }
        }
        i = stop;
    }
    String::from_utf8(b).unwrap()
}

/// The identifiers at the start of an element, past `pub(...)`, until the first non-identifier.
fn leading_words(b: &[u8], mut k: usize) -> Vec<String> {
    let mut out = Vec::new();
    loop {
        k = skip_ws(b, k);
        let Some((w, e)) = ident_at(b, k) else {
            break;
        };
        out.push(w.to_string());
        k = skip_ws(b, e);
        if w == "pub" && k < b.len() && b[k] == b'(' {
            k = matching(b, k).map_or(b.len(), |e| e + 1);
        }
        if out.len() > 6 {
            break;
        }
    }
    out
}

/// The index just past the element starting at `k`.
fn element_end(b: &[u8], k: usize) -> usize {
    if k >= b.len() {
        return b.len();
    }
    if b[k] == b'{' {
        return matching(b, k).map_or(b.len(), |e| e + 1);
    }
    let words = leading_words(b, k);
    let kw = words
        .iter()
        .find(|w| !QUALIFIERS.contains(&w.as_str()))
        .map(String::as_str);
    let first = words.first().map(String::as_str);
    if kw.is_some_and(|w| BRACE_ITEMS.contains(&w)) {
        let mut j = k;
        while j < b.len() {
            match b[j] {
                b'(' | b'[' => j = matching(b, j).map_or(b.len(), |e| e + 1),
                b';' => return j + 1,
                b'{' => return matching(b, j).map_or(b.len(), |e| e + 1),
                _ => j += 1,
            }
        }
        return b.len();
    }
    if kw.is_some_and(|w| SEMI_ITEMS.contains(&w)) || first == Some("const") {
        let mut j = k;
        while j < b.len() {
            match b[j] {
                b'(' | b'[' | b'{' => j = matching(b, j).map_or(b.len(), |e| e + 1),
                b';' => return j + 1,
                _ => j += 1,
            }
        }
        return b.len();
    }
    let mut j = k;
    while j < b.len() {
        match b[j] {
            b'(' | b'[' | b'{' => j = matching(b, j).map_or(b.len(), |e| e + 1),
            b')' | b']' | b'}' => return j,
            b',' | b';' => return j + 1,
            b'=' if b.get(j + 1) == Some(&b'>') => {
                let body = skip_ws(b, j + 2);
                if body < b.len() && b[body] == b'{' {
                    let close = matching(b, body).map_or(b.len(), |e| e + 1);
                    let after = skip_ws(b, close);
                    return if after < b.len() && b[after] == b',' {
                        after + 1
                    } else {
                        close
                    };
                }
                j += 2;
            }
            _ => j += 1,
        }
    }
    b.len()
}

/// The index of the bracket closing the one at `open` (any of `()[]{}`), if any.
fn matching(b: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (j, &c) in b.iter().enumerate().skip(open) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(j);
                }
            }
            _ => {}
        }
    }
    None
}

/// If `#[cfg(test)]` or `#[cfg(all(.., test, ..))]` starts at `i`, the index after `]`.
fn match_cfg_test(b: &[u8], i: usize) -> Option<usize> {
    if b[i] != b'#' || b.get(i + 1) == Some(&b'!') {
        return None;
    }
    let open = skip_ws(b, i + 1);
    if b.get(open) != Some(&b'[') {
        return None;
    }
    let close = matching(b, open)?;
    let compact: String = std::str::from_utf8(&b[open + 1..close])
        .ok()?
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    is_cfg_test(&compact).then_some(close + 1)
}

/// `cfg(test)` or `cfg(all(.., test, ..))`, whitespace removed.
fn is_cfg_test(compact: &str) -> bool {
    if compact == "cfg(test)" {
        return true;
    }
    let Some(args) = compact
        .strip_prefix("cfg(all(")
        .and_then(|a| a.strip_suffix("))"))
    else {
        return false;
    };
    let mut depth = 0usize;
    let mut start = 0;
    let mut elements = Vec::new();
    for (k, c) in args.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                elements.push(&args[start..k]);
                start = k + 1;
            }
            _ => {}
        }
    }
    elements.push(&args[start..]);
    elements.contains(&"test")
}

// ── the scanner's own tests ──────────────────────────────────────────────────────────────────

#[test]
fn the_detector_catches_env_mutations_and_ignores_comments_strings_and_tests() {
    let text = r##"
use std::env::set_var;
fn a() {
    unsafe { std::env::set_var("K", "V"); }
    unsafe { env::remove_var("K"); }
    unsafe { set_var("K", "V"); }
    unsafe { remove_var("K"); }
}
// std::env::set_var("K", "V") in a comment
/* remove_var("K") in a block comment */
fn b() -> &'static str { "std::env::set_var(\"K\", \"V\")" }
fn c(m: &mut Map) {
    my_set_var("K", "V");
    m.set_var("K", "V");
    m.remove_var("K");
}
#[cfg(test)]
mod tests {
    fn t() {
        unsafe { std::env::set_var("K", "V"); }
        unsafe { std::env::remove_var("K"); }
    }
}
#[cfg(all(unix, test))]
fn unix_test_helper() {
    unsafe { std::env::set_var("K", "V"); }
}
#[cfg(any(test, unix))]
fn compiled_in_prod() {
    unsafe { std::env::remove_var("K"); }
}
"##;
    let src = Source::parse(text);
    let names: Vec<&str> = src.calls().iter().map(|c| c.1).collect();
    assert_eq!(
        names,
        [
            "set_var",
            "set_var",
            "remove_var",
            "set_var",
            "remove_var",
            "remove_var"
        ]
    );
}
