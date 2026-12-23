//! Which source files are compiled only under `cfg(test)`, read from the declarations that name
//! them, for every source scanner that must skip test code (`no_platform_libm`, `no_bare_print`,
//! the oracle's reference-path guard in `infr-llama`).
//!
//! This is a plain source file, included by `#[path]` where it is used, so it depends on nothing
//! but `std`. Its own tests are `tests/test_only_files.rs`, which run once for all the includers.
//!
//! A file is test-only when
//! - it holds an inner `#![cfg(test)]` outside any inline module, or
//! - a `#[cfg(test)]` (or `#[cfg(all(.., test, ..))]`) attribute sits on the `mod x;` that names
//!   it, or on an inline module or item around that declaration, or
//! - a test-only file declares it with `mod x;`, whatever attributes that has.
//!
//! `#[cfg(any(test, ..))]` and `#[cfg(not(test))]` also compile outside tests, so they do not
//! count. A declaration resolves as the Rust reference says: `#[path = ".."]` is relative to the
//! declaring file's directory when the declaration is not inside an inline `mod { }` block;
//! otherwise the file is `<base>/<inline modules>/x.rs` or `x/mod.rs`, where `<base>` is the
//! declaring file's directory for `lib.rs`, `main.rs`, `mod.rs` and any file a `#[path]` loaded
//! (as rustc treats it), and `<dir>/<stem>` for any other file. Paths are folded lexically
//! (`.` and `..` removed, no symlinks followed), so give it paths built the way the scanner builds
//! them: it returns them in the same form.
//!
//! Not handled: a `#[path]` on an inline module itself (`#[path = "d"] mod m { mod x; }`, which
//! moves the module's directory), and a file loaded through a `#[path]` inside an inline module
//! (its own submodules are looked up by name). The wrong lookup usually names a file that does not
//! exist, so the file is scanned rather than skipped. Nothing in the tree uses either.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};

#[path = "blank_code.rs"]
pub mod blank_code;

/// A `mod name;` declaration.
struct Decl {
    name: String,
    /// The `#[path = ".."]` string, if any.
    path: Option<String>,
    /// Under a `cfg(test)` attribute, directly or through an enclosing inline module or item.
    test: bool,
    /// The inline modules the declaration sits in, outermost first.
    inline: Vec<String>,
}

/// The declarations of one source file.
#[derive(Default)]
struct Parsed {
    /// An inner `#![cfg(test)]` at the top level of the file.
    whole_file: bool,
    decls: Vec<Decl>,
}

/// The files among `files`, and the files they name, that only exist under `cfg(test)`. `files`
/// should be every source file of the tree, so that a file a `#[path]` loads is known to be one.
pub fn test_only_files(files: &[PathBuf]) -> HashSet<PathBuf> {
    let mut parsed: HashMap<PathBuf, Parsed> = files
        .iter()
        .filter_map(|f| Some((f.clone(), parse(&std::fs::read_to_string(f).ok()?))))
        .collect();
    // A file a `#[path]` loads owns its directory, whoever it is and whatever it is named.
    let path_loaded: HashSet<PathBuf> = parsed
        .iter()
        .flat_map(|(file, p)| {
            p.decls
                .iter()
                .filter_map(|d| path_file(file, d, &HashSet::new()).filter(|f| f.is_file()))
        })
        .collect();

    let mut test_only = HashSet::new();
    let mut queue = VecDeque::new();
    let add = |file: PathBuf, test_only: &mut HashSet<PathBuf>, queue: &mut VecDeque<PathBuf>| {
        if test_only.insert(file.clone()) {
            queue.push_back(file);
        }
    };
    for (file, p) in &parsed {
        if p.whole_file {
            add(file.clone(), &mut test_only, &mut queue);
        }
        for d in p.decls.iter().filter(|d| d.test) {
            if let Some(f) = resolve(file, d, &path_loaded) {
                add(f, &mut test_only, &mut queue);
            }
        }
    }
    // Everything a test-only file declares is test-only too.
    while let Some(file) = queue.pop_front() {
        if !parsed.contains_key(&file) {
            let Ok(text) = std::fs::read_to_string(&file) else {
                continue;
            };
            parsed.insert(file.clone(), parse(&text));
        }
        for d in &parsed[&file].decls {
            if let Some(f) = resolve(&file, d, &path_loaded) {
                add(f, &mut test_only, &mut queue);
            }
        }
    }
    test_only
}

/// The file `d` names by `#[path]`, if it has one and sits outside an inline module.
fn path_file(decl_file: &Path, d: &Decl, path_loaded: &HashSet<PathBuf>) -> Option<PathBuf> {
    let path = d.path.as_deref()?;
    let base = if d.inline.is_empty() {
        decl_file.parent()?.to_path_buf()
    } else {
        module_dir(decl_file, path_loaded).join(d.inline.join("/"))
    };
    Some(fold_dots(&base.join(path)))
}

/// The existing file `d` in `decl_file` names.
fn resolve(decl_file: &Path, d: &Decl, path_loaded: &HashSet<PathBuf>) -> Option<PathBuf> {
    if d.path.is_some() {
        return path_file(decl_file, d, path_loaded).filter(|f| f.is_file());
    }
    let dir = module_dir(decl_file, path_loaded).join(d.inline.join("/"));
    let direct = fold_dots(&dir.join(format!("{}.rs", d.name)));
    if direct.is_file() {
        return Some(direct);
    }
    let nested = fold_dots(&dir.join(&d.name).join("mod.rs"));
    nested.is_file().then_some(nested)
}

/// The directory the modules declared in `file` live in.
fn module_dir(file: &Path, path_loaded: &HashSet<PathBuf>) -> PathBuf {
    let dir = file.parent().unwrap_or_else(|| Path::new(""));
    let stem = file.file_stem().map(|s| s.to_string_lossy());
    if path_loaded.contains(file) || matches!(stem.as_deref(), Some("lib" | "main" | "mod")) {
        dir.to_path_buf()
    } else {
        dir.join(stem.as_deref().unwrap_or(""))
    }
}

/// `path` with its `.` and `..` components folded away, without touching the filesystem.
fn fold_dots(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir if out.file_name().is_some() => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}

/// One open `{`: the inline module it opens, if it is one, and whether it is under `cfg(test)`.
struct Block {
    module: Option<String>,
    test: bool,
}

/// The `mod name;` declarations of `text`, and whether the whole file is `cfg(test)`.
fn parse(text: &str) -> Parsed {
    // One space per byte, so an offset in `code` is the same offset in `text`.
    let code = blank_code::blank_comments_and_literals(text);
    let b = code.as_bytes();
    let mut out = Parsed::default();
    let mut stack: Vec<Block> = Vec::new();
    let mut pending_test = false;
    let mut pending_path: Option<String> = None;
    let mut groups = 0usize;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'#' => {
                let inner = b.get(i + 1) == Some(&b'!');
                let open = skip_ws(b, i + 1 + usize::from(inner));
                if b.get(open) != Some(&b'[') {
                    i += 1;
                    continue;
                }
                let close = matching_bracket(b, open).unwrap_or(b.len() - 1);
                let compact: String = code[open + 1..close]
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect();
                if is_cfg_test(&compact) {
                    if !inner {
                        pending_test = true;
                    } else if let Some(top) = stack.last_mut() {
                        top.test = true;
                    } else {
                        out.whole_file = true;
                    }
                } else if !inner && compact.starts_with("path=") {
                    pending_path = string_in(&text[open + 1..close]);
                }
                i = close + 1;
            }
            b'{' => {
                stack.push(Block {
                    module: None,
                    test: pending_test || stack.last().is_some_and(|t| t.test),
                });
                pending_test = false;
                pending_path = None;
                i += 1;
            }
            b'}' => {
                stack.pop();
                pending_test = false;
                pending_path = None;
                i += 1;
            }
            b'(' | b'[' => {
                groups += 1;
                i += 1;
            }
            b')' | b']' => {
                groups = groups.saturating_sub(1);
                i += 1;
            }
            b';' => {
                pending_test = false;
                pending_path = None;
                i += 1;
            }
            b',' => {
                if groups == 0 {
                    pending_test = false;
                    pending_path = None;
                }
                i += 1;
            }
            c if is_ident_start(c) => {
                let end = ident_end(b, i);
                let macro_variable = i > 0 && b[i - 1] == b'$';
                if &code[i..end] == "mod" && !macro_variable {
                    let name_at = skip_ws(b, end);
                    let name_end = ident_end(b, name_at);
                    let after = skip_ws(b, name_end);
                    if name_end > name_at && is_ident_start(b[name_at]) {
                        let name = code[name_at..name_end].to_string();
                        let test = pending_test || stack.last().is_some_and(|t| t.test);
                        match b.get(after) {
                            Some(b';') => {
                                out.decls.push(Decl {
                                    name,
                                    path: pending_path.take(),
                                    test,
                                    inline: stack.iter().filter_map(|s| s.module.clone()).collect(),
                                });
                                pending_test = false;
                                i = after + 1;
                                continue;
                            }
                            Some(b'{') => {
                                stack.push(Block {
                                    module: Some(name),
                                    test,
                                });
                                pending_test = false;
                                pending_path = None;
                                i = after + 1;
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                i = end;
            }
            _ => i += 1,
        }
    }
    out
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

/// The text between the first two double quotes of `attr`.
fn string_in(attr: &str) -> Option<String> {
    let from = attr.find('"')? + 1;
    let len = attr[from..].find('"')?;
    Some(attr[from..from + len].to_string())
}

/// The index of the `]` closing the `[` at `open`.
fn matching_bracket(b: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (k, &c) in b.iter().enumerate().skip(open) {
        match c {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(k);
                }
            }
            _ => {}
        }
    }
    None
}

fn skip_ws(b: &[u8], mut k: usize) -> usize {
    while k < b.len() && b[k].is_ascii_whitespace() {
        k += 1;
    }
    k
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

/// The index just past the identifier characters starting at `k`.
fn ident_end(b: &[u8], mut k: usize) -> usize {
    while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
        k += 1;
    }
    k
}
