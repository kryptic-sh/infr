//! Source scanner for `tests::every_config_key_has_a_reader`: collects production dotted field
//! reads and helper method calls across `crates/*/src/`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[path = "../../tests/scan_support/test_only.rs"]
mod test_only;

use test_only::blank_code::blank_comments_and_literals;

pub(super) struct WorkspaceReads {
    pub(super) per_crate_reads: HashMap<String, HashSet<String>>,
    pub(super) all_reads: HashSet<String>,
    pub(super) all_methods: HashSet<String>,
    pub(super) config_reads: HashSet<String>,
}

pub(super) fn scan_workspace_readers(crates: &Path) -> WorkspaceReads {
    const CONFIG_INFRA: &[&str] = &[
        "partial.rs",
        "env.rs",
        "file.rs",
        "cli.rs",
        "load.rs",
        "manifest.rs",
    ];

    let mut crate_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        let src = dir.join("src");
        let Some(crate_name) = dir.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        // `infr-testkit` is `[dev-dependencies]`-only; its reads must not mask dead production
        // config fields.
        if crate_name == "infr-testkit" || !src.is_dir() {
            continue;
        }
        collect_rs_files(&src, crate_name, &mut crate_files);
    }

    let all_paths: Vec<PathBuf> = crate_files.iter().map(|(_, p)| p.clone()).collect();
    let test_only = test_only::test_only_files(&all_paths);

    let config_rs = crates.join("infr-core").join("src").join("config.rs");
    let config_dir = crates.join("infr-core").join("src").join("config");

    let mut per_crate_reads: HashMap<String, HashSet<String>> = HashMap::new();
    let mut all_reads: HashSet<String> = HashSet::new();
    let mut all_methods: HashSet<String> = HashSet::new();
    let mut config_reads: HashSet<String> = HashSet::new();
    let mut ignored_methods: HashSet<String> = HashSet::new();

    for (crate_name, path) in crate_files {
        if test_only.contains(&path) || path == config_rs {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let stripped = strip_cfg_test_mods(blank_comments_and_literals(&text).as_bytes());
        if path.starts_with(&config_dir) {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !CONFIG_INFRA.contains(&name) {
                scan_member_accesses(&stripped, &mut config_reads, &mut ignored_methods);
            }
        } else {
            let crate_reads = per_crate_reads.entry(crate_name).or_default();
            scan_member_accesses(&stripped, crate_reads, &mut all_methods);
        }
    }

    for reads in per_crate_reads.values() {
        all_reads.extend(reads.iter().cloned());
    }

    WorkspaceReads {
        per_crate_reads,
        all_reads,
        all_methods,
        config_reads,
    }
}

fn collect_rs_files(dir: &Path, crate_name: &str, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, crate_name, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push((crate_name.to_string(), path));
        }
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// Starting right after `open`, advance past its matching `close` (handling nesting).
fn skip_balanced(bytes: &[u8], mut i: usize, open: u8, close: u8) -> usize {
    let mut depth = 1usize;
    while i < bytes.len() && depth > 0 {
        depth = depth + usize::from(bytes[i] == open) - usize::from(bytes[i] == close);
        i += 1;
    }
    i
}

/// True for `cfg(test)` or `cfg(all(…, test, …))` (ignoring whitespace).
fn is_cfg_test_attr(attr: &[u8]) -> bool {
    let compact: String = attr
        .iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .map(char::from)
        .collect();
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
    for (k, c) in args.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                if &args[start..k] == "test" {
                    return true;
                }
                start = k + 1;
            }
            _ => {}
        }
    }
    &args[start..] == "test"
}

/// Remove inline `#[cfg(test)] mod <name> { … }` and `#[cfg(all(…, test, …))] mod <name> { … }`
/// blocks from blanked Rust source so test-only reads cannot mask a dead config field.
fn strip_cfg_test_mods(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let Some(rel) = bytes[i..].windows(2).position(|w| w == b"#[") else {
            out.extend_from_slice(&bytes[i..]);
            break;
        };
        let pos = i + rel;
        let close = skip_balanced(bytes, pos + 2, b'[', b']');
        let inner_end = close.saturating_sub(1).max(pos + 2);
        if !is_cfg_test_attr(&bytes[pos + 2..inner_end]) {
            out.extend_from_slice(&bytes[i..close]);
            i = close;
            continue;
        }
        let mut j = skip_ws(bytes, close);
        while bytes.get(j) == Some(&b'#') && bytes.get(j + 1) == Some(&b'[') {
            j = skip_ws(bytes, skip_balanced(bytes, j + 2, b'[', b']'));
        }
        if bytes[j..].starts_with(b"pub") && bytes.get(j + 3).is_none_or(|&b| !is_ident_cont(b)) {
            j = skip_ws(bytes, j + 3);
            if bytes.get(j) == Some(&b'(') {
                j = skip_ws(bytes, skip_balanced(bytes, j + 1, b'(', b')'));
            }
        }
        let is_mod_block = bytes[j..].starts_with(b"mod")
            && bytes.get(j + 3).is_some_and(u8::is_ascii_whitespace)
            && {
                j = skip_ws(bytes, j + 3);
                bytes.get(j).is_some_and(|&b| is_ident_start(b)) && {
                    while j < bytes.len() && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    j = skip_ws(bytes, j);
                    bytes.get(j) == Some(&b'{')
                }
            };
        if is_mod_block {
            out.extend_from_slice(&bytes[i..pos]);
            i = skip_balanced(bytes, j + 1, b'{', b'}');
        } else {
            out.extend_from_slice(&bytes[i..close]);
            i = close;
        }
    }
    out
}

/// Record every dotted field read (`.field`, excluding `.field(` calls and `.field = …` writes)
/// and dotted method call (`.method(`) in blanked Rust source.
fn scan_member_accesses(
    bytes: &[u8],
    read_fields: &mut HashSet<String>,
    called_methods: &mut HashSet<String>,
) {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'.' && bytes.get(i + 1) != Some(&b'.') && (i == 0 || bytes[i - 1] != b'.') {
            let start = skip_ws(bytes, i + 1);
            if bytes.get(start).is_some_and(|&b| is_ident_start(b)) {
                let mut end = start + 1;
                while end < bytes.len() && is_ident_cont(bytes[end]) {
                    end += 1;
                }
                let ident = std::str::from_utf8(&bytes[start..end])
                    .expect("ASCII identifier is valid UTF-8");
                let next = skip_ws(bytes, end);
                if bytes.get(next) == Some(&b'(') {
                    called_methods.insert(ident.to_string());
                } else if !(bytes.get(next) == Some(&b'=')
                    && !matches!(bytes.get(next + 1), Some(b'=' | b'>')))
                {
                    read_fields.insert(ident.to_string());
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
}

#[test]
fn config_reader_scanner_ignores_writes_calls_comments_strings_and_tests() {
    let sample = r##"
        // .from_line_comment
        /* .from_block_comment /* nested .from_nested_comment */ */
        fn prod(cfg: &Config, mut partial: PartialConfig) {
            let _s = ".from_string";
            let _r = r#".from_raw_string"#;
            let _c = '"';
            partial.only_written = Some(1);
            let _ = cfg.only_called();
            let _a = cfg.real_read;
            let _b = cfg
                .multiline_read == 0;
            let _d = cfg.rope.yarn_opt_in();
        }
        #[cfg(test)]
        mod tests {
            fn f(cfg: &Config) { let _ = cfg.only_in_test; }
        }
        #[cfg(all(test, target_os = "linux"))]
        mod linux_tests {
            fn f(cfg: &Config) { let _ = cfg.only_in_cfg_all_test; }
        }
        #[cfg(any(test, feature = "extra"))]
        mod kept {
            fn f(cfg: &Config) { let _ = cfg.in_cfg_any_kept; }
        }
    "##;
    let stripped = strip_cfg_test_mods(blank_comments_and_literals(sample).as_bytes());
    let (mut fields, mut methods) = (HashSet::new(), HashSet::new());
    scan_member_accesses(&stripped, &mut fields, &mut methods);
    assert!(fields.contains("real_read") && fields.contains("multiline_read"));
    assert!(fields.contains("in_cfg_any_kept"), "{fields:?}");
    assert!(methods.contains("only_called") && methods.contains("yarn_opt_in"));
    for ignored in [
        "from_line_comment",
        "from_block_comment",
        "from_nested_comment",
        "from_string",
        "from_raw_string",
        "only_written",
        "only_called",
        "only_in_test",
        "only_in_cfg_all_test",
    ] {
        assert!(!fields.contains(ignored), "{ignored} masked: {fields:?}");
    }
}
