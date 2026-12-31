//! The executor's source, for the tests that scrape it.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// `path` relative to `src`, with `/` separators on every OS, so tests can name a file as
/// `exec/sparse_sc.rs` whatever `Path::display` gives on Windows.
fn src_relative(path: &Path, src: &Path) -> String {
    path.strip_prefix(src)
        .expect("a path under src")
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// `src/exec.rs` and then every module in `src/exec/`, test files (`_tests` stems) left out, each
/// with its path under `src/`. Read from disk, so a new module is scraped with no list to keep.
pub fn exec_files() -> &'static [(String, String)] {
    static FILES: OnceLock<Vec<(String, String)>> = OnceLock::new();
    FILES.get_or_init(|| {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut modules: Vec<_> = std::fs::read_dir(src.join("exec"))
            .expect("read src/exec")
            .map(|entry| entry.expect("read an entry of src/exec").path())
            .filter(|path| {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                path.extension().is_some_and(|x| x == "rs") && !stem.ends_with("_tests")
            })
            .collect();
        modules.sort();
        assert!(!modules.is_empty(), "no modules found in src/exec");
        std::iter::once(src.join("exec.rs"))
            .chain(modules)
            .map(|path| {
                let text = std::fs::read_to_string(&path).expect("read the executor's source");
                (src_relative(&path, &src), text)
            })
            .collect()
    })
}

/// Strip a trailing inline `#[cfg(test)] mod tests` block from a source file, normalizing
/// CRLF line endings so Windows checkouts (`core.autocrlf=true`) split identically to LF.
#[allow(
    dead_code,
    reason = "shared by kernel_names and policy tests; not every helper is called by both"
)]
pub fn strip_inline_test_mod(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n");
    if normalized.starts_with("#[cfg(test)]\nmod tests") {
        return String::new();
    }
    match normalized.split_once("\n#[cfg(test)]\nmod tests") {
        Some((prod, _)) => prod.to_string(),
        None => normalized,
    }
}

/// Every non-test `.rs` file recursively under `src/` (excluding `*_tests.rs` files and trailing
/// inline `#[cfg(test)] mod tests` blocks), each with its path under `src/`.
#[allow(
    dead_code,
    reason = "shared by kernel_names and policy tests; not every helper is called by both"
)]
pub fn all_src_files() -> &'static [(String, String)] {
    static FILES: OnceLock<Vec<(String, String)>> = OnceLock::new();
    FILES.get_or_init(|| {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut paths = Vec::new();
        collect_rs(&src, &mut paths);
        paths.sort();
        assert!(!paths.is_empty(), "no modules found in {}", src.display());
        paths
            .into_iter()
            .map(|path| {
                let raw = std::fs::read_to_string(&path).expect("read source file");
                // Inline unit test modules sit at the bottom of a file and may hold synthetic
                // kernel names for framing tests (e.g. `pcache_blob.rs`).
                let prod = strip_inline_test_mod(&raw);
                (src_relative(&path, &src), prod)
            })
            .collect()
    })
}

#[allow(
    dead_code,
    reason = "shared by kernel_names and policy tests; only all_src_files calls this"
)]
fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read src dir") {
        let path = entry.expect("read src entry").path();
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().is_some_and(|x| x == "rs") {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if !stem.ends_with("_tests") {
                out.push(path);
            }
        }
    }
}

/// The text of every one of [`exec_files`], joined.
#[allow(
    dead_code,
    reason = "shared by kernel_names and policy tests; not every helper is called by both"
)]
pub fn exec_src() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| exec_files().iter().map(|(_, text)| text.as_str()).collect())
}
