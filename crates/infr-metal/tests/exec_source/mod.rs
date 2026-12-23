//! The executor's source, for the tests that scrape it.

use std::path::Path;
use std::sync::OnceLock;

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
                let name = path.strip_prefix(&src).expect("a path under src");
                (name.display().to_string(), text)
            })
            .collect()
    })
}

/// The text of every one of [`exec_files`], joined.
pub fn exec_src() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| exec_files().iter().map(|(_, text)| text.as_str()).collect())
}
