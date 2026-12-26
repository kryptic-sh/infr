//! Names for the files and directories tests create.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// `<dir>/<tag>-<pid>-<n><suffix>`, where `n` differs on every call, so tests sharing a process
/// do not collide whatever tags they pass. Nothing is created.
pub fn unique_path(dir: &Path, tag: &str, suffix: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{tag}-{}-{n}{suffix}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_calls_with_one_tag_name_different_paths() {
        let dir = Path::new("d");
        assert_ne!(unique_path(dir, "t", ".x"), unique_path(dir, "t", ".x"));
    }
}
