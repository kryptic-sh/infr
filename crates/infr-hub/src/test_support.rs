//! Finding cached model files from tests.

use std::path::PathBuf;

use crate::store::{Store, check_repo_id};

/// [`Store::snapshot_file`] in the discovered store, for a test that skips when its model is not
/// downloaded.
///
/// # Panics
/// When `repo` is not a repo id the store accepts, such as a cache directory's `owner--name`
/// spelling: the store finds nothing for it, which a test would take for a missing model and
/// skip, and a skip passes.
pub fn cached_file(repo: &str, file: &str) -> Option<PathBuf> {
    if let Err(why) = check_repo_id(repo) {
        panic!("{why}");
    }
    Store::discover().ok()?.snapshot_file(repo, file)
}

#[cfg(test)]
mod tests {
    use super::cached_file;

    #[test]
    #[should_panic(expected = "may not contain '--'")]
    fn a_lookup_by_the_cache_directory_spelling_fails_the_test() {
        cached_file("unsloth--Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf");
    }
}
