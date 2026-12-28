//! Finding cached model files from tests.

use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};

use infr_core::error::Result;

use crate::store::{Store, check_repo_id};

/// The file named exactly `file` of `repo` in the discovered store, for a test that skips when its
/// model is not downloaded. `None` means only that: not downloaded. A test that needs one named
/// file looks it up here, since [`Store::resolve_repo`] also reads a damaged cache as a miss.
///
/// # Panics
/// On what would otherwise read as a missing model and skip, and a skip passes:
/// - `repo` is not a repo id the store accepts, such as a cache directory's `owner--name`
///   spelling;
/// - `file` is not a relative path of plain names;
/// - there is no cache directory to look in;
/// - the file is not found and the cache may be hiding it: a directory on the way to it cannot be
///   listed, or a snapshot or its entry of that name is there but does not resolve.
///
/// A valid id or file name that is merely wrong cannot be told from one not downloaded.
pub fn cached_file(repo: &str, file: &str) -> Option<PathBuf> {
    file_in(Store::discover(), repo, file)
}

/// [`cached_file`] in `store`, the outcome of looking for one.
fn file_in(store: Result<Store>, repo: &str, file: &str) -> Option<PathBuf> {
    if let Err(why) = check_repo_id(repo) {
        panic!("{why}");
    }
    let mut parts = Path::new(file).components().peekable();
    assert!(
        parts.peek().is_some() && parts.all(|part| matches!(part, Component::Normal(_))),
        "invalid model file name {file:?}: expected a relative path of plain names"
    );
    let store = store.unwrap_or_else(|why| panic!("no Hugging Face cache to look in: {why}"));
    let found = store.snapshot_file(repo, file);
    if found.is_none() {
        assert_not_downloaded(&store, repo, file);
    }
    found
}

/// Panic unless `file` of `repo`, which the store did not find, is really not there. The store
/// passes over whatever it cannot read, so each level is looked at again here. The store's choice
/// among snapshots is left to it: nothing here runs when it found the file.
fn assert_not_downloaded(store: &Store, repo: &str, file: &str) {
    let repo_dir = store.repo_dir(repo).expect("a checked repo id");
    let snapshots = repo_dir.join("snapshots");
    if listing(&store.hub).is_none() || listing(&repo_dir).is_none() {
        return;
    }
    let Some(entries) = listing(&snapshots) else {
        return;
    };
    for entry in entries {
        let snapshot = entry
            .unwrap_or_else(|why| cannot_list(&snapshots, &why))
            .path();
        let is_dir = fs::metadata(&snapshot)
            .unwrap_or_else(|why| does_not_resolve(&snapshot, &why))
            .is_dir();
        if !is_dir {
            continue;
        }
        let path = snapshot.join(file);
        match fs::symlink_metadata(&path) {
            Err(why) if why.kind() == ErrorKind::NotFound => {}
            Err(why) => does_not_resolve(&path, &why),
            Ok(_) => {
                if let Err(why) = fs::metadata(&path) {
                    does_not_resolve(&path, &why);
                }
            }
        }
    }
}

/// The entries of `dir`, or `None` when nothing is there. A link to nothing is something there.
fn listing(dir: &Path) -> Option<fs::ReadDir> {
    match fs::read_dir(dir) {
        Ok(entries) => Some(entries),
        Err(why)
            if why.kind() == ErrorKind::NotFound
                && fs::symlink_metadata(dir).is_err_and(|e| e.kind() == ErrorKind::NotFound) =>
        {
            None
        }
        Err(why) => cannot_list(dir, &why),
    }
}

fn cannot_list(dir: &Path, why: &io::Error) -> ! {
    panic!(
        "cannot list {} in the Hugging Face cache: {why}",
        dir.display()
    )
}

fn does_not_resolve(path: &Path, why: &io::Error) -> ! {
    panic!(
        "{} is in the Hugging Face cache but does not resolve: {why}",
        path.display()
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write as _;
    use std::path::{Path, PathBuf};

    use infr_core::error::{Error, Result};

    use super::{cached_file, file_in};
    use crate::store::Store;

    fn store_at(hub: PathBuf) -> Result<Store> {
        Ok(Store { hub })
    }

    #[test]
    #[should_panic(expected = "may not contain '--'")]
    fn a_lookup_by_the_cache_directory_spelling_fails_the_test() {
        cached_file("unsloth--Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf");
    }

    #[test]
    fn a_file_name_that_is_no_relative_path_of_plain_names_is_refused() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        for file in ["", ".", "..", "../m.gguf", "./m.gguf", "/m.gguf"] {
            let looked = std::panic::catch_unwind(|| {
                file_in(store_at(tmp.path().to_path_buf()), "org/repo", file)
            });
            assert!(looked.is_err(), "{file:?} read as {looked:?}");
        }
        let nested = file_in(store_at(tmp.path().to_path_buf()), "org/repo", "dir/m.gguf");
        assert_eq!(nested, None);
    }

    #[test]
    #[should_panic(expected = "no Hugging Face cache to look in")]
    fn a_store_that_is_not_found_fails_the_test() {
        let none = Err(Error::Other("cannot determine cache directory".into()));
        file_in(none, "org/repo", "m.gguf");
    }

    #[test]
    #[should_panic(expected = "cannot list")]
    fn a_cache_that_cannot_be_listed_fails_the_test() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path().join("hub");
        std::fs::write(&hub, "a file, not a directory").unwrap();
        file_in(store_at(hub), "org/repo", "m.gguf");
    }

    #[test]
    #[should_panic(expected = "snapshots in the Hugging Face cache: ")]
    fn a_file_where_the_snapshots_go_fails_the_test() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let repo = tmp.path().join("models--org--repo");
        fs::create_dir(&repo).unwrap();
        fs::write(repo.join("snapshots"), "a file, not a directory").unwrap();
        file_in(store_at(tmp.path().to_path_buf()), "org/repo", "m.gguf");
    }

    /// A snapshot of `org/repo` in `hub`, made when it is not there.
    fn snapshot(hub: &Path, commit: &str) -> PathBuf {
        let dir = hub.join("models--org--repo/snapshots").join(commit);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_link_to_nothing_fails_the_test_unless_another_snapshot_has_the_file() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let look = || file_in(store_at(tmp.path().to_path_buf()), "org/repo", "m.gguf");
        let damaged = snapshot(tmp.path(), &"a".repeat(40)).join("m.gguf");
        // A link to a blob that is gone. Only a symlink can dangle: where the filesystem refuses
        // them, the fallbacks refuse a target that is not there.
        let linked = infr_plat::link::link_blob("../../blobs/gone", &damaged);
        if !matches!(linked, Ok(infr_plat::link::LinkKind::Symlink)) {
            writeln!(std::io::stderr(), "skip: no symlink here: {linked:?}").unwrap();
            return;
        }
        let looked = std::panic::catch_unwind(look);
        assert!(looked.is_err(), "a dangling entry read as {looked:?}");

        // A link to nothing at each level above the entry, in a cache of its own.
        let commit = format!("hub/models--org--repo/snapshots/{}", "a".repeat(40));
        for (place, expected) in [
            ("hub", "cannot list"),
            ("hub/models--org--repo", "cannot list"),
            ("hub/models--org--repo/snapshots", "cannot list"),
            (commit.as_str(), "does not resolve"),
        ] {
            let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
            let link = cache.path().join(place);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            infr_plat::link::link_blob("gone", &link).unwrap();
            let hub = cache.path().join("hub");
            let why = std::panic::catch_unwind(|| file_in(store_at(hub), "org/repo", "m.gguf"))
                .expect_err(place);
            let why = why.downcast_ref::<String>().expect("a formatted panic");
            assert!(why.contains(expected), "{place}: {why}");
        }

        let main = "b".repeat(40);
        let good = snapshot(tmp.path(), &main).join("m.gguf");
        fs::write(&good, "weights").unwrap();
        let refs = tmp.path().join("models--org--repo/refs");
        fs::create_dir(&refs).unwrap();
        fs::write(refs.join("main"), &main).unwrap();
        assert_eq!(look(), Some(good));
    }

    #[test]
    fn a_machine_with_no_cache_yet_has_the_model_not_downloaded() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path().join("never-made");
        assert_eq!(file_in(store_at(hub), "org/repo", "m.gguf"), None);
    }

    #[test]
    fn a_repo_or_a_file_that_was_never_fetched_is_not_downloaded() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let look = || file_in(store_at(tmp.path().to_path_buf()), "org/repo", "m.gguf");
        assert_eq!(look(), None);
        fs::create_dir(tmp.path().join("models--org--repo")).unwrap();
        assert_eq!(look(), None);
        let other = snapshot(tmp.path(), &"a".repeat(40));
        fs::write(other.join("other.gguf"), "weights").unwrap();
        // A stray file among the snapshots is none of them.
        fs::write(other.with_file_name("stray"), "not a snapshot").unwrap();
        assert_eq!(look(), None);
    }
}
