//! A Hugging Face model directory as a pull target, for a repo that ships safetensors weights and
//! no GGUF: the weights and the side files `infr_gguf::Gguf::open` reads from such a directory
//! (see [`infr_gguf::hf_layout`]), fetched into one snapshot the way a GGUF is, and the snapshot
//! itself handed back as the model path.
//!
//! Only the files the loader reads are fetched. A repo's other files — pickle weights, a second
//! copy of the weights in another layout, README and images — are left on the hub.

use crate::http::ConnBudget;
use crate::pull::{fetch_all, fetch_and_link, fetch_companions, write_text_atomic};
use indicatif::MultiProgress;
use infr_core::error::{Error, Result};
use infr_gguf::hf_layout::{
    index_files, CONFIG, INDEX, MAX_JSON_BYTES, NAMED_TEMPLATES_DIR, SIDE_FILES, SINGLE, TOKENIZER,
};
use std::fs;
use std::path::{Path, PathBuf};

/// Whether a repo's file list is a model directory: a `config.json` and weights as one
/// `model.safetensors` or as an index of shards.
pub(crate) fn is_model_dir(names: &[String]) -> bool {
    let has = |n: &str| names.iter().any(|s| s == n);
    has(CONFIG) && (has(SINGLE) || has(INDEX))
}

/// A named chat template, `additional_chat_templates/<name>.jinja`: the loader looks for these
/// beside `chat_template.jinja`, so they come along with it.
fn is_named_template(name: &str) -> bool {
    name.strip_prefix(NAMED_TEMPLATES_DIR)
        .and_then(|rest| rest.strip_prefix('/'))
        .is_some_and(|file| !file.contains('/') && file.ends_with(".jinja"))
}

/// The side files of the repo listing `names` that are fetched before the weights: every one of
/// [`SIDE_FILES`] it has, the shard index, and the named chat templates.
fn side_files(names: &[String]) -> Vec<&str> {
    names
        .iter()
        .map(String::as_str)
        .filter(|n| SIDE_FILES.contains(n) || *n == INDEX || is_named_template(n))
        .collect()
}

/// The weight files the directory `dir` needs: those its shard index names, or else the single
/// `model.safetensors`.
fn weight_files(dir: &Path) -> Result<Vec<String>> {
    let index = dir.join(INDEX);
    let Ok(meta) = fs::metadata(&index) else {
        return Ok(vec![SINGLE.to_string()]);
    };
    if meta.len() > MAX_JSON_BYTES {
        return Err(Error::Other(format!(
            "{}: {} bytes exceeds the {MAX_JSON_BYTES}-byte cap for a JSON side file",
            index.display(),
            meta.len()
        )));
    }
    let value: serde_json::Value = serde_json::from_slice(&fs::read(&index)?)
        .map_err(|e| Error::Other(format!("{}: not valid JSON: {e}", index.display())))?;
    Ok(index_files(&value)?.into_keys().collect())
}

/// Whether the snapshot `snap` holds a whole model directory: `config.json`, `tokenizer.json`, and
/// every weight file its index names (or its single file). A link whose blob is gone counts as
/// missing.
pub(crate) fn cached(snap: &Path) -> bool {
    snap.join(CONFIG).is_file()
        && snap.join(TOKENIZER).is_file()
        && weight_files(snap).is_ok_and(|files| files.iter().all(|f| snap.join(f).is_file()))
}

/// Build `snapshots/<commit>/` in `repo_dir` as a model directory and return it: the side files
/// first (the index among them says which weight files there are), then the weights, then the
/// companions every pull fetches, and only then `refs/main`, for the reason
/// [`crate::pull::populate_snapshot`] gives.
///
/// A side file is HEADed for its LFS digest like any model file; one that is not in LFS has none
/// to check against, so its download is capped at [`MAX_JSON_BYTES`], the most the loader reads of
/// one.
pub(crate) fn populate(
    origin: &str,
    repo_dir: &Path,
    repo: &str,
    commit: &str,
    siblings: &[String],
    jobs: usize,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    let dir = Target {
        origin,
        repo_dir,
        repo,
        commit,
    };
    populate_capped(&dir, siblings, jobs, MAX_JSON_BYTES, progress)
}

/// Where [`populate`] puts a directory: the hub, the cache's repo directory, the repo, the commit.
struct Target<'a> {
    origin: &'a str,
    repo_dir: &'a Path,
    repo: &'a str,
    commit: &'a str,
}

/// [`populate`] with the side-file cap as a parameter, so a test can exercise it with a small file.
fn populate_capped(
    dir: &Target<'_>,
    siblings: &[String],
    jobs: usize,
    side_cap: u64,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    let Target {
        origin,
        repo_dir,
        repo,
        commit,
    } = *dir;
    if !siblings.iter().any(|s| s == TOKENIZER) {
        return Err(Error::Other(format!(
            "hf:{repo}: the model directory has no {TOKENIZER}, which loading it needs"
        )));
    }
    let blobs = repo_dir.join("blobs");
    let snap = repo_dir.join("snapshots").join(commit);
    fs::create_dir_all(&snap).map_err(Error::from)?;
    for name in side_files(siblings) {
        let budget = ConnBudget::new(0);
        fetch_and_link(
            origin,
            &blobs,
            &snap,
            repo,
            name,
            budget.claim(),
            Some(side_cap),
            progress,
        )?;
    }
    let weights = weight_files(&snap)?;
    if let Some(missing) = weights.iter().find(|w| !siblings.contains(w)) {
        return Err(Error::Other(format!(
            "hf:{repo}: {INDEX} names {missing}, which the repo does not have"
        )));
    }
    fetch_all(origin, &blobs, &snap, repo, &weights, jobs, progress)?;
    fetch_companions(origin, repo, &blobs, &snap, siblings, progress);
    write_text_atomic(&repo_dir.join("refs").join("main"), commit)?;
    Ok(snap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testhttp::TestHub;
    use infr_core::progress;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_model_directory_needs_a_config_and_weights() {
        assert!(is_model_dir(&names(&["config.json", SINGLE])));
        assert!(is_model_dir(&names(&["config.json", INDEX])));
        assert!(!is_model_dir(&names(&["config.json", "pytorch_model.bin"])));
        assert!(!is_model_dir(&names(&[SINGLE, "tokenizer.json"])));
    }

    #[test]
    fn only_the_files_the_loader_reads_are_side_files() {
        let listing = names(&[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            INDEX,
            "additional_chat_templates/tool_use.jinja",
            "additional_chat_templates/nested/x.jinja",
            "README.md",
            "pytorch_model.bin",
            "vocab.json",
            "model-00001-of-00002.safetensors",
        ]);
        assert_eq!(
            side_files(&listing),
            [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                INDEX,
                "additional_chat_templates/tool_use.jinja",
            ]
        );
    }

    /// The hub serving a two-shard directory: its config, tokenizer and index (naming the shards
    /// that `add_shards` made), plus files a pull must leave alone.
    fn sharded_hub() -> (TestHub, Vec<String>, Vec<String>) {
        let hub = TestHub::start();
        let shards: Vec<String> = hub
            .add_shards("model", 2, 20_000)
            .into_iter()
            .map(|g| {
                let st = g.replace(".gguf", ".safetensors");
                hub.add_file(&st, hub.body(&g));
                st
            })
            .collect();
        let index = serde_json::json!({"weight_map": {"a": shards[0], "b": shards[1]}});
        hub.add_file(INDEX, index.to_string().into_bytes());
        hub.add_file("config.json", b"{}".to_vec());
        hub.add_file(TOKENIZER, b"{}".to_vec());
        hub.add_file("pytorch_model.bin", vec![0; 64]);
        let mut siblings = names(&["config.json", TOKENIZER, INDEX, "pytorch_model.bin"]);
        siblings.extend(shards.iter().cloned());
        (hub, shards, siblings)
    }

    /// A pull of a sharded directory lands the side files and every shard its index names, and
    /// nothing else; the snapshot then counts as cached, and stops counting once a shard is gone.
    #[test]
    fn a_sharded_directory_is_pulled_whole_and_then_cached() {
        let (hub, shards, siblings) = sharded_hub();
        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let repo_dir = cache.path().join("models--org--repo");
        let snap = populate(
            &hub.origin(),
            &repo_dir,
            "org/repo",
            "c1",
            &siblings,
            2,
            &progress::group(),
        )
        .unwrap();
        assert_eq!(snap, repo_dir.join("snapshots").join("c1"));
        for f in ["config.json", TOKENIZER, INDEX, &shards[0], &shards[1]] {
            assert_eq!(fs::read(snap.join(f)).unwrap(), hub.body(f), "{f}");
        }
        assert!(
            !snap.join("pytorch_model.bin").exists(),
            "pickle is not fetched"
        );
        assert_eq!(
            fs::read_to_string(repo_dir.join("refs").join("main")).unwrap(),
            "c1"
        );
        assert!(cached(&snap));
        fs::remove_file(snap.join(&shards[1])).unwrap();
        assert!(!cached(&snap), "a missing shard is not a cached directory");
    }

    /// The index is downloaded input: a shard name in it that would leave the directory is
    /// refused by the loader's own rule before anything is fetched for it, even when the repo
    /// listing claims the file, and `refs/main` is not written.
    #[test]
    fn an_index_naming_a_path_outside_the_directory_is_refused() {
        let (hub, _, mut siblings) = sharded_hub();
        siblings.push("../evil.safetensors".into());
        let index = serde_json::json!({"weight_map": {"a": "../evil.safetensors"}});
        hub.add_file(INDEX, index.to_string().into_bytes());
        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let repo_dir = cache.path().join("models--org--repo");
        let e = populate(
            &hub.origin(),
            &repo_dir,
            "org/repo",
            "c1",
            &siblings,
            1,
            &progress::group(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("../evil.safetensors") && e.contains("is not a .safetensors file name"),
            "{e}"
        );
        assert!(!repo_dir.join("refs").join("main").exists());
    }

    /// A side file served without an LFS digest is capped: one past the cap is refused and not
    /// linked, and the same file within the cap lands.
    #[test]
    fn a_digest_less_side_file_past_the_cap_is_refused() {
        let (hub, _, siblings) = sharded_hub();
        hub.add_plain_file(TOKENIZER, vec![b' '; 4097]);
        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let repo_dir = cache.path().join("models--org--repo");
        let dir = Target {
            origin: &hub.origin(),
            repo_dir: &repo_dir,
            repo: "org/repo",
            commit: "c1",
        };
        let e = populate_capped(&dir, &siblings, 1, 4096, &progress::group())
            .expect_err("a digest-less side file past the cap must be refused")
            .to_string();
        assert!(e.contains("exceeds the 4096-byte cap"), "{e}");
        let snap = repo_dir.join("snapshots").join("c1");
        assert!(!snap.join(TOKENIZER).exists(), "{e}");
        assert!(!repo_dir.join("refs").join("main").exists());

        let snap = populate_capped(&dir, &siblings, 1, 4097, &progress::group()).unwrap();
        assert_eq!(fs::read(snap.join(TOKENIZER)).unwrap(), vec![b' '; 4097]);
    }

    #[test]
    fn a_directory_without_a_tokenizer_is_refused_before_any_download() {
        let (hub, _, siblings) = sharded_hub();
        let siblings: Vec<String> = siblings.into_iter().filter(|s| s != TOKENIZER).collect();
        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let e = populate(
            &hub.origin(),
            &cache.path().join("models--org--repo"),
            "org/repo",
            "c1",
            &siblings,
            1,
            &progress::group(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains(TOKENIZER), "{e}");
        assert_eq!(hub.heads_served(), 0, "nothing was asked of the hub");
    }
}
