//! A Hugging Face model directory as a pull target, for a repo that ships safetensors weights and
//! no GGUF: the weights and the side files `infr_gguf::Gguf::open` reads from such a directory
//! (see [`infr_gguf::hf_layout`]), fetched into one snapshot the way a GGUF is, and the snapshot
//! itself handed back as the model path.
//!
//! Only the files the loader reads are fetched. A repo's other files — pickle weights, a second
//! copy of the weights in another layout, README and images — are left on the hub.

use crate::fetch::{Target, fetch_all, fetch_and_link, fetch_companions};
use crate::http::ConnBudget;
use crate::snapshot::write_text_atomic;
use indicatif::MultiProgress;
use infr_core::error::{Error, Result};
use infr_gguf::hf_layout::{
    CONFIG, INDEX, MAX_INDEX_BYTES, MAX_JSON_BYTES, NAMED_TEMPLATES_DIR, SIDE_FILES, SINGLE,
    TOKENIZER, read_index_files,
};
use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Whether a repo's file list is a model directory: a `config.json` and weights as one
/// `model.safetensors` or as an index of shards.
pub fn is_model_dir(names: &[String]) -> bool {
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
///
/// Only a genuinely absent index falls back to `model.safetensors`: any other open error (a
/// permission error, a directory at that path, or a dangling symlink whose `File::open` reports
/// `NotFound` while the link itself exists) is propagated with its real cause.
fn weight_files(dir: &Path) -> Result<Vec<String>> {
    let index = dir.join(INDEX);
    let file = match fs::File::open(&index) {
        Ok(file) => file,
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && fs::symlink_metadata(&index)
                    .is_err_and(|m| m.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(vec![SINGLE.to_string()]);
        }
        Err(e) => return Err(Error::Other(format!("{}: {e}", index.display()))),
    };
    let size = file.metadata()?.len();
    let files = if size > MAX_INDEX_BYTES {
        Err(format!(
            "larger than the {MAX_INDEX_BYTES}-byte cap for a shard index"
        ))
    } else {
        index_file_names(file, MAX_INDEX_BYTES)
    }
    .map_err(|e| {
        // A refusal from the parser starts with the index's name, having no path: the path takes its
        // place.
        let what = e
            .strip_prefix(INDEX)
            .and_then(|m| m.strip_prefix(": "))
            .unwrap_or(&e);
        Error::Other(format!("{}: {what}", index.display()))
    })?;
    Ok(files.into_iter().collect())
}

/// The shard file names a shard index lists, streamed via [`read_index_files`] through a buffered
/// reader capped at `cap` bytes. Every name is validated as a plain `.safetensors` file name in
/// the directory, and duplicate `"weight_map"` or tensor keys are refused identically to the
/// loader.
fn index_file_names(reader: impl Read, cap: u64) -> std::result::Result<BTreeSet<String>, String> {
    read_index_files(reader, cap)
        .map(|by_file| by_file.into_keys().collect())
        .map_err(|e| match e {
            // The reason of a failed read is the source, which the error's own text leaves out.
            infr_gguf::Error::Io { path, source } => format!("{}: {source}", path.display()),
            e => e.to_string(),
        })
}

/// Whether the snapshot `snap` holds a whole model directory: `config.json`, `tokenizer.json`, and
/// every weight file its index names (or its single file). A link whose blob is gone counts as
/// missing.
pub fn cached(snap: &Path) -> bool {
    snap.join(CONFIG).is_file()
        && snap.join(TOKENIZER).is_file()
        && weight_files(snap).is_ok_and(|files| files.iter().all(|f| snap.join(f).is_file()))
}

/// Build the `target`'s `snapshots/<commit>/` as a model directory and return it: the side files
/// first (the index among them says which weight files there are), then the weights, then the
/// companions every pull fetches, and only then `refs/main`, for the reason
/// [`crate::fetch::populate_snapshot`] gives.
///
/// A side file is HEADed for its LFS digest like any model file; one that is not in LFS has none
/// to check against, so its download is capped at [`MAX_JSON_BYTES`], the most the loader reads of
/// one; the shard index is capped at [`MAX_INDEX_BYTES`].
pub fn populate(
    target: &Target<'_>,
    siblings: &[String],
    jobs: usize,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    populate_capped(
        target,
        siblings,
        jobs,
        MAX_JSON_BYTES,
        MAX_INDEX_BYTES,
        progress,
    )
}

/// [`populate`] with the side-file cap and the shard-index cap as parameters, so a test can
/// exercise them with small files. The index is a side file too, but is held to its own cap.
fn populate_capped(
    target: &Target<'_>,
    siblings: &[String],
    jobs: usize,
    side_cap: u64,
    index_cap: u64,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    let repo = target.repo;
    if !siblings.iter().any(|s| s == TOKENIZER) {
        return Err(Error::Other(format!(
            "hf:{repo}: the model directory has no {TOKENIZER}, which loading it needs"
        )));
    }
    let snap = target.snapshot();
    fs::create_dir_all(&snap).map_err(Error::from)?;
    for name in side_files(siblings) {
        let budget = ConnBudget::new(0);
        fetch_and_link(
            target,
            name,
            budget.claim(),
            Some(if name == INDEX { index_cap } else { side_cap }),
            progress,
        )?;
    }
    let weights = weight_files(&snap)?;
    if let Some(missing) = weights.iter().find(|w| !siblings.contains(w)) {
        return Err(Error::Other(format!(
            "hf:{repo}: {INDEX} names {missing}, which the repo does not have"
        )));
    }
    fetch_all(target, &weights, jobs, progress)?;
    fetch_companions(target, siblings, progress);
    write_text_atomic(&target.repo_dir.join("refs").join("main"), target.commit)?;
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
            "quantization_config.json",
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
                "quantization_config.json",
                INDEX,
                "additional_chat_templates/tool_use.jinja",
            ]
        );
    }

    #[test]
    fn a_repo_with_quantization_config_fetches_and_links_it() {
        let (hub, _, mut siblings) = sharded_hub();
        let qcfg = br#"{"quant_method":"exl3","tensor_storage":{}}"#;
        hub.add_file(infr_gguf::hf_layout::QUANTIZATION_CONFIG, qcfg.to_vec());
        siblings.push(infr_gguf::hf_layout::QUANTIZATION_CONFIG.into());

        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let repo_dir = cache.path().join("models--org--repo-exl3");
        let snap = populate(
            &Target {
                origin: &hub.origin(),
                repo_dir: &repo_dir,
                repo: "org/repo-exl3",
                commit: "c1",
            },
            &siblings,
            2,
            &progress::group(),
        )
        .unwrap();
        assert_eq!(
            fs::read(snap.join(infr_gguf::hf_layout::QUANTIZATION_CONFIG)).unwrap(),
            qcfg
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
            &Target {
                origin: &hub.origin(),
                repo_dir: &repo_dir,
                repo: "org/repo",
                commit: "c1",
            },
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
            &Target {
                origin: &hub.origin(),
                repo_dir: &repo_dir,
                repo: "org/repo",
                commit: "c1",
            },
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

    /// The refusal of a bad shard index, as `infr pull` prints it, names the index once: by its
    /// path.
    #[test]
    fn a_refused_index_is_named_once() {
        let (hub, _, siblings) = sharded_hub();
        hub.add_file(INDEX, br#"{"weight_map": {}}"#.to_vec());
        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let repo_dir = cache.path().join("models--org--repo");
        let e = populate(
            &Target {
                origin: &hub.origin(),
                repo_dir: &repo_dir,
                repo: "org/repo",
                commit: "c1",
            },
            &siblings,
            1,
            &progress::group(),
        )
        .unwrap_err()
        .to_string();
        let index = repo_dir.join("snapshots").join("c1").join(INDEX);
        assert_eq!(e, format!("{}: weight_map is empty", index.display()));

        // The cap's refusal too. The file is sparse: only its length is read.
        fs::File::options()
            .write(true)
            .open(&index)
            .and_then(|f| f.set_len(MAX_INDEX_BYTES + 1))
            .unwrap();
        let e = weight_files(index.parent().unwrap())
            .unwrap_err()
            .to_string();
        assert_eq!(e.matches(INDEX).count(), 1, "{e}");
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
        let e = populate_capped(&dir, &siblings, 1, 4096, 4096, &progress::group())
            .expect_err("a digest-less side file past the cap must be refused")
            .to_string();
        assert!(e.contains("exceeds the 4096-byte cap"), "{e}");
        let snap = repo_dir.join("snapshots").join("c1");
        assert!(!snap.join(TOKENIZER).exists(), "{e}");
        assert!(!repo_dir.join("refs").join("main").exists());

        let snap = populate_capped(&dir, &siblings, 1, 4097, 4097, &progress::group()).unwrap();
        assert_eq!(fs::read(snap.join(TOKENIZER)).unwrap(), vec![b' '; 4097]);
    }

    /// The shard names an index lists come back as a deduplicated set, whatever else the file
    /// holds, when multiple distinct tensors share a shard.
    #[test]
    fn an_index_yields_its_shard_names_and_ignores_the_rest() {
        let body = br#"{"metadata": {"total_size": 7, "x": [1, {"y": null}]},
            "weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors", "c": "m-1.safetensors"},
            "extra": 5}"#;
        let files = index_file_names(&body[..], MAX_INDEX_BYTES).unwrap();
        assert_eq!(
            files.into_iter().collect::<Vec<_>>(),
            ["m-1.safetensors", "m-2.safetensors"]
        );
    }

    #[test]
    fn a_malformed_index_is_refused_with_the_reason() {
        let parse = |s: &str| index_file_names(s.as_bytes(), MAX_INDEX_BYTES).unwrap_err();
        assert!(parse(r#"{"weight_map": {}}"#).contains("weight_map is empty"));
        assert!(parse(r#"{"metadata": {}}"#).contains("no weight_map object"));
        assert!(
            parse(r#"{"weight_map": {"w": 3}}"#).contains(r#"weight_map["w"] is not a file name"#)
        );
        assert!(
            parse(r#"{"weight_map": {"w": "../x.safetensors"}}"#)
                .contains("is not a .safetensors file name")
        );
        assert!(parse("{").contains(INDEX));
        for value in ["true", "null", "1.5", "[1]", r#"{"x": 1}"#] {
            let e = parse(&format!(r#"{{"weight_map": {{"w": {value}}}}}"#));
            assert!(
                e.contains(r#"weight_map["w"] is not a file name"#),
                "{value}: {e}"
            );
        }
        let e = parse(r#"{"weight_map": {"w": "../x.safetensors"}}"#);
        assert_eq!(e.matches(INDEX).count(), 1, "{e}");
        let dup_map = parse(
            r#"{"weight_map": {"a": "m-1.safetensors"}, "weight_map": {"b": "m-2.safetensors"}}"#,
        );
        assert!(dup_map.contains("duplicate weight_map key"), "{dup_map}");
        let dup_tensor =
            parse(r#"{"weight_map": {"a": "m-1.safetensors", "a": "m-2.safetensors"}}"#);
        assert!(
            dup_tensor.contains(r#"duplicate tensor "a""#),
            "{dup_tensor}"
        );
    }

    #[test]
    fn a_shard_index_that_cannot_be_read_says_why() {
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("the drive went away"))
            }
        }
        let e = index_file_names(Broken, MAX_INDEX_BYTES).unwrap_err();
        assert_eq!(e, format!("{INDEX}: the drive went away"));
    }

    #[test]
    fn index_file_names_reads_through_a_buffer() {
        struct CountingReader<'a> {
            inner: &'a [u8],
            reads: usize,
        }
        impl Read for CountingReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.reads += 1;
                self.inner.read(buf)
            }
        }
        let mut entries = serde_json::Map::new();
        for i in 0..64 {
            entries.insert(
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                serde_json::json!("model-00001-of-00001.safetensors"),
            );
        }
        let body = serde_json::json!({"weight_map": entries}).to_string();
        assert!(body.len() > 2000);
        let mut reader = CountingReader {
            inner: body.as_bytes(),
            reads: 0,
        };
        let files = index_file_names(&mut reader, MAX_INDEX_BYTES).unwrap();
        assert_eq!(
            files.into_iter().collect::<Vec<_>>(),
            ["model-00001-of-00001.safetensors"]
        );
        assert!(
            reader.reads <= 4,
            "expected buffered reads, got {} reads for {} bytes",
            reader.reads,
            body.len()
        );
    }

    /// A reader past the cap is refused as such, however the bytes would have parsed, and the
    /// parse stops reading there rather than buffering the rest.
    #[test]
    fn an_index_past_its_cap_is_refused_before_it_is_read_whole() {
        let body = br#"{"weight_map": {"a": "m-1.safetensors"}}"#;
        let cap = body.len() as u64;
        assert!(index_file_names(&body[..], cap).is_ok());
        let e = index_file_names(&body[..], cap - 1).unwrap_err();
        assert!(
            e.contains(&format!("{}-byte cap for a shard index", cap - 1)),
            "{e}"
        );

        let mut endless = std::io::repeat(b' ');
        let e = index_file_names(&mut endless, 1 << 20).unwrap_err();
        assert!(e.contains("cap for a shard index"), "{e}");
    }

    /// An index with no digest is downloaded under the index cap, not the larger side-file cap.
    #[test]
    fn a_digest_less_index_past_its_cap_is_not_downloaded() {
        let (hub, _, siblings) = sharded_hub();
        let mut index = br#"{"weight_map": {"a": "model-1.safetensors"}}"#.to_vec();
        index.resize(4097, b' ');
        hub.add_plain_file(INDEX, index);
        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let repo_dir = cache.path().join("models--org--repo");
        let dir = Target {
            origin: &hub.origin(),
            repo_dir: &repo_dir,
            repo: "org/repo",
            commit: "c1",
        };
        let e = populate_capped(&dir, &siblings, 1, 1 << 20, 4096, &progress::group())
            .expect_err("an index past the index cap must be refused")
            .to_string();
        assert!(e.contains("exceeds the 4096-byte cap"), "{e}");
        assert!(!repo_dir.join("snapshots").join("c1").join(INDEX).exists());
    }

    /// An index file already on disk past the cap makes the snapshot read as not cached.
    #[test]
    fn an_index_on_disk_past_its_cap_is_refused() {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let file = fs::File::create(dir.path().join(INDEX)).unwrap();
        file.set_len(MAX_INDEX_BYTES + 1).unwrap();
        drop(file);
        let e = weight_files(dir.path()).unwrap_err().to_string();
        assert!(e.contains("cap for a shard index"), "{e}");
    }

    /// Anything after the index's JSON value is refused, as a whole-file parse refused it.
    #[test]
    fn trailing_bytes_after_an_index_are_refused() {
        let ok = r#"{"weight_map": {"a": "m-1.safetensors"}}"#;
        assert!(index_file_names(format!("{ok}\n  ").as_bytes(), MAX_INDEX_BYTES).is_ok());
        let e = index_file_names(format!("{ok} garbage").as_bytes(), MAX_INDEX_BYTES).unwrap_err();
        assert!(e.contains("trailing characters"), "{e}");
    }

    /// A value that is not a file name is refused where it starts: a nested array a million deep is
    /// refused by the first `[`, not parsed (parsing it would hit serde_json's recursion limit
    /// with a different error, or build the tree).
    #[test]
    fn a_nested_weight_map_value_is_refused_without_being_read() {
        let deep = "[".repeat(1_000_000);
        let body = format!(r#"{{"weight_map": {{"w": {deep}"#);
        let e = index_file_names(body.as_bytes(), MAX_INDEX_BYTES).unwrap_err();
        assert!(e.contains(r#"weight_map["w"] is not a file name"#), "{e}");
    }

    #[test]
    fn a_directory_without_a_tokenizer_is_refused_before_any_download() {
        let (hub, _, siblings) = sharded_hub();
        let siblings: Vec<String> = siblings.into_iter().filter(|s| s != TOKENIZER).collect();
        let cache = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let e = populate(
            &Target {
                origin: &hub.origin(),
                repo_dir: &cache.path().join("models--org--repo"),
                repo: "org/repo",
                commit: "c1",
            },
            &siblings,
            1,
            &progress::group(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains(TOKENIZER), "{e}");
        assert_eq!(hub.heads_served(), 0, "nothing was asked of the hub");
    }

    /// Only a genuinely absent index falls back to `model.safetensors`: a directory at the index
    /// path or a dangling symlink must return an error naming the index instead of pretending it
    /// is a single-file model.
    #[test]
    fn an_unreadable_or_dangling_index_is_not_treated_as_missing() {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        assert_eq!(weight_files(dir.path()).unwrap(), vec![SINGLE.to_string()]);

        // A directory at `model.safetensors.index.json` fails on both Linux (EISDIR on read) and
        // Windows (PermissionDenied on open), never falling back to `model.safetensors`.
        let index = dir.path().join(INDEX);
        fs::create_dir(&index).unwrap();
        let e = weight_files(dir.path())
            .expect_err("a directory at the index path must fail")
            .to_string();
        assert!(e.contains(INDEX), "{e}");
        fs::remove_dir(&index).unwrap();

        // A dangling symlink reports `NotFound` from `File::open` while `symlink_metadata` sees
        // the link itself: it must error and keep `cached` false even if `model.safetensors` is
        // present beside it.
        let target = dir.path().join("gone-blob");
        fs::write(&target, b"{}").unwrap();
        let kind = infr_plat::link::link_blob(&target, &index).unwrap();
        if kind == infr_plat::link::LinkKind::Symlink {
            fs::remove_file(&target).unwrap();
            fs::write(dir.path().join(CONFIG), b"{}").unwrap();
            fs::write(dir.path().join(TOKENIZER), b"{}").unwrap();
            fs::write(dir.path().join(SINGLE), b"weights").unwrap();
            let e = weight_files(dir.path())
                .expect_err("a dangling index symlink must not fall back to model.safetensors")
                .to_string();
            assert!(e.contains(INDEX), "{e}");
            assert!(!cached(dir.path()), "a dangling index is not cached");
        }
    }
}
