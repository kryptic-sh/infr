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
    check_shard_file_name, CONFIG, INDEX, MAX_INDEX_BYTES, MAX_JSON_BYTES, NAMED_TEMPLATES_DIR,
    SIDE_FILES, SINGLE, TOKENIZER,
};
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io::Read;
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
        Err(over_cap(MAX_INDEX_BYTES))
    } else {
        index_file_names(file, MAX_INDEX_BYTES)
    }
    .map_err(|e| Error::Other(format!("{}: {e}", index.display())))?;
    Ok(files.into_iter().collect())
}

/// The shard file names a shard index lists, read from `reader` without buffering it or keeping a
/// tensor name: the index is downloaded input and a hostile one is as large as the cap lets it be.
/// Reading stops one byte past `cap`, so a file that grew after a size check is still bounded, and
/// anything longer is refused. Every name is checked to be a plain `.safetensors` file name in the
/// directory.
fn index_file_names(reader: impl Read, cap: u64) -> std::result::Result<BTreeSet<String>, String> {
    let mut limited = reader.take(cap.saturating_add(1));
    let parsed = {
        let mut de = serde_json::Deserializer::from_reader(&mut limited);
        ShardIndex::deserialize(&mut de).and_then(|index| de.end().map(|()| index))
    };
    if limited.limit() == 0 {
        return Err(format!(
            "{INDEX} is larger than the {cap}-byte cap for a shard index"
        ));
    }
    match parsed {
        Ok(ShardIndex(files)) if files.is_empty() => Err(format!("{INDEX}: weight_map is empty")),
        Ok(ShardIndex(files)) => Ok(files),
        Err(e) => {
            // The shard-name check's own message already starts with the index's name.
            let e = e.to_string();
            let e = e.strip_prefix(&format!("{INDEX}: ")).unwrap_or(&e);
            Err(format!("{INDEX}: {e}"))
        }
    }
}

/// The refusal of a shard index larger than `cap` bytes.
fn over_cap(cap: u64) -> String {
    format!("{INDEX} is larger than the {cap}-byte cap for a shard index")
}

/// The shard names of a shard index, `{"weight_map": {tensor: file, ...}}`; `metadata` and any
/// other key is skipped.
struct ShardIndex(BTreeSet<String>);

impl<'de> Deserialize<'de> for ShardIndex {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Top;
        impl<'de> Visitor<'de> for Top {
            type Value = ShardIndex;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object with a weight_map")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<ShardIndex, A::Error> {
                let mut files = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "weight_map" {
                        files = Some(map.next_value::<WeightMap>()?.0);
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                files
                    .map(ShardIndex)
                    .ok_or_else(|| de::Error::custom("no weight_map object"))
            }
        }
        d.deserialize_map(Top)
    }
}

/// The `weight_map` object: only the distinct file names are kept, each tensor key is dropped as
/// soon as its entry is read.
struct WeightMap(BTreeSet<String>);

impl<'de> Deserialize<'de> for WeightMap {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Entries;
        impl<'de> Visitor<'de> for Entries {
            type Value = WeightMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a weight_map object")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<WeightMap, A::Error> {
                let mut files = BTreeSet::new();
                while let Some(tensor) = map.next_key::<String>()? {
                    let file = map.next_value_seed(FileName(&tensor))?;
                    files.insert(file);
                }
                Ok(WeightMap(files))
            }
        }
        d.deserialize_map(Entries)
    }
}

/// The shard file name a `weight_map` entry holds, as a seed that knows which tensor it is for. Only
/// a string is accepted: any other value, however large or deeply nested, is refused without being
/// read, so it never builds a tree.
struct FileName<'a>(&'a str);

impl FileName<'_> {
    fn refuse<E: de::Error>(&self) -> E {
        de::Error::custom(format!("weight_map[{:?}] is not a file name", self.0))
    }
}

impl<'de> de::DeserializeSeed<'de> for FileName<'_> {
    type Value = String;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<String, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for FileName<'_> {
    type Value = String;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a shard file name")
    }
    fn visit_str<E: de::Error>(self, file: &str) -> std::result::Result<String, E> {
        match check_shard_file_name(file) {
            Ok(()) => Ok(file.to_string()),
            Err(Error::Loader(m)) => Err(E::custom(m)),
            Err(e) => Err(E::custom(e)),
        }
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> std::result::Result<String, E> {
        Err(self.refuse())
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> std::result::Result<String, E> {
        Err(self.refuse())
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> std::result::Result<String, E> {
        Err(self.refuse())
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> std::result::Result<String, E> {
        Err(self.refuse())
    }
    fn visit_unit<E: de::Error>(self) -> std::result::Result<String, E> {
        Err(self.refuse())
    }
    fn visit_seq<A: de::SeqAccess<'de>>(self, _: A) -> std::result::Result<String, A::Error> {
        Err(self.refuse())
    }
    fn visit_map<A: MapAccess<'de>>(self, _: A) -> std::result::Result<String, A::Error> {
        Err(self.refuse())
    }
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
/// one; the shard index is capped at [`MAX_INDEX_BYTES`].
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
    populate_capped(
        &dir,
        siblings,
        jobs,
        MAX_JSON_BYTES,
        MAX_INDEX_BYTES,
        progress,
    )
}

/// Where [`populate`] puts a directory: the hub, the cache's repo directory, the repo, the commit.
struct Target<'a> {
    origin: &'a str,
    repo_dir: &'a Path,
    repo: &'a str,
    commit: &'a str,
}

/// [`populate`] with the side-file cap and the shard-index cap as parameters, so a test can
/// exercise them with small files. The index is a side file too, but is held to its own cap.
fn populate_capped(
    dir: &Target<'_>,
    siblings: &[String],
    jobs: usize,
    side_cap: u64,
    index_cap: u64,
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

    /// The shard names an index lists come back as a set, whatever else the file holds, and a
    /// tensor listed under a shard twice or under two shards does not repeat or drop a name.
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
        assert!(parse(r#"{"weight_map": {"w": "../x.safetensors"}}"#)
            .contains("is not a .safetensors file name"));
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
