//! Model acquisition: resolve an `hf:org/repo[:quant]` reference (or a plain path) to a local GGUF
//! (or, for a repo with no GGUF, its Hugging Face model directory),
//! pulling from HuggingFace over plain HTTP (no external CLI) with resume + a progress bar.
//!
//! Models live in the **standard HF Hub cache** (`~/.cache/huggingface/hub`), shared with llama.cpp
//! and `huggingface_hub`, so `infr run hf:org/repo:Q4_K_M` and `llama-cli -hf org/repo:Q4_K_M` use
//! the same files — see `store` for the layout.

mod blobs;
mod download;
mod fetch;
mod head;
mod hf_dir;
mod http;
mod listing;
mod model_ref;
mod parts;
mod probe;
mod pull;
mod ranged;
mod snapshot;
mod store;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
#[cfg(test)]
mod testhttp;

pub use model_ref::ModelRef;
pub use pull::{pull, pull_latest};
pub use store::Store;

use infr_core::config::Config;
use infr_core::error::{Error, Result};
use std::path::{Path, PathBuf};

/// Resolve from the store if present, otherwise pull. Cache-first — does NOT check HF for updates, so
/// it stays fast and works offline. Used by `infr run` / `infr serve`.
///
/// - `Path(p)` → returned immediately.
/// - Everything else → [`Store::discover`] + [`Store::resolve`]; if not cached → [`pull`].
pub fn ensure(r: &ModelRef, cfg: &Config) -> Result<PathBuf> {
    if let ModelRef::Path(p) = r {
        return Ok(p.clone());
    }
    let store = Store::discover()?;
    if let Some(p) = store.resolve(r)? {
        return Ok(p);
    }
    pull(r, cfg)
}

/// Like [`ensure`] but checks HF for the repo's latest commit and updates the cache when it's stale
/// (falling back to the cached copy when offline). Used by `infr pull` so a re-pull picks up repo
/// updates instead of silently serving the first-pulled snapshot forever.
pub fn ensure_latest(r: &ModelRef, cfg: &Config) -> Result<PathBuf> {
    if let ModelRef::Path(p) = r {
        return Ok(p.clone());
    }
    pull_latest(r, cfg)
}

/// Resolve the GGUF file name a model reference would pick, without downloading any blobs.
///
/// - [`ModelRef::Path`] → the path's final file-name component.
/// - [`ModelRef::Repo`] → checked in the local cache first ([`Store::discover`] +
///   [`Store::resolve_repo`]); if not cached, queries the Hugging Face model API listing and
///   applies the same GGUF selection as [`pull`], returning the canonical first shard's file name
///   without downloading any files.
///
/// # Errors
///
/// Returns an error if:
/// - a [`ModelRef::Path`] has no valid UTF-8 file name;
/// - the local cache directory cannot be determined, or a repo id is invalid;
/// - the Hugging Face model API request fails or returns an invalid response;
/// - no matching `.gguf` exists in the repository (including when the repository is a safetensors
///   model directory rather than a GGUF model).
pub fn resolve_file_name(r: &ModelRef) -> Result<String> {
    if let ModelRef::Path(p) = r {
        return path_file_name(p);
    }
    let store = Store::discover()?;
    resolve_file_name_from(pull::HF_ORIGIN, &store, r)
}

fn path_file_name(p: &Path) -> Result<String> {
    p.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .ok_or_else(|| Error::Other(format!("`{}` has no file name", p.display())))
}

fn resolve_file_name_from(origin: &str, store: &Store, r: &ModelRef) -> Result<String> {
    match r {
        ModelRef::Path(p) => path_file_name(p),
        ModelRef::Repo { repo, sel } => {
            if let Some(p) = store.resolve_repo(repo, sel.as_deref()) {
                if p.is_dir() {
                    return Err(Error::Other(format!(
                        "{repo} is a safetensors model directory, not a GGUF file"
                    )));
                }
                return path_file_name(&p);
            }
            let (_, pick, _) = listing::repo_info(origin, repo, sel.as_deref())?;
            let listing::Pick::Gguf(filename) = pick else {
                return Err(Error::Other(format!(
                    "{repo} is a safetensors model directory, not a GGUF file"
                )));
            };
            // Canonicalize sharded GGUFs to their first shard, matching `pull` and
            // `Store::resolve_repo`.
            let shards = store::shard_set(&filename);
            let first = shards.first().expect("`shard_set` returns no empty set");
            path_file_name(Path::new(first))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testhttp::TestHub;
    use std::fs;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    /// Querying an uncached repo picks the exact GGUF file name from the Hub API listing without
    /// issuing any HEAD or blob GET requests.
    #[test]
    fn resolve_file_name_picks_from_listing_without_downloading_blobs() {
        let hub = TestHub::start();
        hub.model_info(
            "org/repo",
            COMMIT,
            &[
                "README.md",
                "mmproj-f16.gguf",
                "MyModel-Q4_K_M.gguf",
                "MyModel-Q8_0.gguf",
            ],
        );
        hub.add_file("MyModel-Q4_K_M.gguf", vec![1, 2, 3, 4]);
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let store = Store {
            hub: tmp.path().to_path_buf(),
        };

        let q8 = resolve_file_name_from(
            &hub.origin(),
            &store,
            &ModelRef::parse("org/repo:Q8_0").unwrap(),
        )
        .unwrap();
        assert_eq!(q8, "MyModel-Q8_0.gguf");

        let default =
            resolve_file_name_from(&hub.origin(), &store, &ModelRef::parse("org/repo").unwrap())
                .unwrap();
        assert_eq!(default, "MyModel-Q4_K_M.gguf");

        assert_eq!(hub.heads_served(), 0, "must not HEAD any blob");
        assert!(
            hub.served_bodies("MyModel-Q4_K_M.gguf").is_empty(),
            "must not download any blob"
        );
        assert_eq!(
            hub.requests_served(),
            2,
            "only the two model-info API requests should be sent"
        );
    }

    /// A GGUF inside a subdirectory or a sharded GGUF returns the canonical first shard's base
    /// file name without downloading anything.
    #[test]
    fn resolve_file_name_returns_first_shard_and_subdir_basename() {
        let hub = TestHub::start();
        hub.model_info(
            "org/sharded",
            COMMIT,
            &[
                "UD-Q4_K_XL/Model-UD-Q4_K_XL-00001-of-00003.gguf",
                "UD-Q4_K_XL/Model-UD-Q4_K_XL-00002-of-00003.gguf",
                "UD-Q4_K_XL/Model-UD-Q4_K_XL-00003-of-00003.gguf",
            ],
        );
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let store = Store {
            hub: tmp.path().to_path_buf(),
        };

        let by_quant = resolve_file_name_from(
            &hub.origin(),
            &store,
            &ModelRef::parse("org/sharded:UD-Q4_K_XL").unwrap(),
        )
        .unwrap();
        assert_eq!(by_quant, "Model-UD-Q4_K_XL-00001-of-00003.gguf");

        let by_second_shard = resolve_file_name_from(
            &hub.origin(),
            &store,
            &ModelRef::parse("org/sharded:Model-UD-Q4_K_XL-00002-of-00003.gguf").unwrap(),
        )
        .unwrap();
        assert_eq!(by_second_shard, "Model-UD-Q4_K_XL-00001-of-00003.gguf");
        assert_eq!(hub.heads_served(), 0);
        assert_eq!(hub.requests_served(), 2);
    }

    /// Local paths and already-cached repos resolve without touching the network.
    #[test]
    fn resolve_file_name_uses_local_path_and_cache_without_network() {
        let hub = TestHub::start();
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let store = Store {
            hub: tmp.path().to_path_buf(),
        };

        let local = resolve_file_name_from(
            &hub.origin(),
            &store,
            &ModelRef::Path(PathBuf::from("/some/dir/Model-Q4_K_M.gguf")),
        )
        .unwrap();
        assert_eq!(local, "Model-Q4_K_M.gguf");

        let invalid =
            resolve_file_name_from(&hub.origin(), &store, &ModelRef::Path(PathBuf::from("/")))
                .unwrap_err();
        assert!(invalid.to_string().contains("no file name"), "{invalid}");

        let snap = store
            .repo_dir("org/cached")
            .unwrap()
            .join("snapshots")
            .join(COMMIT);
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("Cached-Q4_K_M.gguf"), b"gguf").unwrap();

        let cached = resolve_file_name_from(
            &hub.origin(),
            &store,
            &ModelRef::parse("org/cached:Q4_K_M").unwrap(),
        )
        .unwrap();
        assert_eq!(cached, "Cached-Q4_K_M.gguf");
        assert_eq!(
            hub.requests_served(),
            0,
            "local/cached must make no HTTP requests"
        );
    }

    /// A safetensors-only model directory has no GGUF file name and is refused from the listing.
    #[test]
    fn resolve_file_name_refuses_safetensors_model_directory() {
        let hub = TestHub::start();
        hub.model_info(
            "org/st",
            COMMIT,
            &["config.json", "tokenizer.json", "model.safetensors"],
        );
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let store = Store {
            hub: tmp.path().to_path_buf(),
        };

        let err =
            resolve_file_name_from(&hub.origin(), &store, &ModelRef::parse("org/st").unwrap())
                .unwrap_err();
        assert!(
            err.to_string().contains("safetensors model directory"),
            "{err}"
        );
        assert_eq!(hub.heads_served(), 0);
        assert_eq!(hub.requests_served(), 1);
    }
}
