//! Model download from the HuggingFace hub over plain HTTP (reqwest) — no external CLI
//! (`huggingface-cli`) is ever invoked. Downloads stream into the **shared HF Hub cache**
//! (`~/.cache/huggingface/hub`, the same dir llama.cpp / `huggingface_hub` use) with **resume**
//! (HTTP Range) + a progress bar, and land in HF's `models--<org>--<repo>/{blobs,snapshots,refs}`
//! layout so the result is interchangeable with a `llama-cli -hf` download.
//!
//! This module decides which commit and which files of a repo are a model; getting them into the
//! snapshot is [`crate::fetch`]'s business.

use crate::fetch::{Target, populate_snapshot};
use crate::listing::{Pick, log_download_fallback, repo_info};
use crate::{model_ref::ModelRef, store::Store};
use infr_core::config::Config;
use infr_core::error::Result;
use infr_core::progress;
use std::path::PathBuf;
use tracing::debug;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Download a model into the HF Hub cache, returning the resolved GGUF path (a `snapshots/`
/// symlink), or the snapshot directory for a repo with no GGUF, pulled as its model directory.
/// Idempotent: a model already cached is returned without re-downloading. Does NOT check for updates —
/// any cached snapshot satisfies it (the fast path for `infr run`). For an update check see
/// [`pull_latest`].
pub fn pull(r: &ModelRef, cfg: &Config) -> Result<PathBuf> {
    match r {
        ModelRef::Path(p) => Ok(p.clone()),
        ModelRef::Repo { repo, sel } => pull_repo(repo, sel.as_deref(), cfg),
    }
}

/// Like [`pull`] but ALWAYS queries HF for the repo's current `main` commit first and downloads when
/// the cached snapshot is missing or stale (the remote commit moved). A no-op when already up to date
/// (one cheap API call). On any network/API error, falls back to the cached copy if there is one
/// (offline-friendly). This is what `infr pull` runs so a re-pull actually picks up repo updates.
pub fn pull_latest(r: &ModelRef, cfg: &Config) -> Result<PathBuf> {
    match r {
        ModelRef::Path(p) => Ok(p.clone()),
        ModelRef::Repo { repo, sel } => pull_repo_latest(repo, sel.as_deref(), cfg),
    }
}

/// The HuggingFace origin every `resolve`/API URL is built from.
///
/// A parameter rather than a hardcoded literal at each `format!` so the download path can be
/// pointed at a local HTTP server in tests — the only way to exercise resume, the sha256 gate and
/// the concurrency bound against real sockets without reaching huggingface.co from `cargo test`.
/// Production has exactly one value and passes it from here.
pub const HF_ORIGIN: &str = "https://huggingface.co";

fn pull_repo_latest(repo: &str, sel: Option<&str>, cfg: &Config) -> Result<PathBuf> {
    let store = Store::discover()?;
    pull_repo_latest_from(HF_ORIGIN, &store, repo, sel, cfg)
}

fn pull_repo_latest_from(
    origin: &str,
    store: &Store,
    repo: &str,
    sel: Option<&str>,
    cfg: &Config,
) -> Result<PathBuf> {
    let progress = progress::group();
    // Ask HF for the current commit + concrete gguf filename. If the API is unreachable (offline),
    // serve the cached copy matching `sel` (default quant or safetensors directory when `sel` is
    // `None`) rather than failing.
    let (commit, pick, siblings) = match repo_info(origin, repo, sel) {
        Ok(x) => x,
        Err(e) => {
            return match store.resolve_repo(repo, sel) {
                Some(p) => {
                    let msg = format!("hf:{repo}: update check failed ({e}); using cached copy");
                    debug!("{msg}");
                    progress::status_line(&progress, &msg);
                    Ok(p)
                }
                None => Err(e),
            };
        }
    };

    let repo_dir = store.repo_dir(repo)?;
    let target = Target {
        origin,
        repo_dir: &repo_dir,
        repo,
        commit: &commit,
    };
    let snap = target.snapshot();
    let filename = match pick {
        Pick::Gguf(f) => {
            log_download_fallback(repo, sel, &f, &progress);
            f
        }
        Pick::Dir => {
            if crate::hf_dir::cached(&snap) {
                let msg = format!("hf:{repo} already up to date ({commit})");
                debug!("{msg}");
                progress::status_line(&progress, &msg);
            } else {
                let msg = format!("Updating hf:{repo} (safetensors directory) → {commit}");
                debug!("{msg}");
                progress::status_line(&progress, &msg);
            }
            return crate::hf_dir::populate(&target, &siblings, cfg.hub.pull_jobs, &progress);
        }
    };
    // A sharded GGUF needs its WHOLE `-NNNNN-of-MMMMM` set — one shard fails at load.
    let shards = crate::store::shard_set(&filename);
    // Up to date when THIS commit's snapshot already links every present shard blob.
    if shards.iter().all(|f| snap.join(f).exists()) {
        let msg = format!("hf:{repo}:{filename} already up to date ({commit})");
        debug!("{msg}");
        progress::status_line(&progress, &msg);
    } else {
        // `fetch_and_link` content-addresses each shard, so a commit that only moved a sibling
        // (file bytes unchanged) relinks the cached blob — no re-download.
        let msg = format!("Updating hf:{repo}:{filename} → {commit}");
        debug!("{msg}");
        progress::status_line(&progress, &msg);
    }
    // Run either way: an up-to-date snapshot still gets companions a pull from before they existed
    // did not fetch, and a `refs/main` a crash kept from being written.
    populate_snapshot(&target, &shards, &siblings, cfg.hub.pull_jobs, &progress)
}

// ---------------------------------------------------------------------------
// HuggingFace
// ---------------------------------------------------------------------------

fn pull_repo(repo: &str, sel: Option<&str>, cfg: &Config) -> Result<PathBuf> {
    let store = Store::discover()?;
    pull_repo_from(HF_ORIGIN, &store, repo, sel, cfg)
}

fn pull_repo_from(
    origin: &str,
    store: &Store,
    repo: &str,
    sel: Option<&str>,
    cfg: &Config,
) -> Result<PathBuf> {
    // Already cached (any matching snapshot)?
    if let Some(p) = store.resolve_repo(repo, sel) {
        debug!("hf:{repo} ({}) already cached", sel.unwrap_or("default"));
        return Ok(p);
    }

    // Resolve the repo's main commit + the concrete gguf filename for `sel` via the HF model API.
    let (commit, pick, siblings) = repo_info(origin, repo, sel)?;
    let repo_dir = store.repo_dir(repo)?;
    let target = Target {
        origin,
        repo_dir: &repo_dir,
        repo,
        commit: &commit,
    };
    let progress = progress::group();
    let filename = match pick {
        Pick::Gguf(f) => {
            log_download_fallback(repo, sel, &f, &progress);
            f
        }
        Pick::Dir => {
            let msg = format!("Pulling hf:{repo} (safetensors directory)");
            debug!("{msg}");
            progress::status_line(&progress, &msg);
            return crate::hf_dir::populate(&target, &siblings, cfg.hub.pull_jobs, &progress);
        }
    };

    // A sharded GGUF (`-NNNNN-of-MMMMM`) needs its WHOLE set downloaded/linked — a lone shard 1 fails
    // at load. A non-sharded file is a singleton set.
    let shards = crate::store::shard_set(&filename);
    let snap = target.snapshot();
    if shards.iter().all(|f| snap.join(f).exists()) {
        debug!("hf:{repo}:{filename} already cached ({commit})");
    } else {
        let msg = format!("Pulling hf:{repo}:{filename}");
        debug!("{msg}");
        progress::status_line(&progress, &msg);
    }
    populate_snapshot(&target, &shards, &siblings, cfg.hub.pull_jobs, &progress)
}

#[cfg(test)]
#[path = "pull_tests.rs"]
mod tests;
