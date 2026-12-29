//! What a repo holds, as the HF model API lists it, and which of it a selector pulls.

use crate::http::{api_client, token};
use crate::snapshot::check_relative;
use crate::store::{check_repo_id, is_commit_sha};
use indicatif::MultiProgress;
use infr_core::error::{Error, Result};
use infr_core::progress;
use tracing::debug;

/// What a repo is pulled as.
#[derive(Debug, PartialEq, Eq)]
pub enum Pick {
    /// One GGUF, named by its first shard.
    Gguf(String),
    /// A Hugging Face model directory ([`crate::hf_dir`]): a repo with safetensors weights and no
    /// model GGUF (`mmproj` projector GGUFs are ignored).
    Dir,
}

/// Query the HF model API for `repo`: return `(commit_sha, what to pull, sibling_filenames)` for
/// selector `sel`. The sibling list lets the caller fetch companion files (see [`fetch_companions`])
/// without a second API round-trip.
///
/// A GGUF matching `sel` is what is pulled. A repo with no model GGUF (`mmproj` projector GGUFs
/// are ignored) is pulled as a model directory when it is one ([`crate::hf_dir::is_model_dir`])
/// and no selector was given: a directory has no quants to choose between.
///
/// [`fetch_companions`]: crate::fetch::fetch_companions
pub fn repo_info(
    origin: &str,
    repo: &str,
    sel: Option<&str>,
) -> Result<(String, Pick, Vec<String>)> {
    // Before any request: an id that is not a repo id must not reach the Hub as a path, carrying
    // the token.
    check_repo_id(repo)?;
    let url = format!("{origin}/api/models/{repo}");
    debug!("GET {url}");
    let mut req = api_client()?.get(&url);
    if let Some(t) = token() {
        req = req.bearer_auth(t);
    }
    let resp = req
        .send()
        .map_err(|e| Error::Other(format!("HF API request: {e}")))?;
    if !resp.status().is_success() {
        return Err(Error::Other(format!(
            "HF API failed: HTTP {}",
            resp.status()
        )));
    }

    #[derive(serde::Deserialize)]
    struct Sibling {
        rfilename: String,
    }
    #[derive(serde::Deserialize)]
    struct ModelInfo {
        sha: String,
        siblings: Vec<Sibling>,
    }
    let info: ModelInfo = resp
        .json()
        .map_err(|e| Error::Other(format!("parsing HF API response: {e}")))?;

    let names: Vec<String> = info.siblings.into_iter().map(|s| s.rfilename).collect();
    // The commit names `snapshots/<commit>/` and comes from a remote response. Only a 40-digit
    // sha is one directory deep, which `blob_link_target` assumes; anything else (`a/b`, `..`)
    // would leave every snapshot link dangling or climb out of the cache.
    if !is_commit_sha(&info.sha) {
        return Err(Error::Other(format!(
            "HF API returned an invalid commit sha {:?}",
            info.sha
        )));
    }
    let pick = pick(repo, &names, sel)?;
    Ok((info.sha, pick, names))
}

/// Log which file a bare `repo` fell back to, where the download path commits to pulling it.
pub fn log_download_fallback(repo: &str, sel: Option<&str>, file: &str, progress: &MultiProgress) {
    if let Some(msg) = crate::store::fallback_notice(repo, sel, file) {
        debug!("{msg}");
        progress::status_line(progress, &msg);
    }
}

/// What to pull from a repo listing `names`, for selector `sel`; see [`repo_info`].
pub fn pick(repo: &str, names: &[String], sel: Option<&str>) -> Result<Pick> {
    if let Some(file) = crate::store::pick_gguf(names, sel, true) {
        // Reject a traversing `rfilename` at the boundary where it enters the system, before it
        // is ever joined onto a local path (`shard_set` derives more names from it, all sharing
        // its directory).
        check_relative(&file)?;
        return Ok(Pick::Gguf(file));
    }
    let has_any_gguf = names.iter().any(|n| n.to_lowercase().ends_with(".gguf"));
    let has_model_gguf = names
        .iter()
        .any(|n| n.to_lowercase().ends_with(".gguf") && !crate::store::is_mmproj(n));
    if !has_model_gguf && crate::hf_dir::is_model_dir(names) {
        return match sel {
            None => Ok(Pick::Dir),
            Some(s) => Err(Error::Other(format!(
                "{repo} is a safetensors model directory, which has no quant to select: pull it \
                 without ':{s}'"
            ))),
        };
    }
    Err(Error::Other(match sel {
        Some(s) => format!("no .gguf matching '{s}' in {repo}"),
        None if has_any_gguf => format!(
            "only mmproj projector .gguf files found in {repo}; no model .gguf or safetensors \
             model directory"
        ),
        None => format!("no .gguf files or safetensors model directory found in {repo}"),
    }))
}
