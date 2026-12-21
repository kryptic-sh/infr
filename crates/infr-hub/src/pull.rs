//! Model download from the HuggingFace hub over plain HTTP (reqwest) — no external CLI
//! (`huggingface-cli`) is ever invoked. Downloads stream into the **shared HF Hub cache**
//! (`~/.cache/huggingface/hub`, the same dir llama.cpp / `huggingface_hub` use) with **resume**
//! (HTTP Range) + a progress bar, and land in HF's `models--<org>--<repo>/{blobs,snapshots,refs}`
//! layout so the result is interchangeable with a `llama-cli -hf` download.
//!
//! This module decides WHICH files a model is and how many are fetched at a time; one file's bytes
//! are [`crate::download`]'s business.

use crate::download::{download_to_blob, has_stream_partial, present_blob, LfsOid};
use crate::http::{api_client, head_client, token, Claim, ConnBudget};
use crate::store::{check_repo_id, is_commit_sha};
use crate::{model_ref::ModelRef, store::Store};
use indicatif::MultiProgress;
use infr_core::config::Config;
use infr_core::error::{Error, Result};
use infr_core::progress;
use infr_core::shutdown::shutdown_requested;
use infr_plat::link::{link_blob, LinkKind};
use reqwest::StatusCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::{
    fs,
    path::{Component, Path, PathBuf},
    time::Duration,
};
use tracing::{debug, info, warn};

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
const HF_ORIGIN: &str = "https://huggingface.co";

/// What a repo is pulled as.
#[derive(Debug, PartialEq, Eq)]
enum Pick {
    /// One GGUF, named by its first shard.
    Gguf(String),
    /// A Hugging Face model directory ([`crate::hf_dir`]): a repo with safetensors weights and no
    /// model GGUF (`mmproj` projector GGUFs are ignored).
    Dir,
}

/// The `resolve` URL for one file of a repo: what a browser would download.
fn resolve_url(origin: &str, repo: &str, filename: &str) -> String {
    format!("{origin}/{repo}/resolve/main/{filename}")
}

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
    // Ask HF for the current commit + concrete gguf filename. If the API is unreachable (offline),
    // serve the cached copy matching `sel` (default quant or safetensors directory when `sel` is
    // `None`) rather than failing.
    let (commit, pick, siblings) = match repo_info(origin, repo, sel) {
        Ok(x) => x,
        Err(e) => {
            return match store.resolve_repo(repo, sel) {
                Some(p) => {
                    info!("hf:{repo}: update check failed ({e}); using cached copy");
                    Ok(p)
                }
                None => Err(e),
            };
        }
    };

    let repo_dir = store.repo_dir(repo)?;
    let snap = repo_dir.join("snapshots").join(&commit);
    let progress = progress::group();
    let filename = match pick {
        Pick::Gguf(f) => {
            log_download_fallback(repo, sel, &f);
            f
        }
        Pick::Dir => {
            if crate::hf_dir::cached(&snap) {
                info!("hf:{repo} already up to date ({commit})");
            } else {
                info!("Updating hf:{repo} (safetensors directory) → {commit}");
            }
            return crate::hf_dir::populate(
                origin,
                &repo_dir,
                repo,
                &commit,
                &siblings,
                cfg.hub.pull_jobs,
                &progress,
            );
        }
    };
    // A sharded GGUF needs its WHOLE `-NNNNN-of-MMMMM` set — one shard fails at load.
    let shards = crate::store::shard_set(&filename);
    // Up to date when THIS commit's snapshot already links every present shard blob.
    if shards.iter().all(|f| snap.join(f).exists()) {
        info!("hf:{repo}:{filename} already up to date ({commit})");
    } else {
        // `fetch_and_link` content-addresses each shard, so a commit that only moved a sibling
        // (file bytes unchanged) relinks the cached blob — no re-download.
        info!("Updating hf:{repo}:{filename} → {commit}");
    }
    // Run either way: an up-to-date snapshot still gets companions a pull from before they existed
    // did not fetch, and a `refs/main` a crash kept from being written.
    populate_snapshot(
        origin,
        &repo_dir,
        repo,
        &commit,
        &shards,
        &siblings,
        cfg.hub.pull_jobs,
        &progress,
    )
}

/// Build `snapshots/<commit>/` in `repo_dir`: fetch and link every file in `shards`, then the
/// [`COMPANIONS`], and only THEN point `refs/main` at the commit. Returns the first shard's link.
///
/// The order is the point. `refs/main` is what [`Store::resolve_repo`] tries first, so writing it
/// before the snapshot is complete — as this used to — leaves an interrupted pull advertising a
/// commit whose files are not there. It is written atomically for the same reason: a torn write
/// would name a commit that does not exist at all.
#[allow(clippy::too_many_arguments)]
pub(crate) fn populate_snapshot(
    origin: &str,
    repo_dir: &Path,
    repo: &str,
    commit: &str,
    shards: &[String],
    siblings: &[String],
    jobs: usize,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    let blobs = repo_dir.join("blobs");
    let snap = repo_dir.join("snapshots").join(commit);
    fs::create_dir_all(&snap).map_err(Error::from)?;
    fetch_all(origin, &blobs, &snap, repo, shards, jobs, progress)?;
    fetch_companions(origin, repo, &blobs, &snap, siblings, progress);
    write_text_atomic(&repo_dir.join("refs").join("main"), commit)?;
    Ok(snap.join(&shards[0]))
}

/// Download one file (or reuse its content-addressed blob) into `snap` as a symlink into `blobs`.
/// Returns the snapshot symlink path. HEADs for the LFS sha256 so a present blob is relinked without
/// a download and a fresh download is verified against it.
///
/// `filename` is an HF `rfilename` and may name a SUBDIRECTORY (`UD-Q4_K_XL/model.gguf`, how
/// unsloth ships its Dynamic quants), so the link's parent is created first — otherwise `symlink`
/// fails ENOENT and the whole pull dies. It is validated by [`is_safe_relative`] before any join:
/// the name comes from a remote API response, and a `..` component in it would make `snap.join`
/// plant a symlink anywhere the user can write.
///
/// Runs on a worker thread when several files are in flight ([`fetch_all`]). Everything it touches
/// is per-FILE — its own `.dl-` temp, its own lockfile, its own progress line — except the two
/// `create_dir_all`s, which are idempotent, and the blob directory, which is content-addressed.
///
/// `max_bytes` caps the download as [`download_to_blob`] describes: `None` for model weights, a
/// cap for a small side file that may arrive without a digest to check it against.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fetch_and_link(
    origin: &str,
    blobs: &Path,
    snap: &Path,
    repo: &str,
    filename: &str,
    mut claim: Claim<'_>,
    max_bytes: Option<u64>,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    let filename = check_relative(filename)?;
    // A stream partial keeps its mode, so this file will take no share: say so now, before the
    // `HEAD`s below, rather than shrinking the first share of every file starting alongside it.
    if has_stream_partial(blobs, filename) {
        claim.stand_aside();
    }
    let url = resolve_url(origin, repo, filename);
    // A HEAD that fails is NOT "this file is not LFS": treating it so downloads a multi-GB blob
    // with no sha256 gate at all. Retry it, and refuse the file if it never answers — unless the
    // snapshot already links it to a blob in this cache (an up-to-date re-pull), which is all that
    // can be checked without the hub: a hub hiccup must not fail a pull that has nothing to fetch.
    // That is NOT a claim the blob was verified (a non-LFS file never is, and a blob short from a
    // crash is not caught without the hub's size); an actual answer — an auth refusal, a `404`, a
    // digest or size that disagrees — still counts.
    let want = match head_lfs_sha_retrying(origin, repo, filename) {
        Ok(want) => want,
        Err(refusal) => {
            let link = snap.join(filename);
            if refusal.unanswered && links_a_blob(&link, filename, blobs) {
                warn!(
                    "{}; keeping the copy already in the cache unchecked",
                    refusal.error
                );
                return Ok(link);
            }
            return Err(refusal.error);
        }
    };
    let hex = match &want {
        Some(w) if present_blob(blobs, w).is_some() => {
            debug!(
                "hf:{repo}:{filename} blob already present; linking → {}",
                w.sha
            );
            w.sha.clone()
        }
        _ => {
            download_to_blob(
                &url,
                blobs,
                filename,
                want.as_ref(),
                max_bytes,
                claim,
                progress,
            )?
            .1
        }
    };
    link_into_snapshot(snap, filename, &hex)
}

/// Make `snap/<filename>` name the blob `hex`, and return that path.
///
/// Safe to run from several processes at once (two `infr run`s auto-pulling the same model): the
/// blob download is serialised by its lock, but this step is not, so it must neither fail on nor
/// tear down another process's finished link. An entry that already names the blob is success. Any
/// other is replaced by building the new link under a unique temporary name beside it and
/// `rename`-ing that over the old one, which is atomic — a reader sees the old entry or the new
/// one, never a moment with neither.
///
/// The link itself comes from [`link_blob`], which falls back to a hard link and then a copy on a
/// filesystem without symlinks; the first such fallback in a process is logged once.
fn link_into_snapshot(snap: &Path, filename: &str, hex: &str) -> Result<PathBuf> {
    static FALLBACK_LOGGED: AtomicBool = AtomicBool::new(false);

    let link = snap.join(check_relative(filename)?);
    let parent = link.parent().unwrap_or(snap);
    fs::create_dir_all(parent).map_err(Error::from)?; // subdirectory rfilename
    let target = blob_link_target(filename, hex);
    if names_blob(&link, &target) {
        return Ok(link);
    }
    let temp = fresh_temp_beside(&link)?;
    let kind = link_blob(&target, &temp).map_err(Error::from)?;
    if let Err(e) = fs::rename(&temp, &link) {
        let _ = fs::remove_file(&temp);
        return Err(Error::Other(format!("linking {link:?} -> {target}: {e}")));
    }
    if kind != LinkKind::Symlink && !FALLBACK_LOGGED.swap(true, Ordering::Relaxed) {
        match kind {
            LinkKind::HardLink => warn!(
                "the model cache at {} does not support symbolic links; snapshot files are hard \
                 links to their blobs instead",
                snap.display()
            ),
            _ => warn!(
                "the model cache at {} supports neither symbolic nor hard links; snapshot files \
                 are COPIES of their blobs, which doubles the disk space each model takes",
                snap.display()
            ),
        }
    }
    debug!("linked {link:?} -> {target} ({kind:?})");
    Ok(link)
}

/// Does `link` name SOME blob in `blobs` — a symlink whose target is a `blobs/<sha256>` entry, or
/// a hard link to one — as far as can be told without the hub? A copy (the last link fallback) is
/// not recognised: nothing local says which blob it was copied from.
fn links_a_blob(link: &Path, filename: &str, blobs: &Path) -> bool {
    let symlinked = fs::read_link(link)
        .ok()
        .and_then(|t| t.file_name().and_then(|n| n.to_str()).map(str::to_owned))
        .filter(|sha| is_sha256(sha));
    if let Some(sha) = symlinked {
        return names_blob(link, &blob_link_target(filename, &sha));
    }
    fs::symlink_metadata(link).is_ok_and(|m| m.is_file())
        && fs::read_dir(blobs)
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| {
                e.file_name().to_str().is_some_and(is_sha256)
                    && infr_plat::link::is_same_file(link, &e.path()).unwrap_or(false)
            })
}

/// Does `link` already name the blob at the relative `target`?
///
/// - A symlink must point at exactly `target`, and resolve.
/// - A hard link (the first fallback) is recognised by file identity: it IS the blob.
/// - A copy (the last fallback) can only be judged by its size — the best check short of hashing
///   the whole file, which this fast path deliberately does not do. It is not a half-written copy:
///   copies are built under a temporary name and renamed into place whole.
fn names_blob(link: &Path, target: &str) -> bool {
    let Ok(meta) = fs::symlink_metadata(link) else {
        return false;
    };
    if meta.file_type().is_symlink() {
        return fs::read_link(link)
            .is_ok_and(|t| t.components().eq(Path::new(target).components()))
            && link.exists();
    }
    let blob = link.parent().unwrap_or(link).join(target);
    meta.is_file()
        && (infr_plat::link::is_same_file(link, &blob).unwrap_or(false)
            || fs::metadata(&blob).is_ok_and(|b| b.len() == meta.len()))
}

/// Fetch and link every file in `files`, over at most `jobs` connections IN TOTAL.
///
/// One HTTPS connection to the HF CDN — not the link — is what caps a download (see
/// [`infr_core::config::HubCfg::pull_jobs`] for the measurement), and there are two ways to spend
/// more of them: on several FILES at once, and on several RANGES of one file
/// ([`crate::ranged`]). `jobs` bounds the two TOGETHER, through one [`ConnBudget`] shared by
/// everything this pull starts — the alternative, a bound per axis, multiplies into `jobs × jobs`
/// sockets on a repo whose shard count is the publisher's choice (`DeepSeek-V3.2-REAP` ships 236).
///
/// How the allowance divides is decided by the work rather than by a setting. Each file worker
/// holds one permit for its lifetime, so `min(files, jobs)` of them run. Every file of more than
/// one chunk is fetched as ranges (when the server serves them), starting on its worker's
/// connection plus its share of what is spare: a single-file repo's file takes every permit, files
/// that start together split the spare ones between them ([`crate::http::Claim`]), and a 236-shard
/// repo has nothing spare, so each file starts on one connection. A worker that runs out of files
/// returns its permit, and the downloads still going take it at their next chunk boundary — so the
/// last file of a shard set ends up on the whole allowance, as long as it still has that many
/// unclaimed chunks (a worker is only started for a chunk nobody has claimed). Range workers only
/// ever TRY to take a permit, so they can never keep a file worker waiting.
///
/// The work queue is one shared cursor, so each file is handed to exactly one worker and the order
/// is still shard 1 first. A failure sets `stop`, which keeps the other workers from CLAIMING more
/// files (an in-flight transfer is not interruptible and runs to its own end) — without it, a
/// missing shard 1 would be followed by cheerfully downloading the other 200 GB. That matches the
/// sequential loop this replaced, which stopped at the first `?`.
///
/// `jobs = 0` and `jobs = 1` both mean strictly one connection, one file at a time: a fresh
/// download is one request with no probe, which is the pre-concurrency behaviour and stays
/// available for a metered link. A ranged partial already on disk is finished as ranges on that
/// connection (see `HubCfg::pull_jobs`).
pub(crate) fn fetch_all(
    origin: &str,
    blobs: &Path,
    snap: &Path,
    repo: &str,
    files: &[String],
    jobs: usize,
    progress: &MultiProgress,
) -> Result<()> {
    let budget = ConnBudget::new(jobs.max(1));
    // One permit per file worker, taken up front — so `workers` is what the budget actually
    // granted rather than a number computed alongside it that could drift from it. Each comes with
    // the claim its first file starts on, registered here rather than on the worker's thread so
    // that every file starting now is counted before any of them takes its share.
    let primaries: Vec<_> = budget
        .acquire_up_to(files.len().min(jobs.max(1)))
        .into_iter()
        .map(|permit| (permit, budget.claim()))
        .collect();
    let workers = primaries.len();
    if files.len() > 1 {
        info!(
            "hf:{repo}: {} files to fetch, {workers} at a time",
            files.len()
        );
    }
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let failures: Vec<Error> = std::thread::scope(|scope| {
        let handles: Vec<_> = primaries
            .into_iter()
            .map(|(permit, first)| {
                let (budget, next, stop) = (&budget, &next, &stop);
                scope.spawn(move || {
                    // Dropped when this worker runs out of files, handing its connection to the
                    // downloads still going, which take it at their next chunk boundary.
                    let _permit = permit;
                    let mut first = Some(first);
                    // `shutdown_requested()` stops claiming new FILES; it does not set `stop`,
                    // which means "a worker failed" and would misreport a Ctrl-C as a failure.
                    while !stop.load(Ordering::Relaxed) && !shutdown_requested() {
                        // Registered before the file is picked, like the first one: a claim that
                        // finds the queue empty is dropped and counts for nothing.
                        let claim = first.take().unwrap_or_else(|| budget.claim());
                        let Some(f) = files.get(next.fetch_add(1, Ordering::Relaxed)) else {
                            break;
                        };
                        if let Err(e) =
                            // Model blobs are legitimately multi-GB: never capped.
                            fetch_and_link(
                                origin, blobs, snap, repo, f, claim, None, progress,
                            )
                        {
                            stop.store(true, Ordering::Relaxed);
                            return Some(e);
                        }
                    }
                    None
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| match h.join() {
                Ok(e) => e,
                // A worker panicked: report it rather than let `join`'s `Err` vanish into a
                // successful-looking pull.
                Err(_) => Some(Error::Other(
                    "download worker panicked; see the panic message above".into(),
                )),
            })
            .collect()
    });
    // Each worker returns at most one error, and more than one can fail in the window before `stop`
    // latches. Report one — in worker order, which says nothing about which failed first — and keep
    // the others visible rather than dropping them silently.
    let mut failures = failures.into_iter();
    match failures.next() {
        // Stopping early on the shutdown latch is not success: files are left unclaimed, and a
        // caller that took `Ok(())` at face value would go on to load a model that is not there.
        // The partials stay on disk for the next run to resume — only the OUTCOME is an error.
        None if shutdown_requested() => Err(Error::Aborted),
        None => Ok(()),
        Some(first) => {
            for e in failures {
                debug!("hf:{repo}: further download failure: {e}");
            }
            Err(first)
        }
    }
}

/// The RELATIVE symlink target stored in a snapshot for the blob `hex`, as `huggingface_hub` writes
/// it: enough `..` segments to climb from the link's own directory back to `models--<org>--<repo>/`,
/// then `blobs/<hex>`.
///
/// `snapshots/<commit>/<file>` is two levels down from the repo dir → `../../blobs/<hex>`; every
/// extra directory in `rel` (`snapshots/<commit>/UD-Q4_K_XL/<file>`) adds one more `..`. Hardcoding
/// `../../` — as this used to — silently produces a DANGLING link for a subdirectory GGUF, which
/// reads as "not cached" and re-downloads multiple GB on every run. The link must also stay valid
/// when the whole hub dir is moved, and stay byte-identical to what `huggingface_hub` / llama.cpp
/// would write, since the two share this cache (see the module header).
pub(crate) fn blob_link_target(rel: &str, hex: &str) -> String {
    // Depth of the link BELOW the repo dir = 2 (`snapshots/<commit>`) + directories inside `rel`.
    let dirs = Path::new(rel).components().count().saturating_sub(1);
    let mut target = String::new();
    for _ in 0..(2 + dirs) {
        target.push_str("../");
    }
    target.push_str("blobs/");
    target.push_str(hex);
    target
}

/// True when `name` may be `join`ed onto a local directory without escaping it: non-empty, relative,
/// and built purely of ordinary path components. Subdirectories are ALLOWED (`UD-Q4_K_XL/m.gguf` is
/// a real HF `rfilename`); `..`, `.`, a leading `/`, and a Windows prefix/drive are not.
///
/// The check is component-based rather than a substring scan on purpose: `Path`'s own parser is what
/// `join` will use, so agreeing with it is correct by construction, and a name like `a..b.gguf` (no
/// `..` component) is not falsely rejected. Every snapshot-side path here is built from a filename
/// the remote model API handed us, so an unvalidated join is an arbitrary-file-write primitive for
/// a malicious or compromised API response.
fn is_safe_relative(name: &str) -> bool {
    !name.is_empty()
        && Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// [`is_safe_relative`] as a guard, naming the rejected value so a genuinely odd repo is debuggable.
fn check_relative(name: &str) -> Result<&str> {
    if is_safe_relative(name) {
        Ok(name)
    } else {
        Err(Error::Other(format!(
            "refusing unsafe remote filename {name:?}: must be a relative path with no '..' components"
        )))
    }
}

/// HEAD the resolve URL to read the file's LFS sha256 (HF's `X-Linked-Etag`) and size
/// (`X-Linked-Size`) WITHOUT downloading the body — so a commit bump that left the file unchanged
/// can relink the cached blob, and so the download can verify the body against it. Returns
/// `Ok(Some(oid))` for an LFS file, `Ok(None)` for a non-LFS file (a `2xx` with no
/// `X-Linked-Etag`), and `Err` on a transport failure, an error status, or a redirect it will not
/// follow. The plain `ETag` is a quoted md5, NOT the content sha256, so it is deliberately never
/// used here — treating it as a sha would defeat both the relink fast-path and integrity
/// verification.
///
/// Redirects are handled by hand (the client follows none) because the sha header is on
/// huggingface.co's own `302` to the CDN, not the CDN's final `200`: a redirect CARRYING the digest
/// is that hop and is the answer. A redirect WITHOUT it is something else — HF answers `307` to the
/// new path for a renamed or moved repo — and reading it as "not LFS" is what let such a pull
/// download a multi-GB model with no sha256 gate. So a same-host one is followed (up to
/// [`MAX_HEAD_REDIRECTS`]), keeping the token exactly as the download client's redirect policy
/// does for a same-host hop, and an off-host one, which no HF file needs, is refused. The download
/// of a file without a digest holds to the same rule
/// ([`crate::http::same_host_download_client`]), so a HEAD that failed without an answer does not
/// let the GET go off-host.
fn head_lfs_sha(
    origin: &str,
    repo: &str,
    filename: &str,
) -> std::result::Result<Option<LfsOid>, HeadFailure> {
    let client = head_client().map_err(|e| HeadFailure::definitive(e.to_string()))?;
    let first = resolve_url(origin, repo, filename);
    let mut url = reqwest::Url::parse(&first)
        .map_err(|e| HeadFailure::definitive(format!("HEAD {first}: {e}")))?;
    for _ in 0..=MAX_HEAD_REDIRECTS {
        let mut req = client.head(url.clone());
        if let Some(t) = token() {
            req = req.bearer_auth(t);
        }
        // A request that never got an answer — refused, reset, timed out — can go through on a
        // fresh connection, as a chunk does in `crate::ranged`.
        let resp = req.send().map_err(|e| HeadFailure {
            msg: format!("HEAD {url}: {e}"),
            transient: true,
            unanswered: true,
        })?;
        // Only an answer about the file itself says whether it has a digest. An error status
        // carries no `X-Linked-Etag` either, and reading that as "not LFS" is what dropped the
        // sha256 gate.
        let status = resp.status();
        if !(status.is_success() || status.is_redirection()) {
            let transient = status.is_server_error()
                || status == StatusCode::TOO_MANY_REQUESTS
                || status == StatusCode::REQUEST_TIMEOUT;
            let hint = match status {
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                    " — the repo is gated or private: set HF_TOKEN to a token that has access"
                }
                StatusCode::NOT_FOUND => {
                    " — no such repo or file (HF also answers 404 for a private repo without a \
                     token)"
                }
                _ => "",
            };
            return Err(HeadFailure {
                msg: format!("HEAD {url}: HTTP {status}{hint}"),
                transient,
                unanswered: transient,
            });
        }
        if let Some(oid) = lfs_oid(resp.headers()) {
            return Ok(Some(oid));
        }
        if status.is_success() {
            return Ok(None);
        }
        let next = resp
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|loc| url.join(loc).ok())
            .ok_or_else(|| {
                HeadFailure::unanswered(format!(
                    "HEAD {url}: HTTP {status} with no usable Location and no LFS digest"
                ))
            })?;
        if next.origin() != url.origin() {
            return Err(HeadFailure::unanswered(format!(
                "HEAD {url}: redirected off-host to {next} without an LFS sha256; refusing to \
                 download it unverified"
            )));
        }
        debug!("HEAD {url}: HTTP {status} → {next}");
        url = next;
    }
    Err(HeadFailure::unanswered(format!(
        "HEAD {first}: more than {MAX_HEAD_REDIRECTS} redirects without an LFS sha256"
    )))
}

/// Same-host redirects [`head_lfs_sha`] follows before giving up. A renamed repo is one hop; the
/// bound only exists so a redirect loop ends.
const MAX_HEAD_REDIRECTS: usize = 5;

/// The LFS identity a `HEAD` answer advertises, or `None` when it carries no well-formed
/// `X-Linked-Etag`. A malformed `X-Linked-Size` is dropped rather than trusted: the sha256 alone
/// still gates the body.
fn lfs_oid(headers: &reqwest::header::HeaderMap) -> Option<LfsOid> {
    let sha = headers
        .get("x-linked-etag")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim_matches('"').to_ascii_lowercase())
        .filter(|s| is_sha256(s))?;
    let size = headers
        .get("x-linked-size")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse().ok());
    Some(LfsOid { sha, size })
}

/// Why [`head_lfs_sha`] got no answer about the file, and whether asking again can change that.
struct HeadFailure {
    msg: String,
    /// A transport failure, `408`, `429` or `5xx`. Anything else (an auth refusal, a `404`) is the
    /// server's settled answer, and repeating the request only delays reporting it.
    transient: bool,
    /// No answer about the FILE was obtained: a transient failure, or a redirect this client will
    /// not follow. Unlike an auth refusal or a `404`, that says nothing about the file, so a blob
    /// already linked for it is kept rather than failing the pull (see [`fetch_and_link`]).
    unanswered: bool,
}

impl HeadFailure {
    fn definitive(msg: String) -> Self {
        Self {
            msg,
            transient: false,
            unanswered: false,
        }
    }

    fn unanswered(msg: String) -> Self {
        Self {
            msg,
            transient: false,
            unanswered: true,
        }
    }
}

/// Why [`head_lfs_sha_retrying`] gave up: the error to report, the underlying failure message, and
/// whether the file was never answered for at all ([`HeadFailure::unanswered`]).
struct HeadRefusal {
    error: Error,
    reason: String,
    unanswered: bool,
}

/// Tries [`head_lfs_sha`] gets for a model file before the file is refused. The HEAD is a few-KB
/// request, so a transient failure (a dropped connection, a `5xx`) is cheap to repeat.
const HEAD_ATTEMPTS: u32 = 3;

/// Wait before retry `n` is `n` times this. Short under test, where the local origin is the only
/// thing being waited on.
const HEAD_RETRY_BACKOFF: Duration = if cfg!(test) {
    Duration::from_millis(10)
} else {
    Duration::from_secs(1)
};

/// [`head_lfs_sha`] with a transient failure retried up to [`HEAD_ATTEMPTS`] times. A definitive
/// one fails at once with its own status, so an auth or not-found answer is reported as what it
/// is. Either way the caller gets an error rather than a file downloaded unverified.
fn head_lfs_sha_retrying(
    origin: &str,
    repo: &str,
    filename: &str,
) -> std::result::Result<Option<LfsOid>, HeadRefusal> {
    let mut attempt = 1;
    loop {
        match head_lfs_sha(origin, repo, filename) {
            Ok(sha) => return Ok(sha),
            Err(f) if !f.transient => {
                return Err(HeadRefusal {
                    error: Error::Other(format!("hf:{repo}:{filename}: {}", f.msg)),
                    reason: f.msg,
                    unanswered: f.unanswered,
                });
            }
            Err(f) if attempt >= HEAD_ATTEMPTS || shutdown_requested() => {
                return Err(HeadRefusal {
                    error: Error::Other(format!(
                        "hf:{repo}:{filename}: cannot read its LFS sha256, refusing to download \
                         it unverified: {}",
                        f.msg
                    )),
                    reason: f.msg,
                    unanswered: true,
                });
            }
            Err(f) => {
                warn!(
                    "{}; retrying (attempt {} of {HEAD_ATTEMPTS})",
                    f.msg,
                    attempt + 1
                );
                std::thread::sleep(HEAD_RETRY_BACKOFF * attempt);
                attempt += 1;
            }
        }
    }
}

/// True for a lowercase hex sha256 digest: exactly 64 hex digits.
fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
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
    let filename = match pick {
        Pick::Gguf(f) => {
            log_download_fallback(repo, sel, &f);
            f
        }
        Pick::Dir => {
            info!("Pulling hf:{repo} (safetensors directory)");
            return crate::hf_dir::populate(
                origin,
                &repo_dir,
                repo,
                &commit,
                &siblings,
                cfg.hub.pull_jobs,
                &progress::group(),
            );
        }
    };

    // A sharded GGUF (`-NNNNN-of-MMMMM`) needs its WHOLE set downloaded/linked — a lone shard 1 fails
    // at load. A non-sharded file is a singleton set.
    let shards = crate::store::shard_set(&filename);
    let snap = repo_dir.join("snapshots").join(&commit);
    if shards.iter().all(|f| snap.join(f).exists()) {
        debug!("hf:{repo}:{filename} already cached ({commit})");
    } else {
        info!("Pulling hf:{repo}:{filename}");
    }
    populate_snapshot(
        origin,
        &repo_dir,
        repo,
        &commit,
        &shards,
        &siblings,
        cfg.hub.pull_jobs,
        &progress::group(),
    )
}

/// Query the HF model API for `repo`: return `(commit_sha, what to pull, sibling_filenames)` for
/// selector `sel`. The sibling list lets the caller fetch companion files (see [`fetch_companions`])
/// without a second API round-trip.
///
/// A GGUF matching `sel` is what is pulled. A repo with no model GGUF (`mmproj` projector GGUFs
/// are ignored) is pulled as a model directory when it is one ([`crate::hf_dir::is_model_dir`])
/// and no selector was given: a directory has no quants to choose between.
fn repo_info(origin: &str, repo: &str, sel: Option<&str>) -> Result<(String, Pick, Vec<String>)> {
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
fn log_download_fallback(repo: &str, sel: Option<&str>, file: &str) {
    if let Some(msg) = crate::store::fallback_notice(repo, sel, file) {
        info!("{msg}");
    }
}

/// What to pull from a repo listing `names`, for selector `sel`; see [`repo_info`].
fn pick(repo: &str, names: &[String], sel: Option<&str>) -> Result<Pick> {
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

/// Small non-GGUF sibling files worth caching NEXT TO the GGUF. `generation_config.json` carries the
/// model's own recommended sampling (temperature/top_k/top_p) — the CLI reads it beside the model to
/// seed `infr run`/`serve` defaults (see infr-cli's `model_sampling_defaults`). Kept deliberately
/// tiny: only files the engine actually consumes belong here.
const COMPANIONS: &[&str] = &["generation_config.json"];

/// Hard ceiling on a companion download, enforced DURING streaming (see
/// [`crate::download::download_to_blob`]).
///
/// A companion is the one file in the snapshot that may legitimately arrive unverified: HF only
/// advertises an `X-Linked-Etag` sha256 for LFS objects, and a small `generation_config.json` is
/// usually stored as a plain (non-LFS) blob, so there is nothing to check the body against. Without
/// a cap, "unverified" also means "unbounded": a hostile mirror, a misrouted redirect or simply a
/// broken proxy answering with a multi-GB body writes all of it into the user's HF cache before
/// anyone notices, and the failure is disk exhaustion, not a bad config.
///
/// 1 MiB is chosen as generous-but-finite. The real files are under 2 KB (a handful of sampling
/// keys), so this is ~500x headroom — no plausible companion is ever refused — while bounding the
/// worst case to a single megabyte of wasted I/O that is then deleted. The cap deliberately does
/// NOT apply to the model blob path: a GGUF is legitimately multi-GB and is sha256-verified.
pub(crate) const MAX_COMPANION_BYTES: u64 = 1 << 20;

/// Download any [`COMPANIONS`] the repo lists into `snap` (the GGUF's snapshot dir, so they sit
/// beside it), content-addressed + symlinked exactly like the GGUF. Idempotent (skips a present
/// link) and STRICTLY NON-FATAL: a companion that's absent, unlisted, or fails to download never
/// fails the model pull — it's a convenience, not a requirement. `siblings` is the repo file list
/// already fetched by [`repo_info`], so an absent companion costs zero network calls.
///
/// A companion is HEADed for its LFS sha256 exactly like the GGUF ([`fetch_and_link`]) and the
/// digest is passed through to the download, so an LFS companion is integrity-checked to the same
/// standard as the model blob it sits next to. That symmetry is the point: `generation_config.json`
/// feeds the CLI's sampling defaults (temperature/top_k/top_p), and having ONE unverified file in
/// a snapshot whose every other byte is content-addressed is the gap, not the blast radius. A
/// NON-LFS companion has no `X-Linked-Etag` and therefore stays unverified — that is expected and
/// fine, and [`MAX_COMPANION_BYTES`] is what keeps that case bounded.
///
/// Both new failure modes stay inside the non-fatal contract: a sha mismatch or an over-cap body
/// is a `debug!` and a skipped companion, never a failed model pull.
///
/// Deliberately NOT part of the [`fetch_all`] fan-out: this is one sub-2-KB file, so a connection
/// spent on it buys nothing, and it runs after the shards precisely so it cannot take a slot from
/// them.
pub(crate) fn fetch_companions(
    origin: &str,
    repo: &str,
    blobs: &Path,
    snap: &Path,
    siblings: &[String],
    progress: &MultiProgress,
) {
    for &name in COMPANIONS {
        if !siblings.iter().any(|s| s == name) {
            continue; // repo doesn't ship it
        }
        // Belt-and-braces: COMPANIONS is a compile-time list of plain filenames, but this is a join
        // of a name that was matched against remote data — keep the guard where the join is.
        if check_relative(name).is_err() {
            continue;
        }
        let link = snap.join(name);
        if link.exists() {
            continue; // already cached
        }
        let url = resolve_url(origin, repo, name);
        // Same integrity path as the GGUF: HEAD for the LFS sha256 and hand it to the download so
        // the body is verified (and a present blob relinked without a transfer). `Ok(None)` = the
        // file is not LFS, so no digest exists; a HEAD error degrades to the same
        // unverified-but-capped path rather than skipping the companion — a skipped companion is
        // never fetched again once the model is cached — but says so where the user can see it.
        // "Unverified" never means "from anywhere": the download of a body with no digest follows
        // redirects only on the host it asked, so a HEAD that refused an off-host redirect is not
        // undone by the GET.
        let want = match head_lfs_sha_retrying(origin, repo, name) {
            Ok(sha) => sha,
            Err(refusal) => {
                warn!(
                    "hf:{repo}: companion {name} will not be integrity-checked ({})",
                    refusal.reason
                );
                None
            }
        };
        // No connection budget: a companion is a sub-2-KB file and splitting it across ranges
        // would be more requests than bytes.
        let none = ConnBudget::new(0);
        let dl = download_to_blob(
            &url,
            blobs,
            name,
            want.as_ref(),
            Some(MAX_COMPANION_BYTES),
            none.claim(),
            progress,
        );
        match dl.and_then(|(_, hex, _)| link_into_snapshot(snap, name, &hex)) {
            Ok(_) => info!("hf:{repo}: cached companion {name}"),
            Err(e) => debug!("hf:{repo}: companion {name} not cached ({e})"),
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A temporary name beside `path` to build its replacement under before renaming it into place:
/// [`temp_name`] with this process's id, its random [`process_token`] and a per-process sequence.
///
/// The token is what makes the name this process's alone. A pid is unique only within one host
/// and PID namespace, and an HF cache is often shared beyond that — two containers that are both
/// pid 1 on one mounted cache, an NFS home — so a pid-only name could be another live process's
/// in-flight temp. Anything found at a name carrying our own token can only be our own leftover,
/// so it is removed first; other processes' stale temps are left alone.
fn fresh_temp_beside(path: &Path) -> Result<PathBuf> {
    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    let temp = temp_name(
        path,
        std::process::id(),
        process_token(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed),
    );
    clear_stale_temp(&temp)?;
    Ok(temp)
}

/// `.<name>.<pid>-<token>-<seq>.tmp` beside `path`, the token in hex.
fn temp_name(path: &Path, pid: u32, token: u64, seq: usize) -> PathBuf {
    let parent = path.parent().unwrap_or(Path::new("."));
    let base = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    parent.join(format!(".{base}.{pid}-{token:016x}-{seq}.tmp"))
}

/// A random value fixed for the life of this process, from std's randomly keyed `RandomState` —
/// the same source `infr_core`'s kernel cache uses for its marker names.
fn process_token() -> u64 {
    static TOKEN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TOKEN.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        std::hash::RandomState::new().build_hasher().finish()
    })
}

/// Remove a leftover at temporary name `temp` (see [`fresh_temp_beside`]); none there is fine.
fn clear_stale_temp(temp: &Path) -> Result<()> {
    match fs::remove_file(temp) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(Error::from(e)),
        _ => Ok(()),
    }
}

/// Write `text` to `path` atomically, creating parent directories: the text goes to a unique
/// temporary name beside it and is committed over `path` in one rename, so a reader — or a crash —
/// sees the old contents or the new, never a torn or empty file.
pub(crate) fn write_text_atomic(path: &Path, text: &str) -> Result<()> {
    let parent = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(Error::from)?;
    let temp = fresh_temp_beside(path)?;
    let written =
        fs::write(&temp, text).and_then(|()| infr_plat::persist::commit_file(&temp, path));
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written.map_err(Error::from)
}

#[cfg(test)]
#[path = "pull_tests.rs"]
mod tests;
