//! Getting files into a snapshot: which are already there, how many are fetched at a time, and
//! the companions beside a GGUF. One file's bytes are [`crate::download`]'s business.

use crate::blobs::{has_stream_partial, sized_blob};
use crate::download::download_to_blob;
use crate::head::{head_lfs_sha_retrying, resolve_url};
use crate::http::{Claim, ConnBudget, Permit};
use crate::snapshot::{check_relative, link_into_snapshot, links_a_blob, write_text_atomic};
use indicatif::MultiProgress;
use infr_core::error::{Error, Result};
use infr_core::progress;
use infr_core::shutdown::shutdown_requested;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tracing::{debug, warn};

/// One commit of a repo as a fetch's target: the hub, the cache's directory for the repo, the repo
/// and the commit.
pub struct Target<'a> {
    pub(crate) origin: &'a str,
    pub(crate) repo_dir: &'a Path,
    pub(crate) repo: &'a str,
    pub(crate) commit: &'a str,
}

impl Target<'_> {
    /// Where the repo's content-addressed blobs are.
    pub(crate) fn blobs(&self) -> PathBuf {
        self.repo_dir.join("blobs")
    }

    /// Where this commit's links to them are.
    pub(crate) fn snapshot(&self) -> PathBuf {
        self.repo_dir.join("snapshots").join(self.commit)
    }
}

/// Build the `target`'s `snapshots/<commit>/`: fetch and link every file in `shards`, then the
/// [`COMPANIONS`], and only THEN point `refs/main` at the commit. Returns the first shard's link.
///
/// The order is the point. `refs/main` is what [`Store::resolve_repo`] tries first, so writing it
/// before the snapshot is complete would leave an interrupted pull advertising a commit whose files
/// are not there. It is written atomically for the same reason: a torn write would name a commit
/// that does not exist at all.
///
/// [`Store::resolve_repo`]: crate::store::Store::resolve_repo
pub fn populate_snapshot(
    target: &Target<'_>,
    shards: &[String],
    siblings: &[String],
    jobs: usize,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    let snap = target.snapshot();
    fs::create_dir_all(&snap).map_err(Error::from)?;
    fetch_all(target, shards, jobs, progress)?;
    fetch_companions(target, siblings, progress);
    write_text_atomic(&target.repo_dir.join("refs").join("main"), target.commit)?;
    // The pull passes what `shard_set` returned, which is never empty.
    let first = shards.first().expect("`shard_set` returns no empty set");
    Ok(snap.join(first))
}

/// Download one file (or reuse its content-addressed blob) into the `target`'s snapshot as a
/// symlink into its blobs. Returns the snapshot symlink path. HEADs for the LFS sha256 so a present
/// blob is relinked without a download and a fresh download is verified against it.
///
/// `filename` is an HF `rfilename` and may name a SUBDIRECTORY (`UD-Q4_K_XL/model.gguf`, how
/// unsloth ships its Dynamic quants), so the link's parent is created first — otherwise `symlink`
/// fails ENOENT and the whole pull dies. It is validated by [`is_safe_relative`] before any join:
/// the name comes from a remote API response, and a `..` component in it would make joining it onto
/// the snapshot plant a symlink anywhere the user can write.
///
/// Runs on a worker thread when several files are in flight ([`fetch_all`]). Everything it touches
/// is per-FILE — its own `.dl-` temp, its own lockfile, its own progress line — except the two
/// `create_dir_all`s, which are idempotent, and the blob directory, which is content-addressed.
///
/// `max_bytes` caps the download as [`download_to_blob`] describes: `None` for model weights, a
/// cap for a small side file that may arrive without a digest to check it against.
///
/// [`is_safe_relative`]: crate::snapshot::is_safe_relative
pub fn fetch_and_link(
    target: &Target<'_>,
    filename: &str,
    mut claim: Claim<'_>,
    max_bytes: Option<u64>,
    progress: &MultiProgress,
) -> Result<PathBuf> {
    let filename = check_relative(filename)?;
    let Target { origin, repo, .. } = *target;
    let (blobs, snap) = (&target.blobs(), &target.snapshot());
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
        Some(w) if sized_blob(blobs, w).is_some() => {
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

/// Fetch and link every file in `files`, over at most `jobs` connections IN TOTAL.
///
/// One HTTPS connection to the HF CDN — not the link — is what caps a download (see
/// [`infr_core::config::HubCfg::pull_jobs`] for the measurement), and there are two ways to spend
/// more of them: on several FILES at once, and on several RANGES of one file ([`crate::ranged`]).
/// `jobs` bounds the two TOGETHER, through one [`ConnBudget`] shared by everything this pull starts
/// — the alternative, a bound per axis, multiplies into `jobs × jobs` sockets on a repo whose shard
/// count is the publisher's choice, and some ship hundreds.
///
/// How the allowance divides is decided by the work rather than by a setting. Each file worker
/// holds one permit for its lifetime, so `min(files, jobs)` of them run. Every file of more than
/// one chunk is fetched as ranges (when the server serves them), starting on its worker's
/// connection plus its share of what is spare: a single-file repo's file takes every permit, files
/// that start together split the spare ones between them ([`crate::http::Claim`]), and a repo with
/// more shards than `jobs` has nothing spare, so each file starts on one connection. A worker that
/// runs out of files returns its permit, and the downloads still going take it at their next chunk
/// boundary — so the last file of a shard set ends up on the whole allowance, as long as it still
/// has that many unclaimed chunks (a worker is only started for a chunk nobody has claimed). Range
/// workers only ever TRY to take a permit, so they can never keep a file worker waiting.
///
/// The work queue is one shared cursor, so each file is handed to exactly one worker and the order
/// is still shard 1 first. A failure sets `stop`, which keeps the other workers from CLAIMING more
/// files (an in-flight transfer is not interruptible and runs to its own end) — without it, a
/// missing shard 1 would be followed by cheerfully downloading the rest of a model that cannot
/// load.
///
/// `jobs = 0` and `jobs = 1` both mean strictly one connection, one file at a time: a fresh
/// download is one request with no probe, which is there for a metered link. A ranged partial
/// already on disk is finished as ranges on that connection (see `HubCfg::pull_jobs`).
pub fn fetch_all(
    target: &Target<'_>,
    files: &[String],
    jobs: usize,
    progress: &MultiProgress,
) -> Result<()> {
    let repo = target.repo;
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
        debug!(
            "hf:{repo}: {} files to fetch, {workers} at a time",
            files.len()
        );
    }
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let run_worker = |permit: Permit<'_>, first: Claim<'_>| -> Option<Error> {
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
                fetch_and_link(target, f, claim, None, progress)
            {
                stop.store(true, Ordering::Relaxed);
                return Some(e);
            }
        }
        None
    };
    let failures: Vec<Error> = std::thread::scope(|scope| {
        let mut primaries = primaries.into_iter();
        let Some((local_permit, local_first)) = primaries.next() else {
            return Vec::new();
        };
        let run_worker = &run_worker;
        let mut handles = Vec::with_capacity(primaries.len());
        for (permit, first) in &mut primaries {
            match std::thread::Builder::new().spawn_scoped(scope, move || run_worker(permit, first))
            {
                Ok(h) => handles.push(h),
                Err(e) => {
                    progress::above_bars(progress, || {
                        warn!(
                            "hf:{repo}: could not spawn download worker ({e}); continuing with \
                             fewer"
                        )
                    });
                    break;
                }
            }
        }
        // Drop any unspawned `(Permit, Claim)` pairs before the calling thread starts its own
        // worker loop, so `budget.available()` and `budget.starting` stay accurate.
        drop(primaries);

        let mut failures = Vec::new();
        if let Some(e) = run_worker(local_permit, local_first) {
            failures.push(e);
        }
        for h in handles {
            match h.join() {
                Ok(Some(e)) => failures.push(e),
                Ok(None) => {}
                // A worker panicked: report it rather than let `join`'s `Err` vanish into a
                // successful-looking pull.
                Err(_) => failures.push(Error::Other(
                    "download worker panicked; see the panic message above".into(),
                )),
            }
        }
        failures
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
/// The value is generous-but-finite. The real files are a handful of sampling keys, orders of
/// magnitude under it — no plausible companion is ever refused — while the worst case is that much
/// wasted I/O, which is then deleted. The cap deliberately does NOT apply to the model blob path: a
/// GGUF is legitimately multi-GB and is sha256-verified.
pub const MAX_COMPANION_BYTES: u64 = 1 << 20;

/// Download any [`COMPANIONS`] the repo lists into the `target`'s snapshot (the GGUF's, so they sit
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
/// A sha mismatch or an over-cap body stays inside the non-fatal contract: it is a `debug!` and a
/// skipped companion, never a failed model pull.
///
/// Deliberately NOT part of the [`fetch_all`] fan-out: this is one small file, so a connection
/// spent on it buys nothing, and it runs after the shards precisely so it cannot take a slot from
/// them.
///
/// [`repo_info`]: crate::listing::repo_info
pub fn fetch_companions(target: &Target<'_>, siblings: &[String], progress: &MultiProgress) {
    let Target { origin, repo, .. } = *target;
    let (blobs, snap) = (&target.blobs(), &target.snapshot());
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
        // No connection budget: a companion is a small file and splitting it across ranges would be
        // more requests than bytes.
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
            Ok(_) => debug!("hf:{repo}: cached companion {name}"),
            Err(e) => debug!("hf:{repo}: companion {name} not cached ({e})"),
        }
    }
}
