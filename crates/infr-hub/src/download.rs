//! One blob's download: choosing between a single stream and a ranged fan-out, resume for both,
//! a progress bar, a size cap for the unverified case, and the end-of-body sha256 gate that decides
//! whether the bytes become a content-addressed blob at all.
//!
//! Everything here is about ONE file. Which files a model is made of, and how many are fetched at a
//! time, belongs to [`crate::pull`]; how one file is split across connections belongs to
//! [`crate::ranged`], and what an interrupted split leaves on disk to [`crate::parts`].

use crate::http::{describe, download_client_for, token, Claim};
use crate::parts;
use crate::ranged::{self, RangedError};
use indicatif::{MultiProgress, ProgressBar};
use infr_core::error::{Error, Result};
use infr_core::progress::{self, Unit};
use infr_core::shutdown::shutdown_requested;
use infr_plat::lock::FileLock;
use reqwest::blocking::Response;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tracing::{debug, info, warn};

/// Stream `url` into `blobs/<sha256>` (HF's content-addressed blob name), resuming a prior partial if
/// present. Returns `(blob_path, hex_digest, total_bytes)`. On a transport error the partial temp file
/// is KEPT so a later call resumes from where it stopped.
///
/// When `expected` is `Some`, it is HF's advertised LFS sha256 (and size) and is used two ways: the
/// download is skipped entirely if that content-addressed blob is already on disk at that size
/// ([`present_blob`]), and the downloaded bytes are
/// verified against it before the blob is committed — a mismatch discards the temp and errors (a
/// corrupt/truncated body, or a resume of a stale partial from a since-changed file, must never be
/// linked as the model). `None` (non-LFS file / no digest available) proceeds without verification.
///
/// `max_bytes` caps the FINAL size of the file (resumed prefix included) and is enforced INSIDE the
/// streaming loop, so an over-long body is aborted mid-transfer instead of after it has already
/// landed on disk — the whole point of a cap on an unverified download. `None` means uncapped and
/// is what the model-blob path passes: a GGUF is legitimately multi-GB, and its integrity comes
/// from `expected` instead. The capped callers are the small files that may arrive without a
/// digest: a companion ([`crate::pull::MAX_COMPANION_BYTES`]), a model directory's side files
/// (`infr_gguf::hf_layout::MAX_JSON_BYTES`) and its shard index
/// (`infr_gguf::hf_layout::MAX_INDEX_BYTES`). The advertised `Content-Length` is checked first
/// as a courtesy (fail before writing a byte) but is never trusted on its own — it is
/// attacker-controlled and may be absent under chunked encoding, which is exactly why the loop
/// counts for itself.
///
/// `progress` owns the bar's line. Several of these run at once (one per shard), so the bar joins a
/// group rather than addressing the terminal itself — see [`infr_core::progress::group`]. There is
/// ONE bar per file however many connections carry it: a ranged download's chunk workers all
/// advance the same line, because "which slice of shard 3 is at 40%" is not a thing anyone wants
/// eight lines of.
///
/// `claim` is this file's place in the pull's allowance of simultaneous connections
/// ([`ConnBudget`]). A file of more than one chunk is fetched as ranges whenever the server serves
/// them, even when nothing is spare at its start — it then runs on its own connection and takes
/// more as other files finish. Only a budget of one connection (`hub.pull_jobs` of 0 or 1) keeps
/// every file to one stream and one request.
///
/// The HF bearer token ([`crate::http::token`]) is attached when the environment carries one, so a
/// gated repo works the same on this path as on the metadata calls.
pub(crate) fn download_to_blob(
    url: &str,
    blobs: &Path,
    label: &str,
    expected: Option<&LfsOid>,
    max_bytes: Option<u64>,
    mut claim: Claim<'_>,
    progress: &MultiProgress,
) -> Result<(PathBuf, String, u64)> {
    fs::create_dir_all(blobs).map_err(Error::from)?;
    // Content-addressed short-circuit: if we already know the sha and hold that blob, we're done.
    if let Some(want) = expected {
        if let Some((blob, size)) = present_blob(blobs, want) {
            debug!(
                "blob {} already present ({size} bytes); skipping download of {label}",
                want.sha
            );
            return Ok((blob, want.sha.clone(), size));
        }
        // Said here, once per file: `present_blob` is asked again under the lock (and by the
        // caller before this), and only this first look reports what it found.
        if let Ok(meta) = fs::metadata(blobs.join(&want.sha)) {
            match want.size {
                Some(size) => warn!(
                    "blob {} holds {} bytes but the hub says the object is {}; downloading it \
                     again",
                    want.sha,
                    meta.len(),
                    size
                ),
                None => warn!(
                    "blob {} ({} bytes) does not match its sha256; downloading it again",
                    want.sha,
                    meta.len()
                ),
            }
        }
    } else {
        debug!("no expected sha256 for {label}; download will not be integrity-checked");
    }
    let obj = Object {
        url,
        label,
        oid: expected.map(|w| w.sha.as_str()),
        size: expected.and_then(|w| w.size),
    };
    let partial = partial_name(label);
    let temps = Temps {
        stream: blobs.join(&partial),
        meta: blobs.join(format!("{partial}.meta")), // If-Range validator for a stream partial
        ranged: blobs.join(ranged_partial_name(label)),
    };

    // Serialize concurrent pulls of the SAME blob (auto-pull racing a manual `pull`, two `run`s).
    // An advisory `flock` on a per-blob lockfile is chosen over unique-per-process temp names ON
    // PURPOSE: it PRESERVES resume — the one shared temp keeps accumulating across processes instead
    // of each starting a fresh partial from byte 0. The lock releases when `_lock` drops. It is
    // named off the STREAM partial for both modes, so two processes that picked different modes for
    // the same blob still serialise.
    //
    // The wait is abandoned on a shutdown request, which a blocking `flock` would not notice (see
    // `FileLock::acquire_unless`), and reported as the abort it is rather than as an I/O failure.
    let lock_path = blobs.join(format!("{partial}.lock"));
    let _lock = match FileLock::try_acquire(&lock_path) {
        Ok(Some(lock)) => lock,
        // Held by another process, which may keep it for the whole download. Waiting as a
        // starting file would stop this pull's other downloads growing for that long (see
        // `ConnBudget::try_grow`). A failed attempt waits too, and the wait reports the error.
        _ => {
            claim.stand_aside();
            FileLock::acquire_unless(&lock_path, shutdown_requested).map_err(|e| {
                if e.kind() == std::io::ErrorKind::Interrupted && shutdown_requested() {
                    Error::Aborted
                } else {
                    Error::from(e)
                }
            })?
        }
    };
    // Re-check the content-addressed short-circuit now that we hold the lock: a racing process may
    // have finished this exact blob while we waited.
    if let Some(want) = expected {
        if let Some((blob, size)) = present_blob(blobs, want) {
            return Ok((blob, want.sha.clone(), size));
        }
    }

    // Ranged first; `None` means "not this one" and falls through to the single stream below.
    let (tmp, pb) = match fetch_ranged(&obj, &temps, max_bytes, claim, progress)? {
        Some(done) => done,
        None => fetch_stream(&obj, &temps, max_bytes, progress)?,
    };
    commit(&obj, &temps, &tmp, blobs, &pb, progress)
}

/// What HF's LFS `HEAD` says one object is: its sha256 (`X-Linked-Etag`) and, when the header is
/// sent, its size in bytes (`X-Linked-Size`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LfsOid {
    pub(crate) sha: String,
    pub(crate) size: Option<u64>,
}

/// The committed blob for `want` and its length, when one is on disk and confirmed intact:
/// matching `want.size` when HF sent `X-Linked-Size`, or matching `want.sha` by hashing the blob
/// when `X-Linked-Size` was missing or malformed.
///
/// A blob of any other size (or a mismatched digest when the size is unknown) is treated as
/// absent, so the download runs again and its commit replaces it. The name alone is not proof of
/// content: a crash between a blob's rename and its bytes reaching the disk can leave the right
/// name on a short or empty file. When `X-Linked-Size` is present, comparing the size catches that
/// case for the price of one `stat` without re-hashing multi-GB models on every run; when it is
/// absent, hashing is the only check that refuses a truncated blob.
pub(crate) fn present_blob(blobs: &Path, want: &LfsOid) -> Option<(PathBuf, u64)> {
    let blob = blobs.join(&want.sha);
    let meta = fs::metadata(&blob).ok()?;
    if !meta.is_file() {
        return None;
    }
    match want.size {
        Some(size) => (meta.len() == size).then_some((blob, size)),
        None => {
            let mut hasher = Sha256::new();
            let len = hash_file(&blob, &mut hasher).ok()?;
            finalize_hex(hasher)
                .eq_ignore_ascii_case(&want.sha)
                .then_some((blob, len))
        }
    }
}

/// The object being fetched: where it is, what to call it on screen, and the LFS sha256 and size HF
/// says it has. Passed as one value because every stage of a download needs them — the request,
/// the progress line, the identity a partial is bound to and the gate at the end.
pub(crate) struct Object<'a> {
    pub(crate) url: &'a str,
    pub(crate) label: &'a str,
    /// HF's advertised LFS sha256, or `None` for a non-LFS file (which is then unverifiable).
    pub(crate) oid: Option<&'a str>,
    /// HF's advertised LFS size (`X-Linked-Size`), when it sent one.
    pub(crate) size: Option<u64>,
}

/// The three on-disk names one download can leave behind, all derived from [`temp_stem`]: the
/// single-stream partial, its `If-Range` validator, and the ranged partial (whose `.plan` sidecar
/// hangs off it in [`crate::parts`]).
struct Temps {
    stream: PathBuf,
    meta: PathBuf,
    ranged: PathBuf,
}

/// Hash the assembled temp file, gate it on the advertised sha256, and — only then — commit it as
/// the content-addressed blob.
///
/// This is the same last line of defence it has always been, and it is deliberately the ONE place
/// that decides: whether the bytes arrived on one connection or on eight, whether they were resumed
/// or not, they become a blob here or not at all.
fn commit(
    obj: &Object,
    temps: &Temps,
    tmp: &Path,
    blobs: &Path,
    pb: &ProgressBar,
    progress: &MultiProgress,
) -> Result<(PathBuf, String, u64)> {
    let label = obj.label;
    // Hash the COMPLETE file ONCE at the end. The old code folded the on-disk prefix into the digest
    // on every resume (O(K·size) over K flaky-link retries); since the whole body is sha-verified
    // here anyway, a single final pass is equivalent and cheaper.
    let mut hasher = Sha256::new();
    let size = hash_file(tmp, &mut hasher)?;
    let hex = finalize_hex(hasher);

    // Integrity gate: the body MUST hash to HF's advertised LFS sha256. On mismatch discard the temp
    // (do NOT keep it for resume — a resumed corrupt prefix stays corrupt) and fail loudly.
    if let Err(e) = verify_sha(label, &hex, obj.oid) {
        pb.abandon_with_message(format!("⚠ {label} sha256 mismatch"));
        let _ = fs::remove_file(tmp);
        let _ = fs::remove_file(&temps.meta);
        parts::discard(&temps.ranged);
        return Err(e);
    }
    pb.finish_with_message(format!("✓ {label} ({} MiB)", size / (1024 * 1024)));

    // HF blob name = bare sha256 hex.
    let blob = blobs.join(&hex);
    // Durably: the bytes are on disk before the blob's name is, so a crash cannot leave the name
    // on unwritten blocks (the single-stream path never synced them; see `present_blob` for the
    // check that catches a short blob anyway).
    infr_plat::persist::commit_file(tmp, &blob).map_err(Error::from)?;
    let _ = fs::remove_file(&temps.meta); // partial committed; validator no longer needed
    let _ = fs::remove_file(parts::plan_path(&temps.ranged));
    progress.suspend(|| info!("Saved blob: {blob:?}"));
    Ok((blob, hex, size))
}

/// Try to fetch the object as a grid of ranges, returning `Ok(None)` when it should be a single
/// stream instead: a budget of one connection, a capped (small side-file) download, an object of
/// one chunk or less, or a server that will not serve ranges.
///
/// Nothing spare at the start is NOT a reason to stream. The ranged download then runs on this
/// file's own connection, one request for the whole object (see [`crate::ranged`]), and takes the
/// connections other files give back; a stream could never take them.
///
/// A stream partial on disk also keeps its own mode: it is an append-only prefix, and continuing it
/// with sparse writers is not something the sidecar can describe. Nothing is lost by that — the
/// next fresh download of that object splits.
///
/// A ranged partial is continued as ranges whatever the budget, even one connection: one worker
/// at a time fetching its missing cells keeps the bound, and streaming instead would throw away
/// what it already has.
fn fetch_ranged(
    obj: &Object,
    temps: &Temps,
    max_bytes: Option<u64>,
    mut claim: Claim<'_>,
    progress: &MultiProgress,
) -> Result<Option<(PathBuf, ProgressBar)>> {
    let (label, ranged_tmp) = (obj.label, temps.ranged.as_path());
    let existing = ranged_tmp
        .exists()
        .then(|| parts::load(ranged_tmp))
        .flatten();
    if existing.is_none() {
        // Junk from an interrupted run whose sidecar is gone or unreadable: it cannot be resumed by
        // either mode, and leaving it would let a later run mistake it for progress. The sidecar
        // goes too, since without its file it describes nothing.
        if ranged_tmp.exists() {
            debug!("{label}: ranged partial has no usable plan; starting over");
        }
        parts::discard(ranged_tmp);
        let stream_have = fs::metadata(&temps.stream).map(|m| m.len()).unwrap_or(0);
        // A capped download is a small side file (a companion, a directory's config or tokenizer)
        // that one request fetches whole. A budget of one connection is `hub.pull_jobs` 0 or 1,
        // which promises one request per file: not even the probe. And an object the hub already
        // says is one chunk would be one request either way, so it is not worth the probe's round
        // trip either.
        if max_bytes.is_some()
            || stream_have > 0
            || claim.budget().capacity() <= 1
            || obj.size.is_some_and(|n| n <= parts::chunk_bytes())
        {
            return Ok(None);
        }
    }

    let Some(probe) = ranged::probe(obj)? else {
        if existing.is_some() {
            // The partial is a grid of holes and no single-stream resume can use it.
            ranged::warn_restart(
                progress,
                &format!(
                    "{label}: the object can no longer be fetched in ranges; restarting as one \
                     stream"
                ),
            );
            parts::discard(ranged_tmp);
        }
        return Ok(None);
    };
    if existing.is_none() && probe.total <= parts::chunk_bytes() {
        return Ok(None); // one cell: splitting it would be one request either way
    }

    let pb = progress::bar_in(progress, Some(probe.total), label, Unit::Bytes);
    let mut existing = existing;
    let mut restarted = false;
    loop {
        match ranged::run(obj, ranged_tmp, existing.take(), &probe, &mut claim, &pb) {
            Ok(()) => return Ok(Some((ranged_tmp.to_path_buf(), pb))),
            // The object is not the one the partial belongs to — the case that must never become
            // "continue anyway". Throw those bytes away and try once from nothing.
            Err(RangedError::Changed(why)) if !restarted => {
                restarted = true;
                parts::discard(ranged_tmp);
                ranged::warn_restart(
                    progress,
                    &format!("{label}: {why}; the partial was discarded, downloading it again"),
                );
                if probe.total <= parts::chunk_bytes() {
                    progress.remove(&pb);
                    return Ok(None);
                }
            }
            // Twice in one run means the object is being rewritten under us; stop rather than loop.
            Err(RangedError::Changed(why)) => {
                parts::discard(ranged_tmp);
                pb.abandon_with_message(format!("⚠ {label} keeps changing upstream"));
                return Err(Error::Other(format!("{label}: {why} (again) — giving up")));
            }
            Err(RangedError::NoRanges(why)) => {
                ranged::warn_restart(
                    progress,
                    &format!("{label}: {why}; falling back to a single stream"),
                );
                parts::discard(ranged_tmp);
                progress.remove(&pb);
                return Ok(None);
            }
            Err(RangedError::Fatal(e)) => {
                pb.abandon_with_message(format!("⚠ {label} interrupted (resumable)"));
                return Err(e);
            }
        }
    }
}

/// The single-stream download: one connection, appending, resumed from the temp file's own length.
/// Unchanged by ranged parallelism on purpose — it is what every server that will not range, every
/// capped side file, every object below the split threshold, every stream partial and
/// `hub.pull_jobs` of 0 or 1 still get.
fn fetch_stream(
    obj: &Object,
    temps: &Temps,
    max_bytes: Option<u64>,
    progress: &MultiProgress,
) -> Result<(PathBuf, ProgressBar)> {
    let (url, label) = (obj.url, obj.label);
    let (tmp, meta) = (temps.stream.as_path(), temps.meta.as_path());
    parts::discard(&temps.ranged); // nothing here can use a ranged partial
    let have = fs::metadata(tmp).map(|m| m.len()).unwrap_or(0);
    // Validator captured when THIS partial was first written; only meaningful with bytes on disk.
    let validator = (have > 0)
        .then(|| fs::read_to_string(meta).ok())
        .flatten()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    // A partial nothing identifies cannot be resumed: without a validator the server may splice a
    // changed object onto it, and without a digest nothing after the download would notice.
    if have > 0 && validator.is_none() && obj.oid.is_none() {
        return restart_stream(
            obj,
            temps,
            max_bytes,
            progress,
            "the partial has no validator and the file has no sha256 to check a resume against",
        );
    }

    debug!("GET {url}{}", if have > 0 { " (resume)" } else { "" });
    let mut req = download_client_for(obj.oid)?.get(url);
    if let Some(t) = token() {
        req = req.bearer_auth(t);
    }
    // Resume with `If-Range`: if the object changed since the partial was written, the server
    // ignores the Range and sends a full 200 → we restart clean instead of splicing new bytes onto a
    // stale prefix (an undetectable corruption without the end-of-body sha check).
    if let Some((range, if_range)) = resume_headers(have, validator.as_deref()) {
        req = req.header(reqwest::header::RANGE, range);
        if let Some(v) = if_range {
            req = req.header(reqwest::header::IF_RANGE, v);
        }
    }
    let resp = req
        .send()
        .map_err(|e| Error::Other(format!("HTTP request: {}", describe(&e))))?;
    let status = resp.status();
    // `bytes={have}-` is unsatisfiable when the partial already holds the whole object: an
    // interrupt between the last byte and `commit` leaves exactly that. Retrying the same range
    // would get the same 416 forever, so hand a partial the server agrees is complete to the commit
    // gate, and start over on anything else.
    if have > 0 && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        let total = content_range(&resp).and_then(ranged::parse_unsatisfied_range);
        if total == Some(have) {
            progress.suspend(|| info!("{label}: the partial is already complete ({have} bytes)"));
            let pb = progress::bar_in(progress, Some(have), label, Unit::Bytes);
            pb.set_position(have);
            return Ok((tmp.to_path_buf(), pb));
        }
        let why = match total {
            Some(t) => format!("the server reports {t} bytes but the partial holds {have}"),
            None => "the server could not satisfy the resume range".to_string(),
        };
        return restart_stream(obj, temps, max_bytes, progress, &why);
    }
    if !status.is_success() {
        return Err(Error::Other(format!("download failed: HTTP {status}")));
    }
    // The server honours the Range only with 206; on 200 it sends the whole file → restart clean.
    let resuming = have > 0 && status == reqwest::StatusCode::PARTIAL_CONTENT;
    // A 206 is only a continuation if it describes the bytes that were asked for. Appending any
    // other span is a splice, and a non-LFS file has no sha256 gate to catch it.
    if resuming {
        if let Err(why) = check_resume(&resp, have) {
            return restart_stream(obj, temps, max_bytes, progress, &why);
        }
    }
    let remaining = resp.content_length();
    let total = remaining.map(|r| if resuming { have + r } else { r });

    // Cheap pre-flight: refuse an announced size over the cap before opening the temp file at all.
    // Advisory only — the loop below is the enforcement (see the fn docs).
    if let (Some(cap), Some(t)) = (max_bytes, total) {
        if over_cap(t, max_bytes) {
            return Err(Error::Other(format!(
                "{label}: advertised size {t} bytes exceeds the {cap}-byte cap"
            )));
        }
    }

    // Persist the validator for a FUTURE resume — before streaming, so an interrupt mid-body still
    // leaves a usable `If-Range` for the next attempt. On a 206 the stored validator still matches
    // (the server accepted it), so only refresh it on a fresh/200 body.
    if !resuming {
        match response_validator(resp.headers()) {
            Some(v) => {
                if let Err(e) = fs::write(meta, v) {
                    progress.suspend(|| {
                        warn!(
                            "{label}: could not save the resume validator ({e}); an interrupted \
                             download will restart from zero unless the file has a sha256"
                        )
                    });
                }
            }
            None => {
                let _ = fs::remove_file(meta);
            }
        }
    }

    let mut file = if resuming {
        // Through `suspend`, like every log line emitted while bars are on screen: `tracing` writes
        // straight to stderr and would otherwise land in the middle of the bar block, which is the
        // legibility problem several concurrent downloads make N times worse.
        progress.suspend(|| info!("resuming {label} at {have} bytes"));
        fs::OpenOptions::new()
            .append(true)
            .open(tmp)
            .map_err(Error::from)?
    } else {
        fs::File::create(tmp).map_err(Error::from)? // truncates any stale partial (changed object)
    };
    let start = if resuming { have } else { 0 };

    let pb = progress::bar_in(progress, total, label, Unit::Bytes);
    pb.set_position(start);
    // A resumed bar jumps from 0 to `start` in no time at all, and the rate/ETA estimator counts
    // that jump as transferred bytes — a 4 GiB partial reads as "77 TiB/s ETA 0s" until real bytes
    // dilute it. Reset the estimator so the numbers describe THIS transfer from its first byte.
    pb.reset_eta();

    match stream_into(resp, &mut file, &pb, max_bytes, start) {
        Ok(()) => {}
        // Over the cap: the body is not something we will ever accept, so the partial is DELETED
        // rather than kept. Keeping it would leave up-to-cap bytes in the cache forever and make
        // the next attempt resume from a prefix that is already at the limit.
        Err(StreamError::TooLarge { cap }) => {
            pb.abandon_with_message(format!("⚠ {label} exceeds {cap} bytes"));
            drop(file);
            let _ = fs::remove_file(tmp);
            let _ = fs::remove_file(meta);
            return Err(Error::Other(format!(
                "{label}: body exceeds the {cap}-byte cap; download aborted"
            )));
        }
        // A transport failure is transient: keep the partial so the next call resumes it.
        Err(StreamError::Io(e)) => {
            pb.abandon_with_message(format!("⚠ {label} interrupted (resumable)"));
            return Err(Error::Other(format!(
                "download failed (partial kept for resume): {e}"
            )));
        }
        // Shutdown requested: keep the partial, exactly like `Io`, so a later `infr pull` resumes
        // it instead of restarting.
        Err(StreamError::Aborted) => {
            pb.abandon_with_message(format!("⚠ {label} interrupted (shutdown, resumable)"));
            return Err(Error::Aborted);
        }
    }
    drop(file); // flush + close before re-reading for the digest
    Ok((tmp.to_path_buf(), pb))
}

/// Throw away a stream partial the server will not continue, and fetch the object from byte 0.
/// With nothing on disk the retry sends no `Range`, so it cannot come back here: if the partial
/// cannot be removed, that is an error rather than another round of the same refusal.
fn restart_stream(
    obj: &Object,
    temps: &Temps,
    max_bytes: Option<u64>,
    progress: &MultiProgress,
    why: &str,
) -> Result<(PathBuf, ProgressBar)> {
    ranged::warn_restart(
        progress,
        &format!(
            "{}: {why}; the partial was discarded, downloading it again",
            obj.label
        ),
    );
    fs::remove_file(&temps.stream).map_err(Error::from)?;
    let _ = fs::remove_file(&temps.meta);
    fetch_stream(obj, temps, max_bytes, progress)
}

fn content_range(resp: &Response) -> Option<&str> {
    resp.headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
}

/// Check that a `206` answering `bytes={have}-` carries exactly the rest of the object: it starts
/// at `have`, runs to the last byte of the total it reports, and announces a matching length.
fn check_resume(resp: &Response, have: u64) -> std::result::Result<(), String> {
    let Some((first, last, total)) = content_range(resp).and_then(ranged::parse_content_range)
    else {
        return Err("the resume came back 206 with no usable Content-Range".to_string());
    };
    if first != have || last.checked_add(1) != Some(total) || last < first {
        return Err(format!(
            "asked for bytes {have}- and was served {first}-{last}/{total}"
        ));
    }
    match resp.content_length() {
        Some(n) if n != last - first + 1 => Err(format!(
            "the resume announced {n} bytes for the span {first}-{last}"
        )),
        _ => Ok(()),
    }
}

/// Build the resume request directives: the `Range` value and an optional `If-Range` value. Returns
/// `None` when there is nothing on disk to resume (`have == 0`). `If-Range` is omitted when no
/// validator was stored (a partial from before this feature): the server may then splice, which
/// only the end-of-download sha256 check catches, so [`fetch_stream`] resumes that way only for a
/// file that has a digest.
fn resume_headers(have: u64, validator: Option<&str>) -> Option<(String, Option<String>)> {
    if have == 0 {
        return None;
    }
    Some((format!("bytes={have}-"), validator.map(str::to_string)))
}

/// The value to persist as the `If-Range` validator for a partial: the strong `ETag` if present,
/// else `Last-Modified`. Either is an opaque object identity the server compares on the next resume.
fn response_validator(headers: &reqwest::header::HeaderMap) -> Option<String> {
    ranged::validator_of(headers)
}

/// Assert the downloaded digest `hex` matches the `expected` LFS sha256 (case-insensitive). `None`
/// means no digest was available (non-LFS file) → verification is skipped.
fn verify_sha(label: &str, hex: &str, expected: Option<&str>) -> Result<()> {
    match expected {
        Some(exp) if !hex.eq_ignore_ascii_case(exp) => Err(Error::Other(format!(
            "sha256 mismatch for {label}: expected {exp}, got {hex} — corrupt download discarded"
        ))),
        _ => Ok(()),
    }
}

/// Read an existing file fully through `hasher` and return the number of bytes hashed.
fn hash_file(path: &Path, hasher: &mut Sha256) -> Result<u64> {
    let mut f = fs::File::open(path).map_err(Error::from)?;
    let mut buf = [0u8; 1 << 16];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf).map_err(Error::from)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok(total)
}

fn finalize_hex(hasher: Sha256) -> String {
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The size-cap predicate, shared by the `Content-Length` pre-flight and the streaming loop so the
/// two can never disagree about the boundary. `None` = uncapped (the model-blob path). The
/// comparison is STRICTLY greater: a body of exactly `cap` bytes is accepted, so a cap chosen as
/// "the largest size I will tolerate" means what it says.
fn over_cap(total: u64, cap: Option<u64>) -> bool {
    matches!(cap, Some(c) if total > c)
}

/// Why the streaming loop stopped, split by what the caller must DO about the partial — the
/// outcomes need different treatment of the bytes already on disk, and collapsing them is how a
/// rejected or interrupted download gets the wrong cleanup.
enum StreamError {
    /// Transport or I/O. The caller KEEPS the partial, so the next call resumes it.
    Io(std::io::Error),
    /// The body exceeded the cap. The caller DISCARDS the partial: it is a response we will never
    /// accept, and keeping up-to-cap bytes would leave junk in the blob dir and a prefix already at
    /// the limit for the next attempt to "resume" from.
    TooLarge { cap: u64 },
    /// The shutdown latch (`infr_core::shutdown`) was set. The caller KEEPS the partial, exactly
    /// like `Io`, so a later `infr pull` resumes from here instead of restarting.
    Aborted,
}

impl From<std::io::Error> for StreamError {
    fn from(e: std::io::Error) -> Self {
        StreamError::Io(e)
    }
}

/// Stream the response body into `file`, advancing the progress bar. The digest is computed in a
/// single final pass over the completed file (see [`download_to_blob`]), not here.
///
/// `cap` (when set) bounds the file's FINAL size — `written` seeds the counter with the bytes a
/// resume already has on disk, so a cap can't be walked past one resumed chunk at a time. The
/// check is per read, BEFORE the buffer is written, so at most one 64 KiB chunk beyond the limit
/// is ever touched and nothing over-long reaches the disk. Doing this here rather than after
/// `stream_into` returns is the whole point: a hostile or broken endpoint answering an unverified
/// request with an endless body must be cut off mid-transfer, not measured once it has already
/// filled the user's cache.
fn stream_into(
    mut resp: Response,
    file: &mut fs::File,
    pb: &ProgressBar,
    cap: Option<u64>,
    written: u64,
) -> std::result::Result<(), StreamError> {
    let mut total = written;
    let mut buf = [0u8; 1 << 16];
    loop {
        // Polled once per 64 KiB iteration, the same cadence GPU submit paths use, so a Ctrl-C
        // during a multi-GB body is bounded by one read rather than waiting for the whole stream.
        if shutdown_requested() {
            return Err(StreamError::Aborted);
        }
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if over_cap(total, cap) {
            return Err(StreamError::TooLarge {
                cap: cap.unwrap_or(u64::MAX),
            });
        }
        file.write_all(&buf[..n])?;
        pb.inc(n as u64);
    }
    file.flush()?;
    Ok(())
}

/// The per-download temp/lock stem for `label` (an HF `rfilename`): the readable [`sanitise`]d name
/// plus a short digest of the FULL original.
///
/// The digest is what makes it INJECTIVE, and that is the point. `sanitise` alone maps `/` to `_`,
/// so `UD-Q4_K_XL/m.gguf` and `UD-Q4_K_XL_m.gguf` — both plausible in one repo now that
/// subdirectory `rfilename`s are supported — collide on the same `.dl-` partial and the same
/// `.lock`. The `flock` serialises them so there is no interleaved write, but the SECOND download
/// then "resumes" onto the first file's partial bytes. That splice is caught by the final sha256
/// only for an LFS file; a non-LFS file has no advertised sha256 and its verification is skipped
/// entirely, so the corrupt splice would be committed as a blob. The readable prefix is kept so a
/// leftover partial in `blobs/` is still identifiable by eye.
fn temp_stem(label: &str) -> String {
    let digest = Sha256::digest(label.as_bytes());
    let short: String = digest[..4].iter().map(|b| format!("{b:02x}")).collect();
    format!("{}-{short}", sanitise(label))
}

/// `label`'s partial download, named relative to the blobs dir. The `.meta` validator and the
/// `.lock` hang off it, so this is the ONE place the three names are derived from — and it is what
/// a test plants a half-finished download at.
pub(crate) fn partial_name(label: &str) -> String {
    format!(".dl-{}", temp_stem(label))
}

/// Is there a single-stream partial of `label` in `blobs` to continue? Such a download keeps its
/// mode (see [`fetch_ranged`]), so it is known not to split before anything is asked of the hub.
pub(crate) fn has_stream_partial(blobs: &Path, label: &str) -> bool {
    fs::metadata(blobs.join(partial_name(label))).is_ok_and(|m| m.len() > 0)
}

/// `label`'s RANGED partial download, and the stem its `.plan` sidecar hangs off.
///
/// A different name from [`partial_name`], and that is the point rather than tidiness. The two
/// partials mean incompatible things: a stream partial is a prefix, so its LENGTH is how much of
/// the file it holds, while a ranged partial is a sparse file whose length says nothing at all —
/// its last chunk landing first makes it full-length with holes. Share one name and a run that
/// loses the sidecar reads a hole-ridden file as a complete prefix and resumes past it, which is a
/// corrupt blob that only the sha256 gate stands between and the model directory — and a non-LFS
/// file has no gate. Separate names make that confusion unrepresentable.
pub(crate) fn ranged_partial_name(label: &str) -> String {
    format!(".dlr-{}", temp_stem(label))
}

/// Replace characters unsafe in a filename with `_`.
fn sanitise(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pull::MAX_COMPANION_BYTES;
    use crate::testhttp::{RangeFault, TestHub};

    const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    #[test]
    fn resume_headers_build() {
        // Nothing on disk → no resume directives.
        assert_eq!(resume_headers(0, Some("etag")), None);
        assert_eq!(resume_headers(0, None), None);
        // Bytes on disk with a stored validator → Range + If-Range.
        assert_eq!(
            resume_headers(100, Some("\"abc\"")),
            Some(("bytes=100-".to_string(), Some("\"abc\"".to_string())))
        );
        // Bytes but no validator (pre-feature partial) → Range only.
        assert_eq!(
            resume_headers(100, None),
            Some(("bytes=100-".to_string(), None))
        );
    }

    #[test]
    fn response_validator_prefers_etag() {
        use reqwest::header::{HeaderMap, HeaderValue, ETAG, LAST_MODIFIED};
        let mut h = HeaderMap::new();
        assert_eq!(response_validator(&h), None);
        h.insert(
            LAST_MODIFIED,
            HeaderValue::from_static("Wed, 21 Oct 2026 07:28:00 GMT"),
        );
        assert_eq!(
            response_validator(&h).as_deref(),
            Some("Wed, 21 Oct 2026 07:28:00 GMT")
        );
        h.insert(ETAG, HeaderValue::from_static("W/\"weak\""));
        assert_eq!(
            response_validator(&h).as_deref(),
            Some("Wed, 21 Oct 2026 07:28:00 GMT"),
            "weak ETags must be skipped in favour of Last-Modified"
        );
        h.insert(ETAG, HeaderValue::from_static("\"deadbeef\""));
        assert_eq!(response_validator(&h).as_deref(), Some("\"deadbeef\""));
    }

    /// `sanitise` maps `/` to `_`, so the sanitised name ALONE is not a unique temp/lock key once
    /// subdirectory filenames exist: `a/b.gguf` and `a_b.gguf` would share a `.dl-` partial and one
    /// would resume onto the other's bytes (undetectable for a non-LFS file, which is never
    /// sha-verified). The appended digest of the full name is what separates them.
    #[test]
    fn temp_stem_is_collision_free() {
        assert_ne!(temp_stem("a/b.gguf"), temp_stem("a_b.gguf"));
        assert_eq!(sanitise("a/b.gguf"), sanitise("a_b.gguf")); // …the collision it protects against
        assert_eq!(temp_stem("a/b.gguf"), temp_stem("a/b.gguf")); // stable → resume still works
        assert!(
            temp_stem("UD-Q4_K_XL/m.gguf").starts_with("UD-Q4_K_XL_m.gguf-"),
            "readable prefix is kept for debuggability: {}",
            temp_stem("UD-Q4_K_XL/m.gguf")
        );
    }

    /// The cap boundary, pinned once for both the `Content-Length` pre-flight and the streaming
    /// loop (they share this predicate on purpose — a mismatch between them would mean a body
    /// rejected in one place and accepted in the other).
    #[test]
    fn over_cap_boundary() {
        // Uncapped (the model-blob path): nothing is ever too large.
        assert!(!over_cap(0, None));
        assert!(!over_cap(u64::MAX, None));
        // Strictly greater — exactly at the cap is accepted.
        assert!(!over_cap(1023, Some(1024)));
        assert!(!over_cap(1024, Some(1024)));
        assert!(over_cap(1025, Some(1024)));
        // A resumed prefix already at the cap means the very next byte trips it.
        assert!(over_cap(MAX_COMPANION_BYTES + 1, Some(MAX_COMPANION_BYTES)));
    }

    #[test]
    fn verify_sha_gate() {
        // Match (case-insensitive) passes.
        assert!(verify_sha("f", SHA_A, Some(SHA_A)).is_ok());
        assert!(verify_sha("f", SHA_A, Some(&SHA_A.to_ascii_uppercase())).is_ok());
        // No expected digest → skipped (non-LFS best-effort).
        assert!(verify_sha("f", SHA_A, None).is_ok());
        // Mismatch fails loudly.
        let other = "b".repeat(64);
        assert!(verify_sha("f", SHA_A, Some(&other)).is_err());
    }

    /// One file on a [`TestHub`], with `partial` planted as its interrupted single-stream download
    /// (and the hub's current validator beside it, as the first attempt would have stored).
    fn resume_from(
        hub: &TestHub,
        name: &str,
        partial: &[u8],
        expected_sha: Option<&str>,
        with_validator: bool,
    ) -> (tempfile::TempDir, Result<(PathBuf, String, u64)>) {
        let expected = expected_sha.map(|sha| LfsOid {
            sha: sha.to_string(),
            size: None,
        });
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let stem = partial_name(name);
        fs::write(dir.path().join(&stem), partial).unwrap();
        if with_validator {
            fs::write(dir.path().join(format!("{stem}.meta")), "\"v1\"").unwrap();
        }
        let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
        let got = download_to_blob(
            &url,
            dir.path(),
            name,
            expected.as_ref(),
            None,
            crate::http::ConnBudget::new(1).claim(),
            &progress::group(),
        );
        (dir, got)
    }

    /// A partial that already holds the whole object — the process died between the last byte
    /// and the commit — is answered `416` on resume. It must reach the sha256 gate and become the
    /// blob, in that ONE request; retrying the same unsatisfiable range is the stuck state.
    #[test]
    fn a_complete_partial_is_committed_on_416() {
        let hub = TestHub::start();
        let name = hub.add_shards("m-whole", 1, 30_000).remove(0);
        let body = hub.body(&name);
        for expected in [Some(hub.sha(&name)), None] {
            let (dir, got) = resume_from(&hub, &name, &body, expected.as_deref(), true);
            let (blob, hex, size) = got.expect("a complete partial must commit");
            assert_eq!((hex, size), (hub.sha(&name), body.len() as u64));
            assert_eq!(fs::read(blob).unwrap(), body);
            assert!(!dir.path().join(partial_name(&name)).exists());
        }
        let served = hub.served_bodies(&name);
        assert_eq!(served.len(), 2, "one request per attempt: {served:?}");
        assert!(served
            .iter()
            .all(|s| s.range == Some((body.len() as u64, None)) && !s.honoured));
    }

    /// A partial LONGER than the object is not complete, whatever the `416` says: it is thrown away
    /// and the object fetched again from byte 0.
    #[test]
    fn a_416_for_another_size_restarts() {
        let hub = TestHub::start();
        let name = hub.add_shards("m-long", 1, 30_000).remove(0);
        let body = hub.body(&name);
        let mut partial = body.clone();
        partial.extend_from_slice(&[0xEE; 100]);

        let (_dir, got) = resume_from(&hub, &name, &partial, None, true);
        let (blob, _, _) = got.expect("the restart must succeed");
        assert_eq!(fs::read(blob).unwrap(), body);
        let ranges: Vec<_> = hub.served_bodies(&name).iter().map(|s| s.range).collect();
        assert_eq!(ranges, vec![Some((partial.len() as u64, None)), None]);
    }

    /// A `206` that does not describe exactly the rest of the object is never appended. This is
    /// the non-LFS case on purpose: with no advertised digest nothing after this point would catch
    /// the splice, so `{"top_k":` plus the wrong span would be committed as valid JSON.
    #[test]
    fn a_206_for_the_wrong_range_restarts() {
        for fault in [
            RangeFault::SkewStart,
            RangeFault::NoHeader,
            RangeFault::WrongTotal,
        ] {
            let hub = TestHub::start();
            let name = hub.add_shards("m-skew", 1, 30_000).remove(0);
            let body = hub.body(&name);
            hub.fault_ranges(fault);

            let (_dir, got) = resume_from(&hub, &name, &body[..9], None, true);
            let (blob, _, _) = got.unwrap_or_else(|e| panic!("{fault:?}: {e}"));
            assert_eq!(fs::read(blob).unwrap(), body, "{fault:?} was spliced");
            let ranges: Vec<_> = hub.served_bodies(&name).iter().map(|s| s.range).collect();
            assert_eq!(ranges, vec![Some((9, None)), None], "{fault:?}");
        }
    }

    /// The other half of the check above: a correct `206` is still a resume, not a restart.
    #[test]
    fn a_correct_206_is_still_appended() {
        let hub = TestHub::start();
        let name = hub.add_shards("m-ok", 1, 30_000).remove(0);
        let body = hub.body(&name);
        let (_dir, got) = resume_from(&hub, &name, &body[..9], None, true);
        assert_eq!(fs::read(got.unwrap().0).unwrap(), body);
        let served = hub.served_bodies(&name);
        assert_eq!(served.len(), 1);
        assert_eq!(served[0].range, Some((9, None)));
        assert!(served[0].honoured);
    }

    /// A file with no digest and a partial with no validator has nothing to tell a changed object
    /// from the same one, and nothing after the download would catch a splice. The partial is
    /// dropped and the file fetched from byte 0, with no `Range` sent.
    #[test]
    fn a_digestless_partial_without_a_validator_is_restarted_not_spliced() {
        let hub = TestHub::start();
        let name = "config.json";
        let body = br#"{"top_k": 40, "top_p": 0.95, "temperature": 1.0}"#.to_vec();
        hub.add_plain_file(name, body.clone());
        let (dir, got) = resume_from(&hub, name, &[b'x'; 9], None, false);
        let (blob, _, _) = got.expect("the restart must succeed");
        assert_eq!(fs::read(blob).unwrap(), body, "the partial was spliced");
        assert!(!dir.path().join(partial_name(name)).exists());
        let ranges: Vec<_> = hub.served_bodies(name).iter().map(|s| s.range).collect();
        assert_eq!(ranges, vec![None]);
    }

    /// When `X-Linked-Size` is missing or malformed (`want.size == None`), `present_blob` must
    /// still verify the on-disk blob's content instead of reusing a truncated file by name alone.
    #[test]
    fn a_truncated_blob_is_not_reused_when_size_is_unknown() {
        let hub = TestHub::start();
        let name = hub.add_shards("m-nosize", 1, 20_000).remove(0);
        let body = hub.body(&name);
        let sha = hub.sha(&name);
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let blob_path = dir.path().join(&sha);

        // Truncated blob with unknown size must NOT be trusted.
        fs::write(&blob_path, &body[..100]).unwrap();
        let want_no_size = LfsOid {
            sha: sha.clone(),
            size: None,
        };
        assert!(
            present_blob(dir.path(), &want_no_size).is_none(),
            "a truncated blob must not pass when want.size is None"
        );
        let want_sized = LfsOid {
            sha: sha.clone(),
            size: Some(body.len() as u64),
        };
        assert!(present_blob(dir.path(), &want_sized).is_none());

        // End-to-end: download_to_blob re-fetches and replaces the truncated blob.
        let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
        let (blob, hex, size) = download_to_blob(
            &url,
            dir.path(),
            &name,
            Some(&want_no_size),
            None,
            crate::http::ConnBudget::new(1).claim(),
            &progress::group(),
        )
        .expect("re-download should succeed");
        assert_eq!((hex, size), (sha.clone(), body.len() as u64));
        assert_eq!(fs::read(&blob).unwrap(), body);
        assert_eq!(
            hub.served_bodies(&name).len(),
            1,
            "the truncated blob must be re-fetched"
        );

        // Once intact, `present_blob` accepts it both with and without `want.size`.
        assert_eq!(
            present_blob(dir.path(), &want_no_size),
            Some((blob_path.clone(), body.len() as u64))
        );
        assert_eq!(
            present_blob(dir.path(), &want_sized),
            Some((blob_path, body.len() as u64))
        );
    }
}
