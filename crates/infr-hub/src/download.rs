//! One blob's download: choosing between a single stream and a ranged fan-out, resume for both,
//! a progress bar, a size cap for the unverified case, and the end-of-body sha256 gate that decides
//! whether the bytes become a content-addressed blob at all.
//!
//! Everything here is about ONE file. Which files a model is made of, and how many are fetched at a
//! time, belongs to [`crate::pull`] and [`crate::fetch`]; how one file is split across connections
//! belongs to [`crate::ranged`], and what an interrupted split leaves on disk to [`crate::parts`].

use crate::blobs::{
    LfsOid, finalize_hex, hash_file_with_progress, partial_name, present_blob_with_progress,
    ranged_partial_name, sized_blob, verify_sha,
};
use crate::http::{Claim, describe, download_client_for, token};
use crate::parts;
use crate::probe::{self, parse_content_range, parse_unsatisfied_range, validator_of};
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
use tracing::{debug, warn};

/// Stream `url` into `blobs/<sha256>` (HF's content-addressed blob name), resuming a prior partial if
/// present. Returns `(blob_path, hex_digest, total_bytes)`. On a transport error the partial temp file
/// is KEPT so a later call resumes from where it stopped.
///
/// When `expected` is `Some`, it is HF's advertised LFS sha256 (and size) and is used two ways: the
/// download is skipped entirely if that content-addressed blob is already on disk and intact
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
/// digest: a companion ([`crate::fetch::MAX_COMPANION_BYTES`]), a model directory's side files
/// (`infr_gguf::hf_layout::MAX_JSON_BYTES`) and its shard index
/// (`infr_gguf::hf_layout::MAX_INDEX_BYTES`). The advertised `Content-Length` is checked first
/// as a courtesy (fail before writing a byte) but is never trusted on its own — it is
/// attacker-controlled and may be absent under chunked encoding, which is exactly why the loop
/// counts for itself.
///
/// `progress` owns the bar's line. Several of these run at once (one per shard), so the bar joins a
/// group rather than addressing the terminal itself — see [`infr_core::progress::group`]. There is
/// ONE bar per file however many connections carry it: a ranged download's chunk workers all
/// advance the same line, because how far each slice of a shard has got is not a thing anyone wants
/// a line each for.
///
/// `claim` is this file's place in the pull's allowance of simultaneous connections
/// ([`ConnBudget`]). A file of more than one chunk is fetched as ranges whenever the server serves
/// them, even when nothing is spare at its start — it then runs on its own connection and takes
/// more as other files finish. Only a budget of one connection (`hub.pull_jobs` of 0 or 1) keeps
/// every file to one stream and one request.
///
/// The HF bearer token ([`crate::http::token`]) is attached when the environment carries one, so a
/// gated repo works the same on this path as on the metadata calls.
pub fn download_to_blob(
    url: &str,
    blobs: &Path,
    label: &str,
    expected: Option<&LfsOid>,
    max_bytes: Option<u64>,
    mut claim: Claim<'_>,
    progress: &MultiProgress,
) -> Result<(PathBuf, String, u64)> {
    fs::create_dir_all(blobs).map_err(Error::from)?;
    // Content-addressed short-circuit: if we already know the sha and hold that blob at the stated
    // size, we're done. A blob that needs hashing is left to the check under the lock, so that it
    // is hashed once.
    if let Some(want) = expected {
        if let Some((blob, size)) = sized_blob(blobs, want) {
            debug!(
                "blob {} already present ({size} bytes); skipping download of {label}",
                want.sha
            );
            return Ok((blob, want.sha.clone(), size));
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
    // Checked again now that we hold the lock, this time by content where the size does not
    // settle it: a racing process may have finished this exact blob while we waited.
    if let Some(want) = expected {
        if let Some((blob, size)) = held_blob(blobs, want, label, &mut claim, progress) {
            debug!(
                "blob {} already present ({size} bytes); skipping download of {label}",
                want.sha
            );
            return Ok((blob, want.sha.clone(), size));
        }
        if let Ok(meta) = fs::metadata(blobs.join(&want.sha)) {
            warn!(
                "blob {} ({} bytes) could not be confirmed by its sha256; downloading it again",
                want.sha,
                meta.len()
            );
        }
    }

    // Ranged first; `None` means "not this one" and falls through to the single stream below.
    let (tmp, pb) = match fetch_ranged(&obj, &temps, max_bytes, claim, progress)? {
        Some(done) => done,
        None => fetch_stream(&obj, &temps, max_bytes, progress)?,
    };
    commit(&obj, &temps, &tmp, blobs, pb, progress)
}

/// Retire `pb` immediately so completed shard bars never pile up in `MultiProgress`.
///
/// `indicatif` only reaps finished bars once every bar above them is done; calling
/// `finish_and_clear` before `remove` clears the drawn line on the spot and frees its slot
/// regardless of what is still running above it.
fn clear_bar(progress: &MultiProgress, pb: &ProgressBar) {
    pb.finish_and_clear();
    progress.remove(pb);
}

/// End a failed file's bar and leave `why` on screen as a status line. Not
/// `abandon_with_message`: the group outlives this pull, and an abandoned bar stays in it, so later
/// draws would repeat its line or erase others'.
fn fail_bar(progress: &MultiProgress, pb: &ProgressBar, why: &str) {
    clear_bar(progress, pb);
    progress::status_line(progress, why);
}

/// [`present_blob_with_progress`] for the holder of the file's download lock. Where there is a
/// blob to hash, the file first stops counting as one that is starting ([`Claim::stand_aside`]),
/// since the hash can take long and the running downloads may use the spare connections meanwhile.
fn held_blob(
    blobs: &Path,
    want: &LfsOid,
    label: &str,
    claim: &mut Claim<'_>,
    progress: &MultiProgress,
) -> Option<(PathBuf, u64)> {
    if let Some(hit) = sized_blob(blobs, want) {
        return Some(hit);
    }
    let blob = blobs.join(&want.sha);
    let len = fs::metadata(&blob).ok().filter(|m| m.is_file())?.len();
    claim.stand_aside();
    let pb = progress::bar_in(
        progress,
        Some(len),
        &format!("Verifying {}", progress::compact_label(label, 28)),
        Unit::Bytes,
    );
    if len >= (1 << 20) {
        pb.tick();
    }
    let hit = present_blob_with_progress(blobs, want, |n| pb.inc(n));
    clear_bar(progress, &pb);
    hit
}

/// The object being fetched: where it is, what to call it on screen, and the LFS sha256 and size HF
/// says it has. Passed as one value because every stage of a download needs them — the request,
/// the progress line, the identity a partial is bound to and the gate at the end.
pub struct Object<'a> {
    pub(crate) url: &'a str,
    pub(crate) label: &'a str,
    /// HF's advertised LFS sha256, or `None` for a non-LFS file (which is then unverifiable).
    pub(crate) oid: Option<&'a str>,
    /// HF's advertised LFS size (`X-Linked-Size`), when it sent one.
    pub(crate) size: Option<u64>,
}

/// The on-disk names one download can leave behind, all derived from [`temp_stem`]: the
/// single-stream partial, its `If-Range` validator, and the ranged partial (whose `.plan` sidecar
/// hangs off it in [`crate::parts`]).
///
/// [`temp_stem`]: crate::blobs::temp_stem
struct Temps {
    stream: PathBuf,
    meta: PathBuf,
    ranged: PathBuf,
}

/// Hash the assembled temp file, gate it on the advertised sha256, and — only then — commit it as
/// the content-addressed blob.
///
/// This is the last line of defence, and it is deliberately the ONE place that decides: whether the
/// bytes arrived on one connection or on eight, whether they were resumed or not, they become a
/// blob here or not at all.
fn commit(
    obj: &Object,
    temps: &Temps,
    tmp: &Path,
    blobs: &Path,
    pb: ProgressBar,
    progress: &MultiProgress,
) -> Result<(PathBuf, String, u64)> {
    let label = obj.label;

    // Retire the download bar before starting verification so percentage, rate, and ETA reflect
    // the SHA-256 disk read rather than the network transfer (and clear it even if `metadata`
    // fails).
    clear_bar(progress, &pb);

    let file_len = fs::metadata(tmp).map_err(Error::from)?.len();

    let short_label = progress::compact_label(label, 28);
    let verify_label = if obj.oid.is_some() {
        format!("Verifying {short_label}")
    } else {
        format!("Hashing {short_label}")
    };
    let verify_pb = progress::bar_in(progress, Some(file_len), &verify_label, Unit::Bytes);
    if file_len >= (1 << 20) {
        verify_pb.tick();
    }

    // Hash the COMPLETE file ONCE at the end, not while streaming: a resume would then have to fold
    // the on-disk prefix into the digest again, and over retries on a flaky link that rereads it
    // every time.
    let mut hasher = Sha256::new();
    let hash_res = hash_file_with_progress(tmp, &mut hasher, |n| {
        verify_pb.inc(n);
    });
    let size = match hash_res {
        Ok(size) => size,
        Err(e) => {
            fail_bar(progress, &verify_pb, &format!("⚠ {label} read failed"));
            return Err(e);
        }
    };
    let hex = finalize_hex(hasher);

    // Integrity gate: the body MUST hash to HF's advertised LFS sha256. On mismatch discard the temp
    // (do NOT keep it for resume — a resumed corrupt prefix stays corrupt) and fail loudly.
    if let Err(e) = verify_sha(label, &hex, obj.oid) {
        fail_bar(progress, &verify_pb, &format!("⚠ {label} sha256 mismatch"));
        let _ = fs::remove_file(tmp);
        let _ = fs::remove_file(&temps.meta);
        parts::discard(&temps.ranged);
        return Err(e);
    }
    clear_bar(progress, &verify_pb);

    // HF blob name = bare sha256 hex.
    let blob = blobs.join(&hex);
    let fin_pb = progress::spinner_in(
        progress,
        &format!("Finalizing {}", progress::compact_label(label, 28)),
    );
    // Durably: the bytes are on disk before the blob's name is, so a crash cannot leave the name
    // on unwritten blocks (the single-stream path never synced them; see `present_blob` for the
    // check that catches a short blob anyway).
    let committed = infr_plat::persist::commit_file(tmp, &blob).map_err(Error::from);
    fin_pb.disable_steady_tick();
    if let Err(e) = committed {
        fail_bar(progress, &fin_pb, &format!("⚠ {label} commit failed"));
        return Err(e);
    }
    let _ = fs::remove_file(&temps.meta); // partial committed; validator no longer needed
    let _ = fs::remove_file(parts::plan_path(&temps.ranged));
    clear_bar(progress, &fin_pb);

    progress::status_line(
        progress,
        &format!("✓ {label} ({})", progress::format_bytes(size)),
    );
    debug!("Saved blob: {blob:?}");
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
        let stream_have = fs::metadata(&temps.stream).map_or(0, |m| m.len());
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

    let Some(probe) = probe::probe(obj)? else {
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

    let pb = progress::bar_in(
        progress,
        Some(probe.total),
        &progress::compact_label(label, 32),
        Unit::Bytes,
    );
    let mut existing = existing;
    let mut restarted = false;
    loop {
        match ranged::run(
            obj,
            ranged_tmp,
            existing.take(),
            &probe,
            &mut claim,
            &pb,
            progress,
        ) {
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
                    clear_bar(progress, &pb);
                    return Ok(None);
                }
            }
            // Twice in one run means the object is being rewritten under us; stop rather than loop.
            Err(RangedError::Changed(why)) => {
                parts::discard(ranged_tmp);
                fail_bar(progress, &pb, &format!("⚠ {label} keeps changing upstream"));
                return Err(Error::Other(format!("{label}: {why} (again) — giving up")));
            }
            // The on-disk partial disagrees with its plan's size: keeping it would fail the same
            // way on every rerun, and truncating it is unsafe for a digestless file. Discard it
            // and try once from nothing.
            Err(RangedError::WrongLength(why)) if !restarted => {
                restarted = true;
                parts::discard(ranged_tmp);
                ranged::warn_restart(
                    progress,
                    &format!("{label}: {why}; the partial was discarded, downloading it again"),
                );
                if probe.total <= parts::chunk_bytes() {
                    clear_bar(progress, &pb);
                    return Ok(None);
                }
            }
            Err(RangedError::WrongLength(why)) => {
                parts::discard(ranged_tmp);
                fail_bar(
                    progress,
                    &pb,
                    &format!("⚠ {label} assembled at the wrong length"),
                );
                return Err(Error::Other(format!("{label}: {why}")));
            }
            Err(RangedError::NoRanges(why)) => {
                clear_bar(progress, &pb);
                ranged::warn_restart(
                    progress,
                    &format!("{label}: {why}; falling back to a single stream"),
                );
                parts::discard(ranged_tmp);
                return Ok(None);
            }
            Err(RangedError::Fatal(e)) => {
                fail_bar(progress, &pb, &format!("⚠ {label} interrupted (resumable)"));
                return Err(e);
            }
        }
    }
}

/// The single-stream download: one connection, appending, resumed from the temp file's own length.
/// Kept apart from ranged parallelism on purpose: it is what every server that will not range,
/// every capped side file, every object below the split threshold, every stream partial and
/// `hub.pull_jobs` of 0 or 1 get.
fn fetch_stream(
    obj: &Object,
    temps: &Temps,
    max_bytes: Option<u64>,
    progress: &MultiProgress,
) -> Result<(PathBuf, ProgressBar)> {
    let (url, label) = (obj.url, obj.label);
    let (tmp, meta) = (temps.stream.as_path(), temps.meta.as_path());
    parts::discard(&temps.ranged); // nothing here can use a ranged partial
    let have = fs::metadata(tmp).map_or(0, |m| m.len());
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
        let total = content_range(&resp).and_then(parse_unsatisfied_range);
        if total == Some(have) {
            debug!("{label}: the partial is already complete ({have} bytes)");
            let pb = progress::bar_in(
                progress,
                Some(have),
                &progress::compact_label(label, 32),
                Unit::Bytes,
            );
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
    if resuming && let Err(why) = check_resume(&resp, have) {
        return restart_stream(obj, temps, max_bytes, progress, &why);
    }
    let remaining = resp.content_length();
    let total = remaining.map(|r| if resuming { have + r } else { r });

    // Cheap pre-flight: refuse an announced size over the cap before opening the temp file at all.
    // Advisory only — the loop below is the enforcement (see the fn docs).
    if let (Some(cap), Some(t)) = (max_bytes, total)
        && over_cap(t, max_bytes)
    {
        return Err(Error::Other(format!(
            "{label}: advertised size {t} bytes exceeds the {cap}-byte cap"
        )));
    }

    // Persist the validator for a FUTURE resume — before streaming, so an interrupt mid-body still
    // leaves a usable `If-Range` for the next attempt. On a 206 the stored validator still matches
    // (the server accepted it), so only refresh it on a fresh/200 body.
    if !resuming {
        match response_validator(resp.headers()) {
            Some(v) => {
                if let Err(e) = fs::write(meta, v) {
                    progress::above_bars(progress, || {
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
        debug!("resuming {label} at {have} bytes");
        progress::status_line(
            progress,
            &format!("Resuming {label} from {}", progress::format_bytes(have)),
        );
        fs::OpenOptions::new()
            .append(true)
            .open(tmp)
            .map_err(Error::from)?
    } else {
        fs::File::create(tmp).map_err(Error::from)? // truncates any stale partial (changed object)
    };
    let start = if resuming { have } else { 0 };

    let pb = progress::bar_in(
        progress,
        total,
        &progress::compact_label(label, 32),
        Unit::Bytes,
    );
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
            fail_bar(progress, &pb, &format!("⚠ {label} exceeds {cap} bytes"));
            drop(file);
            let _ = fs::remove_file(tmp);
            let _ = fs::remove_file(meta);
            return Err(Error::Other(format!(
                "{label}: body exceeds the {cap}-byte cap; download aborted"
            )));
        }
        // A transport failure is transient: keep the partial so the next call resumes it.
        Err(StreamError::Io(e)) => {
            fail_bar(progress, &pb, &format!("⚠ {label} interrupted (resumable)"));
            return Err(Error::Other(format!(
                "download failed (partial kept for resume): {e}"
            )));
        }
        // Shutdown requested: keep the partial, exactly like `Io`, so a later `infr pull` resumes
        // it instead of restarting.
        Err(StreamError::Aborted) => {
            fail_bar(
                progress,
                &pb,
                &format!("⚠ {label} interrupted (shutdown, resumable)"),
            );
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
    let Some((first, last, total)) = content_range(resp).and_then(parse_content_range) else {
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
/// validator was stored: the server may then splice, which only the end-of-download sha256 check
/// catches, so [`fetch_stream`] resumes that way only for a file that has a digest.
fn resume_headers(have: u64, validator: Option<&str>) -> Option<(String, Option<String>)> {
    if have == 0 {
        return None;
    }
    Some((format!("bytes={have}-"), validator.map(str::to_string)))
}

/// The value to persist as the `If-Range` validator for a partial: the strong `ETag` if present,
/// else `Last-Modified`. Either is an opaque object identity the server compares on the next resume.
fn response_validator(headers: &reqwest::header::HeaderMap) -> Option<String> {
    validator_of(headers)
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
        Self::Io(e)
    }
}

/// Stream the response body into `file`, advancing the progress bar. The digest is computed in a
/// single final pass over the completed file (see [`download_to_blob`]), not here.
///
/// `cap` (when set) bounds the file's FINAL size — `written` seeds the counter with the bytes a
/// resume already has on disk, so a cap can't be walked past one resumed chunk at a time. The check
/// is per read, BEFORE the buffer is written, so at most one buffer beyond the limit is ever
/// touched and nothing over-long reaches the disk. Doing this here rather than after `stream_into`
/// returns is the whole point: a hostile or broken endpoint answering an unverified request with an
/// endless body must be cut off mid-transfer, not measured once it has already filled the user's
/// cache.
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
        // Polled once per read, so a Ctrl-C during a multi-GB body is bounded by one read rather
        // than waiting for the whole stream.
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

#[cfg(test)]
#[path = "download_tests.rs"]
mod tests;
