//! What the hub says about one file before its body is fetched: the resolve URL, and the `HEAD`
//! for its LFS sha256 and size, with retries.

use crate::download::LfsOid;
use crate::http::{head_client, token};
use crate::snapshot::is_sha256;
use infr_core::error::Error;
use infr_core::shutdown::shutdown_requested;
use reqwest::StatusCode;
use std::time::Duration;
use tracing::{debug, warn};

/// The `resolve` URL for one file of a repo: what a browser would download.
pub(crate) fn resolve_url(origin: &str, repo: &str, filename: &str) -> String {
    format!("{origin}/{repo}/resolve/main/{filename}")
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
    ///
    /// [`fetch_and_link`]: crate::fetch::fetch_and_link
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
pub(crate) struct HeadRefusal {
    pub(crate) error: Error,
    pub(crate) reason: String,
    pub(crate) unanswered: bool,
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
pub(crate) fn head_lfs_sha_retrying(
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
