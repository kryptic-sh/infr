//! Asking whether one object can be fetched in ranges: the `HEAD` that says how big it is and which
//! validator to present, and the range headers a server answers with.

use crate::download::Object;
use crate::http::{api_client, describe, same_host_download_client, token, METADATA_TIMEOUT};
use infr_core::error::{Error, Result};
use reqwest::header::{ACCEPT_RANGES, CONTENT_LENGTH, ETAG, LAST_MODIFIED};
use tracing::debug;

/// What the probe `HEAD` learned about the object: how big it is, and the validator to present on
/// each range request.
pub(crate) struct Probe {
    pub(crate) total: u64,
    pub(crate) validator: Option<String>,
}

/// Ask the object how big it is and whether it can be fetched in pieces, with a `HEAD`.
///
/// `Ok(None)` is the graceful fallback and covers everything uncertain: a server that does not
/// advertise `Accept-Ranges: bytes`, one that will not say how long the object is, an error status,
/// or a digestless object whose server sends no strong `If-Range` validator (without either a
/// sha256 or a validator, chunk GETs could splice two same-size uploads undetected). The object is
/// then downloaded as a single stream exactly as it was before ranges existed.
///
/// A digestless object (`obj.oid.is_none()`) probes through [`same_host_download_client`] (with
/// [`METADATA_TIMEOUT`]) rather than [`api_client`], so an off-host redirect is refused at the
/// probe instead of building a plan from another host whose chunk GETs would fail.
///
/// A `HEAD` rather than a one-byte ranged `GET` because it costs no body at all — a server that
/// declines the range would answer a ranged `GET` with the WHOLE object, and the client abandoning
/// that response has still made the origin start sending 161 GB down a socket it is about to close.
/// The cost of asking this way is that `Accept-Ranges` is an advertisement rather than a
/// demonstration; the demonstration is every range request, each of which must come back `206`
/// starting at the byte it asked for, and a server that advertised ranges and then declines one
/// falls back to the single stream from there.
pub(crate) fn probe(obj: &Object) -> Result<Option<Probe>> {
    let (url, label) = (obj.url, obj.label);
    let mut req = if obj.oid.is_some() {
        api_client()?.head(url)
    } else {
        same_host_download_client()?
            .head(url)
            .timeout(METADATA_TIMEOUT)
    };
    if let Some(t) = token() {
        req = req.bearer_auth(t);
    }
    let resp = req
        .send()
        .map_err(|e| Error::Other(format!("HEAD {url}: {}", describe(&e))))?;
    if !resp.status().is_success() {
        debug!("{label}: range probe answered HTTP {}", resp.status());
        return Ok(None);
    }
    let ranges = resp
        .headers()
        .get(ACCEPT_RANGES)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(',').any(|t| t.trim().eq_ignore_ascii_case("bytes")));
    if !ranges {
        debug!("{label}: server does not advertise byte ranges; not splitting");
        return Ok(None);
    }
    // The HEADER, not `Response::content_length()` — that reports the length of the body being
    // received, which for a `HEAD` is zero by definition and would read as "no length advertised".
    let Some(total) = resp
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|n| *n > 0)
    else {
        debug!("{label}: no length advertised; not splitting");
        return Ok(None);
    };
    check_total(label, total, obj.size)?;
    let validator = validator_of(resp.headers());
    if obj.oid.is_none() && validator.is_none() {
        debug!("{label}: no sha256 and no validator for If-Range; not splitting");
        return Ok(None);
    }
    Ok(Some(Probe { total, validator }))
}

/// Largest object a ranged download will plan — orders of magnitude above the largest single file
/// this repo has pulled (161 GB), and small enough that its plan is a modest table.
///
/// The total comes from a server's `Content-Length` and sizes the plan's per-cell table up front,
/// so an unchecked one near `u64::MAX` is an allocation that aborts the process before a byte is
/// fetched.
const MAX_OBJECT_BYTES: u64 = 1 << 44;

/// Refuse a probed size the plan must not be built from: past [`MAX_OBJECT_BYTES`], or different
/// from the LFS size (`lfs_size`) the hub's own `HEAD` reported for the same object.
fn check_total(label: &str, total: u64, lfs_size: Option<u64>) -> Result<()> {
    if total > MAX_OBJECT_BYTES {
        return Err(Error::Other(format!(
            "{label}: the server reports {total} bytes, more than the {MAX_OBJECT_BYTES}-byte \
             limit for one file; refusing to download it"
        )));
    }
    match lfs_size {
        Some(size) if size != total => Err(Error::Other(format!(
            "{label}: the server reports {total} bytes but the hub's LFS size is {size}; \
             refusing to download it"
        ))),
        _ => Ok(()),
    }
}

/// The `If-Range` validator a response offers: a strong `ETag` if present, else `Last-Modified`.
/// Weak ETags (`W/...`) are skipped because RFC 9110 §13.1.5 requires strong comparison for
/// `If-Range`.
pub(crate) fn validator_of(headers: &reqwest::header::HeaderMap) -> Option<String> {
    let strong_etag = headers
        .get(ETAG)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with("W/") && !s.starts_with("w/"));
    strong_etag
        .or_else(|| {
            headers
                .get(LAST_MODIFIED)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .map(str::to_string)
}

/// `bytes 200-299/1000` → `(200, 299, 1000)`. `None` for any other shape, including the `*/N`
/// unsatisfied form and an unknown total (`.../*`), neither of which can plan a grid.
pub(crate) fn parse_content_range(value: &str) -> Option<(u64, u64, u64)> {
    let rest = value.trim().strip_prefix("bytes ")?;
    let (span, total) = rest.split_once('/')?;
    let (first, last) = span.split_once('-')?;
    Some((
        first.trim().parse().ok()?,
        last.trim().parse().ok()?,
        total.trim().parse().ok()?,
    ))
}

/// `bytes */1000` → `1000`: the total a `416 Range Not Satisfiable` reports. `None` for any other
/// shape, including a satisfied span.
pub(crate) fn parse_unsatisfied_range(value: &str) -> Option<u64> {
    let total = value.trim().strip_prefix("bytes ")?.strip_prefix("*/")?;
    total.trim().parse().ok()
}
