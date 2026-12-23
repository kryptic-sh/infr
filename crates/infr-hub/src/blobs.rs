//! What a blobs directory holds: which blob is an object and whether it is intact, the sha256 that
//! decides it, and the names of the partials a download leaves beside them.

use infr_core::error::{Error, Result};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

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

/// Assert the downloaded digest `hex` matches the `expected` LFS sha256 (case-insensitive). `None`
/// means no digest was available (non-LFS file) → verification is skipped.
pub(crate) fn verify_sha(label: &str, hex: &str, expected: Option<&str>) -> Result<()> {
    match expected {
        Some(exp) if !hex.eq_ignore_ascii_case(exp) => Err(Error::Other(format!(
            "sha256 mismatch for {label}: expected {exp}, got {hex} — corrupt download discarded"
        ))),
        _ => Ok(()),
    }
}

/// Read an existing file fully through `hasher` and return the number of bytes hashed.
pub(crate) fn hash_file(path: &Path, hasher: &mut Sha256) -> Result<u64> {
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

pub(crate) fn finalize_hex(hasher: Sha256) -> String {
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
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
pub(crate) fn temp_stem(label: &str) -> String {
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
/// mode (see `fetch_ranged` in [`crate::download`]), so it is known not to split before anything is
/// asked of the hub.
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
pub(crate) fn sanitise(s: &str) -> String {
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
