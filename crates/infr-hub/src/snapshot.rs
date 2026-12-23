//! Writing the HF cache layout: snapshot links that name their blobs, the check that a remote
//! filename stays inside the cache, and atomic replacement of a file.

use infr_core::error::{Error, Result};
use infr_plat::link::{link_blob, LinkKind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::{
    fs,
    path::{Component, Path, PathBuf},
};
use tracing::{debug, warn};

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
pub(crate) fn link_into_snapshot(snap: &Path, filename: &str, hex: &str) -> Result<PathBuf> {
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
pub(crate) fn links_a_blob(link: &Path, filename: &str, blobs: &Path) -> bool {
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
pub(crate) fn names_blob(link: &Path, target: &str) -> bool {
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
pub(crate) fn is_safe_relative(name: &str) -> bool {
    !name.is_empty()
        && Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// [`is_safe_relative`] as a guard, naming the rejected value so a genuinely odd repo is debuggable.
pub(crate) fn check_relative(name: &str) -> Result<&str> {
    if is_safe_relative(name) {
        Ok(name)
    } else {
        Err(Error::Other(format!(
            "refusing unsafe remote filename {name:?}: must be a relative path with no '..' components"
        )))
    }
}

/// True for a lowercase hex sha256 digest: exactly 64 hex digits.
pub(crate) fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A temporary name beside `path` to build its replacement under before renaming it into place:
/// [`temp_name`] with this process's id, its random [`process_token`] and a per-process sequence.
///
/// The token is what makes the name this process's alone. A pid is unique only within one host
/// and PID namespace, and an HF cache is often shared beyond that — two containers that are both
/// pid 1 on one mounted cache, an NFS home — so a pid-only name could be another live process's
/// in-flight temp. Anything found at a name carrying our own token can only be our own leftover,
/// so it is removed first; other processes' stale temps are left alone.
pub(crate) fn fresh_temp_beside(path: &Path) -> Result<PathBuf> {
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
pub(crate) fn temp_name(path: &Path, pid: u32, token: u64, seq: usize) -> PathBuf {
    let parent = path.parent().unwrap_or(Path::new("."));
    let base = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    parent.join(format!(".{base}.{pid}-{token:016x}-{seq}.tmp"))
}

/// A random value fixed for the life of this process, from std's randomly keyed `RandomState` —
/// the same source `infr_core`'s kernel cache uses for its marker names.
pub(crate) fn process_token() -> u64 {
    static TOKEN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TOKEN.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        std::hash::RandomState::new().build_hasher().finish()
    })
}

/// Remove a leftover at temporary name `temp` (see [`fresh_temp_beside`]); none there is fine.
pub(crate) fn clear_stale_temp(temp: &Path) -> Result<()> {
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
