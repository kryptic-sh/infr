//! The files a saved run is made of, and their removal.

use super::{check_name, lock_file};
use anyhow::{Context, Result, ensure};
use infr_plat::lock::FileLock;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

pub(super) const EXT: &str = "tolrun";
pub(super) const MANIFEST: &str = "manifest.tolrun";
/// The mark a failed scoring leaves, whose age [`sweep`] reads.
pub(super) const FAILED: &str = "failed.tolrun";

/// How long a case that failed its scoring, or was never finished, is kept.
pub const FAILED_KEEP: Duration = Duration::from_secs(3 * 24 * 60 * 60);

/// Whether `name` is one this module writes: a file of a case, or the temp file
/// `write_sealed` makes for one.
fn is_own(name: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let Some((stem, rest)) = name.split_once('.') else {
        return false;
    };
    let stem_ok =
        stem == "manifest" || stem == "failed" || stem.strip_prefix("record-").is_some_and(digits);
    let rest_ok = rest == EXT
        || rest
            .strip_prefix("tmp.")
            .and_then(|r| r.split_once('.'))
            .is_some_and(|(pid, seq)| digits(pid) && digits(seq));
    stem_ok && rest_ok
}

/// How long, and how long apart at first and at most, an operation is tried again while what it
/// looks at is being removed.
pub(super) const REMOVAL_WAIT: Duration = Duration::from_secs(5);
pub(super) const REMOVAL_PAUSE: Duration = Duration::from_millis(10);
pub(super) const REMOVAL_PAUSE_MAX: Duration = Duration::from_millis(200);

/// What Windows answers for a file or directory another process still has open, a value its ABI
/// fixes; std leaves it `ErrorKind::Uncategorized`.
#[cfg(windows)]
const SHARING_VIOLATION: i32 = 32;

/// Whether `e` can mean that another process is removing what was looked at. Windows answers
/// "access denied", or "sharing violation" while another process still has the file or directory
/// open, until its removal is through, and "access denied" for good where access is really
/// denied: so it is tried again for as long as [`REMOVAL_WAIT`] lasts. macOS answers "invalid
/// argument" from a `mkdir` racing the removal of its parent, an error its man page does not
/// list, so it is tried again the same way.
pub fn being_removed(e: &io::Error) -> bool {
    e.kind() == ErrorKind::NotFound
        || (cfg!(windows) && windows_being_removed(e))
        || (cfg!(target_os = "macos") && e.kind() == ErrorKind::InvalidInput)
}

/// Whether `e` is one of the answers Windows gives while what was looked at is being removed.
#[cfg(windows)]
fn windows_being_removed(e: &io::Error) -> bool {
    e.kind() == ErrorKind::PermissionDenied || e.raw_os_error() == Some(SHARING_VIOLATION)
}

/// No answer of this target's is a Windows one.
#[cfg(not(windows))]
fn windows_being_removed(_: &io::Error) -> bool {
    false
}

/// An operation's tries while what it looks at is being removed: the pause between them doubles
/// from [`REMOVAL_PAUSE`] up to [`REMOVAL_PAUSE_MAX`], and none is made once waiting has come to
/// [`REMOVAL_WAIT`].
pub(super) struct RemovalRetry {
    pause: Duration,
    waited: Duration,
}

impl RemovalRetry {
    pub(super) fn new() -> Self {
        Self {
            pause: REMOVAL_PAUSE,
            waited: Duration::ZERO,
        }
    }

    /// Whether `e` is a removal race with waiting left: sleeps the next pause before answering,
    /// so an error that is not one is answered at once.
    pub(super) fn again(&mut self, e: &io::Error) -> bool {
        if !being_removed(e) || self.waited >= REMOVAL_WAIT {
            return false;
        }
        self.waited += self.pause;
        std::thread::sleep(self.pause);
        self.pause = (self.pause * 2).min(REMOVAL_PAUSE_MAX);
        true
    }
}

// Another process may be saving or removing another case of the same store, so whatever is
// gone by the time it is looked at is done with.
fn unless_gone<T>(mut operation: impl FnMut() -> io::Result<T>) -> io::Result<Option<T>> {
    let mut retry = RemovalRetry::new();
    loop {
        match operation() {
            Ok(value) => return Ok(Some(value)),
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) if retry.again(&e) => {}
            Err(e) => return Err(e),
        }
    }
}

/// A directory itself, not a link to one.
fn is_dir(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|m| m.is_dir())
}

/// Refuse a directory of the store that exists and is not one itself: a link leads out of it.
pub(super) fn refuse_unless_dir(path: &Path) -> Result<()> {
    let found = unless_gone(|| path.symlink_metadata())
        .with_context(|| format!("look at {}", path.display()))?;
    ensure!(
        found.is_none_or(|m| m.is_dir()),
        "{} is not a directory of the saved runs' own",
        path.display()
    );
    Ok(())
}

/// What `dir` holds; nothing where it is not a directory.
fn entries(dir: &Path) -> Result<Vec<std::fs::DirEntry>> {
    if !is_dir(dir) {
        return Ok(Vec::new());
    }
    let listed = unless_gone(|| std::fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>())
        .with_context(|| format!("list {}", dir.display()))?;
    Ok(listed.unwrap_or_default())
}

/// The files of the case at `dir` that are this module's to remove.
fn own_files(dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(entries(dir)?
        .into_iter()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter(|e| e.file_name().to_str().is_some_and(is_own))
        .map(|e| e.path())
        .collect())
}

pub(super) fn bytes_under(dir: &Path) -> Result<u64> {
    let mut bytes = 0;
    for entry in entries(dir)? {
        let Some(meta) = unless_gone(|| entry.metadata())
            .with_context(|| format!("look at {}", entry.path().display()))?
        else {
            continue;
        };
        bytes += if meta.is_dir() {
            bytes_under(&entry.path())?
        } else {
            meta.len()
        };
    }
    Ok(bytes)
}

/// Remove `dir` where nothing is in it; `true` once it is gone.
fn remove_if_empty(dir: &Path) -> Result<bool> {
    match unless_gone(|| std::fs::remove_dir(dir)) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::DirectoryNotEmpty => Ok(false),
        Err(e) => Err(e).with_context(|| format!("remove {}", dir.display())),
    }
}

fn remove_case_dirs(dir: &Path) -> Result<()> {
    if remove_if_empty(dir)?
        && let Some(run) = dir.parent()
    {
        remove_if_empty(run)?;
    }
    Ok(())
}

/// Remove the case at `dir`: its own files, the manifest first so that a removal cut short
/// leaves no case, then the directory and its run's where nothing else is in them.
pub(super) fn remove_case(dir: &Path) -> Result<()> {
    if let Some(run) = dir.parent() {
        refuse_unless_dir(run)?;
    }
    refuse_unless_dir(dir)?;
    let mut files = own_files(dir)?;
    files.sort_by_key(|f| !f.ends_with(MANIFEST));
    for file in files {
        unless_gone(|| std::fs::remove_file(&file))
            .with_context(|| format!("remove {}", file.display()))?;
    }
    remove_case_dirs(dir)
}

/// The directories in `dir` under a name a store gives, links left out.
pub(super) fn stored_dirs(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    Ok(entries(dir)?
        .into_iter()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| Some((e.file_name().into_string().ok()?, e.path())))
        .filter(|(name, _)| check_name(name).is_ok())
        .collect())
}

/// Whether what was last written at `path` is older than [`FAILED_KEEP`] at `now`.
fn is_old(path: &Path, now: SystemTime) -> bool {
    path.symlink_metadata()
        .and_then(|m| m.modified())
        .is_ok_and(|at| now.duration_since(at).is_ok_and(|age| age > FAILED_KEEP))
}

/// Remove every case under `root` that failed its scoring, was never finished or holds nothing,
/// and has not been written for [`FAILED_KEEP`] at `now`. A run not scored yet stays, and so
/// does a case another holder has.
pub fn sweep(root: &Path, now: SystemTime) -> Result<()> {
    let Some(root) = unless_gone(|| root.canonicalize())
        .with_context(|| format!("resolve {}", root.display()))?
    else {
        return Ok(());
    };
    for (run, run_dir) in stored_dirs(&root)? {
        for (case, dir) in stored_dirs(&run_dir)? {
            let Some(_lock) = FileLock::try_acquire(&lock_file(&root, &run, &case)?)
                .with_context(|| format!("lock {}", dir.display()))?
            else {
                continue;
            };
            let files = own_files(&dir)?;
            if files.is_empty() {
                // Its own age: a case with no file of ours has none to go by.
                if entries(&dir)?.is_empty() && is_old(&dir, now) {
                    remove_case_dirs(&dir)?;
                }
                continue;
            }
            let has = |name: &str| files.iter().any(|f| f.ends_with(name));
            let dead = has(FAILED) || !has(MANIFEST);
            if dead && files.iter().all(|f| is_old(f, now)) {
                remove_case(&dir)?;
            }
        }
    }
    Ok(())
}
