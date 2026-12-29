//! Making a finished file survive a crash under its final name.

use std::fs::OpenOptions;
use std::io;
use std::path::Path;
#[cfg(any(windows, test, feature = "test-support"))]
use std::time::Duration;

/// How many times [`retry_denied_with`] calls its closure before giving up.
#[cfg(any(windows, test, feature = "test-support"))]
pub(crate) const DENIED_ATTEMPTS: u32 = 6;

/// How long [`retry_denied_with`] waits before its first retry; each later wait doubles it.
#[cfg(any(windows, test, feature = "test-support"))]
pub(crate) const DENIED_BACKOFF: Duration = Duration::from_millis(20);

/// Run `op`, retrying with exponential backoff when it fails with `PermissionDenied`
/// (`ERROR_ACCESS_DENIED` on Windows from antivirus or the search indexer).
#[cfg(any(windows, test, feature = "test-support"))]
pub(crate) fn retry_denied_with<T>(
    backoff: Duration,
    mut op: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    let mut wait = backoff;
    for _ in 1..DENIED_ATTEMPTS {
        match op() {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                std::thread::sleep(wait);
                wait *= 2;
            }
            done => return done,
        }
    }
    op()
}

/// Move the fully written file `tmp` to `dest` (replacing any file there) so that, once this
/// returns, a crash or power loss leaves `dest` holding the complete bytes of `tmp` — never a
/// name that points at blocks the disk had not written yet.
///
/// Two things have to reach the disk, in order: the file's data, then the directory entry that
/// renames it. A plain `rename` promises neither, so a crash shortly after it can leave `dest`
/// present at its full length with unwritten (zero) blocks inside — a file that looks committed
/// and is not.
///
/// **Unix**: `fsync` the file, `rename`, then `fsync` the directory that holds `dest`, which is
/// what makes the new entry itself durable. **Windows**: `FlushFileBuffers` on the file, then
/// `MoveFileExW` with `MOVEFILE_WRITE_THROUGH`, which does not return until the move is flushed —
/// Windows cannot open a directory handle to flush the way unix does — or, when the destination is
/// memory-mapped and `MoveFileExW` refuses it, a POSIX-semantics rename followed by a flush of the
/// renamed file. **Other targets**: an `Unsupported` error rather than an unsynced rename reported
/// as durable.
///
/// The tests below run on Linux and Windows; that the bytes survive a power loss is not observable
/// from a test on either.
pub fn commit_file(tmp: &Path, dest: &Path) -> io::Result<()> {
    // Write access, because Windows refuses `FlushFileBuffers` on a read-only handle.
    OpenOptions::new().write(true).open(tmp)?.sync_all()?;
    rename_durably(tmp, dest)
}

/// Move the fully written file `tmp` to `dest` without replacing an existing `dest`, durably.
///
/// Returns `AlreadyExists` when `dest` is already taken (leaving `tmp` untouched so a caller can
/// retry under another name). Fails loudly and keeps `tmp` if the filesystem refuses every
/// non-replacing move mechanism.
///
/// **Linux**: `renameat2` with `RENAME_NOREPLACE`, falling back to `hard_link` + `remove_file`
/// when the filesystem refuses `RENAME_NOREPLACE`, then directory `fsync`. **macOS**: `renamex_np`
/// with `RENAME_EXCL` (falling back to `hard_link` + `remove_file` when unsupported), then
/// directory `fsync`. **Windows**: `MoveFileExW` with `MOVEFILE_WRITE_THROUGH` (no
/// `MOVEFILE_REPLACE_EXISTING`), retrying briefly on `ERROR_ACCESS_DENIED`.
pub fn commit_file_noreplace(tmp: &Path, dest: &Path) -> io::Result<()> {
    OpenOptions::new().write(true).open(tmp)?.sync_all()?;
    rename_durably_noreplace(tmp, dest)
}

#[cfg(unix)]
fn sync_parent_dir(dest: &Path) -> io::Result<()> {
    let dir = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    match std::fs::File::open(dir)?.sync_all() {
        Err(e) if dir_sync_unsupported(&e) => Ok(()),
        other => other,
    }
}

#[cfg(unix)]
fn rename_durably(tmp: &Path, dest: &Path) -> io::Result<()> {
    std::fs::rename(tmp, dest)?;
    sync_parent_dir(dest)
}

#[cfg(any(target_os = "linux", target_os = "macos", test))]
fn noreplace_unsupported(e: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(
            e.raw_os_error(),
            Some(code) if code == libc::ENOSYS
                || code == libc::EINVAL
                || code == libc::ENOTSUP
                || code == libc::EOPNOTSUPP
        )
    }
    #[cfg(not(unix))]
    {
        e.kind() == io::ErrorKind::Unsupported
    }
}

#[cfg(any(unix, test))]
fn hard_link_unlink(tmp: &Path, dest: &Path) -> io::Result<()> {
    std::fs::hard_link(tmp, dest)?;
    std::fs::remove_file(tmp)
}

#[cfg(any(target_os = "linux", target_os = "macos", test))]
fn rename_noreplace_with(
    tmp: &Path,
    dest: &Path,
    primary: impl FnOnce(&Path, &Path) -> io::Result<()>,
    fallback: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    match primary(tmp, dest) {
        Err(e) if noreplace_unsupported(&e) => fallback(tmp, dest),
        other => other,
    }
}

#[cfg(unix)]
fn path_cstr(path: &Path) -> io::Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "path contains an interior NUL byte",
        )
    })
}

#[cfg(target_os = "linux")]
fn renameat2_noreplace(tmp: &Path, dest: &Path) -> io::Result<()> {
    let (from, to) = (path_cstr(tmp)?, path_cstr(dest)?);
    // SAFETY: `from` and `to` are live NUL-terminated paths for the duration of the syscall.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
fn rename_durably_noreplace(tmp: &Path, dest: &Path) -> io::Result<()> {
    rename_noreplace_with(tmp, dest, renameat2_noreplace, hard_link_unlink)?;
    sync_parent_dir(dest)
}

#[cfg(target_os = "macos")]
fn renamex_excl(tmp: &Path, dest: &Path) -> io::Result<()> {
    let (from, to) = (path_cstr(tmp)?, path_cstr(dest)?);
    // SAFETY: `from` and `to` are live NUL-terminated paths for the duration of the call.
    let rc = unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_os = "macos")]
fn rename_durably_noreplace(tmp: &Path, dest: &Path) -> io::Result<()> {
    rename_noreplace_with(tmp, dest, renamex_excl, hard_link_unlink)?;
    sync_parent_dir(dest)
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn rename_durably_noreplace(tmp: &Path, dest: &Path) -> io::Result<()> {
    hard_link_unlink(tmp, dest)?;
    sync_parent_dir(dest)
}

#[cfg(windows)]
fn rename_durably_noreplace(tmp: &Path, dest: &Path) -> io::Result<()> {
    use windows::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    use windows::core::HSTRING;

    let (from, to) = (HSTRING::from(tmp), HSTRING::from(dest));
    retry_denied_with(DENIED_BACKOFF, || {
        // SAFETY: both arguments are NUL-terminated wide strings owned by this frame for the call.
        unsafe { MoveFileExW(&from, &to, MOVEFILE_WRITE_THROUGH) }
            .map_err(|_| io::Error::last_os_error())
    })
}

#[cfg(not(any(unix, windows)))]
fn rename_durably_noreplace(tmp: &Path, dest: &Path) -> io::Result<()> {
    let _ = (tmp, dest);
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "no durable non-replacing rename on this platform",
    ))
}

/// Is this a directory `fsync` the filesystem cannot do at all, rather than one that failed?
///
/// Some FUSE filesystems, vboxsf and network mounts answer a directory `fsync` with `EINVAL`,
/// `ENOTSUP`/`EOPNOTSUPP` or `ENOSYS`. By then the rename has already happened, so failing the
/// commit would report a committed file as lost, on every call, on that filesystem. Such an answer
/// is taken as success — the same choice SQLite makes — with the durability the filesystem offers.
/// Any other error (`EIO` above all) still fails. The FILE's own sync is never excused this way.
#[cfg(unix)]
fn dir_sync_unsupported(e: &io::Error) -> bool {
    matches!(
        e.raw_os_error(),
        Some(code) if code == libc::EINVAL
            || code == libc::ENOTSUP
            || code == libc::EOPNOTSUPP
            || code == libc::ENOSYS
    )
}

#[cfg(windows)]
fn rename_durably(tmp: &Path, dest: &Path) -> io::Result<()> {
    use windows::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };
    use windows::core::HSTRING;

    use windows::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_USER_MAPPED_FILE};

    let (from, to) = (HSTRING::from(tmp), HSTRING::from(dest));
    // SAFETY: both arguments are NUL-terminated wide strings owned by this frame for the call.
    let moved = unsafe {
        MoveFileExW(
            &from,
            &to,
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    }
    .map_err(|_| io::Error::last_os_error());
    match moved {
        // `MoveFileExW` refuses to replace a file another process has memory-mapped — a model an
        // `infr serve` is running while it is pulled again. std's rename uses POSIX semantics,
        // which unlink the old name and leave the mapping intact; the flush that
        // `MOVEFILE_WRITE_THROUGH` would have waited for is then done on the file under its new
        // name.
        Err(e)
            if e.raw_os_error() == Some(ERROR_ACCESS_DENIED.0 as i32)
                || e.raw_os_error() == Some(ERROR_USER_MAPPED_FILE.0 as i32) =>
        {
            std::fs::rename(tmp, dest)?;
            OpenOptions::new().write(true).open(dest)?.sync_all()
        }
        other => other,
    }
}

#[cfg(not(any(unix, windows)))]
fn rename_durably(tmp: &Path, dest: &Path) -> io::Result<()> {
    let _ = (tmp, dest);
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "no durable rename on this platform",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// The bytes arrive under the final name, the temp name is gone, and an existing file there is
    /// replaced rather than refused. (Durability against power loss is not observable from a test;
    /// this pins the visible half of the contract.)
    #[test]
    fn a_commit_moves_the_bytes_and_replaces_the_old_file() {
        let dir = crate::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let (tmp, dest) = (dir.path().join(".partial"), dir.path().join("blob"));
        fs::write(&dest, b"stale").expect("old file");
        fs::write(&tmp, b"fresh bytes").expect("temp");

        commit_file(&tmp, &dest).expect("commit");

        assert_eq!(fs::read(&dest).expect("read dest"), b"fresh bytes");
        assert!(!tmp.exists(), "the temp name must be gone");
    }

    /// A commit must replace a file another process has memory-mapped: re-pulling a model while an
    /// `infr serve` holds it mapped lands on exactly that. The old mapping keeps the old bytes.
    #[test]
    fn a_commit_replaces_a_mapped_file() {
        let dir = crate::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let (tmp, dest) = (dir.path().join(".partial"), dir.path().join("blob"));
        fs::write(&dest, b"stale").expect("old file");
        fs::write(&tmp, b"fresh bytes").expect("temp");
        let mapped = fs::File::open(&dest).expect("open old file");
        // SAFETY: nothing in this test writes to the mapped file; the commit replaces its name.
        let map = unsafe { memmap2::Mmap::map(&mapped) }.expect("map old file");

        commit_file(&tmp, &dest).expect("commit over a mapped file");

        assert_eq!(fs::read(&dest).expect("read dest"), b"fresh bytes");
        assert_eq!(&map[..], b"stale", "the mapping keeps the bytes it mapped");
    }

    /// The directory-sync answers that mean "this filesystem cannot", and only those, are excused.
    #[cfg(unix)]
    #[test]
    fn only_unsupported_directory_syncs_are_excused() {
        for code in [libc::EINVAL, libc::ENOTSUP, libc::EOPNOTSUPP, libc::ENOSYS] {
            assert!(
                dir_sync_unsupported(&io::Error::from_raw_os_error(code)),
                "{code}"
            );
        }
        for code in [libc::EIO, libc::ENOSPC, libc::EACCES, libc::EBADF] {
            assert!(
                !dir_sync_unsupported(&io::Error::from_raw_os_error(code)),
                "{code}"
            );
        }
        assert!(!dir_sync_unsupported(&io::Error::other("no os code")));
    }

    /// A missing source is an error, not a silent no-op that leaves the caller believing a blob
    /// was committed.
    #[test]
    fn committing_a_missing_file_fails() {
        let dir = crate::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let err = commit_file(&dir.path().join("nope"), &dir.path().join("blob"))
            .expect_err("nothing to commit");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(!dir.path().join("blob").exists());
    }

    #[test]
    fn noreplace_moves_new_file_and_refuses_existing_destination() {
        let dir = crate::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let tmp = dir.path().join(".partial");
        let dest = dir.path().join("run.md");
        fs::write(&tmp, b"run output").expect("temp");

        commit_file_noreplace(&tmp, &dest).expect("fresh commit succeeds");
        assert_eq!(fs::read(&dest).expect("read dest"), b"run output");
        assert!(!tmp.exists(), "temp must be removed after commit");

        let tmp2 = dir.path().join(".partial2");
        fs::write(&tmp2, b"second run").expect("temp2");
        let err = commit_file_noreplace(&tmp2, &dest).expect_err("existing dest must be refused");
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(
            fs::read(&dest).expect("existing dest untouched"),
            b"run output"
        );
        assert_eq!(
            fs::read(&tmp2).expect("temp2 kept on collision"),
            b"second run"
        );
    }

    #[test]
    fn noreplace_falls_back_to_hard_link_on_unsupported_and_keeps_tmp_when_both_fail() {
        let dir = crate::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let tmp = dir.path().join(".partial");
        let dest = dir.path().join("fallback.md");
        fs::write(&tmp, b"payload").expect("temp");

        #[cfg(unix)]
        let unsupported = || io::Error::from_raw_os_error(libc::ENOTSUP);
        #[cfg(not(unix))]
        let unsupported = || io::Error::from(io::ErrorKind::Unsupported);

        rename_noreplace_with(&tmp, &dest, |_, _| Err(unsupported()), hard_link_unlink)
            .expect("hard-link fallback succeeds");
        assert_eq!(fs::read(&dest).expect("read fallback"), b"payload");
        assert!(!tmp.exists(), "temp unlinked by fallback");

        let tmp2 = dir.path().join(".partial-keep");
        let dest2 = dir.path().join("never.md");
        fs::write(&tmp2, b"keep me").expect("temp2");
        let err = rename_noreplace_with(
            &tmp2,
            &dest2,
            |_, _| Err(unsupported()),
            |_, _| Err(io::Error::new(io::ErrorKind::Unsupported, "no link")),
        )
        .expect_err("failing both primary and fallback must error");
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert_eq!(
            fs::read(&tmp2).expect("partial must be preserved when noreplace fails"),
            b"keep me"
        );
        assert!(!dest2.exists());
    }
}
