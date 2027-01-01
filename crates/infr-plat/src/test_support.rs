//! Helpers for the workspace's tests, compiled for this crate's own tests and, behind the
//! `test-support` feature, for the crates that enable it in their dev-dependencies.

use std::io;
use std::time::Duration;

/// Write a test's `skip:` line past libtest's capture, as `infr_testkit::note_skip` does.
/// `infr-plat` is a leaf below `infr-testkit`, so this crate cannot call it.
#[cfg(test)]
pub(crate) fn note_skip(why: &dyn std::fmt::Display) {
    use std::io::Write as _;
    writeln!(std::io::stderr(), "skip: {why}").expect("stderr");
}

/// How many times [`retry_denied`] calls its closure before it gives up.
pub const DENIED_ATTEMPTS: u32 = crate::persist::DENIED_ATTEMPTS;

/// How long [`retry_denied`] waits before its first retry; each later wait doubles it.
pub const DENIED_BACKOFF: Duration = crate::persist::DENIED_BACKOFF;

/// The descriptor `LISTEN_FDS` counts from: systemd passes the first listening socket on fd 3.
#[cfg(target_os = "linux")]
pub const LISTEN_FD: std::os::fd::RawFd = 3;

/// Hand `fd` to the child `cmd` starts as its [`LISTEN_FD`], the descriptor `LISTEN_FDS` counts
/// from, kept open across the `exec` that starts it — the way systemd passes a listener.
///
/// Call this on the `Command` before spawning it. The parent's `fd` is untouched: the child gets its
/// own copy of the descriptor table from the fork.
#[cfg(target_os = "linux")]
pub fn pass_as_listen_fd(cmd: &mut std::process::Command, fd: std::os::fd::RawFd) {
    use std::os::unix::process::CommandExt as _;
    // SAFETY: runs in the forked child, before `exec`, where only async-signal-safe calls are
    // allowed: `dup2(2)`, `fcntl(2)` and `close(2)` are all on that list.
    unsafe {
        cmd.pre_exec(move || install_listen_fd(fd));
    }
}

/// The child half of [`pass_as_listen_fd`].
#[cfg(target_os = "linux")]
fn install_listen_fd(fd: std::os::fd::RawFd) -> io::Result<()> {
    if fd == LISTEN_FD {
        // `dup2(3, 3)` is a no-op: it neither duplicates nor clears `FD_CLOEXEC`, so a listener that
        // already sits on fd 3 would close at the `exec` that follows. Clear the flag in place.
        // SAFETY: `F_GETFD` only reads the flags of fd 3, a descriptor this process holds.
        let flags = unsafe { libc::fcntl(LISTEN_FD, libc::F_GETFD) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `F_SETFD` writes those same flags back with `FD_CLOEXEC` cleared.
        if unsafe { libc::fcntl(LISTEN_FD, libc::F_SETFD, flags & !libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        return Ok(());
    }
    // SAFETY: `fd` is a descriptor this process holds — the fork copied the descriptor table — and
    // `LISTEN_FD` is a valid descriptor number in the child. `dup2` clears `FD_CLOEXEC` on the new
    // descriptor, so the `exec` keeps it.
    if unsafe { libc::dup2(fd, LISTEN_FD) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// `create()`, called again after a wait that doubles each time while it fails with
/// `PermissionDenied`, at most [`DENIED_ATTEMPTS`] times in all. For a test that creates a
/// fixture in the shared temp root: on Windows something else on the host (antivirus, the
/// indexer) can deny a fresh path there for a moment, and `tempfile` tries a fresh name only
/// after `AlreadyExists`. Any other error, and the last denial, come back as they are.
/// Known issue: docs/known-issues.md, "Creating a temp file on a Windows runner is denied".
pub fn retry_denied<T>(create: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    crate::persist::retry_denied_with(DENIED_BACKOFF, create)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persist::retry_denied_with;

    /// A closure that fails with `kind` for its first `fails` calls, then succeeds, and counts
    /// its calls in `calls`.
    fn failing(
        kind: io::ErrorKind,
        fails: u32,
        calls: &mut u32,
    ) -> impl FnMut() -> io::Result<u32> + '_ {
        move || {
            *calls += 1;
            if *calls <= fails {
                Err(io::Error::from(kind))
            } else {
                Ok(*calls)
            }
        }
    }

    /// A listener that already sits on fd 3 reaches the child: `dup2(3, 3)` is a no-op, so the
    /// descriptor keeps Rust's `FD_CLOEXEC` and would close at the child's `exec`.
    ///
    /// Moving fd 3 aside and putting it back is a process-global window: safe only because nextest
    /// runs one test per process. Under `cargo test` a parallel test holding fd 3 would have it
    /// clobbered for the window.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_listener_already_on_fd_3_survives_the_exec() {
        use std::os::unix::io::IntoRawFd;

        // SAFETY: `F_GETFD` reads fd 3's flags, and `F_DUPFD_CLOEXEC` saves the descriptor if this
        // process holds one there, so it can be put back below.
        let (saved, saved_flags) = unsafe {
            let flags = libc::fcntl(LISTEN_FD, libc::F_GETFD);
            (libc::fcntl(LISTEN_FD, libc::F_DUPFD_CLOEXEC, 64), flags)
        };
        // Own the raw descriptor so this test closes it exactly once: when fd 3 was free (`saved`
        // is negative) `bind` can take it, making `LISTEN_FD` the listener's own descriptor.
        let listener_fd = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .into_raw_fd();
        // SAFETY: `listener_fd` is a live socket, and `LISTEN_FD` is either free, `listener_fd`
        // itself, or the descriptor saved above. `F_SETFD` gives it the `FD_CLOEXEC` Rust sets on
        // its own sockets.
        unsafe {
            assert!(libc::dup2(listener_fd, LISTEN_FD) >= 0, "dup2");
            assert!(libc::fcntl(LISTEN_FD, libc::F_SETFD, libc::FD_CLOEXEC) >= 0);
        }
        let mut cmd = std::process::Command::new("sh");
        cmd.arg("-c").arg("[ -e /proc/self/fd/3 ]");
        pass_as_listen_fd(&mut cmd, LISTEN_FD);
        let status = cmd.status().unwrap();
        // SAFETY: puts this process's own fd 3 and its flags back, frees the copy taken above, and
        // closes the listener's descriptor once. `LISTEN_FD` is closed only when it is a duplicate
        // of `listener_fd`, never when it is `listener_fd` itself.
        unsafe {
            match saved {
                saved if saved >= 0 => {
                    assert!(libc::dup2(saved, LISTEN_FD) >= 0);
                    if saved_flags >= 0 {
                        libc::fcntl(LISTEN_FD, libc::F_SETFD, saved_flags);
                    }
                    libc::close(saved);
                }
                _ if listener_fd != LISTEN_FD => {
                    libc::close(LISTEN_FD);
                }
                _ => {}
            }
            assert_eq!(libc::close(listener_fd), 0, "close the listener");
        }
        assert!(status.success(), "the child lost the listener on fd 3");
    }

    #[test]
    fn a_passing_denial_is_retried() {
        let mut calls = 0;
        let r = retry_denied_with(
            Duration::ZERO,
            failing(io::ErrorKind::PermissionDenied, 2, &mut calls),
        );
        assert_eq!(r.unwrap(), 3);
        assert_eq!(calls, 3);
    }

    #[test]
    fn a_lasting_denial_gives_up_after_the_last_attempt() {
        let mut calls = 0;
        let r = retry_denied_with(
            Duration::ZERO,
            failing(io::ErrorKind::PermissionDenied, u32::MAX, &mut calls),
        );
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(calls, DENIED_ATTEMPTS);
    }

    #[test]
    fn another_error_is_not_retried() {
        let mut calls = 0;
        let r = retry_denied_with(
            Duration::ZERO,
            failing(io::ErrorKind::NotFound, 1, &mut calls),
        );
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::NotFound);
        assert_eq!(calls, 1);
    }

    /// The real helper waits between denials and creates what the closure creates.
    #[test]
    fn a_temp_dir_is_created_through_it() {
        let mut denied = 1;
        let dir = retry_denied(|| {
            if denied > 0 {
                denied -= 1;
                return Err(io::Error::from(io::ErrorKind::PermissionDenied));
            }
            tempfile::tempdir()
        })
        .expect("tempdir");
        assert!(dir.path().is_dir());
    }
}
