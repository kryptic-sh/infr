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
pub const DENIED_ATTEMPTS: u32 = 6;

/// How long [`retry_denied`] waits before its first retry; each later wait doubles it.
pub const DENIED_BACKOFF: Duration = Duration::from_millis(20);

/// `create()`, called again after a wait that doubles each time while it fails with
/// `PermissionDenied`, at most [`DENIED_ATTEMPTS`] times in all. For a test that creates a
/// fixture in the shared temp root: on Windows something else on the host (antivirus, the
/// indexer) can deny a fresh path there for a moment, and `tempfile` tries a fresh name only
/// after `AlreadyExists`. Any other error, and the last denial, come back as they are.
/// Known issue: docs/known-issues.md, "Creating a temp file on a Windows runner is denied".
pub fn retry_denied<T>(create: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    retry_denied_with(DENIED_BACKOFF, create)
}

/// [`retry_denied`] with `backoff` as its first wait.
fn retry_denied_with<T>(
    backoff: Duration,
    mut create: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    let mut wait = backoff;
    for _ in 1..DENIED_ATTEMPTS {
        match create() {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                std::thread::sleep(wait);
                wait *= 2;
            }
            done => return done,
        }
    }
    create()
}

#[cfg(test)]
mod tests {
    use super::*;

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
