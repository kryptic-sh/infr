//! A filesystem Unix-domain socket this process opens itself: its owner's alone from the start,
//! never taken from a server that answers on it nor put over a file that is not our socket, and
//! removed on drop while it is still the one that was made.

use std::fs::{self, File, Permissions, TryLockError};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Only the owner may connect.
const SOCKET_MODE: u32 = 0o600;

/// How many times, [`LOCK_RETRY_DELAY`] apart, the directory's lock is asked for.
const LOCK_ATTEMPTS: u32 = 100;
const LOCK_RETRY_DELAY: Duration = Duration::from_millis(50);

/// The file of a socket [`bind_owner_only`] made. Dropping it removes the file, unless another
/// one stands at the path by then.
#[derive(Debug)]
#[must_use = "the socket file is removed when this is dropped"]
pub struct SocketFile {
    path: PathBuf,
    device: u64,
    inode: u64,
}

impl Drop for SocketFile {
    fn drop(&mut self) {
        // Cleanup: a file that cannot be looked at or removed is replaced by the next bind.
        let _lock = lock_directory(&self.path);
        if fs::symlink_metadata(&self.path)
            .is_ok_and(|m| (m.dev(), m.ino()) == (self.device, self.inode))
        {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Listen on a new socket at `path`, mode 0600. Nobody can connect before the mode is set: a
/// bound socket that does not listen yet refuses everyone. A socket of this user's that nobody
/// listens on, as a crash leaves one, is replaced.
///
/// The directory is locked over the check and the bind, so two processes starting at once do not
/// take each other's socket for a stale one.
///
/// # Errors
///
/// `path` is not absolute or too long for a socket address; something at it is not a socket, is
/// another user's, or a server answers on it; or the socket cannot be made there.
pub fn bind_owner_only(path: &Path) -> io::Result<(UnixListener, SocketFile)> {
    if !path.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the socket path must be absolute",
        ));
    }
    let _lock = lock_directory(path)?;
    remove_stale(path)?;
    let listener = bind_private(path)?;
    let made = fs::symlink_metadata(path)?;
    let file = SocketFile {
        path: path.to_owned(),
        device: made.dev(),
        inode: made.ino(),
    };
    Ok((listener, file))
}

/// The lock on the directory of `path`, held while the returned file is open.
fn lock_directory(path: &Path) -> io::Result<File> {
    let directory = File::open(path.parent().unwrap_or(path))?;
    for _ in 0..LOCK_ATTEMPTS {
        match directory.try_lock() {
            Ok(()) => return Ok(directory),
            Err(TryLockError::WouldBlock) => std::thread::sleep(LOCK_RETRY_DELAY),
            Err(TryLockError::Error(e)) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "another process keeps the socket's directory locked",
    ))
}

/// Remove a socket nobody listens on from `path`. Anything else there is an error.
fn remove_stale(path: &Path) -> io::Result<()> {
    let found = match fs::symlink_metadata(path) {
        Ok(found) => found,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let refuse = |what: &str| {
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            what.to_owned(),
        ))
    };
    if !found.file_type().is_socket() {
        return refuse("the path exists and is not a socket");
    }
    // SAFETY: `geteuid` takes nothing and cannot fail.
    if found.uid() != unsafe { libc::geteuid() } {
        return refuse("the socket at the path belongs to another user");
    }
    match UnixStream::connect(path) {
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            "a server already answers on the socket",
        )),
        Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => fs::remove_file(path),
        Err(e) => Err(e),
    }
}

/// `socket`, `bind`, `chmod`, `listen`: `std`'s `bind` listens at once, under the umask's mode.
fn bind_private(path: &Path) -> io::Result<UnixListener> {
    let (address, length) = socket_address(path)?;
    let socket = new_socket()?;
    // SAFETY: `address` is a live `sockaddr_un` of which `length` bytes are the address.
    if unsafe { libc::bind(socket.as_raw_fd(), (&raw const address).cast(), length) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let opened = fs::set_permissions(path, Permissions::from_mode(SOCKET_MODE)).and_then(|()| {
        // SAFETY: `socket` is an open, bound stream socket.
        if unsafe { libc::listen(socket.as_raw_fd(), libc::SOMAXCONN) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    });
    if let Err(e) = opened {
        // Cleanup of the file just made; the error of making it is the one to report.
        let _ = fs::remove_file(path);
        return Err(e);
    }
    Ok(UnixListener::from(socket))
}

fn socket_address(path: &Path) -> io::Result<(libc::sockaddr_un, libc::socklen_t)> {
    // SAFETY: `sockaddr_un` is plain integers and byte arrays, for which all zeroes is a value.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    address.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let bytes = path.as_os_str().as_bytes();
    // One byte of `sun_path` stays zero, to end the string.
    if bytes.len() >= address.sun_path.len() || bytes.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "the socket path must be under {} bytes, without a NUL",
                address.sun_path.len()
            ),
        ));
    }
    for (to, from) in address.sun_path.iter_mut().zip(bytes) {
        *to = *from as libc::c_char;
    }
    let length = std::mem::offset_of!(libc::sockaddr_un, sun_path) + bytes.len() + 1;
    Ok((address, length as libc::socklen_t))
}

/// A new Unix stream socket that a child process does not inherit.
fn new_socket() -> io::Result<OwnedFd> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let kind = libc::SOCK_STREAM | libc::SOCK_CLOEXEC;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let kind = libc::SOCK_STREAM;
    // SAFETY: `socket` takes no pointer.
    let raw = unsafe { libc::socket(libc::AF_UNIX, kind, 0) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a non-negative result is a new descriptor that only this owns.
    let socket = unsafe { OwnedFd::from_raw_fd(raw) };
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    // SAFETY: `F_SETFD` sets a flag of the open descriptor `socket` owns.
    if unsafe { libc::fcntl(socket.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(socket)
}

#[cfg(test)]
#[path = "socket_file_tests.rs"]
mod tests;
