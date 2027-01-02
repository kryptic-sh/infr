//! A filesystem Unix-domain socket this process opens itself: its owner's alone from the start,
//! never taken from a server that answers on it nor put over a file that is not our socket, and
//! removed on drop while it is still the one that was made.

use std::ffi::CString;
use std::fs::{self, File, Metadata, OpenOptions, TryLockError};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Only the owner may connect.
const SOCKET_MODE: u32 = 0o600;

/// How many times, [`LOCK_RETRY_DELAY`] apart, the socket's lock is asked for.
const LOCK_ATTEMPTS: u32 = 100;
const LOCK_RETRY_DELAY: Duration = Duration::from_millis(50);

/// The file of a socket [`bind_owner_only`] made. Dropping it removes the file, unless another
/// one stands at the path by then.
#[derive(Debug)]
#[must_use = "the socket file is removed when this is dropped"]
pub struct SocketFile {
    path: PathBuf,
    made: Identity,
}

/// Which file stands at a path: device, inode and modification time. A file system may give a
/// new socket the inode of one that is gone, so the time is part of it.
type Identity = (u64, u64, i64, i64);

fn identity(file: &Metadata) -> Identity {
    (file.dev(), file.ino(), file.mtime(), file.mtime_nsec())
}

impl Drop for SocketFile {
    fn drop(&mut self) {
        // Cleanup: a file that cannot be looked at or removed is replaced by the next bind.
        let _lock = lock(&self.path);
        if fs::symlink_metadata(&self.path).is_ok_and(|m| identity(&m) == self.made) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Listen on a new socket at `path`, mode 0600. Nobody can connect before the mode is set: a
/// bound socket that does not listen yet refuses everyone. A socket of this user's that nobody
/// listens on, as a crash leaves one, is replaced.
///
/// A lock on `<path>.lock`, a file of this user's that stays, is held over the check and the
/// bind, so two processes starting at once do not take each other's socket for a stale one.
///
/// # Errors
///
/// `path` is not absolute or too long for a socket address; something at it is not a socket, is
/// another user's, or a server answers on it; or the socket cannot be made there. Outside
/// Linux, a directory that others can write to without the sticky bit is refused too.
pub fn bind_owner_only(path: &Path) -> io::Result<(UnixListener, SocketFile)> {
    check_place(path)?;
    let _lock = lock(path)?;
    if stale_socket(path)? {
        fs::remove_file(path)?;
    }
    let listener = bind_private(path)?;
    let file = SocketFile {
        path: path.to_owned(),
        made: identity(&fs::symlink_metadata(path)?),
    };
    Ok((listener, file))
}

/// What [`bind_owner_only`] would refuse at `path` as things stand, with nothing made or
/// removed: for a caller with long work to do before it binds.
///
/// # Errors
///
/// As [`bind_owner_only`] for the path, its directory and what is at it.
pub fn check_bindable(path: &Path) -> io::Result<()> {
    check_place(path)?;
    stale_socket(path).map(drop)
}

/// What can be told of `path` without looking at what is there.
fn check_place(path: &Path) -> io::Result<()> {
    if !path.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the socket path must be absolute",
        ));
    }
    socket_address(path)?;
    let directory = fs::metadata(path.parent().unwrap_or(path))?;
    if !directory.is_dir() {
        return Err(io::ErrorKind::NotADirectory.into());
    }
    check_writable(path.parent().unwrap_or(path))?;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    if others_can_replace(directory.mode()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the socket's directory is writable by others and has no sticky bit",
        ));
    }
    Ok(())
}

/// Refuse a `directory` this process may not make files in.
fn check_writable(directory: &Path) -> io::Result<()> {
    let name = CString::new(directory.as_os_str().as_bytes())?;
    // SAFETY: `name` is a live NUL-terminated path.
    let refused = unsafe {
        libc::faccessat(
            libc::AT_FDCWD,
            name.as_ptr(),
            libc::W_OK | libc::X_OK,
            libc::AT_EACCESS,
        )
    } < 0;
    if refused {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Whether users other than its owner may rename or remove any file in a directory of `mode`.
#[cfg(any(test, not(any(target_os = "linux", target_os = "android"))))]
fn others_can_replace(mode: u32) -> bool {
    mode & 0o022 != 0 && mode & 0o1000 == 0
}

/// The lock that goes with the socket at `path`, held while the returned file is open. It is on a
/// file of this user's alone.
fn lock(path: &Path) -> io::Result<File> {
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(SOCKET_MODE)
        // No link is followed, and a pipe at the name fails the open instead of blocking it.
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&name)?;
    let found = file.metadata()?;
    // SAFETY: `geteuid` takes nothing and cannot fail.
    let owner = unsafe { libc::geteuid() };
    if !found.is_file() || found.uid() != owner || found.mode() & 0o077 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the socket's lock file is not a file of this user's alone",
        ));
    }
    for _ in 0..LOCK_ATTEMPTS {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(TryLockError::WouldBlock) => std::thread::sleep(LOCK_RETRY_DELAY),
            Err(TryLockError::Error(e)) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "another process keeps the socket's lock",
    ))
}

/// Whether `path` holds a socket nobody listens on, which may be replaced. `false` where it
/// holds nothing; anything else there is an error.
fn stale_socket(path: &Path) -> io::Result<bool> {
    let found = match fs::symlink_metadata(path) {
        Ok(found) => found,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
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
        Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => Ok(true),
        Err(e) => Err(e),
    }
}

/// `socket`, `bind`, `listen`, with the mode set in between: `std`'s `bind` listens at once,
/// under the umask's mode. Linux takes the file's mode from the socket's own, set before the
/// `bind` (the umask can only take bits away); elsewhere it is set on the file afterwards.
fn bind_private(path: &Path) -> io::Result<UnixListener> {
    let (address, length) = socket_address(path)?;
    let socket = new_socket()?;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: `fchmod` takes the open descriptor `socket` owns and no pointer.
    if unsafe { libc::fchmod(socket.as_raw_fd(), SOCKET_MODE as libc::mode_t) } < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `address` is a live `sockaddr_un` of which `length` bytes are the address.
    if unsafe { libc::bind(socket.as_raw_fd(), (&raw const address).cast(), length) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let opened = (|| {
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        fs::set_permissions(
            path,
            std::os::unix::fs::PermissionsExt::from_mode(SOCKET_MODE),
        )?;
        // SAFETY: `socket` is an open, bound stream socket.
        if unsafe { libc::listen(socket.as_raw_fd(), libc::SOMAXCONN) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    })();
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
