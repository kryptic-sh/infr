use std::io::{Read as _, Write as _};
use std::os::unix::fs::{PermissionsExt as _, symlink};

use super::*;

fn directory() -> tempfile::TempDir {
    tempfile::tempdir().expect("a temporary directory")
}

fn mode(path: &Path) -> u32 {
    fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn the_socket_is_its_owners_alone_and_answers() {
    let dir = directory();
    let path = dir.path().join("s");
    let (listener, _file) = bind_owner_only(&path).unwrap();
    assert_eq!(mode(&path), 0o600);
    let mut client = UnixStream::connect(&path).unwrap();
    let (mut accepted, _) = listener.accept().unwrap();
    client.write_all(b"x").unwrap();
    let mut byte = [0];
    accepted.read_exact(&mut byte).unwrap();
    assert_eq!(&byte, b"x");
}

#[test]
fn a_dropped_socket_file_is_removed() {
    let dir = directory();
    let path = dir.path().join("s");
    let (_listener, file) = bind_owner_only(&path).unwrap();
    drop(file);
    assert!(!path.exists());
}

#[test]
fn a_socket_file_that_was_replaced_is_left() {
    let dir = directory();
    let path = dir.path().join("s");
    let (_listener, file) = bind_owner_only(&path).unwrap();
    // Made before the first goes, so that it cannot get the first one's inode.
    let other = dir.path().join("other");
    fs::write(&other, b"not ours").unwrap();
    fs::rename(&other, &path).unwrap();
    drop(file);
    assert_eq!(fs::read(&path).unwrap(), b"not ours");
}

#[test]
fn a_stale_socket_is_replaced() {
    let dir = directory();
    let path = dir.path().join("s");
    // What a crash leaves: the file, with nobody listening.
    drop(UnixListener::bind(&path).unwrap());
    let (_listener, _file) = bind_owner_only(&path).unwrap();
    assert!(UnixStream::connect(&path).is_ok());
    assert_eq!(mode(&path), 0o600);
}

#[test]
fn a_live_servers_socket_is_not_taken() {
    let dir = directory();
    let path = dir.path().join("s");
    let (_listener, _file) = bind_owner_only(&path).unwrap();
    let e = bind_owner_only(&path).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::AddrInUse, "{e}");
    assert!(UnixStream::connect(&path).is_ok());
}

#[test]
fn a_file_that_is_no_socket_is_left() {
    let dir = directory();
    let file = dir.path().join("file");
    fs::write(&file, b"keep").unwrap();
    // A link is not followed to the socket behind it.
    let stale = dir.path().join("stale");
    drop(UnixListener::bind(&stale).unwrap());
    let link = dir.path().join("link");
    symlink(&stale, &link).unwrap();
    for path in [file.as_path(), link.as_path(), dir.path()] {
        let e = bind_owner_only(path).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::AlreadyExists, "{e}");
    }
    assert_eq!(fs::read(&file).unwrap(), b"keep");
    assert!(fs::symlink_metadata(&link).is_ok());
    assert!(fs::symlink_metadata(&stale).is_ok());
}

#[test]
fn a_path_no_socket_can_have_is_refused() {
    for path in ["relative.sock".to_owned(), format!("/{}", "a".repeat(200))] {
        let e = bind_owner_only(Path::new(&path)).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
    }
}

/// The file system may well give the successor the inode the first socket had.
#[test]
fn a_successors_socket_is_left() {
    let dir = directory();
    let path = dir.path().join("s");
    let (listener, first) = bind_owner_only(&path).unwrap();
    drop(listener);
    // File times are coarse: a successor in a real restart is far later than this.
    std::thread::sleep(Duration::from_millis(50));
    let (_listener, _second) = bind_owner_only(&path).unwrap();
    drop(first);
    assert!(UnixStream::connect(&path).is_ok());
}

/// A change of mode after the file appeared is an `IN_ATTRIB` on its directory.
#[cfg(target_os = "linux")]
#[test]
fn the_socket_file_has_its_mode_from_the_start() {
    let dir = directory();
    let path = dir.path().join("s");
    let mut watched = dir.path().as_os_str().as_bytes().to_vec();
    watched.push(0);
    // SAFETY: `inotify_init1` takes no pointer.
    let raw = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    assert!(raw >= 0, "{}", io::Error::last_os_error());
    // SAFETY: a non-negative result is a new descriptor that only this owns.
    let mut events = File::from(unsafe { OwnedFd::from_raw_fd(raw) });
    // SAFETY: `watched` is a NUL-terminated path.
    let watch = unsafe { libc::inotify_add_watch(raw, watched.as_ptr().cast(), libc::IN_ATTRIB) };
    assert!(watch >= 0, "{}", io::Error::last_os_error());
    let (_listener, _file) = bind_owner_only(&path).unwrap();
    assert_eq!(mode(&path), 0o600);
    let e = events
        .read(&mut [0; 4096])
        .expect_err("the mode was changed");
    assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
}

/// The lock is the socket's own, not its directory's.
#[test]
fn a_lock_on_the_directory_delays_nothing() {
    let dir = directory();
    let path = dir.path().join("s");
    let held = File::open(dir.path()).unwrap();
    held.lock().unwrap();
    let (_listener, _file) = bind_owner_only(&path).unwrap();
}

#[test]
fn a_directory_that_cannot_be_listed_takes_a_socket() {
    let dir = directory();
    let inner = dir.path().join("d");
    fs::create_dir(&inner).unwrap();
    fs::set_permissions(&inner, fs::Permissions::from_mode(0o300)).unwrap();
    let made = bind_owner_only(&inner.join("s"));
    // Before any assert, so that the temporary directory can be removed.
    fs::set_permissions(&inner, fs::Permissions::from_mode(0o700)).unwrap();
    let (_listener, _file) = made.unwrap();
}

#[test]
fn a_check_ahead_of_the_bind_changes_nothing() {
    let dir = directory();
    let path = dir.path().join("s");
    check_bindable(&path).unwrap();
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    let missing = check_bindable(&dir.path().join("none").join("s")).unwrap_err();
    assert_eq!(missing.kind(), io::ErrorKind::NotFound, "{missing}");
    drop(UnixListener::bind(&path).unwrap());
    check_bindable(&path).unwrap();
    assert!(path.exists(), "a stale socket was removed");
    fs::remove_file(&path).unwrap();
    let (_listener, _file) = bind_owner_only(&path).unwrap();
    let taken = check_bindable(&path).unwrap_err();
    assert_eq!(taken.kind(), io::ErrorKind::AddrInUse, "{taken}");
}

#[test]
fn only_the_sticky_bit_keeps_others_files_in_a_shared_directory() {
    for (mode, replaceable) in [
        (0o700, false),
        (0o755, false),
        (0o1777, false),
        (0o777, true),
        (0o770, true),
        (0o702, true),
    ] {
        assert_eq!(others_can_replace(mode), replaceable, "{mode:o}");
    }
}

#[test]
fn a_directory_that_cannot_be_written_is_refused_ahead_of_the_bind() {
    // SAFETY: `geteuid` takes nothing and cannot fail.
    if unsafe { libc::geteuid() } == 0 {
        return; // Every directory is writable to root.
    }
    let dir = directory();
    let inner = dir.path().join("d");
    fs::create_dir(&inner).unwrap();
    fs::set_permissions(&inner, fs::Permissions::from_mode(0o500)).unwrap();
    let checked = check_bindable(&inner.join("s"));
    // Before any assert, so that the temporary directory can be removed.
    fs::set_permissions(&inner, fs::Permissions::from_mode(0o700)).unwrap();
    let e = checked.unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::PermissionDenied, "{e}");
}
