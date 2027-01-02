use std::io::{Read as _, Write as _};
use std::os::unix::fs::symlink;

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
