//! What the handle behind a mapping lets other programs do to the file.

use crate::{tests::build_fixture, Gguf};
use infr_core::WeightSource;

#[cfg(windows)]
use crate::{
    mapping::ERROR_SHARING_VIOLATION,
    tests::{assert_writer_refused, chain, two_shard_fixture, write_temp_gguf},
    Error,
};

/// Windows lets a writer in once nothing holds the model.
#[cfg(windows)]
fn assert_writer_admitted(path: &std::path::Path) {
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("a writer of a closed model");
}

#[cfg(windows)]
#[test]
fn an_open_model_refuses_a_writer_until_it_is_dropped() {
    let tmp = write_temp_gguf(&build_fixture());
    let gguf = Gguf::open(tmp.path()).expect("open fixture");
    assert_writer_refused(tmp.path());
    drop(gguf);
    assert_writer_admitted(tmp.path());
}

/// The bytes outlive the model and are still a view of the file, so the writer stays out.
#[cfg(windows)]
#[test]
fn tensor_bytes_refuse_a_writer_after_their_model_is_dropped() {
    let tmp = write_temp_gguf(&build_fixture());
    let gguf = Gguf::open(tmp.path()).expect("open fixture");
    let bytes = gguf.tensor_bytes_arc("tensor0").expect("view");
    let clone = bytes.clone();
    drop(gguf);
    assert_writer_refused(tmp.path());
    drop(bytes);
    assert_writer_refused(tmp.path());
    drop(clone);
    assert_writer_admitted(tmp.path());
}

/// `infr pull` commits a finished download over the old file, which a model in use must allow.
#[test]
fn a_file_renamed_over_an_open_model_leaves_the_mapping_on_the_old_bytes() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let path = dir.path().join("m.gguf");
    let old = build_fixture();
    std::fs::write(&path, &old).expect("write");
    let gguf = Gguf::open(&path).expect("open fixture");
    let loaded = gguf.tensor_bytes("tensor0").expect("bytes").to_vec();

    // The same file but for the last byte of its one tensor.
    let mut new = old.clone();
    *new.last_mut().expect("a fixture has bytes") ^= 0xff;
    let next = dir.path().join("next.gguf");
    std::fs::write(&next, &new).expect("write");
    infr_plat::persist::commit_file(&next, &path).expect("commit over the open model");

    assert_eq!(std::fs::read(&path).expect("read the path"), new);
    assert_eq!(gguf.tensor_bytes("tensor0").expect("bytes"), loaded);
}

#[cfg(windows)]
#[test]
fn a_writer_already_there_is_named_in_the_error() {
    let tmp = write_temp_gguf(&build_fixture());
    let _writer = std::fs::OpenOptions::new()
        .write(true)
        .open(tmp.path())
        .expect("the writer");
    let e = Gguf::open(tmp.path()).map(drop).expect_err("a held file");

    let Error::Io {
        ref path,
        ref source,
    } = e
    else {
        panic!("a refused open is a failed read, got {e:?}");
    };
    assert_eq!(path, tmp.path());
    let os = std::io::Error::from_raw_os_error(ERROR_SHARING_VIOLATION);
    assert_eq!(source.kind(), os.kind());
    let said = chain(&e);
    for part in [
        &path.display().to_string(),
        "another program has the file open or mapped for writing",
        // Windows localises the system's text; std writes this suffix after it itself.
        &format!("(os error {ERROR_SHARING_VIOLATION})"),
    ] {
        assert_eq!(said.matches(part).count(), 1, "{part}: {said}");
    }
    // The system's error is still under it.
    let under = std::error::Error::source(&e)
        .and_then(std::error::Error::source)
        .and_then(|s| s.downcast_ref::<std::io::Error>())
        .expect("the OS error under the message");
    assert_eq!(under.raw_os_error(), Some(ERROR_SHARING_VIOLATION));
}

#[cfg(windows)]
#[test]
fn every_shard_of_a_set_refuses_a_writer() {
    let (_dir, paths) = two_shard_fixture();
    let gguf = Gguf::open(&paths[0]).expect("open shard 1");
    for path in &paths {
        assert_writer_refused(path);
    }
    drop(gguf);
    for path in &paths {
        assert_writer_admitted(path);
    }
}

#[cfg(windows)]
#[test]
fn a_writer_on_a_later_shard_names_that_shard() {
    let (_dir, paths) = two_shard_fixture();
    let _writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&paths[1])
        .expect("the writer");
    let e = Gguf::open(&paths[0]).map(drop).expect_err("a held shard");
    assert!(
        matches!(&e, Error::Io { path, .. } if *path == paths[1]),
        "{e:?}"
    );
}
