use super::Error;
use crate::{watch::WeightWatch, Gguf};
use std::{error::Error as _, path::Path};

/// A GGUF header of `version` with no tensors and the KV pairs `kv`, `count` of them.
fn header(version: u32, count: u64, kv: &[u8]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(version.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(count.to_le_bytes());
    b.extend_from_slice(kv);
    b
}

fn scratch() -> tempfile::TempDir {
    infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap()
}

fn open_error(path: &Path) -> Error {
    Gguf::open(path).map(drop).expect_err("must be refused")
}

/// The message, after checking that it names `path` exactly once.
fn naming_once(e: &Error, path: &Path) -> String {
    let message = e.to_string();
    let path = path.display().to_string();
    assert_eq!(message.matches(&path).count(), 1, "{message}");
    message
}

#[test]
fn a_failed_read_names_the_file_once_and_keeps_its_source() {
    let dir = scratch();
    let path = dir.path().join("absent.gguf");
    let e = open_error(&path);
    assert!(matches!(e, Error::Io { .. }), "{e:?}");
    let source = e.source().expect("an Io error has a source");
    let io: &std::io::Error = source.downcast_ref().expect("an io::Error");
    assert_eq!(io.kind(), std::io::ErrorKind::NotFound);
    assert_eq!(
        naming_once(&e, &path),
        format!("{} could not be read", path.display())
    );
}

/// An error's text and that of every source under it, as a caller that prints the chain reads it.
fn chain(e: &(dyn std::error::Error + 'static)) -> String {
    std::iter::successors(Some(e), |&e| e.source())
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ")
}

#[test]
fn a_chain_says_why_a_read_failed_once() {
    let dir = scratch();
    let path = dir.path().join("absent.gguf");
    let reason = std::fs::File::open(&path)
        .expect_err("no such file")
        .to_string();
    let said = format!("{} could not be read: {reason}", path.display());
    assert_eq!(chain(&open_error(&path)), said);
    assert_eq!(chain(&infr_core::Error::from(open_error(&path))), said);
}

#[test]
fn a_malformed_file_is_named_once_by_its_opener() {
    let dir = scratch();
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, [0u8; 24]).unwrap();
    let e = open_error(&path);
    assert!(matches!(e, Error::Malformed { .. }), "{e:?}");
    assert!(e.source().is_none());
    assert_eq!(
        naming_once(&e, &path),
        format!(
            "{}: not a GGUF file (magic 0x00000000, expected 0x46554747)",
            path.display()
        )
    );
}

#[test]
fn an_unsupported_file_is_named_once_after_the_word_unsupported() {
    let dir = scratch();
    let path = dir.path().join("u.gguf");
    std::fs::write(&path, header(4, 0, &[])).unwrap();
    let e = open_error(&path);
    assert!(matches!(e, Error::Unsupported { .. }), "{e:?}");
    assert!(e.source().is_none());
    assert_eq!(
        naming_once(&e, &path),
        format!(
            "unsupported: {}: GGUF version 4 (supported: 2, 3)",
            path.display()
        )
    );
}

#[test]
fn a_missing_tensor_is_a_bare_answer_that_can_be_given_a_path() {
    let dir = scratch();
    let path = dir.path().join("n.gguf");
    std::fs::write(&path, header(3, 0, &[])).unwrap();
    let g = Gguf::open(&path).unwrap();
    let e = g.tensor_file_range("absent").expect_err("no such tensor");
    assert!(matches!(e, Error::NoTensor { path: None, .. }), "{e:?}");
    assert!(e.source().is_none());
    assert_eq!(e.to_string(), "tensor not found: 'absent'");
    let e = e.at(&path).at(&path);
    assert_eq!(
        naming_once(&e, &path),
        format!("{}: tensor not found: 'absent'", path.display())
    );
}

#[test]
fn a_changed_file_is_named_once() {
    let dir = scratch();
    let path = dir.path().join("c.gguf");
    std::fs::write(&path, [7u8; 64]).unwrap();
    let watch = WeightWatch::open(&path).unwrap();
    std::fs::write(&path, [7u8; 32]).unwrap();
    let e = watch.check().expect_err("a shrunk file");
    assert!(matches!(e, Error::Changed { .. }), "{e:?}");
    assert!(e.source().is_none());
    let message = naming_once(&e, &path);
    assert!(message.contains("size changed 64 -> 32 bytes"), "{message}");
}

#[test]
fn a_directory_is_named_once_by_the_opener() {
    let dir = scratch();
    std::fs::write(dir.path().join("config.json"), "{}").unwrap();
    let e = open_error(dir.path());
    assert!(matches!(e, Error::Malformed { .. }), "{e:?}");
    assert_eq!(
        naming_once(&e, dir.path()),
        format!(
            "{}: config.json: no architectures[0] class name",
            dir.path().display()
        )
    );
}

#[test]
fn a_shard_keeps_its_kind_and_is_the_file_named() {
    let dir = scratch();
    // `split.count` = 2 and `split.no` = 0, both UINT32.
    let mut kv = Vec::new();
    for (key, value) in [("split.count", 2u32), ("split.no", 0)] {
        kv.extend((key.len() as u64).to_le_bytes());
        kv.extend_from_slice(key.as_bytes());
        kv.extend(4u32.to_le_bytes());
        kv.extend(value.to_le_bytes());
    }
    let first = dir.path().join("m-00001-of-00002.gguf");
    let second = dir.path().join("m-00002-of-00002.gguf");
    std::fs::write(&first, header(3, 2, &kv)).unwrap();

    let e = open_error(&first);
    let Error::Io { ref source, .. } = e else {
        panic!("a missing shard is a failed read, got {e:?}");
    };
    assert!(source.raw_os_error().is_some(), "{source:?}");
    naming_once(&e, &second);

    std::fs::write(&second, header(4, 0, &[])).unwrap();
    let e = open_error(&first);
    assert!(matches!(e, Error::Unsupported { .. }), "{e:?}");
    assert_eq!(
        naming_once(&e, &second),
        format!(
            "unsupported: {}: GGUF: shard 2 of 2: GGUF version 4 (supported: 2, 3)",
            second.display()
        )
    );
}

#[test]
fn infr_core_keeps_the_kind_it_has_a_variant_for() {
    let path = Path::new("m.gguf");
    let core = infr_core::Error::from(Error::unsupported("dtype".into()).at(path));
    assert!(matches!(core, infr_core::Error::Unsupported(_)), "{core:?}");
    assert_eq!(core.to_string(), "unsupported: m.gguf: dtype");
    let source = std::io::Error::from(std::io::ErrorKind::NotFound);
    let core = infr_core::Error::from(Error::io(path)(source));
    let infr_core::Error::Io(e) = core else {
        panic!("a failed read stays one, got {core:?}");
    };
    assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
    assert_eq!(e.to_string(), "m.gguf could not be read");
    // The system's error is still under it.
    assert!(e.source().is_some(), "{e:?}");
}

#[test]
fn infr_core_tells_a_bad_file_from_a_moved_one() {
    let path = Path::new("m.gguf");
    let core = infr_core::Error::from(Error::malformed("short".into()).at(path));
    assert!(matches!(core, infr_core::Error::Malformed(_)), "{core:?}");
    assert_eq!(core.to_string(), "m.gguf: short");
    // A name the file has nothing under says nothing against the file.
    let core = infr_core::Error::from(
        Error::NoTensor {
            path: None,
            name: "w".into(),
        }
        .at(path),
    );
    assert!(matches!(core, infr_core::Error::NoTensor(_)), "{core:?}");
    assert_eq!(core.to_string(), "m.gguf: tensor not found: 'w'");
    let core = infr_core::Error::from(Error::Changed {
        path: path.into(),
        what: "moved".into(),
    });
    assert!(matches!(core, infr_core::Error::Changed(_)), "{core:?}");
    assert_eq!(core.to_string(), "m.gguf: moved");
}
