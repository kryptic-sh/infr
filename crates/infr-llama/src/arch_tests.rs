use super::*;
use std::path::PathBuf;

/// A file in the temp directory holding `bytes`, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!("infr-peek-{name}-{}", std::process::id()));
        std::fs::write(&path, bytes).expect("write the scratch file");
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Calls `check` with a damaged file and with one that is not there: neither is "some other kind
/// of model".
fn with_unopenable(tag: &str, check: impl Fn(&std::path::Path)) {
    let damaged = Scratch::new(tag, b"GGUF");
    check(&damaged.0);
    check(&damaged.0.with_extension("missing"));
}

#[test]
fn arch_of_reports_a_file_it_cannot_open() {
    with_unopenable("arch", |path| {
        assert!(arch_of(path).is_err(), "{path:?}");
    });
}

#[test]
fn declared_sampling_reports_a_file_it_cannot_open() {
    with_unopenable("declared", |path| {
        assert!(declared_sampling(path).is_err(), "{path:?}");
    });
}

#[test]
fn unapplied_sampling_keys_reports_a_file_it_cannot_open() {
    with_unopenable("unapplied", |path| {
        assert!(unapplied_sampling_keys(path).is_err(), "{path:?}");
    });
}

#[test]
fn has_mtp_head_reports_a_file_it_cannot_open() {
    with_unopenable("mtp", |path| {
        assert!(crate::mtp::has_mtp_head(path).is_err(), "{path:?}");
    });
}

/// A file infr does not read answers "no" to each peek; loading it says why.
#[test]
fn a_header_peek_passes_over_a_file_infr_does_not_read() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(99u32.to_le_bytes());
    bytes.extend([0; 16]);
    let unread = Scratch::new("version", &bytes);
    assert_eq!(arch_of(&unread.0).expect("passes"), None);
    assert_eq!(
        declared_sampling(&unread.0).expect("passes"),
        (None, None, None)
    );
    assert!(unapplied_sampling_keys(&unread.0)
        .expect("passes")
        .is_empty());
    assert!(!crate::mtp::has_mtp_head(&unread.0).expect("passes"));
}
