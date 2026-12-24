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

/// The message names the file, so a warning made of it says which one.
fn assert_names(error: &infr_gguf::Error, path: &std::path::Path) {
    let why = error.to_string();
    assert!(why.contains(&path.display().to_string()), "{why}");
}

#[test]
fn sampling_header_reports_a_file_it_cannot_open() {
    with_unopenable("sampling", |path| {
        assert_names(&sampling_header(path).expect_err("unopenable"), path);
    });
}

#[test]
fn has_mtp_head_reports_a_file_it_cannot_open() {
    with_unopenable("mtp", |path| {
        assert_names(
            &crate::mtp::has_mtp_head(path).expect_err("unopenable"),
            path,
        );
    });
}

/// A file infr does not read answers "no" to each peek; loading it says why.
#[test]
fn a_header_peek_passes_over_a_file_infr_does_not_read() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(99u32.to_le_bytes());
    bytes.extend([0; 16]);
    let unread = Scratch::new("version", &bytes);
    let header = sampling_header(&unread.0).expect("passes");
    assert_eq!(header.arch, None);
    assert_eq!(header.declared, (None, None, None));
    assert!(header.unapplied.is_empty());
    assert!(!crate::mtp::has_mtp_head(&unread.0).expect("passes"));
}
