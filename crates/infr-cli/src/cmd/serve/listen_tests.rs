use super::*;

#[test]
fn a_relative_unix_address_is_refused() {
    for addr in ["unix:infr.sock", "unix:", "unix:./s"] {
        let e = Listen::resolve(addr).map(|_| ()).expect_err("refused");
        assert!(format!("{e:#}").contains("invalid --addr"), "{addr}: {e:#}");
    }
}

#[cfg(unix)]
#[test]
fn a_unix_address_is_opened_and_goes_with_its_guard() {
    // The guard under test removes it.
    let path = infr_testkit::unique_path(&std::env::temp_dir(), "infr-listen", "");
    let addr = format!("unix:{}", path.display());
    let listen = Listen::resolve(&addr).expect("an absolute path");
    assert_eq!(listen.banner(), addr);
    assert!(listen.check_addr().expect("local only").ip().is_loopback());
    assert!(!path.exists(), "made before it was opened");

    let (bound, guard) = listen.open().expect("open");
    assert!(matches!(bound, Bound::Listener(_)));
    assert!(path.exists());
    drop(guard);
    assert!(!path.exists());
    // The lock beside it stays by design.
    let mut lock = path.into_os_string();
    lock.push(".lock");
    std::fs::remove_file(lock).expect("the lock file");
}

/// `resolve` comes before the models are loaded, `open` after.
#[cfg(unix)]
#[test]
fn a_unix_address_that_cannot_be_used_is_refused_before_anything_is_loaded() {
    let missing = infr_testkit::unique_path(&std::env::temp_dir(), "infr-listen-none", "");
    for path in [
        missing.join("s"),
        std::env::temp_dir().join("a".repeat(200)),
    ] {
        let addr = format!("unix:{}", path.display());
        let e = Listen::resolve(&addr).map(|_| ()).expect_err("refused");
        assert!(format!("{e:#}").contains("--addr unix:"), "{e:#}");
    }
}
