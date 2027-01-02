use super::*;
use crate::download::Object;
use crate::probe::{parse_content_range, parse_unsatisfied_range, probe};

/// A terminal every write to fails.
#[derive(Debug)]
struct BrokenTerm;

impl indicatif::TermLike for BrokenTerm {
    fn width(&self) -> u16 {
        80
    }
    fn move_cursor_up(&self, _n: usize) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn move_cursor_down(&self, _n: usize) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn move_cursor_right(&self, _n: usize) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn move_cursor_left(&self, _n: usize) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn write_line(&self, _s: &str) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn write_str(&self, _s: &str) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn clear_line(&self) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn flush(&self) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
}

#[test]
fn a_restart_warning_survives_a_terminal_that_cannot_be_written() {
    let group = MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::term_like(
        Box::new(BrokenTerm),
    ));
    let pb = group.add(ProgressBar::new(10));
    pb.tick();
    warn_restart(&group, "why");
    // Panicked here before: the warning's own panic had poisoned the group.
    warn_restart(&group, "why again");
}

#[test]
fn content_range_parses_the_forms_that_matter() {
    assert_eq!(parse_content_range("bytes 0-0/1000"), Some((0, 0, 1000)));
    assert_eq!(
        parse_content_range("bytes 200-299/173458321408"),
        Some((200, 299, 173458321408))
    );
    // Shapes that cannot plan a grid.
    for bad in [
        "bytes */1000", // unsatisfied
        "bytes 0-99/*", // unknown total
        "items 0-99/100",
        "0-99/100",
        "bytes 0-99",
        "",
    ] {
        assert!(parse_content_range(bad).is_none(), "accepted {bad:?}");
    }
}

#[test]
fn unsatisfied_range_parses_only_the_star_form() {
    assert_eq!(parse_unsatisfied_range("bytes */1000"), Some(1000));
    assert_eq!(parse_unsatisfied_range(" bytes */0 "), Some(0));
    for bad in ["bytes 0-99/100", "bytes */*", "*/100", "bytes */x", ""] {
        assert!(parse_unsatisfied_range(bad).is_none(), "accepted {bad:?}");
    }
}

/// A server's `Content-Length` sizes the plan's table before a byte is fetched, so an absurd
/// one — or one that disagrees with the hub's LFS size for the same object — is an error, not
/// an allocation that aborts the process.
#[test]
fn an_absurd_or_mismatched_length_is_refused() {
    use crate::testhttp::TestHub;
    let hub = TestHub::start();
    let name = hub.add_shards("m-huge", 1, 4096).remove(0);
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
    let object = |size| Object {
        url: &url,
        label: &name,
        oid: None,
        size,
    };

    let honest = probe(&object(Some(4096)))
        .unwrap()
        .expect("ranges advertised");
    assert_eq!(honest.total, 4096);

    hub.lie_about_length(&name, u64::MAX);
    let err = probe(&object(None))
        .err()
        .expect("u64::MAX must be refused");
    assert!(err.to_string().contains("refusing"), "{err}");

    hub.lie_about_length(&name, 8192);
    let err = probe(&object(Some(4096)))
        .err()
        .expect("a size mismatch must be refused");
    assert!(err.to_string().contains("LFS size"), "{err}");
    // Without an LFS size to compare against, a plausible length is still accepted.
    assert_eq!(probe(&object(None)).unwrap().unwrap().total, 8192);
}

/// A digestless object whose server sends no strong validator cannot carry `If-Range` and has
/// no end-of-body sha256 to catch a splice across a same-size re-upload, so `probe` declines
/// splitting; either a strong validator or a digest still permits ranges.
#[test]
fn a_digestless_probe_without_a_strong_validator_declines_splitting() {
    use crate::testhttp::TestHub;
    let hub = TestHub::start();
    let name = "plain.bin";
    let body = vec![0xAB; 4096];
    hub.add_plain_file(name, body);
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
    let sha = hub.sha(name);

    hub.set_etag(name, "");
    assert!(
        probe(&Object {
            url: &url,
            label: name,
            oid: None,
            size: None,
        })
        .unwrap()
        .is_none(),
        "no digest and no validator must not split"
    );

    hub.set_etag(name, "W/\"weak\"");
    assert!(
        probe(&Object {
            url: &url,
            label: name,
            oid: None,
            size: None,
        })
        .unwrap()
        .is_none(),
        "a weak ETag is not an If-Range validator"
    );

    // With a digest, no validator is still safe because the sha256 gate catches a splice.
    let with_digest = probe(&Object {
        url: &url,
        label: name,
        oid: Some(&sha),
        size: Some(4096),
    })
    .unwrap()
    .expect("a digest-verified object may still split without a validator");
    assert_eq!(with_digest.total, 4096);
    assert!(with_digest.validator.is_none());

    // With a strong validator, a digestless object may split with `If-Range`.
    hub.set_etag(name, "\"strong\"");
    let with_etag = probe(&Object {
        url: &url,
        label: name,
        oid: None,
        size: None,
    })
    .unwrap()
    .expect("a strong validator allows ranged If-Range");
    assert_eq!(with_etag.validator.as_deref(), Some("\"strong\""));
}

/// A digestless `probe` refuses an off-host redirect rather than building a plan from another
/// host whose chunk GETs would fail; a digest-verified probe still follows a CDN 302, and a
/// same-host redirect still works either way.
#[test]
fn a_digestless_probe_refuses_an_off_host_302() {
    use crate::testhttp::TestHub;
    let hub = TestHub::start();
    let name = "weights.gguf";
    hub.add_file(name, vec![0x42; 4096]);
    let sha = hub.sha(name);
    let elsewhere = hub.origin().replace("127.0.0.1", "localhost");
    hub.lfs_via_cdn(&elsewhere);
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());

    let err = probe(&Object {
        url: &url,
        label: name,
        oid: None,
        size: None,
    })
    .err()
    .expect("a digestless probe must refuse an off-host 302")
    .to_string();
    assert!(err.contains("off-host"), "{err}");
    assert_eq!(
        hub.heads_served(),
        1,
        "the probe must stop before reaching the off-host target"
    );

    // With a digest, the CDN 302 is followed and probed normally.
    let cdn = probe(&Object {
        url: &url,
        label: name,
        oid: Some(&sha),
        size: Some(4096),
    })
    .unwrap()
    .expect("a digest-verified probe follows its CDN 302");
    assert_eq!(cdn.total, 4096);

    // Same-host redirects stay allowed for digestless probes too.
    let same = TestHub::start();
    same.add_plain_file(name, vec![0x42; 4096]);
    same.move_repo("old/repo", "/org/repo");
    let moved_url = format!("{}/old/repo/resolve/main/{name}", same.origin());
    let ok = probe(&Object {
        url: &moved_url,
        label: name,
        oid: None,
        size: None,
    })
    .unwrap()
    .expect("a same-host redirect stays allowed");
    assert_eq!(ok.total, 4096);
}

fn probe_of(total: u64, validator: &str) -> Probe {
    Probe {
        total,
        validator: Some(validator.to_string()),
    }
}

/// The re-upload rule, which is the whole reason the sidecar records an oid: same size, same
/// server, different content — resume it and the blob is half of one upload and half of
/// another, at exactly the right length, and only the sha256 gate stands between that and the
/// user's model directory.
#[test]
fn a_changed_oid_refuses_the_partial() {
    let old = "a".repeat(64);
    let new = "b".repeat(64);
    let plan = Plan::fresh(1000, 100, Some(old.clone()), Some("\"v1\"".into()));

    let same = reconcile(Some(plan.clone()), &probe_of(1000, "\"v1\""), Some(&old))
        .expect("the same object must resume");
    assert_eq!(same.oid.as_deref(), Some(old.as_str()));

    let err = reconcile(Some(plan.clone()), &probe_of(1000, "\"v1\""), Some(&new))
        .expect_err("a re-upload must NOT resume");
    assert!(err.contains("LFS sha256 changed"), "{err}");

    // A resize is the same call for the same reason, and is caught even when no oid is known.
    let err = reconcile(Some(plan.clone()), &probe_of(999, "\"v1\""), Some(&old))
        .expect_err("a resized object must NOT resume");
    assert!(err.contains("999"), "{err}");
}

/// Without an oid the opaque validator is all there is, so it decides — and it is refreshed on
/// every run, because `If-Range` has to be presented in the server's current terms.
#[test]
fn the_validator_decides_when_there_is_no_oid() {
    let plan = Plan::fresh(1000, 100, None, Some("\"v1\"".into()));
    let err = reconcile(Some(plan.clone()), &probe_of(1000, "\"v2\""), None)
        .expect_err("a changed validator must not resume an unhashed object");
    assert!(err.contains("validator changed"), "{err}");
    // …but an oid, once known, outranks it: same content, new edge, new ETag → resume.
    let sha = "c".repeat(64);
    let hashed = Plan::fresh(1000, 100, Some(sha.clone()), Some("\"v1\"".into()));
    let ok = reconcile(Some(hashed), &probe_of(1000, "\"v2\""), Some(&sha)).unwrap();
    assert_eq!(
        ok.validator.as_deref(),
        Some("\"v2\""),
        "validator refreshed"
    );
}

/// With no digest in this run and no validator on one side, nothing identifies the partial, so
/// it is refused; a digest in this run still lets the end-of-download check catch a splice.
#[test]
fn a_missing_validator_without_a_digest_refuses_the_partial() {
    let probe_without = Probe {
        total: 1000,
        validator: None,
    };
    let planned_with = Plan::fresh(1000, 100, None, Some("\"v1\"".into()));
    let err = reconcile(Some(planned_with), &probe_without, None)
        .expect_err("a probe with no validator cannot confirm the partial");
    assert!(err.contains("no validator on one side"), "{err}");

    let planned_without = Plan::fresh(1000, 100, None, None);
    let err = reconcile(
        Some(planned_without.clone()),
        &probe_of(1000, "\"v1\""),
        None,
    )
    .expect_err("a plan with no validator cannot be confirmed");
    assert!(err.contains("no validator on one side"), "{err}");

    let sha = "f".repeat(64);
    reconcile(Some(planned_without), &probe_of(1000, "\"v1\""), Some(&sha))
        .expect("a digest in this run keeps the resume");
}

/// An oid on only one side cannot be compared, so the validator decides there too. A partial
/// planned with an oid and resumed in a run that has none would otherwise continue with no
/// identity check at all, and that run has no digest left to verify the blob against.
#[test]
fn the_validator_decides_when_one_side_has_no_oid() {
    let sha = "e".repeat(64);
    let hashed = Plan::fresh(1000, 100, Some(sha.clone()), Some("\"v1\"".into()));
    let err = reconcile(Some(hashed), &probe_of(1000, "\"v2\""), None)
        .expect_err("a changed validator must not resume when this run has no oid");
    assert!(err.contains("validator changed"), "{err}");

    let unhashed = Plan::fresh(1000, 100, None, Some("\"v1\"".into()));
    let err = reconcile(Some(unhashed), &probe_of(1000, "\"v2\""), Some(&sha))
        .expect_err("a changed validator must not resume a partial planned without an oid");
    assert!(err.contains("validator changed"), "{err}");
}

/// A fresh plan takes its whole shape from the probe.
#[test]
fn no_partial_plans_from_the_probe() {
    let sha = "d".repeat(64);
    let p = reconcile(None, &probe_of(4096, "\"v9\""), Some(&sha)).unwrap();
    assert_eq!(p.size, 4096);
    assert_eq!(p.chunk, parts::chunk_bytes());
    assert_eq!(p.oid.as_deref(), Some(sha.as_str()));
    assert_eq!(p.validator.as_deref(), Some("\"v9\""));
    assert_eq!(p.completed_bytes(), 0);
}

/// A partial longer than its plan (whether partially or wholly marked done), or shorter than its
/// plan with every cell marked done, returns `RangedError::WrongLength` rather than `Fatal` so
/// the caller can discard it instead of failing the same way on every rerun.
#[test]
fn a_wrong_length_partial_returns_wrong_length() {
    let chunk = parts::chunk_bytes();
    let size = chunk * 2 + 123;
    let sha = "a".repeat(64);
    let probe = probe_of(size, "\"v1\"");
    let obj = Object {
        url: "http://127.0.0.1:0/unused",
        label: "m.gguf",
        oid: Some(&sha),
        size: Some(size),
    };
    let pb = ProgressBar::hidden();

    for (case, file_len, done_cells) in [
        ("longer, all done", (size + 10) as usize, &[0, 1, 2][..]),
        ("longer, partially done", (size + 10) as usize, &[0][..]),
        ("shorter, all done", (size - 10) as usize, &[0, 1, 2][..]),
    ] {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let tmp = dir.path().join(".dlr-test");
        fs::write(&tmp, vec![0x55; file_len]).unwrap();
        let mut plan = Plan::fresh(size, chunk, Some(sha.clone()), Some("\"v1\"".to_string()));
        for &cell in done_cells {
            plan.mark_done(cell);
        }
        let budget = ConnBudget::new(2);
        let mut claim = budget.claim();
        match run(
            &obj,
            &tmp,
            Some(plan),
            &probe,
            &mut claim,
            &pb,
            &MultiProgress::new(),
        ) {
            Err(RangedError::WrongLength(_)) => {}
            Ok(()) => panic!("{case}: expected WrongLength, got Ok"),
            Err(RangedError::Changed(why)) => {
                panic!("{case}: expected WrongLength, got Changed({why})")
            }
            Err(RangedError::NoRanges(why)) => {
                panic!("{case}: expected WrongLength, got NoRanges({why})")
            }
            Err(RangedError::Fatal(e)) => panic!("{case}: expected WrongLength, got Fatal({e})"),
        }
    }
}
