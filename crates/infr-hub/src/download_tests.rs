use super::*;
use crate::blobs::{present_blob, sanitise, temp_stem};
use crate::fetch::MAX_COMPANION_BYTES;
use crate::testhttp::{RangeFault, TestHub};

const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

#[test]
fn resume_headers_build() {
    // Nothing on disk → no resume directives.
    assert_eq!(resume_headers(0, Some("etag")), None);
    assert_eq!(resume_headers(0, None), None);
    // Bytes on disk with a stored validator → Range + If-Range.
    assert_eq!(
        resume_headers(100, Some("\"abc\"")),
        Some(("bytes=100-".to_string(), Some("\"abc\"".to_string())))
    );
    // Bytes but no validator (pre-feature partial) → Range only.
    assert_eq!(
        resume_headers(100, None),
        Some(("bytes=100-".to_string(), None))
    );
}

#[test]
fn response_validator_prefers_etag() {
    use reqwest::header::{ETAG, HeaderMap, HeaderValue, LAST_MODIFIED};
    let mut h = HeaderMap::new();
    assert_eq!(response_validator(&h), None);
    h.insert(
        LAST_MODIFIED,
        HeaderValue::from_static("Wed, 21 Oct 2026 07:28:00 GMT"),
    );
    assert_eq!(
        response_validator(&h).as_deref(),
        Some("Wed, 21 Oct 2026 07:28:00 GMT")
    );
    h.insert(ETAG, HeaderValue::from_static("W/\"weak\""));
    assert_eq!(
        response_validator(&h).as_deref(),
        Some("Wed, 21 Oct 2026 07:28:00 GMT"),
        "weak ETags must be skipped in favour of Last-Modified"
    );
    h.insert(ETAG, HeaderValue::from_static("\"deadbeef\""));
    assert_eq!(response_validator(&h).as_deref(), Some("\"deadbeef\""));
}

/// `sanitise` maps `/` to `_`, so the sanitised name ALONE is not a unique temp/lock key once
/// subdirectory filenames exist: `a/b.gguf` and `a_b.gguf` would share a `.dl-` partial and one
/// would resume onto the other's bytes (undetectable for a non-LFS file, which is never
/// sha-verified). The appended digest of the full name is what separates them.
#[test]
fn temp_stem_is_collision_free() {
    assert_ne!(temp_stem("a/b.gguf"), temp_stem("a_b.gguf"));
    assert_eq!(sanitise("a/b.gguf"), sanitise("a_b.gguf")); // …the collision it protects against
    assert_eq!(temp_stem("a/b.gguf"), temp_stem("a/b.gguf")); // stable → resume still works
    assert!(
        temp_stem("UD-Q4_K_XL/m.gguf").starts_with("UD-Q4_K_XL_m.gguf-"),
        "readable prefix is kept for debuggability: {}",
        temp_stem("UD-Q4_K_XL/m.gguf")
    );
}

/// The cap boundary, pinned once for both the `Content-Length` pre-flight and the streaming
/// loop (they share this predicate on purpose — a mismatch between them would mean a body
/// rejected in one place and accepted in the other).
#[test]
fn over_cap_boundary() {
    // Uncapped (the model-blob path): nothing is ever too large.
    assert!(!over_cap(0, None));
    assert!(!over_cap(u64::MAX, None));
    // Strictly greater — exactly at the cap is accepted.
    assert!(!over_cap(1023, Some(1024)));
    assert!(!over_cap(1024, Some(1024)));
    assert!(over_cap(1025, Some(1024)));
    // A resumed prefix already at the cap means the very next byte trips it.
    assert!(over_cap(MAX_COMPANION_BYTES + 1, Some(MAX_COMPANION_BYTES)));
}

#[test]
fn verify_sha_gate() {
    // Match (case-insensitive) passes.
    assert!(verify_sha("f", SHA_A, Some(SHA_A)).is_ok());
    assert!(verify_sha("f", SHA_A, Some(&SHA_A.to_ascii_uppercase())).is_ok());
    // No expected digest → skipped (non-LFS best-effort).
    assert!(verify_sha("f", SHA_A, None).is_ok());
    // Mismatch fails loudly.
    let other = "b".repeat(64);
    assert!(verify_sha("f", SHA_A, Some(&other)).is_err());
}

/// One file on a [`TestHub`], with `partial` planted as its interrupted single-stream download
/// (and the hub's current validator beside it, as the first attempt would have stored).
fn resume_from(
    hub: &TestHub,
    name: &str,
    partial: &[u8],
    expected_sha: Option<&str>,
    with_validator: bool,
) -> (tempfile::TempDir, Result<(PathBuf, String, u64)>) {
    let expected = expected_sha.map(|sha| LfsOid {
        sha: sha.to_string(),
        size: None,
    });
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let stem = partial_name(name);
    fs::write(dir.path().join(&stem), partial).unwrap();
    if with_validator {
        fs::write(dir.path().join(format!("{stem}.meta")), "\"v1\"").unwrap();
    }
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
    let got = download_to_blob(
        &url,
        dir.path(),
        name,
        expected.as_ref(),
        None,
        crate::http::ConnBudget::new(1).claim(),
        &progress::group(),
    );
    (dir, got)
}

/// A partial that already holds the whole object — the process died between the last byte
/// and the commit — is answered `416` on resume. It must reach the sha256 gate and become the
/// blob, in that ONE request; retrying the same unsatisfiable range is the stuck state.
#[test]
fn a_complete_partial_is_committed_on_416() {
    let hub = TestHub::start();
    let name = hub.add_shards("m-whole", 1, 30_000).remove(0);
    let body = hub.body(&name);
    for expected in [Some(hub.sha(&name)), None] {
        let (dir, got) = resume_from(&hub, &name, &body, expected.as_deref(), true);
        let (blob, hex, size) = got.expect("a complete partial must commit");
        assert_eq!((hex, size), (hub.sha(&name), body.len() as u64));
        assert_eq!(fs::read(blob).unwrap(), body);
        assert!(!dir.path().join(partial_name(&name)).exists());
    }
    let served = hub.served_bodies(&name);
    assert_eq!(served.len(), 2, "one request per attempt: {served:?}");
    assert!(
        served
            .iter()
            .all(|s| s.range == Some((body.len() as u64, None)) && !s.honoured)
    );
}

/// A partial LONGER than the object is not complete, whatever the `416` says: it is thrown away
/// and the object fetched again from byte 0.
#[test]
fn a_416_for_another_size_restarts() {
    let hub = TestHub::start();
    let name = hub.add_shards("m-long", 1, 30_000).remove(0);
    let body = hub.body(&name);
    let mut partial = body.clone();
    partial.extend_from_slice(&[0xEE; 100]);

    let (_dir, got) = resume_from(&hub, &name, &partial, None, true);
    let (blob, _, _) = got.expect("the restart must succeed");
    assert_eq!(fs::read(blob).unwrap(), body);
    let ranges: Vec<_> = hub.served_bodies(&name).iter().map(|s| s.range).collect();
    assert_eq!(ranges, vec![Some((partial.len() as u64, None)), None]);
}

/// A `206` that does not describe exactly the rest of the object is never appended. This is
/// the non-LFS case on purpose: with no advertised digest nothing after this point would catch
/// the splice, so `{"top_k":` plus the wrong span would be committed as valid JSON.
#[test]
fn a_206_for_the_wrong_range_restarts() {
    for fault in [
        RangeFault::SkewStart,
        RangeFault::NoHeader,
        RangeFault::WrongTotal,
    ] {
        let hub = TestHub::start();
        let name = hub.add_shards("m-skew", 1, 30_000).remove(0);
        let body = hub.body(&name);
        hub.fault_ranges(fault);

        let (_dir, got) = resume_from(&hub, &name, &body[..9], None, true);
        let (blob, _, _) = got.unwrap_or_else(|e| panic!("{fault:?}: {e}"));
        assert_eq!(fs::read(blob).unwrap(), body, "{fault:?} was spliced");
        let ranges: Vec<_> = hub.served_bodies(&name).iter().map(|s| s.range).collect();
        assert_eq!(ranges, vec![Some((9, None)), None], "{fault:?}");
    }
}

/// The other half of the check above: a correct `206` is still a resume, not a restart.
#[test]
fn a_correct_206_is_still_appended() {
    let hub = TestHub::start();
    let name = hub.add_shards("m-ok", 1, 30_000).remove(0);
    let body = hub.body(&name);
    let (_dir, got) = resume_from(&hub, &name, &body[..9], None, true);
    assert_eq!(fs::read(got.unwrap().0).unwrap(), body);
    let served = hub.served_bodies(&name);
    assert_eq!(served.len(), 1);
    assert_eq!(served[0].range, Some((9, None)));
    assert!(served[0].honoured);
}

/// A file with no digest and a partial with no validator has nothing to tell a changed object
/// from the same one, and nothing after the download would catch a splice. The partial is
/// dropped and the file fetched from byte 0, with no `Range` sent.
#[test]
fn a_digestless_partial_without_a_validator_is_restarted_not_spliced() {
    let hub = TestHub::start();
    let name = "config.json";
    let body = br#"{"top_k": 40, "top_p": 0.95, "temperature": 1.0}"#.to_vec();
    hub.add_plain_file(name, body.clone());
    let (dir, got) = resume_from(&hub, name, &[b'x'; 9], None, false);
    let (blob, _, _) = got.expect("the restart must succeed");
    assert_eq!(fs::read(blob).unwrap(), body, "the partial was spliced");
    assert!(!dir.path().join(partial_name(name)).exists());
    let ranges: Vec<_> = hub.served_bodies(name).iter().map(|s| s.range).collect();
    assert_eq!(ranges, vec![None]);
}

/// A blob whose sha256 is the advertised one is the object, whatever size the hub states beside
/// it: it is hashed and kept rather than downloaded on every pull.
#[test]
fn an_intact_blob_is_kept_when_the_stated_size_differs() {
    let hub = TestHub::start();
    let name = hub.add_shards("m-size", 1, 20_000).remove(0);
    let body = hub.body(&name);
    let sha = hub.sha(&name);
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    fs::write(dir.path().join(&sha), &body).unwrap();

    let want = LfsOid {
        sha: sha.clone(),
        size: Some(body.len() as u64 + 1),
    };
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
    let (_, hex, size) = download_to_blob(
        &url,
        dir.path(),
        &name,
        Some(&want),
        None,
        crate::http::ConnBudget::new(1).claim(),
        &progress::group(),
    )
    .expect("the cached blob is the object");
    assert_eq!((hex, size), (sha, body.len() as u64));
    assert!(hub.served_bodies(&name).is_empty(), "downloaded again");
}

/// Confirming a cached blob can mean hashing all of it, so the file stops counting as one that is
/// starting before that: the running downloads may take the spare connections meanwhile.
#[test]
fn a_file_being_hashed_no_longer_holds_back_growth() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let sha = "0".repeat(64);
    fs::write(dir.path().join(&sha), b"weights").unwrap();
    let want = LfsOid { sha, size: None };
    let budget = crate::http::ConnBudget::new(2);
    let mut claim = budget.claim();
    assert!(budget.try_grow().is_none());

    assert!(held_blob(dir.path(), &want, "f", &mut claim, &progress::group()).is_none());
    assert!(
        budget.try_grow().is_some(),
        "the file still counts as starting"
    );
}

/// When `X-Linked-Size` is missing or malformed (`want.size == None`), `present_blob` must
/// still verify the on-disk blob's content instead of reusing a truncated file by name alone.
#[test]
fn a_truncated_blob_is_not_reused_when_size_is_unknown() {
    let hub = TestHub::start();
    let name = hub.add_shards("m-nosize", 1, 20_000).remove(0);
    let body = hub.body(&name);
    let sha = hub.sha(&name);
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let blob_path = dir.path().join(&sha);

    // Truncated blob with unknown size must NOT be trusted.
    fs::write(&blob_path, &body[..100]).unwrap();
    let want_no_size = LfsOid {
        sha: sha.clone(),
        size: None,
    };
    assert!(
        present_blob(dir.path(), &want_no_size).is_none(),
        "a truncated blob must not pass when want.size is None"
    );
    let want_sized = LfsOid {
        sha: sha.clone(),
        size: Some(body.len() as u64),
    };
    assert!(present_blob(dir.path(), &want_sized).is_none());

    // End-to-end: download_to_blob re-fetches and replaces the truncated blob.
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
    let (blob, hex, size) = download_to_blob(
        &url,
        dir.path(),
        &name,
        Some(&want_no_size),
        None,
        crate::http::ConnBudget::new(1).claim(),
        &progress::group(),
    )
    .expect("re-download should succeed");
    assert_eq!((hex, size), (sha.clone(), body.len() as u64));
    assert_eq!(fs::read(&blob).unwrap(), body);
    assert_eq!(
        hub.served_bodies(&name).len(),
        1,
        "the truncated blob must be re-fetched"
    );

    // Once intact, `present_blob` accepts it both with and without `want.size`.
    assert_eq!(
        present_blob(dir.path(), &want_no_size),
        Some((blob_path.clone(), body.len() as u64))
    );
    assert_eq!(
        present_blob(dir.path(), &want_sized),
        Some((blob_path, body.len() as u64))
    );
}

/// Plant a ranged partial + plan for a multi-chunk object (both hashed and digestless with a
/// strong ETag), run `download_to_blob`, and assert that it discarded the partial, re-downloaded
/// the full object, and committed `body` with no `.dlr-*` or `.plan` left behind.
fn assert_ranged_partial_restarts(partial: &[u8], mark_done: &[usize]) {
    let chunk = parts::chunk_bytes();
    let size = (chunk * 3 + 500) as usize;
    let hub = TestHub::start();
    let hashed_name = hub.add_shards("m-ranged", 1, size).remove(0);
    let hashed_body = hub.body(&hashed_name);
    let plain_name = "plain-ranged.bin";
    hub.add_plain_file(plain_name, hashed_body);

    for (name, expected_sha) in [
        (hashed_name.as_str(), Some(hub.sha(&hashed_name))),
        (plain_name, None),
    ] {
        let body = hub.body(name);
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let ranged_tmp = dir.path().join(ranged_partial_name(name));
        fs::write(&ranged_tmp, partial).unwrap();
        let mut plan = parts::Plan::fresh(
            body.len() as u64,
            chunk,
            expected_sha.clone(),
            Some("\"v1\"".to_string()),
        );
        for &cell in mark_done {
            plan.mark_done(cell);
        }
        parts::save(&ranged_tmp, &plan).unwrap();

        let expected = expected_sha.map(|sha| LfsOid {
            sha,
            size: Some(body.len() as u64),
        });
        let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
        let (blob, hex, got_size) = download_to_blob(
            &url,
            dir.path(),
            name,
            expected.as_ref(),
            None,
            crate::http::ConnBudget::new(2).claim(),
            &progress::group(),
        )
        .expect("wrong-length ranged partial must restart and succeed");

        assert_eq!((hex, got_size), (hub.sha(name), body.len() as u64));
        assert_eq!(fs::read(&blob).unwrap(), body);
        assert!(!ranged_tmp.exists(), "ranged partial left behind");
        assert!(
            !parts::plan_path(&ranged_tmp).exists(),
            "ranged plan left behind"
        );
        let served = hub.served_bodies(name);
        assert!(!served.is_empty(), "expected a full re-download");
        assert!(served.iter().all(|s| s.honoured), "{served:?}");
        assert!(
            served.iter().any(|s| matches!(s.range, Some((0, _)))),
            "re-download did not fetch from byte 0: {served:?}"
        );
        let total_requested: u64 = served
            .iter()
            .map(|s| match s.range {
                Some((a, Some(b))) => b - a + 1,
                other => panic!("expected bounded range, got {other:?}"),
            })
            .sum();
        assert!(
            total_requested >= body.len() as u64,
            "requested only {total_requested} of {} bytes: {served:?}",
            body.len()
        );
    }
}

/// A ranged partial longer than its plan is discarded and re-downloaded rather than failing
/// every rerun, both when hashed and when digestless with a strong ETag.
#[test]
fn a_ranged_partial_longer_than_its_plan_restarts() {
    let size = (parts::chunk_bytes() * 3 + 500) as usize;
    let partial = vec![0xEE; size + 100];
    assert_ranged_partial_restarts(&partial, &[0]);
    assert_ranged_partial_restarts(&partial, &[0, 1, 2, 3]);
}

/// A ranged partial shorter than its plan with every cell marked done is discarded and
/// re-downloaded rather than failing every rerun, both when hashed and when digestless with a
/// strong ETag.
#[test]
fn a_short_ranged_partial_with_all_cells_done_restarts() {
    let size = (parts::chunk_bytes() * 3 + 500) as usize;
    let partial = vec![0xEE; size - 100];
    assert_ranged_partial_restarts(&partial, &[0, 1, 2, 3]);
}

/// Chunked SHA-256 hashing reports every read chunk's byte count and produces the exact same digest
/// as [`hash_file`].
#[test]
fn hash_file_with_progress_reports_chunks_and_matches_digest() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let file = dir.path().join("multi-chunk.bin");
    // 5 MiB (> two 2 MiB hash chunks) so the callback fires multiple times.
    let payload: Vec<u8> = (0..(5 * 1024 * 1024 + 123))
        .map(|i| (i % 251) as u8)
        .collect();
    fs::write(&file, &payload).unwrap();

    let mut plain = Sha256::new();
    let plain_len = crate::blobs::hash_file(&file, &mut plain).unwrap();
    let plain_hex = finalize_hex(plain);

    let mut chunked = Sha256::new();
    let mut chunks = Vec::new();
    let chunked_len = hash_file_with_progress(&file, &mut chunked, |n| chunks.push(n)).unwrap();
    let chunked_hex = finalize_hex(chunked);

    assert_eq!(chunked_len, payload.len() as u64);
    assert_eq!(chunked_len, plain_len);
    assert_eq!(chunked_hex, plain_hex);
    assert!(
        chunks.len() >= 3,
        "expected >= 3 chunk callbacks for 5 MiB file, got {chunks:?}"
    );
    assert_eq!(chunks.iter().sum::<u64>(), payload.len() as u64);
}

/// Downloading and committing an LFS-verified file drives both the download bar and the
/// `Verifying`/`Finalizing` phases cleanly through `MultiProgress` without leaving a glued `0 B`
/// line behind.
#[test]
fn download_and_commit_draws_verifying_and_finalizing_cleanly() {
    #[derive(Debug, Default, Clone)]
    struct CaptureTerm(std::sync::Arc<std::sync::Mutex<String>>);
    impl indicatif::TermLike for CaptureTerm {
        fn width(&self) -> u16 {
            120
        }
        fn move_cursor_up(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_down(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_right(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn move_cursor_left(&self, _n: usize) -> std::io::Result<()> {
            Ok(())
        }
        fn write_line(&self, s: &str) -> std::io::Result<()> {
            let mut g = self.0.lock().unwrap();
            g.push_str(s);
            g.push('\n');
            Ok(())
        }
        fn write_str(&self, s: &str) -> std::io::Result<()> {
            self.0.lock().unwrap().push_str(s);
            Ok(())
        }
        fn clear_line(&self) -> std::io::Result<()> {
            Ok(())
        }
        fn flush(&self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let hub = TestHub::start();
    // > 1 MiB so commit forces an initial tick on `Verifying` as well as streaming chunks.
    let name = hub.add_shards("m-verify", 1, 1_500_000).remove(0);
    let expected = LfsOid {
        sha: hub.sha(&name),
        size: Some(hub.body(&name).len() as u64),
    };
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());

    let term = CaptureTerm::default();
    let mp = MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::term_like(Box::new(
        term.clone(),
    )));

    let (blob, hex, size) = download_to_blob(
        &url,
        dir.path(),
        &name,
        Some(&expected),
        None,
        crate::http::ConnBudget::new(1).claim(),
        &mp,
    )
    .expect("download + verify + commit must succeed");
    assert_eq!(hex, expected.sha);
    assert_eq!(size, 1_500_000);
    assert!(blob.is_file());

    let drawn = term.0.lock().unwrap().clone();
    assert!(drawn.contains(&format!("Verifying {name}")), "{drawn:?}");
    assert!(drawn.contains('%'), "{drawn:?}");
    assert!(!drawn.contains('━') && !drawn.contains('─'), "{drawn:?}");
}

/// A terminal that keeps the rows on screen, cursor moves and clears applied.
#[derive(Debug, Default)]
struct ScreenState {
    rows: Vec<String>,
    cursor: usize,
    max_visible: usize,
    last_visible: usize,
}

#[derive(Debug, Clone, Default)]
struct ScreenTerm(std::sync::Arc<std::sync::Mutex<ScreenState>>);

impl ScreenTerm {
    fn ensure_row(s: &mut ScreenState) {
        if s.rows.len() <= s.cursor {
            s.rows.resize(s.cursor + 1, String::new());
        }
    }
}

impl indicatif::TermLike for ScreenTerm {
    fn width(&self) -> u16 {
        120
    }
    fn move_cursor_up(&self, n: usize) -> std::io::Result<()> {
        let mut s = self.0.lock().unwrap();
        s.cursor = s.cursor.saturating_sub(n);
        Ok(())
    }
    fn move_cursor_down(&self, n: usize) -> std::io::Result<()> {
        let mut s = self.0.lock().unwrap();
        s.cursor += n;
        Self::ensure_row(&mut s);
        Ok(())
    }
    fn move_cursor_right(&self, _n: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn move_cursor_left(&self, _n: usize) -> std::io::Result<()> {
        Ok(())
    }
    fn write_line(&self, line: &str) -> std::io::Result<()> {
        let width = usize::from(self.width());
        let mut s = self.0.lock().unwrap();
        Self::ensure_row(&mut s);
        // As on a terminal, text after a row filled to the last column starts the next one.
        if !line.is_empty() && s.rows[s.cursor].chars().count() >= width {
            s.cursor += 1;
            Self::ensure_row(&mut s);
        }
        let row = s.cursor;
        s.rows[row].push_str(line);
        s.cursor += 1;
        Self::ensure_row(&mut s);
        Ok(())
    }
    fn write_str(&self, text: &str) -> std::io::Result<()> {
        let mut s = self.0.lock().unwrap();
        Self::ensure_row(&mut s);
        let row = s.cursor;
        s.rows[row].push_str(text);
        Ok(())
    }
    fn clear_line(&self) -> std::io::Result<()> {
        let mut s = self.0.lock().unwrap();
        let row = s.cursor;
        if row < s.rows.len() {
            s.rows[row].clear();
        }
        Ok(())
    }
    fn flush(&self) -> std::io::Result<()> {
        let mut s = self.0.lock().unwrap();
        // A finished file's status line stays on screen above the bars; it is not a bar.
        let visible = s
            .rows
            .iter()
            .filter(|r| !r.trim().is_empty() && !r.starts_with('\u{2713}'))
            .count();
        s.max_visible = s.max_visible.max(visible);
        s.last_visible = visible;
        Ok(())
    }
}

/// Falling back from a ranged download to a single stream clears the ranged bar before removing it,
/// so no stale line remains alongside the stream bar.
#[test]
fn ranged_fallback_clears_its_bar_before_removing_it() {
    let hub = TestHub::start();
    let size = (2 * parts::chunk_bytes()) as usize;
    let name = hub.add_shards("m-fallback", 1, size).remove(0);
    hub.fault_ranges(RangeFault::NoHeader);
    let expected = LfsOid {
        sha: hub.sha(&name),
        size: Some(size as u64),
    };
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());

    let term = ScreenTerm::default();
    let mp = MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::term_like(Box::new(
        term.clone(),
    )));

    let (blob, hex, got) = download_to_blob(
        &url,
        dir.path(),
        &name,
        Some(&expected),
        None,
        crate::http::ConnBudget::new(2).claim(),
        &mp,
    )
    .expect("fallback to stream must succeed");
    assert_eq!(hex, expected.sha);
    assert_eq!(got, size as u64);
    assert!(blob.is_file());

    let state = term.0.lock().unwrap();
    assert_eq!(
        state.max_visible, 1,
        "expected at most one bar line at once"
    );
    assert_eq!(state.last_visible, 0, "all bars must clear at the end");
}

/// A pull that fails leaves no bar behind in the group the next one draws in: what is written
/// between and after them stays, once each.
#[test]
fn a_failed_download_leaves_no_bar_to_corrupt_later_lines() {
    use indicatif::TermLike as _;

    let hub = TestHub::start();
    let name = hub.add_shards("m-leftover", 1, 20_000).remove(0);
    let url = format!("{}/org/repo/resolve/main/{name}", hub.origin());
    let term = ScreenTerm::default();
    let mp = MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::term_like(Box::new(
        term.clone(),
    )));
    let pull = |sha: String| {
        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let want = LfsOid {
            sha,
            size: Some(20_000),
        };
        download_to_blob(
            &url,
            dir.path(),
            &name,
            Some(&want),
            None,
            crate::http::ConnBudget::new(1).claim(),
            &mp,
        )
    };
    // Written straight to the terminal, as a `tracing` line is: the group is not told.
    let log = |line: &str| term.write_line(line).unwrap();

    pull(SHA_A.to_string()).expect_err("the body does not hash to this");
    log("between the pulls");
    pull(hub.sha(&name)).expect("the second pull succeeds");
    log("after the pulls");

    let rows: Vec<String> = term.0.lock().unwrap().rows.clone();
    let shown: Vec<&str> = rows
        .iter()
        .map(|row| row.trim())
        // A pull's own status line is here only while some other test holds a bar: with none, it
        // goes to stderr.
        .filter(|row| !row.is_empty() && !row.starts_with(['\u{26a0}', '\u{2713}']))
        .collect();
    assert_eq!(shown, ["between the pulls", "after the pulls"]);
}
