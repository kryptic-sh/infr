use super::*;
use crate::fetch::{MAX_COMPANION_BYTES, Target, fetch_all, fetch_companions};
use crate::head::resolve_url;
use crate::http::ConnBudget;
use crate::listing::pick;
use crate::parts;
use crate::snapshot::{
    blob_link_target, check_relative, clear_stale_temp, fresh_temp_beside, is_safe_relative,
    is_sha256, link_into_snapshot, names_blob, process_token, temp_name,
};
use crate::testhttp::TestHub;
use infr_plat::link::link_blob;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// A throwaway HF-cache repo dir with the REAL layout (`blobs/` beside `snapshots/<commit>/`).
/// The layout is load-bearing for these tests: [`blob_link_target`] writes `../../blobs/<sha>`
/// from the file's own depth, so a flat scratch directory would leave every snapshot link
/// dangling and the assertions would be measuring the fixture.
struct TempRepo(tempfile::TempDir);

impl TempRepo {
    fn new() -> Self {
        let repo = Self(infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap());
        fs::create_dir_all(repo.blobs()).unwrap();
        fs::create_dir_all(repo.snapshot()).unwrap();
        repo
    }
    fn repo_dir(&self) -> PathBuf {
        self.0.path().join("models--org--repo")
    }
    fn blobs(&self) -> PathBuf {
        self.repo_dir().join("blobs")
    }
    fn snapshot(&self) -> PathBuf {
        self.repo_dir().join("snapshots").join("c1")
    }
}

/// [`fetch_all`] of `files` from `repo` on `hub` into `cache`'s snapshot.
fn fetch_repo(
    hub: &TestHub,
    cache: &TempRepo,
    repo: &str,
    files: &[String],
    jobs: usize,
) -> Result<()> {
    let (origin, repo_dir) = (hub.origin(), cache.repo_dir());
    let target = Target {
        origin: &origin,
        repo_dir: &repo_dir,
        repo,
        commit: "c1",
    };
    fetch_all(&target, files, jobs, &progress::group())
}

/// A repo's GGUF is what is pulled whenever it has one; a repo with none is pulled as a model
/// directory, but only without a selector, and a repo that is neither is refused by name.
#[test]
fn a_repo_without_a_gguf_is_pulled_as_its_model_directory() {
    let list = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let dir = list(&["config.json", "tokenizer.json", "model.safetensors"]);
    assert_eq!(pick("o/r", &dir, None).unwrap(), Pick::Dir);
    let e = pick("o/r", &dir, Some("Q4_K_M")).unwrap_err().to_string();
    assert!(e.contains("no quant to select"), "{e}");

    let both = list(&["config.json", "model.safetensors", "m-Q4_K_M.gguf"]);
    assert_eq!(
        pick("o/r", &both, None).unwrap(),
        Pick::Gguf("m-Q4_K_M.gguf".into())
    );

    let pickle = list(&["config.json", "pytorch_model.bin"]);
    let e = pick("o/r", &pickle, None).unwrap_err().to_string();
    assert!(e.contains("o/r"), "{e}");
}

/// `mmproj-*` files are multimodal projectors, not runnable LM weights: beside a safetensors
/// directory they must not block pulling the directory, and on their own the error must say so
/// rather than claiming no `.gguf` files exist.
#[test]
fn mmproj_ggufs_do_not_block_a_safetensors_directory() {
    let list = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let dir_with_mmproj = list(&[
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "mmproj-model-f16.gguf",
    ]);
    assert_eq!(pick("o/r", &dir_with_mmproj, None).unwrap(), Pick::Dir);
    let e = pick("o/r", &dir_with_mmproj, Some("Q4_K_M"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("no quant to select"), "{e}");
    assert_eq!(
        pick("o/r", &dir_with_mmproj, Some("mmproj-model-f16.gguf")).unwrap(),
        Pick::Gguf("mmproj-model-f16.gguf".into())
    );

    let mmproj_only = list(&["mmproj-model-f16.gguf", "README.md"]);
    let e = pick("o/r", &mmproj_only, None).unwrap_err().to_string();
    assert!(e.contains("mmproj") && e.contains("o/r"), "{e}");
    assert!(
        !e.contains("no .gguf files or safetensors model directory found"),
        "false error message: {e}"
    );
    let e = pick("o/r", &mmproj_only, Some("Q4_K_M"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("no .gguf matching 'Q4_K_M'"), "{e}");
}

#[test]
fn a_commit_that_is_not_a_sha_is_refused() {
    let hub = TestHub::start();
    let valid = "0123456789abcdef0123456789abcdef01234567";
    let bad = [
        "x/y".to_string(),
        "../x".to_string(),
        String::new(),
        "abc".to_string(),
        "a".repeat(41),
        valid.to_uppercase(),
    ];
    for sha in &bad {
        hub.model_info("org/repo", sha, &["m.gguf"]);
        let err = repo_info(&hub.origin(), "org/repo", None).unwrap_err();
        assert!(
            err.to_string().contains(&format!("{sha:?}")),
            "the error names {sha:?}: {err}"
        );
    }
    hub.model_info("org/repo", valid, &["m.gguf"]);
    let (sha, pick, names) = repo_info(&hub.origin(), "org/repo", None).unwrap();
    assert_eq!(sha, valid);
    assert!(matches!(pick, Pick::Gguf(f) if f == "m.gguf"));
    assert_eq!(names, ["m.gguf"]);
}

#[test]
fn a_bad_repo_id_is_refused_before_any_request() {
    let hub = TestHub::start();
    for repo in ["a/b/c", "org/..", "../x", "org\\..\\x", "", "a b/c"] {
        let err = repo_info(&hub.origin(), repo, None).unwrap_err();
        assert!(
            err.to_string().contains("invalid Hugging Face repo id"),
            "{repo:?}: {err}"
        );
    }
    assert_eq!(hub.requests_served(), 0, "no request reached the hub");
    // The counter counts: a valid id does reach it.
    hub.model_info("org/repo", &"a".repeat(40), &["m.gguf"]);
    repo_info(&hub.origin(), "org/repo", None).unwrap();
    assert_eq!(hub.requests_served(), 1);
}

#[test]
fn is_sha256_shape() {
    assert!(is_sha256(SHA_A));
    assert!(is_sha256(
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    ));
    assert!(!is_sha256(&"a".repeat(63))); // too short
    assert!(!is_sha256(&"a".repeat(65))); // too long
    assert!(!is_sha256(&"g".repeat(64))); // non-hex
    assert!(!is_sha256("d41d8cd98f00b204e9800998ecf8427e")); // md5 (32 chars)
    assert!(!is_sha256(""));
}

/// The `..` depth of a snapshot symlink target must follow the file's OWN depth, or the link
/// dangles: `snapshots/<commit>/<file>` is 2 below the repo dir, `snapshots/<commit>/<dir>/<file>`
/// is 3. Verified end-to-end (an actual dangling-vs-readable link) in store.rs's
/// `resolve_subdirectory_gguf_is_cached`.
#[test]
fn blob_link_target_depth_follows_filename() {
    assert_eq!(
        blob_link_target("model.gguf", SHA_A),
        format!("../../blobs/{SHA_A}")
    );
    assert_eq!(
        blob_link_target("UD-Q4_K_XL/model.gguf", SHA_A),
        format!("../../../blobs/{SHA_A}")
    );
    assert_eq!(
        blob_link_target("a/b/model.gguf", SHA_A),
        format!("../../../../blobs/{SHA_A}")
    );
}

/// Subdirectories WORK, traversal does NOT — one rule, both directions. The names come from a
/// remote API response, so a `..` component reaching `Path::join` is an arbitrary-file-write.
#[test]
fn safe_relative_allows_subdirs_rejects_traversal() {
    for ok in [
        "model.gguf",
        "UD-Q4_K_XL/model.gguf",
        "a/b/c/model.gguf",
        "weird..name.gguf",   // `..` in a component is not a `..` component
        "-leading-dash.gguf", // odd but harmless
        "a/./b.gguf",         // `Path` normalises an interior `.` away; still inside `snap`
    ] {
        assert!(is_safe_relative(ok), "{ok} should be accepted");
        assert!(check_relative(ok).is_ok());
    }
    for bad in [
        "",
        "..",
        "../evil.gguf",
        "a/../../evil.gguf",
        "/etc/cron.d/evil",
        ".",
        "./model.gguf",
    ] {
        assert!(!is_safe_relative(bad), "{bad:?} should be rejected");
        let err = check_relative(bad).unwrap_err().to_string();
        assert!(err.contains("unsafe remote filename"), "{err}");
    }
}

/// The companion cap is generous relative to what these files actually are (~2 KB of
/// sampling keys) but finite — the point is bounding an UNVERIFIED download, not policing a
/// plausible size. Pinned so a later edit to the constant is a deliberate decision.
#[test]
fn companion_cap_is_generous_but_finite() {
    assert_eq!(MAX_COMPANION_BYTES, 1 << 20); // ~500x a real generation_config.json
}

/// A shard set fetched concurrently lands COMPLETE: every blob content-addressed by its own
/// sha256, every snapshot symlink readable and carrying that shard's own bytes. A fan-out that
/// crossed two downloads' streams would show up here as a shard holding another's content.
#[test]
fn concurrent_shards_all_land() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-Q4_K_M", 5, 40_000);
    let cache = TempRepo::new();
    let (blobs, snap) = (cache.blobs(), cache.snapshot());

    fetch_repo(&hub, &cache, "org/repo", &files, 4).unwrap();

    for f in &files {
        let got = fs::read(snap.join(f)).expect("snapshot link must resolve to its blob");
        assert_eq!(got, hub.body(f), "{f} has the wrong bytes");
        // …and it is stored under the sha256 of exactly those bytes.
        assert!(blobs.join(hub.sha(f)).exists(), "{f} blob is not addressed");
    }
}

/// The BOUND binds. Ten files with a limit of three must never put a fourth request in flight —
/// asserted on the peak the server itself observed, so an unbounded implementation (spawn one
/// worker per file) fails here instead of passing for looking concurrent.
#[test]
fn concurrency_never_exceeds_the_bound() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-Q8_0", 10, 20_000);
    let cache = TempRepo::new();

    fetch_repo(&hub, &cache, "org/repo", &files, 3).unwrap();

    let peak = hub.peak_concurrent_bodies();
    assert!(peak <= 3, "peak {peak} bodies in flight, bound was 3");
    // …and it really did overlap, or "never exceeded 3" would also be true of a sequential loop and
    // the assertion above would prove nothing.
    assert!(peak >= 2, "peak {peak}: nothing ran concurrently at all");
}

/// `jobs = 1` must be strictly sequential — the setting a metered link or a fussy proxy reaches
/// for.
#[test]
fn one_job_is_sequential() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-seq", 4, 20_000);
    let cache = TempRepo::new();
    let snap = cache.snapshot();

    fetch_repo(&hub, &cache, "org/repo", &files, 1).unwrap();

    assert_eq!(hub.peak_concurrent_bodies(), 1);
    for f in &files {
        assert_eq!(fs::read(snap.join(f)).unwrap(), hub.body(f));
    }
}

/// A file of one chunk or less is fetched by ONE connection however high the bound is set —
/// the "small files are not split at all" rule, whose threshold is the chunk size itself
/// ([`crate::parts::CHUNK_BYTES`]) so that there is one number rather than two.
///
/// The assertion is on the CONNECTION count, not the worker count, and that is deliberate: one
/// worker is spawned because `min(files, jobs)` is one, but an extra worker that finds the queue
/// empty would be harmless, whereas a second connection would not.
#[test]
fn a_small_file_is_not_split() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-solo", 1, parts::chunk_bytes() as usize - 1);
    let cache = TempRepo::new();
    let snap = cache.snapshot();

    fetch_repo(&hub, &cache, "org/repo", &files, 8).unwrap();

    assert_eq!(hub.peak_concurrent_bodies(), 1);
    assert_eq!(fs::read(snap.join(&files[0])).unwrap(), hub.body(&files[0]));
}

/// Resume survives the fan-out: a partial `.dl-` left by an interrupted pull is continued with
/// a `Range` request while its siblings download alongside it, and the finished blob still
/// hashes to the whole file. Per-file temps are what make this safe, so a shared one would show
/// up as a corrupt (sha-refused) blob rather than as a silent pass.
#[test]
fn resume_works_under_concurrency() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-resume", 4, 60_000);
    let cache = TempRepo::new();
    let (blobs, snap) = (cache.blobs(), cache.snapshot());

    // Interrupted earlier: the first 25 000 bytes of shard 3 are already on disk.
    let partial = &files[2];
    let head = 25_000;
    fs::write(
        blobs.join(crate::blobs::partial_name(partial)),
        &hub.body(partial)[..head],
    )
    .unwrap();

    fetch_repo(&hub, &cache, "org/repo", &files, 4).unwrap();

    assert_eq!(
        hub.ranges_served(partial),
        vec![head as u64],
        "the partial must be CONTINUED, not restarted"
    );
    for f in &files {
        assert_eq!(fs::read(snap.join(f)).unwrap(), hub.body(f), "{f}");
    }
}

/// A partial whose object CHANGED upstream is thrown away, not continued. The stored `If-Range`
/// validator no longer matches, so the server answers `200` with the whole body and the prefix is
/// truncated instead of being spliced onto. That splice — old head, new tail, plausible size —
/// reads as a broken quant rather than a broken download, and it is undetectable in the bytes: only
/// restarting, or the sha256 gate, catches it.
#[test]
fn a_stale_partial_is_restarted_not_spliced() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-stale", 2, 40_000);
    let cache = TempRepo::new();
    let (blobs, snap) = (cache.blobs(), cache.snapshot());

    // What an interrupted download of the PREVIOUS upload left behind: a prefix that is not a
    // prefix of the current file, plus the validator that upload was served with.
    let stale = &files[0];
    let partial = crate::blobs::partial_name(stale);
    fs::write(blobs.join(&partial), vec![0xAB; 20_000]).unwrap();
    fs::write(blobs.join(format!("{partial}.meta")), "\"v0\"").unwrap();

    fetch_repo(&hub, &cache, "org/repo", &files, 2).unwrap();

    assert_eq!(
        hub.ranges_served(stale),
        vec![20_000],
        "the resume was attempted (and refused), so this is the splice path"
    );
    assert_eq!(fs::read(snap.join(stale)).unwrap(), hub.body(stale));
    assert!(blobs.join(hub.sha(stale)).exists());
}

/// A body that does not hash to the advertised LFS oid is REFUSED and never linked, with several
/// files in flight as with one: it is the last check between a download spliced from two uploads
/// and the model directory.
#[test]
fn a_mismatched_sha_is_refused_and_unlinked() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-corrupt", 3, 20_000);
    // Shard 2's HEAD advertises a digest its body does not have — what a mid-flight re-upload
    // or a lying mirror looks like from here.
    hub.lie_about_sha(&files[1], SHA_A);
    let cache = TempRepo::new();
    let (blobs, snap) = (cache.blobs(), cache.snapshot());

    let err = fetch_repo(&hub, &cache, "org/repo", &files, 3)
        .expect_err("a sha256 mismatch must fail the pull")
        .to_string();
    assert!(err.contains("sha256 mismatch"), "{err}");

    // Nothing corrupt was kept: no blob under the advertised digest, no link for that shard,
    // and no partial left to resume the bad bytes from.
    assert!(!blobs.join(SHA_A).exists(), "a mismatched blob was stored");
    assert!(!blobs.join(hub.sha(&files[1])).exists());
    assert!(!snap.join(&files[1]).exists(), "a mismatched shard linked");
    assert!(!blobs.join(crate::blobs::partial_name(&files[1])).exists());
}

/// A failure stops the fan-out CLAIMING more work. Without it a repo whose first shard 404s
/// still pulls every other shard — 200 GB for a model that cannot load.
#[test]
fn a_failure_stops_the_remaining_fetches() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-404", 8, 20_000);
    hub.remove(&files[0]);
    let cache = TempRepo::new();
    let snap = cache.snapshot();

    fetch_repo(&hub, &cache, "org/repo", &files, 2)
        .expect_err("a missing shard must fail the pull");

    let fetched = files.iter().filter(|f| snap.join(f).exists()).count();
    assert!(
        fetched < files.len() - 1,
        "{fetched} of {} shards were fetched anyway",
        files.len()
    );
}

/// A HEAD that never answers is not "this file has no digest". The file must be refused
/// rather than downloaded with no sha256 gate — and refused before a byte of its body is asked
/// for, so nothing unverified is left on disk either.
#[test]
fn a_failed_head_refuses_the_file() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-nohead", 1, 20_000);
    hub.fail_heads(usize::MAX);
    let cache = TempRepo::new();

    let err = pull_one(&hub, &cache, &files, 1)
        .expect_err("a file whose digest cannot be read must not be fetched")
        .to_string();
    assert!(err.contains("unverified"), "{err}");
    assert!(
        hub.served_bodies(&files[0]).is_empty(),
        "the body was fetched"
    );
    assert!(!cache.snapshot().join(&files[0]).exists());
}

/// A re-pull of a snapshot that is already complete keeps its files when the HEAD cannot be
/// completed — every attempt `503`s, or the repo now redirects off-host — instead of failing a
/// pull that has nothing to fetch. A real answer (here a `404`) still fails it, and nothing is
/// downloaded either way.
#[test]
fn an_unanswered_head_keeps_an_already_linked_file() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-again", 2, 20_000);
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &files, 1).expect("first pull");
    let bodies =
        |hub: &TestHub| -> usize { files.iter().map(|f| hub.served_bodies(f).len()).sum() };
    let before = bodies(&hub);

    hub.fail_heads(usize::MAX);
    pull_one(&hub, &cache, &files, 1).expect("a 503 HEAD must not fail an up-to-date pull");
    hub.fail_heads(0);

    let elsewhere = hub.origin().replace("127.0.0.1", "localhost");
    hub.move_repo("org/repo", &format!("{elsewhere}/x/y"));
    pull_one(&hub, &cache, &files, 1).expect("an off-host redirect must not fail it either");
    assert_eq!(bodies(&hub), before, "a kept file was downloaded again");
    for f in &files {
        assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    }

    // An entry that resolves but is not a link to a blob in this cache is not kept: here a
    // symlink to some other file, which `exists()` alone would have accepted.
    let hub = TestHub::start();
    let files = hub.add_shards("m-stray", 1, 20_000);
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &files, 1).expect("first pull");
    let stray = cache.0.path().join("stray.gguf");
    fs::write(&stray, b"not a blob").unwrap();
    let link = cache.snapshot().join(&files[0]);
    fs::remove_file(&link).unwrap();
    link_blob(&stray, &link).unwrap();
    hub.fail_heads(usize::MAX);
    pull_one(&hub, &cache, &files, 1).expect_err("a link to a non-blob must not be kept");

    let hub = TestHub::start();
    let files = hub.add_shards("m-gone", 1, 20_000);
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &files, 1).expect("first pull");
    hub.fail_heads_with(usize::MAX, 404);
    pull_one(&hub, &cache, &files, 1).expect_err("a definitive answer still fails the pull");
}

/// A definitive refusal is not retried and is reported as itself: one HEAD, and an error that
/// names the status and what it usually means, not "refusing to download it unverified".
#[test]
fn a_definitive_head_status_fails_at_once() {
    for (status, says) in [(401, "HF_TOKEN"), (404, "no such repo or file")] {
        let hub = TestHub::start();
        let files = hub.add_shards("m-denied", 1, 20_000);
        hub.fail_heads_with(usize::MAX, status);
        let cache = TempRepo::new();
        let err = pull_one(&hub, &cache, &files, 1)
            .expect_err("a refused HEAD must fail the pull")
            .to_string();
        assert!(
            err.contains(&status.to_string()) && err.contains(says),
            "{err}"
        );
        assert!(!err.contains("unverified"), "{err}");
        assert_eq!(hub.heads_served(), 1, "a definitive status was retried");
    }
}

/// One failed HEAD is retried, and the file then lands VERIFIED: the lie below is only caught
/// if the retried HEAD's digest reached the sha256 gate.
#[test]
fn a_transient_head_failure_is_retried() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-flaky-head", 1, 20_000);
    hub.fail_heads(1);
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &files, 1).expect("one failed HEAD is retried");
    assert_eq!(
        fs::read(cache.snapshot().join(&files[0])).unwrap(),
        hub.body(&files[0])
    );

    let hub = TestHub::start();
    let files = hub.add_shards("m-flaky-lie", 1, 20_000);
    hub.lie_about_sha(&files[0], SHA_A);
    hub.fail_heads(1);
    let cache = TempRepo::new();
    let err = pull_one(&hub, &cache, &files, 1)
        .expect_err("the retried HEAD's digest must gate the body")
        .to_string();
    assert!(err.contains("sha256 mismatch"), "{err}");
}

/// A renamed repo answers its old resolve URL with a same-host `307` and no `X-Linked-Etag`.
/// That redirect is followed by the HEAD, so the file is still verified: the lie below is only
/// caught if the digest from the NEW path reached the sha256 gate. Unfollowed, the HEAD read
/// the 307 as "not LFS" and the body was committed unchecked.
#[test]
fn a_moved_repo_is_followed_and_still_verified() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-moved", 1, 20_000);
    hub.move_repo("old/repo", "/org/repo");
    hub.lie_about_sha(&files[0], SHA_A);
    let cache = TempRepo::new();
    let err = fetch_repo(&hub, &cache, "old/repo", &files, 1)
        .expect_err("a lying digest behind a redirect must still fail the pull")
        .to_string();
    assert!(err.contains("sha256 mismatch"), "{err}");
    assert!(!cache.snapshot().join(&files[0]).exists());

    // …and an honest file behind the same redirect lands, stored under its digest.
    let hub = TestHub::start();
    let files = hub.add_shards("m-moved-ok", 1, 20_000);
    hub.move_repo("old/repo", "/org/repo");
    let cache = TempRepo::new();
    fetch_repo(&hub, &cache, "old/repo", &files, 1).expect("a moved repo still pulls");
    assert_eq!(
        fs::read(cache.snapshot().join(&files[0])).unwrap(),
        hub.body(&files[0])
    );
    assert!(cache.blobs().join(hub.sha(&files[0])).exists());
}

/// A redirect to ANOTHER host with no digest is refused before any body is requested: no HF
/// file needs one, and following it would either drop the token or the sha256 gate.
#[test]
fn an_off_host_redirect_without_a_digest_is_refused() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-offsite", 1, 20_000);
    let elsewhere = hub.origin().replace("127.0.0.1", "localhost");
    hub.move_repo("old/repo", &format!("{elsewhere}/org/repo"));
    let cache = TempRepo::new();
    let err = fetch_repo(&hub, &cache, "old/repo", &files, 1)
        .expect_err("an off-host redirect without a digest must be refused")
        .to_string();
    assert!(err.contains("off-host"), "{err}");
    assert!(
        hub.served_bodies(&files[0]).is_empty(),
        "the body was fetched"
    );
}

/// The companions of `repo`, fetched from `hub` into `cache` (not through `fetch_all`: the
/// companion is the file this is about).
fn pull_companion(hub: &TestHub, cache: &TempRepo, repo: &str) {
    let (origin, repo_dir) = (hub.origin(), cache.repo_dir());
    let target = Target {
        origin: &origin,
        repo_dir: &repo_dir,
        repo,
        commit: "c1",
    };
    fetch_companions(
        &target,
        &["generation_config.json".to_string()],
        &progress::group(),
    );
}

/// A file with no digest is not fetched from another host, even though the companion fallback
/// goes on without one after the HEAD refuses: the GET enforces the rule the HEAD does. Both
/// ways the HEAD gives no answer are covered — refusing the off-host redirect, and failing
/// transiently with the redirect still ahead of the GET.
#[test]
fn a_digestless_companion_is_not_fetched_off_host() {
    let name = "generation_config.json";
    for transient_head in [false, true] {
        let hub = TestHub::start();
        hub.add_plain_file(name, br#"{"temperature":0.6}"#.to_vec());
        // `localhost` is a different origin from the hub's `127.0.0.1`, and reaches the same
        // hub, so the unfixed client downloads the body from it.
        let elsewhere = hub.origin().replace("127.0.0.1", "localhost");
        hub.move_repo("old/repo", &format!("{elsewhere}/org/repo"));
        if transient_head {
            hub.fail_heads(1);
        }
        let cache = TempRepo::new();
        pull_companion(&hub, &cache, "old/repo");
        assert!(
            hub.served_bodies(name).is_empty(),
            "the body was fetched off-host (transient HEAD: {transient_head})"
        );
        assert!(!cache.snapshot().join(name).exists());
    }
}

/// A chain that leaves the host and comes back (A to B to A) is refused at its first off-host
/// hop, so nothing is fetched through it, whatever its last hop points at.
#[test]
fn a_digestless_companion_is_not_fetched_through_an_off_host_bounce() {
    let name = "generation_config.json";
    let hub = TestHub::start();
    hub.add_plain_file(name, br#"{"temperature":0.6}"#.to_vec());
    let elsewhere = hub.origin().replace("127.0.0.1", "localhost");
    hub.move_repo("old/repo", &format!("{elsewhere}/mid/repo"));
    hub.move_repo("mid/repo", &format!("{}/org/repo", hub.origin()));
    let cache = TempRepo::new();
    pull_companion(&hub, &cache, "old/repo");
    assert!(hub.served_bodies(name).is_empty(), "the body was fetched");
    assert!(!cache.snapshot().join(name).exists());
}

/// The same-host rule is about WHERE the body comes from, not about redirects: a digestless
/// companion behind a same-host redirect (a renamed repo) is still cached.
#[test]
fn a_digestless_companion_follows_a_same_host_redirect() {
    let name = "generation_config.json";
    let hub = TestHub::start();
    hub.add_plain_file(name, br#"{"temperature":0.6}"#.to_vec());
    hub.move_repo("old/repo", "/org/repo");
    let cache = TempRepo::new();
    pull_companion(&hub, &cache, "old/repo");
    assert_eq!(
        fs::read(cache.snapshot().join(name)).unwrap(),
        hub.body(name)
    );
}

/// A companion WITH a digest is verified, so it still follows Hugging Face's redirect to its
/// CDN, which is another host.
#[test]
fn an_lfs_companion_still_follows_its_cdn_redirect() {
    let name = "generation_config.json";
    let hub = TestHub::start();
    hub.add_file(name, br#"{"temperature":0.6}"#.to_vec());
    hub.lfs_via_cdn(&hub.origin().replace("127.0.0.1", "localhost"));
    let cache = TempRepo::new();
    pull_companion(&hub, &cache, "org/repo");
    assert_eq!(
        fs::read(cache.snapshot().join(name)).unwrap(),
        hub.body(name)
    );
    assert!(cache.blobs().join(hub.sha(name)).exists());
    assert!(
        hub.served_bodies(name).iter().all(|s| s.range.is_none()),
        "one stream, from the CDN path"
    );
}

/// An LFS companion whose first HEAD fails transiently retries before giving up its digest, so
/// it still obtains its sha256 and follows the CDN's off-host 302 instead of being refused.
#[test]
fn an_lfs_companion_retries_a_transient_head_failure() {
    let name = "generation_config.json";
    let hub = TestHub::start();
    hub.add_file(name, br#"{"temperature":0.6}"#.to_vec());
    hub.lfs_via_cdn(&hub.origin().replace("127.0.0.1", "localhost"));
    hub.fail_heads(1);
    let cache = TempRepo::new();
    pull_companion(&hub, &cache, "org/repo");
    assert_eq!(
        hub.heads_served(),
        2,
        "first HEAD failed 503, second succeeded"
    );
    assert_eq!(
        fs::read(cache.snapshot().join(name)).unwrap(),
        hub.body(name)
    );
    assert!(cache.blobs().join(hub.sha(name)).exists());
}

/// The ranged path enforces the same-host rule already at its range probe: a digestless object
/// behind an off-host redirect fails at the probe with the cause, without building a plan or
/// issuing any chunk request.
#[test]
fn a_digestless_ranged_download_is_not_fetched_off_host() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-plain-wide", 1, big());
    let name = &files[0];
    hub.add_plain_file(name, hub.body(name));
    let elsewhere = hub.origin().replace("127.0.0.1", "localhost");
    hub.move_repo("old/repo", &format!("{elsewhere}/org/repo"));
    let cache = TempRepo::new();
    let budget = ConnBudget::new(4);
    let err = crate::download::download_to_blob(
        &resolve_url(&hub.origin(), "old/repo", name),
        &cache.blobs(),
        name,
        None,
        None,
        budget.claim(),
        &progress::group(),
    )
    .expect_err("a digestless body must not come from another host")
    .to_string();
    assert!(
        err.contains("error following redirect") && err.contains("off-host"),
        "{err}"
    );
    assert!(!err.contains("partial kept for resume"), "retried: {err}");
    assert!(hub.served_bodies(name).is_empty(), "the body was fetched");
    assert_eq!(
        hub.heads_served(),
        1,
        "probe must refuse before following off-host"
    );
    assert!(
        !partial_of(&cache.blobs(), name).exists(),
        "no ranged partial should be created"
    );
}

/// A blob whose size disagrees with the hub's `X-Linked-Size` — what a crash between rename and
/// writeback leaves — is not trusted because of its name: it is downloaded again and the
/// snapshot ends up with the real bytes.
#[test]
fn a_short_blob_is_downloaded_again() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-short", 1, 20_000);
    let f = &files[0];
    let cache = TempRepo::new();
    fs::write(cache.blobs().join(hub.sha(f)), &hub.body(f)[..100]).unwrap();

    pull_one(&hub, &cache, &files, 1).unwrap();

    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    assert_eq!(hub.served_bodies(f).len(), 1, "the blob was not re-fetched");
}

/// Two processes linking the same snapshot entry at once (two auto-pulls of one model) both succeed
/// and leave a link to the blob — a remove-then-create step would fail the slower one on the entry
/// the faster one had just made.
#[test]
fn concurrent_links_of_one_file_all_succeed() {
    let cache = TempRepo::new();
    let (blobs, snap) = (cache.blobs(), cache.snapshot());
    let name = "UD-Q4_K_XL/m.gguf";
    fs::write(blobs.join(SHA_A), b"weights").unwrap();
    let failures: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    (0..50)
                        .filter_map(|_| link_into_snapshot(&snap, name, SHA_A).err())
                        .map(|e| e.to_string())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    assert!(
        failures.is_empty(),
        "{} failed: {:?}",
        failures.len(),
        &failures[..1]
    );
    assert_eq!(fs::read(snap.join(name)).unwrap(), b"weights");
    // No temporary names are left behind beside it.
    let leftovers: Vec<_> = fs::read_dir(snap.join("UD-Q4_K_XL"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(leftovers, vec![std::ffi::OsString::from("m.gguf")]);
}

/// Two processes with the same pid (two containers on one mounted cache) but their own tokens
/// never build under the same temp name, so neither can clear or rename the other's file; and
/// one process's names stay stable in its token and distinct in sequence.
#[test]
fn temp_names_are_per_process() {
    let dest = Path::new("snap/m.gguf");
    let (a, b) = (temp_name(dest, 1, 0xA, 0), temp_name(dest, 1, 0xB, 0));
    assert_ne!(a, b);
    assert_eq!(a.parent(), dest.parent());
    assert_ne!(temp_name(dest, 1, 0xA, 0), temp_name(dest, 1, 0xA, 1));
    assert_eq!(process_token(), process_token());
    let ours = fresh_temp_beside(dest).unwrap();
    let name = ours.file_name().unwrap().to_str().unwrap();
    assert!(
        name.contains(&format!("{:016x}", process_token())),
        "{name}"
    );
}

/// A temp left at the name a new link is about to use — a crashed process that held this pid —
/// is cleared, so the link is made instead of failing on `AlreadyExists`.
#[test]
fn a_stale_temp_is_cleared_before_reuse() {
    let cache = TempRepo::new();
    let (blobs, snap) = (cache.blobs(), cache.snapshot());
    fs::write(blobs.join(SHA_A), b"weights").unwrap();
    let temp = snap.join(".m.gguf.1234-0.tmp");
    fs::write(&temp, b"half of an old copy").unwrap();

    clear_stale_temp(&temp).unwrap();
    link_blob(blob_link_target("m.gguf", SHA_A), &temp).expect("the name is free again");
    assert_eq!(fs::read(&temp).unwrap(), b"weights");
    clear_stale_temp(&snap.join(".absent.tmp")).expect("nothing there is fine");
}

/// An entry pointing somewhere else (a stale link from another blob) is replaced, and one that
/// already names the blob is left exactly as it is.
#[test]
fn a_stale_link_is_replaced_and_a_right_one_kept() {
    let cache = TempRepo::new();
    let (blobs, snap) = (cache.blobs(), cache.snapshot());
    let sha_b = "b".repeat(64);
    fs::write(blobs.join(SHA_A), b"old").unwrap();
    fs::write(blobs.join(&sha_b), b"new").unwrap();
    link_into_snapshot(&snap, "m.gguf", SHA_A).unwrap();
    link_into_snapshot(&snap, "m.gguf", &sha_b).unwrap();
    assert_eq!(fs::read(snap.join("m.gguf")).unwrap(), b"new");
    assert!(names_blob(
        &snap.join("m.gguf"),
        &blob_link_target("m.gguf", &sha_b)
    ));
    assert!(!names_blob(
        &snap.join("m.gguf"),
        &blob_link_target("m.gguf", SHA_A)
    ));
}

/// `refs/main` is written only once the snapshot is complete: a pull that fails partway leaves
/// no ref advertising a commit whose files are missing, and a pull that succeeds leaves exactly
/// the commit.
#[test]
fn refs_main_is_written_only_after_the_snapshot() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-refs", 3, 20_000);
    hub.remove(&files[2]);
    let cache = TempRepo::new();
    let repo_dir = cache.0.path().join("models--org--repo");
    let refs = repo_dir.join("refs").join("main");
    populate_snapshot(
        &Target {
            origin: &hub.origin(),
            repo_dir: &repo_dir,
            repo: "org/repo",
            commit: "c1",
        },
        &files,
        &[],
        1,
        &progress::group(),
    )
    .expect_err("a missing shard must fail the pull");
    assert!(
        !refs.exists(),
        "refs/main names a commit whose snapshot is incomplete"
    );

    let hub = TestHub::start();
    let files = hub.add_shards("m-refs-ok", 2, 20_000);
    let primary = populate_snapshot(
        &Target {
            origin: &hub.origin(),
            repo_dir: &repo_dir,
            repo: "org/repo",
            commit: "c1",
        },
        &files,
        &[],
        1,
        &progress::group(),
    )
    .unwrap();
    assert_eq!(fs::read_to_string(&refs).unwrap(), "c1");
    assert_eq!(fs::read(primary).unwrap(), hub.body(&files[0]));
}

// -----------------------------------------------------------------------
// Ranged (intra-file) parallelism
// -----------------------------------------------------------------------

/// A file big enough to be split: ten cells of the test grid.
fn big() -> usize {
    10 * parts::chunk_bytes() as usize
}

/// The chunk requests the hub honoured for `f`, as `(start, end)`, IN THE ORDER THEY ARRIVED —
/// so a test can slice off "what the second run asked for".
///
/// Only honoured ranges count. The planning probe is a `HEAD` and never appears here.
fn chunk_spans(hub: &TestHub, f: &str) -> Vec<(u64, u64)> {
    hub.served_bodies(f)
        .into_iter()
        .filter(|s| s.honoured)
        .filter_map(|s| s.range)
        .map(|(a, b)| (a, b.expect("a chunk request is a closed range")))
        .collect()
}

/// The ranged partial and its sidecar for `f` inside `blobs`.
fn partial_of(blobs: &Path, f: &str) -> PathBuf {
    blobs.join(crate::blobs::ranged_partial_name(f))
}

/// The starts of the cells a partial has already got, per its own sidecar.
fn landed_starts(blobs: &Path, f: &str) -> Vec<u64> {
    let plan = parts::load(&partial_of(blobs, f)).expect("an interrupted run leaves a plan");
    (0..plan.chunks())
        .filter(|i| plan.is_done(*i))
        .map(|i| plan.range(i).0)
        .collect()
}

fn pull_one(hub: &TestHub, cache: &TempRepo, files: &[String], jobs: usize) -> Result<()> {
    fetch_repo(hub, cache, "org/repo", files, jobs)
}

/// The core claim: a file assembled from N ranges is byte-for-byte the file one stream would
/// have fetched, and is stored under the sha256 of exactly those bytes.
///
/// Both halves are downloaded from the same origin in the same test so the comparison is
/// between the two PATHS and not between a fixture and itself — and the request log is asserted
/// on too, because "identical to the single stream" is only interesting if the ranged side
/// really did use ranges.
#[test]
fn a_ranged_file_equals_the_single_stream_fetch() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-wide", 1, big());
    let f = &files[0];
    let (ranged, single) = (TempRepo::new(), TempRepo::new());

    pull_one(&hub, &ranged, &files, 8).unwrap();
    let spans = chunk_spans(&hub, f);
    assert_eq!(
        spans.len(),
        10,
        "the file should have been fetched in cells"
    );
    // The cells tile the file exactly: no gap, no overlap, no byte fetched twice.
    let mut sorted = spans.clone();
    sorted.sort();
    let mut want = 0u64;
    for (a, b) in &sorted {
        assert_eq!(*a, want, "cells must tile: {sorted:?}");
        want = b + 1;
    }
    assert_eq!(want, big() as u64, "cells must cover the file: {sorted:?}");

    pull_one(&hub, &single, &files, 1).unwrap();

    let a = fs::read(ranged.snapshot().join(f)).unwrap();
    let b = fs::read(single.snapshot().join(f)).unwrap();
    assert_eq!(a, b, "the ranged file differs from the single-stream file");
    assert_eq!(a, hub.body(f));
    assert!(ranged.blobs().join(hub.sha(f)).exists());
    assert!(single.blobs().join(hub.sha(f)).exists());
    // Nothing is left behind once the blob is committed.
    assert!(!partial_of(&ranged.blobs(), f).exists());
    assert!(parts::load(&partial_of(&ranged.blobs(), f)).is_none());
}

/// Killed mid-flight, the cells that LANDED stay landed: the next run fetches the rest and
/// nothing else, and the assembled file still verifies.
///
/// This is the case a sparse download cannot do without the sidecar — the temp file's length
/// says nothing about how much of it is real — and "it resumed" is asserted as "it did not
/// re-request what it already had", since a run that quietly started over would also produce a
/// correct file and prove nothing.
#[test]
fn a_ranged_download_resumes_the_cells_it_missed() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-cut", 1, big());
    let f = &files[0];
    let cache = TempRepo::new();

    // The probe plus three cells get through; everything after that is truncated.
    hub.cut_after(4);
    pull_one(&hub, &cache, &files, 4).expect_err("a cut body must fail the pull");
    let landed = landed_starts(&cache.blobs(), f);
    assert!(
        (1..10).contains(&landed.len()),
        "the interrupted run should have kept some but not all cells, got {landed:?}"
    );

    hub.heal();
    let before = chunk_spans(&hub, f).len();
    pull_one(&hub, &cache, &files, 4).unwrap();

    let second = chunk_spans(&hub, f).split_off(before);
    assert!(!second.is_empty(), "the second run fetched nothing");
    for start in &landed {
        assert!(
            !second.iter().any(|(a, _)| a == start),
            "cell at {start} was already on disk and was fetched again: {second:?}"
        );
    }
    assert_eq!(
        fs::read(cache.snapshot().join(f)).unwrap(),
        hub.body(f),
        "the resumed file is not the object"
    );
    assert!(cache.blobs().join(hub.sha(f)).exists());
}

/// One chunk's connection drops mid-body: that chunk is fetched again in place and the pull
/// finishes in the same run, rather than failing the file and waiting for the next `infr pull`.
#[test]
fn a_dropped_chunk_is_retried_in_the_same_run() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-retry", 1, big());
    let cache = TempRepo::new();

    hub.cut_one_after(3); // three bodies intact, one cut, then healthy
    pull_one(&hub, &cache, &files, 4).expect("a single dropped chunk must not fail the pull");
    assert_one_cell_refetched(&hub, &cache, &files[0]);
}

/// An edge answering `503` for one chunk is retried the same way.
#[test]
fn a_503_chunk_is_retried_in_the_same_run() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-503", 1, big());
    let cache = TempRepo::new();

    hub.unavailable_after(3); // three ranged GETs served, one 503, then healthy
    pull_one(&hub, &cache, &files, 4).expect("a single 503 must not fail the pull");
    assert_one_cell_refetched(&hub, &cache, &files[0]);
}

/// `f` was committed whole in ONE run with exactly one cell requested twice. Read off the
/// request log, since a run that failed and was re-run would produce the same bytes.
fn assert_one_cell_refetched(hub: &TestHub, cache: &TempRepo, f: &str) {
    let mut starts: Vec<u64> = chunk_spans(hub, f).iter().map(|(a, _)| *a).collect();
    let fetched = starts.len();
    starts.sort();
    starts.dedup();
    assert_eq!(starts.len(), 10, "every cell was requested");
    assert_eq!(
        fetched, 11,
        "exactly one cell was requested twice: {starts:?}"
    );
    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    assert!(!partial_of(&cache.blobs(), f).exists());
}

/// `hub.pull_jobs` may change between an interrupted run and the next one. The grid is fixed by
/// the OBJECT (size and chunk size, both recorded in the sidecar) rather than by the worker
/// count, so a different job count claims different cells of the same plan instead of
/// re-planning — which is the step that could otherwise write a cell at an offset the file was
/// never planned on.
#[test]
fn the_plan_survives_a_changed_job_count() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-jobs", 1, big());
    let f = &files[0];
    let cache = TempRepo::new();

    hub.cut_after(3);
    pull_one(&hub, &cache, &files, 2).expect_err("a cut body must fail the pull");
    let plan = parts::load(&partial_of(&cache.blobs(), f)).expect("a plan survives the kill");
    let landed = landed_starts(&cache.blobs(), f);
    assert!(!landed.is_empty(), "nothing landed, so nothing is resumed");

    hub.heal();
    pull_one(&hub, &cache, &files, 7).unwrap();

    let after = parts::load(&partial_of(&cache.blobs(), f));
    assert!(after.is_none(), "the sidecar outlived the download");
    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    assert!(cache.blobs().join(hub.sha(f)).exists());
    // The second run used the FIRST run's grid, not one sized for seven workers.
    assert_eq!(plan.chunk, parts::chunk_bytes());
    assert_eq!(plan.chunks(), 10);
}

/// The object is REPLACED between two runs, at the same length. Continuing the partial would splice
/// half of one upload onto half of another at exactly the right size, which reads as a broken quant
/// rather than a broken download.
///
/// The partial must be thrown away and every cell fetched again, and the blob must be the NEW
/// object. Asserting on the request log is what makes this test able to fail: a spliced result
/// would be caught by the sha256 gate as an error, but a resume that happened to re-fetch
/// everything anyway would pass a bytes-only assertion while leaving the bug in place.
#[test]
fn a_reupload_between_runs_restarts_rather_than_splicing() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-reup", 1, big());
    let f = &files[0];
    let cache = TempRepo::new();
    let old_sha = hub.sha(f);

    hub.cut_after(4);
    pull_one(&hub, &cache, &files, 4).expect_err("a cut body must fail the pull");
    let landed = landed_starts(&cache.blobs(), f);
    assert!(
        !landed.is_empty(),
        "nothing landed, so nothing could splice"
    );

    hub.heal();
    hub.reupload(f); // same size, new bytes, new ETag, new advertised sha256
    let before = chunk_spans(&hub, f).len();
    pull_one(&hub, &cache, &files, 4).unwrap();
    let second = chunk_spans(&hub, f).split_off(before);

    // Every cell of the new object was fetched — the stale ones were NOT kept.
    let mut starts: Vec<u64> = second.iter().map(|(a, _)| *a).collect();
    starts.sort();
    starts.dedup();
    assert_eq!(
        starts.len(),
        10,
        "a re-upload must re-fetch the whole object, got {starts:?}"
    );
    let got = fs::read(cache.snapshot().join(f)).unwrap();
    assert_eq!(got, hub.body(f), "the blob is not the new object");
    assert_ne!(hub.sha(f), old_sha, "the fixture did not actually change");
    assert!(cache.blobs().join(hub.sha(f)).exists());
    assert!(!cache.blobs().join(&old_sha).exists());
}

/// A file with no digest whose partial plan holds no validator has nothing identifying it, so
/// the partial is thrown away and every cell fetched again rather than resumed with bare
/// `Range`s. The request log is what shows it: a resume would fetch only the missing cells.
#[test]
fn a_digestless_ranged_partial_without_a_validator_is_restarted() {
    let hub = TestHub::start();
    let f = "plain-big.bin";
    hub.add_plain_file(f, (0..big()).map(|j| (j % 251) as u8).collect());
    let files = vec![f.to_string()];
    let cache = TempRepo::new();

    hub.cut_after(4);
    pull_one(&hub, &cache, &files, 4).expect_err("a cut body must fail the pull");
    let partial = partial_of(&cache.blobs(), f);
    let mut plan = parts::load(&partial).expect("an interrupted run leaves a plan");
    assert!(plan.oid.is_none() && plan.validator.is_some());
    assert!(!landed_starts(&cache.blobs(), f).is_empty());
    plan.validator = None;
    parts::save(&partial, &plan).unwrap();

    hub.heal();
    let before = chunk_spans(&hub, f).len();
    pull_one(&hub, &cache, &files, 4).unwrap();
    let mut starts: Vec<u64> = chunk_spans(&hub, f)
        .split_off(before)
        .iter()
        .map(|(a, _)| *a)
        .collect();
    starts.sort();
    starts.dedup();
    assert_eq!(starts.len(), 10, "the partial was resumed: {starts:?}");
    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
}

/// A fresh ranged-eligible object with neither a sha256 nor a strong validator must fall back
/// to a single stream (no `Range` requests at all), while an object with either a strong
/// validator or a sha256 still splits into ranged chunks.
#[test]
fn a_digestless_file_without_a_validator_downloads_as_a_single_stream() {
    // 1. Neither digest nor validator -> single stream, zero Range requests.
    let hub = TestHub::start();
    let f = "plain-novalidator.bin";
    hub.add_plain_file(f, (0..big()).map(|j| (j % 251) as u8).collect());
    hub.set_etag(f, "");
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &[f.to_string()], 4).unwrap();
    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    assert!(
        hub.ranges_served(f).is_empty(),
        "sent Range requests with no sha256 and no validator: {:?}",
        hub.served_bodies(f)
    );
    assert_eq!(hub.served_bodies(f).len(), 1);

    // 2. Digestless WITH a strong ETag -> ranged chunks.
    let hub_etag = TestHub::start();
    let f_etag = "plain-etag.bin";
    hub_etag.add_plain_file(f_etag, (0..big()).map(|j| (j % 241) as u8).collect());
    let cache_etag = TempRepo::new();
    pull_one(&hub_etag, &cache_etag, &[f_etag.to_string()], 4).unwrap();
    assert_eq!(
        fs::read(cache_etag.snapshot().join(f_etag)).unwrap(),
        hub_etag.body(f_etag)
    );
    assert!(
        hub_etag.ranges_served(f_etag).len() > 1,
        "strong ETag should still use ranged chunks: {:?}",
        hub_etag.served_bodies(f_etag)
    );

    // 3. No validator WITH an LFS sha256 -> ranged chunks (sha256 gate protects the commit).
    let hub_sha = TestHub::start();
    let f_sha = hub_sha.add_shards("m-sha-noetag", 1, big()).remove(0);
    hub_sha.set_etag(&f_sha, "");
    let cache_sha = TempRepo::new();
    pull_one(&hub_sha, &cache_sha, std::slice::from_ref(&f_sha), 4).unwrap();
    assert_eq!(
        fs::read(cache_sha.snapshot().join(&f_sha)).unwrap(),
        hub_sha.body(&f_sha)
    );
    assert!(
        hub_sha.ranges_served(&f_sha).len() > 1,
        "LFS sha256 should still use ranged chunks without an ETag: {:?}",
        hub_sha.served_bodies(&f_sha)
    );
}

/// The other way a plan stops describing its object: the file is re-uploaded at a DIFFERENT
/// length. The partial's bytes have to GO, not just its flags — a temp file left longer than
/// the object it is now supposed to hold assembles to the wrong size even when every cell of
/// the new plan lands.
#[test]
fn a_resized_object_discards_the_partial() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-resize", 1, big());
    let f = &files[0];
    let cache = TempRepo::new();

    hub.cut_after(4);
    pull_one(&hub, &cache, &files, 4).expect_err("a cut body must fail the pull");
    assert!(!landed_starts(&cache.blobs(), f).is_empty());

    hub.heal();
    hub.reupload_resized(f, big() / 2); // half the size, all new bytes
    pull_one(&hub, &cache, &files, 4).unwrap();

    let got = fs::read(cache.snapshot().join(f)).unwrap();
    assert_eq!(got.len(), big() / 2, "the old partial's length survived");
    assert_eq!(got, hub.body(f));
    assert!(cache.blobs().join(hub.sha(f)).exists());
}

/// The sha256 gate still fires on the ranged path, and takes the sidecar with it: a partial
/// whose bytes are known bad must not be resumable, or the next run "continues" corruption.
#[test]
fn a_ranged_sha_mismatch_is_refused_and_unlinked() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-wrong", 1, big());
    let f = &files[0];
    hub.lie_about_sha(f, SHA_A);
    let cache = TempRepo::new();

    let err = pull_one(&hub, &cache, &files, 6)
        .expect_err("a sha256 mismatch must fail the pull")
        .to_string();
    assert!(err.contains("sha256 mismatch"), "{err}");

    let blobs = cache.blobs();
    assert!(!blobs.join(SHA_A).exists(), "a mismatched blob was stored");
    assert!(!blobs.join(hub.sha(f)).exists());
    assert!(!cache.snapshot().join(f).exists(), "a bad file was linked");
    assert!(!partial_of(&blobs, f).exists(), "bad bytes kept for resume");
    assert!(parts::load(&partial_of(&blobs, f)).is_none());
}

/// A server that does not do ranges gets a single stream, and the file still lands. The
/// fallback is what keeps this feature from being a hard dependency on an origin behaviour
/// nothing guarantees.
#[test]
fn a_server_that_refuses_ranges_falls_back_to_one_stream() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-noranges", 1, big());
    let f = &files[0];
    hub.refuse_ranges();
    let cache = TempRepo::new();

    pull_one(&hub, &cache, &files, 8).unwrap();

    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    assert!(cache.blobs().join(hub.sha(f)).exists());
    assert!(chunk_spans(&hub, f).is_empty(), "ranges were used anyway");
    assert_eq!(
        hub.peak_concurrent_bodies(),
        1,
        "a range-refusing server must not be hammered with connections"
    );
    assert!(!partial_of(&cache.blobs(), f).exists());
}

/// A server that ADVERTISES ranges and then serves the whole object anyway is caught mid-flight
/// and the download falls back to one stream.
///
/// The `206`-per-chunk requirement is what catches it: a `200` carries the object from byte 0,
/// and writing that at a chunk's offset is a spliced file of exactly the right length. So the
/// bytes are refused, the holed partial is thrown away rather than left for a resume that could
/// not use it, and the file is fetched again in one piece.
#[test]
fn a_server_that_lies_about_ranges_falls_back_mid_flight() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-liar", 1, big());
    let f = &files[0];
    hub.lie_about_ranges();
    let cache = TempRepo::new();

    pull_one(&hub, &cache, &files, 4).unwrap();

    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    assert!(cache.blobs().join(hub.sha(f)).exists());
    assert!(
        chunk_spans(&hub, f).is_empty(),
        "a 200 was treated as a chunk"
    );
    assert!(
        !partial_of(&cache.blobs(), f).exists(),
        "a holed partial was left behind for a resume that cannot use it"
    );
}

/// The TOTAL bound holds across both axes at once. Three files of ten cells each with a bound
/// of four may never put a fifth body in flight — not `4 files × 4 ranges`, and not one
/// connection per cell.
///
/// An implementation that bounded the two axes separately would peak at 16 here, and one that
/// split without a budget at 30, so the ceiling is what this asserts; the floor is asserted too,
/// or "never exceeded four" would also be true of a sequential download. The bodies are held at
/// the gate so the floor is reached rather than sampled: three files' first bodies need not
/// overlap inside the test server's body delay on a loaded runner.
#[test]
fn the_bound_covers_files_and_ranges_together() {
    use crate::testhttp::GATE_DEADLINE;
    let hub = TestHub::start();
    let files = hub.add_shards("m-bound", 3, big());
    let cache = TempRepo::new();
    let names: Vec<&str> = files.iter().map(String::as_str).collect();
    for f in &files {
        hub.hold(f);
    }

    let (three, pulled) = std::thread::scope(|s| {
        let pull = s.spawn(|| pull_one(&hub, &cache, &files, 4));
        let three = hub.wait_parked_total(&names, 3, GATE_DEADLINE);
        // Every gate opens before anything is asserted: a failure with a body still parked
        // would leave the pull, and with it the scope's join, waiting.
        for f in &files {
            hub.open(f);
        }
        (three, pull.join().unwrap())
    });
    pulled.unwrap();
    assert_no_cell_asked_twice(&hub, &files);
    assert!(three, "three bodies never parked together");

    let peak = hub.peak_concurrent_bodies();
    assert!(peak <= 4, "peak {peak} bodies in flight, bound was 4");
    assert!(peak >= 3, "peak {peak}: the fan-out did not happen");
    for f in &files {
        assert_eq!(
            fs::read(cache.snapshot().join(f)).unwrap(),
            hub.body(f),
            "{f}"
        );
    }
}

/// ONE file spends the WHOLE allowance on itself, since a single-file model has no shards to spread
/// over connections.
#[test]
fn one_big_file_uses_the_whole_budget() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-alone", 1, big());
    let cache = TempRepo::new();

    pull_one(&hub, &cache, &files, 4).unwrap();

    let peak = hub.peak_concurrent_bodies();
    assert_eq!(peak, 4, "one file should have used all four connections");
    assert_eq!(
        fs::read(cache.snapshot().join(&files[0])).unwrap(),
        hub.body(&files[0])
    );
}

/// A ranged download prepares its partial for out-of-order writes. Only Windows has anything
/// to observe (the sparse attribute, which the committed blob keeps); `infr-plat`'s own test
/// covers what the preparation does to allocation on every OS.
#[cfg(windows)]
#[test]
fn a_ranged_partial_is_sparse_on_windows() {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_SPARSE_FILE: u32 = 0x200;

    let hub = TestHub::start();
    let files = hub.add_shards("m-sparse", 1, big());
    let cache = TempRepo::new();

    pull_one(&hub, &cache, &files, 4).unwrap();

    let blob = cache.blobs().join(hub.sha(&files[0]));
    let attrs = fs::metadata(&blob).unwrap().file_attributes();
    assert_ne!(
        attrs & FILE_ATTRIBUTE_SPARSE_FILE,
        0,
        "the ranged partial was never marked sparse (attributes {attrs:#x})"
    );
}

/// Fail if any cell of `files` was asked of the hub twice, a cell being named by where its range
/// starts. A retry (a body the client gave up on, say) leaves the old body counted beside the
/// new one, so a test of fan-out or hand-over must not pass over it: it would pass on stale
/// bodies, or blame the bound.
fn assert_no_cell_asked_twice(hub: &TestHub, files: &[String]) {
    for f in files {
        let mut seen = std::collections::HashSet::new();
        for served in hub.served_bodies(f) {
            assert!(
                seen.insert(served.range.map(|(start, _)| start)),
                "{f}: the cell at {:?} was asked twice",
                served.range
            );
        }
    }
}

/// Release the parked bodies of the held `files` until `want` of them are parked at once, and
/// say whether that happened. It gives up when the files' downloads stand still for
/// [`GATE_DEADLINE`](crate::testhttp::GATE_DEADLINE): a download that keeps asking for bodies
/// is advancing, however slowly the runner carries it.
///
/// A download grows only at a chunk boundary, and a parked worker is not at one: each release
/// lets the workers reach their next boundary with whatever permits have come free since, and
/// park again. One round is not always enough — a file worker drops its permit only after its
/// file is linked and logged, so released workers can reach their boundary first — hence the
/// rounds, each spending one cell per released worker. A file has finitely many cells, so the
/// rounds end even while every one of them progresses; the price is that a hand-over which
/// never happens fails only once the cells run out, after about `REGRANT_AFTER` per round for
/// as many rounds as the file has cells divided by the workers each round releases, not at a
/// fixed time.
fn regrant(hub: &TestHub, files: &[&str], want: usize) -> bool {
    use crate::testhttp::GATE_DEADLINE;
    /// How long to wait for `want`, once the released workers are back, before releasing
    /// them again.
    const REGRANT_AFTER: Duration = Duration::from_secs(2);
    let mut progress = Progress::new(hub, files);
    loop {
        let released: usize = files.iter().map(|f| hub.release(f)).sum::<usize>().max(1);
        // Every released worker back first: releasing again while one of them is still between
        // chunks would split it from the rest, and they might never line up. A worker that
        // returns has finished a chunk, which is the progress this waits on.
        if !hub.wait_parked_total(files, released, GATE_DEADLINE) {
            return false;
        }
        if hub.wait_parked_total_for(files, want, REGRANT_AFTER) {
            return true;
        }
        if progress.stalled(hub, GATE_DEADLINE) {
            return false;
        }
    }
}

/// How long the bodies asked of some files have stood still, for a wait that fails on no
/// progress instead of on the wall clock.
struct Progress {
    files: Vec<String>,
    asked: usize,
    since: Instant,
}

impl Progress {
    fn new(hub: &TestHub, files: &[&str]) -> Self {
        Self {
            files: files.iter().map(|f| f.to_string()).collect(),
            asked: hub.bodies_asked(files),
            since: Instant::now(),
        }
    }

    /// Whether no body was asked of the files for `limit`, counted from the last one.
    fn stalled(&mut self, hub: &TestHub, limit: Duration) -> bool {
        let files: Vec<&str> = self.files.iter().map(String::as_str).collect();
        let asked = hub.bodies_asked(&files);
        if asked != self.asked {
            self.asked = asked;
            self.since = Instant::now();
        }
        self.since.elapsed() >= limit
    }
}

/// Wait for `file` to be linked into `cache`'s snapshot, and say whether it was, failing once
/// `file`'s download has asked the hub for nothing for `stall`. Not a bound on the wall clock:
/// a file of many chunks, each fsynced, can take longer than any fixed time on a starved
/// runner, and what the callers claim is that it was never stuck. Each wait gets its own
/// `stall`, so a test that strings several together cannot have a later one inherit what an
/// earlier one left.
fn wait_linked(hub: &TestHub, cache: &TempRepo, file: &str, stall: Duration) -> bool {
    let link = cache.snapshot().join(file);
    let mut progress = Progress::new(hub, &[file]);
    while !link.exists() && !progress.stalled(hub, stall) {
        std::thread::sleep(Duration::from_millis(1));
    }
    link.exists()
}

/// A file that finishes hands its connection to the one still going.
///
/// This is a pull of FEWER files than connections, where a file already split into ranges is
/// still going when another finishes: a download that fixed its fan-out when it started would
/// crawl on what it started with while the rest of the allowance sat idle. Here the small file
/// takes a worker and the big one starts with only ONE spare connection — the assertion is that
/// the big file's OWN peak reaches the whole bound anyway, which it can only do by picking up
/// the permit the small file gave back.
///
/// Each step waits on the hub's gate rather than on timing. Left to the clock, the large file's
/// workers can all exist on a starved runner and still never sit in the hub's counted window at the
/// same moment, so the peak reads short. One ordering is still the scheduler's: the small file's
/// worker drops its permit only after its link is renamed into place and logged, so the released
/// workers can reach their boundary first. They then park again on two connections, and the test
/// releases them again until the third shows up or the deadline passes.
#[test]
fn a_finished_file_hands_over_its_connection() {
    use crate::testhttp::GATE_DEADLINE;

    let hub = TestHub::start();
    let small = hub.add_shards("m-tail-small", 1, 1024)[0].clone();
    let large = hub.add_shards("m-tail-large", 1, big())[0].clone();
    let files = vec![small.clone(), large.clone()];
    let cache = TempRepo::new();
    hub.hold(&small);
    hub.hold(&large);

    // Every gate is opened before anything is asserted: an assertion failing while a body is
    // still parked would leave the pull, and with it the scope's join, waiting.
    let (started, linked, start_peak, grew, pulled) = std::thread::scope(|s| {
        let pull = s.spawn(|| pull_one(&hub, &cache, &files, 3));
        // The small file's body is parked, so its worker still holds its permit: the large one
        // has to have started on its two connections with no third to take.
        let started = hub.wait_parked(&large, 2, GATE_DEADLINE);
        hub.open(&small);
        // Linked is the last thing the small file's worker does before giving its permit back.
        let linked = wait_linked(&hub, &cache, &small, GATE_DEADLINE);
        // Every large-file chunk is still parked, so no worker of it has reached a boundary
        // yet and this is still the fan-out it STARTED with — read as late as possible, to
        // give a third starting worker every chance to have arrived.
        let start_peak = hub.peak_for(&large);
        // The parked chunks go; their workers reach a boundary with that permit free, and their
        // next chunks park beside the first chunk of the third worker it pays for.
        let grew = regrant(&hub, &[&large], 3);
        hub.open(&large);
        (started, linked, start_peak, grew, pull.join().unwrap())
    });
    pulled.unwrap();
    assert_no_cell_asked_twice(&hub, &files);
    assert!(started, "the large file never had two chunks in flight");
    assert!(linked, "the small file was never linked");
    assert_eq!(
        start_peak, 2,
        "the large file must start on exactly the one spare connection"
    );
    assert!(
        grew,
        "the large file's workers never had three chunks in flight"
    );

    // Two file workers, so the large file could only take ONE spare connection at its start.
    assert_eq!(
        hub.peak_for(&large),
        3,
        "the large file never grew past {} connections",
        hub.peak_for(&large)
    );
    assert!(hub.peak_concurrent_bodies() <= 3, "the bound was 3");
    assert_eq!(
        fs::read(cache.snapshot().join(&large)).unwrap(),
        hub.body(&large)
    );
    assert_eq!(
        fs::read(cache.snapshot().join(&small)).unwrap(),
        hub.body(&small)
    );
}

/// `hub.pull_jobs = 1` stays ONE connection and one request per file: no splitting, and not even
/// the planning probe — the setting for a metered link or a proxy that objects to parallelism
/// must not quietly cost an extra round trip.
#[test]
fn one_job_never_splits_a_file() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-metered", 1, big());
    let f = &files[0];
    let cache = TempRepo::new();

    pull_one(&hub, &cache, &files, 1).unwrap();

    assert_eq!(hub.peak_concurrent_bodies(), 1);
    assert_eq!(
        hub.served_bodies(f).len(),
        1,
        "one job means one request: {:?}",
        hub.served_bodies(f)
    );
    assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
}

/// Big enough that a download can lose several cells to release rounds and still have room to
/// put a cell on every connection of an eight-job budget at once.
fn bigger() -> usize {
    64 * parts::chunk_bytes() as usize
}

/// Every file of `files` in `cache` holds exactly the bytes the hub serves for it.
fn assert_all_landed(hub: &TestHub, cache: &TempRepo, files: &[String]) {
    for f in files {
        assert_eq!(
            fs::read(cache.snapshot().join(f)).unwrap(),
            hub.body(f),
            "{f} has the wrong bytes"
        );
        assert!(cache.blobs().join(hub.sha(f)).exists(), "{f} not addressed");
        assert!(
            !partial_of(&cache.blobs(), f).exists(),
            "{f} left a partial"
        );
    }
}

/// With more files than connections, the LAST file of the set ends up on every connection
/// (it has more unclaimed chunks than there are connections here).
///
/// It starts while every connection is busy on another file, so it starts on its worker's one
/// — as ONE request for the whole object, which is what keeps that case from paying a round
/// trip per chunk — and the files finishing around it hand theirs over. Before the fan-out
/// change such a file streamed, and a stream can never take a second connection.
#[test]
fn the_last_file_of_a_set_takes_the_whole_budget() {
    use crate::testhttp::GATE_DEADLINE;
    let hub = TestHub::start();
    let mut files = hub.add_shards("m-set-small", 3, 1024);
    let last = hub.add_shards("m-set-last", 1, bigger()).remove(0);
    files.push(last.clone());
    let smalls: Vec<&str> = files[..3].iter().map(String::as_str).collect();
    let cache = TempRepo::new();
    for f in &files {
        hub.hold(f);
    }
    // Released, the lone request would otherwise carry its worker through the grid faster than
    // a helper thread starts, leaving the helpers too few cells to be on every connection at
    // once. So the hub stops its reply again, a cell and a half in: the worker passes one
    // boundary inside the request, where it has to grow, and waits in the next cell while the
    // helpers start. The pause repeats every cell for as long as no helper has asked for one: a
    // permit that comes back late is picked up in a later round. The reply stays one, so that at
    // a later boundary it meets a cell a helper took.
    let cell = parts::chunk_bytes() as usize;
    hub.pause_inside(&last, cell * 3 / 2, cell);

    let (busy, started, start_peak, linked, grew, pulled) = std::thread::scope(|s| {
        let pull = s.spawn(|| pull_one(&hub, &cache, &files, 3));
        // Three workers, three small files: every connection busy.
        let busy = smalls.iter().all(|f| hub.wait_parked(f, 1, GATE_DEADLINE));
        // One small file goes; its worker picks up the last file with nothing spare.
        hub.open(smalls[0]);
        let started = hub.wait_parked(&last, 1, GATE_DEADLINE);
        let start_peak = hub.peak_for(&last);
        // The other two go, and their workers find the queue empty.
        hub.open(smalls[1]);
        hub.open(smalls[2]);
        let linked = smalls
            .iter()
            .all(|f| wait_linked(&hub, &cache, f, GATE_DEADLINE));
        let grew = regrant(&hub, &[&last], 3);
        hub.open(&last);
        (
            busy,
            started,
            start_peak,
            linked,
            grew,
            pull.join().unwrap(),
        )
    });
    pulled.unwrap();
    assert_no_cell_asked_twice(&hub, &files);
    assert!(busy, "the small files never all had a connection");
    assert!(started, "the last file never started");
    assert_eq!(
        start_peak, 1,
        "nothing was spare when the last file started"
    );
    assert!(linked, "the small files were never linked");
    assert!(grew, "the last file never had three chunks in flight");
    assert_eq!(hub.peak_for(&last), 3, "the last file's own peak");
    assert!(hub.peak_concurrent_bodies() <= 3, "the bound was 3");
    // Alone, its first request asked for the whole object rather than one chunk.
    let first = hub.served_bodies(&last)[0];
    assert_eq!(first.range, Some((0, Some(bigger() as u64 - 1))));
    assert!(first.honoured);
    assert_all_landed(&hub, &cache, &files);
}

/// Files that start together split the spare connections between them: three large files on
/// eight connections hold three, and the five spare go 2 + 2 + 1 rather than all to whichever
/// file got there first. When a file finishes, the connections it gives back go to the files
/// still running, until one file is left with all eight.
///
/// Which file gets the short share is the scheduler's choice, so the start is asserted as the
/// multiset of fan-outs, and the hand-over as connections held between the survivors.
#[test]
fn files_starting_together_share_the_spare_connections() {
    share_the_spare_connections(None);
}

/// The same claims when the first file is slow but steady: its chunks take, between them, longer
/// than [`GATE_DEADLINE`](crate::testhttp::GATE_DEADLINE) to land, as on a starved runner, and
/// it must still count as going. A wait bounded by the wall clock fails here; one bounded by
/// the download standing still does not.
#[test]
fn a_slow_first_file_still_hands_over_its_connections() {
    use crate::testhttp::GATE_DEADLINE;
    // One body at a time, so the file takes `bodies x SLOW_BODY` whatever its fan-out.
    const SLOW_BODY: Duration = Duration::from_millis(400);
    // How far past the deadline the whole file must run, so scheduling noise cannot bring it back
    // under a bound on the total time.
    const OVER_DEADLINE: Duration = Duration::from_secs(3);
    // A body takes at most this fraction of the deadline: the file is slow because it has many
    // bodies, not because any one of them is stuck.
    const SLOW_BODY_SHARE: u32 = 10;
    let bodies = (bigger() as u64 / parts::chunk_bytes()) as u32;
    assert!(SLOW_BODY * bodies > GATE_DEADLINE + OVER_DEADLINE);
    assert!(SLOW_BODY * SLOW_BODY_SHARE < GATE_DEADLINE);
    share_the_spare_connections(Some(SLOW_BODY));
}

/// The body of [`files_starting_together_share_the_spare_connections`], with `slow_first` the
/// extra time each body of the first file takes, if any.
fn share_the_spare_connections(slow_first: Option<Duration>) {
    use crate::testhttp::GATE_DEADLINE;

    let hub = TestHub::start();
    let files = hub.add_shards("m-share", 3, bigger());
    let names: Vec<&str> = files.iter().map(String::as_str).collect();
    let cache = TempRepo::new();
    if let Some(delay) = slow_first {
        hub.slow_down(names[0], delay);
    }
    for f in &names {
        hub.hold(f);
    }

    let (started, mut fan_outs, first_done, two_left, second_done, one_left, pulled) =
        std::thread::scope(|s| {
            let pull = s.spawn(|| pull_one(&hub, &cache, &files, 8));
            let started = hub.wait_parked_total(&names, 8, crate::testhttp::GATE_DEADLINE);
            // Nothing can reach a chunk boundary while parked: this is the split they started
            // on.
            let fan_outs: Vec<usize> = names.iter().map(|f| hub.parked(f)).collect();
            // The first file goes; the other two take its connections at their boundaries. Its
            // link is the last thing its worker does before giving them back.
            hub.open(names[0]);
            let first_done = wait_linked(&hub, &cache, names[0], GATE_DEADLINE);
            let two_left = first_done && regrant(&hub, &names[1..], 8);
            hub.open(names[1]);
            let second_done = wait_linked(&hub, &cache, names[1], GATE_DEADLINE);
            let one_left = second_done && regrant(&hub, &names[2..], 8);
            hub.open(names[2]);
            (
                started,
                fan_outs,
                first_done,
                two_left,
                second_done,
                one_left,
                pull.join().unwrap(),
            )
        });
    pulled.unwrap();
    assert_no_cell_asked_twice(&hub, &files);
    assert!(started, "the three files never had eight chunks in flight");
    fan_outs.sort_unstable();
    assert_eq!(fan_outs, [2, 3, 3], "the spare five were not shared");
    assert!(first_done, "the first file never linked within the bound");
    assert!(
        second_done,
        "the second file never linked within its own bound"
    );
    assert!(
        two_left,
        "the two survivors never took the finished file's connections"
    );
    assert!(one_left, "the last file never took every connection");
    assert_eq!(hub.peak_for(names[2]), 8);
    assert!(hub.peak_concurrent_bodies() <= 8, "the bound was 8");
    assert_all_landed(&hub, &cache, &files);
}

/// `hub.pull_jobs` of 0 and 1 keep their promise with several files too, though a file with nothing
/// spare is otherwise fetched as ranges: one GET per file, unranged, and no HEAD beyond each file's
/// LFS one.
#[test]
fn one_job_is_one_request_per_file() {
    for jobs in [0, 1] {
        let hub = TestHub::start();
        let files = hub.add_shards("m-strict", 3, big());
        let cache = TempRepo::new();

        pull_one(&hub, &cache, &files, jobs).unwrap();

        assert_eq!(hub.peak_concurrent_bodies(), 1, "jobs = {jobs}");
        for f in &files {
            let served = hub.served_bodies(f);
            assert_eq!(served.len(), 1, "jobs = {jobs}, {f}: {served:?}");
            assert_eq!(served[0].range, None, "jobs = {jobs}, {f}");
        }
        assert_eq!(
            hub.heads_served(),
            files.len(),
            "jobs = {jobs}: a probe was sent"
        );
        assert_all_landed(&hub, &cache, &files);
    }
}

/// A server that does not do ranges still gets one stream per file when there are more files than
/// connections: each of them probes, is refused, and streams.
#[test]
fn a_range_refusing_server_streams_every_file() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-noranges-set", 4, big());
    hub.refuse_ranges();
    let cache = TempRepo::new();

    pull_one(&hub, &cache, &files, 2).unwrap();

    for f in &files {
        let served = hub.served_bodies(f);
        assert_eq!(served.len(), 1, "{f}: {served:?}");
        assert_eq!(served[0].range, None, "{f}");
    }
    let peak = hub.peak_concurrent_bodies();
    assert!(peak <= 2, "peak {peak}, the bound was 2");
    assert_all_landed(&hub, &cache, &files);
}

/// A stream partial stays a stream when nothing is spare, and is continued from where it
/// stopped rather than discarded for a ranged download.
#[test]
fn a_stream_partial_stays_a_stream() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-stream-resume", 3, big());
    let cache = TempRepo::new();
    let (blobs, partial) = (cache.blobs(), &files[1]);
    let head = 25_000;
    fs::create_dir_all(&blobs).unwrap();
    let stem = crate::blobs::partial_name(partial);
    fs::write(blobs.join(&stem), &hub.body(partial)[..head]).unwrap();
    fs::write(blobs.join(format!("{stem}.meta")), "\"v1\"").unwrap();

    pull_one(&hub, &cache, &files, 2).unwrap();

    let served = hub.served_bodies(partial);
    assert_eq!(served.len(), 1, "{served:?}");
    assert_eq!(served[0].range, Some((head as u64, None)));
    assert!(served[0].honoured, "the partial must be CONTINUED");
    assert!(hub.peak_concurrent_bodies() <= 2, "the bound was 2");
    assert_all_landed(&hub, &cache, &files);
}

/// A ranged partial resumed on one connection asks for each run of missing cells in ONE
/// request, never for a cell it already has, and assembles the object.
///
/// The partial is planted, not produced by a cut run, so the runs it leaves are known: cells
/// 0 and 3 landed, so the resume is exactly two requests, for 1..=2 and 4..=9.
#[test]
fn a_ranged_partial_resumes_missing_runs_on_one_connection() {
    let hub = TestHub::start();
    let files = hub.add_shards("m-ranged-resume", 1, big());
    let f = &files[0];
    let cache = TempRepo::new();
    let blobs = cache.blobs();
    fs::create_dir_all(&blobs).unwrap();
    let tmp = partial_of(&blobs, f);
    let chunk = parts::chunk_bytes();
    let mut plan = parts::Plan::fresh(big() as u64, chunk, Some(hub.sha(f)), Some("\"v1\"".into()));
    let body = hub.body(f);
    let mut partial = vec![0u8; body.len()];
    for cell in [0, 3] {
        let (start, len) = plan.range(cell);
        let span = start as usize..(start + len) as usize;
        partial[span.clone()].copy_from_slice(&body[span]);
        plan.mark_done(cell);
    }
    fs::write(&tmp, &partial).unwrap();
    parts::save(&tmp, &plan).unwrap();

    // One job: no other worker can be started, so what is asked for is the span rule alone.
    pull_one(&hub, &cache, &files, 1).unwrap();

    let last = big() as u64 - 1;
    assert_eq!(
        chunk_spans(&hub, f),
        vec![(chunk, 3 * chunk - 1), (4 * chunk, last)],
        "each run of missing cells should be one request"
    );
    assert_eq!(hub.peak_concurrent_bodies(), 1);
    assert_all_landed(&hub, &cache, &files);
}

/// A server may answer a range with less than was asked for. A file on one connection asks
/// for its whole remaining run, so a server that caps range length must cost only extra
/// requests — the whole chunks that arrived are kept and the rest asked for again — never a
/// restart, and never a byte of a chunk that was cut short. On several connections each
/// request is one chunk and fits under the cap. A cap below one chunk can make no progress as
/// ranges at all, and falls back to one stream per file.
#[test]
fn a_server_that_caps_range_length_still_assembles_the_file() {
    let chunk = parts::chunk_bytes() as usize;
    // Lone workers: two files on two connections, nothing spare.
    let hub = TestHub::start();
    let files = hub.add_shards("m-capped-alone", 2, big());
    let cap = chunk * 5 / 2;
    hub.cap_ranges(cap);
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &files, 2).unwrap();
    assert_all_landed(&hub, &cache, &files);
    let asked: Vec<_> = files.iter().flat_map(|f| chunk_spans(&hub, f)).collect();
    assert!(
        asked.iter().any(|(a, b)| (b - a + 1) as usize > cap),
        "no request asked for more than the cap, so nothing was capped: {asked:?}"
    );
    assert!(hub.peak_concurrent_bodies() <= 2, "the bound was 2");

    // Several workers on one file: one chunk per request.
    let hub = TestHub::start();
    let files = hub.add_shards("m-capped-wide", 1, big());
    hub.cap_ranges(cap);
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &files, 8).unwrap();
    assert_all_landed(&hub, &cache, &files);
    assert_eq!(
        chunk_spans(&hub, &files[0]).len(),
        10,
        "one request per chunk"
    );
    assert!(hub.peak_concurrent_bodies() <= 8, "the bound was 8");

    // Below one chunk: every file falls back to a stream.
    let hub = TestHub::start();
    let files = hub.add_shards("m-capped-tiny", 2, big());
    hub.cap_ranges(chunk / 2);
    let cache = TempRepo::new();
    pull_one(&hub, &cache, &files, 2).unwrap();
    assert_all_landed(&hub, &cache, &files);
    for f in &files {
        let last = hub.served_bodies(f).last().copied().unwrap();
        assert_eq!(last.range, None, "{f} did not end as a stream");
    }
    // No peak assertion here: the client drops a too-short reply on reading its headers, while
    // the hub is still counting that body through `BODY_DELAY`, so the stream that replaces it
    // reads as a third body in flight although no permit was ever exceeded.
}

/// A bare `org/repo` ref always means `DEFAULT_QUANT` (`Q4_K_M`): when `Q8_0` is already cached
/// and the remote repo offers both `Q8_0` and `Q4_K_M`, a bare pull fetches `Q4_K_M` instead of
/// silently returning the cached `Q8_0`, and a subsequent bare pull hits the local cache with
/// zero HTTP requests.
#[test]
fn bare_ref_fetches_default_quant_even_when_another_quant_is_cached() {
    let hub = TestHub::start();
    let commit = "1111111111111111111111111111111111111111";
    hub.add_file("model-Q8_0.gguf", b"q8-weights-bytes".to_vec());
    hub.add_file("model-Q4_K_M.gguf", b"q4km-weights-bytes".to_vec());
    hub.model_info(
        "org/repo",
        commit,
        &["model-Q8_0.gguf", "model-Q4_K_M.gguf"],
    );

    let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let store = Store {
        hub: tmp.path().to_path_buf(),
    };
    let cfg = Config::default();

    // Pull Q8_0 explicitly first so it sits in the local cache.
    let q8 = pull_repo_from(&hub.origin(), &store, "org/repo", Some("Q8_0"), &cfg).unwrap();
    assert!(q8.ends_with("model-Q8_0.gguf"), "{q8:?}");
    assert_eq!(fs::read(&q8).unwrap(), b"q8-weights-bytes");
    assert_eq!(
        store.resolve_repo("org/repo", None),
        None,
        "cache must not fall back to Q8_0 for a bare ref"
    );

    // Now pull with no selector: must fetch Q4_K_M from the hub rather than returning Q8_0.
    let q4 = pull_repo_from(&hub.origin(), &store, "org/repo", None, &cfg).unwrap();
    assert!(q4.ends_with("model-Q4_K_M.gguf"), "{q4:?}");
    assert_eq!(fs::read(&q4).unwrap(), b"q4km-weights-bytes");
    assert_eq!(hub.served_bodies("model-Q4_K_M.gguf").len(), 1);

    // Once Q4_K_M is cached, another bare pull is a pure local cache hit.
    let reqs_before = hub.requests_served();
    let cached = pull_repo_from(&hub.origin(), &store, "org/repo", None, &cfg).unwrap();
    assert_eq!(cached, q4);
    assert_eq!(
        hub.requests_served(),
        reqs_before,
        "cached Q4_K_M must not hit the hub again"
    );
}

/// When a remote repo genuinely ships no `Q4_K_M` (e.g. a single-quant `Q8_0` repo), the
/// download fallback picks `Q8_0`; a second bare pull still checks the hub (because the cache
/// cannot know upstream has no `Q4_K_M`), but `populate_snapshot` reuses the cached blob with
/// zero GET requests.
#[test]
fn bare_ref_fallback_on_single_quant_repo_reuses_cached_blob() {
    let hub = TestHub::start();
    let commit = "2222222222222222222222222222222222222222";
    hub.add_file("model-Q8_0.gguf", b"only-q8-bytes".to_vec());
    hub.model_info("org/only-q8", commit, &["model-Q8_0.gguf"]);

    let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let store = Store {
        hub: tmp.path().to_path_buf(),
    };
    let cfg = Config::default();

    let first = pull_repo_from(&hub.origin(), &store, "org/only-q8", None, &cfg).unwrap();
    assert!(first.ends_with("model-Q8_0.gguf"), "{first:?}");
    assert_eq!(fs::read(&first).unwrap(), b"only-q8-bytes");
    assert_eq!(hub.served_bodies("model-Q8_0.gguf").len(), 1);

    let reqs_before = hub.requests_served();
    let second = pull_repo_from(&hub.origin(), &store, "org/only-q8", None, &cfg).unwrap();
    assert_eq!(second, first);
    assert!(
        hub.requests_served() > reqs_before,
        "bare pull with only a non-default quant cached must still check the hub"
    );
    assert_eq!(
        hub.served_bodies("model-Q8_0.gguf").len(),
        1,
        "cached fallback blob must be reused without re-downloading"
    );
}

/// When the Hub API is unreachable during `pull_latest`, a bare ref only succeeds offline if
/// `DEFAULT_QUANT` (or a safetensors directory) is cached — it never silently serves a
/// different cached quant.
#[test]
fn offline_pull_latest_bare_ref_does_not_fall_back_to_other_cached_quant() {
    let online = TestHub::start();
    let commit = "3333333333333333333333333333333333333333";
    online.add_file("model-Q8_0.gguf", b"q8-offline".to_vec());
    online.add_file("model-Q4_K_M.gguf", b"q4-offline".to_vec());
    online.model_info(
        "org/repo",
        commit,
        &["model-Q8_0.gguf", "model-Q4_K_M.gguf"],
    );

    // Empty hub with no registered model_info: API requests return HTTP 404 (offline failure).
    let offline = TestHub::start();
    let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
    let store = Store {
        hub: tmp.path().to_path_buf(),
    };
    let cfg = Config::default();

    // Cache only Q8_0 first.
    let q8 = pull_repo_from(&online.origin(), &store, "org/repo", Some("Q8_0"), &cfg).unwrap();
    // Offline bare ref must fail rather than serving Q8_0; explicit Q8_0 succeeds.
    assert!(pull_repo_latest_from(&offline.origin(), &store, "org/repo", None, &cfg).is_err());
    assert_eq!(
        pull_repo_latest_from(&offline.origin(), &store, "org/repo", Some("Q8_0"), &cfg).unwrap(),
        q8
    );

    // Once Q4_K_M is cached, the offline bare ref succeeds and returns Q4_K_M.
    let q4 = pull_repo_from(&online.origin(), &store, "org/repo", None, &cfg).unwrap();
    assert_eq!(
        pull_repo_latest_from(&offline.origin(), &store, "org/repo", None, &cfg).unwrap(),
        q4
    );
}

/// Pulling more shards than `pull_jobs` clears each finished bar immediately instead of letting
/// `indicatif` hold completed bars below an active bar, keeping the rendered block bounded by
/// `pull_jobs` lines.
#[test]
fn finished_shard_bars_clear_so_block_stays_bounded_by_pull_jobs() {
    use crate::testhttp::GATE_DEADLINE;
    use indicatif::{MultiProgress, ProgressDrawTarget, TermLike};
    use std::sync::{Arc, Mutex};

    #[derive(Debug, Default)]
    struct ScreenState {
        rows: Vec<String>,
        cursor: usize,
        max_visible: usize,
        last_visible: usize,
        drawn: String,
    }

    #[derive(Debug, Clone, Default)]
    struct ScreenTerm(Arc<Mutex<ScreenState>>);

    impl ScreenTerm {
        fn ensure_row(s: &mut ScreenState) {
            if s.rows.len() <= s.cursor {
                s.rows.resize(s.cursor + 1, String::new());
            }
        }
    }

    impl TermLike for ScreenTerm {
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
            let mut s = self.0.lock().unwrap();
            s.drawn.push_str(line);
            s.drawn.push('\n');
            Self::ensure_row(&mut s);
            let row = s.cursor;
            s.rows[row].push_str(line);
            s.cursor += 1;
            Self::ensure_row(&mut s);
            Ok(())
        }
        fn write_str(&self, text: &str) -> std::io::Result<()> {
            let mut s = self.0.lock().unwrap();
            s.drawn.push_str(text);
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

    let hub = TestHub::start();
    // 6 ranged shards (> pull_jobs = 2), holding shard 0 above shards 1..4 so those finish while
    // shard 0 is still active at the top of the MultiProgress.
    let size = (2 * parts::chunk_bytes()) as usize;
    let files = hub.add_shards("m-bounded", 6, size);
    let cache = TempRepo::new();
    hub.hold(&files[0]);

    let term = ScreenTerm::default();
    let mp = MultiProgress::with_draw_target(ProgressDrawTarget::term_like(Box::new(term.clone())));

    let origin = hub.origin();
    let repo_dir = cache.repo_dir();
    let target = Target {
        origin: &origin,
        repo_dir: &repo_dir,
        repo: "org/repo",
        commit: "c1",
    };

    let (parked, finished_others, res) = std::thread::scope(|s| {
        let pull = s.spawn(|| fetch_all(&target, &files, 2, &mp));
        let parked = hub.wait_parked(&files[0], 1, GATE_DEADLINE);
        // Worker 2 drains shards 1..4 while worker 1 stays parked on shard 0.
        let finished_others = (1..=4).all(|i| wait_linked(&hub, &cache, &files[i], GATE_DEADLINE));
        hub.open(&files[0]);
        (parked, finished_others, pull.join().unwrap())
    });

    res.unwrap();
    assert!(parked, "shard 0 never parked at its gate");
    assert!(
        finished_others,
        "shards 1..=4 did not finish while shard 0 was held"
    );
    for f in &files {
        assert_eq!(fs::read(cache.snapshot().join(f)).unwrap(), hub.body(f));
    }

    let state = term.0.lock().unwrap();
    for f in &files {
        let short = progress::compact_label(f, 32);
        assert!(
            state.drawn.contains(&short),
            "expected bar for {short} to draw: {:?}",
            state.drawn
        );
    }
    assert!(
        state.max_visible <= 2,
        "MultiProgress outgrew pull_jobs=2: max_visible={}, last_visible={}",
        state.max_visible,
        state.last_visible
    );
    assert_eq!(
        state.last_visible, 0,
        "finished MultiProgress still left {} visible line(s)",
        state.last_visible
    );
}
