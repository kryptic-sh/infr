//! The cache's own parts on files alone: the encoding, the envelope's refusals, concurrent
//! writers and every cleanup rule. What needs a model (a key that misses on each input, a hit at
//! another path, the canary, verify) is in `tests/support/oracle.rs`.

use super::cleanup::{is_hex, remove_generation_if_bare_with};
use super::weights_key::{hash_file, side_file_lines};
use super::*;
use crate::seam::Routing;
use infr_core::kernel_cache::FORMAT_VERSION;
use infr_gguf::Gguf;
use std::sync::Arc;

const FP: &str = "fingerprint-a";
const HOUR: Duration = Duration::from_secs(3600);
const DAY: Duration = Duration::from_secs(24 * 3600);

/// A private directory for one test, removed at its end.
fn tmp_root(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("infr-refcache-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn open(root: &Path, fp: &str) -> RefCache {
    RefCache::open_with(root, fp, Mode::On, Limits::DEFAULT, |_| {}).expect("open")
}

/// A small run with a routing, so every field of the encoding is exercised.
fn run(seed: u32) -> ForcedLogits {
    ForcedLogits {
        positions: vec![0, 1, 2],
        logits: (0..6).map(|i| (i + seed) as f32 * 0.5 - 1.0).collect(),
        vocab: 2,
        prefill_rows: 2,
        denoise_rows: 0,
        seq: vec![seed, 3, 4, 5],
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        device_integrated: None,
        device_id: None,
        routing: Some(Routing {
            layers: vec![1, 3],
            n_used: 1,
            n_expert: 4,
            ids: (0..8).map(|i| (i + seed) % 4).collect(),
            scores: vec![0.25; 32],
        }),
        chunk_starts: vec![0, 1],
        precision: None,
        shape: crate::seam::GraphShape {
            combined_gu: seed.is_multiple_of(2),
            gated_rmsnorm: !seed.is_multiple_of(2),
            canvas_in_graph: !seed.is_multiple_of(2),
            sparse_sc: seed.is_multiple_of(3),
            sc_softmax_linear: seed.is_multiple_of(5),
            embed_transpose: seed.is_multiple_of(7),
            ubatch: (!seed.is_multiple_of(3)).then_some(512 + seed as usize),
        },
    }
}

fn set_age(path: &Path, now: SystemTime, age: Duration) {
    File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(now - age)
        .unwrap();
}

/// Every file under `root`, relative, sorted.
fn tree(root: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if std::fs::symlink_metadata(&p).unwrap().is_dir() {
                walk(root, &p, out);
            } else {
                out.push(
                    p.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                );
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

/// A token list takes the same short line in a key whatever its length, so a deep prompt's key
/// stays under the envelope's limit, and one id changed anywhere in it changes the line.
#[test]
fn a_token_list_keys_by_length_and_digest() {
    let deep: Vec<u32> = (0..40_000).collect();
    let line = token_list(&deep);
    assert!(line.len() < 80, "{line}");
    assert!(line.starts_with("40000 "), "{line}");
    let mut other = deep.clone();
    other[23_456] += 1;
    assert_ne!(token_list(&other), line);
    assert_ne!(token_list(&deep[..39_999]), line);
}

/// A whole, well-sealed entry whose fields do not fit each other is refused by the decoder: the
/// gate slices the logits by the row counts and the sequence by the positions.
#[test]
fn a_run_whose_rows_do_not_fit_is_not_decoded() {
    let short_logits = {
        let mut r = run(1);
        r.logits.pop();
        r
    };
    let vocab_overflow = ForcedLogits {
        vocab: usize::MAX,
        ..run(1)
    };
    let prefill_past_rows = ForcedLogits {
        prefill_rows: 4,
        ..run(1)
    };
    let position_past_sequence = ForcedLogits {
        positions: vec![0, 1, 4],
        ..run(1)
    };
    let more_steps_than_tokens = ForcedLogits {
        prefill_rows: 0,
        seq: vec![7],
        positions: vec![0, 0, 0],
        ..run(1)
    };
    for (name, r) in [
        ("short logits", short_logits),
        ("vocab overflow", vocab_overflow),
        ("prefill past rows", prefill_past_rows),
        ("position past sequence", position_past_sequence),
        ("more steps than tokens", more_steps_than_tokens),
    ] {
        let got = decode(&encode(&r).unwrap());
        assert!(
            got.is_err_and(|e| e.to_string().contains("do not fit")),
            "{name} was decoded"
        );
    }
}

/// An entry the decoder refuses is a miss, not an error that ends the gate on every run: it is
/// logged, keeps its age for the size cap, and the recomputed run replaces it.
#[test]
fn an_entry_whose_rows_do_not_fit_is_a_miss() {
    let root = tmp_root("unfit-entry");
    let logs = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let sink = logs.clone();
    let c = RefCache::open_with(&root, FP, Mode::On, Limits::DEFAULT, move |line| {
        sink.lock().unwrap().push(line.to_string());
    })
    .expect("open");
    let mut unfit = run(1);
    unfit.logits.pop();
    c.write(b"unfit", &unfit).unwrap();
    let path = c.entry_path(b"unfit");
    let old = SystemTime::UNIX_EPOCH + Duration::from_secs(1);
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(old)
        .unwrap();

    assert!(c.read(b"unfit").unwrap().is_none());
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), old);
    {
        let lines = logs.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].contains("is malformed, treating as miss"),
            "{lines:?}"
        );
        assert!(lines[0].contains("do not fit"), "{lines:?}");
    }

    c.write(b"unfit", &run(1)).unwrap();
    assert!(c.read(b"unfit").unwrap().is_some());
}

#[test]
fn verify_fails_on_a_sealed_entry_that_does_not_decode() {
    let root = tmp_root("unfit-verify");
    let c = RefCache::open_with(&root, FP, Mode::Verify, Limits::DEFAULT, |_| {}).expect("open");
    let mut unfit = run(1);
    unfit.logits.pop();
    c.write(b"unfit", &unfit).unwrap();

    let e = format!("{:#}", c.read(b"unfit").expect_err("verify must fail"));
    let name = c.entry_path(b"unfit").display().to_string();
    assert!(e.contains(&name), "{e}");
    assert!(e.contains("do not fit"), "{e}");
}

#[test]
fn a_run_round_trips_through_its_encoding() {
    for r in [
        run(1),
        ForcedLogits {
            routing: None,
            ..run(2)
        },
        run(3),
    ] {
        let back = decode(&encode(&r).unwrap()).unwrap();
        assert!(same_bits(&r, &back).unwrap());
        assert_eq!(back.positions, r.positions);
        assert_eq!(back.seq, r.seq);
        assert_eq!(back.routing, r.routing);
        assert_eq!(back.chunk_starts, r.chunk_starts);
        assert_eq!(back.shape, r.shape);
    }
    let bytes = encode(&run(1)).unwrap();
    assert!(decode(&bytes[..bytes.len() - 1]).is_err(), "a short tail");
    let mut long = bytes.clone();
    long.push(0);
    assert!(decode(&long).is_err(), "a byte past the end");
    let mut gpu = run(1);
    gpu.kernels.push("native_gemv");
    assert!(encode(&gpu).is_err(), "a run that built kernels");
    // Each value is in the bytes: a logit one ulp away encodes differently.
    let mut ulp = run(1);
    ulp.logits[5] = f32::from_bits(ulp.logits[5].to_bits() + 1);
    assert!(!same_bits(&run(1), &ulp).unwrap());
}

/// An entry with one flipped payload byte is refused and deleted; one written under another key
/// is a miss and stays.
#[test]
fn a_flipped_byte_is_rejected_and_deleted() {
    let root = tmp_root("flip");
    let c = open(&root, FP);
    c.write(b"key", &run(1)).unwrap();
    assert!(c.read(b"key").unwrap().is_some());
    let path = c.entry_path(b"key");
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x10;
    std::fs::write(&path, &bytes).unwrap();
    assert!(
        c.read(b"key").unwrap().is_none(),
        "a damaged entry was served"
    );
    assert!(!path.exists(), "a damaged entry is deleted");
    // The same file under another key's name: well formed, the wrong key.
    c.write(b"key", &run(1)).unwrap();
    std::fs::copy(&path, c.entry_path(b"other")).unwrap();
    assert!(c.read(b"other").unwrap().is_none());
    assert!(
        c.entry_path(b"other").exists(),
        "a stale entry is not damaged"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Two writers of one key, racing, leave an entry that reads whole.
#[test]
fn two_writers_leave_a_readable_entry() {
    let root = tmp_root("writers");
    let c = open(&root, FP);
    let want = run(3);
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                for _ in 0..50 {
                    c.write(b"same", &want).unwrap();
                }
            });
        }
        s.spawn(|| {
            for _ in 0..50 {
                if let Some(got) = c.read(b"same").unwrap() {
                    assert!(same_bits(&got, &want).unwrap(), "a torn entry was read");
                }
            }
        });
    });
    let got = c.read(b"same").unwrap().expect("an entry");
    assert!(same_bits(&got, &want).unwrap());
    assert_eq!(c.entries().len(), 1, "{:?}", tree(&root));
    std::fs::remove_dir_all(&root).ok();
}

/// Rule 1: another generation unused past the age limit goes, files and directory; one used
/// recently stays, and so does the current one, however old its entries' stamps.
#[test]
fn cleanup_removes_an_old_generation_only() {
    let root = tmp_root("rule1");
    let now = SystemTime::now();
    let old = open(&root, "old");
    old.write(b"k", &run(1)).unwrap();
    let recent = open(&root, "recent");
    recent.write(b"k", &run(1)).unwrap();
    let current = open(&root, FP);
    current.write(b"k", &run(1)).unwrap();
    let stale = now - 4 * DAY;
    write_sealed(
        &old.generation.join(STAMP_NAME),
        &seal(STAMP_MAGIC, b"", &unix_secs(stale).to_le_bytes()).unwrap(),
    )
    .unwrap();
    for f in tree(&old.generation) {
        set_age(&old.generation.join(f), now, 4 * DAY);
    }
    for f in tree(&recent.generation) {
        set_age(&recent.generation.join(f), now, 2 * DAY);
    }
    let removed = cleanup(&root, FP, Limits::DEFAULT, now);
    assert_eq!(removed, 3, "{:?}", tree(&root));
    assert!(!old.generation.exists(), "{:?}", tree(&root));
    assert_eq!(recent.entries().len(), 1);
    assert_eq!(current.entries().len(), 1);
    std::fs::remove_dir_all(&root).ok();
}

/// Rule 2: an entry of the current generation unused past the age limit goes; a used one stays.
#[test]
fn cleanup_removes_an_unused_entry_of_the_current_generation() {
    let root = tmp_root("rule2");
    let now = SystemTime::now();
    let c = open(&root, FP);
    c.write(b"unused", &run(1)).unwrap();
    c.write(b"used", &run(2)).unwrap();
    set_age(&c.entry_path(b"unused"), now, 4 * DAY);
    set_age(&c.entry_path(b"used"), now, 2 * DAY);
    assert_eq!(cleanup(&root, FP, Limits::DEFAULT, now), 1);
    assert!(!c.entry_path(b"unused").exists());
    assert!(c.entry_path(b"used").exists());
    std::fs::remove_dir_all(&root).ok();
}

/// Rule 3: past the size cap the least recently used entries go, across generations, until the
/// rest fit; a hit makes an entry recently used.
#[test]
fn cleanup_evicts_the_least_recently_used_past_the_cap() {
    let root = tmp_root("rule3");
    let now = SystemTime::now();
    let other = open(&root, "other");
    other.write(b"a", &run(1)).unwrap();
    let c = open(&root, FP);
    c.write(b"b", &run(2)).unwrap();
    c.write(b"c", &run(3)).unwrap();
    set_age(&other.entry_path(b"a"), now, HOUR * 3);
    set_age(&c.entry_path(b"b"), now, HOUR * 4);
    set_age(&c.entry_path(b"c"), now, HOUR * 5);
    // A hit on `c` makes it the most recently used.
    assert!(c.read(b"c").unwrap().is_some());
    let one = std::fs::metadata(c.entry_path(b"b")).unwrap().len();
    let limits = Limits {
        size_cap: 2 * one,
        ..Limits::DEFAULT
    };
    // The hit's stamp is `SystemTime::now()`, past this test's `now`: evaluate a little later.
    let later = SystemTime::now() + HOUR * 2;
    assert_eq!(cleanup(&root, FP, limits, later), 1, "{:?}", tree(&root));
    assert!(!c.entry_path(b"b").exists(), "the least recently used goes");
    assert!(other.entry_path(b"a").exists() && c.entry_path(b"c").exists());
    std::fs::remove_dir_all(&root).ok();
}

/// Rule 4: a file of the cache's name and family in an older magic or envelope version goes.
#[test]
fn cleanup_removes_an_older_layout() {
    let root = tmp_root("rule4");
    let now = SystemTime::now();
    let c = open(&root, FP);
    c.write(b"new", &run(1)).unwrap();
    let old_magic = c.entry_path(b"old-magic");
    write_sealed(&old_magic, &seal(*b"INFRTRE0", b"old-magic", b"x").unwrap()).unwrap();
    let old_envelope = c.entry_path(b"old-envelope");
    let mut bytes = seal(ENTRY_MAGIC, b"old-envelope", b"x").unwrap();
    bytes[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    std::fs::write(&old_envelope, bytes).unwrap();
    for p in [&old_magic, &old_envelope, &c.entry_path(b"new")] {
        set_age(p, now, HOUR * 2);
    }
    assert_eq!(cleanup(&root, FP, Limits::DEFAULT, now), 2);
    assert!(!old_magic.exists() && !old_envelope.exists());
    assert!(c.entry_path(b"new").exists());
    std::fs::remove_dir_all(&root).ok();
}

/// Make `link` a symlink to the file `target`, or `None` where this system will not let the test
/// make one (Windows without the privilege).
fn symlink_file(target: &Path, link: &Path) -> Option<()> {
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(target, link);
    #[cfg(windows)]
    let made = std::os::windows::fs::symlink_file(target, link);
    #[cfg(not(any(unix, windows)))]
    let made: std::io::Result<()> = Err(std::io::ErrorKind::Unsupported.into());
    made.ok()
}

/// Nothing the cache cannot prove its own is deleted by any rule or by a clear: a file of
/// another name, one of the entries' name with a foreign header, a symlink named as an entry
/// (and the file it points at, outside the root), a generation named as the cache names them
/// with no marker of its own, and any file newer than the grace period.
#[test]
fn cleanup_and_clear_leave_what_they_cannot_prove_their_own() {
    let root = tmp_root("foreign");
    let outside = tmp_root("foreign-outside");
    let now = SystemTime::now();
    let old = open(&root, "old");
    old.write(b"k", &run(1)).unwrap();
    let foreign_name = old.generation.join("notes.txt");
    std::fs::write(&foreign_name, b"keep me").unwrap();
    let foreign_header = old.entry_path(b"foreign");
    std::fs::write(&foreign_header, [7u8; 64]).unwrap();
    let target = outside.join("victim.ref");
    std::fs::copy(old.entry_path(b"k"), &target).unwrap();
    // Old enough for every rule, so only the symlink check keeps it.
    set_age(&target, now, 10 * DAY);
    let link = old.entry_path(b"link");
    let linked = symlink_file(&target, &link);
    // Only Windows may refuse one (it takes a privilege there); then the symlink half is not
    // exercised on that machine. Everywhere else a refusal fails the test.
    assert!(
        linked.is_some() || cfg!(windows),
        "no symlink could be made"
    );
    let unmarked = root.join(format!("{GEN_PREFIX}{}", "0".repeat(GEN_HEX)));
    std::fs::create_dir_all(&unmarked).unwrap();
    std::fs::copy(
        old.entry_path(b"k"),
        unmarked.join(format!("{ENTRY_PREFIX}{}.ref", "1".repeat(ENTRY_HEX))),
    )
    .unwrap();
    let fresh = open(&root, "fresh");
    fresh.write(b"k", &run(1)).unwrap();
    for f in tree(&root) {
        let p = root.join(&f);
        if !f.starts_with(&generation_name("fresh"))
            && std::fs::symlink_metadata(&p).unwrap().is_file()
        {
            set_age(&p, now, 10 * DAY);
        }
    }
    write_sealed(
        &old.generation.join(STAMP_NAME),
        &seal(STAMP_MAGIC, b"", &unix_secs(now - 10 * DAY).to_le_bytes()).unwrap(),
    )
    .unwrap();
    set_age(&old.generation.join(STAMP_NAME), now, 10 * DAY);
    write_sealed(
        &fresh.generation.join(STAMP_NAME),
        &seal(STAMP_MAGIC, b"", &unix_secs(now - 10 * DAY).to_le_bytes()).unwrap(),
    )
    .unwrap();
    let limits = Limits {
        size_cap: 0,
        ..Limits::DEFAULT
    };
    cleanup(&root, FP, limits, now);
    let left = tree(&root);
    assert!(foreign_name.exists() && foreign_header.exists(), "{left:?}");
    assert!(
        old.generation.exists(),
        "a directory with a foreign file in it stays"
    );
    assert!(
        !old.entry_path(b"k").exists(),
        "the old generation's own entry goes: {left:?}"
    );
    if linked.is_some() {
        assert!(
            std::fs::symlink_metadata(&link).is_ok(),
            "the symlink was deleted"
        );
    }
    assert!(target.exists(), "the file outside the root was deleted");
    assert_eq!(
        tree(&unmarked).len(),
        1,
        "a generation without its marker was touched"
    );
    // The fresh generation's files are inside the grace period: even the cap of zero keeps them.
    assert_eq!(fresh.entries().len(), 1, "{left:?}");

    let removed = RefCache::clear(&root);
    assert!(removed > 0);
    let left = tree(&root);
    assert!(!fresh.generation.exists(), "clear left {left:?}");
    assert!(
        foreign_name.exists() && foreign_header.exists() && target.exists(),
        "{left:?}"
    );
    if linked.is_some() {
        assert!(
            std::fs::symlink_metadata(&link).is_ok(),
            "clear deleted the symlink"
        );
    }
    assert_eq!(tree(&unmarked).len(), 1);
    std::fs::remove_dir_all(&root).ok();
    std::fs::remove_dir_all(&outside).ok();
}

#[test]
fn an_empty_fingerprint_opens_nothing() {
    let root = tmp_root("nofp");
    assert!(RefCache::open_with(&root, "", Mode::On, Limits::DEFAULT, |_| {}).is_err());
    std::fs::remove_dir_all(&root).ok();
}

/// This build has a fingerprint, so the tests' own build can open the cache.
#[test]
fn this_build_has_a_fingerprint() {
    let fp = fingerprint().expect("build.rs wrote no fingerprint");
    assert!(is_hex(fp, 64), "{fp}");
}

/// The fingerprint walk `build.rs` runs covers the workspace manifest, lockfile, every reference
/// crate's manifest/build script, nested `src/` files, and directory symlinks without looping —
/// editing or adding any of them changes the digest.
#[test]
fn the_fingerprint_walk_covers_nested_sources_manifests_and_symlinks() {
    let hash_tree = |root: &Path, crates: &Path, list: &[&str]| -> Option<String> {
        let mut h = Sha256::new();
        super::fingerprint::hash_workspace_sources(&mut h, root, crates, list, |_| {})?;
        Some(hex(&h.finalize()))
    };

    // Real workspace tree: succeeds and hashes deterministically.
    let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let ws_root = crates_dir.parent().unwrap();
    let real_crates: Vec<&str> = env!("INFR_REFCACHE_CODE_CRATES").split(',').collect();
    let real_h1 = hash_tree(ws_root, crates_dir, &real_crates).expect("real workspace hashes");
    let real_h2 = hash_tree(ws_root, crates_dir, &real_crates).expect("stable");
    assert!(is_hex(&real_h1, 64), "{real_h1}");
    assert_eq!(real_h1, real_h2);

    // Synthetic workspace: verify every walked input changes the digest.
    let root = tmp_root("fp-walk");
    let crates = root.join("crates");
    let krate = crates.join("demo");
    let nested = krate.join("src").join("sub");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(root.join("Cargo.toml"), "[workspace]\n").unwrap();
    std::fs::write(root.join("Cargo.lock"), "version = 4\n").unwrap();
    std::fs::write(krate.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
    std::fs::write(krate.join("build.rs"), "fn main() {}\n").unwrap();
    std::fs::write(krate.join("src/lib.rs"), "pub fn a() {}\n").unwrap();
    std::fs::write(nested.join("deep.rs"), "pub fn b() {}\n").unwrap();

    let base = hash_tree(&root, &crates, &["demo"]).expect("base hash");
    assert!(is_hex(&base, 64), "{base}");

    for rel in [
        "Cargo.toml",
        "Cargo.lock",
        "crates/demo/Cargo.toml",
        "crates/demo/build.rs",
        "crates/demo/src/lib.rs",
        "crates/demo/src/sub/deep.rs",
    ] {
        let p = root.join(rel);
        let orig = std::fs::read(&p).unwrap();
        let mut edited = orig.clone();
        edited.extend_from_slice(b"// edit\n");
        std::fs::write(&p, edited).unwrap();
        let changed = hash_tree(&root, &crates, &["demo"]).expect("edited hash");
        std::fs::write(&p, orig).unwrap();
        assert_ne!(changed, base, "editing {rel} did not change the hash");
    }

    // Adding a file in a nested subdirectory changes the hash too.
    let extra = nested.join("added.rs");
    std::fs::write(&extra, "pub fn c() {}\n").unwrap();
    assert_ne!(
        hash_tree(&root, &crates, &["demo"]).expect("added hash"),
        base,
        "adding a nested file did not change the hash"
    );
    std::fs::remove_file(&extra).unwrap();

    // A symlink to a directory (even a cycle pointing back to `..`) terminates and hashes its
    // target text rather than looping.
    #[cfg(unix)]
    {
        let link = nested.join("loop_dir");
        std::os::unix::fs::symlink("..", &link).unwrap();
        let with_loop = hash_tree(&root, &crates, &["demo"]).expect("symlink loop terminates");
        assert_ne!(with_loop, base);
        std::fs::remove_file(&link).unwrap();
    }

    // Empty `src/` or missing `Cargo.toml` refuses to produce a fingerprint.
    std::fs::remove_dir_all(krate.join("src")).unwrap();
    std::fs::create_dir(krate.join("src")).unwrap();
    assert!(hash_tree(&root, &crates, &["demo"]).is_none());
    std::fs::write(krate.join("src/lib.rs"), "pub fn a() {}\n").unwrap();
    assert!(hash_tree(&root, &crates, &["demo"]).is_some());
    std::fs::remove_file(krate.join("Cargo.toml")).unwrap();
    assert!(hash_tree(&root, &crates, &["demo"]).is_none());

    std::fs::remove_dir_all(&root).ok();
}

/// Cargo treats any missing `cargo:rerun-if-changed=` path as dirty, so `hash_workspace_sources`
/// must never pass a nonexistent `<crate>/build.rs` to `on_path`. It watches each crate directory
/// instead (plus existing manifests/build scripts), and adding a `build.rs` later changes both the
/// digest and the watched-path list.
#[test]
fn the_fingerprint_walk_never_watches_a_missing_build_script() {
    let hash_and_watch = |root: &Path, crates: &Path, list: &[&str]| -> (String, Vec<PathBuf>) {
        let mut h = Sha256::new();
        let mut watched = Vec::new();
        super::fingerprint::hash_workspace_sources(&mut h, root, crates, list, |p| {
            watched.push(p.to_path_buf());
        })
        .expect("workspace sources hash");
        (hex(&h.finalize()), watched)
    };

    // Real workspace: every watched path passed to `cargo:rerun-if-changed=` exists on disk.
    let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let ws_root = crates_dir.parent().unwrap();
    let real_crates: Vec<&str> = env!("INFR_REFCACHE_CODE_CRATES").split(',').collect();
    let (_, real_watched) = hash_and_watch(ws_root, crates_dir, &real_crates);
    for p in &real_watched {
        assert!(
            p.exists(),
            "build.rs would emit a missing rerun-if-changed path: {}",
            p.display()
        );
    }

    // Synthetic workspace: one crate with build.rs, one without.
    let root = tmp_root("fp-watch");
    let crates = root.join("crates");
    let with_build = crates.join("with_build");
    let no_build = crates.join("no_build");
    std::fs::create_dir_all(with_build.join("src")).unwrap();
    std::fs::create_dir_all(no_build.join("src")).unwrap();
    std::fs::write(root.join("Cargo.toml"), "[workspace]\n").unwrap();
    std::fs::write(root.join("Cargo.lock"), "version = 4\n").unwrap();
    std::fs::write(
        with_build.join("Cargo.toml"),
        "[package]\nname = \"with_build\"\n",
    )
    .unwrap();
    std::fs::write(with_build.join("build.rs"), "fn main() {}\n").unwrap();
    std::fs::write(with_build.join("src/lib.rs"), "pub fn a() {}\n").unwrap();
    std::fs::write(
        no_build.join("Cargo.toml"),
        "[package]\nname = \"no_build\"\n",
    )
    .unwrap();
    std::fs::write(no_build.join("src/lib.rs"), "pub fn b() {}\n").unwrap();

    let (before, watched_before) = hash_and_watch(&root, &crates, &["with_build", "no_build"]);
    for p in &watched_before {
        assert!(p.exists(), "watched nonexistent path: {}", p.display());
    }
    assert!(!watched_before.contains(&no_build.join("build.rs")));
    assert!(watched_before.contains(&no_build));
    assert!(watched_before.contains(&no_build.join("Cargo.toml")));
    assert!(watched_before.contains(&with_build));
    assert!(watched_before.contains(&with_build.join("Cargo.toml")));
    assert!(watched_before.contains(&with_build.join("build.rs")));

    // Creating a build.rs in the watched crate directory changes the digest and adds it to watched.
    std::fs::write(no_build.join("build.rs"), "fn main() {}\n").unwrap();
    let (after, watched_after) = hash_and_watch(&root, &crates, &["with_build", "no_build"]);
    assert_ne!(after, before, "adding build.rs did not change the hash");
    assert!(watched_after.contains(&no_build.join("build.rs")));

    // Removing an existing build.rs changes the digest and drops it from watched.
    std::fs::remove_file(with_build.join("build.rs")).unwrap();
    let (after_rm, watched_after_rm) = hash_and_watch(&root, &crates, &["with_build", "no_build"]);
    assert_ne!(after_rm, after, "removing build.rs did not change the hash");
    assert!(!watched_after_rm.contains(&with_build.join("build.rs")));
    for p in &watched_after_rm {
        assert!(p.exists(), "watched nonexistent path: {}", p.display());
    }

    std::fs::remove_dir_all(&root).ok();
}

/// Non-`NotFound` I/O errors, malformed entries, and key mismatches in `RefCache::read` are
/// logged and safely treated as misses (while a plain `NotFound` miss logs nothing).
#[test]
fn read_logs_io_errors_malformed_entries_and_key_mismatches() {
    let root = tmp_root("read-logs");
    let logs = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let sink = logs.clone();
    let c = RefCache::open_with(&root, FP, Mode::On, Limits::DEFAULT, move |line| {
        sink.lock().unwrap().push(line.to_string());
    })
    .expect("open");

    // 1. Plain NotFound miss: silent.
    assert!(c.read(b"absent").unwrap().is_none());
    assert!(logs.lock().unwrap().is_empty());

    // 2. Non-NotFound read error (a directory at the entry path fails `fs::read` on every OS).
    std::fs::create_dir(c.entry_path(b"is-dir")).unwrap();
    assert!(c.read(b"is-dir").unwrap().is_none());
    {
        let mut lines = logs.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("could not be read"), "{lines:?}");
        lines.clear();
    }

    // 3. Malformed entry.
    std::fs::write(c.entry_path(b"malformed"), b"short").unwrap();
    assert!(c.read(b"malformed").unwrap().is_none());
    {
        let mut lines = logs.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("is malformed"), "{lines:?}");
        lines.clear();
    }

    // 4. Key mismatch (valid envelope stored under another key's file name).
    c.write(b"real-key", &run(1)).unwrap();
    std::fs::copy(c.entry_path(b"real-key"), c.entry_path(b"wrong-key")).unwrap();
    assert!(c.read(b"wrong-key").unwrap().is_none());
    {
        let mut lines = logs.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("had a key mismatch"), "{lines:?}");
        lines.clear();
    }

    std::fs::remove_dir_all(&root).ok();
}

/// If a concurrent writer lands a new entry between `remove_generation_if_bare` deleting the
/// marker and removing the directory, `remove_dir` fails and the marker is restored so the
/// generation remains owned and removable by later `cleanup`/`clear` passes.
#[test]
fn remove_generation_if_bare_restores_marker_on_concurrent_write() {
    let root = tmp_root("bare-race");
    let c = open(&root, "raced-gen");
    // Strip the stamp so only `gen.mark` remains, making the generation appear bare.
    std::fs::remove_file(c.generation.join(STAMP_NAME)).unwrap();
    let gens = generations(&root);
    assert_eq!(gens.len(), 1);

    let removed = remove_generation_if_bare_with(&gens[0], None, || {
        // Simulate a concurrent writer renaming an entry in after `gen.mark` was deleted.
        c.write(b"concurrent", &run(2)).unwrap();
    });
    assert_eq!(removed, 0);
    assert!(c.generation.exists(), "non-empty generation stays");
    assert!(c.entry_path(b"concurrent").exists(), "raced entry stays");
    assert!(
        c.generation.join(MARKER_NAME).exists(),
        "marker must be restored when remove_dir fails"
    );

    // Because the marker was restored, `RefCache::clear` still recognizes and removes it cleanly.
    assert!(RefCache::clear(&root) >= 2);
    assert!(
        !c.generation.exists(),
        "restored marker lets clear remove the generation: {:?}",
        tree(&root)
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Rule 2 deletes nothing within the grace period, even under an age limit shorter than it.
#[test]
fn rule_two_keeps_what_is_within_the_grace_period() {
    let root = tmp_root("rule2-grace");
    let now = SystemTime::now();
    let c = open(&root, FP);
    c.write(b"young", &run(1)).unwrap();
    set_age(&c.entry_path(b"young"), now, HOUR / 2);
    let limits = Limits {
        max_age: Duration::from_secs(60),
        ..Limits::DEFAULT
    };
    assert_eq!(cleanup(&root, FP, limits, now), 0);
    assert!(c.entry_path(b"young").exists());
    std::fs::remove_dir_all(&root).ok();
}

/// A temp file a writer left before its header was written is the cache's by its name alone:
/// removed once older than the grace period and the age limit, kept while younger.
#[test]
fn a_headerless_temp_file_goes_only_once_stale() {
    let root = tmp_root("headerless");
    let now = SystemTime::now();
    let c = open(&root, FP);
    let entry = c.entry_path(b"k");
    let stem = entry.file_stem().unwrap().to_string_lossy().into_owned();
    let old = c.generation.join(format!("{stem}.tmp.1.1"));
    let young = c.generation.join(format!("{stem}.tmp.1.2"));
    for p in [&old, &young] {
        std::fs::write(p, b"short").unwrap();
    }
    set_age(&old, now, 4 * DAY);
    set_age(&young, now, 2 * DAY);
    assert_eq!(
        cleanup(&root, FP, Limits::DEFAULT, now),
        1,
        "{:?}",
        tree(&root)
    );
    assert!(!old.exists() && young.exists());
    // In another generation unused for long, every file of its own goes, but a headerless temp
    // file younger than the age limit may still be a write in progress: it stays.
    let other = open(&root, "other");
    let pending = other.generation.join(format!("{stem}.tmp.2.1"));
    std::fs::write(&pending, b"short").unwrap();
    for f in tree(&other.generation) {
        set_age(&other.generation.join(f), now, 2 * DAY);
    }
    write_sealed(
        &other.generation.join(STAMP_NAME),
        &seal(STAMP_MAGIC, b"", &unix_secs(now - 4 * DAY).to_le_bytes()).unwrap(),
    )
    .unwrap();
    set_age(&other.generation.join(STAMP_NAME), now, 4 * DAY);
    cleanup(&root, FP, Limits::DEFAULT, now);
    assert!(pending.exists(), "{:?}", tree(&root));
    // A file of an entry's own name with no header of the cache's is not proven by its name.
    std::fs::write(&entry, b"short").unwrap();
    set_age(&entry, now, 10 * DAY);
    cleanup(&root, FP, Limits::DEFAULT, now);
    assert!(entry.exists());
    std::fs::remove_dir_all(&root).ok();
}

/// A generation directory whose marker names another fingerprint (two fingerprints whose hashes
/// share the directory's name) is refused, not shared.
#[test]
fn a_marker_of_another_fingerprint_is_refused() {
    let root = tmp_root("collision");
    let dir = root.join(generation_name(FP));
    std::fs::create_dir_all(&dir).unwrap();
    write_sealed(
        &dir.join(MARKER_NAME),
        &seal(MARKER_MAGIC, b"", b"another fingerprint").unwrap(),
    )
    .unwrap();
    let e = match RefCache::open_with(&root, FP, Mode::On, Limits::DEFAULT, |_| {}) {
        Ok(_) => panic!("a generation of another fingerprint was opened"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains(REFUSED), "{e}");
    std::fs::remove_dir_all(&root).ok();
}

/// The crates the fingerprint hashes (`build.rs`'s `REFERENCE_CRATES`) are every workspace crate
/// infr-llama's normal and build dependencies reach, except those [`NOT_RUN`] names: a new
/// workspace dependency fails here until someone says which it is.
#[test]
fn the_fingerprint_covers_every_crate_the_reference_can_run() {
    /// Workspace crates infr-llama depends on that are not hashed: the GPU backends, whose
    /// sessions run only through `ForcedOn::Vulkan` and the Metal session. The CPU reference
    /// must not take a decision from them: the dtype tables it reads are in `infr-core`
    /// (`infr_core::tensor`), and the two reads that remain are in
    /// `docs/backlog/cpu-backend-per-model-leftovers.md`.
    const NOT_RUN: &[&str] = &["infr-vulkan", "infr-metal"];
    let hashed: Vec<&str> = env!("INFR_REFCACHE_CODE_CRATES").split(',').collect();
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut reached = vec!["infr-llama".to_string()];
    let mut next = 0;
    while next < reached.len() {
        let manifest = crates.join(&reached[next]).join("Cargo.toml");
        next += 1;
        let text = std::fs::read_to_string(&manifest)
            .unwrap_or_else(|e| panic!("read {}: {e}", manifest.display()));
        for dep in workspace_deps(&text) {
            if !reached.contains(&dep) {
                reached.push(dep);
            }
        }
    }
    // The walk saw the crates the reference is known to run, so it is not vacuous.
    for known in ["infr-core", "infr-cpu", "infr-plat"] {
        assert!(reached.iter().any(|c| c == known), "{reached:?}");
    }
    let unclassified: Vec<&String> = reached
        .iter()
        .filter(|c| !hashed.contains(&c.as_str()) && !NOT_RUN.contains(&c.as_str()))
        .collect();
    assert!(
        unclassified.is_empty(),
        "infr-llama reaches {unclassified:?}: add each to REFERENCE_CRATES in build.rs, or to \
         NOT_RUN here with the reason the CPU reference does not run it"
    );
    let stale: Vec<&&str> = hashed
        .iter()
        .filter(|c| !reached.iter().any(|r| r == *c))
        .collect();
    assert!(
        stale.is_empty(),
        "REFERENCE_CRATES names {stale:?}, which infr-llama does not reach"
    );
}

/// The `infr-*` crates `text` (a manifest) declares in a normal or build dependency table, any
/// target's; dev dependencies are not the library's. Line-based, like the platform-seam test's
/// reading of the same manifests: `name.workspace = true` and `name = { ... }` are both edges.
fn workspace_deps(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_deps = false;
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') {
            in_deps = line.ends_with("dependencies]") && !line.ends_with("dev-dependencies]");
            continue;
        }
        if !in_deps || !line.starts_with("infr-") {
            continue;
        }
        let name: String = line
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        out.push(name);
    }
    out
}

/// The synthetic Hugging Face checkouts the integration tests share.
#[path = "../../../tests/support/hf_dir.rs"]
mod hf_dir;

/// Which files only exist under `cfg(test)`, as the source scanners in `infr-core` read it.
#[path = "../../../../infr-core/tests/scan_support/test_only.rs"]
mod test_only;

/// A Hugging Face model directory's key lines, as `Oracle::new` takes them for its cache key.
fn dir_key(dir: &Path) -> String {
    weights_lines(&Gguf::open(dir).expect("open the directory")).expect("key lines")
}

/// A directory model's reference-cache key covers the files beside its weights, each alone: the
/// same shards under another `config.json` (a rope or norm setting), tokenizer or EXL3
/// description are other logits from the same bytes, which a key over the shards alone served the
/// first one's cached reference for.
#[test]
fn a_directory_models_key_covers_its_config_and_tokenizer_files() {
    let dir = hf_dir::synthetic_qwen3_dir("refcache-key", serde_json::Value::Null);
    let base = dir_key(&dir);
    assert_eq!(dir_key(&dir), base, "the key is stable");
    assert!(base.contains("shard 0 "), "{base}");
    // The side files are the key's own lines, beside the shard's.
    assert!(base.ends_with(&side_file_lines(&dir).unwrap()), "{base}");
    for file in infr_gguf::hf_layout::IDENTITY_FILES {
        let path = dir.join(file);
        let before = std::fs::read(&path).ok();
        // A file the checkout has is edited by one byte; one it lacks is added, so that an
        // `absent` line turning into a present one is a change too.
        match &before {
            Some(bytes) => {
                let mut edited = bytes.clone();
                edited.push(b'\n');
                std::fs::write(&path, edited).unwrap();
            }
            None => std::fs::write(&path, b"{}").unwrap(),
        }
        // A file added whole may not load as what its name says, so its key is read off the
        // files; an edited one is still the file the loader reads, and goes through the loader.
        let changed = match before {
            Some(_) => dir_key(&dir),
            None => format!("{}{}", shard_line(&dir), side_file_lines(&dir).unwrap()),
        };
        match &before {
            Some(bytes) => std::fs::write(&path, bytes).unwrap(),
            None => std::fs::remove_file(&path).unwrap(),
        }
        assert_ne!(changed, base, "{file} changed and the key did not");
    }
    assert_eq!(dir_key(&dir), base, "every edit was put back");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The shard line of the directory's one weights file.
fn shard_line(dir: &Path) -> String {
    let file = File::open(dir.join("model.safetensors")).unwrap();
    let len = file.metadata().unwrap().len();
    format!("shard 0 {len} {}\n", hex(&hash_file(&file, len).unwrap()))
}

/// A GGUF's key is its shards' lines and nothing else, as it was before directory models had a
/// key of their own.
#[test]
fn a_ggufs_key_is_its_shard_lines_alone() {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
    let model = SyntheticModel {
        meta: vec![("general.architecture".into(), Meta::Str("llama".into()))],
        tensors: vec![TensorSpec::new(
            "token_embd.weight",
            vec![8, 4],
            Fill::Rand(1.0),
        )],
    };
    let file = TempGguf::write("refcache-gguf-key", &model);
    let g = Gguf::open(file.path()).expect("open the GGUF");
    assert!(g.hf_dir().is_none());
    let bytes = std::fs::read(file.path()).unwrap();
    let want = format!(
        "shard 0 {} {}\n",
        bytes.len(),
        hex(&hash_file(&File::open(file.path()).unwrap(), bytes.len() as u64).unwrap())
    );
    assert_eq!(weights_lines(&g).unwrap(), want);
}

/// A synthetic workspace holding the crates `EXCLUDED` names and one reference-computing source
/// beside each, with every excluded entry present as a file (or, for a directory, a file in it).
/// Returns its root, its `crates` directory and the crate names.
fn excluded_tree(tag: &str) -> (PathBuf, PathBuf, Vec<&'static str>) {
    let root = tmp_root(tag);
    let crates = root.join("crates");
    std::fs::write(root.join("Cargo.toml"), "[workspace]\n").unwrap();
    std::fs::write(root.join("Cargo.lock"), "version = 4\n").unwrap();
    let mut names = vec!["infr-cpu"];
    for (entry, _) in super::fingerprint::EXCLUDED {
        let krate = entry.split('/').next().unwrap();
        if !names.contains(&krate) {
            names.push(krate);
        }
    }
    for krate in &names {
        let src = crates.join(krate).join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(
            crates.join(krate).join("Cargo.toml"),
            format!("[package]\nname = \"{krate}\"\n"),
        )
        .unwrap();
        std::fs::write(src.join("lib.rs"), "pub fn a() {}\n").unwrap();
    }
    std::fs::write(
        crates.join("infr-cpu/src/emulation.rs"),
        "pub const K: u8 = 1;\n",
    )
    .unwrap();
    for (entry, _) in super::fingerprint::EXCLUDED {
        let path = crates.join(entry);
        if path.extension().is_some() {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, "pub const X: u8 = 1;\n").unwrap();
        } else {
            std::fs::create_dir_all(path.join("nested")).unwrap();
            std::fs::write(path.join("a.rs"), "pub const X: u8 = 1;\n").unwrap();
            std::fs::write(path.join("nested/b.rs"), "pub const X: u8 = 1;\n").unwrap();
        }
    }
    (root, crates, names)
}

/// The synthetic tree's fingerprint under the real [`EXCLUDED`](super::fingerprint::EXCLUDED).
fn excluded_tree_hash(root: &Path, crates: &Path, names: &[&str]) -> String {
    let mut h = Sha256::new();
    super::fingerprint::hash_workspace_sources(&mut h, root, crates, names, |_| {})
        .expect("synthetic workspace hashes");
    hex(&h.finalize())
}

/// Appends a line to `path` and returns what to write back to undo it.
fn touch(path: &Path) -> Vec<u8> {
    let orig = std::fs::read(path).unwrap();
    let mut edited = orig.clone();
    edited.extend_from_slice(b"// edit\n");
    std::fs::write(path, edited).unwrap();
    orig
}

/// Editing, adding or removing a file under an excluded path leaves the fingerprint as it was,
/// while a source beside it (a sibling that merely shares the name's prefix, a file of the same
/// crate, a reference-computing file of another crate) still changes it.
#[test]
fn an_excluded_source_leaves_the_fingerprint_and_a_reference_source_changes_it() {
    let (root, crates, names) = excluded_tree("fp-excluded");
    let base = excluded_tree_hash(&root, &crates, &names);

    for (entry, _) in super::fingerprint::EXCLUDED {
        let files: Vec<PathBuf> = if crates.join(entry).is_dir() {
            vec![
                crates.join(entry).join("a.rs"),
                crates.join(entry).join("nested/b.rs"),
            ]
        } else {
            vec![crates.join(entry)]
        };
        for p in files {
            let orig = touch(&p);
            assert_eq!(
                excluded_tree_hash(&root, &crates, &names),
                base,
                "editing {} changed the fingerprint",
                p.display()
            );
            std::fs::write(&p, orig).unwrap();
        }
        // A file added under an excluded directory is excluded too.
        if crates.join(entry).is_dir() {
            let added = crates.join(entry).join("new.rs");
            std::fs::write(&added, "pub const Y: u8 = 2;\n").unwrap();
            assert_eq!(excluded_tree_hash(&root, &crates, &names), base, "{entry}");
            std::fs::remove_file(&added).unwrap();
        }
        // A sibling whose name only starts like the entry is not excluded.
        let stem = entry.strip_suffix(".rs").unwrap_or(entry);
        let sibling = crates.join(format!("{stem}_other.rs"));
        std::fs::write(&sibling, "pub const Z: u8 = 3;\n").unwrap();
        assert_ne!(
            excluded_tree_hash(&root, &crates, &names),
            base,
            "{entry}'s name-prefix sibling was excluded"
        );
        std::fs::remove_file(&sibling).unwrap();
    }

    // The reference-computing sources do change it: another crate's emulation, and files of
    // the same crate outside every excluded path (including `table.rs`, which holds
    // `FIRST_ROWS` and `MIN_TOP1_SCORED`).
    let table_rs = crates.join("infr-llama/src/tolerance/table.rs");
    std::fs::create_dir_all(table_rs.parent().unwrap()).unwrap();
    std::fs::write(&table_rs, "pub const FIRST_ROWS: usize = 2;\n").unwrap();
    let base = excluded_tree_hash(&root, &crates, &names);
    for rel in [
        "infr-cpu/src/emulation.rs",
        "infr-llama/src/lib.rs",
        "infr-llama/src/tolerance/table.rs",
    ] {
        let p = crates.join(rel);
        let orig = touch(&p);
        assert_ne!(
            excluded_tree_hash(&root, &crates, &names),
            base,
            "editing {rel} did not change the fingerprint"
        );
        std::fs::write(&p, orig).unwrap();
    }
    assert_eq!(excluded_tree_hash(&root, &crates, &names), base);
    std::fs::remove_dir_all(&root).ok();
}

/// The split tolerance rows (`table/table_rows.rs`) and offset budgets (`offsets/budgets.rs`)
/// are excluded from the fingerprint (and exist in the real tree), while `table.rs` (which keeps
/// `FIRST_ROWS` and `MIN_TOP1_SCORED`) stays hashed.
#[test]
fn tolerance_rows_are_excluded_while_table_constants_stay_hashed() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let rows_rel = "infr-llama/src/tolerance/table/table_rows.rs";
    let budgets_rel = "infr-llama/src/tolerance/offsets/budgets.rs";
    let table_rel = "infr-llama/src/tolerance/table.rs";
    assert!(super::fingerprint::is_excluded(rows_rel));
    assert!(super::fingerprint::is_excluded(budgets_rel));
    assert!(!super::fingerprint::is_excluded(table_rel));
    assert!(crates.join(rows_rel).is_file(), "{rows_rel} missing");
    assert!(crates.join(budgets_rel).is_file(), "{budgets_rel} missing");
    assert!(crates.join(table_rel).is_file(), "{table_rel} missing");
    let table_src = std::fs::read_to_string(crates.join(table_rel)).unwrap();
    assert!(table_src.contains("pub const FIRST_ROWS:"));
    assert!(table_src.contains("pub const MIN_TOP1_SCORED:"));
}

/// Every hand-tuned tolerance row and bound file (`table_rows.rs`, `shadow/bounds.rs`,
/// `offsets/budgets.rs`, `known_defects/defects.rs`) is excluded from the fingerprint and
/// unreachable from the reference-computing modules, so editing any limit leaves the fingerprint
/// unchanged while editing a CPU reference, emulation, math, dequant, or graph source changes it.
#[test]
fn tolerance_row_and_bound_files_are_excluded_and_edits_keep_the_fingerprint() {
    let real_crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let limit_files = [
        "infr-llama/src/tolerance/table/table_rows.rs",
        "infr-llama/src/tolerance/shadow/bounds.rs",
        "infr-llama/src/tolerance/offsets/budgets.rs",
        "infr-llama/src/tolerance/known_defects/defects.rs",
    ];
    let reference_files = [
        "infr-llama/src/tolerance/oracle.rs",
        "infr-llama/src/tolerance/emulated_runs.rs",
        "infr-llama/src/tolerance/gate/reference.rs",
        "infr-cpu/src/emulation.rs",
        "infr-core/src/math.rs",
        "infr-core/src/graph/op.rs",
        "infr-gguf/src/dequant.rs",
    ];

    for rel in limit_files {
        assert!(
            super::fingerprint::is_excluded(rel),
            "{rel} must be excluded from the reference cache fingerprint"
        );
        assert!(real_crates.join(rel).is_file(), "{rel} missing");
    }
    for rel in reference_files {
        assert!(
            !super::fingerprint::is_excluded(rel),
            "{rel} must stay in the reference cache fingerprint"
        );
        assert!(real_crates.join(rel).is_file(), "{rel} missing");
    }

    // None of the reference-computing modules under `tolerance/` name any limit table or module.
    let limit_tokens: Vec<String> = [
        "TABLE",
        "DEEP_TABLE",
        "SHADOW_FLOORS",
        "SHADOW_KL_MULTIPLE",
        "BUDGETS",
        "KNOWN_DEFECTS",
        "table_rows",
        "bounds",
        "budgets",
        "defects",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    for rel in [
        "infr-llama/src/tolerance/oracle.rs",
        "infr-llama/src/tolerance/oracle/cleanup.rs",
        "infr-llama/src/tolerance/oracle/codec.rs",
        "infr-llama/src/tolerance/oracle/query.rs",
        "infr-llama/src/tolerance/oracle/weights_key.rs",
        "infr-llama/src/tolerance/emulated_runs.rs",
        "infr-llama/src/tolerance/gate/configs.rs",
        "infr-llama/src/tolerance/gate/reference.rs",
    ] {
        let src = std::fs::read_to_string(real_crates.join(rel)).unwrap();
        let hits = excluded_module_mentions(&src, &limit_tokens);
        assert!(
            hits.is_empty(),
            "{rel} references a tolerance limit symbol or module: {hits:?}"
        );
    }

    // Build a synthetic workspace holding the real contents of every limit file and reference
    // file above, then verify edits to limit files keep the hash while edits to reference files
    // change it.
    let root = tmp_root("fp-limits");
    let crates = root.join("crates");
    std::fs::write(root.join("Cargo.toml"), "[workspace]\n").unwrap();
    std::fs::write(root.join("Cargo.lock"), "version = 4\n").unwrap();
    let crate_names = ["infr-core", "infr-cpu", "infr-gguf", "infr-llama"];
    for krate in crate_names {
        let src = crates.join(krate).join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(
            crates.join(krate).join("Cargo.toml"),
            format!("[package]\nname = \"{krate}\"\n"),
        )
        .unwrap();
        std::fs::write(src.join("lib.rs"), "pub fn stub() {}\n").unwrap();
    }
    for rel in limit_files.into_iter().chain(reference_files) {
        let dst = crates.join(rel);
        std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
        std::fs::copy(real_crates.join(rel), dst).unwrap();
    }

    let base = excluded_tree_hash(&root, &crates, &crate_names);
    for rel in limit_files {
        let p = crates.join(rel);
        let orig = touch(&p);
        assert_eq!(
            excluded_tree_hash(&root, &crates, &crate_names),
            base,
            "editing limit file {rel} changed the fingerprint"
        );
        std::fs::write(&p, orig).unwrap();
    }
    for rel in reference_files {
        let p = crates.join(rel);
        let orig = touch(&p);
        assert_ne!(
            excluded_tree_hash(&root, &crates, &crate_names),
            base,
            "editing reference file {rel} did not change the fingerprint"
        );
        std::fs::write(&p, orig).unwrap();
    }
    assert_eq!(excluded_tree_hash(&root, &crates, &crate_names), base);
    std::fs::remove_dir_all(&root).ok();
}

/// A stale [`EXCLUDED`](super::fingerprint::EXCLUDED) entry (a file renamed or deleted) would
/// exclude nothing and read as covered: each entry exists in the real tree, lies under
/// `infr-llama`'s `tolerance` module (the only place a source is judged verdict-only), and states
/// its reason.
#[test]
fn every_excluded_path_exists_under_the_tolerance_module() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    assert!(!super::fingerprint::EXCLUDED.is_empty());
    for (entry, reason) in super::fingerprint::EXCLUDED {
        assert!(
            entry.starts_with("infr-llama/src/tolerance/")
                && !entry.ends_with('/')
                && !entry.contains("..")
                && !entry.contains('\\'),
            "{entry} is not a path under infr-llama/src/tolerance/"
        );
        let path = crates.join(entry);
        assert!(path.exists(), "{entry} is not in the tree");
        // A data file (an `include_str!` input) would pass every other test here unseen.
        assert!(
            path.is_dir() || entry.ends_with(".rs"),
            "{entry} is neither a directory nor a .rs file"
        );
        assert!(!reason.trim().is_empty(), "{entry} has no reason");
    }
}

/// The `.rs` files under `dir`, recursively.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// `line` up to its line comment: the first `//` outside a string or character literal. A raw
/// string, a string spanning lines and a block comment are not recognised.
fn before_line_comment(line: &str) -> &str {
    let b = line.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        match b[i] {
            b'\\' if in_str => i += 1,
            b'"' => in_str = !in_str,
            // A character literal (`'"'`, `'\"'`) is skipped whole; a lifetime is not one.
            b'\'' if !in_str => {
                let len = if b.get(i + 1) == Some(&b'\\') { 4 } else { 3 };
                if b.get(i + len - 1) == Some(&b'\'') {
                    i += len - 1;
                }
            }
            b'/' if !in_str && b.get(i + 1) == Some(&b'/') => return &line[..i],
            _ => {}
        }
        i += 1;
    }
    line
}

/// `text` as its lines of production code: line comments removed and every in-file test module
/// skipped. A test module is a `#[cfg(test)]` at column 0, any further column-0 attributes, then
/// a column-0 `mod name {` through the first column-0 `}` (or a `mod name;` line). Anything else
/// after a `#[cfg(test)]` (an import, a field, a method, an `extern crate`) is read like any other
/// line, and so is whatever follows a test module: nothing is cut off at the end of a file. A
/// test module not shaped so is read whole, which can only add lines to the guard, never hide
/// them. Block comments are not recognised.
fn production_lines(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i] == "#[cfg(test)]" {
            let mut j = i + 1;
            while lines.get(j).is_some_and(|l| l.starts_with("#[")) {
                j += 1;
            }
            let head = lines.get(j).copied().unwrap_or("");
            let is_mod = head.starts_with("mod ")
                || head.starts_with("pub mod ")
                || (head.starts_with("pub(") && head.contains(") mod "));
            if is_mod && head.ends_with(';') {
                i = j + 1;
                continue;
            }
            if is_mod
                && head.ends_with('{')
                && let Some(end) = lines[j + 1..].iter().position(|l| *l == "}")
            {
                i = j + 1 + end + 1;
                continue;
            }
        }
        let code = before_line_comment(lines[i]).trim();
        if !code.is_empty() {
            out.push(code.to_string());
        }
        i += 1;
    }
    out
}

/// Whether `line` holds `word` as a whole identifier (not as part of a longer one).
fn has_word(line: &str, word: &str) -> bool {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    line.match_indices(word).any(|(i, _)| {
        !line[..i].chars().next_back().is_some_and(ident)
            && !line[i + word.len()..].chars().next().is_some_and(ident)
    })
}

/// The production lines of `text` that hold an excluded module's name as a whole identifier,
/// anywhere on the line: a path, a grouped or multi-line import, a `mod`, a field or a variable.
fn excluded_module_mentions(text: &str, modules: &[String]) -> Vec<String> {
    production_lines(text)
        .into_iter()
        .filter(|l| modules.iter().any(|m| has_word(l, m)))
        .collect()
}

/// The type an `impl` header on `line` is for, as its last path segment without generics, or
/// `None` when the line is not an `impl` header: `impl<T> Foo<T> {` and `impl fmt::Display for
/// Foo {` are both `Foo`.
fn impl_target(line: &str) -> Option<String> {
    let line = line.trim();
    let rest = line.strip_prefix("unsafe ").unwrap_or(line).trim_start();
    let rest = rest.strip_prefix("impl")?;
    if !rest.starts_with(|c: char| c == '<' || c.is_whitespace()) {
        return None;
    }
    let mut rest = rest.trim_start();
    if rest.starts_with('<') {
        let mut depth = 0;
        let end = rest.find(|c| {
            match c {
                '<' => depth += 1,
                '>' => depth -= 1,
                _ => {}
            }
            depth == 0
        })?;
        rest = rest[end + 1..].trim_start();
    }
    let header = rest.split(['{', ';']).next().unwrap_or("");
    let header = header.split(" where ").next().unwrap_or("");
    let target = header.rsplit(" for ").next().unwrap_or(header).trim();
    let target = target
        .trim_start_matches(['&', ' '])
        .trim_start_matches("mut ");
    let path = target.split('<').next().unwrap_or("").trim();
    Some(path.rsplit("::").next().unwrap_or("").to_string())
}

/// The files `EXCLUDED` names in the real tree: each file entry, and every `.rs` under a
/// directory entry.
fn excluded_files() -> Vec<PathBuf> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut out = Vec::new();
    for (entry, _) in super::fingerprint::EXCLUDED {
        let path = crates.join(entry);
        if path.is_dir() {
            rust_files(&path, &mut out);
        } else {
            out.push(path);
        }
    }
    out
}

/// The type names declared (`struct`, `enum`, `union`, `type`, `trait`) in `lines`.
fn declared_types(lines: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for l in lines {
        let mut words = l
            .split_whitespace()
            .skip_while(|w| *w == "pub" || w.starts_with("pub("));
        if let (Some("struct" | "enum" | "union" | "type" | "trait"), Some(name)) =
            (words.next(), words.next())
        {
            out.push(
                name.split(['<', '{', '(', ';', ':', '='])
                    .next()
                    .unwrap()
                    .to_string(),
            );
        }
    }
    out
}

/// An excluded file can add behaviour to a type the reference path uses without being named
/// (`impl ForcedLogits { .. }` called from the oracle), which the by-name guard cannot see. So
/// every `impl` header in an excluded file, tests included, must be for a type those files
/// declare themselves. A trait or inherent impl on a foreign type is refused, even a harmless one:
/// the entry then moves back into the hash, or the impl moves out. It reads `impl` headers that
/// start a line and declarations with the keyword first on theirs; an `impl` inside a macro body
/// or on a header split before its target is not seen.
#[test]
fn an_excluded_file_adds_behaviour_only_to_types_it_declares() {
    let files = excluded_files();
    let lines: Vec<String> = files
        .iter()
        .flat_map(|f| {
            std::fs::read_to_string(f)
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect();
    let declared = declared_types(&lines);
    // The scan read the real files and found what it looks for.
    assert!(declared.iter().any(|t| t == "RunEnv"), "{declared:?}");
    let impls: Vec<String> = lines.iter().filter_map(|l| impl_target(l)).collect();
    assert!(impls.iter().any(|t| t == "OrderFloor"), "{impls:?}");
    let foreign: Vec<&String> = impls.iter().filter(|t| !declared.contains(t)).collect();
    assert!(
        foreign.is_empty(),
        "an excluded file has an impl for {foreign:?}, which it does not declare"
    );
    // The header reader itself.
    assert_eq!(impl_target("impl<T: A> Foo<T> {").as_deref(), Some("Foo"));
    assert_eq!(
        impl_target("    impl fmt::Display for &mut a::Foo<'_> {").as_deref(),
        Some("Foo")
    );
    assert_eq!(impl_target("impl Foo where T: A,").as_deref(), Some("Foo"));
    assert_eq!(impl_target("impl_trait!(Foo);"), None);
}

/// What the guard on the reference path can and cannot see: it reads every `.rs` file under
/// `infr-llama/src` that `EXCLUDED` does not name and that no `#[cfg(test)]` module declaration
/// names (`test_only`; nothing in another crate), and fails when a production line of one holds an
/// excluded module's name as a whole identifier, anywhere on the line outside a comment: a path, a
/// grouped or multi-line import, a `mod`, a field, a variable. The files that judge runs
/// (`tolerance.rs`, `table.rs`, `offsets/measure.rs` and those of `gate/`) pin every line that
/// does, verbatim. So a new use from the oracle, the seam, the graph or any other file goes red,
/// and so does a new line in a pinned file, until someone reads it and either moves the module back
/// into the hash or updates the pin. Within a file read, only line comments and in-file test
/// modules are skipped (`production_lines`); a `#[cfg(test)]` on a single item, and everything
/// after a test module, is read.
///
/// It cannot tell, inside a pinned file, a verdict use from a reference use of an item already
/// imported (`RunEnv`, `OrderFloor`); it cannot see a use through a glob import or a `pub use`
/// re-export that names an item and not the module, nor a child module that takes an item through
/// its parent's private `use`, nor a name a macro builds (by token pasting; the text of a macro
/// body is read like any other line); it does not recognise block comments, raw strings or strings
/// spanning lines; and it does not see another crate's use. Those stay a reviewer's read.
#[test]
fn nothing_on_the_reference_path_names_an_excluded_module() {
    /// The non-excluded files that name an excluded module, with the lines that do: all of them
    /// code that judges a finished run.
    const JUDGES: &[(&str, &[&str])] = &[
        (
            "tolerance/gate/evaluate.rs",
            &[
                "use crate::tolerance::known_defects::{Int8Phases, RunEnv};",
                "use crate::tolerance::order_floor::OrderFloor;",
                "use crate::tolerance::shadow::{ShadowRunOutcome, ShadowVerdict};",
                "pub shadow: Option<ShadowRunOutcome>,",
                "let (shadow, check_known) = evaluator.finish_shadow(&o.name, state);",
                "evaluator.bind_shadow(&o.name, state, &shadow, check_known);",
                "o.shadow = Some(shadow);",
                "\"{}, shadow: LEFT_OUT ({why})\\n\",",
                "\"{} prompt {} ({} tokens): not emulated, so no run has a shadow verdict for it: {why}\",",
                "let shadow = ShadowRunOutcome::finalize_for(",
                "if let Some(lines) = shadow.format_known_defect_lines(&format!(\"{} {name}\", self.cmp.key)) {",
                "for d in &shadow.known_defects.not_exercised {",
                "(shadow, check_known)",
                "shadow: &ShadowRunOutcome,",
                "if shadow.emulated_prompts == 0 {",
                "&& (!shadow.known_defects.unexpected_not_emulated.is_empty()",
                "|| shadow.known_defects.matched_known.is_empty())",
                "&shadow.known_defects.unexpected_bound_failures",
                "&shadow.bound_failures",
                "for f in &shadow.vacuity_failures {",
                "for s in &shadow.known_defects.stale_defects {",
                "shadow: None,",
            ],
        ),
        (
            "tolerance/gate/reference.rs",
            &[
                "use crate::tolerance::order_floor::OrderFloor;",
                "use crate::tolerance::shadow::{self, ShadowClass, ShadowVerdict};",
                ") => shadow::evaluate_prompt(report, scored, offset, routing.clone(), Some(floor)),",
            ],
        ),
        (
            "tolerance/gate/verdict.rs",
            &[
                ".filter_map(|r| r.shadow.as_ref())",
                ".flat_map(|s| s.known_defects.stale_defects.iter().map(|d| d.summary()))",
                ".filter_map(|r| r.shadow.as_ref())",
                ".flat_map(|s| s.known_defects.unexpected_failures.iter().cloned())",
            ],
        ),
        (
            "tolerance/offsets.rs",
            &[
                "mod budgets;",
                "pub use budgets::{BUDGETS, OffsetBudget, budget};",
            ],
        ),
        (
            "tolerance/offsets/measure.rs",
            &["use crate::tolerance::metrics::{RouteScore, RunScore};"],
        ),
        (
            "tolerance/table.rs",
            &[
                "use super::metrics::RunScore;",
                "mod table_rows;",
                "pub use table_rows::{DEEP_TABLE, TABLE};",
            ],
        ),
        (
            "tolerance.rs",
            &[
                "pub mod known_defects;",
                "pub mod metrics;",
                "pub mod order_floor;",
                "pub mod shadow;",
                "pub use metrics::{RouteFlip, RouteScore, RowError, RowScore, RunScore, TokenScore, score_row};",
            ],
        ),
    ];
    let llama = Path::new(env!("CARGO_MANIFEST_DIR"));
    let modules: Vec<String> = super::fingerprint::EXCLUDED
        .iter()
        .map(|(e, _)| {
            let last = e.rsplit('/').next().unwrap();
            last.strip_suffix(".rs").unwrap_or(last).to_string()
        })
        .collect();
    let mut files = Vec::new();
    rust_files(&llama.join("src"), &mut files);
    let test_only = test_only::test_only_files(&files);
    // The helper classified the tree: a moved-out test file and the oracle's own files are in it.
    for known in [
        "src/tolerance/shadow/shadow_tests.rs",
        "src/tolerance/oracle/tests.rs",
        "src/tolerance/oracle/fingerprint.rs",
    ] {
        assert!(
            test_only.contains(&llama.join(known)),
            "{known} is not test-only"
        );
    }
    let mut seen = 0;
    let mut mentioned = Vec::new();
    for file in files {
        let rel = file
            .strip_prefix(llama)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if super::fingerprint::is_excluded(&format!("infr-llama/{rel}")) {
            continue;
        }
        // The list itself (`fingerprint.rs`) and the tests that read it (`oracle/tests.rs`) name
        // the modules and are not on the reference path; nor is any file a `#[cfg(test)]` module
        // declaration names, those two among them.
        if test_only.contains(&file) {
            continue;
        }
        seen += 1;
        let lines = excluded_module_mentions(&std::fs::read_to_string(&file).unwrap(), &modules);
        let short = rel.strip_prefix("src/").unwrap();
        match JUDGES.iter().find(|(f, _)| *f == short) {
            Some((_, expected)) => {
                // As sorted lists, so reordering a pinned block is not a new use, while a
                // duplicated line (`known_defects,`) still is.
                let mut want: Vec<String> = expected.iter().map(|l| l.to_string()).collect();
                want.sort();
                let mut got = lines.clone();
                got.sort();
                assert_eq!(got, want, "{short}: lines naming an excluded module");
                mentioned.push(short.to_string());
            }
            None => assert!(
                lines.is_empty(),
                "{short} names an excluded module, which is not in the fingerprint: {lines:?}"
            ),
        }
    }
    // The scan read the tree (not an empty list), and every pinned file was found naming one.
    assert!(seen > 20, "only {seen} files scanned");
    assert_eq!(mentioned.len(), JUDGES.len(), "{mentioned:?}");
    // The matcher: whole identifiers anywhere on the line, in grouped and split imports, but not
    // a longer name or a comment.
    let m = |text: &str| excluded_module_mentions(text, &modules).len();
    assert_eq!(m("use super::{gate::Scored, order_floor::OrderFloor};"), 1);
    assert_eq!(m("use crate::tolerance::{known_defects::RunEnv};"), 1);
    assert_eq!(
        m("use super::{\n    gate::Scored,\n    order_floor::OrderFloor,\n};"),
        1
    );
    assert_eq!(
        m("let x = known_defects_other + my_order_floor; // known_defects"),
        0
    );
    // Only in-file test modules are skipped: not a single `#[cfg(test)]` item, not what follows a
    // module, and not an unclosed one.
    assert_eq!(
        m("#[cfg(test)]\nmod t {\n    use super::order_floor;\n}"),
        0
    );
    assert_eq!(m("#[cfg(test)]\nmod t;\nuse super::order_floor;"), 1);
    // An extra attribute before the module, and a `pub` or `pub(crate)` module, are skipped too.
    let after = "use super::known_defects;";
    let skipped = |attrs: &str, head: &str| {
        m(&format!(
            "#[cfg(test)]\n{attrs}{head} {{\n    use super::order_floor;\n}}\n{after}"
        ))
    };
    assert_eq!(skipped("#[allow(x)]\n", "mod t"), 1);
    assert_eq!(skipped("", "pub mod t"), 1);
    assert_eq!(skipped("", "pub(crate) mod t"), 1);
    assert_eq!(m("#[cfg(test)]\nuse super::order_floor;"), 1);
    assert_eq!(m("    #[cfg(test)]\n    x: order_floor,"), 1);
    assert_eq!(m("#[cfg(test)]\nmod t {\n}\nuse super::order_floor;"), 1);
    assert_eq!(m("#[cfg(test)]\nmod t {\n    use super::order_floor;"), 1);
    // A `//` inside a string does not start a comment; one after a character literal does.
    assert_eq!(m(r#"let u = "https://x"; use super::order_floor;"#), 1);
    assert_eq!(m(r#"let c = '"'; let s = "a"; // order_floor"#), 0);
    // An `unsafe impl` header has its target read.
    assert_eq!(
        impl_target("unsafe impl Send for Foo {}").as_deref(),
        Some("Foo")
    );
}
