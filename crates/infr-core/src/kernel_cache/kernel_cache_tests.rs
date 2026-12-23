use super::*;

const MAGIC: [u8; 8] = *b"INFRTST1";

/// A cache rooted in a caller-chosen directory — the real [`KernelCache::open`] resolves
/// `$XDG_CACHE_HOME`/`$HOME`, and a test must never write to the user's real cache (nor mutate
/// process env, which races every other test in the binary).
fn cache_in(dir: &Path, key: &[u8]) -> KernelCache {
    std::fs::create_dir_all(dir).unwrap();
    KernelCache {
        path: Some(dir.join("artifact.bin")),
        magic: MAGIC,
        key: key.to_vec(),
        nonce: INSTANCE_NONCE.fetch_add(1, Ordering::Relaxed),
        armed: Mutex::new(None),
    }
}

/// A private temp dir for one test (removed at the end).
fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("infr-kcache-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A pid that is guaranteed DEAD (spawned and reaped). Reuse of a just-reaped pid is possible
/// — Linux hands pids out sequentially so it effectively never happens within a test, Windows
/// recycles them sooner — which is why the probe is asserted here, where a reuse would surface
/// as this message rather than as a confusing tripwire failure further on.
#[cfg(any(unix, windows))]
fn spawn_and_reap() -> u32 {
    let mut cmd = if cfg!(windows) {
        let mut cmd = std::process::Command::new("cmd");
        cmd.args(["/C", "exit 0"]);
        cmd
    } else {
        std::process::Command::new("true")
    };
    let mut c = cmd.spawn().expect("spawn a child that exits at once");
    let pid = c.id();
    c.wait().expect("reap");
    assert!(!pid_alive(pid as i32), "the reaped child must be gone");
    pid
}

/// The envelope round-trips a payload of every shape, and every way a file can be damaged or
/// stale is REJECTED rather than handed to a driver — where invalid cache data is undefined
/// behavior, i.e. a hung GPU.
#[test]
fn envelope_round_trips_and_rejects_damage() {
    let dir = tmp_dir("envelope");
    let c = cache_in(&dir, b"key-v1");
    let path = c.path().unwrap().to_path_buf();

    // Round-trip, including the degenerate empty payload.
    for len in [0usize, 1, 4096] {
        let payload: Vec<u8> = (0u8..=255).cycle().take(len).collect();
        c.store(&payload).unwrap();
        assert_eq!(c.load().as_deref(), Some(&payload[..]), "round-trip @{len}");
    }
    let payload: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
    c.store(&payload).unwrap();
    let good = std::fs::read(&path).unwrap();
    assert_eq!(
        good.len(),
        HEADER_LEN + 6 + payload.len(),
        "header ++ key ++ payload, nothing else"
    );

    // A single flipped PAYLOAD byte must fail the checksum — and the file is deleted, not kept.
    let mut rot = good.clone();
    rot[HEADER_LEN + 6 + 100] ^= 0x01;
    std::fs::write(&path, &rot).unwrap();
    assert!(c.load().is_none(), "bit-rotted payload must be rejected");
    assert!(!path.exists(), "a damaged file is deleted, not kept");

    // Truncation (the tail never reached disk), and a header-only stub.
    std::fs::write(&path, &good[..good.len() - 64]).unwrap();
    assert!(c.load().is_none(), "truncated blob must be rejected");
    std::fs::write(&path, &good[..HEADER_LEN - 1]).unwrap();
    assert!(c.load().is_none(), "a sub-header stub must be rejected");

    // A garbage payload_len must be a clean miss, not a panic (checked arithmetic).
    let mut huge = good.clone();
    huge[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
    std::fs::write(&path, &huge).unwrap();
    assert!(c.load().is_none(), "absurd payload_len must be rejected");

    // Wrong producer magic (another backend's file, or an older layout of ours).
    let mut foreign = good.clone();
    foreign[..8].copy_from_slice(b"INFRXXX9");
    std::fs::write(&path, &foreign).unwrap();
    assert!(c.load().is_none(), "foreign magic must be rejected");

    // Wrong envelope format version.
    let mut oldver = good.clone();
    oldver[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    std::fs::write(&path, &oldver).unwrap();
    assert!(
        c.load().is_none(),
        "a future/past envelope must be rejected"
    );

    // Wrong KEY: same file, a cache whose key moved on (a driver bump, a source change).
    std::fs::write(&path, &good).unwrap();
    let moved = cache_in(&dir, b"key-v2");
    assert!(
        moved.load().is_none(),
        "a key mismatch must discard the artifact"
    );
    // Same LENGTH, different bytes — the compare is verbatim, not a length check.
    let same_len = cache_in(&dir, b"key-v9");
    assert!(same_len.load().is_none(), "key compare must be byte-exact");
    // ...and the original key still loads it (a rejection must not delete a valid file).
    assert_eq!(
        c.load().as_deref(),
        Some(&payload[..]),
        "still valid for us"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A sealed file splits back into the magic, key and payload it was sealed from, and one whose
/// lengths do not add up does not split.
#[test]
fn sealed_parts_split_what_seal_joined() {
    let sealed = seal(MAGIC, b"the key", b"the payload").unwrap();
    assert_eq!(
        sealed_parts(&sealed),
        Some((MAGIC, &b"the key"[..], &b"the payload"[..]))
    );
    assert_eq!(sealed_parts(&sealed[..sealed.len() - 1]), None);
    assert_eq!(sealed_parts(&sealed[..HEADER_LEN - 1]), None);
    let mut long = sealed.clone();
    long.push(0);
    assert_eq!(sealed_parts(&long), None, "a byte past the payload");
}

/// THE TRIPWIRE. A blob that hangs the GPU is perfectly well-formed, so no envelope check can
/// see it — the only evidence is that the run which SEEDED from it never came back.
#[cfg(any(unix, windows))]
#[test]
fn tripwire_discards_a_blob_whose_seeded_run_died() {
    let dir = tmp_dir("tripwire");
    let c = cache_in(&dir, b"k");
    let path = c.path().unwrap().to_path_buf();
    let payload: Vec<u8> = (0u8..=255).cycle().take(2048).collect();
    let marker_for = |pid: u32| path.with_extension(format!("{MARKER_EXT}.{pid}-0"));

    // 1. No marker: an ordinary run loads the blob — and ARMS its own marker before handing
    //    the payload to the driver, so a hang from here on is attributable.
    c.store(&payload).unwrap();
    assert_eq!(c.load().as_deref(), Some(&payload[..]), "clean blob loads");
    assert!(c.marker(&path).exists(), "loading must arm the tripwire");

    // 2. A marker from a DEAD process: that run seeded from this blob and never exited
    //    cleanly. The blob is the suspect — discard it, and the load reports a cache miss.
    let dead = spawn_and_reap();
    std::fs::write(marker_for(dead), b"").unwrap();
    c.store(&payload).unwrap();
    assert!(
        c.load().is_none(),
        "a blob whose seeded run died must NOT be handed back to the driver"
    );
    assert!(!path.exists(), "the suspect blob is deleted");
    assert!(!marker_for(dead).exists(), "the corpse's marker is swept");

    // 3. A marker from a LIVE process (a concurrent `infr` — a serve alongside a CLI run) is
    //    NOT a corpse. It must not cost the other process its cache. Live means its lock is
    //    held, as an armed run holds it.
    c.store(&payload).unwrap();
    let live = marker_for(std::process::id());
    let live_lock = FileLock::acquire(&live).unwrap();
    assert_eq!(
        c.load().as_deref(),
        Some(&payload[..]),
        "a concurrent live run's marker must not discard the cache"
    );
    assert!(path.exists(), "the blob survives a live marker");
    std::fs::remove_file(&live).unwrap();
    drop(live_lock);

    // 4. The driver rejected the artifact (or the device was lost): the blob goes, and so does
    //    this instance's marker — it accuses a file that no longer exists.
    c.store(&payload).unwrap();
    assert!(c.load().is_some(), "armed");
    c.invalidate();
    assert!(!path.exists(), "invalidate deletes the blob");
    assert!(!c.marker(&path).exists(), "and disarms its own marker");

    std::fs::remove_dir_all(&dir).ok();
}

/// Sibling caches in ONE process (distinct nonces on the same path) own SEPARATE markers — so
/// one instance's clean `disarm()` never deletes a live sibling's, and a still-armed sibling
/// that later dies uncleanly is still caught.
#[cfg(any(unix, windows))]
#[test]
fn sibling_markers_are_independent() {
    let dir = tmp_dir("siblings");
    let c1 = cache_in(&dir, b"k");
    let c2 = cache_in(&dir, b"k");
    let path = c1.path().unwrap().to_path_buf();
    assert_ne!(
        c1.marker(&path),
        c2.marker(&path),
        "sibling caches must not share a marker"
    );

    // Arm both, then disarm ONLY c1: c2's marker must survive (a marker the two shared would let
    // c1's disarm delete it from under a live c2).
    c1.arm(&path);
    c2.arm(&path);
    c1.disarm();
    assert!(!c1.marker(&path).exists(), "c1 disarms its OWN marker");
    assert!(
        c2.marker(&path).exists(),
        "c2's marker survives c1's disarm"
    );

    // A dead process's `<pid>-<nonce>` marker is still swept by the tripwire, and the live
    // sibling's is left alone.
    let dead = spawn_and_reap();
    let dead_marker = path.with_extension(format!("{MARKER_EXT}.{dead}-3"));
    std::fs::write(&dead_marker, b"").unwrap();
    c2.discard_if_a_seeded_run_died();
    assert!(!dead_marker.exists(), "a dead instance's marker is swept");
    assert!(
        c2.marker(&path).exists(),
        "the live sibling's marker is left alone by the sweep"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A marker whose run died is a corpse even when its pid is alive again: a container gives
/// every launch the same pid, so the crashed run's marker names the pid now checking it, and a
/// reboot hands the old pid to an unrelated process. Only a held lock means a live run.
#[cfg(any(unix, windows))]
#[test]
fn tripwire_sees_a_corpse_whose_pid_is_alive_again() {
    let dir = tmp_dir("pidreuse");
    let c = cache_in(&dir, b"k");
    let path = c.path().unwrap().to_path_buf();
    c.store(&[5u8; 256]).unwrap();
    // The crashed run had this process's pid, and its lock died with it.
    let corpse = path.with_extension(format!("{MARKER_EXT}.{}-0", std::process::id()));
    std::fs::write(&corpse, b"").unwrap();
    assert!(
        c.load().is_none(),
        "a blob whose seeded run died must be discarded even though its pid is alive"
    );
    assert!(!corpse.exists(), "the corpse's marker is swept");
    assert!(!path.exists(), "the suspect blob is deleted");

    // This instance's own armed marker, by contrast, survives a sweep.
    c.store(&[5u8; 256]).unwrap();
    assert!(c.load().is_some());
    assert!(!c.discard_if_a_seeded_run_died(), "a held marker is alive");
    assert!(c.marker(&path).exists());
    c.disarm();
    assert!(!c.marker(&path).exists());

    std::fs::remove_dir_all(&dir).ok();
}

/// A sibling instance in this process never deletes a marker this process armed, even where
/// the filesystem lets a second handle in the same process take its lock (per-process `fcntl`
/// emulation of `flock`, as on Linux NFS). Emulated here by releasing the owner's lock while
/// it stays armed.
#[cfg(any(unix, windows))]
#[test]
fn a_sibling_never_sweeps_a_marker_armed_in_this_process() {
    let dir = tmp_dir("same-process");
    let (c1, c2) = (cache_in(&dir, b"k"), cache_in(&dir, b"k"));
    let path = c1.path().unwrap().to_path_buf();
    c1.store(&[3u8; 128]).unwrap();
    assert!(c1.load().is_some(), "c1 armed");
    drop(c1.armed.lock().unwrap().take());
    assert!(
        !c2.discard_if_a_seeded_run_died(),
        "a live sibling's marker read as a corpse"
    );
    assert!(c1.marker(&path).exists() && path.exists());
    c1.disarm();
    std::fs::remove_dir_all(&dir).ok();
}

/// The ordinary arm renames the marker into place WHILE its lock is held, which on Windows
/// needs the lock's handle to share delete access. The fallback below would hide a refusal —
/// every other test passes through it — so the rename's own result is what this observes.
#[cfg(any(unix, windows))]
#[test]
fn arming_renames_the_locked_marker_into_place() {
    let dir = tmp_dir("rename-locked");
    let c = cache_in(&dir, b"k");
    let path = c.path().unwrap().to_path_buf();
    let renamed = std::cell::RefCell::new(None);
    c.arm_with(&path, |from, to| {
        let r = std::fs::rename(from, to);
        *renamed.borrow_mut() = Some(r.as_ref().map(|_| ()).map_err(|e| e.to_string()));
        r
    });
    assert_eq!(
        renamed.into_inner(),
        Some(Ok(())),
        "renaming a locked marker failed"
    );
    let marker = c.marker(&path);
    assert!(
        FileLock::try_acquire_existing(&marker)
            .expect("probe the marker")
            .is_none(),
        "the renamed marker lost its lock"
    );
    c.disarm();
    std::fs::remove_dir_all(&dir).ok();
}

/// When the rename into place fails, the marker is still locked — an unlocked one would be
/// read as a corpse by any other run's sweep while its owner is alive.
#[cfg(any(unix, windows))]
#[test]
fn a_failed_rename_still_arms_a_locked_marker() {
    let dir = tmp_dir("rename-fails");
    let c = cache_in(&dir, b"k");
    let path = c.path().unwrap().to_path_buf();
    c.store(&[4u8; 128]).unwrap();
    c.arm_with(&path, |_, _| Err(std::io::Error::other("rename refused")));
    let marker = c.marker(&path);
    assert!(marker.exists(), "armed");
    // What another process's sweep sees: whether anything holds the marker's lock.
    assert!(
        FileLock::try_acquire_existing(&marker)
            .expect("probe the marker")
            .is_none(),
        "the marker was left unlocked"
    );
    let arming = c.instance_file(&path, ARMING_EXT);
    assert!(!arming.exists(), "the arming file was left behind");
    c.disarm();
    std::fs::remove_dir_all(&dir).ok();
}

/// An arming file nobody holds (a run that died between locking and renaming it) is swept;
/// it accuses nothing, so the blob stays.
#[cfg(any(unix, windows))]
#[test]
fn a_stale_arming_file_is_swept_without_discarding() {
    let dir = tmp_dir("stale-arming");
    let c = cache_in(&dir, b"k");
    let path = c.path().unwrap().to_path_buf();
    c.store(&[5u8; 128]).unwrap();
    let stale = path.with_extension(format!("{ARMING_EXT}.{}-0-0", std::process::id()));
    std::fs::write(&stale, b"").unwrap();
    assert!(
        !c.discard_if_a_seeded_run_died(),
        "an arming file is no corpse"
    );
    assert!(!stale.exists(), "the stale arming file is swept");
    assert!(path.exists(), "the blob stays");
    std::fs::remove_dir_all(&dir).ok();
}

/// Two saves in one process must use DISTINCT temp files, or a concurrent pair (a `serve`
/// compiling different kernels) torn-writes / failed-renames over each other.
#[test]
fn save_temp_paths_are_unique() {
    let path = std::env::temp_dir().join("infr-kcache-tmp-uniq/artifact.bin");
    let a = tmp_path(&path);
    let b = tmp_path(&path);
    assert_ne!(a, b, "two save temp paths in one process must differ");
    for t in [&a, &b] {
        let name = t.file_name().unwrap().to_str().unwrap();
        assert!(
            name.starts_with("artifact.tmp."),
            "temp name {name} keeps the <path>.tmp.<pid>.<seq> shape"
        );
    }
}

/// `store` leaves no litter: the temp file is renamed away, never left beside the target.
#[test]
fn store_leaves_no_temp_files() {
    let dir = tmp_dir("notemp");
    let c = cache_in(&dir, b"k");
    c.store(&[1u8; 128]).unwrap();
    c.store(&[2u8; 128]).unwrap();
    let names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["artifact.bin"], "only the target file remains");
    std::fs::remove_dir_all(&dir).ok();
}

/// A DISABLED cache is a total no-op: it never creates its directory and every method answers
/// immediately. (`kernels.vulkan.pipeline_cache_disk = false` must not leave a trace on a box
/// that opted out.)
#[test]
fn a_disabled_cache_never_touches_the_filesystem() {
    let dir = tmp_dir("disabled");
    let probe = dir.join("witness");
    let c = KernelCache::open("must-not-exist.bin", MAGIC, b"k".to_vec(), false);
    assert!(c.path().is_none(), "a disabled cache has no path");
    assert!(c.load().is_none(), "disabled load is a miss");
    c.store(&[7u8; 64])
        .expect("disabled store is Ok and a no-op");
    c.disarm();
    c.invalidate();
    assert!(!probe.exists());
    // Nothing named after the file we asked for may exist anywhere we would have put it.
    let would_be = cache_dir()
        .unwrap_or_else(|| std::env::temp_dir().join("infr"))
        .join("must-not-exist.bin");
    assert!(!would_be.exists(), "a disabled cache wrote {would_be:?}");
    std::fs::remove_dir_all(&dir).ok();
}

/// `open` resolves `$XDG_CACHE_HOME`/`$HOME` and creates the directory only when ENABLED.
/// (Read-only assertions about the resolver — the real cache dir is not written to.)
#[test]
fn open_resolves_the_xdg_cache_dir() {
    if let Some(d) = cache_dir() {
        assert!(d.ends_with("infr"), "the cache dir is <base>/infr: {d:?}");
    }
}

/// `write_sealed` round-trips and overwrites an existing file on an absolute path, leaves no
/// temp files behind, and cleans up its temp file when commit fails.
#[test]
fn write_sealed_round_trips_overwrites_and_cleans_up_on_error() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let path = dir.path().join("artifact.bin");
    write_sealed(&path, b"first payload").expect("initial write");
    assert_eq!(std::fs::read(&path).unwrap(), b"first payload");
    write_sealed(&path, b"second payload").expect("overwrite");
    assert_eq!(std::fs::read(&path).unwrap(), b"second payload");
    let names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["artifact.bin"], "only the target file remains");

    // Committing onto a directory fails; the temp file written beside it must be removed.
    let as_dir = dir.path().join("target_dir");
    std::fs::create_dir(&as_dir).unwrap();
    assert!(
        write_sealed(&as_dir, b"cannot replace dir").is_err(),
        "committing a file over a directory must fail"
    );
    let mut remaining: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    remaining.sort();
    assert_eq!(
        remaining,
        ["artifact.bin", "target_dir"],
        "a failed write_sealed must remove its temp file"
    );
}

/// `write_sealed` succeeds on a bare relative path (`Path::new("artifact.bin")`, whose
/// `parent()` is `Some("")`), round-tripping and overwriting via `commit_file`'s `.` fallback.
/// Runs in a child process rooted at a fresh tempdir so the parent's CWD is never mutated.
#[test]
fn write_sealed_round_trips_and_overwrites_bare_relative_path() {
    const SENTINEL: &str = ".infr-kcache-bare-path-test-sentinel";
    if Path::new(SENTINEL).exists() {
        let bare = Path::new("artifact.bin");
        assert_eq!(bare.parent(), Some(Path::new("")));
        write_sealed(bare, b"first relative").expect("initial bare write");
        assert_eq!(std::fs::read(bare).unwrap(), b"first relative");
        write_sealed(bare, b"second relative").expect("overwrite bare write");
        assert_eq!(std::fs::read(bare).unwrap(), b"second relative");
        return;
    }

    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    std::fs::write(dir.path().join(SENTINEL), b"").expect("sentinel");
    let (_, tests) = module_path!()
        .split_once("::")
        .expect("module path starts with crate name");
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .current_dir(dir.path())
        .args([
            "--exact",
            &format!("{tests}::write_sealed_round_trips_and_overwrites_bare_relative_path"),
            "--nocapture",
        ])
        .output()
        .expect("spawn child test");
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(
        child.status.success() && stdout.contains("1 passed"),
        "bare-path child failed: {}\n{stdout}\n{stderr}",
        child.status
    );
    assert_eq!(
        std::fs::read(dir.path().join("artifact.bin")).unwrap(),
        b"second relative"
    );
    let mut names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [SENTINEL, "artifact.bin"],
        "no temp files left in the bare-path directory"
    );
}
