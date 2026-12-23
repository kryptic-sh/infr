//! A shared on-disk cache for COMPILED KERNEL ARTIFACTS — the backend-agnostic half of what
//! `infr-vulkan/src/pcache.rs` grew for `vkPipelineCache`.
//!
//! Every GPU backend pays the same tax: turning our kernel source into machine code is expensive,
//! one-time, and re-runs on every process launch unless somebody writes the result down. Measured
//! on this box: ~5 s of `vkCreateComputePipelines` across a cold DG forward's kernel set (Vulkan).
//!
//! # What a cached artifact is allowed to do
//!
//! Nothing here is a general-purpose blob store. What lands in these files is MACHINE CODE that we
//! hand straight back to a driver, and every driver's contract for "cached binaries" is the same:
//! data it cannot validate is allowed to produce UNDEFINED BEHAVIOR. On a GPU that reads as a hung
//! ring, not a clean error. **A cache must never be able to produce a wrong result silently** — so
//! the rule is that a damaged, stale, or merely SUSPECT file must die HERE, at the cost of one cold
//! recompile, rather than reach the device.
//!
//! Three layers enforce that, and a fourth catches what none of them can:
//!
//! - **The KEY.** `open` (`KernelCache::open`) takes an opaque byte string that is compared
//!   VERBATIM on load. The caller folds in everything that would make an old artifact wrong:
//!   Vulkan carries `driverVersion ++ pipelineCacheUUID ++ SHADER_SET_FINGERPRINT`. A mismatch
//!   discards the file WHOLESALE, which is also why the key is not a hash we compute for the
//!   caller: only the caller knows what its artifact depends on.
//! - **The ENVELOPE.** `magic ++ format_version ++ key_len ++ payload_len ++ payload_hash`, so a
//!   file from another producer, an older layout, or a truncated write is rejected on sight. The
//!   `magic` is the producer's identity AND its layout version — bump it and every old file is
//!   rejected cleanly instead of being misread.
//! - **The CHECKSUM.** FNV-1a over the payload, verified on load, because `rename` is atomic only
//!   with respect to a concurrent READER: on a crash/power-loss it can publish a name over data
//!   blocks that were never flushed (ext4 delayed allocation), i.e. a valid-looking file over
//!   garbage. `store` (`KernelCache::store`) `fsync`s to keep that from happening at all; the
//!   checksum is what catches it if it happens anyway.
//! - **The TRIPWIRE** — see below.
//!
//! # Durability
//!
//! `store` (`KernelCache::store`) writes to a UNIQUE per-save temp path (`<path>.tmp.<pid>.<seq>`,
//! from a monotonic per-process counter, so two concurrent saves never share a path and neither
//! clobbers the other's in-flight bytes), `fsync`s the file, `rename`s it over the target, then
//! `fsync`s the DIRECTORY so the new entry survives a crash too.
//!
//! # ── THE TRIPWIRE ─────────────────────────────────────────────────────────────────────────────
//!
//! None of the above can catch the failure that actually happened: a blob that is perfectly
//! WELL-FORMED but contains a kernel binary that HANGS THE GPU. (Real incident: a hung
//! `native_idm_q5k_sg2` sat in the Vulkan pipeline cache and was re-seeded on every launch, so a
//! 35B MoE returned all-zero logits or a device-lost — surviving reboots, reproducing at CI-green
//! commits, and ignoring every code knob, because the poison was on DISK, not in the tree.) A
//! checksum sees only the bytes we wrote, and they are exactly the bytes we wrote.
//!
//! So instead of validating the CONTENT, watch what HAPPENS after we hand it to the driver — the
//! same dirty-bit trick a filesystem uses:
//!
//! 1. When a run seeds a driver from a loaded blob, drop a marker file next to it
//!    (`load` / `KernelCache::load` arms it BEFORE returning the payload, so a hang in the very call
//!    that consumes it is still attributable).
//! 2. On a clean exit, delete the marker (`disarm` / `KernelCache::disarm`).
//! 3. If a marker from a DEAD process is found at startup, that run seeded from this blob and then
//!    died without a clean exit. The blob is not trustworthy: delete it and recompile.
//!
//! That closes the loop the incident was stuck in — a poisoned blob hangs the GPU, the run dies
//! with a lost device, the marker survives, and the NEXT launch throws the blob away. One slow
//! start instead of a hang that reproduces forever.
//!
//! The false positive is deliberate and cheap: any unclean death (a crash, a power cut, SIGKILL)
//! discards a perfectly good cache and costs one cold compile. The asymmetry is total — the other
//! mistake is an undebuggable GPU hang, so we take the recompile every time.
//!
//! Markers are keyed PER-INSTANCE (`<path>.seeded.<pid>-<nonce>`) and a marker is only stale if its
//! PROCESS is GONE, so neither a second `infr` running concurrently (a `serve` alongside a CLI run)
//! NOR a sibling backend in the same process (an MTP bench loop, a Vulkan+CPU parity run) is
//! mistaken for a crashed one — and one instance's clean `disarm` (`KernelCache::disarm`) only
//! removes ITS OWN marker, never a live sibling's.
//!
//! "Gone" is judged by a file lock the arming instance holds on its marker, not by the pid in the
//! name: the OS releases the lock however the process dies, while a pid outlives it — a container
//! hands every launch the same pid, and after a reboot the pid belongs to an unrelated process.
//! The pid is consulted only where no lock can be taken. A sweep also skips every marker this
//! process armed itself (an in-process registry), because a filesystem that emulates `flock`
//! with per-process `fcntl` locks (Linux NFS) grants the lock to another handle in the same
//! process, which would read a live sibling as a corpse.
//!
//! The name is `<pid>-<process token>-<nonce>`: the token is random per process, so two
//! processes with the same pid in different PID namespaces sharing one cache volume do not
//! collide.
//!
//! One accepted limit: an `infr` from before the lock existed leaves its marker unlocked, so a
//! newer run sweeping while the old one still runs reads it as a corpse and discards the cache
//! once. That costs one recompile and only happens across an upgrade.
//!
//! # Disabled
//!
//! A cache opened with `enabled = false` (`kernels.vulkan.pipeline_cache_disk = false`)
//! is a TOTAL no-op: it never creates the cache directory,
//! never reads, never writes, never sweeps. Every method returns the miss/OK answer immediately.

use infr_plat::lock::FileLock;
use infr_plat::proc::pid_alive;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// Monotonic per-process sequence for save temp files (`<path>.tmp.<pid>.<seq>`). Two threads
/// saving concurrently (a `serve` compiling different kernels) must never write+rename the SAME
/// temp path, or one's write/fsync races the other's rename → a torn write or a failed rename.
static SAVE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Monotonic per-process sequence handed to each [`KernelCache`] as its tripwire-marker nonce.
/// Two caches over the SAME file in ONE process (an `infr bench` MTP loop, a CPU/GPU parity run)
/// must get DISTINCT markers: keying the marker by PID alone let the first instance's clean
/// `disarm()` delete the shared marker while a sibling was still live, so a later unclean death
/// then left a poisoned blob uncaught — the exact case the tripwire exists for.
static INSTANCE_NONCE: AtomicU64 = AtomicU64::new(0);

/// Every marker and arming file this process currently has armed. A sweep never touches these:
/// whether another handle in this process can take their lock depends on the filesystem.
static ARMED_HERE: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

fn armed_here() -> std::sync::MutexGuard<'static, Vec<PathBuf>> {
    ARMED_HERE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A random value fixed for this process, folded into marker names so they stay unique across
/// PID namespaces. Drawn from std's per-process randomly keyed hasher, the one random source
/// the standard library exposes.
fn process_token() -> u64 {
    static TOKEN: OnceLock<u64> = OnceLock::new();
    *TOKEN.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        std::hash::RandomState::new().build_hasher().finish()
    })
}

/// Envelope layout version, INSIDE the producer's `magic`. A producer that changes its payload
/// meaning bumps its own magic (`INFRVPC2` → `INFRVPC3`); this bumps only if the header itself
/// changes shape, which would invalidate every producer at once. Public for a cleaner telling a
/// file of an older envelope from one of the current ([`sealed_header`]).
pub const FORMAT_VERSION: u16 = 1;

/// `magic(8) ++ format_version(2) ++ key_len(2) ++ payload_len(8) ++ payload_hash(8)`, followed by
/// the key bytes and then the payload. Public for a reader that proves a file its own by its
/// header alone ([`sealed_header`]).
pub const HEADER_LEN: usize = 28;

/// Suffix for a tripwire marker: `<path stem>.seeded.<pid>-<token>-<nonce>`. See the module doc.
const MARKER_EXT: &str = "seeded";

/// Suffix a marker is locked under before it is renamed to its [`MARKER_EXT`] name, so a sweep
/// never sees a marker that exists but is not yet locked.
const ARMING_EXT: &str = "arming";

/// FNV-1a over the blob — the same hash `infr-vulkan/build/codegen.rs` uses for
/// `SHADER_SET_FINGERPRINT` (which it must recompute standalone: a build script cannot depend on
/// the crate graph it builds). Not a cryptographic checksum and not meant to be one: it guards
/// against truncation/bit-rot on a file only this process family writes, not against an adversary
/// who can already write to `$HOME`.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// `$XDG_CACHE_HOME/infr` → `~/.cache/infr`, or `None` when the home directory is unknown.
/// Callers that want a cache no matter what get the temp-dir fallback [`KernelCache::open`]
/// applies; callers that want to report "no persistence available" (Vulkan's
/// `pipeline_cache_disk` probe) ask here.
///
/// Does NOT create the directory — [`KernelCache::open`] does that, and only when enabled.
///
/// Re-exported from [`infr_plat::paths::cache_dir`] so this module keeps its call sites while the
/// `$HOME` resolution — the part that was Unix-only — lives in one place.
pub fn cache_dir() -> Option<PathBuf> {
    infr_plat::paths::cache_dir()
}

/// One persisted compiled-artifact file: where it lives, what key it must match, and this
/// instance's tripwire identity. See the module doc — the invariants are the point of this type.
pub struct KernelCache {
    /// `None` ⇔ disabled. Every method short-circuits, so a disabled cache never touches the FS.
    path: Option<PathBuf>,
    /// Producer identity + on-disk layout version (e.g. `INFRVPC3`, `INFRRMC1`).
    magic: [u8; 8],
    /// Compared VERBATIM on load; a mismatch discards the file. See the module doc.
    key: Vec<u8>,
    /// Per-instance nonce (from [`INSTANCE_NONCE`]) folded into this instance's marker name so
    /// sibling caches in one process own DISTINCT markers.
    nonce: u64,
    /// The lock on this instance's armed marker, held from `load` until `disarm` — or until the
    /// process dies, which is what a later sweep reads as a corpse.
    armed: Mutex<Option<FileLock>>,
}

impl KernelCache {
    /// Open the per-device artifact file `<cache dir>/<file_name>`.
    ///
    /// `file_name` must be unique per DEVICE-CLASS (Vulkan keys it by `vendor_id`/`device_id`)
    /// so a multi-GPU box never hands one device another's binaries. `magic`
    /// identifies the producer AND its layout version. `key` is whatever makes an old artifact
    /// wrong; it is compared verbatim, never interpreted.
    ///
    /// `enabled = false` yields a total no-op — no directory is created, nothing is read or
    /// written.
    pub fn open(file_name: &str, magic: [u8; 8], key: Vec<u8>, enabled: bool) -> Self {
        let path = enabled
            .then(|| {
                // A box with neither XDG_CACHE_HOME nor HOME (a container, a systemd unit) still
                // gets a cache: the temp dir is not durable across reboots, but a recompile saved
                // within one boot is the whole point.
                let dir = cache_dir().unwrap_or_else(|| std::env::temp_dir().join("infr"));
                std::fs::create_dir_all(&dir).ok()?;
                Some(dir.join(file_name))
            })
            .flatten();
        Self {
            path,
            magic,
            key,
            nonce: INSTANCE_NONCE.fetch_add(1, Ordering::Relaxed),
            armed: Mutex::new(None),
        }
    }

    /// The file this cache reads and writes, or `None` when disabled. For diagnostics.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Read + validate the persisted artifact. Any mismatch (magic, format version, key,
    /// truncation, or a payload that fails its checksum) is a MISS — the stale/damaged file is
    /// replaced by the next [`store`](Self::store), at the cost of one cold compile.
    ///
    /// TRIPWIRE steps 1+3: sweeps dead processes' markers FIRST (which may discard the blob), and
    /// ARMS this instance's marker before handing the payload back, so a hang inside the driver
    /// call that consumes it is attributable on the next launch.
    pub fn load(&self) -> Option<Vec<u8>> {
        let path = self.path.as_ref()?;
        self.discard_if_a_seeded_run_died();
        let payload = self.load_validated()?;
        // Armed BEFORE the payload reaches the driver — if THAT call is what hangs the GPU, the
        // marker has to already be on disk for the next launch to find.
        self.arm(path);
        Some(payload)
    }

    /// TRIPWIRE step 1: create this instance's marker and hold a lock on it. The lock is taken
    /// under the arming name and renamed into place, so the marker never exists unlocked. An
    /// instance already armed keeps the marker and lock it has.
    fn arm(&self, path: &Path) {
        self.arm_with(path, |from, to| std::fs::rename(from, to));
    }

    /// [`arm`](Self::arm) with the rename supplied, so a test can make it fail.
    fn arm_with(&self, path: &Path, rename: impl Fn(&Path, &Path) -> std::io::Result<()>) {
        let mut armed = self.armed.lock().unwrap_or_else(PoisonError::into_inner);
        if armed.is_some() {
            return;
        }
        let marker = self.marker(path);
        let arming = self.instance_file(path, ARMING_EXT);
        armed_here().extend([marker.clone(), arming.clone()]);
        let lock = match FileLock::acquire(&arming) {
            Ok(lock) if rename(&arming, &marker).is_ok() => Some(lock),
            Ok(lock) => {
                drop(lock);
                let _ = std::fs::remove_file(&arming);
                // Locked under the final name instead, which opens the marker before locking it.
                // Another process sweeping in that instant reads it as a corpse: it discards the
                // cache once, and it unlinks the marker, so this run then holds a lock on a file
                // no name points at and a hang in it is not caught. The marker is never left
                // unlocked otherwise.
                match FileLock::acquire(&marker) {
                    Ok(lock) => Some(lock),
                    Err(e) => {
                        armed_here().retain(|p| p != &marker);
                        tracing::warn!(
                            "[infr] could not arm the GPU kernel cache tripwire at {} ({e}); \
                             a hang in this run will not discard the cache",
                            marker.display()
                        );
                        None
                    }
                }
            }
            Err(_) => {
                // No lock primitive on this filesystem: an unlocked marker, which every sweep here
                // (none of which can lock either) judges by pid.
                let _ = std::fs::File::create(&marker);
                None
            }
        };
        armed_here().retain(|p| p != &arming);
        *armed = lock;
    }

    /// Write `payload` atomically AND durably: temp file → `fsync` → `rename` → `fsync` the
    /// directory. See the module doc for why plain `write` + `rename` is not enough.
    ///
    /// `Ok(())` on a disabled cache (nothing to do). A failed write leaves the previous file — and
    /// the temp file — untouched/removed, never a half-written target.
    pub fn store(&self, payload: &[u8]) -> std::io::Result<()> {
        let Some(path) = self.path.as_ref() else {
            return Ok(());
        };
        write_sealed(path, &seal(self.magic, &self.key, payload)?)
    }

    /// TRIPWIRE step 2: this run seeded from the blob and came back ALIVE. Removes THIS instance's
    /// marker and no other — a live sibling's marker must survive (see the module doc).
    pub fn disarm(&self) {
        if let Some(path) = self.path.as_ref() {
            let _ = std::fs::remove_file(self.marker(path));
        }
        // Released only after the unlink, so a sweep that finds the lock free finds no file.
        drop(
            self.armed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        if let Some(path) = self.path.as_ref() {
            let marker = self.marker(path);
            armed_here().retain(|p| p != &marker);
        }
    }

    /// The driver REJECTED this artifact (`vkCreatePipelineCache` refused it, `hipModuleLoadData`
    /// returned an error), or this run lost the device: delete the file. Not an error — the caller
    /// compiles from source and stores the fresh result. This instance's marker goes too: it
    /// accuses a file that no longer exists, and leaving it would cost the NEXT run its cache.
    pub fn invalidate(&self) {
        if let Some(path) = self.path.as_ref() {
            let _ = std::fs::remove_file(path);
        }
        self.disarm();
    }

    /// This instance's tripwire marker: `<path stem>.seeded.<pid>-<token>-<nonce>`.
    fn marker(&self, path: &Path) -> PathBuf {
        self.instance_file(path, MARKER_EXT)
    }

    /// `<path stem>.<ext>.<pid>-<token>-<nonce>`.
    fn instance_file(&self, path: &Path, ext: &str) -> PathBuf {
        path.with_extension(format!(
            "{ext}.{}-{:016x}-{}",
            std::process::id(),
            process_token(),
            self.nonce
        ))
    }

    /// TRIPWIRE step 3 (see the module doc): a marker left behind by a process that is GONE means
    /// that run seeded from this blob and then died without a clean exit — a hung GPU is exactly
    /// how that happens, and the blob is the prime suspect. Discard it and recompile.
    ///
    /// Markers whose lock is still HELD belong to a concurrently-running `infr` (or a sibling
    /// backend here) and are left alone. A marker that cannot be locked at all (no lock primitive
    /// on this filesystem) falls back to `pid_alive`. Returns true when the blob was discarded
    /// (for the tests; the caller does not care — a discarded blob simply reads as a miss).
    fn discard_if_a_seeded_run_died(&self) -> bool {
        let Some(path) = self.path.as_ref() else {
            return false;
        };
        let (Some(dir), Some(stem)) = (path.parent(), path.file_stem().and_then(|s| s.to_str()))
        else {
            return false;
        };
        // `foo.bin` → markers are `foo.seeded.<pid>-<token>-<nonce>` (`with_extension` replaced
        // `.bin`), and a marker being armed is `foo.arming.<...>`.
        let marker_prefix = format!("{stem}.{MARKER_EXT}.");
        let arming_prefix = format!("{stem}.{ARMING_EXT}.");
        let Ok(entries) = std::fs::read_dir(dir) else {
            return false;
        };
        let mut dirty = false;
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(name) = name.to_str() else { continue };
            let (tag, is_marker) = if let Some(tag) = name.strip_prefix(&marker_prefix) {
                (tag, true)
            } else if let Some(tag) = name.strip_prefix(&arming_prefix) {
                (tag, false)
            } else {
                continue;
            };
            let at = e.path();
            if armed_here().contains(&at) {
                continue; // armed by this process: alive, whatever its lock says
            }
            // The leading `<pid>` is the fallback liveness test (a legacy name is a bare `<pid>`
            // or `<pid>-<nonce>`); the rest only makes the name unique.
            let Ok(pid) = tag.split('-').next().unwrap_or(tag).parse::<i32>() else {
                continue;
            };
            match FileLock::try_acquire_existing(&at) {
                // Nobody holds it: its run died without disarming (or, for an arming file, before
                // renaming it). Removed only while the path still names the file locked here — a
                // marker unlinked by its owner and re-armed under the same name since is not this
                // file — and counted only if this sweep is the one that removes it.
                Ok(Some(held)) => {
                    if held.is_at(&at).unwrap_or(false)
                        && std::fs::remove_file(&at).is_ok()
                        && is_marker
                    {
                        dirty = true;
                    }
                }
                Ok(None) => {} // held: a concurrent infr, not a corpse
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {} // disarmed meanwhile
                Err(_) => {
                    if is_marker && !pid_alive(pid) {
                        let _ = std::fs::remove_file(&at);
                        dirty = true;
                    }
                }
            }
        }
        if dirty {
            tracing::warn!(
                "[infr] a previous run seeded the GPU kernel cache and then died without a clean \
                 exit (a hung GPU does exactly that, and a cached kernel binary is the prime \
                 suspect) — discarding {} and recompiling. This costs one slow start.",
                path.display()
            );
            let _ = std::fs::remove_file(path);
        }
        dirty
    }

    /// The envelope checks alone (no tripwire) — split out so the tests can exercise them without
    /// a live process's marker bookkeeping.
    fn load_validated(&self) -> Option<Vec<u8>> {
        let path = self.path.as_ref()?;
        let data = std::fs::read(path).ok()?;
        match unseal(&data, self.magic, &self.key) {
            Ok(payload) => Some(payload.to_vec()),
            Err(Rejected::Checksum) => {
                // Damaged file: never hand it to the driver (invalid cache data is explicitly
                // undefined behavior, and on a GPU that reads as a hung ring rather than an error).
                // Drop it and let this launch rebuild.
                tracing::warn!(
                    "[infr] kernel cache {} failed its checksum — discarding and rebuilding",
                    path.display()
                );
                let _ = std::fs::remove_file(path);
                None
            }
            Err(Rejected::Malformed | Rejected::Key) => None,
        }
    }
}

/// Why [`unseal`] refused a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejected {
    /// Not this producer's file, not this envelope version, or not the length its header says
    /// (truncated, or a header damaged in its length fields).
    Malformed,
    /// A well-formed file whose key is not the one asked for: stale, never damaged.
    Key,
    /// The payload fails its checksum: the file is damaged, and the caller deletes it.
    Checksum,
}

/// The envelope around `payload`: `magic ++ format_version ++ key_len ++ payload_len ++
/// payload_hash ++ key ++ payload` (see the module doc). An error when the key is longer than
/// the envelope's key length field can say.
pub fn seal(magic: [u8; 8], key: &[u8], payload: &[u8]) -> std::io::Result<Vec<u8>> {
    let key_len: u16 = key.len().try_into().map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "kernel-cache key exceeds 65535 bytes",
        )
    })?;
    let mut out = Vec::with_capacity(HEADER_LEN + key.len() + payload.len());
    out.extend_from_slice(&magic);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&key_len.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&fnv1a(payload).to_le_bytes());
    out.extend_from_slice(key);
    out.extend_from_slice(payload);
    Ok(out)
}

/// The payload of a file [`seal`]ed with `magic` and `key`, or why it is not one. Nothing is
/// deleted here: on [`Rejected::Checksum`] the caller removes the damaged file.
pub fn unseal<'a>(data: &'a [u8], magic: [u8; 8], key: &[u8]) -> Result<&'a [u8], Rejected> {
    if data.len() < HEADER_LEN || data[..8] != magic {
        return Err(Rejected::Malformed);
    }
    let ver = u16::from_le_bytes(data[8..10].try_into().unwrap());
    let key_len = u16::from_le_bytes(data[10..12].try_into().unwrap()) as usize;
    let payload_len = u64::from_le_bytes(data[12..20].try_into().unwrap());
    let sum = u64::from_le_bytes(data[20..28].try_into().unwrap());
    // `payload_len` is attacker-free but not trust-free (bit-rot in the HEADER lands here):
    // compute the expected size with checked arithmetic so a garbage length is a clean miss
    // rather than a wrapped index.
    let want = usize::try_from(payload_len)
        .ok()
        .and_then(|p| HEADER_LEN.checked_add(key_len)?.checked_add(p))
        .ok_or(Rejected::Malformed)?;
    if ver != FORMAT_VERSION || data.len() != want {
        return Err(Rejected::Malformed);
    }
    if data[HEADER_LEN..HEADER_LEN + key_len] != key[..] {
        return Err(Rejected::Key);
    }
    let payload = &data[HEADER_LEN + key_len..];
    if fnv1a(payload) != sum {
        return Err(Rejected::Checksum);
    }
    Ok(payload)
}

/// The magic, key and payload of a sealed file, split as its header says, without checking the
/// version or the checksum: for a test that rewrites a payload and seals it again. `None` for a
/// file whose lengths do not add up.
pub fn sealed_parts(data: &[u8]) -> Option<([u8; 8], &[u8], &[u8])> {
    if data.len() < HEADER_LEN {
        return None;
    }
    let key_len = u16::from_le_bytes(data[10..12].try_into().unwrap()) as usize;
    let payload_len = usize::try_from(u64::from_le_bytes(data[12..20].try_into().unwrap())).ok()?;
    if HEADER_LEN.checked_add(key_len)?.checked_add(payload_len)? != data.len() {
        return None;
    }
    let (key, payload) = data[HEADER_LEN..].split_at(key_len);
    Some((data[..8].try_into().unwrap(), key, payload))
}

/// The producer magic and envelope version a sealed file's header claims, read without checking
/// anything else: what a cleaner proves a file is its own by. `None` for a file shorter than the
/// header.
pub fn sealed_header(data: &[u8]) -> Option<([u8; 8], u16)> {
    if data.len() < HEADER_LEN {
        return None;
    }
    let magic = data[..8].try_into().unwrap();
    Some((magic, u16::from_le_bytes(data[8..10].try_into().unwrap())))
}

/// Write `bytes` to `path` atomically AND durably: a unique temp file beside it (`<path stem>.tmp.
/// <pid>.<seq>`), then [`infr_plat::persist::commit_file`] (`fsync` → durable replace → directory
/// `fsync` on Unix / write-through replace on Windows). See the module doc for why plain `write` +
/// `rename` is not enough. A failed write leaves the previous file untouched and the temp file
/// removed, never a half-written target.
pub fn write_sealed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = tmp_path(path);
    let write_and_commit = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        drop(f);
        infr_plat::persist::commit_file(&tmp, path)
    };
    if let Err(e) = write_and_commit() {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// A UNIQUE temp path for one [`KernelCache::store`]: `<path>.tmp.<pid>.<seq>`. The per-process
/// [`SAVE_SEQ`] makes two concurrent saves in one process write DISTINCT files, so neither clobbers
/// the other's in-flight bytes before its own rename. A free fn so the tests can assert distinct
/// names without an instance.
fn tmp_path(path: &Path) -> PathBuf {
    path.with_extension(format!(
        "tmp.{}.{}",
        std::process::id(),
        SAVE_SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}

#[cfg(test)]
mod tests {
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

        // Arm both, then disarm ONLY c1: c2's marker must survive (the bug was c1's disarm
        // deleting the shared marker out from under a live c2).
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
}
