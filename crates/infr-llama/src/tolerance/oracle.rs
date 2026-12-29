//! An on-disk cache of the CPU reference the tolerance gate scores against
//! (`docs/testing/gpu-tolerance/reference-cache.md`, "The reference cache").
//!
//! The CPU reference is bit-identical across systems, tiers and thread counts, so one commit's
//! reference is the same for every GPU, lane width and tuning mode that is held to it. This
//! module stores each reference run once and serves it to every later gate run that asks the same
//! question of the same code and weights.
//!
//! # The danger
//!
//! A stale entry serving as the oracle: the reference's code or inputs change, the key does not,
//! and a test passes or fails against an old answer. Everything here is built against that:
//!
//! - **The key is everything the run depends on.** The code fingerprint `build.rs` hashes over
//!   the sources, manifests and lockfile of every crate the reference runs (less the sources of
//!   `fingerprint::EXCLUDED`, which only judge a finished run: the fingerprint covers what
//!   computes the reference, and a source in doubt stays in), and the compiler, target, profile,
//!   `CARGO_CFG_*` values, `infr-llama`'s own `CARGO_FEATURE_*` flags and compiler flags, names the
//!   generation directory; its marker holds the fingerprint whole and an open with any other is
//!   refused. Within it, each entry's key is stored verbatim and compared on read
//!   ([`infr_core::kernel_cache::unseal`]): a content hash of every model shard's bytes; the
//!   prompt's length and a SHA-256 of its ids, the step count, the prefill head, how each next
//!   token is picked (the forced tokens as a length and digest too) and a digest of any forced
//!   routing; every path of the engine configuration as text; the architecture and OS; for an
//!   emulated reference ([`Emulated`]), a digest of its table and its graph shape. A
//!   build with no fingerprint (no sibling sources to hash) cannot open a cache at all.
//! - **The library reads no environment.** A caller hands an opened [`RefCache`] to the cached
//!   constructors ([`super::gate::Reference::cached`], [`super::gate::check_cached`]); the plain
//!   reference functions never read one.
//! - **A canary** under [`Mode::On`]: the first reference of an [`Oracle`] served from the cache
//!   is recomputed (the shortest prompt's, for a gate's greedy runs) and compared bit for bit; a
//!   mismatch fails the run and names the entry. It catches a gap in the key or the fingerprint.
//! - **[`Mode::Verify`]** recomputes every lookup and fails on any stored entry that differs, or
//!   that is sealed and does not decode.
//! - **[`Mode::Stored`]** computes nothing: a lookup with no usable stored entry is an error that
//!   names it, and no served entry is canaried, so whoever computed the entries has to.
//!
//! # On disk
//!
//! Under [`RefCache::default_root`], one directory per code fingerprint (a generation), each with a
//! marker naming its fingerprint, a last-used stamp and one file per entry, all in
//! `infr_core::kernel_cache`'s envelope (magic, version, verbatim key, checksum, atomic durable
//! write). A checksum failure deletes the entry; any other mismatch is a miss. So is a sealed entry
//! that does not decode, except under [`Mode::Verify`], which fails on it: the fingerprint says
//! this code wrote it, so it points to a codec bug. Cleanup (`cleanup`) runs once per process when
//! a cache opens, only by the process holding its lock, and deletes nothing it cannot prove its own
//! by name and header, nothing newer than [`Limits::grace`], no symlink and nothing outside its
//! root.

use super::gate::kv_types;
use crate::SeamModel;
use crate::seam::ForcedLogits;
use anyhow::{Context, Result, anyhow, bail, ensure};
use infr_core::kernel_cache::{Rejected, seal, unseal, write_sealed};
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

mod cleanup;
mod codec;
mod query;
mod weights_key;

use cleanup::{
    Kind, cleanup, generations, name_kind, remove_generation_if_bare, remove_owned, stale_by_name,
};
/// The cache's encoding of a run, for whatever else has to keep one bit for bit. It holds what a
/// CPU reference run holds, so a device run's other fields are the caller's to keep.
pub use codec::{decode as decode_run, encode as encode_run};
use codec::{decode, encode, encode_routing, same_bits};
pub use query::{Emulated, Pick, Query};
pub use weights_key::weights_lines;

/// The code fingerprint `build.rs` computed for this build, or `None` when it had no sources to
/// hash.
pub fn fingerprint() -> Option<&'static str> {
    option_env!("INFR_REFCACHE_CODE_FINGERPRINT").filter(|f| !f.is_empty())
}

/// What a cache does on a lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Serve a stored entry (with the canary), compute and store a missing one.
    On,
    /// Always compute, fail on a stored entry that differs or that is sealed and does not decode,
    /// store a missing one.
    Verify,
    /// Always compute and store, never read.
    Refresh,
    /// Serve a stored entry without the canary, and fail where there is no usable one: for a run
    /// that must not spend the CPU's time, after one under [`Mode::On`] made the entries it asks
    /// for. Not every lookup can be made beforehand or stored: one that depends on a GPU run's
    /// answer (its tokens, its precision report, its graph shape) cannot be prepared, and an
    /// emulated run that the table refuses while computing is never stored, so here it is an
    /// error where [`Mode::On`] reports it as not emulated.
    Stored,
}

/// How old an entry or generation may get, and how large the cache, before the cleanup removes
/// it.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// A generation unused this long, and an entry of the current one, is removed.
    pub max_age: Duration,
    /// Past this many bytes of entries, the least recently used go.
    pub size_cap: u64,
    /// Nothing modified more recently than this is deleted: a concurrent run may be using it.
    pub grace: Duration,
}

impl Limits {
    /// What every cache outside the tests runs with; each field's value is its own.
    pub const DEFAULT: Self = Self {
        max_age: Duration::from_secs(3 * 24 * 3600),
        size_cap: 16_000_000_000,
        grace: Duration::from_secs(3600),
    };
}

/// The directory under the user cache directory the cache lives in.
const ROOT_NAME: &str = "tolerance-reference";

/// The first six bytes of every magic here; the seventh names the kind, the eighth its version.
const FAMILY: &[u8; 6] = b"INFRTR";
const ENTRY_MAGIC: [u8; 8] = *b"INFRTRE5";
const MARKER_MAGIC: [u8; 8] = *b"INFRTRG1";
const STAMP_MAGIC: [u8; 8] = *b"INFRTRS1";

const MARKER_NAME: &str = "gen.mark";
const STAMP_NAME: &str = "last-used.stamp";
const LOCK_NAME: &str = "cleanup.lock";
const ENTRY_PREFIX: &str = "e-";
const ENTRY_EXT: &str = "ref";
const GEN_PREFIX: &str = "g-";
/// Hex digits of a generation's directory name: the first half of the SHA-256 of the fingerprint,
/// while the marker inside holds the whole fingerprint, compared on open.
const GEN_HEX: usize = 32;
/// Hex digits of an entry's file name: the whole SHA-256 of its key.
const ENTRY_HEX: usize = 64;

/// An open reference cache: a root directory, this build's generation in it, and what a lookup
/// does. See the module doc.
pub struct RefCache {
    generation: PathBuf,
    mode: Mode,
    log: Box<dyn Fn(&str) + Send + Sync>,
}

impl RefCache {
    /// `<user cache dir>/tolerance-reference`, or `None` when there is no home directory.
    pub fn default_root() -> Option<PathBuf> {
        infr_plat::paths::cache_dir().map(|d| d.join(ROOT_NAME))
    }

    /// Open the cache at `root` for this build's [`fingerprint`]; an error on a build that has
    /// none. `log` gets one line per lookup and one per cleanup that removed anything.
    pub fn open(
        root: &Path,
        mode: Mode,
        log: impl Fn(&str) + Send + Sync + 'static,
    ) -> Result<Self> {
        let fp = fingerprint().ok_or_else(|| {
            anyhow!(
                "this build has no code fingerprint (built without the sibling crates' sources), \
                 so the reference cache cannot tell its entries apart from another build's and \
                 refuses to run"
            )
        })?;
        Self::open_with(root, fp, mode, Limits::DEFAULT, log)
    }

    /// [`open`](Self::open) with the fingerprint and limits given. It exists for the tests, which
    /// inject a fingerprint and limits of their own; anything else must use [`open`](Self::open),
    /// because a fingerprint that is not this build's lets one build's entries serve another's.
    /// The first open of `root` in a process runs the cleanup when it wins the cleanup lock.
    #[doc(hidden)]
    pub fn open_with(
        root: &Path,
        fingerprint: &str,
        mode: Mode,
        limits: Limits,
        log: impl Fn(&str) + Send + Sync + 'static,
    ) -> Result<Self> {
        ensure!(!fingerprint.is_empty(), "an empty code fingerprint");
        std::fs::create_dir_all(root)
            .with_context(|| format!("create the reference cache at {}", root.display()))?;
        if first_open_in_process(root) {
            match infr_plat::lock::FileLock::try_acquire(&root.join(LOCK_NAME)) {
                Ok(Some(_held)) => {
                    let removed = cleanup(root, fingerprint, limits, SystemTime::now());
                    if removed > 0 {
                        log(&format!(
                            "refcache: cleanup removed {removed} files under {}",
                            root.display()
                        ));
                    }
                }
                Ok(None) => {} // another process is cleaning it
                Err(e) => log(&format!(
                    "refcache: no cleanup, the lock at {} could not be taken: {e}",
                    root.display()
                )),
            }
        }
        let generation = root.join(generation_name(fingerprint));
        // Another process's cleanup may remove a generation unused for long between the two
        // steps; the second try makes it again.
        let opened = open_generation(&generation, fingerprint);
        let opened = match opened {
            Err(e) if !is_refusal(&e) => open_generation(&generation, fingerprint),
            other => other,
        };
        opened.with_context(|| format!("open the generation {}", generation.display()))?;
        Ok(Self {
            generation,
            mode,
            log: Box::new(log),
        })
    }

    /// Every entry file of this build's generation, sorted by name.
    pub fn entries(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = std::fs::read_dir(&self.generation)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| matches!(name_kind(p), Some(Kind::Entry)))
            .collect();
        out.sort();
        out
    }

    /// Remove every file and directory under `root` that the cache can prove its own, whatever
    /// its age; the cleanup lock file stays. Returns how many files were removed.
    pub fn clear(root: &Path) -> usize {
        let mut removed = 0;
        let now = SystemTime::now();
        for generation in generations(root) {
            // A temp file proven only by its name may be a write in progress: it goes only once
            // old enough for the cleanup to take it.
            removed += remove_owned(&generation.files, |f| {
                !f.by_name_only || stale_by_name(f, now, Limits::DEFAULT)
            });
            removed += remove_generation_if_bare(&generation, None);
        }
        removed
    }

    fn entry_path(&self, key: &[u8]) -> PathBuf {
        self.generation.join(format!(
            "{ENTRY_PREFIX}{}.{ENTRY_EXT}",
            hex(&Sha256::digest(key))
        ))
    }

    /// The entry stored under `key`, if one is there and whole. A damaged one is deleted; non-
    /// `NotFound` I/O errors, malformed entries, and key mismatches are logged and treated as
    /// misses so the caller safely recomputes the reference. So is a sealed entry that does not
    /// decode, except under [`Mode::Verify`], where it is an error.
    fn read(&self, key: &[u8]) -> Result<Option<ForcedLogits>> {
        let path = self.entry_path(key);
        let data = match std::fs::read(&path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                (self.log)(&format!(
                    "refcache: {} could not be read ({e}), treating as miss",
                    path.display()
                ));
                return Ok(None);
            }
        };
        match unseal(&data, ENTRY_MAGIC, key) {
            Ok(payload) => {
                let run = match decode(payload) {
                    Ok(run) => run,
                    // The fingerprint says this code wrote the entry, so it points to a codec bug,
                    // which `verify` is there to find.
                    Err(e) if self.mode == Mode::Verify => {
                        return Err(e.context(format!(
                            "reference cache verify: the entry {} does not decode",
                            path.display()
                        )));
                    }
                    Err(e) => {
                        (self.log)(&format!(
                            "refcache: {} is malformed, treating as miss: {e:#}",
                            path.display()
                        ));
                        return Ok(None);
                    }
                };
                // The entry's modification time is its last use, which the size cap evicts by.
                // Setting it is a hint for that order only, so a refusal changes nothing else.
                if let Ok(f) = File::options().write(true).open(&path) {
                    let _ = f.set_modified(SystemTime::now());
                }
                Ok(Some(run))
            }
            Err(Rejected::Checksum) => {
                (self.log)(&format!(
                    "refcache: {} failed its checksum and was deleted",
                    path.display()
                ));
                match std::fs::remove_file(&path) {
                    // Another process found the same damaged entry and deleted it first.
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    other => other.with_context(|| {
                        format!("delete the damaged cache entry {}", path.display())
                    })?,
                }
                Ok(None)
            }
            Err(Rejected::Malformed) => {
                (self.log)(&format!(
                    "refcache: {} is malformed, treating as miss",
                    path.display()
                ));
                Ok(None)
            }
            Err(Rejected::Key) => {
                (self.log)(&format!(
                    "refcache: {} had a key mismatch, treating as miss",
                    path.display()
                ));
                Ok(None)
            }
        }
    }

    fn write(&self, key: &[u8], run: &ForcedLogits) -> Result<()> {
        let path = self.entry_path(key);
        write_sealed(&path, &seal(ENTRY_MAGIC, key, &encode(run)?)?)
            .with_context(|| format!("write the reference cache entry {}", path.display()))
    }
}

/// The message of an open refused because the generation's marker names another fingerprint.
const REFUSED: &str = "names another fingerprint";

fn is_refusal(e: &anyhow::Error) -> bool {
    e.to_string().contains(REFUSED)
}

/// Make the generation directory, check or write its marker, and stamp it as used now. A marker
/// holding another fingerprint is a refusal: two fingerprints whose hashes share the directory's
/// name, which must not share entries. A marker of an older layout, or a damaged one, is
/// rewritten.
fn open_generation(generation: &Path, fingerprint: &str) -> Result<()> {
    std::fs::create_dir_all(generation)?;
    let marker = generation.join(MARKER_NAME);
    match std::fs::read(&marker) {
        Ok(d) => match unseal(&d, MARKER_MAGIC, b"") {
            Ok(fp) if fp == fingerprint.as_bytes() => {}
            Ok(_) => bail!("the marker {} {REFUSED}", marker.display()),
            Err(_) => write_sealed(&marker, &seal(MARKER_MAGIC, b"", fingerprint.as_bytes())?)?,
        },
        Err(_) => write_sealed(&marker, &seal(MARKER_MAGIC, b"", fingerprint.as_bytes())?)?,
    }
    let now = unix_secs(SystemTime::now());
    write_sealed(
        &generation.join(STAMP_NAME),
        &seal(STAMP_MAGIC, b"", &now.to_le_bytes())?,
    )?;
    Ok(())
}

/// Whether this is the first open of `root` in this process.
fn first_open_in_process(root: &Path) -> bool {
    static OPENED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());
    let mut opened = OPENED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if opened.iter().any(|p| p == root) {
        return false;
    }
    opened.push(root.to_path_buf());
    true
}

fn generation_name(fingerprint: &str) -> String {
    let h = hex(&Sha256::digest(fingerprint.as_bytes()));
    format!("{GEN_PREFIX}{}", &h[..GEN_HEX])
}

/// A token list as a key writes it: its length and a SHA-256 of its ids. A deep prompt's ids
/// written out would pass the envelope's key limit, and the digest tells two lists apart as
/// surely as the entry's own name does.
fn token_list(t: &[u32]) -> String {
    let bytes: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
    format!("{} {}", t.len(), hex(&Sha256::digest(&bytes)))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unix_secs(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ─── the oracle: a model's reference runs, through the cache ─────────────────────

/// Nanoseconds this process has spent computing CPU reference runs (every [`Oracle`]'s misses and
/// canaries), for a test watchdog that must not count them against a GPU run's deadline.
static REFERENCE_COMPUTE_NANOS: AtomicU64 = AtomicU64::new(0);

/// Time this process has spent computing CPU reference runs so far.
pub fn reference_compute_time() -> Duration {
    Duration::from_nanos(REFERENCE_COMPUTE_NANOS.load(Ordering::Relaxed))
}

/// A model's CPU reference runs, served from a [`RefCache`] when it has one and computed
/// otherwise, with the seconds spent on each.
pub struct Oracle<'a> {
    model: &'a SeamModel,
    /// The cache and the lines of the key that name this model's weights.
    cache: Option<(&'a RefCache, String)>,
    /// Whether a reference served from the cache has been recomputed and compared yet.
    canaried: Cell<bool>,
    /// The same for an emulated reference, whose key and code path are another's.
    canaried_emulated: Cell<bool>,
    /// The time spent hashing the weights, which [`Oracle::new`] does once.
    hashed: Duration,
    computed: Cell<Duration>,
    read: Cell<Duration>,
}

/// Where an [`Oracle`]'s time went, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Seconds {
    /// Hashing the model's weights for the cache key.
    pub hashed: f64,
    /// Computing reference runs: misses, verifies and the canary.
    pub computed: f64,
    /// Reading entries the cache served.
    pub read: f64,
}

impl<'a> Oracle<'a> {
    /// `model`'s oracle; with a cache, its weights are hashed here, once. An error for a model
    /// carrying a planted bug, whose reference is not its file's.
    pub fn new(model: &'a SeamModel, cache: Option<&'a RefCache>) -> Result<Self> {
        let t0 = Instant::now();
        let cache = match cache {
            None => None,
            Some(c) => {
                #[cfg(feature = "mutations")]
                ensure!(
                    model.config().planted.is_none(),
                    "a model with a planted bug is never served from the reference cache"
                );
                Some((
                    c,
                    weights_lines(model.gguf()).context("hash the model's weights")?,
                ))
            }
        };
        Ok(Self {
            model,
            cache,
            canaried: Cell::new(false),
            canaried_emulated: Cell::new(false),
            hashed: t0.elapsed(),
            computed: Cell::new(Duration::ZERO),
            read: Cell::new(Duration::ZERO),
        })
    }

    /// The run `q` asks for. Served from the cache under [`Mode::On`] when stored, the first
    /// such run recomputed and compared bit for bit (the canary), and under [`Mode::Stored`]
    /// served with no canary.
    pub fn run(&self, q: &Query) -> Result<ForcedLogits> {
        let (run, served) = self.lookup(q)?;
        if served && !self.canaried.get() {
            self.canary(q, &run)?;
        }
        Ok(run)
    }

    /// [`run`](Self::run) on the emulated reference `emulated`: its own entries, keyed by the
    /// emulation's table and graph shape, and its own first-served canary.
    pub fn run_emulated(&self, q: &Query, emulated: &Emulated) -> Result<ForcedLogits> {
        let (run, served) = self.lookup_with(q, Some(emulated))?;
        if served && !self.canaried_emulated.get() {
            self.canary_with(q, Some(emulated), &run)?;
        }
        Ok(run)
    }

    /// [`run`](Self::run) without the canary, and whether the run was served from the cache:
    /// for a caller that canaries one of several lookups itself.
    pub(crate) fn lookup(&self, q: &Query) -> Result<(ForcedLogits, bool)> {
        self.lookup_with(q, None)
    }

    fn lookup_with(&self, q: &Query, emulated: Option<&Emulated>) -> Result<(ForcedLogits, bool)> {
        let Some((cache, weights)) = &self.cache else {
            return Ok((self.compute(q, emulated)?, false));
        };
        let key = self.key(weights, q, emulated);
        let name = cache.entry_path(&key);
        let name = name
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into());
        let log = |what: &str, secs: f64| {
            (cache.log)(&format!(
                "refcache {what} {name} ({}) {secs:.2}s",
                q.summary(emulated)
            ))
        };
        if matches!(cache.mode, Mode::On | Mode::Stored) {
            let t0 = Instant::now();
            if let Some(run) = cache.read(&key)? {
                let dt = t0.elapsed();
                self.read.set(self.read.get() + dt);
                log("hit", dt.as_secs_f64());
                return Ok((run, true));
            }
            ensure!(
                cache.mode != Mode::Stored,
                "reference cache: no usable stored entry {} ({}), and this lookup computes none",
                cache.entry_path(&key).display(),
                q.summary(emulated)
            );
        }
        let t0 = Instant::now();
        let run = self.compute(q, emulated)?;
        let dt = t0.elapsed().as_secs_f64();
        if cache.mode == Mode::Verify
            && let Some(stored) = cache.read(&key)?
        {
            ensure!(
                same_bits(&stored, &run)?,
                "reference cache verify: the entry {} ({}) is not what the CPU reference \
                     computes now: a gap in the cache key or the code fingerprint. Clear the \
                     cache (INFR_TOL_REFCACHE=clear) and report it",
                cache.entry_path(&key).display(),
                q.summary(emulated)
            );
            log("verified", dt);
            return Ok((run, false));
        }
        match cache.write(&key, &run) {
            Ok(()) => log("stored", dt),
            Err(e) => log(&format!("miss, not stored ({e:#}):"), dt),
        }
        Ok((run, false))
    }

    /// Recompute `q` and fail unless the result is `served` bit for bit.
    pub(crate) fn canary(&self, q: &Query, served: &ForcedLogits) -> Result<()> {
        self.canary_with(q, None, served)
    }

    fn canary_with(
        &self,
        q: &Query,
        emulated: Option<&Emulated>,
        served: &ForcedLogits,
    ) -> Result<()> {
        match emulated {
            None => self.canaried.set(true),
            Some(_) => self.canaried_emulated.set(true),
        }
        if self
            .cache
            .as_ref()
            .is_some_and(|(c, _)| c.mode == Mode::Stored)
        {
            return Ok(());
        }
        let fresh = self.compute(q, emulated)?;
        let Some((cache, weights)) = &self.cache else {
            return Ok(());
        };
        let entry = cache.entry_path(&self.key(weights, q, emulated));
        ensure!(
            same_bits(served, &fresh)?,
            "reference cache canary: the entry {} ({}) is not what the CPU reference computes \
             now: a gap in the cache key or the code fingerprint. Clear the cache \
             (INFR_TOL_REFCACHE=clear) and report it",
            entry.display(),
            q.summary(emulated)
        );
        (cache.log)(&format!(
            "refcache canary {} ({}): recomputed, bit-identical",
            entry
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into()),
            q.summary(emulated)
        ));
        Ok(())
    }

    /// Where this oracle's time went so far.
    pub fn seconds(&self) -> Seconds {
        Seconds {
            hashed: self.hashed.as_secs_f64(),
            computed: self.computed.get().as_secs_f64(),
            read: self.read.get().as_secs_f64(),
        }
    }

    fn compute(&self, q: &Query, emulated: Option<&Emulated>) -> Result<ForcedLogits> {
        let t0 = Instant::now();
        let run = q
            .compute_with(self.model, emulated)
            .context("cpu reference run");
        let dt = t0.elapsed();
        self.computed.set(self.computed.get() + dt);
        let nanos = u64::try_from(dt.as_nanos()).unwrap_or(u64::MAX);
        REFERENCE_COMPUTE_NANOS.fetch_add(nanos, Ordering::Relaxed);
        run
    }

    /// Everything the run `q` depends on, as text: see the module doc.
    ///
    /// The code fingerprint is not a line of it: it names the generation directory the entry is
    /// in, and that directory's marker holds it whole and refuses any other.
    fn key(&self, weights: &str, q: &Query, emulated: Option<&Emulated>) -> Vec<u8> {
        use std::fmt::Write;
        let mut k = String::new();
        let _ = writeln!(k, "infr tolerance reference");
        let _ = writeln!(
            k,
            "machine {} {}",
            std::env::consts::ARCH,
            std::env::consts::OS
        );
        k.push_str(weights);
        match emulated {
            None => k.push_str("backend cpu-reference\n"),
            Some(e) => k.push_str(&e.key_lines()),
        }
        let _ = writeln!(k, "prompt {}", token_list(q.prompt));
        let _ = writeln!(k, "steps {}", q.steps);
        let _ = writeln!(k, "head {:?}", q.head);
        match q.pick {
            Pick::Greedy => k.push_str("pick greedy\n"),
            Pick::Along(t) => {
                let _ = writeln!(k, "pick along {}", token_list(&t[..q.steps.min(t.len())]));
            }
        }
        match q.route {
            None => k.push_str("route none\n"),
            Some(r) => {
                let mut bytes = Vec::new();
                encode_routing(&mut bytes, r);
                let _ = writeln!(k, "route {}", hex(&Sha256::digest(&bytes)));
            }
        }
        if !q.denoise.is_empty() {
            let mut h = Sha256::new();
            h.update((q.denoise.len() as u64).to_le_bytes());
            for step in q.denoise {
                h.update((step.canvas_tokens.len() as u64).to_le_bytes());
                for &tok in &step.canvas_tokens {
                    h.update(tok.to_le_bytes());
                }
                h.update(step.temp_inv.to_bits().to_le_bytes());
            }
            let _ = writeln!(k, "denoise {} {}", q.denoise.len(), hex(&h.finalize()));
        }
        if let Some(sc) = q.denoise_sc {
            let mut h = Sha256::new();
            for &v in sc {
                h.update(v.to_bits().to_le_bytes());
            }
            let _ = writeln!(k, "denoise-sc {} {}", sc.len(), hex(&h.finalize()));
        }
        let mut ec = (**self.model.engine_config()).clone();
        if let Some((kk, v)) = q.kv {
            kv_types(&mut ec, kk, v);
        }
        k.push_str("config\n");
        for path in crate::EngineConfig::all_paths() {
            match ec.path_value(&path) {
                Some(v) => {
                    let _ = writeln!(k, "{path}={v:?}");
                }
                None => {
                    let _ = writeln!(k, "{path}!");
                }
            }
        }
        // Every field, including any a path does not reach: a difference here can only cost a
        // miss, never serve another configuration's run.
        let _ = writeln!(k, "config-debug {ec:?}");
        k.into_bytes()
    }
}

#[cfg(test)]
mod fingerprint;
#[cfg(test)]
mod tests;
