//! An on-disk cache of the CPU reference the tolerance gate scores against
//! (`docs/plan/17-reference-cache.md`, `docs/testing/gpu-tolerance.md`).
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
//! - **The key is everything the run depends on.** The code fingerprint `build.rs` hashes over the
//!   sources, manifests and lockfile of every crate the reference runs (less the sources of
//!   `fingerprint::EXCLUDED`, which only judge a finished run and whose output no entry stores: the
//!   floor entry stores per-row KLs, so the code that scores rows stays in; the fingerprint covers
//!   what computes the reference, and a source in doubt stays in), and the compiler, target,
//!   profile, `CARGO_CFG_*` values, `infr-llama`'s own `CARGO_FEATURE_*` flags and compiler flags,
//!   names the generation directory; its marker holds the fingerprint whole and an open with any
//!   other is refused. Within it, each entry's key is stored verbatim and compared on read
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
//! - **[`Mode::Verify`]** recomputes every lookup and fails on any stored entry that differs.
//!
//! # On disk
//!
//! Under [`RefCache::default_root`], one directory per code fingerprint (a generation), each with
//! a marker naming its fingerprint, a last-used stamp and one file per entry, all in
//! `infr_core::kernel_cache`'s envelope (magic, version, verbatim key, checksum, atomic durable
//! write). A checksum failure deletes the entry; any other mismatch is a miss. Cleanup
//! (`cleanup`) runs once per process when a cache opens, only by the process holding its lock,
//! and deletes nothing it cannot prove its own by name and header, nothing newer than
//! [`Limits::grace`], no symlink and nothing outside its root.

use super::gate::{argmax, kv_types};
use crate::seam::{ForcedLogits, ForcedOn, GraphShape, PrefillHead, Routing};
use crate::SeamModel;
use anyhow::{anyhow, bail, ensure, Context, Result};
use infr_core::kernel_cache::{
    seal, sealed_header, unseal, write_sealed, Rejected, FORMAT_VERSION, HEADER_LEN,
};
use infr_cpu::emulation::{Emulation, SumOrder};
use infr_gguf::Gguf;
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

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
    /// Always compute, fail on a stored entry that differs, store a missing one.
    Verify,
    /// Always compute and store, never read.
    Refresh,
}

/// How old an entry or generation may get, and how large the cache, before the cleanup removes
/// it.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// A generation unused this long, and an entry of the current one, is removed.
    pub max_age: Duration,
    /// Past this many bytes of entries, the least recently used entries of other generations go;
    /// the current generation is never evicted for size.
    pub size_cap: u64,
    /// Nothing modified more recently than this is deleted: a concurrent run may be using it.
    pub grace: Duration,
}

impl Limits {
    /// What every cache outside the tests runs with; each field's value is its own.
    pub const DEFAULT: Limits = Limits {
        max_age: Duration::from_secs(3 * 24 * 3600),
        size_cap: 16_000_000_000,
        grace: Duration::from_secs(3600),
    };
}

/// The directory under the user cache directory the cache lives in.
const ROOT_NAME: &str = "tolerance-reference";

/// The first six bytes of every magic here; the seventh names the kind, the eighth its version.
const FAMILY: &[u8; 6] = b"INFRTR";
const ENTRY_MAGIC: [u8; 8] = *b"INFRTRE2";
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
                    if let Some(bytes) = current_over_cap(root, fingerprint, limits) {
                        log(&format!(
                            "refcache: the current generation alone holds {bytes} bytes, over the \
                             {} byte cap, and the cap never evicts it: the gate's working set \
                             exceeds the cap, raise `Limits::size_cap`",
                            limits.size_cap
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
        for gen in generations(root) {
            // A temp file proven only by its name may be a write in progress: it goes only once
            // old enough for the cleanup to take it.
            removed += remove_owned(&gen.files, |f| {
                !f.by_name_only || stale_by_name(f, now, Limits::DEFAULT)
            });
            removed += remove_generation_if_bare(&gen, None);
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
    /// misses so the caller safely recomputes the reference.
    fn read(&self, key: &[u8]) -> Result<Option<ForcedLogits>> {
        self.read_with(key, decode)
    }

    /// [`read`](Self::read) for an entry whose payload `decode` reads: a run, or a floor.
    fn read_with<T>(
        &self,
        key: &[u8],
        decode: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<Option<T>> {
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
                // The entry's modification time is its last use, which the size cap evicts other
                // generations by. Setting it is a hint for that order only, so a refusal changes
                // nothing else.
                if let Ok(f) = File::options().write(true).open(&path) {
                    let _ = f.set_modified(SystemTime::now());
                }
                decode(payload)
                    .map(Some)
                    .with_context(|| format!("decode the reference cache entry {}", path.display()))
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
        self.write_payload(key, &encode(run)?)
    }

    /// Store `payload` (a run's or a floor's encoding) under `key`.
    fn write_payload(&self, key: &[u8], payload: &[u8]) -> Result<()> {
        let path = self.entry_path(key);
        write_sealed(&path, &seal(ENTRY_MAGIC, key, payload)?)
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

// ─── what a reference run is, as bytes ───────────────────────────────────────────

/// A [`ForcedLogits`] of the CPU reference in a defined encoding, field by field, little-endian:
/// `vocab`, `prefill_rows`, the chunk starts, the positions, the sequence, the logits' bits, the
/// routing (a tag,
/// then its layers, `n_used`, `n_expert`, ids and scores' bits), the graph shape (`combined_gu`
/// as a byte, then the chunk height behind a tag). An error for a run that built
/// kernels, used the packed int8 dot or reported what its dispatches computed in: the CPU does
/// none of these, and none is read back.
fn encode(f: &ForcedLogits) -> Result<Vec<u8>> {
    ensure!(
        f.kernels.is_empty()
            && !f.i8_dot
            && !f.f16_coopmat
            && f.device_arch.is_none()
            && f.device_driver.is_none()
            && f.precision.is_none(),
        "a run that built kernels, used GPU capabilities or reported its precision is not a CPU \
         reference run"
    );
    let mut out = Vec::with_capacity(f.logits.len() * 4 + f.seq.len() * 4 + 64);
    let u = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
    u(&mut out, f.vocab as u64);
    u(&mut out, f.prefill_rows as u64);
    u(&mut out, f.chunk_starts.len() as u64);
    for &p in &f.chunk_starts {
        u(&mut out, p as u64);
    }
    u(&mut out, f.positions.len() as u64);
    for &p in &f.positions {
        u(&mut out, p as u64);
    }
    u(&mut out, f.seq.len() as u64);
    out.extend(f.seq.iter().flat_map(|t| t.to_le_bytes()));
    u(&mut out, f.logits.len() as u64);
    out.extend(f.logits.iter().flat_map(|x| x.to_bits().to_le_bytes()));
    match &f.routing {
        None => out.push(0),
        Some(r) => {
            out.push(1);
            encode_routing(&mut out, r);
        }
    }
    out.push(f.shape.combined_gu.into());
    match f.shape.ubatch {
        None => out.push(0),
        Some(rows) => {
            out.push(1);
            u(&mut out, rows as u64);
        }
    }
    Ok(out)
}

fn encode_routing(out: &mut Vec<u8>, r: &Routing) {
    let u = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
    u(out, r.layers.len() as u64);
    for &l in &r.layers {
        u(out, l as u64);
    }
    u(out, r.n_used as u64);
    u(out, r.n_expert as u64);
    u(out, r.ids.len() as u64);
    out.extend(r.ids.iter().flat_map(|t| t.to_le_bytes()));
    u(out, r.scores.len() as u64);
    out.extend(r.scores.iter().flat_map(|x| x.to_bits().to_le_bytes()));
}

/// [`encode`]'s inverse. An error for bytes it did not write: a short field, a length past the
/// end, or anything left over.
fn decode(b: &[u8]) -> Result<ForcedLogits> {
    ensure!(
        !b.starts_with(&floor::FLOOR_TAG),
        "a floor entry's payload is not a run"
    );
    let mut r = Reader(b);
    let vocab = r.usize()?;
    let prefill_rows = r.usize()?;
    let n = r.usize()?;
    let chunk_starts = (0..n).map(|_| r.usize()).collect::<Result<_>>()?;
    let n = r.usize()?;
    let positions = (0..n).map(|_| r.usize()).collect::<Result<_>>()?;
    let seq = r.u32s()?;
    let logits = r.f32s()?;
    let routing = match r.take(1)?[0] {
        0 => None,
        1 => {
            let n = r.usize()?;
            let layers = (0..n).map(|_| r.usize()).collect::<Result<_>>()?;
            Some(Routing {
                layers,
                n_used: r.usize()?,
                n_expert: r.usize()?,
                ids: r.u32s()?,
                scores: r.f32s()?,
            })
        }
        t => bail!("routing tag {t}"),
    };
    let combined_gu = match r.take(1)?[0] {
        0 => false,
        1 => true,
        t => bail!("combined_gu byte {t}"),
    };
    let ubatch = match r.take(1)?[0] {
        0 => None,
        1 => Some(r.usize()?),
        t => bail!("ubatch tag {t}"),
    };
    ensure!(r.0.is_empty(), "{} bytes past the end", r.0.len());
    Ok(ForcedLogits {
        positions,
        logits,
        vocab,
        prefill_rows,
        seq,
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        routing,
        chunk_starts,
        precision: None,
        shape: GraphShape {
            combined_gu,
            ubatch,
        },
    })
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "a field runs past the end");
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn usize(&mut self) -> Result<usize> {
        let v = u64::from_le_bytes(self.take(8)?.try_into().unwrap());
        usize::try_from(v).map_err(|_| anyhow!("{v} does not fit a usize"))
    }

    fn words(&mut self) -> Result<impl Iterator<Item = [u8; 4]> + 'a> {
        let n = self.usize()?;
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| anyhow!("a length overflows"))?,
        )?;
        Ok(bytes.as_chunks::<4>().0.iter().copied())
    }

    fn u32s(&mut self) -> Result<Vec<u32>> {
        Ok(self.words()?.map(u32::from_le_bytes).collect())
    }

    fn f32s(&mut self) -> Result<Vec<f32>> {
        Ok(self
            .words()?
            .map(|w| f32::from_bits(u32::from_le_bytes(w)))
            .collect())
    }
}

// ─── the oracle: a model's reference runs, through the cache ─────────────────────

/// How a reference run picks the token it feeds after each decode row.
#[derive(Clone, Copy, Debug)]
pub enum Pick<'a> {
    /// Its own argmax: the reference's greedy run.
    Greedy,
    /// The given tokens, one per step: the reference forced along another run's tokens.
    Along(&'a [u32]),
}

/// The emulated CPU reference of a GPU run (plan 23): the table built from that run's precision
/// report and the graph shape the run had, which the reference has to build for the table to
/// describe its ops. A run through it is a different run than the plain reference's, so its
/// cache key says so.
#[derive(Clone, Debug)]
pub struct Emulated {
    pub emulation: Arc<Emulation>,
    pub shape: GraphShape,
}

impl Emulated {
    /// What an entry's key says of the emulation: a digest of the table's
    /// [`fingerprint`](Emulation::fingerprint) and the graph shape, as key lines.
    fn key_lines(&self) -> String {
        format!(
            "backend cpu-reference-emulated\nemulation {}\nshape {:?}\n",
            hex(&Sha256::digest(self.emulation.fingerprint().as_bytes())),
            self.shape
        )
    }
}

/// One CPU reference run, as [`SeamModel::forced_logits`] takes it on
/// [`ForcedOn::CpuReference`]: the engine configuration the model was loaded with, with the KV
/// format pair `kv` set when given.
#[derive(Clone, Copy, Debug)]
pub struct Query<'a> {
    pub prompt: &'a [u32],
    pub steps: usize,
    pub head: PrefillHead,
    pub pick: Pick<'a>,
    pub route: Option<&'a Routing>,
    pub kv: Option<(&'a str, &'a str)>,
}

impl<'a> Query<'a> {
    /// The greedy run of `steps` tokens after `prompt`, every prefill row scored.
    pub fn greedy(prompt: &'a [u32], steps: usize) -> Self {
        Query {
            prompt,
            steps,
            head: PrefillHead::All,
            pick: Pick::Greedy,
            route: None,
            kv: None,
        }
    }

    /// Forced along `run`'s tokens (its prompt, then the tokens it fed), on `route`'s expert
    /// selections when given.
    pub fn along(
        run: &'a ForcedLogits,
        head: PrefillHead,
        route: Option<&'a Routing>,
        kv: Option<(&'a str, &'a str)>,
    ) -> Self {
        let steps = run.positions.len() - run.prefill_rows;
        let p = run.seq.len() - steps;
        Query {
            prompt: &run.seq[..p],
            steps,
            head,
            pick: Pick::Along(&run.seq[p..]),
            route,
            kv,
        }
    }

    /// The run itself, never through a cache.
    pub fn compute(&self, model: &SeamModel) -> Result<ForcedLogits> {
        self.compute_with(model, None)
    }

    /// [`compute`](Self::compute), on the emulated reference `emulated` when given.
    pub fn compute_with(
        &self,
        model: &SeamModel,
        emulated: Option<&Emulated>,
    ) -> Result<ForcedLogits> {
        if let Pick::Along(t) = self.pick {
            ensure!(
                t.len() >= self.steps,
                "{} tokens to force along for {} steps",
                t.len(),
                self.steps
            );
        }
        let pick = self.pick;
        let edit = |c: &mut crate::EngineConfig| {
            if let Some((k, v)) = self.kv {
                kv_types(c, k, v);
            }
        };
        let next = move |s: usize, row: &[f32]| match pick {
            Pick::Greedy => argmax(row),
            Pick::Along(t) => t[s],
        };
        match emulated {
            None => model.forced_logits(
                ForcedOn::CpuReference,
                edit,
                self.prompt,
                self.steps,
                self.head,
                self.route,
                next,
            ),
            Some(e) => model.forced_logits_emulated(
                e.emulation.clone(),
                e.shape,
                edit,
                self.prompt,
                self.steps,
                self.head,
                self.route,
                next,
            ),
        }
    }

    /// The query in a few words, for the log.
    fn summary(&self, emulated: Option<&Emulated>) -> String {
        format!(
            "{}{} prompt tokens, {} steps, head {:?}, {}, kv {}, {} routing",
            if emulated.is_some() { "emulated, " } else { "" },
            self.prompt.len(),
            self.steps,
            self.head,
            match self.pick {
                Pick::Greedy => "greedy",
                Pick::Along(_) => "forced along given tokens",
            },
            self.kv
                .map_or("default".to_string(), |(k, v)| format!("{k}/{v}")),
            if self.route.is_some() {
                "forced"
            } else {
                "its own"
            },
        )
    }
}

/// `emulation`'s table with its summation order set to `order`, at `shape`.
pub(crate) fn emulated_in(emulation: &Emulation, shape: GraphShape, order: SumOrder) -> Emulated {
    Emulated {
        emulation: Arc::new(emulation.clone().with_sum_order(order)),
        shape,
    }
}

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
    /// The same for a floor of the emulated orders, whose key and code path are another's.
    canaried_floor: Cell<bool>,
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
            canaried_floor: Cell::new(false),
            hashed: t0.elapsed(),
            computed: Cell::new(Duration::ZERO),
            read: Cell::new(Duration::ZERO),
        })
    }

    /// The run `q` asks for. Served from the cache under [`Mode::On`] when stored, the first
    /// such run recomputed and compared bit for bit (the canary).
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

    /// The KL between every pair of the emulated reference's summation `orders` ([`PairKls`]):
    /// what the shadow gate takes its per-row order floor from, and all of the non-Forward
    /// orders it reads, so the cache keeps these numbers and not those runs.
    ///
    /// `forward` is the run of `q` under `emulation` in `orders[0]`, which must be
    /// [`SumOrder::Forward`] (the caller has it from [`run_emulated`](Self::run_emulated), cached
    /// as a run). On a cache hit the other orders are not run at all. On a miss they are computed
    /// and never stored as runs, and the pairs are stored under a key of the same query lines, the
    /// order list and `view order-floor`, the emulation's fingerprint taken at Forward (every
    /// order's table is that one with its order set). Under [`Mode::On`] the first floor served is
    /// recomputed and compared bit for bit; [`Mode::Verify`] recomputes every lookup and fails on a
    /// stored floor that differs; [`Mode::Refresh`] computes and stores, never reads.
    pub fn order_pair_kls(
        &self,
        q: &Query,
        emulation: &Emulation,
        shape: GraphShape,
        orders: &[SumOrder],
        forward: &ForcedLogits,
    ) -> Result<Vec<PairKls>> {
        ensure!(
            orders.len() >= 2 && orders[0] == SumOrder::Forward,
            "a floor takes two orders or more, Forward first"
        );
        let Some((cache, weights)) = &self.cache else {
            return self.compute_floor(q, emulation, shape, orders, forward);
        };
        let at_forward = emulated_in(emulation, shape, SumOrder::Forward);
        let mut key = self.key(weights, q, Some(&at_forward));
        key.extend_from_slice(format!("view order-floor\norders {orders:?}\n").as_bytes());
        let name = cache.entry_path(&key);
        let name = name
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into());
        let log = |what: &str, secs: f64| {
            (cache.log)(&format!(
                "refcache {what} {name} ({}, order floor of {} orders) {secs:.2}s",
                q.summary(Some(&at_forward)),
                orders.len()
            ))
        };
        let read = |key: &[u8]| cache.read_with(key, |b| floor::decode(b, orders));
        if cache.mode == Mode::On {
            let t0 = Instant::now();
            if let Some(served) = read(&key)? {
                let dt = t0.elapsed();
                self.read.set(self.read.get() + dt);
                log("hit", dt.as_secs_f64());
                if !self.canaried_floor.get() {
                    self.canaried_floor.set(true);
                    let t1 = Instant::now();
                    let fresh = self.compute_floor(q, emulation, shape, orders, forward)?;
                    ensure!(
                        floor::same_bits(orders, &served, &fresh)?,
                        "reference cache canary: the entry {} ({}, order floor) is not what the \
                         CPU reference computes now: a gap in the cache key or the code \
                         fingerprint. Clear the cache (INFR_TOL_REFCACHE=clear) and report it",
                        cache.entry_path(&key).display(),
                        q.summary(Some(&at_forward))
                    );
                    log("canary", t1.elapsed().as_secs_f64());
                }
                return Ok(served);
            }
        }
        let t0 = Instant::now();
        let fresh = self.compute_floor(q, emulation, shape, orders, forward)?;
        let dt = t0.elapsed().as_secs_f64();
        if cache.mode == Mode::Verify {
            if let Some(stored) = read(&key)? {
                ensure!(
                    floor::same_bits(orders, &stored, &fresh)?,
                    "reference cache verify: the entry {} ({}, order floor) is not what the CPU \
                     reference computes now: a gap in the cache key or the code fingerprint. \
                     Clear the cache (INFR_TOL_REFCACHE=clear) and report it",
                    cache.entry_path(&key).display(),
                    q.summary(Some(&at_forward))
                );
                log("verified", dt);
                return Ok(fresh);
            }
        }
        match floor::encode(orders, &fresh).and_then(|p| cache.write_payload(&key, &p)) {
            Ok(()) => log("stored", dt),
            Err(e) => log(&format!("miss, not stored ({e:#}):"), dt),
        }
        Ok(fresh)
    }

    /// [`order_pair_kls`](Self::order_pair_kls) computed: every order after Forward run (never
    /// through the cache), and every pair scored.
    fn compute_floor(
        &self,
        q: &Query,
        emulation: &Emulation,
        shape: GraphShape,
        orders: &[SumOrder],
        forward: &ForcedLogits,
    ) -> Result<Vec<PairKls>> {
        let mut others = Vec::with_capacity(orders.len() - 1);
        for &order in &orders[1..] {
            others.push(self.compute(q, Some(&emulated_in(emulation, shape, order)))?);
        }
        let runs: Vec<&ForcedLogits> = std::iter::once(forward).chain(&others).collect();
        floor::pair_kls(&runs, orders)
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
        if cache.mode == Mode::On {
            let t0 = Instant::now();
            if let Some(run) = cache.read(&key)? {
                let dt = t0.elapsed();
                self.read.set(self.read.get() + dt);
                log("hit", dt.as_secs_f64());
                return Ok((run, true));
            }
        }
        let t0 = Instant::now();
        let run = self.compute(q, emulated)?;
        let dt = t0.elapsed().as_secs_f64();
        if cache.mode == Mode::Verify {
            if let Some(stored) = cache.read(&key)? {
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
        let mut ec = (**self.model.engine_config()).clone();
        if let Some((kk, v)) = q.kv {
            kv_types(&mut ec, kk, v);
        }
        k.push_str("config\n");
        for path in crate::EngineConfig::all_paths() {
            match ec.get_path(&path) {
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

/// Whether two runs are the same, bit for bit, in every field the cache stores.
fn same_bits(a: &ForcedLogits, b: &ForcedLogits) -> Result<bool> {
    Ok(encode(a)? == encode(b)?)
}

/// The key lines of `g`'s weights: one per shard of its file (its index, length and a SHA-256
/// over its bytes), and for a Hugging Face directory the lines of the side files beside the
/// shards ([`side_file_lines`]). A GGUF's key is its shards' lines alone.
fn weights_lines(g: &Gguf) -> Result<String> {
    let mut out = String::new();
    for (i, shard) in g.shard_handles().iter().enumerate() {
        let len = shard.stamp.len;
        let digest =
            hash_file(shard.file, len).with_context(|| format!("read {}", shard.path.display()))?;
        out.push_str(&format!("shard {i} {len} {}\n", hex(&digest)));
    }
    if let Some(dir) = g.hf_dir() {
        out.push_str(&side_file_lines(dir)?);
    }
    Ok(out)
}

/// One key line per file of the model directory `dir` that decides what the model computes or how
/// its text becomes tokens ([`infr_gguf::hf_layout::IDENTITY_FILES`], and the named chat
/// templates beside the template file): its name, length and SHA-256, or `absent`. The weights
/// alone do not name a model: the same shards under another `config.json` (a rope or norm
/// setting, the head count) or another tokenizer compute other logits from the same bytes.
fn side_file_lines(dir: &Path) -> Result<String> {
    use infr_gguf::hf_layout::{IDENTITY_FILES, NAMED_TEMPLATES_DIR};
    let mut names: Vec<String> = IDENTITY_FILES.iter().map(|n| n.to_string()).collect();
    if let Ok(entries) = std::fs::read_dir(dir.join(NAMED_TEMPLATES_DIR)) {
        let mut named: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().is_file())
            .map(|e| format!("{NAMED_TEMPLATES_DIR}/{}", e.file_name().to_string_lossy()))
            .collect();
        named.sort();
        names.extend(named);
    }
    let mut out = String::new();
    for name in names {
        let path = dir.join(&name);
        match std::fs::read(&path) {
            Ok(bytes) => out.push_str(&format!(
                "side {name} {} {}\n",
                bytes.len(),
                hex(&Sha256::digest(&bytes))
            )),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                out.push_str(&format!("side {name} absent\n"))
            }
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        }
    }
    Ok(out)
}

/// The bytes a chunk of [`hash_file`] covers.
const HASH_CHUNK: u64 = 16 << 20;

/// SHA-256 over the length and the SHA-256 of each [`HASH_CHUNK`] of `file`'s first `len`
/// bytes, the chunks hashed in parallel.
fn hash_file(file: &File, len: u64) -> std::io::Result<[u8; 32]> {
    use rayon::prelude::*;
    let chunks = len.div_ceil(HASH_CHUNK);
    let digests: Vec<[u8; 32]> = (0..chunks)
        .into_par_iter()
        .map_init(Vec::new, |buf, i| {
            let off = i * HASH_CHUNK;
            buf.resize((len - off).min(HASH_CHUNK) as usize, 0);
            infr_plat::fileio::read_exact_at(file, buf, off)?;
            Ok(Sha256::digest(&buf[..]).into())
        })
        .collect::<std::io::Result<_>>()?;
    let mut h = Sha256::new();
    h.update(len.to_le_bytes());
    for d in digests {
        h.update(d);
    }
    Ok(h.finalize().into())
}

// ─── cleanup ─────────────────────────────────────────────────────────────────────

/// What a file of the cache is, by its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Entry,
    Marker,
    Stamp,
    /// A write in progress, or one a dead writer left: `<stem>.tmp.<pid>.<seq>`, the temp name
    /// [`write_sealed`] gives, of a file of the kind inside.
    Temp(&'static Kind),
}

impl Kind {
    fn magic(self) -> [u8; 8] {
        match self {
            Kind::Entry => ENTRY_MAGIC,
            Kind::Marker => MARKER_MAGIC,
            Kind::Stamp => STAMP_MAGIC,
            Kind::Temp(k) => k.magic(),
        }
    }
}

fn is_hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The kind of cache file `path` names, by its name alone.
fn name_kind(path: &Path) -> Option<Kind> {
    let name = path.file_name()?.to_str()?;
    let entry_stem = |s: &str| {
        s.strip_prefix(ENTRY_PREFIX)
            .is_some_and(|h| is_hex(h, ENTRY_HEX))
    };
    if let Some((stem, rest)) = name.split_once(".tmp.") {
        let (pid, seq) = rest.split_once('.')?;
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(pid) || !digits(seq) {
            return None;
        }
        let stem_of = |file: &str| file.rsplit_once('.').map_or(file, |(s, _)| s).to_string();
        return if entry_stem(stem) {
            Some(Kind::Temp(&Kind::Entry))
        } else if stem == stem_of(MARKER_NAME) {
            Some(Kind::Temp(&Kind::Marker))
        } else if stem == stem_of(STAMP_NAME) {
            Some(Kind::Temp(&Kind::Stamp))
        } else {
            None
        };
    }
    match name {
        MARKER_NAME => Some(Kind::Marker),
        STAMP_NAME => Some(Kind::Stamp),
        _ => name
            .strip_suffix(&format!(".{ENTRY_EXT}"))
            .filter(|s| entry_stem(s))
            .map(|_| Kind::Entry),
    }
}

/// A file the cache can prove its own: its name is one the cache gives, it is a regular file and
/// not a symlink, and its header carries a magic of the cache's family for that kind.
#[derive(Debug)]
struct Owned {
    path: PathBuf,
    kind: Kind,
    bytes: u64,
    modified: SystemTime,
    /// The header is the current magic and envelope version, not an older layout's.
    current: bool,
    /// A temp file whose header is not the cache's (a writer that died before writing it): its
    /// name is the only proof, which [`stale_by_name`] accepts only once it is old.
    by_name_only: bool,
}

/// Whether a file proven only by its name is old enough to delete: past the grace period and the
/// age limit, long after any writer that could still be filling it.
fn stale_by_name(f: &Owned, now: SystemTime, limits: Limits) -> bool {
    older_than(f, now, limits.grace) && older_than(f, now, limits.max_age)
}

fn own_file(path: &Path) -> Option<Owned> {
    let kind = name_kind(path)?;
    let md = std::fs::symlink_metadata(path).ok()?;
    if !md.file_type().is_file() {
        return None;
    }
    let mut head = Vec::with_capacity(HEADER_LEN);
    File::open(path)
        .ok()?
        .take(HEADER_LEN as u64)
        .read_to_end(&mut head)
        .ok()?;
    let want = kind.magic();
    let header = sealed_header(&head).filter(|(magic, _)| {
        magic[..FAMILY.len()] == FAMILY[..] && magic[FAMILY.len()] == want[FAMILY.len()]
    });
    let (current, by_name_only) = match header {
        Some((magic, version)) => (magic == want && version == FORMAT_VERSION, false),
        None if matches!(kind, Kind::Temp(_)) => (true, true),
        None => return None,
    };
    Some(Owned {
        path: path.to_path_buf(),
        kind,
        bytes: md.len(),
        modified: md.modified().ok()?,
        current,
        by_name_only,
    })
}

/// A generation directory the cache can prove its own: a directory (not a symlink) named as the
/// cache names them, holding a marker of its own; with every file of its own in it.
struct Generation {
    dir: PathBuf,
    name: String,
    files: Vec<Owned>,
    /// When it was last opened: its stamp's time, or else its marker's modification time.
    last_used: SystemTime,
}

fn generations(root: &Path) -> Vec<Generation> {
    let Ok(dirs) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in dirs.flatten() {
        let dir = e.path();
        let Some(name) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !name
            .strip_prefix(GEN_PREFIX)
            .is_some_and(|h| is_hex(h, GEN_HEX))
        {
            continue;
        }
        if !std::fs::symlink_metadata(&dir).is_ok_and(|m| m.file_type().is_dir()) {
            continue;
        }
        let Some(marker) = own_file(&dir.join(MARKER_NAME)) else {
            continue;
        };
        let files: Vec<Owned> = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|f| own_file(&f.path()))
            .collect();
        let stamped = std::fs::read(dir.join(STAMP_NAME)).ok().and_then(|d| {
            let secs = unseal(&d, STAMP_MAGIC, b"").ok()?.try_into().ok()?;
            Some(SystemTime::UNIX_EPOCH + Duration::from_secs(u64::from_le_bytes(secs)))
        });
        out.push(Generation {
            dir,
            name,
            last_used: stamped.unwrap_or(marker.modified),
            files,
        });
    }
    out
}

/// Remove each of `files` that `pick` accepts, one by one; the count removed.
fn remove_owned<'a>(
    files: impl IntoIterator<Item = &'a Owned>,
    pick: impl Fn(&Owned) -> bool,
) -> usize {
    files
        .into_iter()
        .filter(|f| f.kind != Kind::Marker && pick(f))
        .filter(|f| std::fs::remove_file(&f.path).is_ok())
        .count()
}

/// Remove `gen`'s marker and directory once nothing else is left in it, the marker only when
/// older than `grace` (`None`: whatever its age); the count of files removed.
fn remove_generation_if_bare(gen: &Generation, grace: Option<(SystemTime, Duration)>) -> usize {
    remove_generation_if_bare_with(gen, grace, || {})
}

fn remove_generation_if_bare_with(
    gen: &Generation,
    grace: Option<(SystemTime, Duration)>,
    before_rmdir: impl FnOnce(),
) -> usize {
    let left: Vec<PathBuf> = std::fs::read_dir(&gen.dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    let marker = gen.dir.join(MARKER_NAME);
    if left.iter().any(|p| *p != marker) {
        return 0;
    }
    let Some(m) = own_file(&marker) else {
        return 0;
    };
    if grace.is_some_and(|(now, g)| !older_than(&m, now, g)) {
        return 0;
    }
    let Ok(marker_bytes) = std::fs::read(&marker) else {
        return 0;
    };
    if std::fs::remove_file(&marker).is_err() {
        return 0;
    }
    before_rmdir();
    // Only an empty directory goes: `remove_dir` refuses any other. If a concurrent writer landed
    // a file here between the directory scan and `remove_dir`, restore the marker so the
    // generation stays identifiable to later `cleanup` and `clear` passes instead of becoming an
    // unowned orphan on disk.
    match std::fs::remove_dir(&gen.dir) {
        Ok(()) => 1,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 1,
        Err(_) => {
            if !marker.exists() {
                let _ = write_sealed(&marker, &marker_bytes);
            }
            0
        }
    }
}

fn older_than(f: &Owned, now: SystemTime, age: Duration) -> bool {
    now.duration_since(f.modified).is_ok_and(|d| d > age)
}

/// The cache's cleanup at `root` for the generation of `fingerprint`, as of `now`, each step
/// deleting only files [`own_file`] proves the cache's and that are older than `limits.grace`:
///
/// 1. A generation other than the current one, unused for longer than `limits.max_age`, is
///    removed: its files one by one, then its marker and directory when nothing else is left.
/// 2. Entries of the current generation (and temp files a dead writer left) unused that long are
///    removed.
/// 3. While the entries of every generation take more than `limits.size_cap` bytes, the least
///    recently used entry of another generation is removed. The current generation is never
///    evicted for size, so a run never loses what it has stored or read: rule 2 bounds it, and
///    the open logs a line when it alone is over the cap.
/// 4. Files of an older magic or envelope version are removed.
///
/// Returns how many files were removed.
pub(crate) fn cleanup(root: &Path, fingerprint: &str, limits: Limits, now: SystemTime) -> usize {
    let current = generation_name(fingerprint);
    let fresh = |f: &Owned| !older_than(f, now, limits.grace);
    // Whether a step may delete `f` at all: never within the grace period, and a file proven
    // only by its name only once it is stale.
    let deletable = |f: &Owned| !fresh(f) && (!f.by_name_only || stale_by_name(f, now, limits));
    let mut removed = 0;
    // Rule 4 first, so an old layout never counts against the cap.
    for gen in generations(root) {
        removed += remove_owned(&gen.files, |f| !f.current && deletable(f));
    }
    for gen in generations(root) {
        let unused = now
            .duration_since(gen.last_used)
            .is_ok_and(|d| d > limits.max_age);
        if gen.name != current && unused {
            removed += remove_owned(&gen.files, deletable);
            removed += remove_generation_if_bare(&gen, Some((now, limits.grace)));
        } else if gen.name == current {
            removed += remove_owned(&gen.files, |f| {
                matches!(f.kind, Kind::Entry | Kind::Temp(_))
                    && older_than(f, now, limits.max_age)
                    && deletable(f)
            });
        }
    }
    let gens = generations(root);
    let mut total: u64 = gens.iter().map(entry_bytes).sum();
    // Only another generation's entries are evicted for size: the current generation is what a
    // run in progress reads and writes, and rule 2 is what bounds it.
    let mut pool: Vec<&Owned> = gens
        .iter()
        .filter(|g| g.name != current)
        .flat_map(|g| &g.files)
        .filter(|f| matches!(f.kind, Kind::Entry | Kind::Temp(_)))
        .collect();
    pool.sort_by_key(|f| f.modified);
    for f in pool {
        if total <= limits.size_cap || fresh(f) {
            break;
        }
        if !deletable(f) {
            continue;
        }
        if std::fs::remove_file(&f.path).is_ok() {
            total -= f.bytes;
            removed += 1;
        }
    }
    removed
}

/// The bytes the current generation's entries take, when they alone are over `limits.size_cap`:
/// what the size cap leaves in place (it evicts only other generations), so the cap is smaller
/// than the working set of the runs that fill this generation.
fn current_over_cap(root: &Path, fingerprint: &str, limits: Limits) -> Option<u64> {
    let current = generation_name(fingerprint);
    let bytes: u64 = generations(root)
        .iter()
        .filter(|g| g.name == current)
        .map(entry_bytes)
        .sum();
    (bytes > limits.size_cap).then_some(bytes)
}

/// The bytes a generation's entries (and the temp files of writers in progress) take.
fn entry_bytes(g: &Generation) -> u64 {
    g.files
        .iter()
        .filter(|f| matches!(f.kind, Kind::Entry | Kind::Temp(_)))
        .map(|f| f.bytes)
        .sum()
}

mod floor;
pub use floor::PairKls;

#[cfg(test)]
mod fingerprint;
#[cfg(test)]
mod tests;
