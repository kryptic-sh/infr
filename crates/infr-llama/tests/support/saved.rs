//! A run of the gate's device half, saved so that it can be scored without the card: one sealed
//! file per answer, and a manifest, written last, that lists them or says why the case was
//! skipped. A case without a manifest does not exist.
//!
//! [`Recorder`] is the device that saves what another answers, and [`Saved`] the device that
//! answers from what was saved.

use anyhow::{Context, Result, anyhow, bail, ensure};
use infr_core::kernel_cache::{seal, unseal, write_sealed};
use infr_llama::seam::{ForcedLogits, GreedyTail};
use infr_llama::tolerance::gate::{self, CtxCall, Device, DriverCall, ForcedCall, TailCall};
use infr_plat::lock::FileLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[path = "saved/answer.rs"]
mod answer;
use answer::{
    Answer, ctx_call, driver_call, forced_call, join_run, join_tail, split_run, split_tail,
    tail_call,
};
#[path = "saved/cleanup.rs"]
mod cleanup;
pub use super::forced::step::{NAME_MAX_BYTES, check_name};
pub use cleanup::being_removed;
use cleanup::{
    EXT, FAILED, MANIFEST, REMOVAL_PAUSE, REMOVAL_TRIES, bytes_under, refuse_unless_dir,
    remove_case, stored_dirs,
};
pub use cleanup::{FAILED_KEEP, sweep};
#[path = "saved/identity.rs"]
mod identity;
pub use identity::{Card, Identity, binary_hash, engine_line};

const RECORD_MAGIC: [u8; 8] = *b"INFRTRN1";
const MANIFEST_MAGIC: [u8; 8] = *b"INFRTRM2";
const FAILED_MAGIC: [u8; 8] = *b"INFRTRF1";

/// What all saved runs together may hold. A save past it is refused; nothing is evicted.
/// Writers running together each measure before they write, and so can pass it by about one
/// record each.
pub const MAX_BYTES: u64 = 24 << 30;
/// What a manifest may hold: far past what the prompts and calls of a case come to, and a size
/// that is safe to read whole. A longer file is refused unread.
pub const MANIFEST_MAX_BYTES: u64 = 64 << 20;
/// The directory of the cases' lock files, beside the runs: no run's name starts with `.`.
const LOCKS: &str = ".locks";
/// How long a removal before a new run waits for the case's lock before it is refused: long
/// enough for a sweep looking at the case. After a holder that finishes within it, the removal
/// goes on as for a run started just after it.
const SWEEP_WAIT: Duration = Duration::from_secs(1);

/// The file whose lock is the case's. It lies outside the directories a removal takes, and is
/// never deleted: a process could then still hold the deleted file's lock while another makes
/// the name again and locks the new one, both holding the case.
fn lock_file(root: &Path, run: &str, case: &str) -> Result<PathBuf> {
    let locks = root.join(LOCKS);
    refuse_unless_dir(&locks)?;
    std::fs::create_dir_all(&locks).with_context(|| format!("make {}", locks.display()))?;
    // `+` is in no name, so two cases never share a file.
    Ok(locks.join(format!("{run}+{case}.lock")))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    identity: Identity,
    card: Card,
    /// For a reader: [`Identity::binary`] is what is compared.
    commit: String,
    outcome: Outcome,
}

#[derive(Serialize, Deserialize)]
enum Outcome {
    Skipped(String),
    /// The answers in the order they were given; the file of each is named by its place.
    Recorded(Vec<Entry>),
}

#[derive(Serialize, Deserialize)]
struct Entry {
    call: String,
    /// The file's length, held to before the file is read.
    bytes: u64,
    sha256: String,
}

/// The length of the file at `path`, or `None` where there is none: one that cannot be looked at
/// is an error and not an absent one.
fn file_len(path: &Path) -> Result<Option<u64>> {
    match std::fs::metadata(path) {
        Ok(found) if found.is_file() => Ok(Some(found.len())),
        Err(e) if e.kind() != ErrorKind::NotFound => {
            Err(e).with_context(|| format!("look at {}", path.display()))
        }
        _ => Ok(None),
    }
}

/// The manifest at `path`, read only where it is no longer than `cap`; `None` without one.
fn read_manifest(path: &Path, cap: u64) -> Result<Option<Vec<u8>>> {
    let Some(bytes) = file_len(path)? else {
        return Ok(None);
    };
    ensure!(
        bytes <= cap,
        "{} holds {bytes} bytes, past the {cap} a manifest may",
        path.display()
    );
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(Some(data))
}

fn record_file(place: usize) -> String {
    format!("record-{place:05}.{EXT}")
}

/// One case's directory in one named run.
pub struct Store {
    /// Resolved, so that a root that is a link is counted and swept as what it names.
    root: PathBuf,
    run: String,
    case: String,
    cap: u64,
    manifest_cap: u64,
}

/// A case while this process holds it: every read, write and removal of it is made under one.
/// A process must not lock a case it already holds: the second lock waits for the first, or is
/// refused, as another process's would.
pub struct Held {
    dir: PathBuf,
    manifest_cap: u64,
    _lock: FileLock,
}

impl Held {
    /// Remove what was saved of the case: after a passing score, and before a new run.
    pub fn remove(&self) -> Result<()> {
        remove_case(&self.dir)
    }

    /// Mark the case as having failed its scoring, which keeps it for [`FAILED_KEEP`].
    pub fn keep_failed(&self) -> Result<()> {
        let sealed = seal(FAILED_MAGIC, b"", b"")?;
        write_sealed(&self.dir.join(FAILED), &sealed)
            .with_context(|| format!("mark {} as failed", self.dir.display()))
    }

    fn refuse_links(&self) -> Result<()> {
        if let Some(run) = self.dir.parent() {
            refuse_unless_dir(run)?;
        }
        refuse_unless_dir(&self.dir)
    }

    /// Empty the case and make its directory.
    fn begin(&self) -> Result<()> {
        self.remove()?;
        let mut tries = 0;
        loop {
            self.refuse_links()?;
            match std::fs::create_dir_all(&self.dir) {
                Ok(()) => return Ok(()),
                // Another case's removal takes the run's directory from under this one.
                Err(e) if being_removed(&e) && tries < REMOVAL_TRIES => {
                    tries += 1;
                    std::thread::sleep(REMOVAL_PAUSE);
                }
                Err(e) => return Err(e).with_context(|| format!("make {}", self.dir.display())),
            }
        }
    }

    fn write_manifest(
        &self,
        identity: Identity,
        card: Card,
        commit: &str,
        outcome: Outcome,
    ) -> Result<()> {
        let manifest = Manifest {
            identity,
            card,
            commit: commit.to_string(),
            outcome,
        };
        let sealed = seal(MANIFEST_MAGIC, b"", &serde_json::to_vec(&manifest)?)?;
        ensure!(
            sealed.len() as u64 <= self.manifest_cap,
            "the manifest of {} would hold {} bytes, past the {} a manifest may",
            self.dir.display(),
            sealed.len(),
            self.manifest_cap
        );
        write_sealed(&self.dir.join(MANIFEST), &sealed)
            .with_context(|| format!("write the manifest of {}", self.dir.display()))
    }
}

impl Store {
    pub fn new(root: &Path, run: &str, case: &str) -> Result<Self> {
        check_name(run)?;
        check_name(case)?;
        std::fs::create_dir_all(root).with_context(|| format!("make {}", root.display()))?;
        Ok(Self {
            root: root
                .canonicalize()
                .with_context(|| format!("resolve {}", root.display()))?,
            run: run.to_string(),
            case: case.to_string(),
            cap: MAX_BYTES,
            manifest_cap: MANIFEST_MAX_BYTES,
        })
    }

    /// [`Self::new`]'s store under another size cap than [`MAX_BYTES`].
    pub fn capped(mut self, cap: u64) -> Self {
        self.cap = cap;
        self
    }

    /// [`Self::new`]'s store under another manifest cap than [`MANIFEST_MAX_BYTES`].
    pub fn manifest_capped(mut self, cap: u64) -> Self {
        self.manifest_cap = cap;
        self
    }

    pub fn dir(&self) -> PathBuf {
        self.root.join(&self.run).join(&self.case)
    }

    /// The names of the cases the run holds, a failed one marked.
    pub fn cases(&self) -> Result<Vec<String>> {
        let mut names: Vec<String> = stored_dirs(&self.root.join(&self.run))?
            .into_iter()
            .map(|(name, dir)| match dir.join(FAILED).is_file() {
                true => format!("{name} (failed)"),
                false => name,
            })
            .collect();
        names.sort();
        Ok(names)
    }

    fn held(&self, lock: FileLock) -> Held {
        Held {
            dir: self.dir(),
            manifest_cap: self.manifest_cap,
            _lock: lock,
        }
    }

    /// Hold the case, waiting for whoever holds it and saying so first.
    pub fn lock(&self) -> Result<Held> {
        if let Some(held) = self.try_lock()? {
            return Ok(held);
        }
        let file = lock_file(&self.root, &self.run, &self.case)?;
        eprintln!(
            "waiting for the saved run {}/{}, held through {}",
            self.run,
            self.case,
            file.display()
        );
        let lock = FileLock::acquire(&file).with_context(|| format!("lock {}", file.display()))?;
        Ok(self.held(lock))
    }

    /// [`Self::lock`], or `None` where another holds the case.
    pub fn try_lock(&self) -> Result<Option<Held>> {
        let file = lock_file(&self.root, &self.run, &self.case)?;
        let lock =
            FileLock::try_acquire(&file).with_context(|| format!("lock {}", file.display()))?;
        Ok(lock.map(|lock| self.held(lock)))
    }

    /// The case for a new run of it, refused where another still holds it after
    /// [`SWEEP_WAIT`]: waiting on would hold the card idle behind a scorer, or empty the run a
    /// recorder is about to finish. After a holder that finishes within that time, this goes on
    /// as a run started just after it would.
    fn lock_for_run(&self) -> Result<Held> {
        let file = lock_file(&self.root, &self.run, &self.case)?;
        let asked = Instant::now();
        match FileLock::acquire_unless(&file, || asked.elapsed() >= SWEEP_WAIT) {
            Ok(lock) => Ok(self.held(lock)),
            Err(e) if e.kind() == ErrorKind::Interrupted => bail!(
                "the saved run {}/{} is being recorded or scored by another process: use another \
                 name or wait",
                self.run,
                self.case
            ),
            Err(e) => Err(e).with_context(|| format!("lock {}", file.display())),
        }
    }

    /// Start saving what `device` answers as the case `held`, which [`Self::discard`] gave.
    pub fn record<'a>(&'a self, held: Held, device: &'a dyn Device) -> Result<Recorder<'a>> {
        held.begin()?;
        Ok(Recorder {
            store: self,
            held,
            device,
            entries: RefCell::new(Vec::new()),
            broken: Cell::new(false),
        })
    }

    /// Remove what is saved of the case, saying so where no `score` has judged it, and hold the
    /// case. `run` does this before anything can end it, since an older case left there would be
    /// scored as its result, and keeps the hold until it ends, so that no other run of the name
    /// saves one meanwhile.
    pub fn discard(&self) -> Result<Held> {
        let held = self.lock_for_run()?;
        if let Some(line) = self.removes(&held) {
            eprintln!("{line}");
        }
        held.remove()?;
        Ok(held)
    }

    /// Save as the case `held` that the run skipped it, and why.
    pub fn skip(
        &self,
        held: Held,
        identity: Identity,
        card: Card,
        commit: &str,
        why: &str,
    ) -> Result<()> {
        held.begin()?;
        held.write_manifest(identity, card, commit, Outcome::Skipped(why.to_string()))
    }

    /// The line to print before what is saved of the case is removed, where no `score` has
    /// judged it: it may be another card's.
    pub fn removes(&self, held: &Held) -> Option<String> {
        if held.dir.join(FAILED).is_file() {
            return None;
        }
        let manifest = read_manifest(&held.dir.join(MANIFEST), self.manifest_cap);
        if matches!(manifest, Ok(None)) {
            return None;
        }
        let card = manifest
            .ok()
            .flatten()
            .and_then(|data| {
                let payload = unseal(&data, MANIFEST_MAGIC, b"").ok()?;
                serde_json::from_slice::<Manifest>(payload).ok()
            })
            .map_or_else(
                || "a card its damaged manifest does not say".to_string(),
                |manifest| manifest.card.name,
            );
        Some(format!(
            "note: removing the saved case {}/{}, which was made on {card} and not scored",
            self.run, self.case
        ))
    }

    /// The saved case, for a scorer that is `identity` and was asked for the device `asked`.
    /// The case stays held until what is returned drops.
    pub fn load(&self, identity: &Identity, asked: Option<&str>) -> Result<Loaded> {
        let held = self.lock()?;
        held.refuse_links()?;
        let dir = held.dir.display();
        let data = read_manifest(&held.dir.join(MANIFEST), self.manifest_cap)?
            .with_context(|| format!("no saved run at {dir}: the `run` step has to make it"))?;
        let payload = unseal(&data, MANIFEST_MAGIC, b"")
            .map_err(|e| anyhow!("the manifest of {dir} is damaged ({e:?})"))?;
        let manifest: Manifest = serde_json::from_slice(payload)
            .with_context(|| format!("read the manifest of {dir}"))?;
        let differing = manifest.identity.differing(identity);
        ensure!(
            differing.is_empty(),
            "the saved run at {dir} (commit {}) was made with another {}",
            manifest.commit,
            differing.join(", ")
        );
        manifest.card.check_asked(asked)?;
        let card = manifest.card;
        let entries = match manifest.outcome {
            Outcome::Skipped(why) => return Ok(Loaded::Skipped { card, why, held }),
            Outcome::Recorded(entries) => entries,
        };
        let mut left: HashMap<_, VecDeque<_>> = HashMap::new();
        for (place, entry) in entries.into_iter().enumerate() {
            let file = held.dir.join(record_file(place));
            let bytes =
                file_len(&file)?.with_context(|| format!("{} is missing", file.display()))?;
            ensure!(
                bytes == entry.bytes,
                "{} holds {bytes} bytes where the run saved {}",
                file.display(),
                entry.bytes
            );
            left.entry(entry.call)
                .or_default()
                .push_back((place, entry.sha256));
        }
        Ok(Loaded::Ready(Saved {
            held,
            card,
            left: RefCell::new(left),
        }))
    }
}

/// The device that saves what another one answers.
pub struct Recorder<'a> {
    store: &'a Store,
    held: Held,
    device: &'a dyn Device,
    entries: RefCell<Vec<Entry>>,
    /// An answer failed or could not be saved, so there is no whole run to list.
    broken: Cell<bool>,
}

impl Recorder<'_> {
    /// `answered`, and a run that is no longer whole where it is an error.
    fn noted<T>(&self, answered: Result<T>) -> Result<T> {
        if answered.is_err() {
            self.broken.set(true);
        }
        answered
    }

    fn keep(&self, call: String, answer: &Answer, numbers: &[u8]) -> Result<()> {
        ensure!(
            !self.broken.get(),
            "an earlier answer of this run was not saved"
        );
        let meta = serde_json::to_vec(answer)?;
        let mut payload = Vec::with_capacity(8 + meta.len() + numbers.len());
        payload.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        payload.extend_from_slice(&meta);
        payload.extend_from_slice(numbers);
        let sealed = seal(RECORD_MAGIC, call.as_bytes(), &payload)?;
        // Measured each time: other cases are saved and removed beside this one.
        let after = bytes_under(&self.store.root)?.saturating_add(sealed.len() as u64);
        if after > self.store.cap {
            let refused = format!(
                "saving `{call}` would take the saved runs under {} past {} bytes: score or \
                 remove one",
                self.store.root.display(),
                self.store.cap
            );
            match self.held.remove() {
                Ok(()) => bail!("{refused}"),
                Err(e) => bail!("{refused}; and removing what it had saved failed: {e:#}"),
            }
        }
        let mut entries = self.entries.borrow_mut();
        let file = self.held.dir.join(record_file(entries.len()));
        write_sealed(&file, &sealed).with_context(|| format!("write {}", file.display()))?;
        entries.push(Entry {
            call,
            bytes: sealed.len() as u64,
            sha256: sha256(&sealed),
        });
        Ok(())
    }

    /// Save that the run skipped the case after all, in place of what it had saved of it.
    pub fn skip(self, identity: Identity, card: Card, commit: &str, why: &str) -> Result<()> {
        self.held.begin()?;
        self.held
            .write_manifest(identity, card, commit, Outcome::Skipped(why.to_string()))
    }

    /// List what was saved: from here on the case exists.
    pub fn finish(self, identity: Identity, card: Card, commit: &str) -> Result<()> {
        ensure!(
            !self.broken.get(),
            "an answer was not saved, so the run at {} is not whole",
            self.held.dir.display()
        );
        let entries = self.entries.into_inner();
        self.held
            .write_manifest(identity, card, commit, Outcome::Recorded(entries))
    }
}

impl Device for Recorder<'_> {
    fn granted_ctx(&self, call: &CtxCall) -> Result<usize> {
        self.noted(self.device.granted_ctx(call).and_then(|granted| {
            self.keep(ctx_call(call), &Answer::Ctx(granted), &[])?;
            Ok(granted)
        }))
    }

    fn forced(&self, call: &ForcedCall) -> Result<ForcedLogits> {
        self.noted(self.device.forced(call).and_then(|run| {
            let (answer, numbers) = split_run(&run)?;
            self.keep(forced_call(call), &answer, &numbers)?;
            Ok(run)
        }))
    }

    fn driver(&self, call: &DriverCall) -> Result<ForcedLogits> {
        self.noted(self.device.driver(call).and_then(|run| {
            let (answer, numbers) = split_run(&run)?;
            self.keep(driver_call(call), &answer, &numbers)?;
            Ok(run)
        }))
    }

    fn tail(&self, call: &TailCall) -> Result<GreedyTail> {
        self.noted(self.device.tail(call).and_then(|tail| {
            let (answer, numbers) = split_tail(&tail);
            self.keep(tail_call(call), &answer, &numbers)?;
            Ok(tail)
        }))
    }
}

/// What a saved case holds.
pub enum Loaded {
    /// The run skipped it, which scoring reports and does not decide again.
    Skipped {
        card: Card,
        why: String,
        held: Held,
    },
    Ready(Saved),
}

/// The device that answers from a saved run.
pub struct Saved {
    pub held: Held,
    pub card: Card,
    /// Per call, the places and digests of the answers not yet given, in the order saved.
    left: RefCell<HashMap<String, VecDeque<(usize, String)>>>,
}

impl Saved {
    fn take(&self, call: &str) -> Result<(Answer, Vec<u8>)> {
        let (place, digest) = self
            .left
            .borrow_mut()
            .get_mut(call)
            .and_then(VecDeque::pop_front)
            .ok_or_else(|| {
                anyhow!(
                    "the run at {} saved no answer to `{call}`",
                    self.held.dir.display()
                )
            })?;
        let file = self.held.dir.join(record_file(place));
        let shown = file.display();
        let data = std::fs::read(&file).with_context(|| format!("read {shown}"))?;
        ensure!(
            sha256(&data) == digest,
            "{shown} is not the file the run saved"
        );
        let payload = unseal(&data, RECORD_MAGIC, call.as_bytes())
            .map_err(|e| anyhow!("{shown} is damaged ({e:?})"))?;
        let (len, rest) = payload
            .split_first_chunk::<8>()
            .with_context(|| format!("{shown} is cut short"))?;
        let (meta, numbers) = rest
            .split_at_checked(usize::try_from(u64::from_le_bytes(*len))?)
            .with_context(|| format!("{shown} is cut short"))?;
        let answer = serde_json::from_slice(meta).with_context(|| format!("read {shown}"))?;
        Ok((answer, numbers.to_vec()))
    }
}

impl Device for Saved {
    /// The run saved runs for this case, so it did not skip it, and that stands: an answer that
    /// would skip it now is an error.
    fn granted_ctx(&self, call: &CtxCall) -> Result<usize> {
        let (Answer::Ctx(granted), _) = self.take(&ctx_call(call))? else {
            bail!("the saved answer is not a KV context");
        };
        gate::capacity_verdict(call.config.name, granted, call.want).map_err(|why| {
            anyhow!(
                "the run at {} saved this case as run, and {why}",
                self.held.dir.display()
            )
        })?;
        Ok(granted)
    }

    fn forced(&self, call: &ForcedCall) -> Result<ForcedLogits> {
        let (answer, numbers) = self.take(&forced_call(call))?;
        join_run(answer, &numbers)
    }

    fn driver(&self, call: &DriverCall) -> Result<ForcedLogits> {
        let (answer, numbers) = self.take(&driver_call(call))?;
        join_run(answer, &numbers)
    }

    fn tail(&self, call: &TailCall) -> Result<GreedyTail> {
        let (answer, numbers) = self.take(&tail_call(call))?;
        join_tail(answer, &numbers)
    }
}
