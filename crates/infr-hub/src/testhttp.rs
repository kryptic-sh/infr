//! A local stand-in for huggingface.co, so the download path can be tested against real sockets.
//!
//! Resume, the sha256 gate and the concurrency bound are all properties of what goes over the wire
//! — a fake at the `reqwest` level would test the fake. This serves the routes the hub actually
//! uses (`HEAD`/`GET /<repo>/resolve/main/<file>`, and `GET /api/models/<repo>` once a test has
//! registered one with [`TestHub::model_info`]) on `127.0.0.1`, and records what it saw: how many
//! bodies were in flight at once, and which byte offset each `Range` resumed from.
//!
//! A body is held for [`BODY_DELAY`] before a byte of it is written. Without that pause a small
//! file over loopback completes inside one scheduler slice and every request looks sequential no
//! matter how many workers are running — which is the observation the bound test rests on. Holding
//! it BEFORE the write, rather than dribbling the body out afterwards, is what keeps the count
//! honest at the other end too: the slot is released while the client is still reading, so two
//! strictly sequential requests can never appear to overlap.
//!
//! A concurrency claim that has to hold at one MOMENT cannot rest on that delay alone, though: on a
//! starved machine the client's side of a chunk (read, `fsync`, sidecar save) can outlast it many
//! times over, so workers that really are concurrent need not ever sit in their windows together.
//! [`TestHub::hold`] keeps a file's bodies in the counted window until the test lets them go, which
//! turns "were they ever in flight together" from a scheduling accident into a state the test
//! waits for.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// How long a request occupies a body slot before its bytes are written.
const BODY_DELAY: Duration = Duration::from_millis(25);

/// How long a test waits for something to happen while nothing is moving. A parked body lifts its
/// file's hold on its own once the hub is asked for no body, of any file, for this long, so a test
/// that dies before opening its gates cannot leave a download (and the scope joining it) waiting;
/// tests also use it to bound their own waits on a download's progress (see `wait_linked` in
/// `pull`), so one whose client stops doing what it is waiting for FAILS instead of hanging the
/// suite. It bounds standing still, never total time: a download that keeps asking for bodies is
/// slow, not stuck. It is sized for a badly starved runner, not for how long a healthy wait takes.
///
/// The lift is checked once per [`HEARTBEAT`], so it comes between this and this plus one
/// `HEARTBEAT` after the last body was asked.
///
/// A parked body is kept alive for the download client's [`crate::http::BODY_STALL_TIMEOUT`] by
/// [`HEARTBEAT`], so how long a gate stays shut does not depend on that timeout, for as long as the
/// body has bytes to spare for it (see [`park`]).
pub const GATE_DEADLINE: Duration = Duration::from_secs(20);

/// How often a parked body sends the client a byte of its payload. A client that waits on a silent
/// connection gives up after [`crate::http::BODY_STALL_TIMEOUT`] (which bounds the wait for headers
/// and each read), so a body parked past that would be abandoned and retried; a byte at this
/// interval keeps every read returning. It stays far under that bound so a read that is late on a
/// starved runner still gets its byte in time. A body has only so many bytes to give: the last one
/// is never sent early, so a body of `n` bytes is kept alive for `(n - 1) x HEARTBEAT`, and one of
/// a single byte not at all.
const HEARTBEAT: Duration = Duration::from_secs(5);
const _: () = assert!(HEARTBEAT.as_secs() * 2 < crate::http::BODY_STALL_TIMEOUT.as_secs());

/// The `ETag` a freshly registered file is served with, and the `If-Range` value a resume must
/// present to be honoured. [`TestHub::reupload`] moves a file to a new one, which is what a
/// re-published object looks like from the client's side.
const ETAG: &str = "\"v1\"";

struct FileEntry {
    body: Vec<u8>,
    /// The sha256 the `X-Linked-Etag` header advertises. Equal to the body's real digest unless a
    /// test made it lie; empty for a file served as a plain (non-LFS) object, with no
    /// `X-Linked-Etag` or `X-Linked-Size` at all.
    advertised_sha: String,
    /// This generation's `ETag` — the `If-Range` validator, and what a re-upload changes.
    etag: String,
    present: bool,
}

/// One GET body this hub served, as the server saw it asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Served {
    /// The `Range` the request carried, if any: `(first, last)` — `last` absent for an open
    /// `bytes=N-`.
    pub(crate) range: Option<(u64, Option<u64>)>,
    /// Whether the range was actually honoured (a `206`). `false` means the whole object went out,
    /// which is what a stale `If-Range` or a range-refusing server produces.
    pub(crate) honoured: bool,
}

#[derive(Default)]
struct State {
    files: Mutex<HashMap<String, FileEntry>>,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    /// Per file, every GET body served, in the order they arrived.
    served: Mutex<HashMap<String, Vec<Served>>>,
    /// Per file, bodies in flight now and the most there ever were. Separate from the global peak
    /// because "this ONE file reached four connections" is a different claim from "the pull did",
    /// and the connection hand-off between files can only be seen per file.
    per_file: Mutex<HashMap<String, (usize, usize)>>,
    stop: AtomicBool,
    /// Answer every request with the whole object, whatever `Range` it carried — the server that
    /// cannot be split across.
    refuse_ranges: AtomicBool,
    /// Advertise `Accept-Ranges: bytes` anyway. Separate from actually honouring them, because a
    /// server that advertises ranges and then declines one is the case the mid-flight fallback
    /// exists for, and it is invisible if the two are the same flag.
    advertise_ranges: AtomicBool,
    /// Bodies served so far, and how many are allowed through intact before the rest are cut in
    /// half — a download dying mid-flight, without a second process to kill.
    bodies: AtomicUsize,
    cut_after: AtomicUsize,
    /// Bodies from this one on go out intact again: with `cut_after`, the window of cut bodies — a
    /// connection that dropped once rather than a server that stays broken.
    cut_until: AtomicUsize,
    /// Ranged GETs answered so far, and which one of them (by that count) is answered `503`.
    ranged_gets: AtomicUsize,
    unavailable_at: AtomicUsize,
    /// How an honoured range is misdescribed, if at all.
    range_fault: Mutex<RangeFault>,
    /// The most bytes one honoured range is answered with; `0` means no cap. Past it the reply
    /// ends early and says so in `Content-Range`, as a server may.
    range_cap: AtomicUsize,
    /// HEADs still to be answered with `head_status` before they are served normally again.
    failing_heads: AtomicUsize,
    head_status: AtomicUsize,
    /// HEAD requests received.
    heads: AtomicUsize,
    /// Every request received, of any method, whatever it asks for.
    requests: AtomicUsize,
    /// Repos that moved: a request under the key's `/<repo>/` is answered `307` to the value's
    /// `Location` prefix, WITHOUT an `X-Linked-Etag` — what HF sends for a renamed repo.
    moved: Mutex<HashMap<String, String>>,
    /// Where an LFS file is redirected to, as Hugging Face redirects one to its CDN: an origin,
    /// under whose `/cdn/` prefix this hub serves the file itself. See [`TestHub::lfs_via_cdn`].
    cdn: Mutex<Option<String>>,
    /// Per repo, the JSON body `GET /api/models/<repo>` answers with.
    model_info: Mutex<HashMap<String, String>>,
    /// Per file, a `Content-Length` HEAD advertises in place of the real one.
    head_length: Mutex<HashMap<String, u64>>,
    /// Files whose bodies are held at the gate (see [`TestHub::hold`]), and `gate`, signalled on
    /// every change to them.
    holds: Mutex<HashMap<String, Hold>>,
    gate: Condvar,
    /// Files whose bodies are slowed, one at a time. See [`TestHub::slow_down`].
    slowed: Mutex<HashMap<String, Arc<Slowdown>>>,
}

/// One slowed file: every body of it waits `delay` while holding `turn`, so the file's bodies go
/// out one after another whatever its fan-out.
struct Slowdown {
    delay: Duration,
    turn: Mutex<()>,
}

impl State {
    /// GET bodies asked of `names` (every file when `None`), counted when the request arrives.
    fn bodies_asked(&self, names: Option<&[&str]>) -> usize {
        let served = self.served.lock().unwrap();
        match names {
            Some(names) => names
                .iter()
                .map(|n| served.get(*n).map_or(0, Vec::len))
                .sum(),
            None => served.values().map(Vec::len).sum(),
        }
    }
}

/// The places inside a body where it waits at the gate again: `start` bytes in, then every `step`
/// bytes after that.
#[derive(Clone, Copy)]
struct Pause {
    start: usize,
    step: usize,
}

/// One held file's gate.
#[derive(Default)]
struct Hold {
    /// Bumped by every [`TestHub::release`]; a body waits for the generation it parked in to end.
    generation: u64,
    /// Bodies parked in the current generation.
    parked: usize,
    /// Where inside itself a body waits again (see [`TestHub::pause_inside`]).
    pause: Option<Pause>,
}

/// A `206` that does not describe the bytes that were asked for — what a broken proxy or mirror
/// can send, and what a resume must refuse to append.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RangeFault {
    #[default]
    None,
    /// Serve the span one byte LATER than asked, and say so in `Content-Range`.
    SkewStart,
    /// Serve the right bytes with no `Content-Range` at all.
    NoHeader,
    /// Serve the right bytes, but report a total one byte larger than the object.
    WrongTotal,
}

pub struct TestHub {
    addr: SocketAddr,
    state: Arc<State>,
}

impl TestHub {
    /// Bind an ephemeral port and start serving. The listener thread stops when the hub is dropped.
    pub(crate) fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test hub");
        let addr = listener.local_addr().expect("test hub addr");
        let state = Arc::new(State::default());
        state.cut_after.store(usize::MAX, Ordering::Relaxed); // nothing is cut by default
        state.cut_until.store(usize::MAX, Ordering::Relaxed);
        state.unavailable_at.store(usize::MAX, Ordering::Relaxed);
        state.advertise_ranges.store(true, Ordering::Relaxed);
        let acceptor = state.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if acceptor.stop.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(stream) = stream else { break };
                let state = acceptor.clone();
                std::thread::spawn(move || serve(&state, stream));
            }
        });
        Self { addr, state }
    }

    pub(crate) fn origin(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Register a `-NNNNN-of-MMMMM` shard set of `count` files, `len` bytes each, and return their
    /// names in order. Each file's bytes are distinct, so a shard that ends up holding another
    /// shard's content is visible.
    pub(crate) fn add_shards(&self, base: &str, count: usize, len: usize) -> Vec<String> {
        let mut names = Vec::with_capacity(count);
        for i in 1..=count {
            let name = format!("{base}-{i:05}-of-{count:05}.gguf");
            let body: Vec<u8> = (0..len)
                .map(|j| (j.wrapping_mul(31) ^ (i * 7)) as u8)
                .collect();
            let advertised_sha = hex_sha256(&body);
            self.state.files.lock().unwrap().insert(
                name.clone(),
                FileEntry {
                    body,
                    advertised_sha,
                    etag: ETAG.to_string(),
                    present: true,
                },
            );
            names.push(name);
        }
        names
    }

    /// Register (or replace) one file named `name` holding `body`, served like a shard.
    pub(crate) fn add_file(&self, name: &str, body: Vec<u8>) {
        let sha = hex_sha256(&body);
        self.insert_file(name, body, sha);
    }

    /// Register (or replace) one file served as a plain git object: no LFS digest to check it
    /// against, as HF serves a small text file.
    pub(crate) fn add_plain_file(&self, name: &str, body: Vec<u8>) {
        self.insert_file(name, body, String::new());
    }

    fn insert_file(&self, name: &str, body: Vec<u8>, advertised_sha: String) {
        self.state.files.lock().unwrap().insert(
            name.to_string(),
            FileEntry {
                body,
                advertised_sha,
                etag: ETAG.to_string(),
                present: true,
            },
        );
    }

    /// The bytes `name` is served with.
    pub(crate) fn body(&self, name: &str) -> Vec<u8> {
        self.state.files.lock().unwrap()[name].body.clone()
    }

    /// The sha256 of `name`'s bytes, as a blob would be addressed by.
    pub(crate) fn sha(&self, name: &str) -> String {
        hex_sha256(&self.body(name))
    }

    /// Set `name`'s `ETag` header value; an empty string omits `ETag` from responses.
    pub(crate) fn set_etag(&self, name: &str, etag: &str) {
        self.state
            .files
            .lock()
            .unwrap()
            .get_mut(name)
            .expect("unknown file")
            .etag = etag.to_string();
    }

    /// Advertise `sha` for `name` instead of its real digest — a mirror serving bytes that are not
    /// what the LFS oid says they are.
    pub(crate) fn lie_about_sha(&self, name: &str, sha: &str) {
        self.state
            .files
            .lock()
            .unwrap()
            .get_mut(name)
            .expect("unknown file")
            .advertised_sha = sha.to_string();
    }

    /// Replace `name`'s bytes with a DIFFERENT object of the same length, under a new `ETag` and a
    /// new advertised sha256 — a repo whose file was re-published between two runs of `infr pull`.
    ///
    /// Same length on purpose: a re-upload that changed the size would be caught by the size check
    /// alone, and the case worth testing is the one where every number still lines up and only the
    /// bytes differ. Resuming across it is precisely the splice that produces a corrupt blob.
    pub(crate) fn reupload(&self, name: &str) {
        let mut files = self.state.files.lock().unwrap();
        let entry = files.get_mut(name).expect("unknown file");
        for (j, b) in entry.body.iter_mut().enumerate() {
            *b = (j.wrapping_mul(17) ^ 0xA5) as u8;
        }
        entry.advertised_sha = hex_sha256(&entry.body);
        entry.etag = "\"v2\"".to_string();
    }

    /// Re-upload `name` at a DIFFERENT length — the second shape of "the plan no longer describes
    /// this object", and the one that leaves a partial whose file is longer than the object it is
    /// now supposed to become.
    pub(crate) fn reupload_resized(&self, name: &str, len: usize) {
        let mut files = self.state.files.lock().unwrap();
        let entry = files.get_mut(name).expect("unknown file");
        entry.body = (0..len)
            .map(|j| (j.wrapping_mul(11) ^ 0x5A) as u8)
            .collect();
        entry.advertised_sha = hex_sha256(&entry.body);
        entry.etag = "\"v3\"".to_string();
    }

    /// Serve the whole object for every request and advertise no `Accept-Ranges`, whatever was
    /// asked for — an origin, proxy or mirror that does not do ranges.
    pub(crate) fn refuse_ranges(&self) {
        self.state.refuse_ranges.store(true, Ordering::Relaxed);
        self.state.advertise_ranges.store(false, Ordering::Relaxed);
    }

    /// Advertise `Accept-Ranges: bytes` and then serve the whole object anyway — the mirror or
    /// middlebox whose advertisement is worth nothing, and the reason a `206` is REQUIRED per chunk
    /// rather than assumed from the probe.
    pub(crate) fn lie_about_ranges(&self) {
        self.state.refuse_ranges.store(true, Ordering::Relaxed);
    }

    /// Let `n` more bodies out intact, then cut every one after that in half and hang up. Kills a
    /// download mid-flight from the server's side, which is the only way to interrupt one from
    /// inside a test.
    pub(crate) fn cut_after(&self, n: usize) {
        self.state.cut_after.store(
            self.state.bodies.load(Ordering::SeqCst) + n,
            Ordering::SeqCst,
        );
    }

    /// Let `n` more bodies out intact, cut exactly the one after them, and serve the rest normally
    /// — one connection dropping mid-body, which a retry can recover from.
    pub(crate) fn cut_one_after(&self, n: usize) {
        let at = self.state.bodies.load(Ordering::SeqCst) + n;
        self.state.cut_until.store(at + 1, Ordering::SeqCst);
        self.state.cut_after.store(at, Ordering::SeqCst);
    }

    /// Let `n` more ranged GETs through, answer the one after them `503 Service Unavailable`, and
    /// serve ranges normally again — an overloaded edge that recovers.
    pub(crate) fn unavailable_after(&self, n: usize) {
        self.state.unavailable_at.store(
            self.state.ranged_gets.load(Ordering::SeqCst) + n,
            Ordering::SeqCst,
        );
    }

    /// Answer the next `n` HEADs `503 Service Unavailable`, then serve them normally — the
    /// metadata request failing while the file itself is still there to be fetched.
    pub(crate) fn fail_heads(&self, n: usize) {
        self.fail_heads_with(n, 503);
    }

    /// Answer the next `n` HEADs with `status` (an empty body), then serve them normally.
    pub(crate) fn fail_heads_with(&self, n: usize, status: u16) {
        self.state
            .head_status
            .store(status as usize, Ordering::SeqCst);
        self.state.failing_heads.store(n, Ordering::SeqCst);
    }

    /// Answer every request under `/<from>/` with a `307` to `location` + the rest of the path,
    /// carrying no LFS headers — a renamed repo. `location` is either a path on this hub
    /// (`/org/repo`) or a full URL elsewhere.
    pub(crate) fn move_repo(&self, from: &str, location: &str) {
        self.state
            .moved
            .lock()
            .unwrap()
            .insert(format!("/{from}/"), location.to_string());
    }

    /// Answer every request for an LFS file (one with a digest) with a `302` carrying its
    /// `X-Linked-Etag`, to the same path under `/cdn/` on `origin` — Hugging Face handing a file
    /// to its CDN. The `/cdn/` path is served normally, so the redirect is followed once and no
    /// further. A plain file is never redirected.
    pub(crate) fn lfs_via_cdn(&self, origin: &str) {
        *self.state.cdn.lock().unwrap() = Some(origin.to_string());
    }

    /// Answer `GET /api/models/<repo>` with a `sha` and one sibling per name in `siblings`, as the
    /// HF model API does.
    pub(crate) fn model_info(&self, repo: &str, sha: &str, siblings: &[&str]) {
        let siblings: Vec<_> = siblings
            .iter()
            .map(|name| serde_json::json!({ "rfilename": name }))
            .collect();
        let body = serde_json::json!({ "sha": sha, "siblings": siblings }).to_string();
        self.state
            .model_info
            .lock()
            .unwrap()
            .insert(format!("/api/models/{repo}"), body);
    }

    /// Advertise `len` as `name`'s `Content-Length` on HEAD — a broken or hostile server's size.
    pub(crate) fn lie_about_length(&self, name: &str, len: u64) {
        self.state
            .head_length
            .lock()
            .unwrap()
            .insert(name.to_string(), len);
    }

    /// Requests of any kind this hub has received.
    pub(crate) fn requests_served(&self) -> usize {
        self.state.requests.load(Ordering::SeqCst)
    }

    /// HEAD requests this hub has received.
    pub(crate) fn heads_served(&self) -> usize {
        self.state.heads.load(Ordering::SeqCst)
    }

    /// Answer every honoured range with at most `bytes` of it from now on — truthfully, in
    /// `Content-Range` and `Content-Length` — the way a server or proxy that caps range length
    /// does.
    pub(crate) fn cap_ranges(&self, bytes: usize) {
        self.state.range_cap.store(bytes, Ordering::SeqCst);
    }

    /// Misdescribe every honoured range from now on (see [`RangeFault`]).
    pub(crate) fn fault_ranges(&self, fault: RangeFault) {
        *self.state.range_fault.lock().unwrap() = fault;
    }

    /// Stop cutting: the next run of the same download completes normally.
    pub(crate) fn heal(&self) {
        self.state.cut_after.store(usize::MAX, Ordering::SeqCst);
        self.state.cut_until.store(usize::MAX, Ordering::SeqCst);
    }

    /// Hold every body of `name` in the counted window (after its [`BODY_DELAY`]) until
    /// [`release`](Self::release) or [`open`](Self::open). A body parked while no body is asked
    /// of the hub, for any file, for [`GATE_DEADLINE`] lifts the hold itself.
    pub(crate) fn hold(&self, name: &str) {
        self.state
            .holds
            .lock()
            .unwrap()
            .insert(name.to_string(), Hold::default());
    }

    /// Make a body of the held file `name` wait at the gate again once `start` bytes of it are sent,
    /// then every `step` bytes after that, so that a release lets its client read that far and no
    /// further. It waits only while no other body of the file has been asked for since.
    ///
    /// Each of these places must fall inside a cell, not on a boundary between two: a paused body
    /// stays counted, and at a boundary its client could drop the request.
    pub(crate) fn pause_inside(&self, name: &str, start: usize, step: usize) {
        assert!(step > 0, "a pause has to move on");
        let mut holds = self.state.holds.lock().unwrap();
        let hold = holds.get_mut(name).expect("only a held file pauses");
        hold.pause = Some(Pause { start, step });
    }

    /// Let the bodies of `name` parked right now go, and say how many that was. Bodies that arrive
    /// afterwards park again. A hold already lifted (see [`GATE_DEADLINE`]) releases nothing.
    pub(crate) fn release(&self, name: &str) -> usize {
        let mut holds = self.state.holds.lock().unwrap();
        let Some(hold) = holds.get_mut(name) else {
            return 0;
        };
        hold.generation += 1;
        let released = std::mem::take(&mut hold.parked);
        self.state.gate.notify_all();
        released
    }

    /// Stop holding `name`: everything parked goes, and nothing parks again.
    pub(crate) fn open(&self, name: &str) {
        self.state.holds.lock().unwrap().remove(name);
        self.state.gate.notify_all();
    }

    /// Wait until `n` bodies of the held file `name` are parked at once, failing once the hub
    /// stands still (no request received and no parked count change) for `stall`, or the hold is
    /// lifted.
    pub(crate) fn wait_parked(&self, name: &str, n: usize, stall: Duration) -> bool {
        self.wait_parked_while_moving(
            stall,
            |h| h.contains_key(name),
            |h| h.get(name).is_some_and(|h| h.parked >= n),
        )
    }

    /// Wait until the held files `names` have `n` bodies parked between them, failing once the hub
    /// stands still for `stall`, or none of `names` remain held. For a claim about connections
    /// spread over several files, where how they divide is the scheduler's business and only the
    /// total is fixed.
    pub(crate) fn wait_parked_total(&self, names: &[&str], n: usize, stall: Duration) -> bool {
        self.wait_parked_while_moving(
            stall,
            |h| names.iter().any(|f| h.contains_key(*f)),
            |h| parked_total(h, names) >= n,
        )
    }

    /// Wait up to `limit` of wall clock until the held files `names` have `n` bodies parked
    /// between them, for a short polling pause between release rounds rather than a failure
    /// deadline.
    pub(crate) fn wait_parked_total_for(&self, names: &[&str], n: usize, limit: Duration) -> bool {
        let holds = self.state.holds.lock().unwrap();
        let (holds, _) = self
            .state
            .gate
            .wait_timeout_while(holds, limit, |h| {
                names.iter().any(|f| h.contains_key(*f)) && parked_total(h, names) < n
            })
            .unwrap();
        parked_total(&holds, names) >= n
    }

    /// Wait on `gate` until `ready(holds)` holds or `held(holds)` ceases to hold, failing once
    /// neither any hub request arrives nor the total parked count changes for `stall`.
    fn wait_parked_while_moving(
        &self,
        stall: Duration,
        held: impl Fn(&HashMap<String, Hold>) -> bool,
        ready: impl Fn(&HashMap<String, Hold>) -> bool,
    ) -> bool {
        const STALL_POLL: Duration = Duration::from_millis(250);
        let mut holds = self.state.holds.lock().unwrap();
        let mut progress = (
            self.state.requests.load(Ordering::SeqCst),
            holds.values().map(|h| h.parked).sum::<usize>(),
        );
        let mut quiet_since = Instant::now();
        loop {
            if ready(&holds) {
                return true;
            }
            if !held(&holds) {
                return false;
            }
            let wait = stall.saturating_sub(quiet_since.elapsed()).min(STALL_POLL);
            let (next, _) = self.state.gate.wait_timeout(holds, wait).unwrap();
            holds = next;
            let now = (
                self.state.requests.load(Ordering::SeqCst),
                holds.values().map(|h| h.parked).sum::<usize>(),
            );
            if now != progress {
                progress = now;
                quiet_since = Instant::now();
            } else if quiet_since.elapsed() >= stall {
                return ready(&holds);
            }
        }
    }

    /// Bodies of the held file `name` parked right now.
    pub(crate) fn parked(&self, name: &str) -> usize {
        self.state
            .holds
            .lock()
            .unwrap()
            .get(name)
            .map_or(0, |h| h.parked)
    }

    /// Answer `404` for `name` from now on.
    pub(crate) fn remove(&self, name: &str) {
        self.state
            .files
            .lock()
            .unwrap()
            .get_mut(name)
            .expect("unknown file")
            .present = false;
    }

    /// The most bodies this hub ever had in flight at one moment.
    pub(crate) fn peak_concurrent_bodies(&self) -> usize {
        self.state.peak.load(Ordering::Relaxed)
    }

    /// The most bodies of ONE file that were ever in flight at one moment.
    pub(crate) fn peak_for(&self, name: &str) -> usize {
        self.state
            .per_file
            .lock()
            .unwrap()
            .get(name)
            .map_or(0, |(_, peak)| *peak)
    }

    /// The `Range` start offsets served for `name`, in the order they arrived.
    pub(crate) fn ranges_served(&self, name: &str) -> Vec<u64> {
        self.served_bodies(name)
            .into_iter()
            .filter_map(|s| s.range.map(|(start, _)| start))
            .collect()
    }

    /// How many GET bodies have been asked of the files `names` so far: it only grows, and a
    /// download that is advancing keeps raising it. This is the one meaning of "progress" here: a
    /// wait that must tell a slow download from a stuck one bounds how long this stays put rather
    /// than how long the wait takes, and so does [`park`], over every file.
    pub(crate) fn bodies_asked(&self, names: &[&str]) -> usize {
        self.state.bodies_asked(Some(names))
    }

    /// Make every body of `name` take `delay` more, one body at a time, from now on: the file
    /// downloads slowly but steadily, as on a starved runner, and its total time is the number of
    /// bodies times `delay` however many connections it has. The extra time is spent after the
    /// body leaves the counted window, so peaks and gates are unaffected.
    pub(crate) fn slow_down(&self, name: &str, delay: Duration) {
        self.state.slowed.lock().unwrap().insert(
            name.to_string(),
            Arc::new(Slowdown {
                delay,
                turn: Mutex::new(()),
            }),
        );
    }

    /// Every GET body served for `name`, in order.
    pub(crate) fn served_bodies(&self, name: &str) -> Vec<Served> {
        self.state
            .served
            .lock()
            .unwrap()
            .get(name)
            .cloned()
            .unwrap_or_default()
    }
}

impl Drop for TestHub {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::Relaxed);
        // A test that ends with bodies still parked must not leave their threads waiting forever.
        self.state.holds.lock().unwrap().clear();
        self.state.gate.notify_all();
        // Unblock the `accept` sitting in the listener thread so it can see the flag.
        let _ = TcpStream::connect(self.addr);
    }
}

/// Total bodies parked across `names` right now.
fn parked_total(holds: &HashMap<String, Hold>, names: &[&str]) -> usize {
    names
        .iter()
        .filter_map(|f| holds.get(*f))
        .map(|h| h.parked)
        .sum()
}

/// `bytes=A-B` → `(A, Some(B))`, `bytes=A-` → `(A, None)`. Anything else is not a range this
/// client sends, and is treated as no range at all.
fn parse_range(value: &str) -> Option<(u64, Option<u64>)> {
    let spec = value.trim().strip_prefix("bytes=")?;
    let (first, last) = spec.split_once('-')?;
    let first = first.trim().parse().ok()?;
    let last = last.trim();
    if last.is_empty() {
        return Some((first, None));
    }
    Some((first, Some(last.parse().ok()?)))
}

fn hex_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Decrements `counter` unless it is already zero, and says whether it did. A compare-exchange
/// loop rather than the std helper, whose name differs between the toolchains CI and a
/// developer may have.
fn take_one(counter: &AtomicUsize) -> bool {
    let mut n = counter.load(Ordering::SeqCst);
    while n > 0 {
        match counter.compare_exchange(n, n - 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(seen) => n = seen,
        }
    }
    false
}

/// If `file` is held, wait at its gate until the generation this body parked in is released, the
/// hold is lifted, or the hub is asked for no body of ANY file for [`GATE_DEADLINE`] — which lifts
/// the hold. A body asked elsewhere meanwhile is a download advancing, so the test is not
/// abandoned, only slow. The check runs once per [`HEARTBEAT`], so the hold lifts between
/// [`GATE_DEADLINE`] and `GATE_DEADLINE + HEARTBEAT` after the last arrival.
///
/// Every [`HEARTBEAT`] of waiting calls `beat`, which sends the client a byte of the parked body, so
/// a client that times out a silent read does not. It has bytes for that only while the body has
/// them: `beat` stops one byte short of the end, so a body of `n` bytes is kept alive for
/// `(n - 1) x HEARTBEAT`, and a body of one byte not at all. `beat` runs with the gate lock
/// released, so a slow socket write cannot stall another file's gate.
fn park(state: &State, file: &str, beat: &mut dyn FnMut()) {
    let mut holds = state.holds.lock().unwrap();
    let Some(hold) = holds.get_mut(file) else {
        return;
    };
    hold.parked += 1;
    let generation = hold.generation;
    state.gate.notify_all();
    let mut asked = state.bodies_asked(None);
    let mut quiet_since = Instant::now();
    let abandoned = loop {
        let (held, waited) = state
            .gate
            .wait_timeout_while(holds, HEARTBEAT, |h| {
                h.get(file).is_some_and(|h| h.generation == generation)
            })
            .unwrap();
        holds = held;
        if !waited.timed_out() {
            break false;
        }
        let now = state.bodies_asked(None);
        if now != asked {
            asked = now;
            quiet_since = Instant::now();
        } else if quiet_since.elapsed() >= GATE_DEADLINE {
            break true;
        }
        drop(holds);
        beat();
        // A release that came meanwhile ends the next wait at once: its condition is already false.
        holds = state.holds.lock().unwrap();
    };
    if abandoned {
        // Nobody came back for it: the test has abandoned this gate, so lift the whole hold rather
        // than park the file's next body for another full deadline.
        holds.remove(file);
        state.gate.notify_all();
    }
}

/// What [`serve`] reads off one connection.
struct Request {
    method: String,
    path: String,
    range: Option<(u64, Option<u64>)>,
    if_range: Option<String>,
}

/// What the hub holds under the name a request asked for.
struct Asked {
    file: String,
    body: Vec<u8>,
    advertised_sha: String,
    etag: String,
}

/// One request/response, then close (`Connection: close`) — keep-alive would add nothing here.
fn serve(state: &State, stream: TcpStream) {
    let Some(Request {
        method,
        path,
        range,
        if_range,
    }) = read_request(state, &stream)
    else {
        return;
    };
    if answer_by_path(state, &stream, &method, &path) {
        return;
    }
    let Some(asked) = lookup_file(state, &stream, &method, &path) else {
        return;
    };
    let (span, unsatisfiable) = honoured_span(
        state,
        range,
        if_range.as_deref(),
        &asked.etag,
        asked.body.len(),
    );
    let advertise = state.advertise_ranges.load(Ordering::Relaxed);
    if method == "GET" {
        record_served(state, &asked.file, range, span.is_some());
    }
    if send_refusal(
        state,
        &stream,
        method == "GET" && span.is_some(),
        unsatisfiable,
        asked.body.len(),
        &asked.etag,
    ) {
        return;
    }
    let (head, slice) = response_head(state, &method, &asked, span, advertise);
    let mut out = &stream;
    if out.write_all(head.as_bytes()).is_err() {
        return;
    }
    if method == "HEAD" {
        let _ = out.flush();
        let _ = stream.shutdown(Shutdown::Both);
        return;
    }

    send_body(state, &stream, &asked.file, slice);
}

/// The request line and the two headers the download path sends, counting the request as soon as
/// its first line is in. `None` for a connection that sends nothing.
fn read_request(state: &State, stream: &TcpStream) -> Option<Request> {
    let mut reader = BufReader::new(stream.try_clone().expect("clone test hub stream"));
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return None; // the drop-time wakeup connection
    }
    let mut parts = request_line.split_whitespace();
    let (method, path) = (
        parts.next().unwrap_or("").to_string(),
        parts.next().unwrap_or("").to_string(),
    );

    state.requests.fetch_add(1, Ordering::SeqCst);

    // Only `bytes=A-B` and `bytes=A-` are ever sent by the download path.
    let mut range: Option<(u64, Option<u64>)> = None;
    let mut if_range: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim().to_string();
        match name.to_ascii_lowercase().as_str() {
            "range" => range = parse_range(&value),
            "if-range" => if_range = Some(value),
            _ => {}
        }
    }

    Some(Request {
        method,
        path,
        range,
        if_range,
    })
}

/// Answers the requests that the path alone decides — model info and a moved repo — and says
/// whether this was one.
fn answer_by_path(state: &State, mut stream: &TcpStream, method: &str, path: &str) -> bool {
    let info = state.model_info.lock().unwrap().get(path).cloned();
    if let Some(body) = info {
        let _ = write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.shutdown(Shutdown::Both);
        return true;
    }
    let moved = state.moved.lock().unwrap().iter().find_map(|(from, to)| {
        path.strip_prefix(from.as_str())
            .map(|rest| format!("{to}/{rest}"))
    });
    if let Some(location) = moved {
        if method == "HEAD" {
            state.heads.fetch_add(1, Ordering::SeqCst);
        }
        let _ = write!(
            stream,
            "HTTP/1.1 307 Temporary Redirect\r\nLocation: {location}\r\nContent-Length: 0\r\n\
             Connection: close\r\n\r\n"
        );
        let _ = stream.shutdown(Shutdown::Both);
        return true;
    }
    false
}

/// The file `path` names, unless the request is answered without it: a `HEAD` told to fail, a
/// missing file or the redirect to the CDN.
fn lookup_file(state: &State, mut stream: &TcpStream, method: &str, path: &str) -> Option<Asked> {
    let file = path
        .rsplit("/resolve/main/")
        .next()
        .unwrap_or("")
        .to_string();
    let entry = {
        let files = state.files.lock().unwrap();
        match files.get(&file) {
            Some(e) if e.present => {
                Some((e.body.clone(), e.advertised_sha.clone(), e.etag.clone()))
            }
            _ => None,
        }
    };
    if method == "HEAD" {
        state.heads.fetch_add(1, Ordering::SeqCst);
    }
    let head_fails = method == "HEAD" && take_one(&state.failing_heads);
    if head_fails {
        let _ = write!(
            stream,
            "HTTP/1.1 {} Refused\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            state.head_status.load(Ordering::SeqCst)
        );
        let _ = stream.shutdown(Shutdown::Both);
        return None;
    }
    let Some((body, advertised_sha, etag)) = entry else {
        let _ = write!(
            stream,
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.shutdown(Shutdown::Both);
        return None;
    };

    let cdn = state.cdn.lock().unwrap().clone();
    if let Some(cdn) = cdn.filter(|_| !path.starts_with("/cdn/") && !advertised_sha.is_empty()) {
        let _ = write!(
            stream,
            "HTTP/1.1 302 Found\r\nLocation: {cdn}/cdn{path}\r\nX-Linked-Etag: \"{advertised_sha}\"\r\n\
             X-Linked-Size: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.shutdown(Shutdown::Both);
        return None;
    }

    Some(Asked {
        file,
        body,
        advertised_sha,
        etag,
    })
}

/// The span of a `len`-byte body the request is served, `None` for the whole of it, and whether
/// the request is for a range that cannot be satisfied.
fn honoured_span(
    state: &State,
    range: Option<(u64, Option<u64>)>,
    if_range: Option<&str>,
    etag: &str,
    len: usize,
) -> (Option<(usize, usize)>, bool) {
    // A stale `If-Range` means the object moved on: ignore the Range and send the whole body, which
    // is what stops a resume splicing new bytes onto an old prefix. A hub told to `refuse_ranges`
    // does the same to every request, however fresh the validator.
    let ranges_ok = !state.refuse_ranges.load(Ordering::Relaxed);
    let honour = ranges_ok && if_range.is_none_or(|v| v == etag);
    let span = match range {
        Some((first, last)) if honour && (first as usize) < len => {
            let last = last.unwrap_or(len as u64 - 1).min(len as u64 - 1) as usize;
            let last = match state.range_cap.load(Ordering::SeqCst) {
                0 => last,
                cap => last.min(first as usize + cap - 1),
            };
            Some((first as usize, last))
        }
        _ => None,
    };
    // An honoured range that starts at or past the end — a resume of a partial that is already
    // whole — is answered the way RFC 9110 §15.5.17 says: 416, with the total in `*/N` form.
    let unsatisfiable =
        span.is_none() && matches!(range, Some((first, _)) if honour && first as usize >= len);
    (span, unsatisfiable)
}

/// Notes one GET body of `file` as asked for.
fn record_served(state: &State, file: &str, range: Option<(u64, Option<u64>)>, honoured: bool) {
    state
        .served
        .lock()
        .unwrap()
        .entry(file.to_string())
        .or_default()
        .push(Served { range, honoured });
}

/// Sends the `503` or `416` this request is due, if either, and says whether one went out.
/// `ranged_get` is a GET whose range is honoured: each one counts towards the `503`.
fn send_refusal(
    state: &State,
    mut stream: &TcpStream,
    ranged_get: bool,
    unsatisfiable: bool,
    len: usize,
    etag: &str,
) -> bool {
    let unavailable = ranged_get
        && state.ranged_gets.fetch_add(1, Ordering::SeqCst)
            == state.unavailable_at.load(Ordering::SeqCst);
    if unavailable {
        let _ = write!(
            stream,
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.shutdown(Shutdown::Both);
        return true;
    }
    if unsatisfiable {
        let _ = write!(
            stream,
            "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\n\
             Content-Length: 0\r\nETag: {etag}\r\nConnection: close\r\n\r\n",
            len
        );
        let _ = stream.shutdown(Shutdown::Both);
        return true;
    }
    false
}

/// The status line and headers of a file's answer, and the bytes of its body they announce.
fn response_head<'a>(
    state: &State,
    method: &str,
    asked: &'a Asked,
    span: Option<(usize, usize)>,
    advertise: bool,
) -> (String, &'a [u8]) {
    let Asked {
        file,
        body,
        advertised_sha,
        etag,
    } = asked;
    let fault = *state.range_fault.lock().unwrap();
    let span = span.map(|(first, last)| match fault {
        RangeFault::SkewStart => ((first + 1).min(last), last),
        _ => (first, last),
    });
    let slice = match span {
        Some((first, last)) => &body[first..=last],
        None => body,
    };
    let mut head = String::new();
    head.push_str(match span {
        Some(_) => "HTTP/1.1 206 Partial Content\r\n",
        None => "HTTP/1.1 200 OK\r\n",
    });
    if let Some((first, last)) = span {
        let total = match fault {
            RangeFault::WrongTotal => body.len() + 1,
            _ => body.len(),
        };
        if fault != RangeFault::NoHeader {
            write!(head, "Content-Range: bytes {first}-{last}/{total}\r\n").expect("String write");
        }
    }
    let length = match state.head_length.lock().unwrap().get(file) {
        Some(lie) if method == "HEAD" => *lie,
        _ => slice.len() as u64,
    };
    write!(head, "Content-Length: {length}\r\n").expect("String write");
    if !etag.is_empty() {
        write!(head, "ETag: {etag}\r\n").expect("String write");
    }
    if !advertised_sha.is_empty() {
        write!(head, "X-Linked-Etag: \"{advertised_sha}\"\r\n").expect("String write");
        write!(head, "X-Linked-Size: {}\r\n", body.len()).expect("String write");
    }
    if advertise {
        head.push_str("Accept-Ranges: bytes\r\n");
    }
    head.push_str("Connection: close\r\n\r\n");
    (head, slice)
}

/// Sends a GET's body through everything that counts it, cuts it, holds it at its gate or slows
/// it, then closes.
fn send_body(state: &State, stream: &TcpStream, file: &str, slice: &[u8]) {
    let mut out = stream;
    // Past the cut point the body is truncated and the connection dropped, which is what an
    // interrupted transfer looks like to the client: fewer bytes than `Content-Length` promised.
    {
        let mut per = state.per_file.lock().unwrap();
        let e = per.entry(file.to_string()).or_insert((0, 0));
        e.0 += 1;
        e.1 = e.1.max(e.0);
    }
    let nth = state.bodies.fetch_add(1, Ordering::SeqCst);
    let cut = nth >= state.cut_after.load(Ordering::SeqCst)
        && nth < state.cut_until.load(Ordering::SeqCst);
    let slice = if cut {
        &slice[..slice.len() / 2]
    } else {
        slice
    };

    // The slot is occupied for the delay (and, for a held file, while it is parked), and released
    // BEFORE a byte is written — see the module header. Releasing it afterwards instead is an
    // over-count with a real race behind it: between `flush` and the decrement this thread can be
    // preempted, and in that window the client has already read the body, dropped its permit and
    // started the next request, which the server accepts and counts. The peak then reads one above
    // the budget while the budget was never exceeded, which fails a bound test on a starved runner.
    //
    // The counted window is therefore a subset of the interval the client holds its permit for,
    // rather than a superset — it excludes the write tail. That cannot hide a real violation here:
    // the delay is [`BODY_DELAY`] and a test body is small and goes onto a loopback socket, so
    // genuinely concurrent requests overlap inside the sleep, not in the microseconds after it.
    // That argument bounds the peak from ABOVE only: a test that needs a peak to be REACHED holds
    // the file instead.
    let now = state.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    state.peak.fetch_max(now, Ordering::SeqCst);
    std::thread::sleep(BODY_DELAY);
    // A byte of the payload at a time, never the last one: the chunk stays incomplete until the gate
    // opens, but the client's read keeps returning.
    let mut sent = 0;
    // What has been asked of the file by now, this body included.
    let asked = state.bodies_asked(Some(&[file]));
    let beat = |sent: &mut usize| {
        let mut out = stream;
        if *sent + 1 < slice.len() && out.write_all(&slice[*sent..=*sent]).is_ok() {
            let _ = out.flush();
            *sent += 1;
        }
    };
    park(state, file, &mut || beat(&mut sent));
    // A paused body stays counted, which cannot over-count while the pause falls inside a cell
    // and no other body of the file has been asked for since (see `pause_inside`).
    let mut at = None;
    loop {
        // Its own statement, so the lock is not held across the park below.
        let pause = state.holds.lock().unwrap().get(file).and_then(|h| h.pause);
        let Some(Pause { start, step }) = pause else {
            break;
        };
        let next = at.map_or(start, |at| at + step);
        // A body asked since this one can hold the cell this one's client reads next, and a
        // client that drops its request there would leave a dead body counted at the next pause.
        if next >= slice.len() || state.bodies_asked(Some(&[file])) != asked {
            break;
        }
        at = Some(next);
        if sent < next {
            if out.write_all(&slice[sent..next]).is_err() {
                break;
            }
            let _ = out.flush();
            sent = next;
            park(state, file, &mut || beat(&mut sent));
        }
    }
    state.in_flight.fetch_sub(1, Ordering::SeqCst);
    state
        .per_file
        .lock()
        .unwrap()
        .entry(file.to_string())
        .or_default()
        .0 -= 1;
    let slowed = state.slowed.lock().unwrap().get(file).cloned();
    if let Some(slowed) = slowed {
        let _turn = slowed.turn.lock().unwrap();
        std::thread::sleep(slowed.delay);
    }
    let _ = out.write_all(&slice[sent..]);
    let _ = out.flush();
    // `shutdown` (unlike a hard close) still delivers what is already in the send buffer, then
    // sends FIN — which is the `Connection: close` the header promised.
    let _ = stream.shutdown(Shutdown::Both);
}
