//! Chat templates rendered in a process of its own.
//!
//! A chat template is a program that comes with the model file. The engine counts its instructions,
//! but it walks the values a template builds by recursion and allocates what an operator asks for,
//! and a process that runs out of stack or memory ends there: no error can be returned from it. Nor
//! can a walk that takes too long be stopped from outside. So the render happens in a worker
//! process, whose end, or whose killing past [`RENDER_TIME_MAX`], is an error of that one render.
//!
//! The worker is this program, run again with an argument of its own: [`init`] is what makes it
//! one, and what tells the program itself to use workers. A worker is kept for the next render,
//! with the templates it has compiled, so a render does not pay for starting one. One that a render
//! left with much memory is not kept.
//!
//! Each side writes a frame, its length as a little-endian `u64` and then its bytes: the worker its
//! readiness or why it cannot serve, then for each job, JSON on its stdin, an answer, JSON on its
//! stdout. The worker ends as soon as its stdin closes, in the middle of a render too, so none
//! outlives this process, however that ends.

use std::ffi::OsStr;
use std::io::{self, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::template::{RenderError, RenderJob, render_here};

/// The first argument of a worker.
const WORKER_ARG: &str = "--chat-template-worker";

/// What a worker that can serve says first. The file of a running program can be replaced, and the
/// new one may speak another protocol, so it names the version.
const READY: &str = concat!("ready ", env!("CARGO_PKG_VERSION"));

/// The longest a worker's first words may be.
const READY_MAX_BYTES: u64 = 4096;

/// The longest one render may take, from the call to its text or error: the compile of its template,
/// the start of a worker, and a second worker where the first one was lost are all included. Over a
/// hundred times what the slowest real template takes for a 2,000-message chat, so that no real one
/// meets it on a slow or loaded machine.
pub const RENDER_TIME_MAX: Duration = Duration::from_secs(60);

/// The most memory a worker may take, the stack of a template at the size limit included. Far
/// above what a render of the longest conversation needs.
pub const WORKER_MEMORY_MAX_BYTES: u64 = 2 << 30;

/// The longest answer taken from a worker, so that what its cap allows is not then read into this
/// process. Far above the text of any context a model has.
pub const ANSWER_MAX_BYTES: u64 = 256 << 20;

/// The most memory a worker may hold after a render and still be kept for the next one. Several
/// times what the templates of a few models take, compiled, and a worker costs little to replace.
const WORKER_IDLE_MEMORY_MAX_BYTES: u64 = 64 << 20;

/// How many workers are kept while no render needs them.
const IDLE_WORKERS_MAX: usize = 4;

/// The pool of a program that called [`init`].
static POOL: OnceLock<Pool> = OnceLock::new();

/// Render every chat template of this program in a worker process from here on.
///
/// Every program that renders the templates of model files calls it, first in `main`: a worker is
/// this same program, and in one this call serves renders and does not return. It starts no process
/// itself: the first render does, or [`start`].
pub fn init() {
    init_with_time_limit(RENDER_TIME_MAX);
}

/// [`init`] with another limit than [`RENDER_TIME_MAX`], for the test of it.
#[doc(hidden)]
pub fn init_with_time_limit(render_time_max: Duration) {
    if std::env::args_os().nth(1).as_deref() == Some(OsStr::new(WORKER_ARG)) {
        serve();
    }
    POOL.get_or_init(|| Pool {
        idle: Mutex::default(),
        render_time_max,
    });
}

/// Start a worker for the first render now. A program that serves for long calls it as it starts, so
/// that a system on which it cannot run itself again is known then and not at the first render.
/// Without [`init`] it does nothing.
///
/// # Errors
///
/// Why no worker starts. Each render tries again.
pub fn start() -> Result<(), RenderError> {
    if let Some(pool) = pool() {
        let deadline = Instant::now() + pool.render_time_max;
        pool.keep(pool.start_worker(deadline)?);
    }
    Ok(())
}

/// The pool to render through, if this program has one.
pub(crate) fn pool() -> Option<&'static Pool> {
    POOL.get()
}

/// A worker's life: answer jobs until the program that started it closes its stdin.
fn serve() -> ! {
    infr_plat::helper::name_process(c"chat-templates");
    infr_plat::helper::expect_crashes();
    let mut answers = io::stdout().lock();
    let (send, jobs) = mpsc::channel();
    let ready = infr_plat::helper::cap_memory(WORKER_MEMORY_MAX_BYTES)
        .map_err(|e| format!("it cannot limit its memory: {e}"))
        .and_then(|cap| {
            // Always reading, so that the end of the other side is seen during a render.
            std::thread::Builder::new()
                .name("jobs".into())
                .spawn(move || {
                    let mut stdin = io::stdin().lock();
                    while let Ok(job) = read_frame(&mut stdin, u64::MAX) {
                        if send.send(job).is_err() {
                            break;
                        }
                    }
                    std::process::exit(0);
                })
                .map(|_| cap)
                .map_err(|e| format!("it cannot start a thread: {e}"))
        });
    let (first_words, cap) = match ready {
        Ok(cap) => (READY.to_owned(), Some(cap)),
        Err(e) => (e, None),
    };
    if write_frame(&mut answers, first_words.as_bytes()).is_ok()
        && let Some(cap) = cap
    {
        for job in jobs {
            let answer = cap.during(|| answer(&job));
            if write_frame(&mut answers, &answer).is_err() {
                break;
            }
        }
    }
    std::process::exit(0);
}

/// What a worker says to a job.
#[derive(Serialize, Deserialize)]
struct Answer {
    /// The text, or the two fields of a [`RenderError`].
    rendered: Result<String, (String, Option<String>)>,
    /// Whether the worker is fit for another job: see [`WORKER_IDLE_MEMORY_MAX_BYTES`].
    keep: bool,
}

/// The answer to `job`, as JSON.
fn answer(job: &[u8]) -> Vec<u8> {
    let rendered = match read_job(job) {
        Ok(job) => job.render(),
        Err(e) => Err(protocol_error(&e)),
    };
    let answer = Answer {
        rendered: rendered.map_err(|e| (e.message, e.raised)),
        keep: infr_plat::helper::memory_used()
            .is_ok_and(|used| used <= WORKER_IDLE_MEMORY_MAX_BYTES),
    };
    serde_json::to_vec(&answer).expect("strings and a flag are JSON")
}

/// A [`RenderJob`] that owns its strings, as a worker reads it.
#[derive(Deserialize)]
struct OwnedJob {
    template: String,
    msgs: Vec<Value>,
    tools: Value,
    bos_token: String,
    eos_token: String,
    add_generation_prompt: bool,
    enable_thinking: bool,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    now_unix_secs: Option<i64>,
}

impl OwnedJob {
    fn render(self) -> Result<String, RenderError> {
        let now = self
            .now_unix_secs
            .map(|secs| {
                unix_secs_to_system_time(secs)
                    .ok_or_else(|| failure(format!("the render timestamp {secs} is out of range")))
            })
            .transpose()?;
        Ok(render_here(RenderJob {
            template: &self.template,
            msgs: self.msgs,
            tools: self.tools,
            bos_token: &self.bos_token,
            eos_token: &self.eos_token,
            add_generation_prompt: self.add_generation_prompt,
            enable_thinking: self.enable_thinking,
            reasoning_effort: self.reasoning_effort.as_deref(),
            now,
        })?)
    }
}

fn system_time_to_unix_secs(time: SystemTime) -> i64 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(since) => i64::try_from(since.as_secs()).unwrap_or(i64::MAX),
        Err(before) => {
            let before = before.duration();
            i64::try_from(before.as_secs())
                .ok()
                .and_then(i64::checked_neg)
                .and_then(|secs| secs.checked_sub(i64::from(before.subsec_nanos() > 0)))
                .unwrap_or(i64::MIN)
        }
    }
}

fn unix_secs_to_system_time(secs: i64) -> Option<SystemTime> {
    if secs >= 0 {
        UNIX_EPOCH.checked_add(Duration::from_secs(secs as u64))
    } else {
        UNIX_EPOCH.checked_sub(Duration::from_secs(secs.unsigned_abs()))
    }
}

fn write_job(job: RenderJob<'_>) -> Vec<u8> {
    let job = [
        ("template", job.template.into()),
        ("msgs", Value::Array(job.msgs)),
        ("tools", job.tools),
        ("bos_token", job.bos_token.into()),
        ("eos_token", job.eos_token.into()),
        ("add_generation_prompt", job.add_generation_prompt.into()),
        ("enable_thinking", job.enable_thinking.into()),
        ("reasoning_effort", job.reasoning_effort.into()),
        (
            "now_unix_secs",
            job.now.map(system_time_to_unix_secs).into(),
        ),
    ];
    let job: Value = job.into_iter().collect();
    job.to_string().into_bytes()
}

fn read_job(json: &[u8]) -> serde_json::Result<OwnedJob> {
    let mut json = serde_json::Deserializer::from_slice(json);
    // The arguments of a replayed call may nest as deep as the parser of the request allows, and
    // here they sit inside the message.
    json.disable_recursion_limit();
    OwnedJob::deserialize(&mut json)
}

fn write_frame(out: &mut impl Write, frame: &[u8]) -> io::Result<()> {
    out.write_all(&(frame.len() as u64).to_le_bytes())?;
    out.write_all(frame)?;
    out.flush()
}

/// The next frame; one longer than `max_bytes` is an error, and so is the end of the stream.
fn read_frame(from: &mut impl Read, max_bytes: u64) -> io::Result<Vec<u8>> {
    let mut len = [0; 8];
    from.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > max_bytes {
        return Err(io::Error::other(format!(
            "an answer of {len} bytes, past the limit of {max_bytes}"
        )));
    }
    let mut frame = Vec::new();
    // Read as it comes: a length alone allocates nothing.
    if from.take(len).read_to_end(&mut frame)? as u64 != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(frame)
}

/// The workers of this program that no render is using.
pub(crate) struct Pool {
    idle: Mutex<Vec<Worker>>,
    render_time_max: Duration,
}

impl Pool {
    pub(crate) fn render(&self, job: RenderJob<'_>) -> Result<String, RenderError> {
        self.render_by(job, Instant::now() + self.render_time_max)
    }

    /// [`Self::render`] with a caller's `deadline`, where that comes before the render limit.
    pub(crate) fn render_by(
        &self,
        job: RenderJob<'_>,
        deadline: Instant,
    ) -> Result<String, RenderError> {
        let deadline = deadline.min(Instant::now() + self.render_time_max);
        let job = write_job(job);
        // Something else can have ended a worker while it was idle, and an earlier render can have
        // left it short of memory. So a used one that fails says nothing about this template, and
        // is not used again: only a new one's failure counts. Running out of time is the render's
        // own doing in either.
        let idle = self.idle().pop();
        if let Some(mut worker) = idle {
            match worker.ask(&job, deadline) {
                Ok(answer) => {
                    let (rendered, keep) = read_answer(&answer);
                    let settled = rendered
                        .as_ref()
                        .map_or_else(|e| e.raised.is_some(), |_| true);
                    if settled {
                        if keep {
                            self.keep(worker);
                        }
                        return rendered;
                    }
                }
                Err(Unanswered::OutOfTime) => return Err(self.out_of_time()),
                Err(Unanswered::Lost(_)) => {}
            }
        }
        let mut worker = self.start_worker(deadline)?;
        match worker.ask(&job, deadline) {
            Ok(answer) => {
                let (rendered, keep) = read_answer(&answer);
                if keep {
                    self.keep(worker);
                }
                rendered
            }
            Err(Unanswered::OutOfTime) => Err(self.out_of_time()),
            Err(Unanswered::Lost(e)) => Err(worker.failed(&e)),
        }
    }

    fn start_worker(&self, deadline: Instant) -> Result<Worker, RenderError> {
        let program = infr_plat::helper::command().map_err(|e| cannot_start(&e.to_string()))?;
        Worker::start(program, deadline)
    }

    /// Keep `worker` for a later render, if there is room.
    fn keep(&self, worker: Worker) {
        let mut idle = self.idle();
        if idle.len() < IDLE_WORKERS_MAX {
            idle.push(worker);
        }
    }

    fn out_of_time(&self) -> RenderError {
        failure(format!(
            "the chat template was still rendering after {:?}, the longest a render may take",
            self.render_time_max
        ))
    }

    fn idle(&self) -> MutexGuard<'_, Vec<Worker>> {
        self.idle
            .lock()
            .expect("nothing panics while this lock is held: it only edits the list")
    }
}

/// What `json` says was rendered, and whether its worker is to be kept.
fn read_answer(json: &[u8]) -> (Result<String, RenderError>, bool) {
    match serde_json::from_slice(json) {
        Ok(Answer { rendered, keep }) => (
            rendered.map_err(|(message, raised)| RenderError {
                message,
                raised,
                transient: false,
            }),
            keep,
        ),
        Err(e) => (Err(protocol_error(&e)), false),
    }
}

fn protocol_error(e: &serde_json::Error) -> RenderError {
    failure(format!(
        "the process chat templates render in was misunderstood: {e}"
    ))
}

fn failure(message: String) -> RenderError {
    RenderError {
        message,
        raised: None,
        transient: true,
    }
}

fn cannot_start(why: &str) -> RenderError {
    failure(format!(
        "cannot start the process chat templates render in: {why}"
    ))
}

/// [`cannot_start`] where the system did not run `program` as a worker. Its path goes to the log
/// only: the error can reach a client of a server.
fn cannot_run(program: &Command, why: &str) -> RenderError {
    tracing::error!(
        "cannot run {} to render chat templates: {why}",
        program.get_program().display()
    );
    cannot_start(&format!(
        "{why}. This program has to be able to run itself again"
    ))
}

/// Why a worker gave no answer.
enum Unanswered {
    /// It was killed for taking too long.
    OutOfTime,
    /// It ended, or wrote what is no answer.
    Lost(io::Error),
}

/// A running worker process, ended when this is dropped.
struct Worker {
    child: Child,
    jobs: ChildStdin,
    answers: ChildStdout,
}

impl Worker {
    /// Run `program` as a worker and wait until it says it is one.
    fn start(mut program: Command, deadline: Instant) -> Result<Self, RenderError> {
        let mut child = program
            .arg(WORKER_ARG)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // All it writes there is the runtime's last words, which `failed` reports.
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| cannot_run(&program, &e.to_string()))?;
        let jobs = child.stdin.take().expect("its stdin is a pipe");
        let answers = child.stdout.take().expect("its stdout is a pipe");
        let mut worker = Self {
            child,
            jobs,
            answers,
        };
        match worker.within(deadline, |_, answers| read_frame(answers, READY_MAX_BYTES)) {
            Ok(words) if words == READY.as_bytes() => Ok(worker),
            Ok(words) => Err(cannot_start(&match words.strip_prefix(b"ready ") {
                Some(version) => format!(
                    "the program was replaced by version {} since it started and needs a restart",
                    String::from_utf8_lossy(version)
                ),
                None => String::from_utf8_lossy(&words).into_owned(),
            })),
            Err(Unanswered::OutOfTime) => Err(cannot_start(
                "the longest a render may take had passed before it was ready",
            )),
            Err(Unanswered::Lost(e)) => Err(match worker.status(&e) {
                Some(status) => cannot_run(&program, &format!("it ended at once ({status})")),
                None => cannot_start(&e.to_string()),
            }),
        }
    }

    fn ask(&mut self, job: &[u8], deadline: Instant) -> Result<Vec<u8>, Unanswered> {
        self.within(deadline, |jobs, answers| {
            write_frame(jobs, job)?;
            read_frame(answers, ANSWER_MAX_BYTES)
        })
    }

    /// `talk` with the worker, which is killed if that lasts past `deadline`: its pipes then close,
    /// which ends any wait on them.
    fn within(
        &mut self,
        deadline: Instant,
        talk: impl FnOnce(&mut ChildStdin, &mut ChildStdout) -> io::Result<Vec<u8>>,
    ) -> Result<Vec<u8>, Unanswered> {
        let Self {
            child,
            jobs,
            answers,
        } = self;
        let (talking, talked) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let watch = std::thread::Builder::new()
                .name("chat-template-time".into())
                .spawn_scoped(scope, move || {
                    let left = deadline.saturating_duration_since(Instant::now());
                    let late = talked.recv_timeout(left) == Err(RecvTimeoutError::Timeout);
                    if late {
                        // It fails only for a process that has ended.
                        child.kill().ok();
                    }
                    late
                })
                .map_err(Unanswered::Lost)?;
            let said = talk(jobs, answers);
            drop(talking);
            let late = watch.join().expect("the watch does not panic");
            said.map_err(|e| {
                if late {
                    Unanswered::OutOfTime
                } else {
                    Unanswered::Lost(e)
                }
            })
        })
    }

    /// How the worker ended, where `e` says that it did: it closes its end of a pipe only by that.
    fn status(&mut self, e: &io::Error) -> Option<String> {
        matches!(
            e.kind(),
            io::ErrorKind::UnexpectedEof | io::ErrorKind::BrokenPipe
        )
        .then(|| match self.child.wait() {
            Ok(status) => status.to_string(),
            Err(e) => e.to_string(),
        })
    }

    /// Why the render this worker was asked for has no answer.
    fn failed(mut self, e: &io::Error) -> RenderError {
        failure(match self.status(e) {
            Some(status) => format!(
                "the chat template ended the process it rendered in ({status}): it needs more \
                 stack or memory than a render may take"
            ),
            None => format!("the chat template's render gave no answer: {e}"),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // It may have ended already, and nothing can act on a failure here.
        self.child.kill().ok();
        self.child.wait().ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_past_the_limit_or_cut_short_is_refused() {
        let mut stream = Vec::new();
        write_frame(&mut stream, b"four").unwrap();
        assert_eq!(read_frame(&mut &stream[..], 4).unwrap(), b"four");
        let err = read_frame(&mut &stream[..], 3).unwrap_err();
        assert!(err.to_string().contains("past the limit of 3"), "{err}");
        let err = read_frame(&mut &stream[..stream.len() - 1], 4).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    /// A worker that cannot start says why, and does not blame the template. Where its program is
    /// stays out of an error that a server passes on.
    #[test]
    fn a_worker_that_does_not_start_says_why() {
        let start = |program| match Worker::start(program, Instant::now() + RENDER_TIME_MAX) {
            Ok(_) => panic!("none of these is a worker"),
            Err(e) => e.to_string(),
        };
        let says = |err: &str| {
            assert!(
                err.starts_with("cannot start the process chat templates render in: "),
                "{err}"
            );
            assert!(err.ends_with("able to run itself again"), "{err}");
        };
        let err = start(Command::new("/no-such-directory/infr"));
        says(&err);
        assert!(!err.contains("no-such-directory"), "{err}");
        // The unit tests' own harness, which knows no such argument.
        let err = start(infr_plat::helper::command().unwrap());
        says(&err);
        assert!(err.contains("it ended at once ("), "{err}");
        // What another version of this program says first.
        #[cfg(unix)]
        {
            let mut other = Command::new("sh");
            other.args(["-c", r"printf '\013\0\0\0\0\0\0\0ready 0.0.0'"]);
            let err = start(other);
            assert!(err.contains("replaced by version 0.0.0"), "{err}");

            let mut silent = Command::new("sh");
            silent.args(["-c", "exec sleep 60"]);
            let began = Instant::now();
            let err = match Worker::start(silent, began) {
                Ok(_) => panic!("it is not a worker"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("before it was ready"), "{err}");
            assert!(began.elapsed() < RENDER_TIME_MAX / 2, "not ended in time");
        }
    }

    /// One that is not ready to be run again as a worker is not run again.
    #[test]
    fn a_program_that_did_not_ask_for_workers_has_none() {
        assert!(pool().is_none());
        assert_eq!(start(), Ok(()));
    }

    #[test]
    fn a_fixed_clock_round_trips_through_the_worker_protocol() {
        const SECS: i64 = 1_720_180_800; // 2024-07-05 12:00:00 UTC
        let fixed = UNIX_EPOCH + Duration::from_secs(SECS as u64);
        let bytes = write_job(RenderJob {
            template: "{{ strftime_now('%d %b %Y') }}",
            msgs: vec![],
            tools: Value::Null,
            bos_token: "",
            eos_token: "",
            add_generation_prompt: false,
            enable_thinking: false,
            reasoning_effort: None,
            now: Some(fixed),
        });
        let owned = read_job(&bytes).unwrap();
        assert_eq!(owned.now_unix_secs, Some(SECS));
        let expected = infr_plat::localtime::strftime_local("%d %b %Y", fixed).unwrap();
        assert_eq!(owned.render().unwrap(), expected);

        let live_bytes = write_job(RenderJob {
            template: "ok",
            msgs: vec![],
            tools: Value::Null,
            bos_token: "",
            eos_token: "",
            add_generation_prompt: false,
            enable_thinking: false,
            reasoning_effort: None,
            now: None,
        });
        let live_owned = read_job(&live_bytes).unwrap();
        assert_eq!(live_owned.now_unix_secs, None);
        assert_eq!(live_owned.render().unwrap(), "ok");

        // Omitting `now_unix_secs` defaults to `None`.
        let legacy = br#"{"template":"ok","msgs":[],"tools":null,"bos_token":"","eos_token":"","add_generation_prompt":false,"enable_thinking":false}"#;
        let legacy_owned = read_job(legacy).unwrap();
        assert_eq!(legacy_owned.now_unix_secs, None);
    }

    /// An effort reaches the template, and without one the variable is not defined.
    #[test]
    fn the_reasoning_effort_round_trips_through_the_worker_protocol() {
        for (reasoning_effort, printed) in [(Some("low"), "low"), (None, "undefined")] {
            let bytes = write_job(RenderJob {
                template: "{{ reasoning_effort if reasoning_effort is defined else 'undefined' }}",
                msgs: vec![],
                tools: Value::Null,
                bos_token: "",
                eos_token: "",
                add_generation_prompt: false,
                enable_thinking: true,
                reasoning_effort,
                now: None,
            });
            assert_eq!(read_job(&bytes).unwrap().render().unwrap(), printed);
        }
    }
}
