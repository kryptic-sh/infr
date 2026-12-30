//! Chat-template rendering: turn `(role, content)` messages into a prompt string via the GGUF's
//! embedded `tokenizer.chat_template` (a Jinja2 string). The single source of truth — every prompt
//! path funnels through [`render_chat_jinja`].

use std::cell::Cell;
use std::collections::HashMap;
use std::io::Read;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::{Instant, SystemTime};

use infr_core::WeightSource; // brings `Gguf::metadata()` into scope
use infr_core::config::Config;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;
use serde_json::Value;
use tknz::{TokenId, Tokenizer};

use crate::{ChatMessage, ThinkingVars};

/// Compiled-environment cache keyed by the raw template source. A GGUF's chat template never
/// changes across a process, but `serve` re-renders it on every request/turn — building the
/// minijinja `Environment` and re-parsing the (often large, HF tool-calling) template each time is
/// pure waste. Keyed by source so distinct templates don't collide; entry count is bounded by the
/// number of distinct templates loaded (one per model), so no eviction is needed.
type SharedEnv = Arc<minijinja::Environment<'static>>;
static ENV_CACHE: LazyLock<Mutex<HashMap<String, Arc<CacheSlot>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The place of one template in [`ENV_CACHE`], whose own lock is held only to look it up.
#[derive(Default)]
struct CacheSlot {
    env: OnceLock<SharedEnv>,
    /// Held while the template compiles.
    compiling: Mutex<()>,
}

thread_local! {
    /// Per-render clock override for `strftime_now`, scoped to one [`render_compiled`] call by
    /// [`ClockGuard`]. `None` reads [`SystemTime::now`].
    static RENDER_NOW: Cell<Option<SystemTime>> = const { Cell::new(None) };
}

/// Restores [`RENDER_NOW`] to its prior value on drop (including unwinds) so a fixed-clock render
/// never leaks its timestamp to a later render on the same thread.
struct ClockGuard(Option<SystemTime>);

impl ClockGuard {
    fn enter(now: Option<SystemTime>) -> Self {
        Self(RENDER_NOW.with(|cell| cell.replace(now)))
    }
}

impl Drop for ClockGuard {
    fn drop(&mut self) {
        RENDER_NOW.with(|cell| cell.set(self.0));
    }
}

/// Instruction budget for ONE render ([`minijinja::Environment::set_fuel`], per-render, not
/// per-process).
///
/// The chat template is untrusted input: it arrives as `tokenizer.chat_template` inside a GGUF
/// somebody published, and infr executes it on every prompt. Without a bound a template that loops
/// would keep its core, and under `infr serve` the `--parallel` slot its request holds. minijinja's
/// cap on `range()` does not bound the work of a render.
///
/// The limit is far above what real templates spend, a long conversation with many tools
/// included, even in the costliest ones: gemma-4's runs a backward pre-scan over the earlier
/// messages for each message, so its cost grows with the square of their number. It is
/// self-limiting in wall-clock terms too: a render that does exhaust it has already spent on the
/// order of a CPU-second building a PROMPT, which is itself the pathology, not the work.
///
/// Symptom when the limit IS hit: `tmpl.render` returns `minijinja::Error` with
/// `ErrorKind::OutOfFuel` ("ran out of fuel"), which [`render_core`] wraps as
/// [`TemplateError::Render`] — so `serve` logs it and answers a `500`, and `infr run`
/// stops with it, exactly as for any other malformed template (there is no fallback prompt
/// format). Nothing hangs and no slot leaks.
pub const CHAT_TEMPLATE_FUEL: u64 = 100_000_000;

/// Largest pad width or count a template may hand a native helper whose argument is parsed
/// exactly (`tojson(indent=)`, the `indent` filter, `|batch` and `|slice`), and the longest format
/// `strftime_now` takes. `str.format` format strings have their own, looser bound:
/// [`FORMAT_NUMBER_MAX`].
///
/// [`CHAT_TEMPLATE_FUEL`] counts template INSTRUCTIONS; the work inside one native call is free to
/// it. These helpers build or size something from a number the template chose, so without a bound
/// one instruction could panic on capacity overflow or allocate without limit. Real templates use
/// single digits (`tojson(indent=4)`, `"{:>2}"`); this leaves orders of magnitude of headroom above
/// that.
pub const TEMPLATE_WIDTH_MAX: usize = 1024;

/// Largest SUM of the numbers a `str.format` / `|format` format string may contain anywhere in its
/// text (see [`digit_run_total`]).
///
/// What this bounds: the padding ONE `format` call can produce, in total. Every width and precision
/// the formatter pads or rounds to is one of the string's digit runs, and every field is rendered,
/// so the call pads at most this much however many fields it has (times the fill character's
/// UTF-8 length). That is why the sum is bounded, not the largest run.
///
/// Separate from [`TEMPLATE_WIDTH_MAX`] because this check is an over-approximation: it reads every
/// digit run in the string, the literal text between fields included, since the spec grammar is
/// not ours to re-implement. The exact-helper limit would refuse ordinary text — a year, a token
/// count — and a refused template makes the model unusable. This much padding is harmless, and no
/// legitimate format string's numbers add up to more.
pub const FORMAT_NUMBER_MAX: usize = 1 << 20;

/// Largest precision a conversion of a format string may ask of an argument other than a string,
/// which a precision only cuts.
///
/// minijinja hands a precision to Rust's formatter, which panics past `u16::MAX`, and its `g`
/// conversion asks that formatter for up to three digits more than the precision.
pub const FORMAT_PRECISION_MAX: usize = u16::MAX as usize - 3;

/// Largest chat template compiled, in bytes of source; a longer one is refused. Far above the
/// templates models ship.
pub const CHAT_TEMPLATE_BYTES_MAX: usize = 256 * 1024;

/// The stack of the thread a template renders on, and of the one it is compiled on apart from what
/// its length asks for. Recursion through macros, blocks and loops in a render, and through
/// brackets, calls and blocks in a compile, stops at minijinja's own depth limits.
const TEMPLATE_STACK_BASE: usize = 16 << 20;

/// Stack per byte of template source. minijinja builds an operator chain, a chain of `elif`s or a
/// run of unary operators as a tree as deep as the chain is long, and parses, folds, compiles and
/// drops it recursively. This covers the densest chain in an unoptimized build, where the frames
/// are largest: see the test `the_compile_stack_per_byte_covers_every_chain`.
const COMPILE_STACK_PER_BYTE: usize = 2560;

/// Build a minijinja `Environment` with the full infr jinja surface (pycompat, `raise_exception`,
/// `strftime_now`, `tojson` as llama.cpp writes it, transformers' `generation` tag), a
/// [`CHAT_TEMPLATE_FUEL`] execution bound, and the given chat template compiled under `"chat"`.
fn build_env(template: &str) -> Result<minijinja::Environment<'static>, minijinja::Error> {
    let mut env = minijinja::Environment::new();
    // Bound the render before anything else — see CHAT_TEMPLATE_FUEL for why an untrusted template
    // must never be handed an unbounded interpreter. The tracker is created per render, so the
    // budget is not consumed across the cached environment's lifetime.
    env.set_fuel(Some(CHAT_TEMPLATE_FUEL));
    // The reference renders chat templates with Jinja's `trim_blocks` and `lstrip_blocks` on:
    // llama.cpp's lexer (`common/jinja/lexer.cpp`, `opt_trim_blocks` / `opt_lstrip_blocks`)
    // always applies both, and the Jinja2 environments llama.cpp checks itself against
    // (`tests/test-jinja.cpp`, `scripts/jinja/jinja-tester.py`) set both. They drop the newline
    // right after a `%}` or `#}`, and the spaces between a line's start and a `{%` or `{#`.
    // Without them the model is fed whitespace llama.cpp never sends (SmolLM3's render started
    // with a stray "\n"). Neither applies to `{{ }}`, in either engine. minijinja's default of
    // dropping one trailing newline from the template source already matches the reference.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    // HF chat templates lean on Python str/dict/list methods (`.get`, `.items`, `.strip`, …) that
    // minijinja core doesn't implement — pycompat supplies them (e.g. gemma4's tool-calling template).
    // `str.format` pads to a width the template wrote, so it is bounded like the filters below.
    // An argument that only meets `str()` fields is converted as Python's `str()` writes it.
    env.set_unknown_method_callback(|state, value, method, args| {
        if let ("format", Some(fmt)) = (method, value.as_str()) {
            check_format("str.format", fmt)?;
            let args = crate::pyformat::str_format_args(fmt, args)?;
            crate::pyformat::check_str_format_precisions(fmt, &args)?;
            return minijinja_contrib::pycompat::unknown_method_callback(
                state, value, method, &args,
            );
        }
        minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
    });
    // Every way a template turns a non-string into text writes it as Python's Jinja2 does
    // (`True`, `None`, `1e-07`, `{'a': [1, 'x']}`): see `crate::pystr`.
    env.set_formatter(crate::pystr::formatter);
    env.add_filter("string", crate::pystr::string_filter);
    env.add_filter("join", crate::pystr::join_filter);
    env.add_filter("upper", crate::pystr::upper_filter);
    env.add_filter("lower", crate::pystr::lower_filter);
    env.add_filter("capitalize", crate::pystr::capitalize_filter);
    env.add_filter("title", crate::pystr::title_filter);
    env.add_filter("trim", crate::pystr::trim_filter);
    env.add_filter("replace", crate::pystr::replace_filter);
    env.add_filter("center", crate::pystr::center_filter);
    env.add_filter("wordcount", crate::pystr::wordcount_filter);
    env.add_filter("striptags", crate::pystr::striptags_filter);
    env.add_filter("int", crate::pynum::int_filter);
    env.add_filter("float", crate::pynum::float_filter);
    env.add_filter("round", crate::pynum::round_filter);
    env.add_test("iterable", is_iterable);
    env.add_test("sequence", is_sequence);
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, minijinja::Error> { Err(raise_error(msg)) },
    );
    // `strftime_now(format)` — llama.cpp-minja parity: Llama-3.x templates stamp
    // `Today Date: {{ strftime_now("%d %b %Y") }}` (guarded by `is defined`, so defining it
    // switches those templates from their hardcoded fallback date to the real one).
    // The format string is the template's, so it is untrusted: `strftime_local` accepts only the
    // conversions every supported C library implements and reports anything else, which is
    // surfaced here as a template error. Its length is bounded like the widths below: each
    // conversion in it is a C library call, which the fuel bound does not see.
    env.add_function(
        "strftime_now",
        |fmt: String| -> Result<String, minijinja::Error> {
            check_width("strftime_now format length", fmt.len())?;
            let now = RENDER_NOW.with(Cell::get).unwrap_or_else(SystemTime::now);
            infr_plat::localtime::strftime_local(&fmt, now).map_err(|err| {
                minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    format!("strftime_now: invalid format string {fmt:?}: {err}"),
                )
            })
        },
    );
    // `tojson` as the reference writes it (Python's `json.dumps` separators, no HTML escaping),
    // in place of minijinja's compact, HTML-escaping one. The reference also has it as a function.
    env.add_filter("tojson", crate::tojson::tojson_filter);
    env.add_function("tojson", crate::tojson::tojson_function);
    // minijinja's own `indent` and printf-style `format` filters, behind the same width bound;
    // `format` takes each `%s` argument as Python's `str()` writes it, like `str.format`.
    env.add_filter(
        "indent",
        |value: minijinja::value::StringInput<'_>,
         width: Option<usize>,
         first: Option<bool>,
         blank: Option<bool>,
         kwargs: minijinja::value::Kwargs|
         -> Result<minijinja::Value, minijinja::Error> {
            let asked = match width {
                Some(w) => Some(w),
                None => kwargs.get::<Option<usize>>("width")?,
            };
            check_width("indent", asked.unwrap_or(0))?;
            minijinja::filters::indent(value, width, first, blank, kwargs)
        },
    );
    env.add_filter(
        "format",
        |state: &minijinja::State,
         fmt: &minijinja::Value,
         args: minijinja::value::Rest<minijinja::Value>|
         -> Result<minijinja::Value, minijinja::Error> {
            // Jinja2 formats `str(value)`, whatever the value is.
            let fmt = crate::pystr::string_filter(fmt)?;
            let text = fmt.as_str().unwrap_or_default();
            check_format("format", text)?;
            let args = minijinja::value::Rest(crate::pyformat::printf_args(text, &args)?);
            crate::pyformat::check_printf_precisions(text, &args)?;
            minijinja::filters::format(state, &fmt, args)
        },
    );
    // `|batch(n)` / `|slice(n)`: `Vec::with_capacity(n)` before an item is looked at.
    env.add_filter(
        "batch",
        |state: &minijinja::State,
         value: minijinja::Value,
         count: usize,
         fill_with: Option<minijinja::Value>|
         -> Result<minijinja::Value, minijinja::Error> {
            check_width("batch", count)?;
            minijinja::filters::batch(state, value, count, fill_with)
        },
    );
    env.add_filter(
        "slice",
        |state: &minijinja::State,
         value: minijinja::Value,
         count: usize,
         fill_with: Option<minijinja::Value>|
         -> Result<minijinja::Value, minijinja::Error> {
            check_width("slice", count)?;
            minijinja::filters::slice(state, value, count, fill_with)
        },
    );
    // Hugging Face's `{% generation %}` tag, which minijinja cannot register, as the `{% with %}`
    // block that scopes its body the same way.
    let template = crate::generation::rewrite_generation_tags(template)?;
    env.add_template_owned("chat", template.into_owned())?;
    Ok(env)
}

/// Jinja2's `iterable` test (`iter(value)` succeeds): false for none, a bool and a number,
/// which minijinja's own test calls iterable. Nemotron 3 Nano and Qwen3-Coder ask
/// `tools is iterable and tools | length > 0`, which minijinja's answer turned into an error on
/// every conversation without tools.
fn is_iterable(value: &minijinja::Value) -> bool {
    use minijinja::value::ValueKind as K;
    matches!(
        value.kind(),
        K::Undefined | K::String | K::Bytes | K::Seq | K::Map | K::Iterable
    )
}

/// Jinja2's `sequence` test (`len(value)` and `value.__getitem__` both exist): true for a string,
/// a dict and an undefined value as well as a list; false for a lazy iterable (`reverse`, `map`),
/// as for Python's iterators. minijinja's slice of a list is lazy too, where Python's is a list:
/// a gap pinned in `tests/jinja2_text.rs`.
fn is_sequence(value: &minijinja::Value) -> bool {
    use minijinja::value::ValueKind as K;
    matches!(
        value.kind(),
        K::Undefined | K::String | K::Bytes | K::Seq | K::Map
    )
}

/// Refuse a template-chosen width above [`TEMPLATE_WIDTH_MAX`] before any helper allocates it.
pub fn check_width(what: &str, width: usize) -> Result<(), minijinja::Error> {
    check_bound(what, width, TEMPLATE_WIDTH_MAX)
}

/// Refuse a format string whose numbers add up to more than [`FORMAT_NUMBER_MAX`], before the
/// formatter pads or rounds to any of them.
fn check_format(what: &str, fmt: &str) -> Result<(), minijinja::Error> {
    check_bound(what, digit_run_total(fmt), FORMAT_NUMBER_MAX)
}

pub fn check_bound(what: &str, n: usize, limit: usize) -> Result<(), minijinja::Error> {
    if n <= limit {
        return Ok(());
    }
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        format!("{what}: {n} exceeds the chat-template limit of {limit}"),
    ))
}

/// The sum, saturating, of every run of ASCII digits anywhere in `fmt`, each read as a number
/// (`usize::MAX` when it does not fit) — an OVER-approximation of the total width and precision the
/// format string can ask minijinja's formatter for across all of its fields.
///
/// Deliberately not a parse of the spec grammar: minijinja accepts `}` as a fill character
/// (`{:}>99}`) and inside an index (`{0[}]:99}`), so a scanner that ends a field at the first `}`
/// misses the width, and any re-implementation of the grammar can drift from the real one the same
/// way. Every number the formatter could read is in this set, so nothing can slip past it; the
/// cost is that literal text is judged too, which is why its bound ([`FORMAT_NUMBER_MAX`]) is far
/// above any number a template writes as text.
fn digit_run_total(fmt: &str) -> usize {
    fmt.split(|c: char| !c.is_ascii_digit())
        .filter(|run| !run.is_empty())
        .map(|run| run.parse::<usize>().unwrap_or(usize::MAX))
        .fold(0, usize::saturating_add)
}

/// The stack compiling a template of `len` bytes takes.
const fn compile_stack(len: usize) -> usize {
    TEMPLATE_STACK_BASE + len * COMPILE_STACK_PER_BYTE
}

/// Run `work` on a new thread with `stack` bytes of stack, so that the caller's stack need not hold
/// what a template recurses through. A thread the system refuses, or `work` panicking, is an error.
fn on_template_thread<T: Send>(
    stack: usize,
    work: impl FnOnce() -> Result<T, minijinja::Error> + Send,
) -> Result<T, minijinja::Error> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("chat-template".into())
            .stack_size(stack)
            .spawn_scoped(scope, work)
            .map_err(|e| {
                invalid(format!(
                    "cannot start a thread with {stack} bytes of stack for the chat template: {e}"
                ))
            })?
            .join()
            .map_err(|_| invalid("the chat template thread panicked".to_owned()))?
    })
}

fn env_cache() -> MutexGuard<'static, HashMap<String, Arc<CacheSlot>>> {
    ENV_CACHE
        .lock()
        .expect("nothing panics while this lock is held: it only reads and edits the map")
}

fn invalid(detail: String) -> minijinja::Error {
    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, detail)
}

/// The cached `Environment` of `template`, if it has been compiled.
fn compiled_env(template: &str) -> Option<SharedEnv> {
    env_cache().get(template)?.env.get().cloned()
}

/// Fetch (or build + cache) the compiled `Environment` for `template`, which `build` compiles.
///
/// A template is compiled once: requests for it that arrive while it compiles wait for that one
/// compile, under its own [`CacheSlot`], and no other template's render waits. A compile that fails,
/// by an error or a panic, leaves nothing cached.
///
/// A miss compiles on the calling thread, which needs [`compile_stack`] for the template.
fn cached_env(
    template: &str,
    build: impl FnOnce(&str) -> Result<minijinja::Environment<'static>, minijinja::Error>,
) -> Result<SharedEnv, minijinja::Error> {
    loop {
        let slot = env_cache().entry(template.to_owned()).or_default().clone();
        let _compiling = slot.compiling.lock().expect(
            "nothing panics while this lock is held: a compile's panic is caught and comes back \
             as an error",
        );
        if let Some(env) = slot.env.get() {
            return Ok(env.clone());
        }
        // The compile this one waited for failed and took the slot out of the cache.
        if !env_cache()
            .get(template)
            .is_some_and(|cached| Arc::ptr_eq(cached, &slot))
        {
            continue;
        }
        // Unwind safety: what `build` leaves behind when it panics is not looked at again.
        let built = std::panic::catch_unwind(AssertUnwindSafe(|| build(template)))
            .unwrap_or_else(|_| Err(invalid("compiling the chat template panicked".to_owned())));
        return match built {
            Ok(env) => Ok(slot.env.get_or_init(|| Arc::new(env)).clone()),
            Err(e) => {
                env_cache().remove(template);
                Err(e)
            }
        };
    }
}

/// The message a template gave `raise_exception`, attached as the source of the error it raises so
/// [`TemplateError::raised`] can tell it from a fault of the template itself: both are
/// `InvalidOperation`.
#[derive(Debug)]
struct TemplateRaised(String);

impl std::fmt::Display for TemplateRaised {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TemplateRaised {}

/// The error `raise_exception(msg)` returns, marked with [`TemplateRaised`].
fn raise_error(msg: String) -> minijinja::Error {
    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg.clone())
        .with_source(TemplateRaised(msg))
}

/// Why a chat-template render failed — so serve/CLI callers can surface the ACTUAL jinja error
/// (e.g. a template construct the renderer doesn't support) instead of a generic "no template".
#[derive(Debug)]
pub enum TemplateError {
    /// The GGUF has no `tokenizer.chat_template` metadata at all.
    NoTemplate,
    /// The embedded template failed to parse or render.
    Render(RenderError),
}

impl std::fmt::Display for TemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTemplate => {
                write!(f, "model GGUF has no `tokenizer.chat_template`")
            }
            Self::Render(e) => write!(f, "chat template failed to render: {e}"),
        }
    }
}

impl std::error::Error for TemplateError {}

/// Why a template did not compile or render, in the engine's words, or how its render ended
/// without an answer (see [`crate::worker`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderError {
    pub(crate) message: String,
    pub(crate) raised: Option<String>,
    /// The render got no answer (out of time, a worker lost or not started), which says nothing
    /// lasting about the template.
    pub(crate) transient: bool,
}

impl RenderError {
    /// See [`TemplateError::raised`].
    pub fn raised(&self) -> Option<&str> {
        self.raised.as_deref()
    }

    /// A render that got no answer, for the tests of what a caller does with one.
    #[doc(hidden)]
    pub fn no_answer() -> Self {
        Self {
            message: "the render got no answer".into(),
            raised: None,
            transient: true,
        }
    }

    /// Whether the render got no answer (out of time, a worker lost or not started), which
    /// says nothing lasting about the template; `false` for an error of the template's own.
    pub fn is_transient(&self) -> bool {
        self.transient
    }
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RenderError {}

impl From<minijinja::Error> for RenderError {
    /// The message a template gave `raise_exception` is looked for along the whole `source()`
    /// chain: minijinja wraps the error of an `include`, a `super()` block or a recursion, so the
    /// raise is not always the outermost one.
    fn from(e: minijinja::Error) -> Self {
        let chain = std::iter::successors(Some(&e as &(dyn std::error::Error + 'static)), |err| {
            err.source()
        });
        let raised = chain
            .filter_map(|err| err.downcast_ref::<TemplateRaised>())
            .map(|raised| raised.0.clone())
            .next();
        Self {
            message: format!("{e:#}"),
            raised,
            transient: false,
        }
    }
}

impl TemplateError {
    /// The message the template passed to `raise_exception`, when that is what stopped the render:
    /// the template refusing the messages it was given (roles that do not alternate, a system
    /// message it forbids), a fault of the request rather than of the server. `None` for every
    /// other failure.
    pub fn raised(&self) -> Option<&str> {
        match self {
            Self::Render(e) => e.raised(),
            Self::NoTemplate => None,
        }
    }
}

/// Why reading or validating a chat-template file failed.
#[derive(Debug)]
pub enum TemplateFileError {
    /// Opening or reading the file failed.
    Io {
        /// The path that could not be read.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
    /// The file exceeds [`CHAT_TEMPLATE_BYTES_MAX`].
    TooLarge {
        /// The path whose size exceeded the limit.
        path: PathBuf,
        /// The file's size in bytes (at least [`CHAT_TEMPLATE_BYTES_MAX`] + 1).
        size: u64,
    },
    /// The file is not valid UTF-8.
    Utf8 {
        /// The path that held invalid UTF-8.
        path: PathBuf,
        /// The UTF-8 error.
        source: std::string::FromUtf8Error,
    },
    /// The file's contents failed to parse as a chat template.
    Parse {
        /// The path whose template failed to compile.
        path: PathBuf,
        /// The template engine's error.
        source: RenderError,
    },
}

impl std::fmt::Display for TemplateFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "chat template file `{}`: {source}", path.display())
            }
            Self::TooLarge { path, size } => write!(
                f,
                "chat template file `{}` is {size} bytes; the limit is {CHAT_TEMPLATE_BYTES_MAX}",
                path.display()
            ),
            Self::Utf8 { path, source } => write!(
                f,
                "chat template file `{}` is not valid UTF-8: {source}",
                path.display()
            ),
            Self::Parse { path, source } => write!(
                f,
                "chat template file `{}` failed to parse: {source}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for TemplateFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::TooLarge { .. } => None,
            Self::Utf8 { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
        }
    }
}

/// Read a chat template from `path` and compile it so a missing, unreadable, non-UTF-8, oversized
/// or syntactically invalid file fails at startup rather than on the first render.
///
/// # Errors
///
/// Returns a [`TemplateFileError`] naming `path` if the file cannot be opened or read, exceeds
/// [`CHAT_TEMPLATE_BYTES_MAX`], is not valid UTF-8, or fails to compile in the chat-template
/// Jinja environment.
pub fn load_template_file(path: &Path) -> Result<String, TemplateFileError> {
    let file = std::fs::File::open(path).map_err(|source| TemplateFileError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let limit = CHAT_TEMPLATE_BYTES_MAX as u64;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|source| TemplateFileError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if bytes.len() > CHAT_TEMPLATE_BYTES_MAX {
        let read = bytes.len() as u64;
        let size = std::fs::metadata(path)
            .ok()
            .map(|m| m.len())
            .filter(|&n| n > limit)
            .unwrap_or(read);
        return Err(TemplateFileError::TooLarge {
            path: path.to_path_buf(),
            size,
        });
    }
    let template = String::from_utf8(bytes).map_err(|source| TemplateFileError::Utf8 {
        path: path.to_path_buf(),
        source,
    })?;
    compile_template(&template).map_err(|source| TemplateFileError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(template)
}

/// Compile `template` on a sized template thread (and cache the environment) without rendering it.
fn compile_template(template: &str) -> Result<(), RenderError> {
    if template.len() > CHAT_TEMPLATE_BYTES_MAX {
        return Err(RenderError::from(invalid(format!(
            "the chat template is {} bytes; the limit is {CHAT_TEMPLATE_BYTES_MAX}",
            template.len()
        ))));
    }
    if compiled_env(template).is_some() {
        return Ok(());
    }
    let stack = compile_stack(template.len());
    on_template_thread(stack, move || {
        cached_env(template, build_env)?;
        Ok(())
    })
    .map_err(RenderError::from)
}

/// THE jinja chat renderer — turns `(role, content)` messages into a prompt via the GGUF's embedded
/// `tokenizer.chat_template`. Template handling (pycompat, `enable_thinking`, bos/eos, tools) lives
/// here so every caller (single-turn, multi-turn, CPU + GPU backends) shares it. A missing template
/// and one that fails to render are [`TemplateError`]s (there is no fallback prompt format).
///
/// `cfg` supplies the knobs this renderer reads — `sampling.think` (`INFR_THINK`) and
/// `debug.chat` (`INFR_DEBUG_CHAT`). It is a BORROWED parameter rather than a field on a renderer
/// struct because `infr-chat` deliberately owns no state at all (no model, no backend, no cache
/// beyond the compiled-template memo): every entry point here is a pure function of its inputs, and
/// the config is one of those inputs. Callers that DO own a renderer — `SeamModel`,
/// `infr_llama::chat::OaiRenderer` — hold the `Arc<Config>` and hand out a borrow.
pub fn render_chat_jinja(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    messages: &[(&str, &str)],
    add_generation_prompt: bool,
    cfg: &Config,
) -> Result<String, TemplateError> {
    render_chat_jinja_with_at(
        gguf,
        tokenizer,
        eos,
        None,
        messages,
        add_generation_prompt,
        cfg,
        None,
    )
}

/// [`render_chat_jinja`] with an optional caller-supplied `template_override` that replaces the
/// GGUF's embedded `tokenizer.chat_template` (and lets a GGUF without one render).
///
/// # Errors
///
/// Returns [`TemplateError::NoTemplate`] when `template_override` is `None` and the GGUF has no
/// `tokenizer.chat_template`, or [`TemplateError::Render`] when the template fails to compile or
/// render.
pub fn render_chat_jinja_with(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    template_override: Option<&str>,
    messages: &[(&str, &str)],
    add_generation_prompt: bool,
    cfg: &Config,
) -> Result<String, TemplateError> {
    render_chat_jinja_with_at(
        gguf,
        tokenizer,
        eos,
        template_override,
        messages,
        add_generation_prompt,
        cfg,
        None,
    )
}

/// [`render_chat_jinja`] with a caller-supplied instant for `strftime_now` (`None` reads
/// [`SystemTime::now`]), so templates that stamp a date into their system block render
/// identically on every day.
///
/// # Errors
///
/// Returns [`TemplateError::NoTemplate`] if the GGUF has no `tokenizer.chat_template`, or
/// [`TemplateError::Render`] if rendering fails.
pub fn render_chat_jinja_at(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    messages: &[(&str, &str)],
    add_generation_prompt: bool,
    cfg: &Config,
    now: Option<SystemTime>,
) -> Result<String, TemplateError> {
    render_chat_jinja_with_at(
        gguf,
        tokenizer,
        eos,
        None,
        messages,
        add_generation_prompt,
        cfg,
        now,
    )
}

/// [`render_chat_jinja`] with both an optional `template_override` and a caller-supplied instant
/// for `strftime_now`.
///
/// # Errors
///
/// Returns [`TemplateError::NoTemplate`] when `template_override` is `None` and the GGUF has no
/// `tokenizer.chat_template`, or [`TemplateError::Render`] when the template fails to compile or
/// render.
#[expect(
    clippy::too_many_arguments,
    reason = "a public entry point; each argument is a separate input of one render"
)]
pub fn render_chat_jinja_with_at(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    template_override: Option<&str>,
    messages: &[(&str, &str)],
    add_generation_prompt: bool,
    cfg: &Config,
    now: Option<SystemTime>,
) -> Result<String, TemplateError> {
    let msgs: Vec<Value> = messages
        .iter()
        .map(|(r, c)| serde_json::json!({ "role": r, "content": c }))
        .collect();
    render_core(
        gguf,
        tokenizer,
        eos,
        template_override,
        msgs,
        Value::Null,
        add_generation_prompt,
        cfg,
        ThinkingVars::flag(thinking_enabled(cfg)),
        now,
    )
}

/// Render OpenAI-shaped [`ChatMessage`]s (full multi-turn history WITH tool calls + results) plus an
/// optional `tools` spec through the GGUF's embedded chat template. This is the tool-calling entry
/// point: the model's OWN template renders the tool definitions and wraps prior `tool_calls` /
/// `tool` results in its native format — so infr never hardcodes a per-model tool syntax.
///
/// `tools` is the request's OpenAI `tools` array (`[{type:"function", function:{name, parameters}}]`)
/// or `None`. Assistant `tool_calls` are emitted as `{type:"function", function:{name, arguments}}`
/// with `arguments` as a JSON object (templates `| tojson` it).
///
/// Errors carry the real cause ([`TemplateError`]), which serve logs; a template's own refusal
/// (`raise_exception`) it answers with that message, as the request's fault.
pub fn render_chat_oai(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    add_generation_prompt: bool,
    cfg: &Config,
) -> Result<String, TemplateError> {
    render_chat_oai_thinking(
        gguf,
        tokenizer,
        eos,
        messages,
        tools,
        add_generation_prompt,
        cfg,
        thinking_enabled(cfg),
    )
}

/// [`render_chat_oai`] with the template's `enable_thinking` given per call instead of read from
/// `sampling.think` — for a request that must not reason (serve's `response_format`, whose
/// grammar constrains the whole reply).
#[expect(
    clippy::too_many_arguments,
    reason = "a public entry point; each argument is a separate input of one render"
)]
pub fn render_chat_oai_thinking(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    add_generation_prompt: bool,
    cfg: &Config,
    enable_thinking: bool,
) -> Result<String, TemplateError> {
    render_chat_oai_thinking_with(
        gguf,
        tokenizer,
        eos,
        None,
        messages,
        tools,
        add_generation_prompt,
        cfg,
        ThinkingVars::flag(enable_thinking),
    )
}

/// [`render_chat_oai_thinking`] with an optional caller-supplied `template_override` that replaces
/// the GGUF's embedded `tokenizer.chat_template` (and lets a GGUF without one render).
///
/// # Errors
///
/// Returns [`TemplateError::NoTemplate`] when `template_override` is `None` and the GGUF has no
/// `tokenizer.chat_template`, or [`TemplateError::Render`] when the template fails to compile or
/// render.
#[expect(
    clippy::too_many_arguments,
    reason = "a public entry point; each argument is a separate input of one render"
)]
pub fn render_chat_oai_thinking_with(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    template_override: Option<&str>,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    add_generation_prompt: bool,
    cfg: &Config,
    thinking: ThinkingVars,
) -> Result<String, TemplateError> {
    let msgs: Vec<Value> = messages.iter().map(message_to_json).collect();
    let tools = tools.cloned().unwrap_or(Value::Null);
    render_core(
        gguf,
        tokenizer,
        eos,
        template_override,
        msgs,
        tools,
        add_generation_prompt,
        cfg,
        thinking,
        None,
    )
}

/// Build the template's per-message dict, preserving the reasoning and tool round-trip fields the
/// HF chat templates read (`reasoning_content`, `tool_calls`, `tool_call_id`, `name`).
pub fn message_to_json(m: &ChatMessage) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("role".into(), m.role.clone().into());
    obj.insert("content".into(), m.content.clone().into());
    if let Some(rc) = &m.reasoning_content {
        obj.insert("reasoning_content".into(), rc.clone().into());
    }
    if let Some(calls) = &m.tool_calls {
        let arr: Vec<Value> = calls
            .iter()
            .map(|c| {
                let mut call = serde_json::json!({
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments },
                });
                if let Some(id) = &c.id {
                    call["id"] = id.clone().into();
                }
                call
            })
            .collect();
        obj.insert("tool_calls".into(), Value::Array(arr));
    }
    if let Some(id) = &m.tool_call_id {
        obj.insert("tool_call_id".into(), id.clone().into());
    }
    if let Some(name) = &m.name {
        obj.insert("name".into(), name.clone().into());
    }
    Value::Object(obj)
}

/// Core renderer over a GGUF: pull the template + bos/eos out of the metadata, then delegate to
/// [`render_template`]. Shared by every entry point so template handling lives in ONE place.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of one render, handed on by the public entry points"
)]
fn render_core(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    template_override: Option<&str>,
    msgs: Vec<Value>,
    tools: Value,
    add_generation_prompt: bool,
    cfg: &Config,
    thinking: ThinkingVars,
    now: Option<SystemTime>,
) -> Result<String, TemplateError> {
    let template = match template_override {
        Some(t) => t,
        None => gguf
            .metadata()
            .str("tokenizer.chat_template")
            .ok_or(TemplateError::NoTemplate)?,
    };
    // BOS: the token the metadata's id names, else an empty string. No id is guessed: the one a
    // tokenizer family uses for BOS is another's EOS (2 in Llama-family GGUFs), which would open
    // the prompt with the end-of-sequence string.
    let bos = gguf
        .metadata()
        .get("tokenizer.ggml.bos_token_id")
        .and_then(MetaValue::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .and_then(|id| tokenizer.id_to_token(TokenId::new(id)))
        .unwrap_or_default();
    let eos_s = eos
        .and_then(|id| tokenizer.id_to_token(TokenId::new(id)))
        .unwrap_or_default();
    // Thinking is ON by default for every model whose template supports it — the key is simply
    // ignored by non-thinking templates, and thinking-capable models (Qwen3, Qwen3.5)
    // then behave the same under `infr run`/`serve` regardless of what their template's own
    // default is (Qwen3.5 defaults itself OFF via `enable_thinking is defined and is true`).
    // `thinking` is that default (`thinking_enabled`) unless the caller overrides it for one
    // render.
    match render_template_vars(
        template,
        msgs,
        tools,
        bos,
        eos_s,
        add_generation_prompt,
        thinking,
        now,
    ) {
        Ok(s) => {
            if cfg.debug.chat {
                tracing::info!("[chat-template] rendered:\n{s}\n[/chat-template]");
            }
            Ok(s)
        }
        Err(e) => {
            if cfg.debug.chat {
                tracing::info!("[chat-template] render error: {e}");
            }
            Err(TemplateError::Render(e))
        }
    }
}

/// The `enable_thinking` a render gets by default, from `sampling.think` (the renderer does not
/// read the process environment).
///
/// `INFR_THINK=0` turns thinking OFF; unset leaves it to the config file, on by default. The
/// env grammar is the config layer's, so it lives in exactly one place.
pub fn thinking_enabled(cfg: &Config) -> bool {
    cfg.sampling.think
}

/// Map OpenAI's `developer` role to `system` for templates that do not use the `<|channel|>`
/// format (matching llama.cpp's `workaround::map_developer_role_to_system`). Templates that only
/// render `system`/`user`/`assistant`/`tool` would otherwise silently drop `developer` messages.
fn map_developer_role(template: &str, msgs: &mut [Value]) {
    if template.contains("<|channel|>") {
        return;
    }
    for msg in msgs {
        if let Some(obj) = msg.as_object_mut()
            && obj.get("role").and_then(Value::as_str) == Some("developer")
        {
            obj.insert("role".into(), Value::String("system".into()));
        }
    }
}

/// Render a raw chat-template STRING with the full infr jinja environment (pycompat,
/// `raise_exception`, `tojson` as llama.cpp writes it, `strftime_now`) and prompt context
/// (`messages`, `tools`, bos/eos, `enable_thinking`). This is the GGUF-free seam — `render_core` wraps it, and
/// template-compat regression tests feed known templates (e.g. Llama-3.x) straight through it.
///
/// A program that renders the templates of model files calls [`crate::worker::init`] first in its
/// `main`, which gives every render a process of its own.
pub fn render_template(
    template: &str,
    msgs: Vec<Value>,
    tools: Value,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> Result<String, RenderError> {
    render_template_at(
        template,
        msgs,
        tools,
        bos_token,
        eos_token,
        add_generation_prompt,
        enable_thinking,
        None,
    )
}

/// [`render_template`] with a caller-supplied instant for `strftime_now` (`None` reads
/// [`SystemTime::now`]), so templates that stamp a date (Llama-3.x, SmolLM3) render identically
/// on every day.
///
/// # Errors
///
/// Returns [`RenderError`] if the template fails to compile or render, or if the worker process
/// fails or times out.
#[expect(
    clippy::too_many_arguments,
    reason = "a public entry point; each argument is a separate input of one render"
)]
pub fn render_template_at(
    template: &str,
    msgs: Vec<Value>,
    tools: Value,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    enable_thinking: bool,
    now: Option<SystemTime>,
) -> Result<String, RenderError> {
    render_template_vars(
        template,
        msgs,
        tools,
        bos_token,
        eos_token,
        add_generation_prompt,
        ThinkingVars::flag(enable_thinking),
        now,
    )
}

/// [`render_template_at`] with every thinking variable.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of one render"
)]
pub fn render_template_vars(
    template: &str,
    mut msgs: Vec<Value>,
    mut tools: Value,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    thinking: ThinkingVars,
    now: Option<SystemTime>,
) -> Result<String, RenderError> {
    map_developer_role(template, &mut msgs);
    crate::reasoning::replay_thinking_blocks(template, &mut msgs);
    crate::mistral::adapt_messages(template, &mut msgs);
    crate::harmony::adapt_messages(template, &mut msgs);
    crate::harmony::adapt_tools(template, &mut tools);
    let job = RenderJob {
        template,
        msgs,
        tools,
        bos_token,
        eos_token,
        add_generation_prompt,
        enable_thinking: thinking.enable_thinking,
        reasoning_effort: thinking.reasoning_effort,
        now,
    };
    match crate::worker::pool() {
        Some(pool) => pool.render(job),
        None => Ok(render_here(job)?),
    }
}

/// One render of the thinking probe's conversation, a single user turn, made as
/// `render_probe_of` makes every probe's. Exported for the test of that render's deadline.
pub fn render_probe(
    template: &str,
    thinking: ThinkingVars,
    deadline: Instant,
) -> Result<String, RenderError> {
    let msgs = vec![serde_json::json!({"role": "user", "content": "hi"})];
    render_probe_of(template, msgs, thinking, deadline)
}

/// One render of a probe's conversation `msgs`. The clock stands at a fixed instant, so that a
/// template that writes the time renders alike each time. Where renders go to a worker, it is
/// answered by `deadline` or not at all.
pub fn render_probe_of(
    template: &str,
    msgs: Vec<Value>,
    thinking: ThinkingVars,
    deadline: Instant,
) -> Result<String, RenderError> {
    let job = RenderJob {
        template,
        msgs,
        tools: Value::Null,
        bos_token: "",
        eos_token: "",
        add_generation_prompt: true,
        enable_thinking: thinking.enable_thinking,
        reasoning_effort: thinking.reasoning_effort,
        now: Some(SystemTime::UNIX_EPOCH),
    };
    match crate::worker::pool() {
        Some(pool) => pool.render_by(job, deadline),
        None => Ok(render_here(job)?),
    }
}

/// The inputs of one render, as [`render_template`] takes them.
pub struct RenderJob<'a> {
    pub template: &'a str,
    pub msgs: Vec<Value>,
    pub tools: Value,
    pub bos_token: &'a str,
    pub eos_token: &'a str,
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    /// The `reasoning_effort` variable, undefined where `None`.
    pub reasoning_effort: Option<&'a str>,
    /// Fixed instant for `strftime_now`; `None` reads [`SystemTime::now`].
    pub now: Option<SystemTime>,
}

/// Compile and render in this process, on a thread with the stack for it.
pub fn render_here(job: RenderJob<'_>) -> Result<String, minijinja::Error> {
    let template = job.template;
    if template.len() > CHAT_TEMPLATE_BYTES_MAX {
        return Err(invalid(format!(
            "the chat template is {} bytes; the limit is {CHAT_TEMPLATE_BYTES_MAX}",
            template.len()
        )));
    }
    // A template not yet compiled is compiled and rendered on the one thread.
    let cached = compiled_env(template);
    let stack = match cached {
        Some(_) => TEMPLATE_STACK_BASE,
        None => compile_stack(template.len()),
    };
    on_template_thread(stack, move || {
        let env = match cached {
            Some(env) => env,
            None => cached_env(template, build_env)?,
        };
        render_compiled(&env, job)
    })
}

/// The render of [`render_here`], with the template compiled and on the thread for it.
fn render_compiled(
    env: &minijinja::Environment<'static>,
    job: RenderJob<'_>,
) -> Result<String, minijinja::Error> {
    let _clock = ClockGuard::enter(job.now);
    let tmpl = env
        .get_template("chat")
        .expect("template was just added under this name");
    // The request's lists and dicts print as Python's `repr` wherever minijinja prints them.
    use crate::pyvalue::from_json;
    use minijinja::Value as V;
    let effort = job
        .reasoning_effort
        .map(|effort| ("reasoning_effort", V::from(effort)));
    let ctx = V::from_iter(effort.into_iter().chain([
        ("messages", from_json(&Value::Array(job.msgs))),
        ("tools", from_json(&job.tools)),
        ("add_generation_prompt", V::from(job.add_generation_prompt)),
        ("bos_token", V::from(job.bos_token)),
        ("eos_token", V::from(job.eos_token)),
        ("enable_thinking", V::from(job.enable_thinking)),
    ]));
    tmpl.render(ctx)
}

/// Single user turn through [`render_chat_jinja`] (`add_generation_prompt=true`). Shared by the GPU
/// and CPU one-shot paths so an instruct model answers coherently.
pub fn render_chat_user(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    user: &str,
    cfg: &Config,
) -> Result<String, TemplateError> {
    render_chat_user_with_at(gguf, tokenizer, eos, None, user, cfg, None)
}

/// [`render_chat_user`] with an optional caller-supplied `template_override` that replaces the
/// GGUF's embedded `tokenizer.chat_template` (and lets a GGUF without one render).
///
/// # Errors
///
/// Returns [`TemplateError::NoTemplate`] when `template_override` is `None` and the GGUF has no
/// `tokenizer.chat_template`, or [`TemplateError::Render`] when the template fails to compile or
/// render.
pub fn render_chat_user_with(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    template_override: Option<&str>,
    user: &str,
    cfg: &Config,
) -> Result<String, TemplateError> {
    render_chat_user_with_at(gguf, tokenizer, eos, template_override, user, cfg, None)
}

/// Single user turn through [`render_chat_jinja_at`] (`add_generation_prompt=true`) with a
/// caller-supplied instant for `strftime_now` (`None` reads [`SystemTime::now`]).
///
/// # Errors
///
/// Returns [`TemplateError::NoTemplate`] if the GGUF has no `tokenizer.chat_template`, or
/// [`TemplateError::Render`] if rendering fails.
pub fn render_chat_user_at(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    user: &str,
    cfg: &Config,
    now: Option<SystemTime>,
) -> Result<String, TemplateError> {
    render_chat_user_with_at(gguf, tokenizer, eos, None, user, cfg, now)
}

/// [`render_chat_user`] with both an optional `template_override` and a caller-supplied instant
/// for `strftime_now`.
///
/// # Errors
///
/// Returns [`TemplateError::NoTemplate`] when `template_override` is `None` and the GGUF has no
/// `tokenizer.chat_template`, or [`TemplateError::Render`] when the template fails to compile or
/// render.
pub fn render_chat_user_with_at(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    template_override: Option<&str>,
    user: &str,
    cfg: &Config,
    now: Option<SystemTime>,
) -> Result<String, TemplateError> {
    render_chat_jinja_with_at(
        gguf,
        tokenizer,
        eos,
        template_override,
        &[("user", user)],
        true,
        cfg,
        now,
    )
}

#[cfg(test)]
#[path = "template_tests.rs"]
mod template_tests;
