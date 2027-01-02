//! Chat-template rendering: turn `(role, content)` messages into a prompt string via the GGUF's
//! embedded `tokenizer.chat_template` (a Jinja2 string). The single source of truth — every prompt
//! path funnels through [`render_chat_jinja`].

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

use crate::tool_request::{refuse_text_arguments, tool_block};
use crate::{ChatMessage, ThinkingVars};

/// Compiled-template cache keyed by the raw template source. A GGUF's chat template never changes
/// across a process, but `serve` re-renders it on every request/turn — re-parsing and compiling
/// the (often large, HF tool-calling) template each time is pure waste. Keyed by source so
/// distinct templates don't collide; entry count is bounded by the number of distinct templates
/// loaded (one per model), so no eviction is needed.
type SharedTemplate = Arc<jnjr::Template>;
static TEMPLATE_CACHE: LazyLock<Mutex<HashMap<String, Arc<CacheSlot>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The place of one template in [`TEMPLATE_CACHE`], whose own lock is held only to look it up.
#[derive(Default)]
struct CacheSlot {
    template: OnceLock<SharedTemplate>,
    /// Held while the template compiles.
    compiling: Mutex<()>,
}

/// Instruction budget for ONE render ([`jnjr::Limits::max_fuel`], per-render, not per-process).
///
/// The chat template is untrusted input: it arrives as `tokenizer.chat_template` inside a GGUF
/// somebody published, and infr executes it on every prompt. Without a bound a template that loops
/// would keep its core, and under `infr serve` the `--parallel` slot its request holds.
///
/// The limit is far above what real templates spend, a long conversation with many tools
/// included, even in the costliest ones: gemma-4's runs a backward pre-scan over the earlier
/// messages for each message, so its cost grows with the square of their number. It is
/// self-limiting in wall-clock terms too: a render that does exhaust it has already spent on the
/// order of a CPU-second building a PROMPT, which is itself the pathology, not the work.
///
/// Symptom when the limit IS hit: `tmpl.render` returns `jnjr::Error` with
/// `ErrorKind::OutOfFuel`, which [`render_core`] wraps as [`TemplateError::Render`] — so `serve`
/// logs it and answers a `500`, and `infr run` stops with it, exactly as for any other malformed
/// template (there is no fallback prompt format). Nothing hangs and no slot leaks.
pub const CHAT_TEMPLATE_FUEL: u64 = jnjr::limits::DEFAULT_MAX_FUEL;

/// Largest pad width or count a template may hand a native helper (`tojson(indent=)`, the `indent`
/// filter, `|batch`, `|slice`, `|center`), and the longest format `strftime_now` takes.
/// `str.format` / `|format` strings have their own, looser bound: [`FORMAT_NUMBER_MAX`].
pub const TEMPLATE_WIDTH_MAX: usize = jnjr::limits::DEFAULT_MAX_WIDTH;

/// Largest sum of decimal digit runs a `str.format` / `|format` format string may contain.
pub const FORMAT_NUMBER_MAX: usize = jnjr::limits::DEFAULT_MAX_FORMAT_NUMBER_SUM;

/// Largest numeric precision a conversion of a format string may ask for.
pub const FORMAT_PRECISION_MAX: usize = jnjr::limits::DEFAULT_MAX_FORMAT_PRECISION;

/// Largest chat template compiled, in bytes of source; a longer one is refused. Far above the
/// templates models ship.
pub const CHAT_TEMPLATE_BYTES_MAX: usize = jnjr::limits::DEFAULT_MAX_TEMPLATE_BYTES;

/// The stack of the thread a template renders on, and of the one it is compiled on apart from what
/// its length asks for. Recursion through macros, blocks and loops in a render, and through
/// brackets, calls and blocks in a compile, stops at jnjr's depth limits.
const TEMPLATE_STACK_BASE: usize = 16 << 20;

/// Stack per byte of template source for long operator/elif chains during compilation.
const COMPILE_STACK_PER_BYTE: usize = 2560;

/// The resource limits applied to every chat-template compile and render.
fn template_limits() -> jnjr::Limits {
    jnjr::Limits {
        max_template_bytes: CHAT_TEMPLATE_BYTES_MAX,
        max_fuel: CHAT_TEMPLATE_FUEL,
        max_width: TEMPLATE_WIDTH_MAX,
        max_format_number_sum: FORMAT_NUMBER_MAX,
        max_format_precision: FORMAT_PRECISION_MAX,
        ..jnjr::Limits::default()
    }
}

/// Compile `template` with the chat-template [`jnjr::Environment`] (`trim_blocks`, `lstrip_blocks`,
/// `{% generation %}` tag, Python semantics, `raise_exception`, `tojson`, and [`template_limits`]).
fn build_template(template: &str) -> Result<jnjr::Template, jnjr::Error> {
    let mut env = jnjr::Environment::chat_template();
    env.set_limits(template_limits());
    env.compile_named("chat", template)
}

/// The stack compiling a template of `len` bytes takes.
const fn compile_stack(len: usize) -> usize {
    TEMPLATE_STACK_BASE + len * COMPILE_STACK_PER_BYTE
}

/// Run `work` on a new thread with `stack` bytes of stack, so that the caller's stack need not hold
/// what a template recurses through. A thread the system refuses, or `work` panicking, is an error.
fn on_template_thread<T: Send>(
    stack: usize,
    work: impl FnOnce() -> Result<T, jnjr::Error> + Send,
) -> Result<T, jnjr::Error> {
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

fn template_cache() -> MutexGuard<'static, HashMap<String, Arc<CacheSlot>>> {
    TEMPLATE_CACHE
        .lock()
        .expect("nothing panics while this lock is held: it only reads and edits the map")
}

fn invalid(detail: String) -> jnjr::Error {
    jnjr::Error::new(jnjr::ErrorKind::InvalidOperation, detail)
}

/// The cached [`jnjr::Template`] of `template`, if it has been compiled.
fn compiled_template(template: &str) -> Option<SharedTemplate> {
    template_cache().get(template)?.template.get().cloned()
}

/// Fetch (or build + cache) the compiled [`jnjr::Template`] for `template`, which `build` compiles.
///
/// A template is compiled once: requests for it that arrive while it compiles wait for that one
/// compile, under its own [`CacheSlot`], and no other template's render waits. A compile that fails,
/// by an error or a panic, leaves nothing cached.
///
/// A miss compiles on the calling thread, which needs [`compile_stack`] for the template.
fn cached_template(
    template: &str,
    build: impl FnOnce(&str) -> Result<jnjr::Template, jnjr::Error>,
) -> Result<SharedTemplate, jnjr::Error> {
    loop {
        let slot = template_cache()
            .entry(template.to_owned())
            .or_default()
            .clone();
        let _compiling = slot.compiling.lock().expect(
            "nothing panics while this lock is held: a compile's panic is caught and comes back \
             as an error",
        );
        if let Some(tmpl) = slot.template.get() {
            return Ok(tmpl.clone());
        }
        // The compile this one waited for failed and took the slot out of the cache.
        if !template_cache()
            .get(template)
            .is_some_and(|cached| Arc::ptr_eq(cached, &slot))
        {
            continue;
        }
        // Unwind safety: what `build` leaves behind when it panics is not looked at again.
        let built = std::panic::catch_unwind(AssertUnwindSafe(|| build(template)))
            .unwrap_or_else(|_| Err(invalid("compiling the chat template panicked".to_owned())));
        return match built {
            Ok(tmpl) => Ok(slot.template.get_or_init(|| Arc::new(tmpl)).clone()),
            Err(e) => {
                template_cache().remove(template);
                Err(e)
            }
        };
    }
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

impl From<jnjr::Error> for RenderError {
    fn from(e: jnjr::Error) -> Self {
        let raised = e.raised_message().map(str::to_owned);
        Self {
            message: e.to_string(),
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

/// Compile `template` on a sized template thread (and cache it) without rendering it.
fn compile_template(template: &str) -> Result<(), RenderError> {
    if template.len() > CHAT_TEMPLATE_BYTES_MAX {
        return Err(RenderError::from(jnjr::Error::new(
            jnjr::ErrorKind::TemplateTooLarge,
            format!(
                "the chat template is {} bytes; the limit is {CHAT_TEMPLATE_BYTES_MAX}",
                template.len()
            ),
        )));
    }
    if compiled_template(template).is_some() {
        return Ok(());
    }
    let stack = compile_stack(template.len());
    on_template_thread(stack, move || {
        cached_template(template, build_template)?;
        Ok(())
    })
    .map_err(RenderError::from)
}

/// THE jinja chat renderer — turns `(role, content)` messages into a prompt via the GGUF's embedded
/// `tokenizer.chat_template`. Template handling (Python semantics, `enable_thinking`, bos/eos,
/// tools) lives here so every caller (single-turn, multi-turn, CPU + GPU backends) shares it. A
/// missing template and one that fails to render are [`TemplateError`]s (there is no fallback
/// prompt format).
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
    if let Some(template) =
        template_override.or_else(|| gguf.metadata().str("tokenizer.chat_template"))
    {
        refuse_text_arguments(template, messages).map_err(TemplateError::Render)?;
    }
    let msgs: Vec<Value> = messages.iter().map(message_to_json).collect();
    let tools = tools.map_or(Value::Null, tool_block);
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

/// Render a raw chat-template STRING with the full infr jinja environment (Python semantics,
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
    render_probe_of(template, msgs, Value::Null, thinking, deadline)
}

/// One render of a probe's conversation `msgs`. The clock stands at a fixed instant, so that a
/// template that writes the time renders alike each time. Where renders go to a worker, it is
/// answered by `deadline` or not at all.
pub fn render_probe_of(
    template: &str,
    msgs: Vec<Value>,
    tools: Value,
    thinking: ThinkingVars,
    deadline: Instant,
) -> Result<String, RenderError> {
    let job = RenderJob {
        template,
        msgs,
        tools,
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
pub fn render_here(job: RenderJob<'_>) -> Result<String, jnjr::Error> {
    let template = job.template;
    if template.len() > CHAT_TEMPLATE_BYTES_MAX {
        return Err(jnjr::Error::new(
            jnjr::ErrorKind::TemplateTooLarge,
            format!(
                "the chat template is {} bytes; the limit is {CHAT_TEMPLATE_BYTES_MAX}",
                template.len()
            ),
        ));
    }
    // A template not yet compiled is compiled and rendered on the one thread.
    let cached = compiled_template(template);
    let stack = match cached {
        Some(_) => TEMPLATE_STACK_BASE,
        None => compile_stack(template.len()),
    };
    on_template_thread(stack, move || {
        let tmpl = match cached {
            Some(tmpl) => tmpl,
            None => cached_template(template, build_template)?,
        };
        render_compiled(&tmpl, job)
    })
}

/// The render of [`render_here`], with the template compiled and on the thread for it.
fn render_compiled(tmpl: &jnjr::Template, job: RenderJob<'_>) -> Result<String, jnjr::Error> {
    let limits = tmpl.limits();
    let mut ctx = jnjr::Context::new();
    if let Some(effort) = job.reasoning_effort {
        ctx.insert("reasoning_effort", effort);
    }
    ctx.insert_serialize_with_limits("messages", &job.msgs, &limits)?;
    ctx.insert_serialize_with_limits("tools", &job.tools, &limits)?;
    ctx.insert("add_generation_prompt", job.add_generation_prompt);
    ctx.insert("bos_token", job.bos_token);
    ctx.insert("eos_token", job.eos_token);
    ctx.insert("enable_thinking", job.enable_thinking);
    // `strftime_now(format)` — llama.cpp-minja parity: Llama-3.x templates stamp
    // `Today Date: {{ strftime_now("%d %b %Y") }}` (guarded by `is defined`, so defining it
    // switches those templates from their hardcoded fallback date to the real one).
    // Bound per-render on the `Context` so fixed-clock renders need no thread-local state.
    let now = job.now;
    ctx.insert_fn("strftime_now", move |args, kwargs| {
        if !kwargs.is_empty() {
            return Err(jnjr::Error::new(
                jnjr::ErrorKind::Type,
                "strftime_now() takes no keyword arguments",
            ));
        }
        if args.len() != 1 {
            return Err(jnjr::Error::new(
                jnjr::ErrorKind::Type,
                format!("strftime_now() expects 1 argument, got {}", args.len()),
            ));
        }
        let Some(fmt) = args[0].as_str() else {
            return Err(jnjr::Error::new(
                jnjr::ErrorKind::Type,
                format!(
                    "strftime_now() expects a string, got '{}'",
                    args[0].kind_name()
                ),
            ));
        };
        limits.check_width("strftime_now format length", fmt.len())?;
        let instant = now.unwrap_or_else(SystemTime::now);
        infr_plat::localtime::strftime_local(fmt, instant)
            .map(jnjr::Value::str)
            .map_err(|err| {
                jnjr::Error::new(
                    jnjr::ErrorKind::InvalidOperation,
                    format!("strftime_now: invalid format string {fmt:?}: {err}"),
                )
            })
    });
    tmpl.render(&ctx)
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
