//! Agnostic chat orchestration: ONE shared [`Chat`] over a per-backend [`ChatModel`], so every
//! architecture runs the identical multi-turn REPL instead of a chat loop per backend.
//!
//! A backend only implements two primitives — [`render`](ChatModel::render) a message list through
//! the model's OWN chat template, and [`generate`](ChatModel::generate) a reply for an
//! already-rendered prompt. The shared [`Chat`] owns the conversation history, re-renders it
//! every turn, strips the model's `<think>` reasoning from what it stores, and reports
//! [`GenStats`]. Turn orchestration lives in ONE place; only the two primitives differ per
//! architecture.
//!
//! Per-backend [`ChatModel`] impls live one file per backend (module split): `vulkan` (dense +
//! qwen35 on the Vulkan seam), `metal` (macOS-only dense + speculative), `cpu` (the CPU reference
//! dense path), `diffusion` (diffusion-gemma). This module keeps the agnostic core: the trait and
//! the shared REPL. The OpenAI-shaped renderer is in `renderer`.

use crate::GenStats;
use anyhow::{Result, anyhow};

mod cpu;
mod diffusion;
mod metal;
mod renderer;
mod spec;
mod text_diffusion;
#[cfg(vulkan_backend)]
mod vulkan;
#[cfg(vulkan_backend)]
mod vulkan_multi;

pub use cpu::CpuDenseChat;
pub use diffusion::DiffusionGemmaChat;
#[cfg(metal_backend)]
pub use metal::{MetalSeamChat, SpecMetalChat};
pub use renderer::{OaiRenderer, output_format_of};
pub use spec::SpecChat;
pub use text_diffusion::TextDiffusionChat;
#[cfg(vulkan_backend)]
pub use vulkan::DenseSeamChat;
#[cfg(vulkan_backend)]
pub use vulkan_multi::MultiGpuVulkanChat;

/// Reads a Vulkan device's memory without borrowing the model that runs on it.
#[cfg(vulkan_backend)]
pub type VramReader = std::sync::Arc<dyn Fn() -> infr_vulkan::VramInfo + Send + Sync>;

// Chat-template rendering (`render_chat_jinja`, `render_chat_user`) lives in the shared `infr-chat`
// crate. There is NO fabricated-ChatML fallback: infr supports only models that ship a
// `tokenizer.chat_template`, so a missing/broken template is a hard error.

/// The error of a chat-template render that failed: [`no_template_err`] for a GGUF with no template,
/// else the template's own, kept typed so a caller can tell a template that refused the messages
/// (`TemplateError::raised`) from one that broke. When `template_file` is `Some`, it is attached
/// as context so render-time failures from a custom template name the file while keeping
/// `TemplateError` downcastable.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn template_err(
    e: infr_chat::TemplateError,
    template_file: Option<&std::path::Path>,
) -> anyhow::Error {
    match e {
        infr_chat::TemplateError::NoTemplate => no_template_err(),
        e @ infr_chat::TemplateError::Render(_) => {
            let err = anyhow::Error::new(e);
            match template_file {
                Some(path) => err.context(format!("chat template file `{}`", path.display())),
                None => err,
            }
        }
    }
}

/// The error surfaced when a GGUF has no chat template.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn no_template_err() -> anyhow::Error {
    anyhow!(
        "model GGUF has no chat template (`tokenizer.chat_template`). infr requires an instruct \
         model with an embedded chat template, or pass `--chat-template-file`."
    )
}

/// The rows an embedding-only encoder is warmed with, as a single row would build only the decode
/// kernels: 8 for the multi-row GEMV ones, 32 for the GEMM ones of a short input, and 512 for the
/// GEMM ones that only take a long batch (`gemm.dp4a_kq_min_rows`, `gemm.fma_wide_min_m`,
/// `gemm.mmq_wide_min_m`). A shape none of them takes is built by the first request that needs it.
pub(crate) const ENCODER_WARMUP_ROWS: [usize; 3] = [8, 32, 512];

/// A warm-up prompt of `rows` tokens, capped to `max_prompt`: token 0, which every vocabulary has.
pub(crate) fn encoder_warmup_row(rows: usize, max_prompt: usize) -> Vec<u32> {
    vec![0; rows.min(max_prompt).max(1)]
}

/// The two arch-specific primitives the shared [`Chat`] drives. Object-safe: no generics, callbacks
/// are `&mut dyn FnMut`. A stateful backend (dense) may keep a KV cache warm across `generate` calls;
/// stateless ones prefill the whole prompt each turn.
pub trait ChatModel {
    /// The [`SeamModel`](crate::SeamModel) whose embedded chat template renders this backend's
    /// prompts. Backends that keep the default [`render`](Self::render) implement this one-liner
    /// instead of repeating the render body (every real backend funnels to the same
    /// `SeamModel::render_chat_messages`). Backends that override `render` — the test mocks, which
    /// own no `SeamModel` — never call it; the default panics so a missing override is a loud bug,
    /// not a silent wrong render.
    fn render_model(&self) -> &crate::SeamModel {
        unreachable!("ChatModel::render_model must be implemented when using the default render()")
    }

    /// Watch this backend's loaded weight files through [`SeamModel::weight_watch`](crate::SeamModel::weight_watch).
    fn weight_watch(&self) -> Result<crate::WeightWatch> {
        self.render_model().weight_watch()
    }

    /// Render a conversation `(role, content)` into a prompt string via the model's embedded chat
    /// template. All backends funnel to `infr_chat::render_chat_jinja` (the single prompt renderer).
    /// The provided default routes through [`render_model`](Self::render_model) —
    /// `SeamModel::render_chat_messages` — so a backend names its field once rather than repeating
    /// this body; override only where the render genuinely differs (the test mocks do).
    fn render(&self, messages: &[(&str, &str)]) -> Result<String> {
        self.render_model().render_chat_messages(messages)
    }

    /// Generate a completion for the already-rendered `prompt`, streaming decoded text to `on_piece`.
    ///
    /// For a vocabulary with `[TOOL_CALLS]` and `[ARGS]`, those and the other control tokens of
    /// [`infr_chat::Marker`] arrive as their noncharacters: read the pieces through an
    /// [`infr_chat::ChatStream`] given the model's format, or [`infr_chat::strip_markers`] them.
    ///
    /// `req` is the in-flight SEQUENCE's own state (`infr serve`): its sampling overrides, its
    /// stop-sequence abort latch, and its turn on the GPU baton. `None` — `infr run`, `bench`, every
    /// test — means "inherit the process default", i.e. exactly the pre-existing behavior. It is an
    /// explicit parameter rather than ambient state precisely because a server steps several
    /// sequences at once; see [`crate::sampling::RequestCtx`].
    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats>;

    /// Token-id counterpart of [`generate`](Self::generate): prefill `prompt_tokens` directly
    /// without re-tokenizing text. Returns `None` when this implementation only takes text (test
    /// mocks); every production backend returns `Some(...)`.
    fn generate_ids(
        &mut self,
        _prompt_tokens: &[u32],
        _max_new: usize,
        _req: Option<&crate::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        None
    }

    /// Token-id counterpart of [`generate_constrained`](Self::generate_constrained): prefill
    /// `prompt_tokens` directly without re-tokenizing text. Returns `None` when this
    /// implementation only takes text (test mocks); every constraint-supporting production backend
    /// returns `Some(...)`.
    fn generate_ids_constrained(
        &mut self,
        _prompt_tokens: &[u32],
        _max_new: usize,
        _constraint: &mut crate::grammar::Constraint,
        _req: Option<&crate::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        if !self.supports_constraint() {
            return Some(Err(crate::grammar::ConstraintUnsupported.into()));
        }
        None
    }

    /// Like [`generate`](Self::generate), plus an optional per-denoise-step observable view for
    /// architectures with an internal multi-step decode inside ONE `generate` call (currently only
    /// diffusion-gemma's block-diffusion loop — [`crate::diffusion::StepView`], driving
    /// `infr run`'s `INFR_DIFFUSION_VISUAL` live canvas view). Default: ignore the hook and
    /// delegate to `generate` — every autoregressive backend already streams token-by-token via
    /// `on_piece` and has no internal notion of a "step", so this default keeps every existing
    /// `ChatModel` impl byte-identical with zero code change.
    fn generate_with_step_hook(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
        _on_step: Option<&mut dyn FnMut(crate::diffusion::StepView)>,
    ) -> Result<GenStats> {
        self.generate(prompt, max_new, req, on_piece)
    }

    /// Optional REPL status (e.g. dense returns `ctx N/MAX`); `None` for stateless backends.
    fn status(&self) -> Option<String> {
        None
    }

    /// Whether this backend's decode loop can report per-token log probabilities. Default false,
    /// and the server answers a `logprobs` request on such a backend with a `400`.
    ///
    /// True for `CpuDenseChat` (the CPU backend) and `DenseSeamChat` (the Vulkan seam). No Metal
    /// backend `infr serve` runs reports them: on macOS it serves `MetalSeamChat` or
    /// `SpecMetalChat`, which keep the default. The diffusion backend keeps the default.
    fn supports_logprobs(&self) -> bool {
        false
    }

    /// Drop any persistent KV-session state so the NEXT `generate` re-prefills its prompt from
    /// scratch. The serve-side forced-tool fallback uses this: after a constrained attempt has
    /// advanced the session past the primed `<tool_call>` opener, resetting before the unconstrained
    /// retry guarantees the retry can never inherit that divergent state (rather than relying on the
    /// seam's common-prefix rewind to unwind it). Default: no-op, for a backend that keeps
    /// nothing between calls.
    fn reset_kv(&mut self) {}

    /// Run a tiny throwaway generation through the real forward so every lazily-built pipeline
    /// compiles NOW instead of on the first user request (a cold Vulkan seam pays seconds of
    /// pipeline builds otherwise). INFR_PROF_OPS is suppressed for the duration — recorders read it
    /// at construction, and warmup submits would pollute a later bench's per-op aggregate.
    /// Default: no-op (a backend with nothing to build ahead, as the CPU's).
    fn warmup(&mut self) -> Result<()> {
        Ok(())
    }

    /// The warmup body every session-backed backend (Vulkan/Metal) copy-pasted: a two-token
    /// throwaway generation (an embedding for an embedding-only encoder) to force the lazy session
    /// open + every pipeline compiled, then [`reset_kv`](Self::reset_kv) so the warmup tokens are
    /// dropped and the first REAL prompt prefills clean slots from row 0 instead of forking off a
    /// garbage prefix.
    ///
    /// Deliberately NOT the [`warmup`](Self::warmup) default — that stays a no-op so the CPU
    /// backend and the test mocks are unaffected. A session-backed backend opts in with
    /// `fn warmup(&mut self) -> Result<()> { self.warmup_session() }` (Vulkan wraps the call in
    /// `with_profiling_suppressed`; Metal deliberately does not — see that helper's doc).
    fn warmup_session(&mut self) -> Result<()> {
        // An embedding-only encoder has no LM head to generate with: warm it with what its
        // requests run. `supports_embeddings` first, as a backend without it may keep the
        // panicking default `render_model`.
        if self.supports_embeddings() && self.render_model().config().is_embedding_only() {
            // One row opens the session, which then says how long a prompt it takes.
            self.embed_ids(&[0])?;
            let max_prompt = self.max_prompt_tokens().unwrap_or(1);
            for rows in ENCODER_WARMUP_ROWS {
                self.embed_ids(&encoder_warmup_row(rows, max_prompt))?;
            }
        } else {
            self.generate("Hi", 2, None, &mut |_| {})?;
        }
        self.reset_kv();
        Ok(())
    }

    /// Whether [`generate_constrained`](Self::generate_constrained) works on this backend, so
    /// serve can refuse a request that needs a grammar before it is queued instead of failing it
    /// mid-generation. Answers for the backend as built, without opening a session.
    ///
    /// `true` by default, because that is what a backend that implements `generate_constrained`
    /// needs, and the trait cannot tell whether one does. A backend that does not — and so keeps
    /// the default `generate_constrained` — still fails a constrained request with the typed
    /// [`crate::grammar::ConstraintUnsupported`], which serve also answers `400`; overriding this
    /// to `false` only moves that answer ahead of the queue.
    fn supports_constraint(&self) -> bool {
        true
    }

    /// The longest prompt, in tokens, a [`generate`](Self::generate) call accepts here — one
    /// longer fails with [`crate::ContextOverflow`]. `None`, the default, when the backend does
    /// not know it, as before its session opens. Serve reads it to refuse an over-long prompt
    /// before the request is queued.
    fn max_prompt_tokens(&self) -> Option<usize> {
        None
    }

    /// The name of the physical device this backend runs on, if known (e.g. a GPU's device name
    /// once its session is open, or `"cpu"` for the CPU backend). `None`, the default, when the
    /// backend has not bound a device yet or has none to name.
    fn device_name(&self) -> Option<String> {
        None
    }

    /// The context window this backend's session is sized to, in tokens, if known. `None`, the
    /// default, when no session is open yet or the backend does not expose a fixed window.
    fn ctx_len(&self) -> Option<usize> {
        None
    }

    /// A `VramReader` of this backend's device, for serve to read while a generation runs.
    /// `None`, the default, where the backend offers none.
    #[cfg(vulkan_backend)]
    fn vram_reader(&self) -> Option<VramReader> {
        None
    }

    /// Like [`generate`](Self::generate), with an `mskr` grammar constraint applied to the
    /// decode (serve's FORCED tool_choice and `response_format`). Backends without constraint
    /// support return an error, and the serve request then fails: a forced choice is never
    /// answered unconstrained. The default refuses with the typed
    /// [`crate::grammar::ConstraintUnsupported`]; an in-tree backend that keeps it also overrides
    /// [`supports_constraint`](Self::supports_constraint) to `false`, so serve refuses up front.
    fn generate_constrained(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _constraint: &mut crate::grammar::Constraint,
        _req: Option<&crate::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        Err(crate::grammar::ConstraintUnsupported.into())
    }

    /// The device a bench of this backend's calls reports. `None`, the default, for a backend
    /// nothing times this way, or before its session opens.
    fn bench_device(&self) -> Option<crate::BenchDevice> {
        None
    }

    /// Whether [`embed_ids`](Self::embed_ids) works on this backend.
    fn supports_embeddings(&self) -> bool {
        false
    }

    /// Compute an L2-normalized embedding vector for `text`.
    fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.render_model().encode_for_embedding(text)?;
        self.embed_ids(&tokens)
    }

    /// Compute an L2-normalized embedding vector for `tokens`.
    fn embed_ids(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.embed_ids_with_stats(tokens, None).map(|(v, _)| v)
    }

    /// Compute an L2-normalized embedding vector for `tokens` with optional request context,
    /// returning `(vector, cached_tokens)`.
    fn embed_ids_with_stats(
        &mut self,
        _tokens: &[u32],
        _req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<(Vec<f32>, usize)> {
        Err(crate::EmbeddingsUnsupported(
            "this backend does not support sequence embeddings".into(),
        )
        .into())
    }
}

/// Drop a lazily-opened seam session's materialized tokens, if it has been opened yet — the body
/// every session-backed [`ChatModel::reset_kv`] (and warmup discard) copy-pasted. Generic over the
/// backend/extension pairing so ONE implementation serves Vulkan and Metal; a chat whose
/// session is still `None` has nothing to reset (its first `generate` opens a clean one).
#[cfg(any(vulkan_backend, metal_backend))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn reset_session<B, X>(session: &mut Option<crate::seam::model::DenseSession<B, X>>) {
    if let Some(s) = session {
        s.reset_cache();
    }
}

/// Whose requests filled the KV caches of a chat that keeps one set of them for every tenant
/// ([`crate::sampling::RequestCtx::with_tenant`]): diffusion-gemma and Metal speculative decoding.
#[derive(Default)]
pub(crate) struct CacheOwner(Option<u32>);

impl CacheOwner {
    /// Give the caches to `tenant`. `true` when another's requests filled them: the caller clears
    /// them before this request reads them.
    pub(crate) fn hand_to(&mut self, tenant: Option<u32>) -> bool {
        std::mem::replace(&mut self.0, tenant) != tenant
    }
}

/// The user's `device.ctx` (`INFR_CTX`) override in the shared size grammar (`8192`, `256k`,
/// `50%`), unresolved. Vulkan wants the raw [`infr_core::SizeSpec`] (it routes `Bytes`/`Percent`
/// to different VRAM-fit constructors); Metal resolves it through [`cfg_ctx`]. `None` = no
/// override.
///
/// Takes the borrowed engine config each chat already owns through its [`crate::SeamModel`]; the
/// env layer drops an unparseable value.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn cfg_ctx_spec(cfg: &crate::EngineConfig) -> Option<infr_core::SizeSpec> {
    cfg.device.ctx
}

/// [`cfg_ctx_spec`] resolved to a token count: a percentage resolves against the model's TRAINED
/// context, since these paths have no VRAM-fit calc to take a fraction of. `None` = no override —
/// the caller supplies its own default. Shared by the Metal chat, the diffusion-gemma chat and
/// [`crate::seam::one_shot_ctx`], which the MTP drivers use too.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn cfg_ctx(cfg: &crate::EngineConfig, n_ctx_train: usize) -> Option<usize> {
    cfg_ctx_spec(cfg).map(|s| s.resolve(n_ctx_train as u64) as usize)
}

/// Store only the ANSWER, dropping the model's reasoning (Qwen3 excludes prior-turn thinking;
/// keeping it degrades the model). Feeds `reply` through [`infr_chat::ChatStream`] (the single
/// splitter `infr run` displays and `infr serve` streams), so what history keeps matches what was
/// shown as content — including channel-format replies at the head without stripping a Qwen3
/// answer that quotes `<|channel>` mid-sentence. `thinking` is whether thinking was on for the
/// turn (`thinking_enabled` of the engine config the prompt was rendered with): off, a quoted
/// `<think>` after the answer started stays in history. Unterminated reasoning (truncated turn) →
/// empty.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn strip_think(reply: &str, thinking: bool, format: infr_chat::OutputFormat) -> String {
    let mut stream = infr_chat::ChatStream::new(None, thinking, format);
    let mut content = String::new();
    let mut on_delta = |d: infr_chat::Delta| {
        if let infr_chat::Delta::Content(text) = d {
            content.push_str(&text);
        }
    };
    stream.push(reply, &mut on_delta);
    stream.finish(&mut on_delta);
    content.trim().to_owned()
}

/// The SINGLE arch-agnostic chat: owns the conversation history + `<think>`-stripping, drives any
/// [`ChatModel`] backend. Every architecture uses this one turn implementation and REPL, so a working
/// multi-turn REPL is uniform (no per-backend "one-shot only" special cases).
pub struct Chat {
    model: Box<dyn ChatModel>,
    /// Thinking is on for the turns (`thinking_enabled`), as the model's prompts are rendered.
    thinking: bool,
    /// How the model writes its calls, which says how its reasoning is marked.
    format: infr_chat::OutputFormat,
    history: Vec<(String, String)>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Chat {
    /// Wrap a per-backend [`ChatModel`] in the shared multi-turn chat. `thinking` is whether
    /// thinking is on for its turns, the value its prompts are rendered with
    /// ([`infr_chat::thinking_enabled`] of the model's config); history keeps a reply's answer by
    /// that rule ([`infr_chat::ChatStream`]). `format` is how the model writes its calls
    /// ([`output_format_of`]), [`infr_chat::OutputFormat::Tagged`] where there is no template to
    /// say.
    pub fn new(model: Box<dyn ChatModel>, thinking: bool, format: infr_chat::OutputFormat) -> Self {
        Self {
            model,
            thinking,
            format,
            history: Vec::new(),
        }
    }

    /// How the model writes its calls, for the reader of [`turn`](Self::turn)'s pieces.
    pub fn output_format(&self) -> infr_chat::OutputFormat {
        self.format
    }

    /// Run one user turn: append the message, re-render the FULL history through the model's chat
    /// template, generate the reply (streamed to `on_piece`), strip the `<think>` reasoning from what
    /// we store, and keep the answer for the next turn. Returns per-turn [`GenStats`].
    ///
    /// `on_piece` gets the pieces of [`ChatModel::generate`], marker characters included.
    pub fn turn(
        &mut self,
        message: &str,
        max_new: usize,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        self.turn_with_step_hook(message, max_new, on_piece, None)
    }

    /// Like [`turn`](Self::turn), plus an optional per-denoise-step hook
    /// ([`crate::diffusion::StepView`]) forwarded to the backend's
    /// [`generate_with_step_hook`](ChatModel::generate_with_step_hook) — `infr run`'s
    /// `INFR_DIFFUSION_VISUAL` live canvas view is the only caller today. `on_step: None` behaves
    /// EXACTLY like `turn` (same default no-op path in every `ChatModel` impl).
    pub fn turn_with_step_hook(
        &mut self,
        message: &str,
        max_new: usize,
        on_piece: &mut dyn FnMut(&str),
        on_step: Option<&mut dyn FnMut(crate::diffusion::StepView)>,
    ) -> Result<GenStats> {
        self.history.push(("user".into(), message.to_string()));
        let prompt = {
            let refs: Vec<(&str, &str)> = self
                .history
                .iter()
                .map(|(r, c)| (r.as_str(), c.as_str()))
                .collect();
            match self.model.render(&refs) {
                Ok(p) => p,
                Err(e) => {
                    self.history.pop();
                    return Err(e);
                }
            }
        };
        let mut answer = String::new();
        let mut emit = |p: &str| {
            answer.push_str(p);
            on_piece(p);
        };
        // What the PROMPT already opened of the reply (a `<think>`, Qwen3.5-style, so the output
        // starts mid-reasoning): inject it so the display styler and the history stripper see a
        // well-formed reply.
        if let Some(prefill) = self.format.reply_prefill(&prompt) {
            emit(&prefill);
        }
        // `req: None` — the interactive REPL is a sole sequence: sampling comes from the env/CLI
        // defaults, there is no stop-sequence latch, and there is no GPU to share.
        //
        // A generate failure must roll the just-pushed user turn back, exactly like the render
        // failure above: leaving it in `history` with no assistant reply would make the NEXT turn
        // push a second consecutive `user` message, permanently corrupting the alternating-role
        // conversation state (the model re-renders with two user turns and no assistant between).
        let stats = match self
            .model
            .generate_with_step_hook(&prompt, max_new, None, &mut emit, on_step)
        {
            Ok(s) => s,
            Err(e) => {
                self.history.pop();
                return Err(e);
            }
        };
        self.history.push((
            "assistant".into(),
            strip_think(&answer, self.thinking, self.format),
        ));
        Ok(stats)
    }

    /// Every backend supports the interactive multi-turn REPL (kept for the CLI's call site).
    pub fn supports_repl(&self) -> bool {
        true
    }

    /// Optional status line (e.g. `ctx 12/8192`) for the REPL prompt.
    pub fn repl_status(&self) -> Option<String> {
        self.model.status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An encoder's warm-up rows are cut to the prompt the context takes, and never to nothing.
    #[test]
    fn encoder_warmup_rows_fit_the_context() {
        let lengths =
            |max_prompt| ENCODER_WARMUP_ROWS.map(|r| encoder_warmup_row(r, max_prompt).len());
        assert_eq!(lengths(8191), [8, 32, 512]);
        // A context of 64 takes a prompt of 63.
        assert_eq!(lengths(63), [8, 32, 63]);
        assert_eq!(lengths(0), [1, 1, 1]);
    }

    /// The caches are cleared on every change of tenant and kept while it stays, the untenanted
    /// requests counting as one.
    #[test]
    fn a_shared_cache_is_cleared_when_the_tenant_changes() {
        let mut owner = CacheOwner::default();
        let cleared = [None, None, Some(0), Some(0), Some(1), Some(0), None]
            .map(|tenant| owner.hand_to(tenant));
        assert_eq!(cleared, [false, false, true, false, true, true, true]);
    }

    /// A scripted [`ChatModel`] that records every rendered prompt and replies with a canned string
    /// (optionally wrapped in `<think>`). Proves the shared [`Chat`] orchestration WITHOUT a model:
    /// history accumulates, both prior turns render into turn 2's prompt, and `<think>` is stripped
    /// from stored history but streamed to the caller.
    struct ScriptModel {
        rendered: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
        reply: String,
    }

    impl ChatModel for ScriptModel {
        fn render(&self, messages: &[(&str, &str)]) -> Result<String> {
            // A trivial deterministic "template": one line per message.
            let s = messages
                .iter()
                .map(|(r, c)| format!("{r}: {c}"))
                .collect::<Vec<_>>()
                .join("\n");
            self.rendered.borrow_mut().push(s.clone());
            Ok(s)
        }

        fn generate(
            &mut self,
            _prompt: &str,
            _max_new: usize,
            _req: Option<&crate::sampling::RequestCtx>,
            on_piece: &mut dyn FnMut(&str),
        ) -> Result<GenStats> {
            on_piece(&self.reply);
            Ok(GenStats::default())
        }
    }

    /// A `ChatModel` that predates `supports_constraint` — one that implements
    /// only `generate` — must not start refusing constrained requests up front: the default says
    /// it supports them, and its default `generate_constrained` refuses with the typed
    /// `ConstraintUnsupported` serve answers as a `400`, as before.
    #[test]
    fn an_old_chat_model_keeps_its_constraint_behaviour() {
        let mut model = ScriptModel {
            rendered: Default::default(),
            reply: "x".into(),
        };
        assert!(model.supports_constraint());
        let tok = crate::grammar::tests_support::byte_tokenizer();
        let vocab = tok.vocab_size();
        let mut c = crate::grammar::ToolConstrainer::default()
            .response_constraint(&tok, vocab, &[0], &serde_json::json!({}), None, false)
            .expect("constraint");
        let e = model
            .generate_constrained("p", 4, &mut c, None, &mut |_| {})
            .unwrap_err();
        assert!(
            e.downcast_ref::<crate::grammar::ConstraintUnsupported>()
                .is_some(),
            "{e:#}"
        );
    }

    /// Reasoning marked by control tokens is no part of the answer history keeps.
    #[test]
    fn marked_reasoning_stays_out_of_history() {
        let model = ScriptModel {
            rendered: Default::default(),
            reply: "\u{FDD3}why\u{FDD4}Paris".into(),
        };
        let format = infr_chat::OutputFormat::Mistral { call_id: false };
        let mut chat = Chat::new(Box::new(model), true, format);
        chat.turn("capital of France?", 8, &mut |_| {}).unwrap();
        assert_eq!(chat.output_format(), format);
        assert_eq!(chat.history[1].1, "Paris");
    }

    #[test]
    fn shared_chat_accumulates_history_and_strips_think() {
        let rendered = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let model = ScriptModel {
            rendered: rendered.clone(),
            reply: "<think>reason</think>\n\nParis".into(),
        };
        let mut chat = Chat::new(Box::new(model), true, infr_chat::OutputFormat::Tagged);

        // Turn 1.
        let mut streamed = String::new();
        chat.turn("capital of France?", 8, &mut |p| streamed.push_str(p))
            .unwrap();
        // The caller sees the full reply (think included — the CLI's ThinkRender dims it live).
        assert_eq!(streamed, "<think>reason</think>\n\nParis");
        // Stored history keeps only the answer after </think>.
        assert_eq!(
            chat.history[0],
            ("user".into(), "capital of France?".into())
        );
        assert_eq!(chat.history[1], ("assistant".into(), "Paris".into()));

        // Turn 2: the rendered prompt must include BOTH prior turns (multi-turn context) with the
        // think-free assistant answer, then the new user message.
        chat.turn("and of Italy?", 8, &mut |_| {}).unwrap();
        let second = &rendered.borrow()[1];
        assert!(second.contains("user: capital of France?"), "{second}");
        assert!(second.contains("assistant: Paris"), "{second}");
        assert!(
            !second.contains("reason"),
            "prior think must be excluded: {second}"
        );
        assert!(second.contains("user: and of Italy?"), "{second}");
    }

    /// With thinking off, a quoted late `<think>` is part of the answer the user was shown, so it
    /// stays in history; with thinking on it is reasoning and is stripped.
    #[test]
    fn history_keeps_a_quoted_late_think_when_thinking_is_off() {
        let reply = "Wrap it in <think>plan</think> tags.";
        for (thinking, stored) in [(false, reply), (true, "Wrap it in  tags.")] {
            let model = ScriptModel {
                rendered: Default::default(),
                reply: reply.into(),
            };
            let mut chat = Chat::new(Box::new(model), thinking, infr_chat::OutputFormat::Tagged);
            chat.turn("how?", 8, &mut |_| {}).unwrap();
            assert_eq!(chat.history[1].1, stored, "thinking {thinking}");
        }
    }

    /// A mock whose FIRST `generate` fails and whose later ones succeed — proves a failed generate
    /// does not orphan the just-pushed user turn (with the user turn left in `history`, the next
    /// `turn` would push a second consecutive user message and corrupt the conversation).
    struct FlakyModel {
        rendered: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
        fail_next: std::cell::Cell<bool>,
    }

    impl ChatModel for FlakyModel {
        fn render(&self, messages: &[(&str, &str)]) -> Result<String> {
            let s = messages
                .iter()
                .map(|(r, c)| format!("{r}: {c}"))
                .collect::<Vec<_>>()
                .join("\n");
            self.rendered.borrow_mut().push(s.clone());
            Ok(s)
        }

        fn generate(
            &mut self,
            _prompt: &str,
            _max_new: usize,
            _req: Option<&crate::sampling::RequestCtx>,
            on_piece: &mut dyn FnMut(&str),
        ) -> Result<GenStats> {
            if self.fail_next.get() {
                self.fail_next.set(false);
                return Err(anyhow::anyhow!("transient generate failure"));
            }
            on_piece("ok");
            Ok(GenStats::default())
        }
    }

    #[test]
    fn failed_generate_does_not_orphan_user_turn() {
        let rendered = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let model = FlakyModel {
            rendered: rendered.clone(),
            fail_next: std::cell::Cell::new(true),
        };
        let mut chat = Chat::new(Box::new(model), true, infr_chat::OutputFormat::Tagged);

        // Turn 1 fails inside `generate`.
        let before = chat.history.len();
        assert!(chat.turn("hi", 8, &mut |_| {}).is_err());
        // The failed turn must leave history exactly as it was — no dangling user turn.
        assert_eq!(
            chat.history.len(),
            before,
            "a failed generate must not leave an orphaned user turn"
        );

        // Turn 2 succeeds: history stays alternating (user, assistant) — NOT (user, user, …).
        chat.turn("hello again", 8, &mut |_| {}).unwrap();
        assert_eq!(chat.history.len(), 2);
        assert_eq!(chat.history[0].0, "user");
        assert_eq!(chat.history[1].0, "assistant");
        // The successful render saw exactly ONE user turn (no doubled user message).
        let last = rendered.borrow().last().unwrap().clone();
        assert_eq!(
            last.matches("user:").count(),
            1,
            "render must not contain two consecutive user turns: {last}"
        );
    }

    /// `device.ctx` (`INFR_CTX`) reaches the session-backed chats off the `Config` their
    /// `SeamModel` carries — never `std::env::var`. Both halves of the knob: the raw
    /// `SizeSpec` the Vulkan chat routes on, and the token count Metal/diffusion resolve.
    #[test]
    fn ctx_override_comes_from_the_config() {
        let mut cfg = crate::EngineConfig::default();
        assert_eq!(cfg_ctx_spec(&cfg), None, "unset = no override");
        assert_eq!(cfg_ctx(&cfg, 40_960), None);

        // An explicit token count is used verbatim.
        cfg.device.ctx = Some(infr_core::SizeSpec::Bytes(8192));
        assert_eq!(cfg_ctx_spec(&cfg), Some(infr_core::SizeSpec::Bytes(8192)));
        assert_eq!(cfg_ctx(&cfg, 40_960), Some(8192));

        // A percentage resolves against the model's TRAINED context on these paths (no VRAM fit).
        cfg.device.ctx = Some(infr_core::SizeSpec::Percent(0.5));
        assert_eq!(cfg_ctx(&cfg, 40_960), Some(20_480));
    }

    #[test]
    fn strip_think_variants() {
        let strip_think =
            |reply, thinking| super::strip_think(reply, thinking, infr_chat::OutputFormat::Tagged);
        // Matches `ChatStream` (what `ThinkRender` displays): the first `<think>` block is
        // reasoning, and content is concatenated and trimmed.
        assert_eq!(strip_think("<think>a</think>b", true), "b");
        assert_eq!(
            strip_think("<think>a</think>x<think>c</think>y", true),
            "x<think>c</think>y"
        );
        // Unterminated think → nothing.
        assert_eq!(strip_think("<think>a", true), "");
        // No think → the whole reply.
        assert_eq!(strip_think("plain", true), "plain");
        // Thinking off: a leading block is stripped, a quoted late one stays in history.
        assert_eq!(strip_think("<think>a</think>b", false), "b");
        let quoted = "Wrap it in <think>plan</think> tags.";
        assert_eq!(strip_think(quoted, false), quoted);
        assert_eq!(strip_think(quoted, true), "Wrap it in  tags.");
        // A quoted `<|channel>` mid-answer does not switch formats, while a true leading
        // channel-format reply still strips the thought block and keeps only the answer.
        for thinking in [true, false] {
            assert_eq!(
                strip_think("<think>reason</think>Mentioning <|channel> here", thinking),
                "Mentioning <|channel> here"
            );
            assert_eq!(
                strip_think("<|channel>thought\nreasoning\n<channel|>answer", thinking),
                "answer"
            );
            assert_eq!(strip_think("<|channel>thought\nunterminated", thinking), "");
        }
    }
}
