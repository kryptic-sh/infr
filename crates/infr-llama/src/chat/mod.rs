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
//! qwen35 on the Vulkan seam), `metal` (macOS-only dense + speculative), `cpu` (the CPU/Metal
//! reference dense path), `diffusion` (diffusion-gemma). This module keeps the agnostic core —
//! the trait, the shared REPL, and the OpenAI-shaped renderer.

use crate::GenStats;
use anyhow::{anyhow, Result};

mod cpu;
mod diffusion;
mod metal;
mod vulkan;

pub use cpu::CpuDenseChat;
pub use diffusion::DiffusionGemmaChat;
#[cfg(target_os = "macos")]
pub use metal::{MetalSeamChat, SpecMetalChat};
pub use vulkan::DenseSeamChat;

// Chat-template rendering (`render_chat_jinja`, `render_chat_user`) lives in the shared `infr-chat`
// crate — imported at the top of this module. There is NO fabricated-ChatML fallback: infr supports
// only models that ship a `tokenizer.chat_template`, so a missing/broken template is a hard error.

/// The error surfaced when a GGUF has no usable chat template (none embedded, or it failed to render).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn no_template_err() -> anyhow::Error {
    anyhow!(
        "model GGUF has no usable chat template (no `tokenizer.chat_template`, or it failed to \
         render — set INFR_DEBUG_CHAT=1 for details). infr requires an instruct model with an \
         embedded chat template."
    )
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
    /// seam's common-prefix rewind to unwind it). Default: no-op — stateless backends (CPU/Metal
    /// reference) re-prefill the full prompt every call and have nothing to reset.
    fn reset_kv(&mut self) {}

    /// Run a tiny throwaway generation through the real forward so every lazily-built pipeline
    /// compiles NOW instead of on the first user request (a cold Vulkan seam pays seconds of
    /// pipeline builds otherwise). INFR_PROF_OPS is suppressed for the duration — recorders read it
    /// at construction, and warmup submits would pollute a later bench's per-op aggregate.
    /// Default: no-op (stateless/CPU backends have nothing to warm).
    fn warmup(&mut self) -> Result<()> {
        Ok(())
    }

    /// The warmup body every session-backed backend (Vulkan/Metal) copy-pasted: a two-token
    /// throwaway generation to force the lazy session open + every pipeline compiled, then
    /// [`reset_kv`](Self::reset_kv) so the warmup tokens are dropped and the first REAL prompt
    /// prefills clean slots from row 0 instead of forking off a garbage prefix.
    ///
    /// Deliberately NOT the [`warmup`](Self::warmup) default — that stays a no-op so the stateless
    /// backends and the test mocks are unaffected. A session-backed backend opts in with
    /// `fn warmup(&mut self) -> Result<()> { self.warmup_session() }` (Vulkan wraps the call in
    /// `with_profiling_suppressed`; Metal deliberately does not — see that helper's doc).
    fn warmup_session(&mut self) -> Result<()> {
        self.generate("Hi", 2, None, &mut |_| {})?;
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
    /// longer fails with [`crate::ContextOverflow`]. `None` when the backend does not know yet
    /// (a session not opened) or has no fixed limit (a stateless backend that sizes its context
    /// per call). Serve reads it to refuse an over-long prompt before the request is queued.
    fn max_prompt_tokens(&self) -> Option<usize> {
        None
    }

    /// Like [`generate`](Self::generate), with an llguidance grammar constraint applied to the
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
}

/// Drop a lazily-opened seam session's materialized tokens, if it has been opened yet — the body
/// every session-backed [`ChatModel::reset_kv`] (and warmup discard) copy-pasted. Generic over the
/// backend/extension pairing so ONE implementation serves Vulkan and Metal; a chat whose
/// session is still `None` has nothing to reset (its first `generate` opens a clean one).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn reset_session<B, X>(session: &mut Option<crate::seam::model::DenseSession<B, X>>) {
    if let Some(s) = session {
        s.reset_cache();
    }
}

/// The user's `device.ctx` (`INFR_CTX`) override in the shared size grammar (`8192`, `256k`,
/// `50%`), unresolved. Vulkan wants the raw [`infr_core::SizeSpec`] (it routes `Bytes`/`Percent`
/// to different VRAM-fit constructors); Metal resolves it through [`cfg_ctx`]. `None` = no
/// override.
///
/// Takes the borrowed engine config each chat already owns through its [`crate::SeamModel`] —
/// this used to read the `INFR_CTX` variable from the process environment, where an unparseable
/// value fell through to `None`; the env LAYER now drops it just the same (R5).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn cfg_ctx_spec(cfg: &crate::EngineConfig) -> Option<infr_core::SizeSpec> {
    cfg.device.ctx
}

/// [`cfg_ctx_spec`] resolved to a token count: a percentage resolves against the model's TRAINED
/// context, since these paths have no VRAM-fit calc to take a fraction of. `None` = no override —
/// the caller supplies its own default. Shared by the Metal chat and the diffusion-gemma chat,
/// whose own copy of the resolve this replaced.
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
fn strip_think(reply: &str, thinking: bool) -> String {
    let mut stream = infr_chat::ChatStream::new(None, thinking);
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
    history: Vec<(String, String)>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Chat {
    /// Wrap a per-backend [`ChatModel`] in the shared multi-turn chat. `thinking` is whether
    /// thinking is on for its turns, the value its prompts are rendered with
    /// ([`infr_chat::thinking_enabled`] of the model's config); history keeps a reply's answer by
    /// that rule ([`infr_chat::ChatStream`]).
    pub fn new(model: Box<dyn ChatModel>, thinking: bool) -> Self {
        Self {
            model,
            thinking,
            history: Vec::new(),
        }
    }

    /// Run one user turn: append the message, re-render the FULL history through the model's chat
    /// template, generate the reply (streamed to `on_piece`), strip the `<think>` reasoning from what
    /// we store, and keep the answer for the next turn. Returns per-turn [`GenStats`].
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
        // Template-prefilled thinking (Qwen3.5-style: the PROMPT ends with the `<think>` opener,
        // so the output starts mid-reasoning): inject a synthetic opener so the display styler
        // and the history stripper see a well-formed block.
        if infr_chat::prompt_prefills_think(&prompt) {
            emit("<think>");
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
        self.history
            .push(("assistant".into(), strip_think(&answer, self.thinking)));
        Ok(stats)
    }

    /// Every backend now supports the interactive multi-turn REPL (kept for the CLI's call site).
    pub fn supports_repl(&self) -> bool {
        true
    }

    /// Optional status line (e.g. `ctx 12/8192`) for the REPL prompt.
    pub fn repl_status(&self) -> Option<String> {
        self.model.status()
    }
}

/// Standalone OpenAI-shaped prompt renderer over a GGUF's own chat template — tool specs and prior
/// tool calls/results included (`infr_chat::render_chat_oai`). Model-independent: the serve-side
/// render for seam-backed [`ChatModel`]s, so serve never needs a loaded model just to render.
pub struct OaiRenderer {
    gguf: infr_gguf::Gguf,
    tokenizer: tokenizers::Tokenizer,
    /// Whether the tokenizer's decoder is byte-level (see [`decodes_byte_level`]), which decides
    /// how a token's text maps back to bytes in [`token_bytes`].
    byte_level: bool,
    eos: u32,
    /// All end-of-generation ids (`eos` plus chat/EOT/EOM stop tokens from `eog::eog_ids`),
    /// passed to llguidance so constrained replies can terminate on any chat EOG token rather than
    /// masking them to `-inf`.
    eos_ids: Vec<u32>,
    /// Validated `tokenizer.ggml.bos_token_id`, if present in the GGUF. Checked at open time so
    /// [`Self::with_bos`] stays infallible and keeps its public signature.
    bos_id: Option<u32>,
    /// Whether [`Self::with_bos`] prepends the BOS token, validated from
    /// `tokenizer.ggml.add_bos_token` (or `tokenizer.ggml.model == "llama"` when absent) at open
    /// time so mistyped metadata fails on open instead of silently defaulting.
    add_bos: bool,
    /// Forced tool-call and `response_format` constraints, sharing one tokenizer environment
    /// across requests.
    tools: crate::grammar::ToolConstrainer,
    /// The engine configuration this renderer was opened with — `infr-chat`'s renderer reads
    /// `sampling.think` / `debug.chat` off it. Held as the `Arc` the caller resolved in
    /// `main()`, borrowed at the render site (R6).
    ecfg: std::sync::Arc<crate::EngineConfig>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl OaiRenderer {
    pub fn open(path: &std::path::Path, ecfg: std::sync::Arc<crate::EngineConfig>) -> Result<Self> {
        Self::open_with_tokenizer(path, None, ecfg)
    }

    /// [`OaiRenderer::open`] for a model whose tokenizer is the `tokenizer.json` at
    /// `tokenizer_path` — pass the same path the model was loaded with, so the rendered prompt and
    /// the tool-call grammar use the vocabulary generation uses.
    pub fn open_with_tokenizer(
        path: &std::path::Path,
        tokenizer_path: Option<&std::path::Path>,
        ecfg: std::sync::Arc<crate::EngineConfig>,
    ) -> Result<Self> {
        let gguf = infr_gguf::Gguf::open(path).map_err(|e| anyhow::anyhow!("open gguf: {e}"))?;
        let tokenizer = crate::tokenizer::load_tokenizer(&gguf, tokenizer_path)?;
        // Raw metadata (NOT Config::from_gguf — that parser is dense-only and rejects qwen35).
        let eos = crate::meta_u32(&gguf, "tokenizer.ggml.eos_token_id")?.unwrap_or(2);
        let vocab = tokenizer.get_vocab_size(true);
        let mut eos_ids = Vec::new();
        if (eos as usize) < vocab {
            eos_ids.push(eos);
        }
        {
            use infr_core::WeightSource;
            for id in crate::eog_ids(&tokenizer, gguf.metadata(), vocab)? {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }
        let bos_id = crate::meta_u32(&gguf, "tokenizer.ggml.bos_token_id")?;
        // A GGUF normally states this; without the key the fallback is "on" for SentencePiece
        // (`llama`) and "off" for everything else, which leaves the prompt alone rather than
        // prepending a token it may not know. That matches llama.cpp's `llama_vocab::load`
        // defaults for `llama`, plain `gpt2` BPE (Qwen, SmolLM), `t5` and `rwkv`, but not for:
        // `gpt2` with the `llama-bpe` pre-tokenizer group (Llama-3, Falcon3, LFM2, ...),
        // `tekken` or `chameleon`, and `bert`, where llama.cpp adds a BOS and this does not; and
        // the `gemma4` pre-tokenizer, where llama.cpp adds one even when the key says false.
        let add_bos = match crate::meta_bool(&gguf, "tokenizer.ggml.add_bos_token")? {
            Some(b) => b,
            None => {
                use infr_core::WeightSource;
                crate::md_str(gguf.metadata(), "tokenizer.ggml.model")? == Some("llama")
            }
        };
        let byte_level = decodes_byte_level(&tokenizer);
        Ok(Self {
            gguf,
            tokenizer,
            byte_level,
            eos,
            eos_ids,
            bos_id,
            add_bos,
            tools: crate::grammar::ToolConstrainer::default(),
            ecfg,
        })
    }

    /// The engine configuration this renderer holds (see the `ecfg` field) — the serve adapter
    /// reads `sampling.max_new` off it for a request that names no budget.
    pub fn engine_cfg(&self) -> &std::sync::Arc<crate::EngineConfig> {
        &self.ecfg
    }

    /// `prompt` with the model's BOS token in front when the GGUF asks for one and the prompt does
    /// not already start with it — for raw text completion, where no chat template supplies it.
    pub fn with_bos(&self, prompt: &str) -> String {
        let bos = self
            .add_bos
            .then_some(self.bos_id)
            .flatten()
            .and_then(|id| self.tokenizer.id_to_token(id));
        match bos {
            Some(b) if !prompt.starts_with(&b) => format!("{b}{prompt}"),
            _ => prompt.to_string(),
        }
    }

    pub fn render(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<String> {
        self.render_thinking(messages, tools, infr_chat::thinking_enabled(&self.ecfg))
    }

    /// [`Self::render`] with the model's reasoning switched off for this one prompt, whatever
    /// `sampling.think` says — for a reply that must be nothing but grammar-constrained JSON.
    ///
    /// The template's `enable_thinking` is the switch, and a template that ignores it still
    /// prefills an open `<think>`: that block is closed here, empty, the way thinking templates
    /// close it themselves when told not to think, so the reply starts at the answer.
    pub fn render_no_think(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<String> {
        let mut prompt = self.render_thinking(messages, tools, false)?;
        if infr_chat::prompt_prefills_think(&prompt) {
            prompt.push_str("\n</think>\n\n");
        }
        Ok(prompt)
    }

    fn render_thinking(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
    ) -> Result<String> {
        infr_chat::render_chat_oai_thinking(
            &self.gguf,
            &self.tokenizer,
            self.eos,
            messages,
            tools,
            true,
            &self.ecfg,
            enable_thinking,
        )
        .map_err(|e| match e {
            // No embedded template at all → the standard "infr requires an instruct model" error.
            infr_chat::TemplateError::NoTemplate => no_template_err(),
            // The template EXISTS but failed to render → surface the actual jinja error (not a
            // generic "no usable template"), kept typed so a caller can tell a template that
            // refused the messages (`TemplateError::raised`) from one that broke.
            e @ infr_chat::TemplateError::Render(_) => anyhow::Error::new(e),
        })
    }

    /// Build the FORCED tool-call grammar constraint for this model's tokenizer (see
    /// [`crate::grammar::ToolConstrainer`]); `None` for auto/none/absent tool_choice.
    pub fn tool_constraint(
        &self,
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
    ) -> Result<Option<crate::grammar::Constraint>> {
        let vocab = self.tokenizer.get_vocab_size(true);
        self.tools
            .constraint(&self.tokenizer, vocab, &self.eos_ids, tools, tool_choice)
    }

    /// The `response_format` constraint for this model's tokenizer: a JSON value matching
    /// `schema`, or tool calls when `tools` are offered and callable (see
    /// [`crate::grammar::ToolConstrainer::response_constraint`]).
    pub fn response_constraint(
        &self,
        schema: &serde_json::Value,
        tools: Option<&serde_json::Value>,
    ) -> Result<crate::grammar::Constraint> {
        let vocab = self.tokenizer.get_vocab_size(true);
        self.tools
            .response_constraint(&self.tokenizer, vocab, &self.eos_ids, schema, tools)
    }

    /// How many tokens `prompt` is, tokenized exactly as the generation paths tokenize a rendered
    /// prompt (`SeamModel::encode`: special tokens parsed, nothing added).
    pub fn count_tokens(&self, prompt: &str) -> Result<usize> {
        Ok(self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?
            .len())
    }

    /// Detokenize ids (markers preserved) — the serve-side parse of a constrained tool-call body.
    pub fn decode_ids(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| anyhow::anyhow!("decode: {e}"))
    }

    /// One token's decoded text and exact bytes, for the `logprobs` reply fields. A byte-fallback
    /// token that only completes in context comes back as its raw byte with a replacement
    /// character in the text, rather than the replacement character's own three bytes.
    pub fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        let bytes = token_bytes(&self.tokenizer, self.byte_level, id)?;
        Some((String::from_utf8_lossy(&bytes).into_owned(), bytes))
    }

    /// Whether `id` is a special token that streamed text leaves out: the stream decodes with
    /// special tokens skipped, so such a token adds nothing to a reply. A token that decodes to
    /// nothing either way (a lone word-boundary marker) is not one.
    pub fn token_is_hidden(&self, id: u32) -> bool {
        let text = |skip: bool| self.tokenizer.decode(&[id], skip).ok();
        text(true).is_some_and(|t| t.is_empty()) && text(false).is_some_and(|t| !t.is_empty())
    }
}

/// Whether `tok` decodes through GPT-2's byte-to-unicode alphabet: a `ByteLevel` decoder, alone or
/// inside a `Sequence`. The decoder is what renders a reply, so it also covers a `tokenizer.json`
/// sidecar, which replaces the one built from the GGUF.
fn decodes_byte_level(tok: &tokenizers::Tokenizer) -> bool {
    use tokenizers::DecoderWrapper;
    match tok.get_decoder() {
        Some(DecoderWrapper::ByteLevel(_)) => true,
        Some(DecoderWrapper::Sequence(seq)) => seq
            .get_decoders()
            .iter()
            .any(|d| matches!(d, DecoderWrapper::ByteLevel(_))),
        _ => false,
    }
}

/// A token's raw bytes: `<0xXX>` byte-fallback tokens unpacked (non-byte-level vocabularies only:
/// in a byte-level one `<0x41>` is six characters of text), the byte-level alphabet mapped
/// back when `byte_level` (see [`decodes_byte_level`]), and everything else decoded through the
/// tokenizer's decoder. A SentencePiece piece such as `ón` is spelled with characters that also
/// sit in the byte-level alphabet, so the vocabulary kind, not the characters, picks the mapping.
fn token_bytes(tok: &tokenizers::Tokenizer, byte_level: bool, id: u32) -> Option<Vec<u8>> {
    if let Some(raw) = tok.id_to_token(id) {
        if !byte_level {
            if let Some(byte) = hex_byte_token(&raw) {
                return Some(vec![byte]);
            }
        }
        if byte_level {
            if let Some(bytes) = byte_level_bytes(&raw) {
                return Some(bytes);
            }
        }
    }
    tok.decode(&[id], true).ok().map(String::into_bytes)
}

/// A GGUF byte-fallback token (`<0xE4>`), as the single byte it stands for.
fn hex_byte_token(raw: &str) -> Option<u8> {
    let hex = raw.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// GPT-2's byte-to-unicode alphabet, inverted: a byte-level BPE token's chars back to its bytes.
/// `None` when any char is outside the alphabet (an SPM token, a literal Unicode piece), so the
/// caller falls back to the decoder.
fn byte_level_bytes(raw: &str) -> Option<Vec<u8>> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static INVERSE: OnceLock<HashMap<char, u8>> = OnceLock::new();
    let inverse = INVERSE.get_or_init(|| {
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend(b'!'..=b'~');
        bytes.extend(0xA1..=0xAC);
        bytes.extend(0xAE..=0xFF);
        let mut chars: Vec<u32> = bytes.iter().map(|&b| u32::from(b)).collect();
        let mut next = 0u32;
        for b in 0..=u8::MAX {
            if !bytes.contains(&b) {
                bytes.push(b);
                chars.push(256 + next);
                next += 1;
            }
        }
        bytes
            .into_iter()
            .zip(chars)
            .filter_map(|(b, c)| char::from_u32(c).map(|c| (c, b)))
            .collect()
    });
    raw.chars().map(|c| inverse.get(&c).copied()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::loader::{MetaValue, Metadata};

    #[test]
    fn logprob_token_bytes_map_the_byte_level_alphabet() {
        assert_eq!(hex_byte_token("<0xE4>"), Some(0xE4));
        assert_eq!(hex_byte_token("<0x4>"), None);
        assert_eq!(hex_byte_token("<0xZZ>"), None);
        // GPT-2's `Ġ` is a space, and its private-use chars are the bytes with no printable form.
        assert_eq!(byte_level_bytes("Ġhello"), Some(b" hello".to_vec()));
        assert_eq!(byte_level_bytes("Ċ"), Some(vec![b'\n']));
        // SentencePiece's `▁` is not in the byte-level alphabet: the decoder handles it.
        assert_eq!(byte_level_bytes("▁hello"), None);
        assert_eq!(byte_level_bytes("日本語"), None);
    }

    fn synthetic_vocab(
        model: &str,
        tokens: &[&str],
        extra: Vec<(&str, MetaValue)>,
    ) -> tokenizers::Tokenizer {
        let mut md = Metadata::default();
        md.kv
            .insert("tokenizer.ggml.model".into(), MetaValue::Str(model.into()));
        md.kv.insert(
            "tokenizer.ggml.tokens".into(),
            MetaValue::Arr(
                tokens
                    .iter()
                    .map(|t| MetaValue::Str(t.to_string()))
                    .collect(),
            ),
        );
        for (k, v) in extra {
            md.kv.insert(k.into(), v);
        }
        crate::tokenizer::tokenizer_from_metadata(&md).expect("synthetic vocab")
    }

    /// A literal `<0x41>` piece is one byte only where `<0xXX>` is the byte fallback: in a
    /// byte-level vocabulary it is six characters of text.
    #[test]
    fn hex_byte_pieces_are_bytes_only_outside_byte_level_vocabularies() {
        let spm = synthetic_vocab(
            "llama",
            &["<unk>", "<0x41>"],
            vec![(
                "tokenizer.ggml.scores",
                MetaValue::Arr([0.0, -1.0].map(MetaValue::F64).to_vec()),
            )],
        );
        assert_eq!(token_bytes(&spm, false, 1), Some(vec![0x41]));

        let bpe = synthetic_vocab(
            "gpt2",
            &["a", "<0x41>"],
            vec![("tokenizer.ggml.merges", MetaValue::Arr(Vec::new()))],
        );
        assert_eq!(token_bytes(&bpe, true, 1), Some(b"<0x41>".to_vec()));
    }

    /// An SPM piece spelled only with characters of GPT-2's byte alphabet (`ó` is U+00F3, a byte
    /// there) is still its own UTF-8, while a byte-level token is mapped back through the
    /// alphabet, down to a lone byte that is no text of its own.
    #[test]
    fn logprob_bytes_follow_the_decoder_not_the_characters() {
        let spm = synthetic_vocab(
            "llama",
            &["<unk>", "\u{f3}n"],
            vec![(
                "tokenizer.ggml.scores",
                MetaValue::Arr([0.0, -1.0].map(MetaValue::F64).to_vec()),
            )],
        );
        assert!(!decodes_byte_level(&spm));
        assert_eq!(
            token_bytes(&spm, false, 1),
            Some("\u{f3}n".as_bytes().to_vec())
        );

        let bpe = synthetic_vocab(
            "gpt2",
            &["a", "\u{0120}hello", "\u{c3}\u{b3}n", "\u{c3}"],
            vec![("tokenizer.ggml.merges", MetaValue::Arr(Vec::new()))],
        );
        assert!(decodes_byte_level(&bpe));
        assert_eq!(token_bytes(&bpe, true, 1), Some(b" hello".to_vec()));
        assert_eq!(
            token_bytes(&bpe, true, 2),
            Some("\u{f3}n".as_bytes().to_vec())
        );
        // A lone lead byte is no text of its own: only the alphabet gives it back as `0xC3`, where
        // the decoder would hand back a replacement character.
        assert_eq!(token_bytes(&bpe, true, 3), Some(vec![0xC3]));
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
        let vocab = tok.get_vocab_size(true);
        let mut c = crate::grammar::ToolConstrainer::default()
            .response_constraint(&tok, vocab, &[0], &serde_json::json!({}), None)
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

    #[test]
    fn shared_chat_accumulates_history_and_strips_think() {
        let rendered = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let model = ScriptModel {
            rendered: rendered.clone(),
            reply: "<think>reason</think>\n\nParis".into(),
        };
        let mut chat = Chat::new(Box::new(model), true);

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
            let mut chat = Chat::new(Box::new(model), thinking);
            chat.turn("how?", 8, &mut |_| {}).unwrap();
            assert_eq!(chat.history[1].1, stored, "thinking {thinking}");
        }
    }

    /// A mock whose FIRST `generate` fails and whose later ones succeed — proves a failed generate
    /// does not orphan the just-pushed user turn (finding: a `generate` `Err` used to propagate
    /// with the user turn still in `history`, so the next `turn` pushed a 2nd consecutive user
    /// message and corrupted the conversation).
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
        let mut chat = Chat::new(Box::new(model), true);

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
    /// `SeamModel` carries — never `std::env::var` (R7). Both halves of the knob: the raw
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

    /// `OaiRenderer::open_with_tokenizer` refuses a mistyped `bos_token_id` or `eos_token_id`
    /// naming the key, while a valid GGUF opens cleanly and applies its BOS token.
    #[test]
    fn oai_renderer_refuses_mistyped_token_ids() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
        let build = |bos: Meta, eos: Meta| SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::StrArr(vec!["<bos>".into(), "<eos>".into(), "hello".into()]),
                ),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)),
                ("tokenizer.ggml.bos_token_id".into(), bos),
                ("tokenizer.ggml.eos_token_id".into(), eos),
            ],
            tensors: Vec::new(),
        };

        let ok_tmp = TempGguf::write("oai-tok-ok", &build(Meta::U32(0), Meta::U32(1)));
        let renderer = OaiRenderer::open_with_tokenizer(ok_tmp.path(), None, ecfg.clone())
            .expect("valid GGUF opens cleanly");
        assert_eq!(renderer.with_bos("hello"), "<bos>hello");

        let bad_bos = TempGguf::write(
            "oai-tok-bad-bos",
            &build(Meta::Str("0".into()), Meta::U32(1)),
        );
        let Err(err) = OaiRenderer::open_with_tokenizer(bad_bos.path(), None, ecfg.clone()) else {
            panic!("mistyped bos_token_id must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.bos_token_id") && msg.contains("not a"),
            "unexpected error for mistyped bos_token_id: {msg}"
        );

        let bad_eos = TempGguf::write(
            "oai-tok-bad-eos",
            &build(Meta::U32(0), Meta::Str("1".into())),
        );
        let Err(err) = OaiRenderer::open_with_tokenizer(bad_eos.path(), None, ecfg.clone()) else {
            panic!("mistyped eos_token_id must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.eos_token_id") && msg.contains("not a"),
            "unexpected error for mistyped eos_token_id: {msg}"
        );

        // Values above u32::MAX must be refused instead of silently wrapping.
        let over = u64::from(u32::MAX) + 1;
        let over_bos = TempGguf::write("oai-tok-over-bos", &build(Meta::U64(over), Meta::U32(1)));
        let Err(err) = OaiRenderer::open_with_tokenizer(over_bos.path(), None, ecfg.clone()) else {
            panic!("bos_token_id > u32::MAX must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.bos_token_id")
                && msg.contains(&over.to_string())
                && msg.contains("u32::MAX"),
            "unexpected error for overflowing bos_token_id: {msg}"
        );

        let over_eos = TempGguf::write("oai-tok-over-eos", &build(Meta::U32(0), Meta::U64(over)));
        let Err(err) = OaiRenderer::open_with_tokenizer(over_eos.path(), None, ecfg) else {
            panic!("eos_token_id > u32::MAX must be refused");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tokenizer.ggml.eos_token_id")
                && msg.contains(&over.to_string())
                && msg.contains("u32::MAX"),
            "unexpected error for overflowing eos_token_id: {msg}"
        );
    }

    /// `OaiRenderer::open_with_tokenizer` refuses a mistyped `tokenizer.ggml.add_bos_token`
    /// naming the key, while an absent key keeps the `llama` => true / `gpt2` => false default.
    #[test]
    fn oai_renderer_refuses_mistyped_add_bos_token() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
        let build = |model: &str, add_bos: Option<Meta>| {
            let mut meta = vec![
                ("tokenizer.ggml.model".into(), Meta::Str(model.into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::StrArr(vec!["<bos>".into(), "<eos>".into(), "hello".into()]),
                ),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(1)),
            ];
            if let Some(v) = add_bos {
                meta.push(("tokenizer.ggml.add_bos_token".into(), v));
            }
            SyntheticModel {
                meta,
                tensors: Vec::new(),
            }
        };

        for (tag, bad) in [
            ("oai-addbos-u32", Meta::U32(1)),
            ("oai-addbos-str", Meta::Str("true".into())),
        ] {
            let tmp = TempGguf::write(tag, &build("gpt2", Some(bad)));
            let Err(err) = OaiRenderer::open_with_tokenizer(tmp.path(), None, ecfg.clone()) else {
                panic!("{tag}: mistyped add_bos_token must be refused");
            };
            let msg = format!("{err:#}");
            assert!(
                msg.contains("tokenizer.ggml.add_bos_token") && msg.contains("not a boolean"),
                "{tag}: unexpected error: {msg}"
            );
        }

        // Absent `add_bos_token` defaults to false for gpt2 and true for llama.
        let gpt2_default = TempGguf::write("oai-addbos-gpt2-def", &build("gpt2", None));
        let r = OaiRenderer::open_with_tokenizer(gpt2_default.path(), None, ecfg.clone())
            .expect("gpt2 without add_bos_token opens");
        assert_eq!(r.with_bos("hello"), "hello");

        let llama_default = TempGguf::write("oai-addbos-llama-def", &build("llama", None));
        let r = OaiRenderer::open_with_tokenizer(llama_default.path(), None, ecfg)
            .expect("llama without add_bos_token opens");
        assert_eq!(r.with_bos("hello"), "<bos>hello");
    }

    /// `OaiRenderer::tool_constraint` and `response_constraint` pass the full end-of-generation
    /// set (`eos` plus chat EOG tokens like `<|im_end|>` and `eot_token_id`) to llguidance so
    /// chat stop tokens are allowed when the grammar accepts rather than masked to `-inf`.
    #[test]
    fn oai_renderer_constraints_allow_all_eog_tokens() {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;

        let mut chars: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        chars.sort_unstable();
        let mut tokens: Vec<String> = chars.into_iter().map(|c| c.to_string()).collect();
        let eos_id = tokens.len() as u32;
        tokens.push("<eos>".into());
        let im_end_id = tokens.len() as u32;
        tokens.push("<|im_end|>".into());
        let eot_id = tokens.len() as u32;
        tokens.push("<|custom_eot|>".into());
        let other_ctrl_id = tokens.len() as u32;
        tokens.push("<|non_eog|>".into());
        let vocab = tokens.len();

        let mut token_types = vec![1u32; vocab];
        token_types[eos_id as usize] = 3; // CONTROL
        token_types[im_end_id as usize] = 3; // CONTROL
        token_types[eot_id as usize] = 3; // CONTROL
        token_types[other_ctrl_id as usize] = 3; // CONTROL (not an EOG token)

        let model = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens)),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                (
                    "tokenizer.ggml.token_type".into(),
                    Meta::U32Arr(token_types),
                ),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos_id)),
                ("tokenizer.ggml.eot_token_id".into(), Meta::U32(eot_id)),
            ],
            tensors: Vec::new(),
        };
        let tmp = TempGguf::write("oai-eog-constraints", &model);
        let ecfg = std::sync::Arc::new(crate::EngineConfig::default());
        let renderer = OaiRenderer::open_with_tokenizer(tmp.path(), None, ecfg.clone())
            .expect("synthetic GGUF opens");
        assert!(
            renderer.eos_ids.contains(&eos_id)
                && renderer.eos_ids.contains(&im_end_id)
                && renderer.eos_ids.contains(&eot_id),
            "expected all EOG ids in renderer.eos_ids: {:?}",
            renderer.eos_ids
        );
        assert!(
            !renderer.eos_ids.contains(&other_ctrl_id),
            "non-EOG control token must not be in renderer.eos_ids"
        );

        let feed_text = |r: &OaiRenderer, c: &mut crate::grammar::Constraint, text: &str| {
            let ids = r
                .tokenizer
                .encode(text, false)
                .expect("encode")
                .get_ids()
                .to_vec();
            for id in ids {
                assert!(
                    c.try_accept(id).expect("try_accept"),
                    "failed to accept token {id} for {text:?}"
                );
            }
            assert!(
                c.accepting().expect("accepting"),
                "expected accepting state after {text:?}"
            );
        };

        // 1. response_constraint: open accepting integer ("1" can continue with more digits OR
        //    stop on any EOG token) -> all EOG tokens stay finite while non-EOG control is -inf.
        let schema = serde_json::json!({ "type": "integer" });
        let mut resp = renderer
            .response_constraint(&schema, None)
            .expect("response_constraint");
        for id in [eos_id, im_end_id, eot_id] {
            assert!(
                resp.eos_tokens().contains(&id),
                "response_constraint tok_trie missing EOG id {id}: {:?}",
                resp.eos_tokens()
            );
        }
        feed_text(&renderer, &mut resp, "1");
        let mut logits = vec![0.0f32; vocab];
        resp.apply_mask(&mut logits).expect("apply_mask response");
        for (name, id) in [("eos", eos_id), ("<|im_end|>", im_end_id), ("eot", eot_id)] {
            assert!(
                logits[id as usize].is_finite(),
                "response_constraint masked {name} (id {id}) to -inf"
            );
        }
        assert!(
            !logits[other_ctrl_id as usize].is_finite(),
            "non-EOG control token must stay masked to -inf"
        );

        // 2. tool_constraint on a FRESH OaiRenderer (so tool_constraint builds ToolConstrainer's
        //    TokEnv itself) -> its tok_trie carries every EOG token.
        let renderer2 = OaiRenderer::open_with_tokenizer(tmp.path(), None, ecfg)
            .expect("second synthetic GGUF opens");
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }
        }]);
        let tool = renderer2
            .tool_constraint(Some(&tools), Some("required"))
            .expect("tool_constraint")
            .expect("required forces a constraint");
        for id in [eos_id, im_end_id, eot_id] {
            assert!(
                tool.eos_tokens().contains(&id),
                "tool_constraint tok_trie missing EOG id {id}: {:?}",
                tool.eos_tokens()
            );
        }
    }
}
