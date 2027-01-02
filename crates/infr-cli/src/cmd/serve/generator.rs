//! The server's generators: one serialised model, or N parallel KV slots.

use super::*;

/// Serve adapter for the seam-backed [`infr_llama::chat::ChatModel`]s (qwen35 on any backend, dense/MoE on the
/// Vulkan seam or the CPU/Metal reference): renders the FULL OpenAI conversation — including tool
/// specs and prior tool calls/results — through the model's own chat template
/// (`infr_chat::render_chat_oai`, model-independent), generates through the SAME `ChatModel`
/// primitive `infr run`/`bench` drive (persistent session ⇒ per-request suffix-only prefill), and
/// streams through the same `ChatStream` splitter (reasoning/content/auto-parsed tool calls).
/// Grammar-FORCED tool_choice and `response_format` build an `mskr` constraint and generate
/// through `generate_constrained` (llama.cpp-parity reliability); auto/none stream through the
/// parser.
/// SERIALISED: the backend is a `&mut`-only `ChatModel` with a single KV session, so concurrent
/// requests take turns behind a `Mutex`. Used for CPU / Metal / diffusion-gemma, which have no
/// multi-slot engine — `cmd_serve` pins those to `--parallel 1` so the queueing is explicit rather
/// than a silent serialisation of a server the user asked to parallelise.
pub(super) struct SeamGenerator {
    pub(super) model: std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>>,
    pub(super) renderer: infr_llama::chat::OaiRenderer,
    pub(super) watch: infr_llama::WeightWatch,
    /// The backend label `/status` reports. Fixed at construction: reading anything off `model`
    /// would wait on its lock, which a generation holds for its whole run.
    pub(super) backend: &'static str,
    /// What `/status` and `/metrics` report of the model, copied out of it at construction,
    /// after every generation and whenever a request is prepared while no generation holds it,
    /// for the same reason. Its lock is never held across a generation.
    pub(super) facts: std::sync::Mutex<Facts>,
    /// The model's logits row length (`Config::vocab`), read once at construction for the same
    /// reason: the server's `logit_bias` id check asks for it on the request path.
    pub(super) vocab: usize,
    /// [`infr_llama::chat::ChatModel::supports_constraint`], read at construction for the same
    /// reason.
    pub(super) constrains: bool,
    /// [`infr_llama::chat::ChatModel::supports_logprobs`], read at construction for the same
    /// reason: the server asks it on the request path, before queueing, and a generation holds
    /// the model's lock for its whole run.
    pub(super) logprobs: bool,
    /// [`infr_llama::chat::ChatModel::max_prompt_tokens`], `0` while unknown: read at
    /// construction, after every generation, and whenever a request is prepared while no
    /// generation holds the model (a lazily opened session only knows its size once open), so a
    /// request can be measured against it without waiting on the model's lock.
    pub(super) max_prompt: std::sync::atomic::AtomicUsize,
    pub(super) embeds: bool,
    pub(super) embd_dim: Option<usize>,
    /// Whether the model has an LM head to generate with: an embedding-only encoder does not.
    pub(super) generates: bool,
}

impl SeamGenerator {
    /// `tok` is the sidecar the model was loaded with, so the renderer encodes with the same
    /// vocabulary.
    pub(super) fn new(
        gguf_path: &Path,
        tok: Option<&Path>,
        model: Box<dyn infr_llama::chat::ChatModel + Send>,
        backend: &'static str,
        cfg: Arc<Config>,
    ) -> anyhow::Result<Self> {
        let model_cfg = model.render_model().config();
        let vocab = model_cfg.vocab;
        let embd_dim = model_cfg.embed_out_dim();
        let generates = generates_text(model_cfg);
        let pooling_ok = !matches!(
            model_cfg.pooling_type,
            Some(infr_llama::PoolingType::None | infr_llama::PoolingType::Rank)
        );
        let renderer = infr_llama::chat::OaiRenderer::open_with_tokenizer(gguf_path, tok, cfg)?;
        let watch = model.weight_watch()?;
        let mut out = Self::from_parts(model, renderer, watch, backend, vocab);
        out.embeds &= pooling_ok;
        out.embd_dim = Some(embd_dim);
        out.generates = generates;
        Ok(out)
    }

    pub(super) fn from_parts(
        model: Box<dyn infr_llama::chat::ChatModel + Send>,
        renderer: infr_llama::chat::OaiRenderer,
        watch: infr_llama::WeightWatch,
        backend: &'static str,
        vocab: usize,
    ) -> Self {
        Self {
            backend,
            facts: std::sync::Mutex::new(Facts::of(model.as_ref())),
            vocab,
            constrains: model.supports_constraint(),
            logprobs: model.supports_logprobs(),
            max_prompt: model.max_prompt_tokens().unwrap_or(0).into(),
            embeds: model.supports_embeddings(),
            embd_dim: None,
            generates: true,
            model: std::sync::Mutex::new(model),
            renderer,
            watch,
        }
    }

    /// Copy out of `model` what is read without its lock. A lazily opened session only has its
    /// sizes and its device once open, and may be reopened larger.
    fn note(&self, model: &dyn infr_llama::chat::ChatModel) {
        self.max_prompt.store(
            model.max_prompt_tokens().unwrap_or(0),
            std::sync::atomic::Ordering::Relaxed,
        );
        let facts = Facts::of(model);
        *self.facts() = facts;
    }

    fn facts(&self) -> std::sync::MutexGuard<'_, Facts> {
        // Only ever assigned or cloned whole, so a poisoned one is as good as any.
        self.facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Whether a model of this config can generate text: an embedding-only encoder has no LM head.
pub(super) fn generates_text(model_cfg: &infr_llama::Config) -> bool {
    !model_cfg.is_embedding_only()
}

/// A serialised model's part of [`infr_server::GeneratorStatus`].
#[derive(Clone, Default)]
pub(super) struct Facts {
    /// [`infr_llama::chat::ChatModel::device_name`].
    device: Option<String>,
    /// [`infr_llama::chat::ChatModel::ctx_len`].
    ctx_per_slot: Option<usize>,
    /// `infr_llama::chat::ChatModel::vram_reader`.
    #[cfg(vulkan_backend)]
    vram: Option<infr_llama::chat::VramReader>,
}

impl Facts {
    fn of(model: &dyn infr_llama::chat::ChatModel) -> Self {
        Self {
            device: model.device_name(),
            ctx_per_slot: model.ctx_len(),
            #[cfg(vulkan_backend)]
            vram: model.vram_reader(),
        }
    }
}

/// CONCURRENT: N KV slots on the Vulkan seam, round-robin on the GPU at token granularity — see
/// `infr_llama::parallel::ParallelSeam`. The `infr serve --parallel N` default path when Vulkan is
/// compiled in.
#[cfg(vulkan_backend)]
pub(super) struct ParallelGenerator {
    engine: infr_llama::parallel::ParallelSeam,
    renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    /// The model's logits row length, as for [`SeamGenerator`].
    vocab: usize,
    embeds: bool,
    embd_dim: usize,
    generates: bool,
}

#[cfg(vulkan_backend)]
impl ParallelGenerator {
    /// `tok` is the sidecar the model was loaded with, as for [`SeamGenerator::new`].
    pub(super) fn new(
        gguf_path: &Path,
        tok: Option<&Path>,
        engine: infr_llama::parallel::ParallelSeam,
        cfg: Arc<Config>,
    ) -> anyhow::Result<Self> {
        let model_cfg = engine.model().config();
        let vocab = model_cfg.vocab;
        let embd_dim = model_cfg.embed_out_dim();
        let embeds = !model_cfg.diffusion_gemma
            && !matches!(
                model_cfg.pooling_type,
                Some(infr_llama::PoolingType::None | infr_llama::PoolingType::Rank)
            );
        let generates = generates_text(model_cfg);
        let watch = engine.weight_watch()?;
        Ok(Self {
            generates,
            vocab,
            embeds,
            embd_dim,
            engine,
            renderer: infr_llama::chat::OaiRenderer::open_with_tokenizer(gguf_path, tok, cfg)?,
            watch,
        })
    }
}

/// The two things a serve backend must do, so the OpenAI wire logic (rendering, forced tool calls,
/// stop sequences, reasoning/content splitting) lives in ONE place — [`run_chat`] — instead of being
/// duplicated per backend.
pub(super) trait GenBackend: Send + Sync {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer;

    /// This backend's weight-file watch, checked once per request in [`run_chat`]. Serving from a
    /// mapping whose file has been overwritten is how a process starts returning confident
    /// nonsense, so a served reply is worth one `fstat`.
    fn weights(&self) -> &infr_llama::WeightWatch;

    /// One token's decoded text and exact bytes, for `logprobs`. `None` leaves the entry empty.
    fn token_text(&self, _id: u32) -> Option<(String, Vec<u8>)> {
        None
    }

    /// Whether `id` is a special token the streamed text leaves out, so its `logprobs` entry
    /// belongs to no returned text.
    fn token_hidden(&self, _id: u32) -> bool {
        false
    }

    /// The reply budget for a request that names none: `sampling.max_new` (`INFR_MAX_NEW`; the
    /// default is `SamplingCfg`'s) off the config this backend's renderer was opened with. A
    /// trait method rather than a free function because the config is per-backend state — and
    /// the default body serves both generators, since both hold the same renderer (`run_chat`
    /// used to read the `INFR_MAX_NEW` variable from the process environment here).
    fn max_new_default(&self) -> usize {
        self.renderer().engine_cfg().sampling.max_new
    }

    /// This sequence's own state: sampling config, abort latch, and (when the engine is
    /// multi-slot) its turn on the GPU baton.
    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx;

    /// Whether `generate` honours a constraint here; a request that needs one is refused up front
    /// on a backend that would only fail it mid-generation.
    fn can_constrain(&self) -> bool;

    /// The longest prompt `generate` accepts, if known without waiting on a generation.
    fn max_prompt_tokens(&self) -> Option<usize>;

    /// Vocabulary size for token-id bounds checking.
    fn vocab_size(&self) -> usize {
        0
    }

    /// Whether this backend's model can generate text; chat and completion requests are refused
    /// before anything runs where it cannot.
    fn generates(&self) -> bool {
        true
    }

    /// Whether this backend supports sequence embeddings.
    fn supports_embeddings(&self) -> bool {
        false
    }

    /// Hidden embedding width (`n_embd`), if known without waiting on a generation.
    fn embedding_dim(&self) -> Option<usize> {
        None
    }

    /// Compute one L2-normalized embedding vector for `tokens`, returning `(vector, cached_tokens)`.
    fn embed_ids_with_stats(
        &self,
        _tokens: &[u32],
        _req: &infr_llama::sampling::RequestCtx,
    ) -> anyhow::Result<(Vec<f32>, usize)> {
        Err(
            infr_llama::EmbeddingsUnsupported("this backend does not support embeddings".into())
                .into(),
        )
    }

    fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats>;

    /// Token-id twin of [`generate`](Self::generate) for prompts tokenized in preparation
    /// ([`prepare_for_server`] / [`prepare_completion_for_server`]): prefills `prompt_tokens`
    /// directly without re-tokenizing. Default decodes `prompt_tokens` and delegates to
    /// `generate` for test mocks; every production backend overrides it.
    fn generate_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let prompt = self.renderer().decode_ids(prompt_tokens)?;
        self.generate(&prompt, max_new, constraint, req, on_piece)
    }
}

impl GenBackend for SeamGenerator {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        &self.renderer
    }

    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }

    fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        self.renderer.token_text(id)
    }

    fn token_hidden(&self, id: u32) -> bool {
        self.renderer.token_is_hidden(id)
    }

    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        // No gate: this backend is serialised by the Mutex below, so there is never more than one
        // sequence on the GPU to take turns with.
        infr_llama::sampling::RequestCtx::new(sampling)
    }

    fn can_constrain(&self) -> bool {
        self.constrains
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        // Refresh from the model when no generation holds it — never wait for one: a session
        // opened since the last read (by a warmup, or a generation that failed) is seen here.
        if let Ok(model) = self.model.try_lock() {
            self.note(&**model);
        }
        match self.max_prompt.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn generates(&self) -> bool {
        self.generates
    }

    fn supports_embeddings(&self) -> bool {
        self.embeds
    }

    fn embedding_dim(&self) -> Option<usize> {
        self.embd_dim
    }

    fn embed_ids_with_stats(
        &self,
        tokens: &[u32],
        req: &infr_llama::sampling::RequestCtx,
    ) -> anyhow::Result<(Vec<f32>, usize)> {
        let mut model = lock_recovered(&self.model);
        let out = model.embed_ids_with_stats(tokens, Some(req));
        self.note(&**model);
        out
    }

    fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let mut model = lock_recovered(&self.model);
        let out = match constraint {
            Some(c) => model.generate_constrained(prompt, max_new, c, Some(req), on_piece),
            None => model.generate(prompt, max_new, Some(req), on_piece),
        };
        self.note(&**model);
        out
    }

    fn generate_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let mut model = lock_recovered(&self.model);
        let out = match constraint {
            Some(c) => {
                match model.generate_ids_constrained(prompt_tokens, max_new, c, Some(req), on_piece)
                {
                    Some(res) => res,
                    None => {
                        let prompt = self.renderer.decode_ids(prompt_tokens)?;
                        model.generate_constrained(&prompt, max_new, c, Some(req), on_piece)
                    }
                }
            }
            None => match model.generate_ids(prompt_tokens, max_new, Some(req), on_piece) {
                Some(res) => res,
                None => {
                    let prompt = self.renderer.decode_ids(prompt_tokens)?;
                    model.generate(&prompt, max_new, Some(req), on_piece)
                }
            },
        };
        self.note(&**model);
        out
    }
}

/// Take the serialised model even when a previous generation PANICKED while holding it.
///
/// The server survives a panicking generation (`spawn_blocking` turns it into a failed request),
/// but the panic poisons this mutex, and an `expect` here would then fail every later request for
/// the life of the process. A step that unwound half-way can leave the session's record of cached
/// tokens describing work that never happened, so `reset_kv` drops that token/session state before
/// reuse and the next request re-prefills from scratch. That is ALL it resets: state inside the
/// backend that the panic broke (a lock it poisoned, a half-recorded submit) is not repaired, and
/// requests that reach it will keep failing. Clearing the poison makes the reset happen once, not
/// on every later request.
pub(super) fn lock_recovered(
    m: &std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>>,
) -> std::sync::MutexGuard<'_, Box<dyn infr_llama::chat::ChatModel + Send>> {
    m.lock().unwrap_or_else(|poisoned| {
        let mut model = poisoned.into_inner();
        tracing::warn!("a previous generation panicked; discarding its KV session");
        model.reset_kv();
        m.clear_poison();
        model
    })
}

#[cfg(vulkan_backend)]
impl GenBackend for ParallelGenerator {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        &self.renderer
    }

    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }

    fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        self.renderer.token_text(id)
    }

    fn token_hidden(&self, id: u32) -> bool {
        self.renderer.token_is_hidden(id)
    }

    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        self.engine.request_ctx(sampling)
    }

    fn can_constrain(&self) -> bool {
        true
    }

    /// The runner keeps one row of a slot for the first reply token (see `reply_budget`).
    fn max_prompt_tokens(&self) -> Option<usize> {
        Some(self.engine.max_ctx().saturating_sub(1))
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn generates(&self) -> bool {
        self.generates
    }

    fn supports_embeddings(&self) -> bool {
        self.embeds
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(self.embd_dim)
    }

    fn embed_ids_with_stats(
        &self,
        tokens: &[u32],
        req: &infr_llama::sampling::RequestCtx,
    ) -> anyhow::Result<(Vec<f32>, usize)> {
        self.engine.embed_ids_with_stats(tokens, req)
    }

    fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.engine
            .generate(prompt, max_new, constraint, req, |p| on_piece(p))
    }

    fn generate_ids(
        &self,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.engine
            .generate_ids(prompt_tokens, max_new, constraint, req, |p| on_piece(p))
    }
}

/// A Vulkan memory snapshot as `/status` words it.
#[cfg(vulkan_backend)]
fn vram_memory(vram: infr_vulkan::VramInfo) -> infr_server::DeviceMemory {
    infr_server::DeviceMemory {
        total_bytes: vram.total,
        available_bytes: vram.available,
        device_total_bytes: vram.device_total(),
        limit_bytes: vram.configured_limit,
        live: vram.live,
        unified: vram.uma,
    }
}

/// The default Metal device's working set, read without the model: the budget is the total in
/// force, and what is available is the budget less this process's own allocations, since Metal
/// does not say what other processes hold.
#[cfg(metal_backend)]
fn metal_memory() -> Option<infr_server::DeviceMemory> {
    let set = infr_llama::metal_working_set()?;
    Some(infr_server::DeviceMemory {
        total_bytes: set.budget_bytes,
        available_bytes: set.budget_bytes.saturating_sub(set.allocated_bytes),
        // The device's own memory is the host's where it is shared; else only the budget is known.
        device_total_bytes: set
            .unified
            .then(infr_plat::mem::total)
            .flatten()
            .unwrap_or(set.budget_bytes),
        limit_bytes: None,
        live: true,
        unified: set.unified,
    })
}

/// No Metal model is built without the Metal backend.
#[cfg(not(metal_backend))]
fn metal_memory() -> Option<infr_server::DeviceMemory> {
    None
}

/// Host memory snapshot for a CPU-backed generator, read directly from the OS without touching
/// the model's lock. Returns `None` on platforms where `infr_plat::mem` has no probe.
fn cpu_memory() -> Option<infr_server::DeviceMemory> {
    let total = infr_plat::mem::total()?;
    let available = infr_plat::mem::available()?;
    Some(infr_server::DeviceMemory {
        total_bytes: total,
        available_bytes: available.bytes,
        device_total_bytes: total,
        limit_bytes: None,
        live: true,
        unified: true,
    })
}

impl infr_server::ChatGenerator for SeamGenerator {
    /// Only a Vulkan model can be poisoned. The process-wide flag is read because the model sits
    /// behind a lock a generation holds, so its backend cannot be asked directly; the flag is
    /// process-wide, so it also fires for a poisoned device this model does not use.
    fn poisoned(&self) -> bool {
        #[cfg(vulkan_backend)]
        {
            self.backend == "vulkan" && infr_vulkan::any_backend_poisoned()
        }
        #[cfg(not(vulkan_backend))]
        {
            false
        }
    }

    /// The copied [`Facts`] and a memory reading taken now; never waits on `self.model`.
    fn status(&self) -> infr_server::GeneratorStatus {
        let facts = self.facts().clone();
        infr_server::GeneratorStatus {
            backend: self.backend,
            device: facts.device,
            ctx_per_slot: facts.ctx_per_slot,
            memory: match self.backend {
                "cpu" => cpu_memory(),
                "metal" => metal_memory(),
                // Diffusion-gemma: every other Vulkan model is a `ParallelGenerator`'s.
                #[cfg(vulkan_backend)]
                _ => facts.vram.map(|read| vram_memory(read())),
                #[cfg(not(vulkan_backend))]
                _ => None,
            },
        }
    }

    fn context_length(&self) -> Option<usize> {
        GenBackend::max_prompt_tokens(self)
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn supports_logprobs(&self) -> bool {
        self.logprobs
    }

    fn chat(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_chat::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_chat(self, messages, tools, tool_choice, params, cancel, on_delta)
    }

    fn prepare(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &infr_server::GenParams,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_for_server(self, messages, tools, tool_choice, params).map(Some)
    }

    fn chat_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_chat::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        match prepared.into_state::<Prepared>() {
            Some(p) => run_prepared(self, p, params, cancel, on_delta),
            None => run_chat(self, messages, tools, tool_choice, params, cancel, on_delta),
        }
    }

    fn complete(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, None)
    }

    fn complete_with_logprobs(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, Some(on_logprob))
    }

    fn prepare_completion(
        &self,
        prompt: &str,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_completion_for_server(self, prompt).map(Some)
    }

    fn complete_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        match prepared.into_state::<PreparedCompletion>() {
            Some(p) => {
                run_completion_tokens(self, &p.tokens, params, cancel, on_text, Some(on_logprob))
            }
            None => run_completion(self, prompt, params, cancel, on_text, Some(on_logprob)),
        }
    }

    fn supports_embeddings(&self) -> bool {
        self.embeds
    }

    fn embedding_dim(&self) -> Option<usize> {
        self.embd_dim
    }

    fn prepare_embeddings(
        &self,
        inputs: &[infr_server::EmbeddingInput],
        dimensions: Option<usize>,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_embeddings_for_server(self, inputs, dimensions).map(Some)
    }

    fn embed(
        &self,
        inputs: &[infr_server::EmbeddingInput],
        dimensions: Option<usize>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
    ) -> anyhow::Result<infr_server::EmbeddingOutcome> {
        run_embeddings(self, None, inputs, dimensions, params, cancel)
    }

    fn embed_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        inputs: &[infr_server::EmbeddingInput],
        dimensions: Option<usize>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
    ) -> anyhow::Result<infr_server::EmbeddingOutcome> {
        run_embeddings(
            self,
            prepared.into_state::<PreparedEmbeddings>(),
            inputs,
            dimensions,
            params,
            cancel,
        )
    }
}

#[cfg(vulkan_backend)]
impl infr_server::ChatGenerator for ParallelGenerator {
    fn poisoned(&self) -> bool {
        // Always a Vulkan engine, so no backend check as in `SeamGenerator`.
        infr_vulkan::any_backend_poisoned()
    }

    fn status(&self) -> infr_server::GeneratorStatus {
        infr_server::GeneratorStatus {
            backend: "vulkan",
            device: Some(self.engine.device_name()),
            ctx_per_slot: Some(self.engine.max_ctx()),
            memory: Some(vram_memory(self.engine.vram())),
        }
    }

    fn context_length(&self) -> Option<usize> {
        GenBackend::max_prompt_tokens(self)
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn chat(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_chat::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_chat(self, messages, tools, tool_choice, params, cancel, on_delta)
    }

    fn prepare(
        &self,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &infr_server::GenParams,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_for_server(self, messages, tools, tool_choice, params).map(Some)
    }

    fn chat_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        messages: &[infr_chat::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&infr_chat::ToolChoice>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_chat::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        match prepared.into_state::<Prepared>() {
            Some(p) => run_prepared(self, p, params, cancel, on_delta),
            None => run_chat(self, messages, tools, tool_choice, params, cancel, on_delta),
        }
    }

    fn complete(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, None)
    }

    fn complete_with_logprobs(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, Some(on_logprob))
    }

    fn prepare_completion(
        &self,
        prompt: &str,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_completion_for_server(self, prompt).map(Some)
    }

    fn complete_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        match prepared.into_state::<PreparedCompletion>() {
            Some(p) => {
                run_completion_tokens(self, &p.tokens, params, cancel, on_text, Some(on_logprob))
            }
            None => run_completion(self, prompt, params, cancel, on_text, Some(on_logprob)),
        }
    }

    fn supports_embeddings(&self) -> bool {
        self.embeds
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(self.embd_dim)
    }

    fn prepare_embeddings(
        &self,
        inputs: &[infr_server::EmbeddingInput],
        dimensions: Option<usize>,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_embeddings_for_server(self, inputs, dimensions).map(Some)
    }

    fn embed(
        &self,
        inputs: &[infr_server::EmbeddingInput],
        dimensions: Option<usize>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
    ) -> anyhow::Result<infr_server::EmbeddingOutcome> {
        run_embeddings(self, None, inputs, dimensions, params, cancel)
    }

    fn embed_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        inputs: &[infr_server::EmbeddingInput],
        dimensions: Option<usize>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
    ) -> anyhow::Result<infr_server::EmbeddingOutcome> {
        run_embeddings(
            self,
            prepared.into_state::<PreparedEmbeddings>(),
            inputs,
            dimensions,
            params,
            cancel,
        )
    }
}
