//! What one request carries into the decode loop (the `infr serve` seam): its sampling overrides,
//! and the per-sequence state with its abort and cancel polls.
use super::step_gate::{GatePass, StepGate};

/// Per-request sampling overrides + penalty config — the CONFIG half of a [`RequestCtx`].
///
/// Every field is an `Option`/neutral default whose "unset" meaning is *inherit the process
/// default*, so a request that sends nothing generates EXACTLY as `infr run`/`bench`/the goldens do.
#[derive(Clone, Debug)]
pub struct RequestSampling {
    /// `None` = inherit the env/CLI default (this is what makes an ABSENT request field a no-op).
    pub temp: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    /// Per-request RNG seed. `None` = the usual `INFR_SEED`/wall-clock seed.
    pub seed: Option<u64>,
    /// OpenAI `presence_penalty` (-2..2): flat subtraction for any token already generated
    /// (generated tokens only, never prompt tokens). `None` = inherit the process default.
    pub presence_penalty: Option<f32>,
    /// OpenAI `frequency_penalty` (-2..2): subtraction scaled by the token's generated count
    /// (generated tokens only, never prompt tokens). `None` = inherit the process default.
    pub frequency_penalty: Option<f32>,
    /// llama.cpp `repeat_penalty` (1.0 = off): divides positive logits / multiplies negative ones
    /// for distinct tokens in the last [`repeat_last_n`](Self::repeat_last_n) tokens, seeded from
    /// the prompt before decoding. `None` = inherit the process default.
    pub repeat_penalty: Option<f32>,
    /// Window size for [`repeat_penalty`](Self::repeat_penalty) (`0` disables `repeat_penalty`;
    /// default `64`, matching llama.cpp). Does not window `presence_penalty` or
    /// `frequency_penalty`. `None` = inherit the process default.
    pub repeat_last_n: Option<usize>,
    /// llama.cpp `min_p` (see [`Sampler::min_p`](super::Sampler::min_p)). `None` = inherit the
    /// process default.
    pub min_p: Option<f32>,
    /// OpenAI `logit_bias`: `(token id, bias)` pairs added to the logits row before the penalties
    /// and before sampling, as llama.cpp's `logit_bias` sampler does. Empty = none.
    pub logit_bias: Vec<(u32, f32)>,
    /// OpenAI `top_logprobs`: `Some(n)` asks the decode loop for this token's log probability and
    /// up to `n` most likely alternatives. `None` = no log probabilities. A request with
    /// `logprobs: true` and no `top_logprobs` sets `Some(20)`, matching llama.cpp.
    pub logprobs: Option<usize>,
}

/// Resolved penalty parameters: per-request overrides layered over [`infr_core::config::SamplingCfg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectivePenalties {
    pub presence: f32,
    pub frequency: f32,
    pub repeat: f32,
    pub last_n: usize,
}

impl EffectivePenalties {
    /// Resolve from the process config alone (when there is no [`RequestCtx`]).
    pub fn from_cfg(cfg: &infr_core::config::SamplingCfg) -> Self {
        Self {
            presence: cfg.presence_penalty,
            frequency: cfg.frequency_penalty,
            repeat: cfg.repeat_penalty,
            last_n: cfg.repeat_last_n,
        }
    }

    /// Does `repeat_penalty` change anything? Not at `1.0`, nor with an empty window.
    pub fn repeat_active(&self) -> bool {
        self.repeat != 1.0 && self.last_n > 0
    }

    /// Whether any penalty is active.
    pub fn is_active(&self) -> bool {
        self.presence != 0.0 || self.frequency != 0.0 || self.repeat_active()
    }
}

impl Default for RequestSampling {
    /// Neutral: every field inherits the env/CLI default, with no penalty applied.
    ///
    /// Penalties split by the API that defines each: `repeat_penalty` follows llama.cpp (seeded
    /// from the prompt and windowed to `repeat_last_n`, default 64), while `presence_penalty` and
    /// `frequency_penalty` follow OpenAI (counting generated tokens only, unwindowed).
    fn default() -> Self {
        Self {
            temp: None,
            top_k: None,
            top_p: None,
            seed: None,
            presence_penalty: None,
            frequency_penalty: None,
            repeat_penalty: None,
            repeat_last_n: None,
            min_p: None,
            logit_bias: Vec::new(),
            logprobs: None,
        }
    }
}

impl RequestSampling {
    /// Layer these per-request penalty overrides over `cfg`.
    pub fn resolve_penalties(&self, cfg: &infr_core::config::SamplingCfg) -> EffectivePenalties {
        EffectivePenalties {
            presence: self.presence_penalty.unwrap_or(cfg.presence_penalty),
            frequency: self.frequency_penalty.unwrap_or(cfg.frequency_penalty),
            repeat: self.repeat_penalty.unwrap_or(cfg.repeat_penalty),
            last_n: self.repeat_last_n.unwrap_or(cfg.repeat_last_n),
        }
    }

    /// Any penalty explicitly set on this request? One half of [`patches_logits`](Self::patches_logits).
    pub fn penalties_active(&self) -> bool {
        self.presence_penalty.is_some_and(|p| p != 0.0)
            || self.frequency_penalty.is_some_and(|p| p != 0.0)
            || self.repeat_penalty_active()
    }

    /// Does `repeat_penalty` change anything? Not at `1.0`, nor with an empty window.
    fn repeat_penalty_active(&self) -> bool {
        self.repeat_penalty.is_some_and(|p| p != 1.0) && self.repeat_last_n != Some(0)
    }

    /// Does this request rewrite the logits row before sampling — a penalty or a `logit_bias`?
    /// Either one needs the row on the host, so this is what `Penalties::resolve` keys on, and
    /// through it the decode loop's GPU-sampling gates.
    pub fn patches_logits(&self) -> bool {
        self.penalties_active() || !self.logit_bias.is_empty()
    }

    /// Does this request need the logits row on the host after sampling? A logprobs request does:
    /// the GPU-sampling paths read back only the chosen id, and the reported probabilities come
    /// from the row itself.
    pub fn wants_logprobs(&self) -> bool {
        self.logprobs.is_some()
    }

    /// Refuse the fields only the dense seam decode loop applies — a `logit_bias`, a non-zero
    /// `min_p`, `logprobs`, an active penalty — on a backend whose decode never reads them, rather
    /// than generate as if they had been applied. `backend` names it in the error.
    pub fn refuse_seam_only_fields(
        &self,
        backend: &'static str,
    ) -> Result<(), UnsupportedSampling> {
        let param = if !self.logit_bias.is_empty() {
            "logit_bias"
        } else if self.min_p.is_some_and(|m| m > 0.0) {
            "min_p"
        } else if self.wants_logprobs() {
            "logprobs"
        } else if self.presence_penalty.is_some_and(|p| p != 0.0) {
            "presence_penalty"
        } else if self.frequency_penalty.is_some_and(|p| p != 0.0) {
            "frequency_penalty"
        } else if self.repeat_penalty_active() {
            "repeat_penalty"
        } else {
            return Ok(());
        };
        Err(UnsupportedSampling { param, backend })
    }
}

/// A request asked for sampling its backend cannot apply (see
/// [`RequestSampling::refuse_seam_only_fields`]). Typed so `infr serve` can answer it as the
/// request's fault, a `400` naming `param`, instead of a server error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedSampling {
    /// The request field that cannot be applied.
    pub param: &'static str,
    /// The backend that cannot apply it.
    pub backend: &'static str,
}

impl std::fmt::Display for UnsupportedSampling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} is not supported by the {} backend",
            self.param, self.backend
        )
    }
}

impl std::error::Error for UnsupportedSampling {}

/// EVERYTHING one in-flight sequence owns that is not its KV cache: its sampling config, its abort
/// latch, its turn on the GPU, and (for `infr bench`) the ids its decode feeds.
///
/// It is per sequence and not a `thread_local!`: several sequences make progress at once, and a
/// thread-local is per THREAD, so one request's temperature would apply to another's.
///
/// The scheduler hands each in-flight sequence its own `RequestCtx`, threaded into
/// `generate_dense_backend` as `ForwardJob::req` and read nowhere else. `None` (`infr run`, a
/// `bench` run that feeds no decode — a text workload, or a prefill alone — and every golden) means
/// "inherit the process default".
///
/// Shared across threads by `&`: `abort` is an atomic and `gate` is an `Arc`, so the server's
/// `on_piece` callback can latch an abort on the same `&RequestCtx` the decode loop is reading.
pub struct RequestCtx {
    pub(super) sampling: RequestSampling,
    /// Latched by [`abort`](Self::abort) from inside a streaming callback (the server's, on a stop
    /// sequence or the end of the only tool call); polled once per decoded token by the decode
    /// loop.
    abort: std::sync::atomic::AtomicBool,
    /// A latch set from OUTSIDE the generation — the server's per-request cancel, which its
    /// deadline and its client-disconnect check set. Read on every poll, so it stops a prefill
    /// that has not produced a piece yet, which no `on_piece` callback can.
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Latched by [`abort_requested`] when the process-wide shutdown is what it answered yes to
    /// ([`cut_by_shutdown`](Self::cut_by_shutdown)).
    shutdown_cut: std::sync::atomic::AtomicBool,
    /// This sequence's turn-taking baton on the GPU (`None` = sole user, e.g. `infr run`).
    gate: Option<std::sync::Arc<StepGate>>,
    /// Per-token log probabilities this request asked for, waiting for the text callback to take
    /// them. `None` when the request did not ask; then the decode loop computes nothing.
    logprobs: Option<std::sync::Mutex<Vec<infr_chat::TokenLogprob>>>,
    /// Ids the decode feeds in place of the ones it samples, set by
    /// [`with_decode_feed`](Self::with_decode_feed). `None` = the sampled ids, as every
    /// generation that is not a benchmark feeds.
    decode_feed: Option<Vec<u32>>,
    /// Whose prefix cache this request may read, set by [`with_tenant`](Self::with_tenant). `None`
    /// is the one shared cache every request used before tenants existed.
    tenant: Option<u32>,
    /// Soft session-affinity hint for slot selection (`prompt_cache_key`, `metadata.user_id`,
    /// `x-session-id`), set by [`with_session`](Self::with_session). Unlike `tenant`, this never
    /// isolates prefix reuse — it only breaks ties and preserves a session's warm slot against
    /// unrelated side requests.
    session: Option<u64>,
    /// Whether the decode emits the incomplete UTF-8 tail it still holds when it ends, set by
    /// [`with_tail_flush`](Self::with_tail_flush). `false` = it is dropped, as a streamed reply
    /// does.
    flush_tail: bool,
    /// When the first token was generated, set once.
    first_token: std::sync::OnceLock<std::time::Instant>,
    /// Set where the backend hands tokens over a block at a time.
    blocks: std::sync::atomic::AtomicBool,
    /// How much reply text each generated token completed, waiting for the text callback to take
    /// them. `None` unless [`with_reply_tokens`](Self::with_reply_tokens) asked.
    reply_tokens: Option<std::sync::Mutex<Vec<usize>>>,
    /// Test-only: [`aborted`](Self::aborted) answers true from this poll on, counting from zero.
    /// The prefill loop polls once before each chunk, so a test can cancel between two chunks.
    #[cfg(test)]
    abort_at_poll: Option<(usize, std::sync::atomic::AtomicUsize)>,
}

impl RequestCtx {
    /// A sequence with no GPU contention (a lone request, or a `-np 1` server).
    pub fn new(sampling: RequestSampling) -> Self {
        let logprobs = sampling.logprobs.map(|_| std::sync::Mutex::new(Vec::new()));
        Self {
            sampling,
            abort: std::sync::atomic::AtomicBool::new(false),
            cancel: None,
            shutdown_cut: Default::default(),
            gate: None,
            logprobs,
            decode_feed: None,
            tenant: None,
            session: None,
            flush_tail: false,
            first_token: Default::default(),
            blocks: Default::default(),
            reply_tokens: None,
            #[cfg(test)]
            abort_at_poll: None,
        }
    }

    /// A sequence sharing the GPU with the other slots of a `-np N` server: every decode step and
    /// prefill chunk takes a turn on `gate`.
    pub fn with_gate(sampling: RequestSampling, gate: std::sync::Arc<StepGate>) -> Self {
        let logprobs = sampling.logprobs.map(|_| std::sync::Mutex::new(Vec::new()));
        Self {
            sampling,
            abort: std::sync::atomic::AtomicBool::new(false),
            cancel: None,
            shutdown_cut: Default::default(),
            gate: Some(gate),
            logprobs,
            decode_feed: None,
            tenant: None,
            session: None,
            flush_tail: false,
            first_token: Default::default(),
            blocks: Default::default(),
            reply_tokens: None,
            #[cfg(test)]
            abort_at_poll: None,
        }
    }

    /// Also stop when `cancel` is set, at the same poll sites as [`abort`](Self::abort).
    pub fn with_cancel(mut self, cancel: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Confine this request's KV prefix reuse to the cache entries written under `tenant`, and
    /// file what it leaves behind under it: a slot another tenant (or none) last filled is neither
    /// continued nor used as a seed, and is cleared before this request writes into it.
    pub fn with_tenant(mut self, tenant: Option<u32>) -> Self {
        self.tenant = tenant;
        self
    }

    /// The tenant set by [`with_tenant`](Self::with_tenant).
    pub fn tenant(&self) -> Option<u32> {
        self.tenant
    }

    /// Set the soft session-affinity hint used by multi-slot selection to prefer this session's
    /// warm slot and protect it from unrelated side requests.
    pub fn with_session(mut self, session: Option<u64>) -> Self {
        self.session = session;
        self
    }

    /// The session affinity hint set by [`with_session`](Self::with_session).
    pub fn session(&self) -> Option<u64> {
        self.session
    }

    /// Have the decode emit, when it ends, the incomplete UTF-8 tail it holds back (as U+FFFD),
    /// so a reply cut off inside a character keeps those bytes. A non-streamed reply wants it, as
    /// llama.cpp's returns them; a streamed one does not, as llama.cpp's does. Off unless
    /// set, so a generation with no request, and a streamed one, emit what they always did.
    pub fn with_tail_flush(mut self, flush: bool) -> Self {
        self.flush_tail = flush;
        self
    }

    /// The flag set by [`with_tail_flush`](Self::with_tail_flush).
    pub fn flushes_tail(&self) -> bool {
        self.flush_tail
    }

    /// Abort from poll `at` on (see the field); `at = k` lets prefill chunks `0..k` run.
    #[cfg(test)]
    pub(crate) fn abort_at_poll(mut self, at: usize) -> Self {
        self.abort_at_poll = Some((at, std::sync::atomic::AtomicUsize::new(0)));
        self
    }

    pub fn sampling(&self) -> &RequestSampling {
        &self.sampling
    }

    /// Feed `ids` to the decode instead of the tokens it samples: after its `i`-th sampled token
    /// the decode feeds `ids[i]`, so no step's input depends on the model's output. This is
    /// `llama-bench`'s decode, which feeds random ids and never samples: on a routed-expert
    /// model the fed ids choose the experts, so a decode fed its own tokens measures a different
    /// load ([`crate::BenchWorkload`]). The decode still samples each step (its tokens come back,
    /// they are only not fed), ignores EOS, and runs one step per submit, since a chained decode
    /// feeds each step the id the device sampled. A decode of `n` tokens feeds `n - 1` ids (its
    /// last sampled token is never fed); a feed shorter than that is refused before the prefill.
    /// Only the dense decode loop (`generate_dense_backend`) honours a feed.
    pub(crate) fn with_decode_feed(mut self, ids: Vec<u32>) -> Self {
        self.decode_feed = Some(ids);
        self
    }

    /// The ids set by [`with_decode_feed`](Self::with_decode_feed).
    pub(crate) fn decode_feed(&self) -> Option<&[u32]> {
        self.decode_feed.as_deref()
    }

    /// Keep, for each generated token, how many bytes of reply text it completed
    /// ([`take_reply_tokens`](Self::take_reply_tokens)).
    pub fn with_reply_tokens(mut self) -> Self {
        self.reply_tokens = Some(Default::default());
        self
    }

    /// One token was generated, completing `bytes` bytes of reply text: none for a token the text
    /// leaves out, or the first part of a character. Every generation path calls this for each
    /// token it streams, before the text goes to the caller.
    pub fn token_generated(&self, bytes: usize) {
        self.first_token.get_or_init(std::time::Instant::now);
        if let Some(sink) = &self.reply_tokens {
            sink.lock()
                .expect("nothing panics while holding the sink")
                .push(bytes);
        }
    }

    /// Take the byte counts queued since the last call, one per token.
    pub fn take_reply_tokens(&self) -> Vec<usize> {
        self.reply_tokens.as_ref().map_or_default(|sink| {
            std::mem::take(&mut *sink.lock().expect("nothing panics while holding the sink"))
        })
    }

    /// When the first token was generated, or `None` before one is.
    pub fn first_token(&self) -> Option<std::time::Instant> {
        self.first_token.get().copied()
    }

    /// The backend generates tokens a block at a time, so the first one's time is its whole
    /// block's and no decode speed follows from it ([`in_blocks`](Self::in_blocks)).
    pub fn hands_over_blocks(&self) {
        self.blocks
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the tokens came a block at a time.
    pub fn in_blocks(&self) -> bool {
        self.blocks.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Queue one token's log probability for the text callback to attach to the piece it belongs
    /// to. No-op when this request did not ask for log probabilities.
    pub fn push_logprob(&self, lp: infr_chat::TokenLogprob) {
        if let Some(sink) = &self.logprobs {
            sink.lock()
                .expect("nothing panics while holding the sink")
                .push(lp);
        }
    }

    /// Take every log probability queued since the last call. Empty when none were asked for.
    pub fn take_logprobs(&self) -> Vec<infr_chat::TokenLogprob> {
        self.logprobs.as_ref().map_or_default(|sink| {
            std::mem::take(&mut *sink.lock().expect("nothing panics while holding the sink"))
        })
    }

    /// Ask the running decode loop to stop after the current token: a stop-sequence hit, or the
    /// end of the only tool call the reply may make. Called from inside the `on_piece` callback
    /// (which returns `()` and so has no other way to say "done"). `Relaxed` is enough: the
    /// decode loop polls the SAME atomic and the callback runs inline on the decode thread; there
    /// is no other data to publish.
    pub fn abort(&self) {
        self.abort.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether a poll of this generation ([`abort_requested`]) saw the process shutting down, and
    /// so told it to stop there. False for one that ended before any poll saw it, however soon
    /// after the latch was set.
    pub fn cut_by_shutdown(&self) -> bool {
        self.shutdown_cut.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Polled by the decode loop once per token and the prefill loop once per chunk (relaxed atomic
    /// loads — no allocation, no lock).
    pub fn aborted(&self) -> bool {
        #[cfg(test)]
        if let Some((at, polls)) = &self.abort_at_poll
            && polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= *at
        {
            return true;
        }
        self.abort.load(std::sync::atomic::Ordering::Relaxed)
            || self
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Take this sequence's turn on the GPU, blocking until the baton reaches it. `None` (no gate)
    /// is the uncontended path — the pass is never constructed, so a lone request pays NOTHING.
    pub(crate) fn gate_pass(&self) -> Option<GatePass<'_>> {
        self.gate.as_deref().map(StepGate::enter)
    }

    /// Is this sequence sharing the GPU? (A PREDICATE — unlike [`gate_pass`](Self::gate_pass) it
    /// does not take the baton.) Used to pick the prefill chunk size: a shared GPU wants small
    /// chunks so decodes aren't starved, a sole one wants big chunks for prefill throughput.
    pub(crate) fn shares_gpu(&self) -> bool {
        self.gate.is_some()
    }

    /// A stripped clone carrying only this request's abort/cancel state (default sampling, no
    /// penalties, logprobs, decode feed, tenant, GPU gate, or tail flush). Used where a
    /// speculative driver delegates prompt prefill or draft decode to the dense runner and must
    /// honour cancellation without leaking per-request sampling overrides into the sub-call.
    pub(crate) fn cancel_only(&self) -> Self {
        self.cancel_with_sampling(RequestSampling::default())
    }

    /// Like [`cancel_only`](Self::cancel_only), pinning greedy sampling (`temp = 0.0`) on the
    /// sub-call regardless of the model's default `EngineConfig` temperature.
    pub(crate) fn cancel_greedy(&self) -> Self {
        self.cancel_with_sampling(RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        })
    }

    /// Like [`cancel_greedy`](Self::cancel_greedy), and with the configured penalties off too, so
    /// that the sampled id is the argmax of the logits.
    pub(crate) fn cancel_argmax(&self) -> Self {
        self.cancel_with_sampling(RequestSampling {
            temp: Some(0.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            repeat_penalty: Some(1.0),
            ..Default::default()
        })
    }

    fn cancel_with_sampling(&self, sampling: RequestSampling) -> Self {
        Self {
            sampling,
            abort: std::sync::atomic::AtomicBool::new(self.aborted()),
            cancel: self.cancel.clone(),
            shutdown_cut: Default::default(),
            gate: None,
            logprobs: None,
            decode_feed: None,
            tenant: None,
            session: None,
            flush_tail: false,
            first_token: Default::default(),
            blocks: Default::default(),
            reply_tokens: None,
            #[cfg(test)]
            abort_at_poll: None,
        }
    }
}

/// The decode loop's abort poll: "should this generation stop issuing new work at the next
/// boundary?" TWO sources, ORed —
///
/// 1. the PROCESS-wide shutdown latch ([`infr_core::shutdown`]): a `SIGINT`/`SIGTERM` arrived, so
///    every generation on every backend must wind down and let the GPU device be destroyed
///    properly. ORing it in HERE is what makes every pre-existing poll site (the chained-decode
///    loop, the per-token loop, the grammar-constrained loop, the prefill chunk loop) honour
///    Ctrl-C for free, on Vulkan, Metal and CPU alike, with no new plumbing;
/// 2. this ONE sequence's abort latch ([`RequestCtx::abort`]) — `serve`'s own stop (a stop
///    sequence, or the end of the only tool call), which must stop request A without touching
///    request B.
///
/// A yes from the first is kept on `req` ([`RequestCtx::cut_by_shutdown`]): every caller stops on
/// a yes, so it is how `serve` tells a reply the shutdown cut from one that had ended.
///
/// Cost is one relaxed atomic load (plus, for `serve`, a second) per token — nothing against a
/// multi-millisecond forward.
pub fn abort_requested(req: Option<&RequestCtx>) -> bool {
    if infr_core::shutdown::shutdown_requested() {
        if let Some(req) = req {
            req.shutdown_cut
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        return true;
    }
    req.is_some_and(RequestCtx::aborted)
}
