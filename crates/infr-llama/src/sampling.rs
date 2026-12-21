//! Token sampling (greedy / temperature + top-k + top-p) and incremental UTF-8-safe
//! detokenization. Mechanically split out of `lib.rs` (no logic change).

use infr_core::math;

/// Token sampling: greedy when `temp <= 0`, else temperature + top-k + top-p (nucleus). Qwen3
/// recommends temp 0.6 / top_k 20 / top_p 0.95 — pure greedy makes thinking models degenerate
/// (fail to close `</think>`, repeat, or stop without answering).
#[derive(Clone, Copy, Debug)]
pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// llama.cpp's `min_p`: drop every token whose probability is below `min_p` times the top
    /// token's, judged on the RAW logits (llama.cpp's chain runs it before temperature). `0`
    /// disables it. Inert under greedy, which only ever draws the top token.
    pub min_p: f32,
}
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Default for Sampler {
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Sampler {
    /// The process-default sampler, read from the resolved [`infr_core::config::SamplingCfg`] — the seam paths'
    /// sampling config.
    ///
    /// Was `Sampler::from_env()` until the config migration. Its doc CONTRACT is
    /// unchanged and is what `SamplingCfg::default()` now carries: nothing set ⇒ `temp: 0.0` ⇒
    /// GREEDY, so library callers and the golden/parity tests stay deterministic; the CLI sets
    /// chat-appropriate defaults for run/serve through the config's CLI layer instead of the
    /// environment. `top_k: 20` / `top_p: 0.95` are inert under greedy and unchanged.
    pub fn from_cfg(cfg: &infr_core::config::SamplingCfg) -> Self {
        Self {
            temp: cfg.temp,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            // No `sampling.min_p` config key: off unless a request asks for it.
            min_p: 0.0,
        }
    }

    /// The sampler the decode loop actually runs: ONE sequence's EXPLICIT overrides (its
    /// [`RequestCtx`], carried by the scheduler's slot) layered over [`from_cfg`](Self::from_cfg).
    /// `req: None` (`infr run`, most of `bench`, most tests) IS `from_cfg(cfg)` — the precedence
    /// (`RequestCtx` > `Config`) is byte-for-byte what it was over `from_env()`.
    pub fn resolve(req: Option<&RequestCtx>, cfg: &infr_core::config::SamplingCfg) -> Self {
        let mut s = Self::from_cfg(cfg);
        if let Some(r) = req.map(RequestCtx::sampling) {
            if let Some(t) = r.temp {
                s.temp = t;
            }
            if let Some(k) = r.top_k {
                s.top_k = k;
            }
            if let Some(p) = r.top_p {
                s.top_p = p;
            }
            if let Some(m) = r.min_p {
                s.min_p = m;
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Per-request sampling scope (the `infr serve` seam)
// ---------------------------------------------------------------------------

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
    /// (generated tokens only, never prompt tokens).
    pub presence_penalty: f32,
    /// OpenAI `frequency_penalty` (-2..2): subtraction scaled by the token's generated count
    /// (generated tokens only, never prompt tokens).
    pub frequency_penalty: f32,
    /// llama.cpp `repeat_penalty` (1.0 = off): divides positive logits / multiplies negative ones
    /// for distinct tokens in the last [`repeat_last_n`](Self::repeat_last_n) tokens, seeded from
    /// the prompt before decoding.
    pub repeat_penalty: f32,
    /// Window size for [`repeat_penalty`](Self::repeat_penalty) (`0` disables `repeat_penalty`;
    /// default `64`, matching llama.cpp). Does not window `presence_penalty` or
    /// `frequency_penalty`.
    pub repeat_last_n: usize,
    /// llama.cpp `min_p` (see [`Sampler::min_p`]). `None` = inherit the process default (off).
    pub min_p: Option<f32>,
    /// OpenAI `logit_bias`: `(token id, bias)` pairs added to the logits row before the penalties
    /// and before sampling, as llama.cpp's `logit_bias` sampler does. Empty = none.
    pub logit_bias: Vec<(u32, f32)>,
    /// OpenAI `top_logprobs`: `Some(n)` asks the decode loop for this token's log probability and
    /// up to `n` most likely alternatives. `None` = no log probabilities. A request with
    /// `logprobs: true` and no `top_logprobs` sets `Some(20)`, matching llama.cpp.
    pub logprobs: Option<usize>,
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
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            min_p: None,
            logit_bias: Vec::new(),
            logprobs: None,
        }
    }
}

impl RequestSampling {
    /// Any penalty actually active? One half of [`patches_logits`](Self::patches_logits), which
    /// drives the decode loop's host-sampling fallback (penalties must mutate the logits row, which
    /// the GPU-resident argmax/sample paths never download).
    pub fn penalties_active(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repeat_penalty_active()
    }

    /// Does `repeat_penalty` change anything? Not at `1.0`, nor with an empty window.
    fn repeat_penalty_active(&self) -> bool {
        self.repeat_penalty != 1.0 && self.repeat_last_n > 0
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
        } else if self.presence_penalty != 0.0 {
            "presence_penalty"
        } else if self.frequency_penalty != 0.0 {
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
/// **This used to be a `thread_local!`** (a `RequestSampling` installed by an RAII `RequestScope`),
/// which was only sound because one generation owned one thread: `infr serve` serialised ALL
/// generation behind a single mutex. The moment N sequences make progress concurrently that
/// invariant dies — a thread-local is per-THREAD, not per-SEQUENCE, so every sequence would read
/// whichever config was installed last. Request A's temperature would silently apply to request B.
///
/// So the state is now EXPLICIT and per-sequence: the scheduler hands each in-flight sequence its
/// own `RequestCtx`, threaded into `generate_dense_backend` as `req: Option<&RequestCtx>` and read
/// nowhere else. `None` (`infr run`, a `bench` run that feeds no decode — a text workload, or a
/// prefill alone — and every golden) means "inherit the process default", i.e. byte-for-byte the
/// pre-existing behavior — there is no thread-local left on any
/// path a decode step can reach.
///
/// Shared across threads by `&`: `abort` is an atomic and `gate` is an `Arc`, so the server's
/// `on_piece` callback can latch a stop-sequence hit on the same `&RequestCtx` the decode loop is
/// reading.
pub struct RequestCtx {
    sampling: RequestSampling,
    /// Latched by [`abort`](Self::abort) from inside a streaming callback (the server's
    /// stop-sequence matcher); polled once per decoded token by the decode loop.
    abort: std::sync::atomic::AtomicBool,
    /// A latch set from OUTSIDE the generation — the server's per-request cancel, which its
    /// deadline and its client-disconnect check set. Read on every poll, so it stops a prefill
    /// that has not produced a piece yet, which no `on_piece` callback can.
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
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
    /// Whether the decode emits the incomplete UTF-8 tail it still holds when it ends, set by
    /// [`with_tail_flush`](Self::with_tail_flush). `false` = it is dropped, as a streamed reply
    /// does.
    flush_tail: bool,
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
            gate: None,
            logprobs,
            decode_feed: None,
            tenant: None,
            flush_tail: false,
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
            gate: Some(gate),
            logprobs,
            decode_feed: None,
            tenant: None,
            flush_tail: false,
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

    /// Queue one token's log probability for the text callback to attach to the piece it belongs
    /// to. No-op when this request did not ask for log probabilities.
    pub fn push_logprob(&self, lp: infr_chat::TokenLogprob) {
        if let Some(sink) = &self.logprobs {
            sink.lock().expect("logprob sink poisoned").push(lp);
        }
    }

    /// Take every log probability queued since the last call. Empty when none were asked for.
    pub fn take_logprobs(&self) -> Vec<infr_chat::TokenLogprob> {
        self.logprobs
            .as_ref()
            .map(|sink| std::mem::take(&mut *sink.lock().expect("logprob sink poisoned")))
            .unwrap_or_default()
    }

    /// Ask the running decode loop to stop after the current token — the stop-sequence hit. Called
    /// from inside the `on_piece` callback (which returns `()` and so has no other way to say
    /// "done"). `Relaxed` is enough: the decode loop polls the SAME atomic and the callback runs
    /// inline on the decode thread; there is no other data to publish.
    pub fn abort(&self) {
        self.abort.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Polled by the decode loop once per token and the prefill loop once per chunk (relaxed atomic
    /// loads — no allocation, no lock).
    pub fn aborted(&self) -> bool {
        #[cfg(test)]
        if let Some((at, polls)) = &self.abort_at_poll {
            if polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= *at {
                return true;
            }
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
    /// penalties, logprobs, decode feed, tenant, GPU gate, or tail flush). Used where a greedy-only
    /// speculative driver delegates prompt prefill or draft decode to the dense runner and must
    /// honour cancellation without leaking per-request sampling overrides into the sub-call.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn cancel_only(&self) -> Self {
        Self {
            sampling: RequestSampling::default(),
            abort: std::sync::atomic::AtomicBool::new(self.aborted()),
            cancel: self.cancel.clone(),
            gate: None,
            logprobs: None,
            decode_feed: None,
            tenant: None,
            flush_tail: false,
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
/// 2. this ONE sequence's abort latch ([`RequestCtx::abort`]) — the `serve` stop-sequence hit,
///    which must stop request A without touching request B.
///
/// Cost is one relaxed atomic load (plus, for `serve`, a second) per token — nothing against a
/// multi-millisecond forward.
pub(crate) fn abort_requested(req: Option<&RequestCtx>) -> bool {
    infr_core::shutdown::shutdown_requested() || req.is_some_and(RequestCtx::aborted)
}

/// Does this request need the decode loop's ordinary per-token sampling path rather than the MTP
/// draft-verify loop? A `logit_bias` or a penalty rewrites the row, and logprobs need the whole
/// row on the host; MTP's draft head does neither.
pub(crate) fn adjusts_logits(req: Option<&RequestCtx>) -> bool {
    req.is_some_and(|r| r.sampling().patches_logits() || r.sampling().wants_logprobs())
}

// ---------------------------------------------------------------------------
// The GPU baton (`infr serve --parallel N`)
// ---------------------------------------------------------------------------

/// A FAIR (FIFO) turnstile serialising GPU work across the N in-flight sequences of a `-np N`
/// server — the "one forward at a time, round-robin" rule.
///
/// It exists for two reasons, one hard and one soft:
///
/// 1. **Correctness.** `VulkanBackend` hands out its `VkCommandPool` by COPYING the handle out of
///    its mutex (`*cmd_pool.lock().unwrap()`) and then records/allocates outside the lock. Vulkan
///    requires a command pool be externally synchronised, so two threads recording concurrently is
///    UB. The baton is that external synchronisation.
/// 2. **Fairness.** A plain `Mutex` is not FIFO and can starve a waiter indefinitely. A ticket lock
///    hands the GPU to the longest-waiting sequence, so N clients round-robin at step granularity
///    and no request is head-of-line blocked behind another's whole generation.
///
/// The granularity is ONE decode step (or one chained decode chunk, or one prefill chunk) — see the
/// `gate_pass()` call sites in `seam::runner`. Uncontended cost is one mutex acquire/release per
/// step (~20ns against a multi-millisecond forward), and a `-np 1` server / `infr run` never
/// constructs a gate at all.
#[derive(Debug, Default)]
pub struct StepGate {
    inner: std::sync::Mutex<GateInner>,
    turn: std::sync::Condvar,
}

#[derive(Debug, Default)]
struct GateInner {
    /// Next ticket to hand out.
    next: u64,
    /// The ticket whose turn it is right now.
    serving: u64,
}

impl StepGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Block until this caller's ticket comes up. The returned [`GatePass`] releases the baton to
    /// the next ticket-holder on drop.
    fn enter(&self) -> GatePass<'_> {
        let mut g = self.inner.lock().expect("step gate poisoned");
        let ticket = g.next;
        g.next += 1;
        while g.serving != ticket {
            g = self.turn.wait(g).expect("step gate poisoned");
        }
        GatePass(self)
    }

    #[cfg(test)]
    pub(crate) fn is_held(&self) -> bool {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.serving < g.next
    }

    #[cfg(test)]
    pub(crate) fn tickets_issued(&self) -> u64 {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.next
    }
}

/// The baton itself — held for exactly one GPU step, released on drop (including on error/panic,
/// which is why it is an RAII guard and not a pair of calls: a sequence that errors mid-step must
/// not wedge every other sequence forever).
pub(crate) struct GatePass<'a>(&'a StepGate);

impl Drop for GatePass<'_> {
    fn drop(&mut self) {
        // Poisoning: another sequence panicked mid-step. Advance anyway — refusing to would hang
        // every remaining client on a queue that can never drain.
        let mut g = match self.0.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        g.serving += 1;
        drop(g);
        self.0.turn.notify_all();
    }
}

/// The RNG seed for this generation: the sequence's explicit `seed` wins, else `sampling.seed`
/// (`INFR_SEED`), else wall clock (see [`seed_rng`]). Per-SEQUENCE, so `seed: 42` reproduces
/// byte-identically no matter how many other requests are in flight.
///
/// The seed is mixed through [`rngr::splitmix64`] before it becomes the xorshift state: one
/// xorshift64 step leaves a small state small, so an unmixed small seed would make the first
/// [`next_uniform`] draw 0, which picks the most likely token: `seed: 42` would always open
/// greedily. Only a mixed seed of `0`, xorshift64's one forbidden state, is remapped
/// ([`rngr::XorShift64::new`]), so distinct seeds stay distinct streams; every seed entry point
/// ([`seed_rng`], DiffusionGemma's per-block reseed) takes that same route.
pub(crate) fn resolve_seed(req: Option<&RequestCtx>, cfg: &infr_core::config::SamplingCfg) -> u64 {
    match req.and_then(|r| r.sampling.seed) {
        Some(s) => rngr::XorShift64::from_mixed(s).state(),
        None => seed_rng(cfg),
    }
}

/// Repetition-penalty state for ONE generation. Allocated once per request (never per token) and
/// only when a penalty is actually non-neutral — [`resolve`](Self::resolve) returns `None`
/// otherwise, which is what keeps `infr run`/bench/tests on the untouched GPU-sampled hot path.
///
/// Cost per token is O(distinct generated tokens + repeat window), NOT O(vocab): the counts map
/// and recent window are walked to patch only the logits of tokens that have appeared.
pub(crate) struct Penalties {
    /// The request's `logit_bias`, applied before the penalties.
    bias: Vec<(u32, f32)>,
    presence: f32,
    frequency: f32,
    repeat: f32,
    last_n: usize,
    /// token id -> times generated so far (OpenAI `presence_penalty` / `frequency_penalty`).
    counts: std::collections::HashMap<u32, u32>,
    /// The last `last_n` ids in order (llama.cpp's `repeat_penalty` window, seeded from the
    /// prompt and extended with each generated token).
    recent: std::collections::VecDeque<u32>,
}

impl Penalties {
    pub(crate) fn resolve(req: Option<&RequestCtx>) -> Option<Self> {
        let r = req.map(RequestCtx::sampling)?;
        if !r.patches_logits() {
            return None;
        }
        Some(Self {
            bias: r.logit_bias.clone(),
            presence: r.presence_penalty,
            frequency: r.frequency_penalty,
            repeat: r.repeat_penalty,
            last_n: r.repeat_last_n,
            counts: std::collections::HashMap::new(),
            recent: std::collections::VecDeque::new(),
        })
    }

    /// Seed the `repeat_penalty` window with the trailing `last_n` tokens of `prompt`, matching
    /// llama.cpp's server (which feeds the prompt into the penalties sampler before decoding).
    ///
    /// Leaves `counts` untouched: `presence_penalty` and `frequency_penalty` follow the OpenAI
    /// definition and count generated tokens only.
    pub(crate) fn seed_prompt(&mut self, prompt: &[u32]) {
        if self.repeat == 1.0 || self.last_n == 0 || prompt.is_empty() {
            return;
        }
        let start = prompt.len().saturating_sub(self.last_n);
        self.recent.extend(&prompt[start..]);
        while self.recent.len() > self.last_n {
            self.recent.pop_front();
        }
    }

    /// Patch `logits` in place: the request's `logit_bias` first, then `repeat_penalty` over the
    /// prompt-seeded `repeat_last_n` window, then OpenAI `presence_penalty` and
    /// `frequency_penalty` over the tokens generated so far. Order matches llama.cpp's chain,
    /// whose `logit_bias` sampler runs ahead of `penalties`, and within the penalties repeat
    /// (multiplicative, sign-aware) then presence/frequency (additive).
    ///
    /// Every logits access is CHECKED (`get_mut`), and an id at or past `logits.len()` is skipped.
    /// The row is full-vocab on the trunk decode path, so today no id can be out of range — but the
    /// history this walks is generated ids, and the row it patches is whatever slice the caller
    /// hands over: an lm-head slice, or the MTP draft head's (possibly smaller) vocab. Indexing
    /// raw turned "the draft head has a narrower vocab than the trunk" into a mid-generation panic.
    /// Skipping is the right failure mode because a penalty is a soft PREFERENCE, not a
    /// correctness constraint: an id outside the row cannot be sampled from that row at all, so
    /// dropping its nudge changes nothing about the outcome, while panicking kills a live request.
    ///
    /// A finite logit stays finite and a `-inf` one stays `-inf`: the grammar-constrained step
    /// relies on that to tell a penalized token from a masked one.
    pub(crate) fn apply(&self, logits: &mut [f32]) {
        for &(t, b) in &self.bias {
            // Ids are validated against the vocabulary at the server, but the row may still be a
            // narrower head's (see above), so the same checked access applies.
            if let Some(l) = logits.get_mut(t as usize) {
                // Saturate like the penalties below: a bias is a preference, and under a grammar
                // an infinite logit would read as masked.
                *l = if l.is_finite() {
                    (*l + b).clamp(f32::MIN, f32::MAX)
                } else {
                    *l + b
                };
            }
        }
        if self.repeat != 1.0 && self.last_n > 0 {
            // llama.cpp's `penalties` sampler scales each DISTINCT id in the window ONCE — a token
            // repeated K times must be divided by `repeat`, not `repeat^K`. The raw `recent` deque
            // holds duplicates, so dedup it: penalize a given id the first time it is seen only.
            let mut seen = std::collections::HashSet::with_capacity(self.recent.len());
            for &t in &self.recent {
                if !seen.insert(t) {
                    continue;
                }
                let Some(l) = logits.get_mut(t as usize) else {
                    continue; // id past the end of this row — unsamplable here, so nothing to bias
                };
                let scaled = if *l > 0.0 {
                    *l / self.repeat
                } else {
                    *l * self.repeat
                };
                // `repeat` is any finite positive value, so an extreme one can overflow a finite
                // logit to ±inf. Saturate instead: under a grammar an infinite logit reads as
                // masked (or swamps the softmax), and a penalty must only reorder tokens.
                *l = if l.is_finite() {
                    scaled.clamp(f32::MIN, f32::MAX)
                } else {
                    scaled
                };
            }
        }
        if self.presence != 0.0 || self.frequency != 0.0 {
            for (&t, &n) in &self.counts {
                if let Some(l) = logits.get_mut(t as usize) {
                    let shifted = *l - (self.presence + self.frequency * n as f32);
                    // Saturate here too, for the same reason as the repeat scale above: the
                    // server bounds these two, but a library caller can pass any value.
                    *l = if l.is_finite() {
                        shifted.clamp(f32::MIN, f32::MAX)
                    } else {
                        shifted
                    };
                }
            }
        }
    }

    /// Record a token the loop just committed.
    pub(crate) fn observe(&mut self, t: u32) {
        if self.presence != 0.0 || self.frequency != 0.0 {
            *self.counts.entry(t).or_insert(0) += 1;
        }
        if self.repeat != 1.0 && self.last_n > 0 {
            self.recent.push_back(t);
            while self.recent.len() > self.last_n {
                self.recent.pop_front();
            }
        }
    }
}

/// RNG seed for a generation's sampling draws (unused under greedy). `sampling.seed`
/// (`INFR_SEED`) pins it for distribution-identity testing (chained and per-token temp sampling
/// draw the same stream given the same seed, also when the backend declines a chain or cuts it
/// short); unset falls back to a wall-clock seed.
///
/// `sampling.seed` is deliberately an `Option`: the knob has TWO defaults in the tree (this
/// wall-clock one, and `42` in the CLI/diffusion paths) and BOTH stay at their own site.
///
/// The result is mixed and remapped by [`rngr::XorShift64::from_mixed`], exactly as
/// [`resolve_seed`] does. The mix keeps a small `INFR_SEED` from opening with the greedy token
/// (see [`resolve_seed`]); the remap keeps `INFR_SEED=2` and `INFR_SEED=3` DIFFERENT streams and
/// stops the wall-clock fallback from ever handing back xorshift's forbidden zero state.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn seed_rng(cfg: &infr_core::config::SamplingCfg) -> u64 {
    rngr::XorShift64::from_mixed(cfg.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(rngr::GOLDEN_GAMMA)
    }))
    .state()
}

/// Advance the xorshift64 state and return a uniform draw in [0, 1) — the factored-out RNG step
/// shared by the host sampler and the GPU `Op::Sample` path (which uploads the draw as the
/// kernel's `u` input, keeping the two paths distribution-identical).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn next_uniform(rng: &mut u64) -> f32 {
    let x = rngr::xorshift64_step(*rng);
    *rng = x;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn argmax(v: &[f32]) -> usize {
    let mut bi = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi
}

/// How many candidates the `top_k == 0` nucleus probe selects on its first pass.
///
/// A `top_p` nucleus is the smallest DESCENDING prefix whose mass reaches `top_p`, so the right
/// size is "however deep the model's uncertainty goes at this position", not "vocab". At the
/// shipped Llama defaults (temp 0.6, top_p 0.9) on a 128256-entry vocab a measured, deliberately
/// peaked logit row needs **18** entries; pushing to top_p 0.95 needs **23**. Even pathologically
/// flat rows only run into the thousands. 1024 is ~50x the measured need, and deliberately so:
/// the two error directions cost wildly different amounts. Over-shooting K costs one `k log k`
/// sort of the surplus (measured at n = 128256: K=1024 is ~18µs/call slower than K=256, 526 vs
/// 508), while under-shooting costs a whole extra O(n) `select_nth_unstable_by` pass over the
/// vocab (~200µs). So err generous — a K that is 4x too big is an order of magnitude cheaper than
/// one widening, and the widening below is there for the rows no fixed K could have covered.
const NUCLEUS_PROBE_K: usize = 1024;

/// Widening factor when [`NUCLEUS_PROBE_K`] candidates did not reach `top_p`.
///
/// A near-uniform row can want the WHOLE vocab even at top_p 0.9, so the widening path is live
/// code, not a defensive branch — it just has to get there in few passes, because each pass
/// re-runs the O(n) selection. Doubling takes 8 passes to cross 128256 from 1024; ×8 takes 2
/// (1024 → 8192 → n, see the `n / 2` snap below). Measured at n = 128256 / top_p = 1.0, back when
/// that case still came through here: ×2 = 4.54ms per call, ×8 = 3.22ms, old heap = 5.27ms.
/// `top_p >= 1` now skips the selection entirely (see [`truncated_softmax`]).
const NUCLEUS_WIDEN: usize = 8;

/// The value reported for a probability that underflowed to 0 in binary32, which has no finite
/// logarithm: `serde_json` writes `-inf` as `null`, and a client reading `logprob` as a number
/// would choke. llama.cpp's server (`completion_token_output::logarithm`) reports the lowest
/// finite float in that case, and so does this.
const LOGPROB_FLOOR: f32 = f32::MIN;

/// Build the truncated, normalized sampling support shared by [`sample_logits`] and
/// [`truncated_dist`]: top-k select, temperature softmax, normalize, then the top-p (nucleus)
/// cutoff. Returns `(idx, probs)` — parallel, ALREADY truncated to the nucleus, with `probs`
/// normalized over the selected support (so it sums to ≤1, the nucleus mass). The pairs are
/// descending by logit, except with `top_k == 0` and `top_p >= 1`: that support is every token with
/// nonzero probability, in ascending index order, and no consumer may take `idx[0]` as the most
/// likely token.
/// The caller performs the final draw (bit-pinned) or hands the pairs out; keeping the draw OUT of
/// here is what preserves the existing sampler's exact float ops.
///
/// `temp` is clamped to a positive value (callers only reach this for `temp>0`; the clamp is a
/// div-by-zero guard). When `top_k==0` the support is the whole vocab, but instead of sorting all
/// of it only a bounded [`NUCLEUS_PROBE_K`] prefix is selected and sorted, widened on demand.
///
/// `min_p > 0` then also drops every token whose RAW logit is below the top logit plus
/// `ln(min_p)` — llama.cpp's `min_p` test (`p_i >= min_p * p_max` before temperature), in its
/// float expression. Its kept set and top-p's are both descending prefixes, so their order in the
/// chain does not matter: the support is the shorter one. The top token is always kept, as
/// llama.cpp's sorted path keeps it. `min_p <= 0` takes none of these branches, so the result is
/// bit-identical to the sampler without it.
fn truncated_softmax(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    let temp = if temp > 0.0 { temp } else { 1.0 };
    // Capped at the top logit, so a `min_p` above 1 (the server refuses one, a library caller need
    // not) still keeps the top token instead of leaving no candidates. At `min_p <= 1` the cap
    // changes nothing.
    let min_logit = |maxl: f32| (min_p > 0.0).then(|| (maxl + math::ln(min_p)).min(maxl));
    let k = if top_k == 0 { n } else { top_k.min(n) };
    if k < n {
        // Bounded top-k: partition to the top k, then sort only those k (cheap). `total_cmp`, not
        // `partial_cmp` with an `Equal` fallback: that is not a total order once a NaN is present,
        // and `select_nth_unstable_by` / `sort_unstable_by` panic on one. On NaN-free logits the
        // two agree on every pair but `-0.0` / `+0.0`, which `total_cmp` orders. A NaN logit no
        // longer panics but ranks first, so the probabilities come out NaN as before. Ties go
        // to the lower index, as in the nucleus path below: the sorts are unstable.
        let cmp = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b));
        let mut idx: Vec<usize> = (0..n).collect();
        idx.select_nth_unstable_by(k - 1, cmp); // top-k at the front (unordered)
        idx.truncate(k);
        idx.sort_unstable_by(cmp); // descending by logit
        let maxl = logits[idx[0]];
        let mut probs: Vec<f32> = idx.iter().map(|&i| (logits[i] - maxl) / temp).collect();
        math::exp_slice(&mut probs);
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
        // nucleus: smallest prefix whose cumulative prob reaches top_p
        let mut cum = 0.0;
        let mut cutoff = probs.len();
        for (j, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = j + 1;
                break;
            }
        }
        if let Some(m) = min_logit(maxl) {
            let kept = idx[..cutoff]
                .iter()
                .take_while(|&&i| logits[i] >= m)
                .count();
            cutoff = kept.max(1);
        }
        idx.truncate(cutoff);
        probs.truncate(cutoff);
        (idx, probs)
    } else {
        // top_k==0 — the DEFAULT for the whole Llama-3.x/4 family, which mirrors Meta's published
        // generation_config (temp 0.6, top_p 0.9, top_k off). `top_k == 0` fails BOTH of the
        // decode loop's GPU gates in `seam::runner` (`gpu_sample` wants `(2..=64)`, `gpu_argmax`
        // wants `temp <= 0 || top_k == 1`), so every Llama decode with default sampling lands
        // here, once per token, on the host. It is worth the care.
        //
        // The two O(n) passes below are LOAD-BEARING and stay: `maxl` for the exp shift, and `sum`
        // as the TRUE full-vocab softmax denominator. Restricting `sum` to the selected candidates
        // would renormalize over a subset and silently change every probability (and hence the
        // sampled token, and `truncated_dist`'s MTP accept ratios). Note the index-order summation
        // is also what makes this arm bit-identical to what shipped before.
        let maxl = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // Every token's `exp((l - maxl) / temp)`, once: the sum and every probability below
        // read the same values.
        let mut e: Vec<f32> = logits.iter().map(|&l| (l - maxl) / temp).collect();
        math::exp_slice(&mut e);
        let sum: f32 = e.iter().sum();
        let min_logit = min_logit(maxl);

        // `top_p >= 1` with no top-k cut (`top_k` 0, or at least `n`) keeps every token that has
        // any mass, so no order is needed and none is built: one O(n) pass in index order, where
        // the widening below would end in a sort of the whole vocab (llama.cpp's top-p returns at
        // once for `p >= 1` as well). Each kept probability is the same expression over the same
        // `maxl` and `sum` the widening loop computes, so the distribution is unchanged; only the
        // ORDER differs, and with it the token a given uniform lands on. Zero-probability tokens
        // (masked `-inf`, or underflowed) are left out, which the sorted loop gets for free by
        // putting them last: in index order one in front would take a draw of exactly 0. The
        // sorted loop can also stop a hair early, once the rounded cumulative sum reaches 1.0;
        // this pass never drops a token with mass.
        // A row whose `sum` is not finite (a NaN or `+inf` logit, or every logit `-inf`) has no
        // distribution to keep and stays on the sorted path, which handles it as before.
        if top_p >= 1.0 && sum.is_finite() {
            let mut idx = Vec::with_capacity(n);
            let mut probs = Vec::with_capacity(n);
            for (i, &l) in logits.iter().enumerate() {
                let p = e[i] / sum;
                if p > 0.0 && min_logit.is_none_or(|m| l >= m) {
                    idx.push(i);
                    probs.push(p);
                }
            }
            return (idx, probs);
        }

        // What is NOT load-bearing is materializing an order over the whole vocab. This used to
        // build a `BinaryHeap<HeapItem>` of every entry — 128256 × 16B = 2.0 MiB allocated and
        // heapified per token — and then pop ~18 of them. Now: one bounded partial selection.
        //
        // Ordering is descending by logit with ties broken by ASCENDING INDEX. `total_cmp` gives a
        // total order over floats (so `-inf` masked logits sort last, never into the nucleus), and
        // the index tiebreak makes the result fully DETERMINISTIC — the old heap popped
        // equal-keyed items in whatever order heapification happened to leave them, and
        // `select_nth_unstable_by`/`sort_unstable_by` are unstable too, so without it two tokens
        // with bit-identical logits could swap places between runs or rustc versions. Tied entries
        // carry identical probabilities, so this changes `probs`/`cum`/the cutoff not at all; it
        // only pins WHICH of two indistinguishable ids comes back.
        let cmp = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b));
        let mut order: Vec<usize> = (0..n).collect();
        let mut k = NUCLEUS_PROBE_K.min(n); // clamp: n may be smaller than the probe
        loop {
            if k < n {
                order.select_nth_unstable_by(k - 1, cmp); // top-k at the front (unordered)
            }
            #[cfg(test)]
            tests::NUCLEUS_SORTED.with(|s| s.set(s.get() + k));
            order[..k].sort_unstable_by(cmp); // descending by logit, ties by index
            let mut probs: Vec<f32> = Vec::with_capacity(k);
            let mut cum = 0.0f32;
            let mut reached = false;
            for &i in &order[..k] {
                // `order` is descending, so the first token under the min-p floor ends the
                // support exactly as reaching `top_p` does — and spares the widening pass.
                if min_logit.is_some_and(|m| logits[i] < m) && !probs.is_empty() {
                    reached = true;
                    break;
                }
                let p = e[i] / sum;
                probs.push(p);
                cum += p;
                if cum >= top_p {
                    reached = true;
                    break;
                }
            }
            if reached || k == n {
                // `reached`: `probs` already stops at the cutoff. `k == n`: the nucleus is the
                // whole vocab (a flat enough row, or a `top_p >= 1` row the early return above
                // left here because its `sum` is not finite) and `probs` holds all of it —
                // which is exactly what the heap returned when it popped itself empty. Never
                // truncate the nucleus short of `top_p`; that would drop mass the draw expects.
                let idx = order[..probs.len()].to_vec();
                return (idx, probs);
            }
            // Widen. Snapping to `n` once the next step would land past the halfway mark avoids a
            // near-full selection followed immediately by a full one.
            k = if k.saturating_mul(NUCLEUS_WIDEN) >= n / 2 {
                n
            } else {
                k * NUCLEUS_WIDEN
            };
        }
    }
}

/// Sample a token id from `logits` per `s`. Greedy if `temp<=0`/`top_k==1`; else temperature +
/// top-k + top-p (nucleus). `rng` is an xorshift64 state advanced in place.
///
/// An EMPTY `logits` returns token `0` and trips a `debug_assert!`, exactly as its sibling
/// [`sample_from_dist`] does for an empty distribution — the two are the crate's only "draw an id"
/// entry points and they must not disagree about the degenerate input. Before the guard the two
/// paths through this function failed in two DIFFERENT wrong ways on an empty slice: the sampled
/// path ran `truncated_softmax`'s `top_k==0` arm over an empty heap and then panicked on
/// `idx[idx.len() - 1]`, while the greedy path silently returned [`argmax`]'s `0`. A real vocab is
/// never empty, so the `debug_assert!` is what states that: it makes the "can't happen" LOUD in
/// tests and under `infr`'s debug builds, while release keeps the sibling's total behaviour rather
/// than aborting a live request over a slice a caller mis-sliced. The MTP speculative path calls
/// this with caller-computed per-position slices, so "the caller built the slice" is the case that
/// motivates a defined answer at all.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn sample_logits(logits: &[f32], s: Sampler, rng: &mut u64) -> u32 {
    if logits.is_empty() {
        debug_assert!(false, "sample_logits over an empty logits row");
        return 0; // empty support: nothing to draw (caller-guaranteed not to happen)
    }
    if s.temp <= 0.0 || s.top_k == 1 {
        return argmax(logits) as u32;
    }
    let (idx, probs) = truncated_softmax(logits, s.temp, s.top_k, s.top_p, s.min_p);
    // Final bit-pinned draw against the (un-renormalized) nucleus `probs`, scaled by their `total`.
    // Identical arithmetic to the pre-refactor inline draw; the `total` scaling means we never
    // renormalize `probs` a second time here (that footgun stays out of the hot path).
    let total: f32 = probs.iter().sum();
    let r = next_uniform(rng) * total;
    // A draw of exactly 0 (one uniform in 2^24) lands on the first entry with any mass. The
    // sorted supports start with the most likely token, but the index-order one (`top_k` 0,
    // `top_p` 1) starts at the lowest id with nonzero mass — which can be a token whose mass only
    // failed to underflow, such as one a `logit_bias` of -100 banned. Take the most likely token,
    // as the sorted paths do; on those `argmax` is entry 0, so their draw is unchanged.
    if r == 0.0 {
        return idx[argmax(&probs)] as u32;
    }
    let mut acc = 0.0;
    for (j, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return idx[j] as u32;
        }
    }
    idx[idx.len() - 1] as u32
}

/// Temperature + top-k + top-p (nucleus) truncated distribution over `logits`, returned as
/// `(vocab id, normalized probability)` pairs summing to 1 — the same support selection
/// [`sample_logits`] draws from, just not collapsed into a single draw. A fresh, SEPARATE
/// implementation (not a shared refactor of `sample_logits`) so the existing bit-pinned
/// greedy/temperature decode path is untouched by this addition — see `sample_logits`'s callers
/// (the GPU `Op::Sample` parity tests) for why that path's exact float ops must not move.
///
/// Used by the MTP temperature-aware speculative accept rule
/// (`crate::seam::model::spec_accept_stochastic`): the proposal (`q`, from the draft head) and
/// target (`p`, from the trunk verify) distributions are truncated with the SAME `Sampler` config,
/// so the importance ratio `p(x)/q(x)` and the residual `max(p-q,0)` are well-defined — a token
/// truncated out of a distribution simply has probability 0 in it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn truncated_dist(logits: &[f32], s: Sampler) -> Vec<(u32, f32)> {
    // Same support selection as `sample_logits`, but renormalized to sum to 1 over the nucleus (a
    // proper distribution) rather than collapsed into one draw. The nucleus renorm happens ONCE,
    // here, against the helper's `probs` — no coupled `cutoff`/`total` invariant to keep in sync.
    let (idx, probs) = truncated_softmax(logits, s.temp, s.top_k, s.top_p, s.min_p);
    let total: f32 = probs.iter().sum();
    idx.iter()
        .zip(probs.iter())
        .map(|(&i, &p)| (i as u32, p / total))
        .collect()
}

/// One token's log probability and up to `top_n` most likely alternatives: the log-softmax of the
/// whole logits row. Top-k/top-p/min-p truncate the SAMPLING support, but they are not part of
/// the model's distribution: renormalizing over the nucleus reports 0.0 for a token the model was
/// merely the most likely to emit, which is exactly the confidence signal a logprobs client
/// reads. Text is left empty for the caller that owns the tokenizer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn token_logprob(
    logits: &[f32],
    selected: u32,
    top_n: usize,
) -> infr_chat::TokenLogprob {
    // The model's OWN distribution: no temperature (it is a sampling knob, applied after the
    // distribution is fixed, and llama.cpp's `n_probs` reports without it too), and no top-k /
    // top-p / min-p truncation, which narrows the sampling support rather than the distribution.
    // `logits` reach here after `logit_bias` and the penalties were applied, so those ARE included.
    //
    // `ln p_i = l_i - max - ln(sum_j e^(l_j - max))`, taken directly rather than as the logarithm
    // of a normalized probability, so a token whose probability underflows binary32 still gets
    // its finite value. The normalizer is summed in binary64, because a binary32 running sum over
    // a whole vocabulary accumulates a rounding error per term and shifts every reported value by
    // the same amount. Its logarithm is binary32 (`math::ln`, correctly rounded): platform `ln`
    // is barred here because its last bits differ across platforms (`tests/no_platform_libm.rs`
    // in `infr-core`), and `infr_core::math` has no binary64 logarithm.
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| f64::from(math::exp(l - max))).sum();
    let norm = f64::from(max) + f64::from(math::ln(sum as f32));
    // A `-inf` logit, or a value past binary32's range, has no finite report: clamped, as below.
    let logprob_of = |l: f32| ((f64::from(l) - norm) as f32).max(LOGPROB_FLOOR);
    let logprob = logits
        .get(selected as usize)
        .map_or(LOGPROB_FLOOR, |&l| logprob_of(l));
    if top_n == 0 {
        return infr_chat::TokenLogprob::unresolved(selected, logprob, Vec::new());
    }
    let mut dist: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &l)| (id as u32, l))
        .collect();
    // Select the top n in O(n), then sort only those n. Log probabilities order as the logits do.
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if dist.len() > top_n {
        dist.select_nth_unstable_by(top_n - 1, cmp);
        dist.truncate(top_n);
    }
    dist.sort_unstable_by(cmp);
    let top = dist
        .into_iter()
        .map(|(id, l)| infr_chat::TokenLogprobAlt {
            token: id,
            text: String::new(),
            bytes: Vec::new(),
            logprob: logprob_of(l),
        })
        .collect();
    infr_chat::TokenLogprob::unresolved(selected, logprob, top)
}

/// Log probability of a token deterministically forced by a grammar constraint (probability 1,
/// log probability 0, with at most the forced token itself in `top`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn forced_token_logprob(selected: u32, top_n: usize) -> infr_chat::TokenLogprob {
    let top = if top_n == 0 {
        Vec::new()
    } else {
        vec![infr_chat::TokenLogprobAlt {
            token: selected,
            text: String::new(),
            bytes: Vec::new(),
            logprob: 0.0,
        }]
    };
    infr_chat::TokenLogprob::unresolved(selected, 0.0, top)
}

/// Draw one id from a normalized `(id, prob)` distribution (as returned by [`truncated_dist`])
/// using the shared xorshift64 uniform draw — the stochastic MTP accept rule's residual/bonus
/// sampling (`crate::seam::model::spec_accept_stochastic`).
///
/// Empty distribution ⇒ token `0` plus a `debug_assert!`, the same contract [`sample_logits`]
/// states for an empty logits row. Keep the two arms identical; they are the crate's two "draw an
/// id" entry points, and a caller that hits the degenerate case should not get a panic from one
/// and a `0` from the other depending on which one it happened to call.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn sample_from_dist(dist: &[(u32, f32)], rng: &mut u64) -> u32 {
    let Some(&(last_id, _)) = dist.last() else {
        debug_assert!(false, "sample_from_dist over an empty distribution");
        return 0; // empty distribution: nothing to draw (caller-guaranteed not to happen)
    };
    let r = next_uniform(rng);
    let mut acc = 0.0;
    for &(id, p) in dist {
        acc += p;
        if r <= acc {
            return id;
        }
    }
    last_id // float rounding: r landed a hair past the cumulative sum — take the last entry
}

#[cfg(test)]
#[path = "sampling/sampling_tests.rs"]
mod tests;
