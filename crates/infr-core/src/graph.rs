//! Backend-agnostic compute IR.
//!
//! The model layer builds a [`Graph`] — an explicit, ordered list of semantic [`Op`]s over
//! typed [`TensorId`] handles — and a [`crate::backend::Backend`] compiles + executes it
//! however it likes (Vulkan SPIR-V, CPU loops, Metal MSL). See docs/architecture.md
//! "The backend seam".
//!
//! ## Why an op-list, not a pure DAG
//!
//! The real transformer forward is imperative: it reuses scratch buffers, RoPEs in place, and
//! writes K/V into a persistent cache at a running offset. A pure SSA DAG can't express those
//! aliasing/stateful writes cleanly, so [`Graph`] is an **ordered list** of ops, each naming the
//! tensor handles it reads and the handle it writes (`dst`). Two ops may legally write the same
//! handle (in-place / scratch reuse) — order is significant, exactly like a command buffer.
//!
//! ## Composite ops
//!
//! Ops are *composite/semantic* (e.g. [`Op::Attention`], [`Op::QkNorm`]) rather than scalar
//! primitives, so a GPU backend can map each one straight to a hand-fused kernel (no perf loss)
//! while a CPU backend runs a plain loop. A future backend may either implement the composites
//! directly or add a lowering pass that decomposes them into primitives.

mod arena;
mod check;
mod op;

pub use arena::*;
pub use check::*;
pub use op::*;

use crate::tensor::{TensorDesc, TensorId};

/// How a tensor handle is provisioned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorKind {
    /// Per-step input bound at execute time via [`crate::backend::Bindings`] (e.g. the embedded hidden state,
    /// position ids, the KV cache). The backend does NOT allocate these.
    Input,
    /// Model weight bound from the loader via [`crate::backend::Bindings`]. Read-only.
    Weight,
    /// Backend-allocated scratch / activation, lives for the duration of one execute.
    Internal,
    /// An [`Internal`](TensorKind::Internal) tensor whose final value is read back by the caller
    /// (collected into `Bindings::outputs` after execute).
    Output,
}

/// Declaration of a tensor handle: its shape/dtype and how it's provisioned.
#[derive(Clone, Debug)]
pub struct TensorDecl {
    pub desc: TensorDesc,
    pub kind: TensorKind,
    /// Optional debug label (op/tensor name) for profiling + error messages.
    pub label: Option<String>,
}

/// A fact (a set of handles, a flag) memoized from a [`Graph`]'s `ops`, filled on its first query.
///
/// It must never answer for other ops than it was computed from. [`Graph::push`] resets it; a
/// clone starts empty (a clone's `ops` is commonly replaced by a slice of them, as the Vulkan
/// multi-device executors' segments are); and a query after `ops` changed length behind the
/// memo's back (it is a public field) panics instead of answering stale. An in-place edit of an op
/// that keeps the count is not caught: a graph's ops are not to be edited once it has been
/// queried; the in-tree edits (the executors' sub-graphs, the Metal policy tests) edit a fresh
/// clone or a graph not yet queried.
struct OpsMemo<T>(std::sync::OnceLock<(usize, T)>);

impl<T> Default for OpsMemo<T> {
    fn default() -> Self {
        Self(std::sync::OnceLock::new())
    }
}

impl<T> Clone for OpsMemo<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T> OpsMemo<T> {
    fn get(&self, ops: &[Op], compute: impl FnOnce() -> T) -> &T {
        let (n, set) = self.0.get_or_init(|| (ops.len(), compute()));
        assert_eq!(
            *n,
            ops.len(),
            "graph: its ops changed after a memoized query over them (edit a clone instead)"
        );
        set
    }
}

/// An ordered op-list over declared tensor handles. Node index in `tensors` == [`TensorId`].
#[derive(Clone, Default)]
pub struct Graph {
    pub tensors: Vec<TensorDecl>,
    pub ops: Vec<Op>,
    pub inputs: Vec<TensorId>,
    pub weights: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    /// Producer-set opt-out of the Vulkan record-once decode replay: `true` forces the
    /// per-execute STATIC path even for an otherwise replay-eligible single-token decode.
    ///
    /// The replay tape lowers the pos-dependent ops through a DIFFERENT kernel family (the
    /// params-driven `_dyn` kernels, with worst-case-capacity split-K chunking) than the static
    /// recording — same math, different float-accumulation order, so the two paths agree only to
    /// reassociation-level noise (~1 f16 ULP on the KV row a decode writes). Autoregressive
    /// decode tolerates that (greedy/top-k sampling is robust to sub-ULP logit noise), but
    /// DiffusionGemma's entropy-bound denoise loop is chaotic in it: the committed-prefix KV row
    /// the seam's decode loop writes (the prefill frontier token) seeds EVERY canvas row's
    /// attention, and a 128-expert top-8 MoE amplifies a ~1e-3 f16 KV delta into flipped
    /// argmax/acceptance decisions — replay-mode text visibly diverges from the static path the
    /// CPU reference/goldens validate. The seam sets this on diffusion-gemma graphs so both
    /// execution modes run the SAME (static) kernels bit-identically; everything else keeps the
    /// replay fast path. See `infr-vulkan`'s `decode_eligible`.
    pub no_decode_replay: bool,
    /// The producer built this graph for record-once decode replay, and it is correct ONLY when
    /// replayed: its positions and KV lengths are baked for the first decoded token, and the
    /// caller executes the one compiled plan for every later token, advancing only the bound
    /// positions. Run statically by a walk that reads the baked positions, each of those tokens
    /// would write its KV row at the baked position and attend the baked length, which is wrong
    /// output with no error.
    ///
    /// A backend asked to execute such a plan in a way that would not decode each position
    /// correctly (it will not replay the plan, and its static walk would read the baked
    /// positions) returns an error instead. Callers ask [`crate::backend::Backend::decode_replay_ready`] after compiling
    /// and build per-token graphs when it says no, so the error is a backstop, not a path.
    pub replay_only: bool,
    /// Set `true` ONLY for an MTP-verify batched forward — the trunk's speculative VERIFY pass
    /// (`crates/infr-llama/src/mtp/spec/trunk.rs`'s `run_verify`/`run_verify_full`, driven through
    /// `generate_dense_backend`'s `verify` branch), or a batched forward of rows that plain
    /// generation decodes one at a time (`infr_llama`'s `ForwardJob::decoded_rows`, the MTP loop's
    /// re-prime). `false` (the `Graph::default()`/`Graph::new()` value) for every other graph this
    /// seam builds: the per-token decode loop, the chunked ordinary batched-prefill path, and the
    /// DiffusionGemma canvas denoise.
    ///
    /// Why this exists: MTP verify's greedy output must bit-match plain (non-speculative) decode
    /// at the same position — that's `mtp_spec_matches_target_only_greedy`'s whole contract, and
    /// the historical Q5_K bug (README footnote 2) was exactly this bit-identity breaking. Ordinary
    /// prefill has no such partner dispatch to agree with: it's one path through the model, free to
    /// take whichever kernel measures fastest. Before this flag, both were just "m>=3 batched
    /// forward" to the kernel-selection code, so a dtype's int8 `mrow` tier could only be unlocked
    /// for prefill by ALSO unlocking it for MTP verify — which is what broke token-identity. See
    /// `infr_vulkan::adapter`'s `mrow_int8_dtype_ok` for the consumer.
    pub mtp_verify: bool,
    /// Memoized [`Self::in_place_inputs`] — a graph invariant (which KV-cache `Input`s the ops
    /// mutate in place), computed lazily on first query and reused. `execute` calls it PER TOKEN;
    /// without this it re-scanned every op and re-allocated a `HashSet` each call. Interior-mutable
    /// (`OnceLock`) so it fills through a shared `&Graph` (the plan holds the graph immutably).
    /// Not part of the graph's identity: see [`OpsMemo`] for when it is refilled.
    in_place_cache: OpsMemo<std::collections::HashSet<TensorId>>,
    /// Memoized [`Self::touched`], on the same terms as `in_place_cache`.
    touched_cache: OpsMemo<std::collections::HashSet<TensorId>>,
    /// Memoized [`Self::written`], on the same terms as `in_place_cache`.
    written_cache: OpsMemo<std::collections::HashSet<TensorId>>,
    /// Memoized [`Self::has_routed_experts`], on the same terms as `in_place_cache`.
    routed_cache: OpsMemo<bool>,
    /// How the weights this graph reads will be read next: a residency hint for a backend that
    /// keeps weights in a cache smaller than the model (the CPU's host arena). A backend without
    /// such a cache ignores it, and so may one that has its own schedule; it never changes what a
    /// graph computes. [`WeightReuse::Sweep`] (the default) is every graph but a layer-major
    /// prefill's.
    pub weight_reuse: WeightReuse,
    /// This graph is a part of a larger forward that runs routed experts in some other part: a
    /// multi-GPU stage cut from the model's graph, or a layer span. Whoever cuts or builds the
    /// part sets it, so [`Self::has_routed_experts`] answers for the forward and a backend's
    /// per-model choices (the Vulkan tuning parameter `mmv_mw.moe_float`) do not differ between
    /// the parts of one model. A whole graph leaves it `false`: its own ops answer.
    pub part_of_routed: bool,
}

/// [`Graph::weight_reuse`]: what the producer knows about the next reads of a graph's weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightReuse {
    /// No promise: a forward pass, which reads every weight once and comes back to each only
    /// after reading all the others. The cache keeps its own policies.
    #[default]
    Sweep,
    /// The graphs right after this one read the same weights again (a layer-major prefill runs
    /// one layer for every chunk of the prompt in turn), so whatever this graph brings in should
    /// stay: place it at the hot end of the recency order.
    Again,
    /// As [`Self::Again`] while it runs, and this is the LAST graph to read these weights for a
    /// long while (the last chunk of a layer in a layer-major prefill): once it has run, move
    /// them to the cold end, so that the next reads evict them before anything still live.
    Done,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// The `Input` tensors written IN PLACE by the graph's ops (the KV cache: `WriteKv`'s `cache` and
    /// `Attention`'s `k_cache`/`v_cache`). This is pure graph semantics, so it lives here rather than
    /// being rediscovered per backend: an eager-load backend (like the CPU interpreter) skips loading
    /// these into its working store + skips writing them back (they're mutated directly), avoiding
    /// O(max_ctx) copies per step.
    ///
    /// The set is a graph INVARIANT (the ops never change after compile), so it is computed once and
    /// MEMOIZED — `execute` queries it per token and must not re-scan every op / re-alloc a
    /// `HashSet` each call. Returns a borrow of the cached set.
    pub fn in_place_inputs(&self) -> &std::collections::HashSet<TensorId> {
        self.in_place_cache.get(&self.ops, || {
            let mut set = std::collections::HashSet::new();
            for op in &self.ops {
                match op {
                    Op::WriteKv { cache, .. } => {
                        set.insert(*cache);
                    }
                    Op::Attention {
                        k_cache,
                        v_cache,
                        comp,
                        ..
                    } => {
                        set.insert(*k_cache);
                        set.insert(*v_cache);
                        // The compressed cache is a persistent buffer read the same way.
                        if let Some(c) = comp {
                            set.insert(c.cache);
                        }
                    }
                    // Both DeepSeek ops read a one-row-per-token cache the same way: straight out
                    // of its BOUND buffer at the op's own dtype, never through the interpreter's
                    // f32 working store. `Skip` is what keeps the store from mirroring (and, for
                    // an f32-declared cache, writing back) a buffer no op here ever wrote.
                    Op::Mla { k_cache, .. }
                    | Op::LightningIndexer { k_cache, .. }
                    | Op::LightningIndexerCand { k_cache, .. }
                    | Op::MsaIndexer { k_cache, .. }
                    | Op::IndexPool { k_cache, .. } => {
                        set.insert(*k_cache);
                    }
                    Op::MsaAttention {
                        k_cache, v_cache, ..
                    } => {
                        set.insert(*k_cache);
                        set.insert(*v_cache);
                    }
                    _ => {}
                }
            }
            set
        })
    }

    /// Every handle some op of this graph reads or writes ([`Op::io`]). A declared handle outside
    /// it is dead in this graph: a layer-span graph declares every layer's caches but runs the
    /// ops of its own layers only. Memoized like [`Self::in_place_inputs`].
    pub fn touched(&self) -> &std::collections::HashSet<TensorId> {
        self.touched_cache.get(&self.ops, || {
            let mut set = std::collections::HashSet::new();
            for op in &self.ops {
                let (reads, writes) = op.io();
                set.extend(reads);
                set.extend(writes);
            }
            set
        })
    }

    /// Every handle some op of this graph writes ([`Op::io`]). Memoized like
    /// [`Self::in_place_inputs`].
    pub fn written(&self) -> &std::collections::HashSet<TensorId> {
        self.written_cache.get(&self.ops, || {
            self.ops.iter().flat_map(|op| op.io().1).collect()
        })
    }

    /// Whether the forward this graph belongs to runs routed experts: some op of it is an
    /// [`Op::MoeFfn`], or it is a part of a forward that has one ([`Self::part_of_routed`]). The
    /// scan is memoized like [`Self::in_place_inputs`]: a backend asks it while lowering each op,
    /// per token on a path that records every step.
    pub fn has_routed_experts(&self) -> bool {
        self.part_of_routed
            || *self.routed_cache.get(&self.ops, || {
                self.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. }))
            })
    }

    fn decl(&mut self, desc: TensorDesc, kind: TensorKind) -> TensorId {
        let id = TensorId(self.tensors.len() as u32);
        self.tensors.push(TensorDecl {
            desc,
            kind,
            label: None,
        });
        id
    }

    /// Declare a per-step input (bound at execute time).
    pub fn input(&mut self, desc: TensorDesc) -> TensorId {
        let id = self.decl(desc, TensorKind::Input);
        self.inputs.push(id);
        id
    }

    /// Declare a model weight (bound from the loader).
    pub fn weight(&mut self, desc: TensorDesc) -> TensorId {
        let id = self.decl(desc, TensorKind::Weight);
        self.weights.push(id);
        id
    }

    /// Declare backend-allocated scratch.
    pub fn internal(&mut self, desc: TensorDesc) -> TensorId {
        self.decl(desc, TensorKind::Internal)
    }

    /// Declare a read-back output.
    pub fn output(&mut self, desc: TensorDesc) -> TensorId {
        let id = self.decl(desc, TensorKind::Output);
        self.outputs.push(id);
        id
    }

    /// Attach a debug label to a tensor handle.
    pub fn label(&mut self, id: TensorId, label: impl Into<String>) -> TensorId {
        self.tensors[id.0 as usize].label = Some(label.into());
        id
    }

    /// Append an op to the list.
    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
        self.in_place_cache = OpsMemo::default();
        self.touched_cache = OpsMemo::default();
        self.written_cache = OpsMemo::default();
        self.routed_cache = OpsMemo::default();
    }

    pub fn desc(&self, id: TensorId) -> &TensorDesc {
        &self.tensors[id.0 as usize].desc
    }

    pub fn kind(&self, id: TensorId) -> TensorKind {
        self.tensors[id.0 as usize].kind
    }
}

#[cfg(test)]
#[path = "graph/graph_tests.rs"]
mod tests;
