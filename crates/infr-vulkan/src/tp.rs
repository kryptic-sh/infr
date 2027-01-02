//! Tensor parallelism (dense) — Megatron-style intra-op weight sharding across several physical
//! Vulkan devices, so a single autoregressive stream's weight-GEMV (decode's ~77% bottleneck) is
//! SPLIT across the devices instead of replicated. A DIFFERENT decomposition from the layer-split
//! [`crate::PipelineBackend`] (which places whole layers on whole devices and hands the residual
//! across once per boundary): TP shards EACH layer's weight matrices and reduces per layer.
//!
//! # Sharding scheme (comms-minimal — ONE all-reduce per attention + ONE per FFN, per layer)
//!
//! * **Attention** — the q/k/v projections are **column-parallel**: device `r` owns a contiguous
//!   slice of the attention HEADS (rows `[r·qrow/W, (r+1)·qrow/W)` of `attn_q.weight`, and the
//!   matching kv-head slice of `attn_k`/`attn_v`), so it computes its own heads' Q/K/V, its own
//!   RoPE/attention, and holds its own heads' KV (KV is sharded by head — no replication). The
//!   output projection `attn_output.weight` is **row-parallel** (device `r` owns input-columns
//!   `[r·qrow/W, …)`), so each device produces a PARTIAL `[tokens, n_embd]` sum → **all-reduce** →
//!   the full attention output, identical on every device.
//! * **FFN** — gate/up are **column-parallel** (each device owns a slice of the intermediate dim),
//!   down is **row-parallel** (partial `[tokens, n_embd]`) → **all-reduce**.
//! * **Everything else** (embeddings, norms, residual add, rope tables, the LM head) is REPLICATED
//!   and bit-identical on every device: the residual stream is the same on all devices after each
//!   all-reduce, so replicated ops need no communication.
//!
//! # How it stays invisible above the [`Backend`] seam
//!
//! Exactly like [`crate::PipelineBackend`], the model runner (`generate_dense_backend`) drives this
//! as ONE backend. The runner builds the ordinary single-device graph (global dims); at
//! [`TensorParallelBackend::execute`] the full graph is LOWERED once (cached in the plan) into a
//! per-rank sharded graph (sharded op dims + resized scratch decls) and split into SEGMENTS at each
//! row-parallel projection. Each segment runs on every rank; between segments the boundary partial
//! is all-reduced. The lowering derives each op's shard treatment from the DEVICE ROLE of its bound
//! weight (column/row/replicated — attached by the TP binder) forward-propagated through the
//! activation tensors, so no op-label heuristics are needed.
//!
//! # The all-reduce (the optimization-critical piece)
//!
//! Data crosses devices via the host-LESS P2P dma-buf transport ([`crate::VulkanBackend::p2p_export`]
//! / [`p2p_import`](crate::VulkanBackend::p2p_import)) when the pair can share memory, else through
//! host RAM (a device without the external-memory extensions, or a pair on different drivers,
//! whose import is refused). Cross-device ordering is by `VK_KHR_external_semaphore_fd` when the
//! device pair supports it (device B's read waits on device A's GPU-side signal with NO host
//! round-trip — see [`crate::tp_allreduce`]); a device pair that can't import an external
//! semaphore falls back to the host-fence (`queue_wait_idle`) path, which is reported as the
//! per-layer host-stall perf gap. Two sync points per layer (one after attn-O, one after
//! FFN-down); the reduction is a fixed device-order sum so it is deterministic run-to-run.
//!
//! # Scope (v1, correctness-first)
//!
//! Dense attention models only (Qwen3/Llama/Gemma-dense); MoE / qwen35 DeltaNet / gemma-E2B /
//! diffusion-gemma are rejected up front (they need per-op sharding beyond this slice). Fused QKV
//! and fused gate+up weights are inherited conservatively from the ranks via
//! [`infr_core::backend::Backend::capabilities`] (`combined_gu`), with each component matrix
//! column-sharded independently by the TP binder and lowered through `CopyStrided` /
//! `GatedActFused` / offset `Linear`, while the GPU-resident decode fast paths (decode replay,
//! embed-gather, GPU sampling, argmax) stay ON (except `gpu_penalties`, whose tail segment has no
//! RoPE/attention for `penalties_dyn` + `hist_log`). Generalizes to any world size `W` that
//! divides `n_head`, `n_kv` and `n_ff`; the all-reduce data path is `W`-general, only its
//! ring/tree schedule optimization is deferred (v1 does an all-to-all-ish exchange).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
use infr_core::error::Result;
use infr_core::graph::{Graph, Op, TensorKind};
use infr_core::tensor::{DType, TensorDesc, TensorId};

use crate::tp_allreduce::{AllReduce, AllReduceCache};
use crate::{VulkanBackend, be};

mod buffer;
mod lower;

use buffer::*;
pub use buffer::{TpBuffer, TpRole};
use lower::*;

/// One contiguous run of ops that runs on every rank, plus the boundary tensor to all-reduce after
/// it when the segment ends in a row-parallel projection.
struct Segment {
    /// One compiled plan per rank for this segment's subgraph (identical structure, run per device).
    plans: Vec<Box<dyn Plan>>,
    /// Tensors this segment's ops read/write that must be bound (weights, KV, IO, boundary sub).
    needed: Vec<TensorId>,
    /// The boundary tensor produced at the end of this segment to all-reduce across ranks
    /// (including on the last segment when the graph ends in a row-parallel `Op::Linear`), or
    /// `None` when the segment has no trailing row-parallel cut.
    reduce: Option<TensorId>,
    /// Whether this segment contains any position-dependent op (so a `replay_only` decode plan
    /// requires every rank's sub-plan here to be `decode_replay_ready`).
    pos_dep: bool,
}

/// The lowered + partitioned form of a graph, built once per plan on first execute.
struct Prepared {
    /// The lowered per-rank graph (dims sharded, scratch decls resized, boundary tensors promoted to
    /// Input). Structurally identical across ranks; only bound weight/KV bytes differ per rank.
    lowered: Graph,
    segments: Vec<Segment>,
    /// Boundary tensors promoted to bound Inputs: `tid -> per-rank persistent buffer`.
    boundary: HashMap<TensorId, Vec<Box<dyn Buffer>>>,
    /// The cross-device all-reduce transport, set up over the (single) boundary tensor size;
    /// `None` when the graph has no row-parallel projection, hence no boundary. Shared from the
    /// backend's [`AllReduceCache`] so per-token plans never re-allocate or re-probe P2P.
    allreduce: Option<Arc<AllReduce>>,
}

/// A [`TensorParallelBackend`] plan: the full graph + its lazily-built lowering.
pub struct TpPlan {
    graph: Graph,
    prepared: Mutex<Option<Prepared>>,
}

impl Plan for TpPlan {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Multi-device tensor-parallel (dense) backend. Owns `W` real Vulkan devices (ranks) and presents
/// one [`Backend`] to the runner; each layer's weight matmuls are sharded across the ranks with a
/// P2P all-reduce per attention + per FFN.
pub struct TensorParallelBackend {
    ranks: Vec<VulkanBackend>,
    /// Cached per-(bytes, dtype) all-reduce transports + latched P2P availability.
    allreduce_cache: AllReduceCache,
}

impl TensorParallelBackend {
    /// Build a `W`-way tensor-parallel backend over `ranks`. `n_head`/`n_kv`/`n_ff` are the model's
    /// (global) attention-head, kv-head and FFN-intermediate counts — each MUST be divisible by
    /// `W = ranks.len()` for a clean per-head / per-intermediate split.
    pub fn new(
        ranks: Vec<VulkanBackend>,
        n_head: usize,
        n_kv: usize,
        n_ff: usize,
        use_p2p: bool,
    ) -> Result<Self> {
        if ranks.is_empty() {
            return Err(be("tp: needs at least one device"));
        }
        let w = ranks.len();
        for (name, v) in [("n_head", n_head), ("n_kv", n_kv), ("n_ff", n_ff)] {
            if !v.is_multiple_of(w) {
                return Err(be(format!(
                    "tp: {name}={v} is not divisible by the {w}-way tensor-parallel world — TP needs \
                     n_head, n_kv and n_ff all divisible by the device count"
                )));
            }
        }
        let wire_dtype = ranks[0].cfg().multi.allreduce_dtype;
        Ok(Self {
            ranks,
            allreduce_cache: AllReduceCache::new(use_p2p, wire_dtype),
        })
    }

    pub fn world(&self) -> usize {
        self.ranks.len()
    }

    /// The real backend for rank `r` — the binder allocs/uploads each per-rank weight slice through it.
    pub fn rank(&self, r: usize) -> &VulkanBackend {
        &self.ranks[r]
    }

    /// Per-rank device names, for the placement report and the per-rank-shard confirmation.
    pub fn device_names(&self) -> Vec<String> {
        self.ranks
            .iter()
            .map(|b| b.capabilities().name.clone())
            .collect()
    }

    /// Replicate: run `f` on every rank, collecting one buffer per rank into a [`TpBuffer`] replica.
    fn replicate<F>(&self, f: F) -> Result<Box<dyn Buffer>>
    where
        F: Fn(&VulkanBackend) -> Result<Box<dyn Buffer>>,
    {
        let mut bufs = Vec::with_capacity(self.ranks.len());
        for b in &self.ranks {
            bufs.push(f(b)?);
        }
        Ok(TpBuffer::replica(bufs))
    }

    /// The device role attached to a bound weight, or [`TpRole::Replicated`] for anything that isn't
    /// a per-rank-sliced weight (a replica, a KV shard, an IO tensor).
    fn weight_role(buf: &dyn Buffer) -> TpRole {
        match as_tp(buf) {
            Ok(tp) => match tp.kind {
                TpKind::Weight(role) => role,
                _ => TpRole::Replicated,
            },
            Err(_) => TpRole::Replicated,
        }
    }

    /// Turn a LOGICAL KV byte count (what a caller above the seam names — see
    /// [`Buffer::len_bytes`]) into the per-rank byte count. THE one place the world divides a byte
    /// count: `alloc`, `alloc_uninit` and `copy_buffer` all route through it, so the size a KV
    /// buffer is allocated at and the length later copied into it cannot disagree by construction.
    /// (They did: the two alloc arms each carried their own inline copy of this check while
    /// `copy_buffer` forwarded `bytes` to every rank unsharded, a `W`-fold overrun per rank.)
    ///
    /// KV is sharded by head: each rank stores 1/W of every row (its heads' K/V), which is exactly
    /// `bytes/W` of a `[ctx, kvrow]` cache since `kvrow` is divisible by W. Non-divisible is an
    /// ERROR, never a truncation — the case that reaches it is a quantized KV whose per-row padding
    /// is not aligned to the head split, where `bytes/W != kv_fmt_bytes(fmt, elems/W)` and no
    /// division is right.
    ///
    /// The arithmetic lives in the free [`shard_kv_bytes`] so it is testable without `W` physical
    /// devices (a `TensorParallelBackend` cannot be built without them, and TP needs >= 2 GPUs, so
    /// none of this runs in CI otherwise).
    fn shard_bytes(&self, bytes: usize) -> Result<usize> {
        shard_kv_bytes(bytes, self.world())
    }

    /// Whether a bound tensor is a per-rank KV shard (its activation state starts SHARDED).
    fn is_kv(buf: &dyn Buffer) -> bool {
        matches!(as_tp(buf).map(|t| t.kind), Ok(TpKind::Kv))
    }

    /// Lower `full` (the runner's global-dim graph) into the per-rank sharded graph + segment
    /// partition + boundary/all-reduce transport. Called once per plan (needs the bindings — hence
    /// each weight's device role — which are known only at execute).
    fn prepare(&self, full: &Graph, bindings: &Bindings) -> Result<Prepared> {
        let w = self.world();
        let LoweredTp {
            lowered,
            segments: seg_specs,
            promoted_boundary,
            reduce_spec,
        } = lower_tp_graph(
            full,
            w,
            |tid| match bindings.get(tid) {
                Some(b) => Self::weight_role(b),
                None => TpRole::Replicated,
            },
            |tid| bindings.get(tid).is_some_and(Self::is_kv),
        )?;

        // ── compile each segment per rank ────────────────────────────────────────────────────
        let mut segments = Vec::with_capacity(seg_specs.len());
        let mut lo = 0usize;
        for (hi, reduce) in seg_specs {
            let sub = crate::multi::segment(&lowered, lo..hi);
            let pos_dep = sub.ops.iter().any(crate::multi::op_is_position_dependent);
            let mut plans = Vec::with_capacity(w);
            for rank in &self.ranks {
                plans.push(rank.compile(&sub)?);
            }
            // Tensors this segment must have bound.
            let mut needed: HashSet<TensorId> = HashSet::new();
            for op in &sub.ops {
                let (rd, wr) = op.io();
                needed.extend(rd);
                needed.extend(wr);
            }
            segments.push(Segment {
                plans,
                needed: needed.into_iter().collect(),
                reduce,
                pos_dep,
            });
            lo = hi;
        }

        // ── boundary persistent buffers (one per rank) + the all-reduce transport ──────────────
        let mut boundary_bufs: HashMap<TensorId, Vec<Box<dyn Buffer>>> = HashMap::new();
        for tid in promoted_boundary {
            let desc = lowered.desc(tid);
            let bytes = desc.numel() * crate::tp_allreduce::dtype_bytes(desc.dtype);
            let mut bufs = Vec::with_capacity(w);
            for rank in &self.ranks {
                bufs.push(rank.alloc(bytes, BufferUsage::Activations)?);
            }
            boundary_bufs.insert(tid, bufs);
        }
        // A graph with no row-parallel projection (every op replicated) has nothing to reduce.
        let allreduce = match reduce_spec {
            None => None,
            Some((reduce_bytes, reduce_dtype)) => Some(self.allreduce_cache.get_or_init(
                &self.ranks,
                reduce_bytes,
                reduce_dtype,
            )?),
        };

        Ok(Prepared {
            lowered,
            segments,
            boundary: boundary_bufs,
            allreduce,
        })
    }
}

impl Backend for TensorParallelBackend {
    fn name(&self) -> &str {
        "vulkan-tensor-parallel"
    }

    fn eb_sample_stats(&self) -> bool {
        self.ranks.iter().all(|b| b.eb_sample_stats())
    }

    fn sc_softmax_linear(&self, rows: usize, vocab: usize, ne: usize) -> bool {
        self.ranks
            .iter()
            .all(|b| b.sc_softmax_linear(rows, vocab, ne))
    }

    fn capabilities(&self) -> Capabilities {
        // The ranks' most conservative caps (see `crate::multi::conservative_capabilities`) with
        // the GPU-resident decode fast paths (decode_replay, embed_gather, gpu_sample,
        // gpu_sample_full_vocab, argmax_rows, argmax_prob, combined_gu) LEFT ON. `gpu_penalties`
        // stays OFF because the LM-head tail segment sits after the last FFN cut with no
        // RoPE/Attention to drive `penalties_dyn` + `hist_log` under decode replay.
        let mut c = crate::multi::conservative_capabilities(&self.ranks);
        c.gpu_penalties = false;
        c.gated_rmsnorm = false;
        // The lowering rewrites the graph per rank and gathers the sharded results, so a caller
        // cannot count on its own `Input` buffer holding what the ops wrote.
        c.graph_input_inplace = false;
        c
    }

    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }

    /// One rank with `moe.int8_experts` off keeps the small-batch expert path, whose chunk caps
    /// the world's (the same conservative rule as the merged `i8_dot`).
    fn moe_experts_int8(&self) -> Option<bool> {
        Some(
            self.ranks
                .iter()
                .all(|b| b.moe_experts_int8().unwrap_or(true)),
        )
    }

    /// One rank that does not serve the layer from its batched fp32 K-quant expert GEMM keeps the
    /// small-batch expert path, whose chunk caps the world's (the same conservative rule as the
    /// merged `i8_dot`).
    fn moe_experts_kq_fma(&self, gemm: &infr_core::backend::MoeExpertGemm) -> Option<bool> {
        Some(
            self.ranks
                .iter()
                .all(|b| b.moe_experts_kq_fma(gemm).unwrap_or(false)),
        )
    }

    fn mla_native_q8_weights(
        &self,
        n_head: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        v_head_dim: u32,
    ) -> bool {
        self.ranks
            .iter()
            .all(|b| b.mla_native_q8_weights(n_head, kv_lora_rank, qk_nope_dim, v_head_dim))
    }

    fn alloc(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        match usage {
            BufferUsage::KvCache => {
                // `bytes` is the LOGICAL (full-width) cache size; shard_bytes takes it to this
                // rank's heads' slice. The resulting TpBuffer reports the logical size again from
                // len_bytes(), so a caller that re-allocs from it does NOT shard a second time.
                let w = self.world();
                let per = self.shard_bytes(bytes)?;
                let mut bufs = Vec::with_capacity(w);
                for rank in &self.ranks {
                    bufs.push(rank.alloc(per, usage)?);
                }
                Ok(Box::new(TpBuffer {
                    kind: TpKind::Kv,
                    bufs,
                }))
            }
            // Weights bypass alloc via the binder; everything else (Staging hidden/positions,
            // Activations, Readback logits) is replicated identically to every rank.
            _ => self.replicate(|b| b.alloc(bytes, usage)),
        }
    }

    fn alloc_uninit(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        match usage {
            BufferUsage::KvCache => {
                let w = self.world();
                let per = self.shard_bytes(bytes)?;
                let mut bufs = Vec::with_capacity(w);
                for rank in &self.ranks {
                    bufs.push(rank.alloc_uninit(per, usage)?);
                }
                Ok(Box::new(TpBuffer {
                    kind: TpKind::Kv,
                    bufs,
                }))
            }
            _ => self.replicate(|b| b.alloc_uninit(bytes, usage)),
        }
    }

    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let tp = as_tp(dst)?;
        match tp.kind {
            // Replica / IO: the same bytes to every rank.
            TpKind::Replica => {
                for (b, buf) in self.ranks.iter().zip(&tp.bufs) {
                    b.upload(buf.as_ref(), src)?;
                }
                Ok(())
            }
            // A KV / weight shard is filled by the binder or the kernels, never host-uploaded whole.
            _ => Err(be("tp: host upload of a sharded buffer is not supported")),
        }
    }

    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        let tp = as_tp(src)?;
        // Replicated buffers (logits) are identical on every rank — read rank 0.
        self.ranks[0].download(tp.on(0)?, dst)
    }

    /// `bytes` is a LOGICAL length (see [`Buffer::len_bytes`]) — the caller names the full-width
    /// tensor, whether it read the count off a buffer (`SeamKv::mtp_snapshot_delta`) or computed it
    /// from the model config (`SeamKv::seed_from`, `p * n_kv * head_dim` — full, unsharded
    /// geometry). Only the config-derived case forces the issue: there is no buffer to ask, so the
    /// sharding MUST happen here. It did not, and every rank was handed a full-width length for a
    /// `full/W`-sized buffer — a `W`-fold overrun, today an error from `check_extent` rather than
    /// silent corruption of whatever VRAM followed the cache.
    fn copy_buffer(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) -> Result<()> {
        let (s, d) = (as_tp(src)?, as_tp(dst)?);
        if s.bufs.len() != d.bufs.len() {
            return Err(be("tp: copy_buffer between mismatched TpBuffers"));
        }
        // A replica→shard (or shard→replica) copy would need a scatter/gather, not a per-rank
        // memcpy, and the two sides' per-rank lengths differ — reject instead of copying the wrong
        // number of bytes onto each rank.
        if s.kind != d.kind {
            return Err(be(format!(
                "tp: copy_buffer between TpBuffers of different kinds ({:?} → {:?}) — a copy \
                 across shard layouts is not a per-rank copy",
                s.kind, d.kind
            )));
        }
        let per_rank = match s.kind {
            // Every rank holds the whole tensor: the logical length IS each rank's length.
            TpKind::Replica => bytes,
            // Each rank holds its heads' 1/W slice, so each rank copies 1/W of the logical length.
            TpKind::Kv => self.shard_bytes(bytes)?,
            // No caller copies a weight today, and the divisor is ROLE-dependent (a column-parallel
            // weight splits its output rows, a row-parallel one its input columns — a prefix copy
            // of `bytes` logical bytes is a different per-rank range in each case, and for a
            // row-parallel weight is not even contiguous per rank). Refusing beats guessing.
            TpKind::Weight(role) => {
                return Err(be(format!(
                    "tp: copy_buffer of a {role:?}-parallel weight shard is not supported — the \
                     per-rank byte range of a logical prefix depends on the weight's device role, \
                     so there is no single correct divisor; weights are filled by the binder"
                )));
            }
        };
        // Same-layout copy on every rank (KV fork/seed within a rank, replica→replica).
        for (i, b) in self.ranks.iter().enumerate() {
            b.copy_buffer(s.on(i)?, d.on(i)?, per_rank)?;
        }
        Ok(())
    }

    /// Each rank seeds its own buffer through its own [`VulkanBackend::copy_kv_prefix`], so the
    /// planar Q8_0 layout is handled where it lives. A KV shard holds its heads' `1/W` of every
    /// row, so its prefix and its capacity are both `1/W` of the logical ones.
    fn copy_kv_prefix(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dtype: DType,
        elems: usize,
        cap: usize,
    ) -> Result<()> {
        let (s, d) = (as_tp(src)?, as_tp(dst)?);
        if s.bufs.len() != d.bufs.len() || s.kind != d.kind {
            return Err(be(format!(
                "tp: copy_kv_prefix between mismatched TpBuffers ({:?} → {:?})",
                s.kind, d.kind
            )));
        }
        let (elems, cap) = match s.kind {
            TpKind::Replica => (elems, cap),
            TpKind::Kv => {
                let w = self.world();
                if !elems.is_multiple_of(w) || !cap.is_multiple_of(w) {
                    return Err(be(format!(
                        "tp: KV prefix of {elems} of {cap} elements not divisible by world {w}"
                    )));
                }
                (elems / w, cap / w)
            }
            TpKind::Weight(role) => {
                return Err(be(format!(
                    "tp: copy_kv_prefix of a {role:?}-parallel weight shard — weights are not KV"
                )));
            }
        };
        for (i, b) in self.ranks.iter().enumerate() {
            b.copy_kv_prefix(s.on(i)?, d.on(i)?, dtype, elems, cap)?;
        }
        Ok(())
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        crate::adapter::check_multi_device_fields(graph)?;
        Ok(Box::new(TpPlan {
            graph: graph.clone(),
            prepared: Mutex::new(None),
        }))
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        let tp = plan
            .as_any()
            .downcast_ref::<TpPlan>()
            .ok_or_else(|| be("tp: execute got a non-tp plan"))?;
        let mut guard = tp.prepared.lock().expect("tp plan poisoned");
        if guard.is_none() {
            *guard = Some(self.prepare(&tp.graph, bindings)?);
        }
        let prep = guard.as_ref().expect("prepared just set");
        let w = self.world();

        for seg in &prep.segments {
            // Run this segment on every rank (independent devices) concurrently.
            crate::multi::run_ranks_parallel(w, |r| {
                let mut sub = Bindings::new();
                for &t in &seg.needed {
                    if let Some(bufs) = prep.boundary.get(&t) {
                        sub.bind(t, bufs[r].as_ref());
                    } else if let Some(buf) = bindings.get(t) {
                        sub.bind(t, as_tp(buf)?.on(r)?);
                    }
                    // (unbound = a resized Internal scratch the rank allocates itself)
                }
                self.ranks[r].execute(seg.plans[r].as_ref(), &sub)
            })?;
            // All-reduce the boundary partial across ranks (sum), so the next segment's residual Add
            // (or the caller reading a graph Output written by a trailing row-parallel Linear) sees
            // the full sum identically on every rank.
            if let Some(tid) = seg.reduce {
                let bufs: &[Box<dyn Buffer>] = if let Some(b) = prep.boundary.get(&tid) {
                    b
                } else {
                    let bound = bindings
                        .get(tid)
                        .ok_or_else(|| be("tp: reduce tensor has no boundary or bound buffer"))?;
                    let tp_buf = as_tp(bound)?;
                    if tp_buf.kind != TpKind::Replica {
                        return Err(be(
                            "tp: reduce boundary must be a Replica buffer, not a sharded weight/KV",
                        ));
                    }
                    &tp_buf.bufs
                };
                let elems = prep.lowered.desc(tid).numel();
                let allreduce = prep
                    .allreduce
                    .as_ref()
                    .ok_or_else(|| be("tp: a reduce boundary without an all-reduce transport"))?;
                allreduce.reduce(&self.ranks, bufs, elems)?;
            }
        }
        Ok(())
    }

    fn max_decode_chain(&self) -> usize {
        // Multi-GPU synchronizes across ranks between segments on every token, so decode steps do
        // not chain into a single cross-token submission.
        1
    }

    fn decode_replay_ready(&self, plan: &dyn Plan, bindings: &Bindings) -> bool {
        let Some(tp) = plan.as_any().downcast_ref::<TpPlan>() else {
            return false;
        };
        if tp.graph.no_decode_replay {
            return false;
        }
        let mut guard = tp.prepared.lock().expect("tp plan poisoned");
        if guard.is_none() {
            match self.prepare(&tp.graph, bindings) {
                Ok(prep) => *guard = Some(prep),
                Err(_) => return false,
            }
        }
        let prep = guard.as_ref().expect("prepared just set");
        let empty = Bindings::new();
        prep.segments.iter().any(|s| s.pos_dep)
            && prep.segments.iter().filter(|s| s.pos_dep).all(|s| {
                s.plans
                    .iter()
                    .enumerate()
                    .all(|(r, p)| self.ranks[r].decode_replay_ready(p.as_ref(), &empty))
            })
    }

    fn sync(&self) -> Result<()> {
        for b in &self.ranks {
            b.sync()?;
        }
        Ok(())
    }

    fn kv_overflow_report(&self) {
        infr_core::backend::kv_overflow_report_each(&self.ranks);
    }
}

#[cfg(test)]
#[path = "tp/tp_tests.rs"]
mod tests;
