//! Expert parallelism (MoE) — distribute a routed-expert model's EXPERTS across several physical
//! Vulkan devices so each device stores + computes only its own contiguous band of experts (a
//! capacity split + parallel expert compute), the per-token routing runs replicated on every rank,
//! and one all-reduce per MoE layer combines each rank's partial expert output into the full
//! weighted top-k sum. A DIFFERENT decomposition from dense tensor parallelism ([`crate::tp`],
//! which shards each dense weight matrix) and layer-split ([`crate::PipelineBackend`], which places
//! whole layers on whole devices): EP shards the STACKED EXPERT BANKS by expert and reduces once
//! per `Op::MoeFfn`.
//!
//! # Sharding scheme (comms-minimal — ONE all-reduce per MoE layer, ZERO dispatch traffic)
//!
//! * **Experts** — the stacked banks `ffn_{gate,up,down}_exps` are split by EXPERT: device `r` of a
//!   `W`-way world owns a contiguous band `[start, start + count)` (equal `E/W` by default, or
//!   explicit asymmetric bands covering `0..E` with each `count >= 1`). The binder uploads only
//!   that band to rank `r` (capacity split — each device holds its `count` experts' banks).
//! * **Router + everything else** (embeddings, attention, norms, the router GEMV + top-k, the
//!   residual stream, the LM head, KV) is REPLICATED and bit-identical on every rank. Because the
//!   router weight is replicated, every rank computes the IDENTICAL global top-k selection + the
//!   normalized routing weights — so all ranks agree, deterministically, on which expert every token
//!   wants and with what weight.
//! * **Per-band expert compute** — the [`Op::MoeFfn`] on rank `r` carries `ep_band = Some((start,
//!   count))`: it still routes over the FULL `E` (replicated router/top-k) but a `moe_ep_band_remap`
//!   right after top-k rewrites the selected global ids into rank `r`'s LOCAL shard indices
//!   (out-of-band → id 0, weight 0), so the expert GEMV/GEMM stages read only rank `r`'s bank and
//!   the weighted combine drops the assignments rank `r` doesn't own. Rank `r`'s MoE output `dst` is
//!   thus a PARTIAL `[tokens, n_embd]` — the weighted sum over just its band's experts.
//! * **Combine** — the partials are summed across ranks by an **all-reduce** ([`crate::tp_allreduce`],
//!   reused verbatim from TP): host-less P2P dma-buf data path with `VK_KHR_external_semaphore_fd`
//!   GPU-side ordering when the device pair supports it, else host-fence, else host-bounce. For each
//!   (token, slot) exactly one rank has a non-zero weight (the band owning that expert) and every
//!   other rank contributes a hard 0 (exact in f32), so `Σ_r dst_r` reproduces the single-device
//!   weighted top-k sum — differing only by reassociation of the cross-rank add (token-identical,
//!   exactly like TP). ONE all-reduce per MoE layer; the residual hidden state is replicated on
//!   every rank (attention/norms run replicated), so there is NO separate dispatch of activations —
//!   only the combine crosses the bus.
//!
//! # How it stays invisible above the [`Backend`] seam
//!
//! Exactly like [`crate::tp`] / [`crate::PipelineBackend`], the model runner (`generate_dense_backend`)
//! drives this as ONE backend over the ordinary single-device graph. At [`ExpertParallelBackend::execute`]
//! the graph is LOWERED once (cached in the plan) into per-rank graphs (expert-bank decls shrunk to
//! the band, each `Op::MoeFfn`'s `ep_band` set to the rank's band) and partitioned into SEGMENTS cut
//! after each `Op::MoeFfn`. Each segment runs on every rank; after a segment the MoE `dst` partial is
//! all-reduced so the following residual `Add` reads the full sum identically on every rank.
//!
//! # Scope (v1, correctness-first)
//!
//! One MoE arch (qwen3moe: split gate/up, softmax gating, `norm_w`, no shared expert), `W`-general
//! for any contiguous bands covering `0..n_expert` (each rank `>= 1` expert), experts RESIDENT (no
//! pager) on each rank. Deferred: shared-expert
//! placement (qwen35moe / llama4 `MoeSharedExpertAdd`), the paged expert path, DeltaNet-MoE /
//! gemma4-MoE / Scout, and compute/comms overlap. The GPU-resident decode fast paths (decode
//! replay, embed-gather, GPU sampling, argmax) stay ON; only `gpu_penalties` stays OFF because
//! the LM-head tail segment sits after the last `Op::MoeFfn` cut without RoPE/Attention.

mod primary_offload;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
use infr_core::error::Result;
use infr_core::graph::{Graph, Op, TensorKind};
use infr_core::tensor::{DType, TensorDesc, TensorId};

use self::primary_offload::{PreparedPrimaryOffload, PrimaryOffloadCache, PrimarySegment};
use crate::tp_allreduce::{AllReduce, AllReduceCache};
use crate::{VulkanBackend, be};

/// Execution mode for [`ExpertParallelBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpMode {
    /// Every rank runs the full model (replicated attention, KV, norms, dense, LM head) and
    /// computes its own expert band in each `Op::MoeFfn`, followed by an all-reduce across ranks.
    Symmetric,
    /// Rank 0 (primary dGPU) owns all KV caches and executes all non-MoE ops (embeddings,
    /// attention, norms, dense, residual adds, LM head, sampling). Ranks `1..world` (MoE-only
    /// offload ranks, e.g. UMA iGPU) compile and run ONLY `Op::MoeFfn`: rank 0 dispatches the
    /// `[m, hidden]` MoE input to offload ranks, all ranks run their expert bands concurrently,
    /// and offload ranks' partials are reduced into rank 0's `dst`.
    PrimaryOffload,
}

/// How an [`EpBuffer`]'s inner per-rank buffers relate to the logical tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpBufKind {
    /// Identical copy of the whole tensor on every rank `0..world`.
    Replicated,
    /// Disjoint per-rank expert bands covering the logical bank.
    Sharded,
    /// Allocated ONLY on rank 0 (primary); offload ranks `1..world` hold no allocation.
    PrimaryOnly,
}

/// A buffer owned by an [`ExpertParallelBackend`]: `bufs[r]` is rank `r`'s buffer. A replica holds
/// identical bytes on every rank; an expert-bank shard holds each rank's own expert band; a
/// primary-only buffer (KV cache, readback, and dense/attention/norm/LM-head weights in
/// `PrimaryOffload` mode) lives solely on rank 0. The executor always unwraps to the per-rank
/// inner `VkBuffer` before it reaches a sub-backend.
pub struct EpBuffer {
    bufs: Vec<Box<dyn Buffer>>,
    kind: EpBufKind,
}

impl EpBuffer {
    /// Wrap one REPLICA per rank: every `bufs[r]` holds the whole tensor.
    pub fn wrap(bufs: Vec<Box<dyn Buffer>>) -> Box<dyn Buffer> {
        Box::new(Self {
            bufs,
            kind: EpBufKind::Replicated,
        })
    }

    /// Wrap one expert-bank BAND per rank: `bufs[r]` holds rank `r`'s experts, and together they
    /// are the whole bank.
    pub fn shard(bufs: Vec<Box<dyn Buffer>>) -> Box<dyn Buffer> {
        Box::new(Self {
            bufs,
            kind: EpBufKind::Sharded,
        })
    }

    /// Wrap a PRIMARY-ONLY buffer resident solely on rank 0 (zero memory on offload ranks).
    pub fn primary_only(buf: Box<dyn Buffer>) -> Box<dyn Buffer> {
        Box::new(Self {
            bufs: vec![buf],
            kind: EpBufKind::PrimaryOnly,
        })
    }

    /// Whether this buffer is resident only on rank 0 (no allocation on offload ranks).
    pub fn is_primary_only(&self) -> bool {
        self.kind == EpBufKind::PrimaryOnly
    }

    /// Whether this buffer holds an allocation on rank `r`.
    pub fn has_rank(&self, r: usize) -> bool {
        match self.kind {
            EpBufKind::PrimaryOnly => r == 0 && !self.bufs.is_empty(),
            EpBufKind::Replicated | EpBufKind::Sharded => r < self.bufs.len(),
        }
    }

    fn on(&self, r: usize) -> Result<&dyn Buffer> {
        if self.kind == EpBufKind::PrimaryOnly && r != 0 {
            return Err(be(format!(
                "ep: primary-only buffer has no allocation on offload rank {r}"
            )));
        }
        self.bufs
            .get(r)
            .map(|b| b.as_ref())
            .ok_or_else(|| be(format!("ep: no buffer for rank {r}")))
    }
}

impl Buffer for EpBuffer {
    /// The LOGICAL tensor size (see [`Buffer::len_bytes`]): a replica or primary-only buffer is
    /// the whole tensor, while a sharded bank reports the sum of its bands.
    fn len_bytes(&self) -> usize {
        match self.kind {
            EpBufKind::Sharded => self.bufs.iter().map(|b| b.len_bytes()).sum(),
            EpBufKind::Replicated | EpBufKind::PrimaryOnly => self.bufs[0].len_bytes(),
        }
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device_addr(&self) -> Option<u64> {
        // An EpBuffer is never itself addressed as one contiguous thing — the executor resolves to a
        // per-rank inner buffer (which does carry its own BDA for the arena reads).
        None
    }
}

fn as_ep(buf: &dyn Buffer) -> Result<&EpBuffer> {
    buf.as_any()
        .downcast_ref::<EpBuffer>()
        .ok_or_else(|| be("ep: a buffer bound to an ExpertParallelBackend was not an EpBuffer"))
}

/// One contiguous run of ops that runs on every rank, plus the MoE `dst` boundary to all-reduce
/// after it when the segment ends in [`Op::MoeFfn`].
struct Segment {
    /// One compiled plan per rank (identical structure; the `Op::MoeFfn` in it carries the rank's
    /// `ep_band`, and the bound expert banks are the rank's shard, so the compiled bytes differ).
    plans: Vec<Box<dyn Plan>>,
    /// Tensors this segment's ops read/write that must be bound.
    needed: Vec<TensorId>,
    /// The MoE `dst` partial produced at the end of this segment to all-reduce across ranks
    /// (including on the last segment when the graph ends in [`Op::MoeFfn`]), or `None` when the
    /// segment has no trailing [`Op::MoeFfn`].
    reduce: Option<TensorId>,
    /// Whether this segment contains any position-dependent op (so a `replay_only` decode plan
    /// requires every rank's sub-plan here to be `decode_replay_ready`).
    pos_dep: bool,
}

/// The lowered + partitioned form of a symmetric EP graph, built once per plan on first execute.
struct PreparedSymmetric {
    /// The base lowered graph (with cross-cut boundary tensors promoted to `TensorKind::Input`;
    /// per-rank expert-bank shrinking and `ep_band` stamping live in [`LoweredEp::rank_graphs`]).
    /// Kept for `desc()` lookups on boundary/all-reduce tensors.
    lowered: Graph,
    segments: Vec<Segment>,
    /// The MoE `dst` boundary tensors, promoted from Internal to bound Input: `tid -> per-rank
    /// persistent buffer`. The MoE `dst` (`sub`) is written by a segment's final `Op::MoeFfn` and
    /// read by the NEXT segment's residual `Add`, so it must be a persistent bound buffer that
    /// survives across the cut (and is the buffer the all-reduce sums in place) — exactly like TP's
    /// row-parallel boundary. Every layer's MoE `dst` is the same reused scratch tid, so one per-rank
    /// buffer set serves them all.
    boundary: HashMap<TensorId, Vec<Box<dyn Buffer>>>,
    /// The cross-device all-reduce transport, over the (single, reused) MoE `dst` size. Shared
    /// from the backend's [`AllReduceCache`] so per-token plans never re-allocate or re-probe P2P.
    allreduce: Arc<AllReduce>,
}

/// The lowered + partitioned form of an [`EpPlan`], specialized by [`EpMode`].
enum Prepared {
    Symmetric(PreparedSymmetric),
    PrimaryOffload(PreparedPrimaryOffload),
}

/// An [`ExpertParallelBackend`] plan: the full graph + its lazily-built lowering.
pub struct EpPlan {
    graph: Graph,
    prepared: Mutex<Option<Prepared>>,
}

impl Plan for EpPlan {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Build equal contiguous expert bands `[r * (E / W), (r + 1) * (E / W))` for `world` ranks.
/// Requires `world >= 1`, `n_expert >= 1`, and `n_expert` divisible by `world`.
pub fn equal_ep_bands(n_expert: usize, world: usize) -> Result<Vec<(usize, usize)>> {
    if world == 0 {
        return Err(be("ep: needs at least one device"));
    }
    if n_expert == 0 {
        return Err(be("ep: n_expert must be >= 1"));
    }
    if !n_expert.is_multiple_of(world) {
        return Err(be(format!(
            "ep: n_expert={n_expert} is not divisible by the {world}-way expert-parallel world — \
             EP equal split needs n_expert divisible by the device count (or configure \
             multi.expert_parallel_split for an asymmetric band split)"
        )));
    }
    let nl = n_expert / world;
    Ok((0..world).map(|r| (r * nl, nl)).collect())
}

/// Validate that `bands` has `world >= 1` entries contiguously covering `0..n_expert` with every
/// rank owning `count >= 1` experts, and return `n_expert`.
pub fn validate_ep_bands(bands: &[(usize, usize)], world: usize) -> Result<usize> {
    if world == 0 {
        return Err(be("ep: needs at least one device"));
    }
    if bands.len() != world {
        return Err(be(format!(
            "ep: bands length {} does not match world {world}",
            bands.len()
        )));
    }
    let mut cursor = 0usize;
    for (r, &(start, count)) in bands.iter().enumerate() {
        if count == 0 {
            return Err(be(format!(
                "ep: rank {r} band ({start}, 0) must own at least 1 expert"
            )));
        }
        if start != cursor {
            return Err(be(format!(
                "ep: rank {r} band starts at {start}, expected contiguous start {cursor}"
            )));
        }
        cursor = cursor
            .checked_add(count)
            .ok_or_else(|| be("ep: band expert count overflow"))?;
    }
    Ok(cursor)
}

/// Whether an allocation of `usage` under `mode` should live ONLY on rank 0 (primary) rather than
/// being replicated across all ranks.
fn alloc_is_primary_only(mode: EpMode, usage: BufferUsage) -> bool {
    match mode {
        EpMode::Symmetric => false,
        EpMode::PrimaryOffload => matches!(
            usage,
            BufferUsage::KvCache
                | BufferUsage::Readback
                | BufferUsage::Staging
                | BufferUsage::Activations
        ),
    }
}

/// Multi-device expert-parallel (MoE) backend. Owns `W` real Vulkan devices (ranks) and presents one
/// [`Backend`] to the runner; each MoE layer's experts are split across the ranks (equally or by
/// explicit asymmetric bands). Supports both symmetric EP (replicated attention/KV across all
/// ranks) and primary-offload EP (rank 0 runs all attention/KV/dense/LM-head ops while ranks
/// `1..W` compile and run only `Op::MoeFfn`).
pub struct ExpertParallelBackend {
    ranks: Vec<VulkanBackend>,
    n_expert: usize,
    /// Per-rank contiguous expert bands `(start, count)` covering `0..n_expert`.
    bands: Vec<(usize, usize)>,
    mode: EpMode,
    /// Cached per-(bytes, dtype) all-reduce transports + latched P2P availability (Symmetric mode).
    allreduce_cache: AllReduceCache,
    /// Cached per-boundary dispatch + reduce-to-primary transports + latched P2P availability
    /// (PrimaryOffload mode).
    primary_offload_cache: PrimaryOffloadCache,
}

/// Validate every `Op::MoeFfn` in `full` against `expected_n_expert` and return the per-expert
/// element count and dtype for every sharded expert weight, scale, and bias tensor.
fn collect_moe_bank_info(
    full: &Graph,
    expected_n_expert: usize,
) -> Result<Vec<(TensorId, usize, DType)>> {
    let mut bank_tids: HashSet<TensorId> = HashSet::new();
    let mut scale_tids: HashSet<TensorId> = HashSet::new();
    let mut bias_tids: HashSet<TensorId> = HashSet::new();
    let mut n_moe = 0usize;
    for op in &full.ops {
        if let Op::MoeFfn {
            gate_exps,
            up_exps,
            down_exps,
            in_scale,
            down_scale,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            n_expert,
            ..
        } = op
        {
            n_moe += 1;
            if (*n_expert as usize) != expected_n_expert {
                return Err(be(format!(
                    "ep: Op::MoeFfn n_expert={n_expert} disagrees with the backend's \
                     n_expert={expected_n_expert} (all MoE layers must share the same expert count)"
                )));
            }
            bank_tids.insert(*gate_exps);
            bank_tids.insert(*up_exps);
            bank_tids.insert(*down_exps);
            if let Some(tid) = in_scale {
                scale_tids.insert(*tid);
            }
            if let Some(tid) = down_scale {
                scale_tids.insert(*tid);
            }
            for tid in [gate_exps_b, up_exps_b, down_exps_b].into_iter().flatten() {
                bias_tids.insert(*tid);
            }
        }
    }
    if n_moe == 0 {
        return Err(be(
            "ep: the graph has no Op::MoeFfn — expert parallelism needs a routed-expert (MoE) \
             model",
        ));
    }
    let mut per_expert_numel: Vec<(TensorId, usize, DType)> =
        Vec::with_capacity(bank_tids.len() + scale_tids.len() + bias_tids.len());
    for &tid in &bank_tids {
        let decl = &full.tensors[tid.0 as usize];
        let n = decl.desc.numel();
        if !n.is_multiple_of(expected_n_expert) {
            return Err(be(format!(
                "ep: expert bank {} numel={n} not divisible by n_expert={expected_n_expert}",
                tid.0
            )));
        }
        per_expert_numel.push((tid, n / expected_n_expert, decl.desc.dtype));
    }
    for &tid in &scale_tids {
        let decl = &full.tensors[tid.0 as usize];
        let n = decl.desc.numel();
        if n != expected_n_expert {
            return Err(be(format!(
                "ep: expert scale {} numel={n} must equal n_expert={expected_n_expert}",
                tid.0
            )));
        }
        per_expert_numel.push((tid, 1, decl.desc.dtype));
    }
    for &tid in &bias_tids {
        let decl = &full.tensors[tid.0 as usize];
        let n = decl.desc.numel();
        if !n.is_multiple_of(expected_n_expert) {
            return Err(be(format!(
                "ep: expert bias {} numel={n} not divisible by n_expert={expected_n_expert}",
                tid.0
            )));
        }
        per_expert_numel.push((tid, n / expected_n_expert, decl.desc.dtype));
    }
    Ok(per_expert_numel)
}

/// Pure (device-free) result of lowering a symmetric EP graph: base lowered graph (with promoted
/// boundary kinds), per-rank expert-bank-sharded graphs (with each rank's shrunk expert decls and
/// `ep_band`), segment end indices with each segment's all-reduce boundary, deterministic boundary
/// list, and validated uniform boundary `(bytes, dtype)`.
struct LoweredEp {
    lowered: Graph,
    rank_graphs: Vec<Graph>,
    segments: Vec<(usize, Option<TensorId>)>,
    boundary: Vec<TensorId>,
    reduce_bytes: usize,
    reduce_dtype: DType,
}

/// Pure (device-free) EP graph lowering, extracted so every validation and segmentation rule
/// (asymmetric bands, trailing MoE, sharded scales/biases, boundary size/dtype uniformity) is
/// unit-tested on CPU without a GPU.
fn lower_ep_graph(full: &Graph, bands: &[(usize, usize)]) -> Result<LoweredEp> {
    let expected_n_expert = validate_ep_bands(bands, bands.len())?;
    let n_ops = full.ops.len();
    let mut lowered = full.clone();
    let per_expert_numel = collect_moe_bank_info(full, expected_n_expert)?;

    // ── segment cuts: after each Op::MoeFfn (its dst partial is all-reduced) ───────────────────
    let cuts: Vec<usize> = (0..n_ops)
        .filter(|&i| matches!(full.ops[i], Op::MoeFfn { .. }))
        .collect();
    let mut segments: Vec<(usize, Option<TensorId>)> = Vec::with_capacity(cuts.len() + 1);
    let mut boundary_set: HashSet<TensorId> = HashSet::new();
    let mut boundary: Vec<TensorId> = Vec::new();
    let mut sizes: Vec<usize> = Vec::with_capacity(cuts.len());
    let mut dtypes: Vec<DType> = Vec::with_capacity(cuts.len());
    for &c in &cuts {
        let dst = match &lowered.ops[c] {
            Op::MoeFfn { dst, .. } => *dst,
            other => unreachable!("cut op {c} must be MoeFfn, got {}", other.kind()),
        };
        match lowered.tensors[dst.0 as usize].kind {
            TensorKind::Internal => {
                if boundary_set.insert(dst) {
                    boundary.push(dst);
                }
            }
            TensorKind::Input | TensorKind::Output => {
                // Caller-bound tensor (e.g. a trailing `Op::MoeFfn` writing directly to a graph
                // `Output`): keep its kind so `execute` writes and all-reduces the caller's bound
                // replicated `EpBuffer` in place instead of shadowing it.
            }
            TensorKind::Weight => {
                return Err(be(format!(
                    "ep: MoE boundary tensor {} cannot have TensorKind::Weight",
                    dst.0
                )));
            }
        }
        let desc = lowered.desc(dst);
        dtypes.push(desc.dtype);
        sizes.push(desc.numel() * crate::tp_allreduce::dtype_bytes(desc.dtype));
        segments.push((c + 1, Some(dst)));
    }
    if segments.last().map(|&(hi, _)| hi) != Some(n_ops) {
        segments.push((n_ops, None));
    }

    // ── promote the MoE `dst` boundaries and any replicated scratch crossing a cut ─────────────
    // Dual-FFN MoE (gemma4moe) writes its dense branch before `Op::MoeFfn` and sums it with the
    // MoE output after it; promote those cross-cut `Internal` tensors to persistent per-rank
    // buffers (`TensorKind::Input`) alongside the MoE `dst` boundaries so nothing crosses a cut
    // as zero-filled scratch (identical on every rank, so they need no all-reduce).
    let mut earlier: HashSet<TensorId> = HashSet::new();
    let mut lo = 0usize;
    for &(hi, _) in &segments {
        let mut here: HashSet<TensorId> = HashSet::new();
        for op in &lowered.ops[lo..hi] {
            let (reads, writes) = op.io();
            for t in reads {
                if lowered.tensors[t.0 as usize].kind == TensorKind::Internal
                    && !here.contains(&t)
                    && earlier.contains(&t)
                    && boundary_set.insert(t)
                {
                    boundary.push(t);
                }
            }
            here.extend(writes);
        }
        earlier.extend(here);
        lo = hi;
    }
    for &tid in &boundary {
        lowered.tensors[tid.0 as usize].kind = TensorKind::Input;
    }
    let bounds: Vec<usize> = segments.iter().map(|&(hi, _)| hi).collect();
    crate::multi::refuse_scratch_across_cuts(&lowered, &bounds, "INFR_EXPERT_PARALLEL")?;

    let reduce_bytes = crate::tp_allreduce::uniform_boundary_bytes(&sizes)?;
    let reduce_dtype = crate::tp_allreduce::uniform_boundary_dtype(&dtypes)?;

    // ── per-rank lowered graphs: shrink expert-bank/scale/bias decls to each rank's own
    //    `local_n_expert = count` and stamp `ep_band = Some((start, count))` on every MoeFfn ────
    let mut rank_graphs = Vec::with_capacity(bands.len());
    for &(start, count) in bands {
        let mut rg = lowered.clone();
        for &(tid, per_exp, dtype) in &per_expert_numel {
            rg.tensors[tid.0 as usize].desc = TensorDesc::new(vec![per_exp * count], dtype);
        }
        for op in &mut rg.ops {
            if let Op::MoeFfn { ep_band, .. } = op {
                *ep_band = Some((start as u32, count as u32));
            }
        }
        rank_graphs.push(rg);
    }

    Ok(LoweredEp {
        lowered,
        rank_graphs,
        segments,
        boundary,
        reduce_bytes,
        reduce_dtype,
    })
}

impl ExpertParallelBackend {
    /// Build a `W`-way expert-parallel backend over `ranks` with an equal expert split. `n_expert`
    /// is the model's global expert count and MUST be divisible by `W = ranks.len()`.
    pub fn new(ranks: Vec<VulkanBackend>, n_expert: usize, use_p2p: bool) -> Result<Self> {
        let bands = equal_ep_bands(n_expert, ranks.len())?;
        Self::new_with_bands(ranks, bands, use_p2p)
    }

    /// Build a `W`-way expert-parallel backend over `ranks` with explicit contiguous expert
    /// `bands` `(start, count)` covering `0..n_expert` (each rank `count >= 1`).
    pub fn new_with_bands(
        ranks: Vec<VulkanBackend>,
        bands: Vec<(usize, usize)>,
        use_p2p: bool,
    ) -> Result<Self> {
        Self::build(ranks, bands, use_p2p, EpMode::Symmetric)
    }

    /// Build a `W`-way expert-parallel backend in **primary-offload** mode: rank 0 (primary dGPU)
    /// owns all KV caches, attention, norms, dense layers, embeddings, and the LM head, while
    /// ranks `1..W` (e.g. UMA iGPU) compile and execute ONLY `Op::MoeFfn` for their overflow
    /// expert bands.
    pub fn new_primary_offload(
        ranks: Vec<VulkanBackend>,
        bands: Vec<(usize, usize)>,
        use_p2p: bool,
    ) -> Result<Self> {
        Self::build(ranks, bands, use_p2p, EpMode::PrimaryOffload)
    }

    fn build(
        ranks: Vec<VulkanBackend>,
        bands: Vec<(usize, usize)>,
        use_p2p: bool,
        mode: EpMode,
    ) -> Result<Self> {
        let n_expert = validate_ep_bands(&bands, ranks.len())?;
        let wire_dtype = ranks[0].cfg().multi.allreduce_dtype;
        Ok(Self {
            ranks,
            n_expert,
            bands,
            mode,
            allreduce_cache: AllReduceCache::new(use_p2p, wire_dtype),
            primary_offload_cache: PrimaryOffloadCache::new(use_p2p),
        })
    }

    /// Whether this backend runs in primary-offload mode (rank 0 owns all non-MoE ops + KV; ranks
    /// `1..world` run only `Op::MoeFfn`).
    pub fn is_primary_offload(&self) -> bool {
        self.mode == EpMode::PrimaryOffload
    }

    pub fn world(&self) -> usize {
        self.ranks.len()
    }

    /// Per-rank contiguous expert bands `(start, count)` covering `0..n_expert`.
    pub fn bands(&self) -> &[(usize, usize)] {
        &self.bands
    }

    /// Total global routed experts across all ranks.
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// Experts per device for an equal split (rank 0's band width).
    pub fn experts_per_device(&self) -> usize {
        self.bands[0].1
    }

    /// The real backend for rank `r` — the binder allocs/uploads each per-rank expert shard through it.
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

    /// Replicate: run `f` on every rank, collecting one buffer per rank into an [`EpBuffer`].
    fn replicate<F>(&self, f: F) -> Result<Box<dyn Buffer>>
    where
        F: Fn(&VulkanBackend) -> Result<Box<dyn Buffer>>,
    {
        let mut bufs = Vec::with_capacity(self.ranks.len());
        for b in &self.ranks {
            bufs.push(f(b)?);
        }
        Ok(EpBuffer::wrap(bufs))
    }

    fn prepare(&self, full: &Graph) -> Result<Prepared> {
        match self.mode {
            EpMode::Symmetric => self.prepare_symmetric(full).map(Prepared::Symmetric),
            EpMode::PrimaryOffload => self
                .prepare_primary_offload(full)
                .map(Prepared::PrimaryOffload),
        }
    }

    /// Lower `full` (the runner's global-dim graph) into per-rank segments + the all-reduce transport.
    /// Called once per plan (the first execute). Only [`Op::MoeFfn`] ops are sharded (their `dst`
    /// becomes a per-rank partial reduced right after); everything else runs replicated + identical.
    fn prepare_symmetric(&self, full: &Graph) -> Result<PreparedSymmetric> {
        let w = self.world();
        let LoweredEp {
            lowered,
            rank_graphs,
            segments: seg_specs,
            boundary,
            reduce_bytes,
            reduce_dtype,
        } = lower_ep_graph(full, &self.bands)?;

        // ── per-rank sub-graphs (already carrying each rank's shrunk decls + ep_band) + compile ─
        let mut segments = Vec::with_capacity(seg_specs.len());
        let mut lo = 0usize;
        for (hi, reduce) in seg_specs {
            // Ops this segment needs bound.
            let mut needed: HashSet<TensorId> = HashSet::new();
            for op in &lowered.ops[lo..hi] {
                let (rd, wr) = op.io();
                needed.extend(rd);
                needed.extend(wr);
            }
            let pos_dep = lowered.ops[lo..hi]
                .iter()
                .any(crate::multi::op_is_position_dependent);
            let mut plans = Vec::with_capacity(w);
            for (r, rank) in self.ranks.iter().enumerate() {
                let sub = crate::multi::segment(&rank_graphs[r], lo..hi);
                plans.push(rank.compile(&sub)?);
            }
            segments.push(Segment {
                plans,
                needed: needed.into_iter().collect(),
                reduce,
                pos_dep,
            });
            lo = hi;
        }

        // ── per-rank persistent boundary buffers (one set per distinct MoE `dst` tid) ──────────────
        // All MoE `dst` boundaries share the reused scratch tid + size; the single reduce transport
        // requires them equal (asserted in `lower_ep_graph`), not silently `max`-ed.
        let mut boundary_bufs: HashMap<TensorId, Vec<Box<dyn Buffer>>> = HashMap::new();
        for tid in boundary {
            let bytes = lowered.desc(tid).numel()
                * crate::tp_allreduce::dtype_bytes(lowered.desc(tid).dtype);
            let mut bufs = Vec::with_capacity(w);
            for rank in &self.ranks {
                bufs.push(rank.alloc(bytes, BufferUsage::Activations)?);
            }
            boundary_bufs.insert(tid, bufs);
        }

        let allreduce =
            self.allreduce_cache
                .get_or_init(&self.ranks, reduce_bytes, reduce_dtype)?;
        Ok(PreparedSymmetric {
            lowered,
            segments,
            boundary: boundary_bufs,
            allreduce,
        })
    }

    fn execute_symmetric(&self, prep: &PreparedSymmetric, bindings: &Bindings) -> Result<()> {
        let w = self.world();
        for seg in &prep.segments {
            // Run this segment on every rank (independent devices) concurrently.
            crate::multi::run_ranks_parallel(w, |r| {
                let mut sub = Bindings::new();
                for &t in &seg.needed {
                    if let Some(bufs) = prep.boundary.get(&t) {
                        // A promoted MoE `dst` boundary: this backend owns its per-rank buffer.
                        sub.bind(t, bufs[r].as_ref());
                    } else if let Some(buf) = bindings.get(t) {
                        sub.bind(t, as_ep(buf)?.on(r)?);
                    }
                    // (unbound = an Internal scratch the rank allocates itself)
                }
                self.ranks[r].execute(seg.plans[r].as_ref(), &sub)
            })?;
            // All-reduce the MoE `dst` partial across ranks (sum) → the full weighted top-k output,
            // identical on every rank, so the following residual Add (or the caller reading a graph
            // Output written by a trailing `Op::MoeFfn`) reads the same value everywhere.
            if let Some(tid) = seg.reduce {
                let bufs: &[Box<dyn Buffer>] = if let Some(b) = prep.boundary.get(&tid) {
                    b
                } else {
                    let bound = bindings
                        .get(tid)
                        .ok_or_else(|| be("ep: reduce tensor has no boundary or bound buffer"))?;
                    let ep_buf = as_ep(bound)?;
                    if ep_buf.kind != EpBufKind::Replicated {
                        return Err(be(
                            "ep: reduce boundary must be a replicated EpBuffer, not a sharded \
                             expert bank or primary-only buffer",
                        ));
                    }
                    &ep_buf.bufs
                };
                let elems = prep.lowered.desc(tid).numel();
                prep.allreduce.reduce(&self.ranks, bufs, elems)?;
            }
        }
        Ok(())
    }
}

impl Backend for ExpertParallelBackend {
    fn name(&self) -> &str {
        "vulkan-expert-parallel"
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
        // In symmetric mode, report the ranks' most conservative caps so an integrated rank's
        // hang watchdog bounds prefill chunks. In primary-offload mode, rank 0 owns all attention,
        // KV, dense, and LM-head ops, so preserve rank 0's capabilities without clamping its
        // `default_ubatch` to an offload iGPU (while intersecting `i8_dot` across offload ranks
        // because they still run `Op::MoeFfn`). `gpu_penalties` stays OFF because the LM-head tail
        // segment sits after the last `Op::MoeFfn` cut with no RoPE/Attention under decode replay.
        let mut c = match self.mode {
            EpMode::Symmetric => crate::multi::conservative_capabilities(&self.ranks),
            EpMode::PrimaryOffload => crate::multi::primary_offload_capabilities(&self.ranks),
        };
        c.gpu_penalties = false;
        // The segment executor hands `hidden` between ranks through its own buffers; the caller's
        // is only read at the start of a step.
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
        match self.mode {
            EpMode::Symmetric => self
                .ranks
                .iter()
                .all(|b| b.mla_native_q8_weights(n_head, kv_lora_rank, qk_nope_dim, v_head_dim)),
            EpMode::PrimaryOffload => {
                self.ranks[0].mla_native_q8_weights(n_head, kv_lora_rank, qk_nope_dim, v_head_dim)
            }
        }
    }

    fn alloc(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        if alloc_is_primary_only(self.mode, usage) {
            return Ok(EpBuffer::primary_only(self.ranks[0].alloc(bytes, usage)?));
        }
        // Symmetric mode (and `Weights` in primary-offload mode, e.g. router weights or test
        // fixtures): replicated to every rank. Model weights bypass alloc via the binder.
        self.replicate(|b| b.alloc(bytes, usage))
    }

    fn alloc_kv(&self, bytes: usize, _layer: usize) -> Result<Box<dyn Buffer>> {
        self.alloc(bytes, BufferUsage::KvCache)
    }

    fn alloc_uninit(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        if alloc_is_primary_only(self.mode, usage) {
            return Ok(EpBuffer::primary_only(
                self.ranks[0].alloc_uninit(bytes, usage)?,
            ));
        }
        self.replicate(|b| b.alloc_uninit(bytes, usage))
    }

    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let ep = as_ep(dst)?;
        match ep.kind {
            EpBufKind::PrimaryOnly => self.ranks[0].upload(ep.on(0)?, src),
            EpBufKind::Replicated | EpBufKind::Sharded => {
                // Replica / IO: the same bytes to every rank. (Expert shards are uploaded by the
                // binder straight to each rank's backend, never through this whole-EpBuffer path.)
                for (b, buf) in self.ranks.iter().zip(&ep.bufs) {
                    b.upload(buf.as_ref(), src)?;
                }
                Ok(())
            }
        }
    }

    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        // Replicated and primary-only buffers (logits) live on rank 0 — read rank 0.
        self.ranks[0].download(as_ep(src)?.on(0)?, dst)
    }

    fn copy_buffer(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) -> Result<()> {
        let (s, d) = (as_ep(src)?, as_ep(dst)?);
        if s.kind != d.kind || s.bufs.len() != d.bufs.len() {
            return Err(be("ep: copy_buffer between mismatched EpBuffers"));
        }
        match s.kind {
            EpBufKind::PrimaryOnly => self.ranks[0].copy_buffer(s.on(0)?, d.on(0)?, bytes),
            EpBufKind::Replicated | EpBufKind::Sharded => {
                // Same-layout copy on every rank (KV fork/seed within a rank, replica→replica).
                for (i, b) in self.ranks.iter().enumerate() {
                    b.copy_buffer(s.on(i)?, d.on(i)?, bytes)?;
                }
                Ok(())
            }
        }
    }

    /// Same-layout seed on every owning rank, each through its own
    /// [`VulkanBackend::copy_kv_prefix`] so the planar Q8_0 layout is handled where it lives.
    fn copy_kv_prefix(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dtype: DType,
        elems: usize,
        cap: usize,
    ) -> Result<()> {
        let (s, d) = (as_ep(src)?, as_ep(dst)?);
        if s.kind != d.kind || s.bufs.len() != d.bufs.len() {
            return Err(be("ep: copy_kv_prefix between mismatched EpBuffers"));
        }
        match s.kind {
            EpBufKind::PrimaryOnly => {
                self.ranks[0].copy_kv_prefix(s.on(0)?, d.on(0)?, dtype, elems, cap)
            }
            EpBufKind::Replicated | EpBufKind::Sharded => {
                for (i, b) in self.ranks.iter().enumerate() {
                    b.copy_kv_prefix(s.on(i)?, d.on(i)?, dtype, elems, cap)?;
                }
                Ok(())
            }
        }
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        crate::adapter::check_multi_device_fields(graph)?;
        Ok(Box::new(EpPlan {
            graph: graph.clone(),
            prepared: Mutex::new(None),
        }))
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        let ep = plan
            .as_any()
            .downcast_ref::<EpPlan>()
            .ok_or_else(|| be("ep: execute got a non-ep plan"))?;
        let mut guard = ep.prepared.lock().expect("ep plan poisoned");
        if guard.is_none() {
            *guard = Some(self.prepare(&ep.graph)?);
        }
        match guard.as_ref().expect("prepared just set") {
            Prepared::Symmetric(prep) => self.execute_symmetric(prep, bindings),
            Prepared::PrimaryOffload(prep) => self.execute_primary_offload(prep, bindings),
        }
    }

    fn max_decode_chain(&self) -> usize {
        // Multi-GPU synchronizes across ranks between segments on every token, so decode steps do
        // not chain into a single cross-token submission.
        1
    }

    fn decode_replay_ready(&self, plan: &dyn Plan, _bindings: &Bindings) -> bool {
        let Some(ep) = plan.as_any().downcast_ref::<EpPlan>() else {
            return false;
        };
        if ep.graph.no_decode_replay {
            return false;
        }
        let mut guard = ep.prepared.lock().expect("ep plan poisoned");
        if guard.is_none() {
            match self.prepare(&ep.graph) {
                Ok(prep) => *guard = Some(prep),
                Err(_) => return false,
            }
        }
        let empty = Bindings::new();
        match guard.as_ref().expect("prepared just set") {
            Prepared::Symmetric(prep) => {
                prep.segments.iter().any(|s| s.pos_dep)
                    && prep.segments.iter().filter(|s| s.pos_dep).all(|s| {
                        s.plans
                            .iter()
                            .enumerate()
                            .all(|(r, p)| self.ranks[r].decode_replay_ready(p.as_ref(), &empty))
                    })
            }
            Prepared::PrimaryOffload(prep) => {
                // Only rank 0 has position-dependent segments (attention/RoPE/KV); offload ranks
                // run only position-independent `Op::MoeFfn`.
                let mut any_pos_dep = false;
                for seg in &prep.segments {
                    if let PrimarySegment::PrimaryOnly {
                        plan,
                        pos_dep: true,
                        ..
                    } = seg
                    {
                        any_pos_dep = true;
                        if !self.ranks[0].decode_replay_ready(plan.as_ref(), &empty) {
                            return false;
                        }
                    }
                }
                any_pos_dep
            }
        }
    }

    fn sync(&self) -> Result<()> {
        for b in &self.ranks {
            b.sync()?;
        }
        Ok(())
    }

    fn kv_overflow_report(&self) {
        match self.mode {
            EpMode::Symmetric => infr_core::backend::kv_overflow_report_each(&self.ranks),
            EpMode::PrimaryOffload => self.ranks[0].kv_overflow_report(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::primary_offload::{PrimarySegmentSpec, lower_ep_primary_offload};
    use super::*;
    use infr_core::graph::{Activation, MoeGating};

    /// A host-only stand-in for a per-rank buffer: only its length matters here.
    struct Len(usize);

    impl Buffer for Len {
        fn len_bytes(&self) -> usize {
            self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// [`Buffer::len_bytes`] is the LOGICAL size: a replica set is one whole tensor, a sharded
    /// expert bank is the sum of its bands (equal or asymmetric).
    #[test]
    fn ep_buffer_reports_the_logical_size() {
        let bands = || -> Vec<Box<dyn Buffer>> { vec![Box::new(Len(96)), Box::new(Len(96))] };
        assert_eq!(EpBuffer::wrap(bands()).len_bytes(), 96);
        assert_eq!(EpBuffer::shard(bands()).len_bytes(), 192);
        let asym: Vec<Box<dyn Buffer>> = vec![Box::new(Len(144)), Box::new(Len(48))];
        assert_eq!(EpBuffer::shard(asym).len_bytes(), 192);
    }

    /// `x → MoeFfn → y` with configurable `n_expert`, optional per-expert scales, and optional
    /// trailing consumer copy.
    fn moe_graph_n(n_expert: usize, in_scale: bool, down_scale: bool, consumed: bool) -> Graph {
        let (ne, nff, rows) = (32usize, 32usize, 1usize);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let iscale = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let dscale = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let moe = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let y = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: gate,
            down_exps: down,
            in_scale: in_scale.then_some(iscale),
            down_scale: down_scale.then_some(dscale),
            fused_gate_up: false,
            dst: if consumed { moe } else { y },
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: 1,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });
        if consumed {
            g.push(Op::Copy {
                src: moe,
                src_off: 0,
                dst: y,
                dst_off: 0,
                n: (rows * ne) as u32,
            });
        }
        g
    }

    fn moe_graph(in_scale: bool, down_scale: bool, consumed: bool) -> Graph {
        moe_graph_n(4, in_scale, down_scale, consumed)
    }

    /// Both `in_scale` and `down_scale` tables split cleanly by expert band across `w` ranks.
    #[test]
    fn ep_splits_in_scale_and_down_scale_by_band() {
        let g = moe_graph(true, true, true);
        let bands = equal_ep_bands(4, 2).expect("equal bands");
        let ep = lower_ep_graph(&g, &bands).expect("scale tables split across 2 ranks");
        for (r, &(start, count)) in bands.iter().enumerate() {
            let Op::MoeFfn {
                in_scale,
                down_scale,
                ep_band,
                ..
            } = ep.rank_graphs[r].ops[0]
            else {
                unreachable!();
            };
            assert_eq!(ep_band, Some((start as u32, count as u32)));
            assert_eq!(ep.rank_graphs[r].desc(in_scale.unwrap()).numel(), count);
            assert_eq!(ep.rank_graphs[r].desc(down_scale.unwrap()).numel(), count);
        }
    }

    /// `gate_exps_b`, `up_exps_b`, and `down_exps_b` split by expert band across `w` ranks while
    /// `router_b` stays full-width (`n_expert`) for replicated global top-k routing.
    #[test]
    fn ep_splits_expert_biases_by_band_and_keeps_router_bias_replicated() {
        let (ne, n_expert, nff, rows) = (32usize, 4usize, 64usize, 1usize);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let router_b = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let gate_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
        let up_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
        let down_b = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let y = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: y,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: 2,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::SwigluOai,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: Some(router_b),
            gate_exps_b: Some(gate_b),
            up_exps_b: Some(up_b),
            down_exps_b: Some(down_b),
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });

        let ep = lower_ep_graph(&g, &equal_ep_bands(n_expert, 2).unwrap())
            .expect("gpt-oss biases lower cleanly under EP");
        for rg in &ep.rank_graphs {
            assert_eq!(rg.desc(router_b).numel(), n_expert);
            assert_eq!(rg.desc(gate_b).numel(), (n_expert / 2) * nff);
            assert_eq!(rg.desc(up_b).numel(), (n_expert / 2) * nff);
            assert_eq!(rg.desc(down_b).numel(), (n_expert / 2) * ne);
        }
    }

    /// A single-op graph ending in `Op::MoeFfn` (writing directly to a graph `Output`) keeps its
    /// trailing all-reduce cut without appending an empty tail segment or shadowing the `Output`.
    #[test]
    fn ep_accepts_a_trailing_single_op_moe() {
        let g = moe_graph(false, false, false);
        let y = g.outputs[0];
        let ep = lower_ep_graph(&g, &equal_ep_bands(4, 2).unwrap())
            .expect("single-op trailing MoeFfn must lower cleanly");
        assert_eq!(ep.segments, vec![(1, Some(y))]);
        assert_eq!(ep.segments.last().unwrap().1, Some(y));
        assert!(
            ep.boundary.is_empty(),
            "Output boundary must stay caller-bound rather than shadowed by an internal buffer"
        );
        assert_eq!(ep.lowered.tensors[y.0 as usize].kind, TensorKind::Output);
        assert_eq!(ep.reduce_bytes, 32 * 4);
        assert_eq!(ep.reduce_dtype, DType::F32);
        let seg = crate::multi::segment(&ep.lowered, 0..1);
        assert_eq!(seg.outputs, vec![y]);
    }

    /// A multi-layer graph ending in `Op::MoeFfn` promotes intermediate `Internal` boundaries,
    /// keeps the trailing `Output` caller-bound, and records `Some(dst)` on the final segment.
    #[test]
    fn ep_accepts_a_multi_layer_graph_ending_in_moe() {
        let (ne, n_expert, nff, rows) = (32usize, 4usize, 32usize, 1usize);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let moe1 = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let h = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let y = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        let push_moe = |g: &mut Graph, src: TensorId, dst: TensorId| {
            g.push(Op::MoeFfn {
                x: src,
                router_x: src,
                router,
                gate_exps: gate,
                up_exps: gate,
                down_exps: down,
                in_scale: None,
                down_scale: None,
                fused_gate_up: false,
                dst,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: 1,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act: Activation::Silu,
                gating: MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: None,
                expert_ids: None,
                ungated: false,
                router_ne: 0,
            });
        };
        // Segment 0: op 0 (`MoeFfn` -> `moe1`, promoted Internal boundary)
        push_moe(&mut g, x, moe1);
        // Segment 1: op 1 (`Add` -> `h`), op 2 (trailing `MoeFfn` -> `y`, Output boundary)
        g.push(Op::Add {
            a: x,
            b: moe1,
            dst: h,
            n: (rows * ne) as u32,
        });
        push_moe(&mut g, h, y);

        let ep = lower_ep_graph(&g, &equal_ep_bands(n_expert, 2).unwrap())
            .expect("multi-layer trailing MoeFfn must lower cleanly");
        assert_eq!(ep.segments, vec![(1, Some(moe1)), (3, Some(y))]);
        assert_eq!(ep.segments.last().unwrap().1, Some(y));
        assert_eq!(ep.boundary, vec![moe1]);
        assert_eq!(ep.lowered.tensors[moe1.0 as usize].kind, TensorKind::Input);
        assert_eq!(ep.lowered.tensors[y.0 as usize].kind, TensorKind::Output);
        assert_eq!(ep.reduce_bytes, ne * 4);
        assert_eq!(ep.reduce_dtype, DType::F32);
        assert!(crate::multi::segment(&ep.lowered, 0..1).outputs.is_empty());
        assert_eq!(crate::multi::segment(&ep.lowered, 1..3).outputs, vec![y]);
    }

    #[test]
    fn ep_lowering_rejects_mismatched_boundary_dtypes() {
        let (ne, n_expert, nff, rows) = (32usize, 4usize, 32usize, 1usize);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        // Two MoE outputs with identical byte size (128 B) but different dtypes (F32 vs F16).
        let moe1 = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let moe2 = g.internal(TensorDesc::new(vec![rows, ne * 2], DType::F16));
        let y = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        for (src, dst) in [(x, moe1), (moe1, moe2)] {
            g.push(Op::MoeFfn {
                x: src,
                router_x: src,
                router,
                gate_exps: gate,
                up_exps: gate,
                down_exps: down,
                in_scale: None,
                down_scale: None,
                fused_gate_up: false,
                dst,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: 1,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act: Activation::Silu,
                gating: MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: None,
                expert_ids: None,
                ungated: false,
                router_ne: 0,
            });
        }
        g.push(Op::Copy {
            src: moe2,
            src_off: 0,
            dst: y,
            dst_off: 0,
            n: (rows * ne) as u32,
        });

        let err = lower_ep_graph(&g, &equal_ep_bands(n_expert, 2).unwrap())
            .err()
            .expect("mixed F32/F16 MoE boundaries must fail");
        assert!(
            err.to_string().contains("differ in dtype"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn ep_lowering_accepts_embed_gather_before_moe_and_sample_argmax_after() {
        let (ne, n_expert, nff, vocab) = (32usize, 4usize, 32usize, 64usize);
        let mut g = Graph::new();
        let tok_ids = g.input(TensorDesc::new(vec![1], DType::I32));
        let w_embd = g.weight(TensorDesc::new(vec![vocab, ne], DType::Q8_0));
        let hidden = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let w_lm = g.weight(TensorDesc::new(vec![vocab, ne], DType::F32));
        let moe = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let logits = g.output(TensorDesc::new(vec![1, vocab], DType::F32));
        let u_in = g.input(TensorDesc::new(vec![1], DType::F32));
        let argmax_id = g.output(TensorDesc::new(vec![1], DType::F32));
        let sample_id = g.output(TensorDesc::new(vec![1], DType::F32));

        // Segment 0: EmbedGather -> MoeFfn (cut after op 1)
        g.push(Op::EmbedGather {
            ids: tok_ids,
            table: w_embd,
            dst: hidden,
            rows: 1,
            ne: ne as u32,
            scale: 1.0,
        });
        g.push(Op::MoeFfn {
            x: hidden,
            router_x: hidden,
            router,
            gate_exps: gate,
            up_exps: gate,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: moe,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: 1,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });
        // Segment 1: residual Add -> LM head -> Argmax + Sample
        g.push(Op::Add {
            a: hidden,
            b: moe,
            dst: hidden,
            n: ne as u32,
        });
        g.push(Op::Linear {
            x: hidden,
            weight: w_lm,
            dst: logits,
            m: 1,
            in_f: ne as u32,
            out_f: vocab as u32,
            w_off: 0,
        });
        g.push(Op::Argmax {
            x: logits,
            dst: argmax_id,
            n: vocab as u32,
            rows: 1,
        });
        g.push(Op::Sample {
            x: logits,
            u: u_in,
            dst: sample_id,
            n: vocab as u32,
            top_k: 4,
            temp: 0.8,
            top_p: 0.9,
            min_p: 0.05,
        });

        let lowered = lower_ep_graph(&g, &equal_ep_bands(n_expert, 2).unwrap())
            .expect("EP lowering must accept EmbedGather before MoeFfn and Argmax/Sample after");
        assert_eq!(lowered.segments, vec![(2, Some(moe)), (6, None)]);
        assert_eq!(
            lowered.lowered.tensors[hidden.0 as usize].kind,
            TensorKind::Input
        );
        assert_eq!(
            lowered.lowered.tensors[moe.0 as usize].kind,
            TensorKind::Input
        );
        assert!(lowered.boundary.contains(&hidden));
        assert!(lowered.boundary.contains(&moe));
        assert_eq!(lowered.reduce_bytes, ne * 4);
        assert_eq!(lowered.reduce_dtype, DType::F32);
    }

    #[test]
    fn ep_lowers_asymmetric_bands_and_non_divisible_expert_counts() {
        for (n_expert, bands) in [
            (8usize, vec![(0usize, 6usize), (6, 2)]),
            (8, vec![(0, 5), (5, 3)]),
            (7, vec![(0, 5), (5, 2)]),
        ] {
            let g = moe_graph_n(n_expert, true, true, true);
            let lowered = lower_ep_graph(&g, &bands)
                .unwrap_or_else(|e| panic!("bands={bands:?} should lower cleanly: {e}"));
            assert_eq!(lowered.rank_graphs.len(), bands.len());
            for (r, &(start, count)) in bands.iter().enumerate() {
                let rg = &lowered.rank_graphs[r];
                let Op::MoeFfn {
                    gate_exps,
                    up_exps,
                    down_exps,
                    in_scale,
                    down_scale,
                    ep_band,
                    ..
                } = rg.ops[0]
                else {
                    unreachable!();
                };
                assert_eq!(ep_band, Some((start as u32, count as u32)));
                // ne = 32, nff = 32 -> 1024 elems per expert.
                assert_eq!(rg.desc(gate_exps).numel(), count * 32 * 32);
                assert_eq!(rg.desc(up_exps).numel(), count * 32 * 32);
                assert_eq!(rg.desc(down_exps).numel(), count * 32 * 32);
                assert_eq!(rg.desc(in_scale.unwrap()).numel(), count);
                assert_eq!(rg.desc(down_scale.unwrap()).numel(), count);
            }
        }
    }

    #[test]
    fn ep_rejects_invalid_bands() {
        let g8 = moe_graph_n(8, false, false, true);
        // Empty band (count == 0).
        assert!(lower_ep_graph(&g8, &[(0, 8), (8, 0)]).is_err());
        // Gap between bands.
        assert!(lower_ep_graph(&g8, &[(0, 3), (4, 4)]).is_err());
        // Overlap between bands.
        assert!(lower_ep_graph(&g8, &[(0, 5), (4, 4)]).is_err());
        // Non-zero start.
        assert!(lower_ep_graph(&g8, &[(1, 3), (4, 4)]).is_err());
        // Sum mismatch against graph's n_expert = 8.
        let err = lower_ep_graph(&g8, &[(0, 5), (5, 2)])
            .err()
            .expect("sum 7 != 8 must fail");
        assert!(err.to_string().contains("disagrees"), "unexpected: {err}");
        // equal_ep_bands refuses non-divisible expert count and zero world.
        assert!(equal_ep_bands(7, 2).is_err());
        assert!(equal_ep_bands(8, 0).is_err());
        assert!(equal_ep_bands(0, 2).is_err());
    }

    #[test]
    fn ep_buffer_primary_only_allocates_only_on_rank_0() {
        let buf = EpBuffer::primary_only(Box::new(Len(4096)));
        assert_eq!(buf.len_bytes(), 4096);
        let ep = as_ep(buf.as_ref()).expect("EpBuffer downcast");
        assert!(ep.is_primary_only());
        assert!(ep.has_rank(0));
        assert!(!ep.has_rank(1));
        assert!(ep.on(0).is_ok());
        assert!(ep.on(1).is_err());
    }

    #[test]
    fn primary_offload_alloc_kv_routes_only_to_rank_0() {
        assert!(alloc_is_primary_only(
            EpMode::PrimaryOffload,
            BufferUsage::KvCache
        ));
        assert!(alloc_is_primary_only(
            EpMode::PrimaryOffload,
            BufferUsage::Readback
        ));
        assert!(alloc_is_primary_only(
            EpMode::PrimaryOffload,
            BufferUsage::Staging
        ));
        assert!(alloc_is_primary_only(
            EpMode::PrimaryOffload,
            BufferUsage::Activations
        ));
        assert!(!alloc_is_primary_only(
            EpMode::PrimaryOffload,
            BufferUsage::Weights
        ));
        assert!(!alloc_is_primary_only(
            EpMode::Symmetric,
            BufferUsage::KvCache
        ));
    }

    #[test]
    fn primary_offload_lowering_emits_only_moe_ops_on_offload_ranks() {
        let (ne, n_expert, nff, vocab, nh, nkv, hd) =
            (32usize, 8usize, 32usize, 64usize, 2usize, 1usize, 16usize);
        let mut g = Graph::new();
        let tok_ids = g.input(TensorDesc::new(vec![1], DType::I32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let w_embd = g.weight(TensorDesc::new(vec![vocab, ne], DType::Q8_0));
        let w_norm = g.weight(TensorDesc::new(vec![ne], DType::F32));
        let w_qnorm = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![4 * nkv * hd], DType::F16));
        let v_cache = g.input(TensorDesc::new(vec![4 * nkv * hd], DType::F16));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let w_lm = g.weight(TensorDesc::new(vec![vocab, ne], DType::F32));
        let u_in = g.input(TensorDesc::new(vec![1], DType::F32));

        let hidden = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let normed = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let qa = g.internal(TensorDesc::new(vec![1, nh * hd], DType::F32));
        let ao = g.internal(TensorDesc::new(vec![1, nh * hd], DType::F32));
        let moe = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let logits = g.output(TensorDesc::new(vec![1, vocab], DType::F32));
        let argmax_id = g.output(TensorDesc::new(vec![1], DType::F32));
        let sample_id = g.output(TensorDesc::new(vec![1], DType::F32));

        g.push(Op::EmbedGather {
            ids: tok_ids,
            table: w_embd,
            dst: hidden,
            rows: 1,
            ne: ne as u32,
            scale: 1.0,
        });
        g.push(Op::RmsNorm {
            x: hidden,
            weight: w_norm,
            dst: normed,
            rows: 1,
            dim: ne as u32,
            eps: 1e-6,
        });
        g.push(Op::QkNormRope {
            x: normed,
            weight: w_qnorm,
            positions: pos,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache,
            v_cache,
            dst: ao,
            rows: 1,
            kv_len: 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: infr_core::graph::AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Add {
            a: hidden,
            b: ao,
            dst: hidden,
            n: ne as u32,
        });
        g.push(Op::RmsNorm {
            x: hidden,
            weight: w_norm,
            dst: normed,
            rows: 1,
            dim: ne as u32,
            eps: 1e-6,
        });
        g.push(Op::MoeFfn {
            x: normed,
            router_x: normed,
            router,
            gate_exps: gate,
            up_exps: gate,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: moe,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: 2,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });
        g.push(Op::Add {
            a: hidden,
            b: moe,
            dst: hidden,
            n: ne as u32,
        });
        g.push(Op::Linear {
            x: hidden,
            weight: w_lm,
            dst: logits,
            m: 1,
            in_f: ne as u32,
            out_f: vocab as u32,
            w_off: 0,
        });
        g.push(Op::Argmax {
            x: logits,
            dst: argmax_id,
            n: vocab as u32,
            rows: 1,
        });
        g.push(Op::Sample {
            x: logits,
            u: u_in,
            dst: sample_id,
            n: vocab as u32,
            top_k: 4,
            temp: 0.8,
            top_p: 0.9,
            min_p: 0.05,
        });

        let bands = vec![(0usize, 6usize), (6, 2)];
        let lowered = lower_ep_primary_offload(&g, &bands)
            .expect("primary-offload lowering must accept full transformer MoE graph");

        // Segments: PrimaryOnly(0..6), Moe(op 6), PrimaryOnly(7..11).
        assert_eq!(lowered.segments.len(), 3);
        assert_eq!(
            lowered.segments[0],
            PrimarySegmentSpec::PrimaryOnly { lo: 0, hi: 6 }
        );
        assert_eq!(
            lowered.segments[1],
            PrimarySegmentSpec::Moe {
                op_idx: 6,
                moe_idx: 0,
                inputs: vec![normed],
                dst: moe,
            }
        );
        assert_eq!(
            lowered.segments[2],
            PrimarySegmentSpec::PrimaryOnly { lo: 7, hi: 11 }
        );

        // Offload rank 1 compiles ONLY a single-op Op::MoeFfn graph: zero attention, KV, norm,
        // embedding, add, LM-head, argmax, or sample ops!
        assert_eq!(lowered.offload_segments.len(), 1);
        assert_eq!(lowered.offload_segments[0].len(), 1);
        let offload_g = &lowered.offload_segments[0][0];
        assert_eq!(offload_g.ops.len(), 1);
        let Op::MoeFfn {
            ep_band,
            gate_exps,
            down_exps,
            ..
        } = offload_g.ops[0]
        else {
            panic!("offload rank must contain only Op::MoeFfn");
        };
        assert_eq!(ep_band, Some((6, 2)));
        assert_eq!(offload_g.desc(gate_exps).numel(), 2 * nff * ne);
        assert_eq!(offload_g.desc(down_exps).numel(), 2 * ne * nff);

        // Rank 0's graph keeps its [0..6) band and promotes cross-cut internal tensors.
        let Op::MoeFfn {
            ep_band: primary_band,
            ..
        } = lowered.primary_graph.ops[6]
        else {
            unreachable!();
        };
        assert_eq!(primary_band, Some((0, 6)));
        assert!(lowered.primary_boundary.contains(&hidden));
        assert!(lowered.primary_boundary.contains(&normed));
        assert!(lowered.primary_boundary.contains(&moe));
        assert_eq!(lowered.offload_input_tids, vec![normed]);
    }

    #[test]
    fn primary_offload_lowering_dispatches_distinct_router_x_and_supports_trailing_moe() {
        let (ne, n_expert, nff) = (32usize, 8usize, 32usize);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let rx = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let y = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: rx,
            router,
            gate_exps: gate,
            up_exps: gate,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: y,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: 2,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });

        let lowered = lower_ep_primary_offload(&g, &[(0, 6), (6, 2)])
            .expect("trailing MoeFfn with distinct router_x must lower cleanly");
        assert_eq!(
            lowered.segments,
            vec![PrimarySegmentSpec::Moe {
                op_idx: 0,
                moe_idx: 0,
                inputs: vec![x, rx],
                dst: y,
            }]
        );
        assert_eq!(lowered.offload_input_tids, vec![x, rx]);
        assert!(lowered.primary_boundary.is_empty());
        assert_eq!(lowered.offload_segments[0][0].ops.len(), 1);
    }

    #[test]
    fn primary_offload_capabilities_preserve_discrete_rank_0_without_clamping_to_igpu() {
        let discrete_rank0 = Capabilities {
            integrated: false,
            compute_units: 96,
            default_ubatch: Some(1024),
            max_shared_memory_bytes: 65536,
            unified_memory: false,
            kv_swa_ring: true,
            i8_dot: true,
            decode_replay: true,
            embed_gather: true,
            gpu_sample: true,
            combined_gu: true,
            exl3: infr_core::Exl3Weights::DenseF16Unpadded,
            ..Default::default()
        };
        let igpu_with_dot = Capabilities {
            integrated: true,
            compute_units: 2,
            default_ubatch: Some(128),
            max_shared_memory_bytes: 32768,
            unified_memory: true,
            i8_dot: true,
            decode_replay: false,
            embed_gather: false,
            gpu_sample: false,
            combined_gu: false,
            ..Default::default()
        };
        let c = crate::multi::sanitize_primary_offload_capabilities(
            [discrete_rank0.clone(), igpu_with_dot.clone()].into_iter(),
        );
        assert!(
            !c.integrated,
            "primary-offload must not mark discrete rank 0 as integrated"
        );
        assert_eq!(c.compute_units, 96);
        assert_eq!(
            c.default_ubatch,
            Some(1024),
            "primary-offload must preserve rank 0's discrete default_ubatch"
        );
        assert!(c.i8_dot);
        assert!(c.decode_replay && c.embed_gather && c.gpu_sample && c.combined_gu);
        assert_eq!(c.exl3, infr_core::Exl3Weights::Refused);

        // When an offload rank lacks `i8_dot`, `i8_dot` is intersected to `false` while rank 0's
        // discrete `default_ubatch`, `integrated`, `compute_units`, and fast-path flags stay intact.
        let igpu_no_dot = Capabilities {
            i8_dot: false,
            ..igpu_with_dot
        };
        let c_no_dot = crate::multi::sanitize_primary_offload_capabilities(
            [discrete_rank0, igpu_no_dot].into_iter(),
        );
        assert!(
            !c_no_dot.i8_dot,
            "primary-offload must intersect i8_dot across offload ranks"
        );
        assert!(!c_no_dot.integrated);
        assert_eq!(c_no_dot.compute_units, 96);
        assert_eq!(c_no_dot.default_ubatch, Some(1024));
        assert!(
            c_no_dot.decode_replay
                && c_no_dot.embed_gather
                && c_no_dot.gpu_sample
                && c_no_dot.combined_gu
        );
    }
}
