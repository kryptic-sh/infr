//! The compute backend seam — the ONLY device-aware trait. Everything above is generic over it.
//!
//! Object-safe on purpose so the engine can hold `Arc<dyn Backend>` and stay blind to whether
//! Vulkan / CPU / Metal is underneath. See docs/architecture.md.
//!
//! ## Execution model
//!
//! 1. The model builds a [`Graph`] (op-list) once per forward *shape* and `compile`s it to a
//!    [`Plan`] (pipelines, buffer-size planning, recorded command buffer for Vulkan).
//! 2. The model owns long-lived buffers (weights, KV cache) and per-step input/output buffers,
//!    and binds them to the graph's `Input`/`Weight`/`Output` handles via [`Bindings`].
//! 3. `execute(plan, bindings)` allocates the graph's `Internal` scratch, runs the ops, and
//!    writes results into the bound `Output` buffers. `Internal`/`Output` scratch is transient.

use crate::error::{Error, Result};
use crate::graph::{Activation, Graph};
use crate::tensor::{DType, TensorId};

mod bench;
pub use bench::{BenchReport, BenchSegments, run_segmented};
mod capabilities;
pub use capabilities::{COOPMAT_TILE_8, COOPMAT_TILE_16, Capabilities, Exl3Weights};
mod kv;
pub use kv::{KvAllocCost, KvRowAlign};
mod memory;
pub use memory::{DeviceMemory, PagedMoeLayer};
mod segment;
pub use segment::{InFlight, MAX_INFLIGHT, SegmentCut, SegmentLimits, segment_cut};
mod submit;
pub use submit::{
    SUBMIT_BUDGET_NS, SUBMIT_DANGER_NS, initial_submit_dispatch_cap, integrated_ubatch_rows,
    submit_cap_from_measurement,
};

/// Largest `top_k` the GPU stochastic sampler (`sample_topk`) handles; above this the caller
/// samples on the host.
pub const SAMPLE_KMAX: usize = 64;

/// Bounds-check a [`Backend::copy_buffer`] prefix request: the copied prefix (`bytes`) must fit
/// inside the source buffer (`src_len`). Returns a `Backend` error rather than letting a downstream
/// slice/download panic on an oversize `bytes`.
pub fn check_copy_bytes(bytes: usize, src_len: usize) -> Result<()> {
    if bytes > src_len {
        return Err(Error::backend(format!(
            "copy_buffer: requested prefix of {bytes} bytes exceeds source buffer of {src_len} bytes"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferUsage {
    Weights,
    Activations,
    /// Persistent per-layer, per-side KV cache buffers (`kbufs`/`vbufs` and their forks/
    /// checkpoints/MTP-draft twins) — and, on qwen35, the DeltaNet conv/S recurrent-state buffers
    /// that repurpose the same slots. Distinct from `Activations` so a backend can treat these
    /// long-lived buffers apart: Vulkan gives each a device address (see `Buffer::device_addr`) and
    /// a dedicated allocation, and may place it in host RAM when VRAM runs short (`kv.overflow`). A
    /// backend that does none of this (CPU, Metal) treats it like `Activations`.
    KvCache,
    /// Host→device staging (host-visible, mapped): `upload` is a direct memcpy.
    Staging,
    /// Device→host readback (host-visible, mapped): `download` is a direct memcpy.
    Readback,
    /// Weights pinned in HOST memory but device-readable (GTT) — the MoE auto-fit's offloaded
    /// expert banks. On ReBAR systems `Staging` (CpuToGpu) lands in device-local host-visible
    /// VRAM, which defeats offloading; this class guarantees system RAM. The GPU reads it over
    /// the bus. Backends without the distinction (CPU, unified-memory Metal) treat it as Weights.
    HostWeights,
}

/// RAII scope for a weight-load progress display (see [`Backend::weight_progress`]). Purely a
/// lifetime marker: constructing it starts the display, dropping it finishes/clears it.
pub trait ProgressScope: Send {}

/// Opaque device-memory handle owned by a backend.
pub trait Buffer: Send + Sync {
    /// The LOGICAL extent of the tensor this buffer holds — the byte count the model asked for —
    /// NOT a per-device shard of it. A multi-device wrapper that splits one logical buffer across
    /// `W` devices (`infr-vulkan`'s `TpBuffer` of kind `Kv`/`Weight`) must report the SUM over its
    /// per-rank buffers and shard byte counts at its own `alloc`/`copy_buffer` boundary, exactly
    /// once. The rule exists because backend-agnostic callers mix the two sources: `SeamKv`'s MTP
    /// checkpoint sizes an alloc from `len_bytes()` while `seed_from` derives its copy length from
    /// the model config. Were `len_bytes()` the per-rank size, the first would double-shard
    /// (`full/W²` buffers) and the second would not shard at all (a `W`-fold overrun).
    fn len_bytes(&self) -> usize;
    /// Downcast hook so a backend can recover its concrete buffer type from a `&dyn Buffer`
    /// bound by the model (every buffer a backend sees was allocated by itself).
    fn as_any(&self) -> &dyn std::any::Any;
    /// `Some(addr)` when a shader can read this buffer by its 64-bit device address `addr`: on
    /// Vulkan a weight, which is a sub-range of an arena block, and a KV cache buffer. A big matmul
    /// weight is read through its address by a `-DSTREAMED` shader twin instead of a descriptor
    /// bind — required once the tensor's range would exceed `maxStorageBufferRange`/4 GiB, and the
    /// preferred path for the big matmul families regardless. A weight with no streamed twin (a
    /// norm gamma, bias, or rope table) is instead BOUND as a descriptor: the bind must cover only
    /// this tensor's own `(sub_offset, range)`, never `(0, WHOLE_SIZE)` — a `WHOLE_SIZE` bind
    /// describes the WHOLE arena block, not this tensor's byte range within it (see `infr-vulkan`'s
    /// `Recorder::vkb`, the sole choke point that builds such binds correctly). `None` (the
    /// default) for a buffer the backend gave no address.
    fn device_addr(&self) -> Option<u64> {
        None
    }
}

/// A compiled, ready-to-run graph (pipelines + command buffers for Vulkan, an op schedule for CPU).
pub trait Plan: Send + Sync {
    /// Downcast hook so a backend can recover its concrete plan type from a `&dyn Plan`.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The trivial [`Plan`]: it just carries a clone of the [`Graph`], for a backend that re-walks the
/// ops every `execute` (CPU, Metal), so "compiling" is only storing the graph. Such a backend's
/// `compile` returns [`GraphPlan::boxed`]; its `execute` recovers the graph via
/// `plan.as_any().downcast_ref::<GraphPlan>()`.
pub struct GraphPlan {
    pub graph: crate::graph::Graph,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl GraphPlan {
    pub fn boxed(graph: &crate::graph::Graph) -> Box<dyn Plan> {
        Box::new(Self {
            graph: graph.clone(),
        })
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Plan for GraphPlan {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Binds a [`Graph`]'s `Input`/`Weight`/`Output` handles to concrete backend buffers for one
/// `execute`. The model holds the buffers; this only borrows them, so re-binding per step is cheap
/// and the graph/plan is reused across steps without recompilation.
///
/// Backed by a `Vec` indexed by `TensorId.0` (a DENSE `u32` handle into one graph's tensor list),
/// not a `HashMap` — `bind`/`get` are then hash-free O(1), which matters because decode rebinds
/// every step. `bind`/`get` behave as a map's: `get` on an unbound (or never-grown-to) id returns
/// `None`, and re-binding an id overwrites.
#[derive(Default)]
pub struct Bindings<'a> {
    /// `slots[id.0] = Some(buf)` for a bound handle, `None` for unbound. Grows on demand to the
    /// highest id bound (bounded by the graph's tensor count).
    slots: Vec<Option<&'a dyn Buffer>>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Bindings<'a> {
    pub fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// Bind a graph handle to a buffer the model owns.
    pub fn bind(&mut self, id: TensorId, buf: &'a dyn Buffer) -> &mut Self {
        let i = id.0 as usize;
        if i >= self.slots.len() {
            self.slots.resize(i + 1, None);
        }
        self.slots[i] = Some(buf);
        self
    }

    /// Look up a bound buffer (backend uses this while executing).
    pub fn get(&self, id: TensorId) -> Option<&'a dyn Buffer> {
        self.slots.get(id.0 as usize).copied().flatten()
    }
}

/// One routed layer's expert GEMM inputs: the facts a backend's batched fp32 K-quant MoE expert
/// GEMM gate reads about an `Op::MoeFfn` (see [`Backend::moe_experts_kq_fma`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeExpertGemm {
    /// The gate bank's dtype: `ffn_gate_exps`, or the up bank an `ungated` layer runs alone.
    pub gate_dtype: DType,
    /// The up bank's dtype: `ffn_up_exps`, or the fused `ffn_gate_up_exps` bank.
    pub up_dtype: DType,
    /// The down bank's dtype: `ffn_down_exps`.
    pub down_dtype: DType,
    /// The expert FFN's activation (`Config::ffn_act`).
    pub act: Activation,
    /// Gate and up are one GEMM of twice `nff` (`Op::MoeFfn::fused_gate_up`).
    pub fused_gate_up: bool,
    /// No gate bank: the up bank runs alone (`Op::MoeFfn::ungated`).
    pub ungated: bool,
    /// The expert-row width of the banks (the `Op::MoeFfn`'s `ne`).
    pub ne: usize,
    /// Per-expert FFN width (the `Op::MoeFfn`'s `n_ff_exp`).
    pub nff: usize,
    /// The rows the question is about.
    pub rows: usize,
}

impl MoeExpertGemm {
    /// The width of the gate/up expert GEMM: twice `nff` when the two are one fused bank, else
    /// `nff`.
    pub fn gate_up_width(&self) -> usize {
        if self.fused_gate_up {
            2 * self.nff
        } else {
            self.nff
        }
    }
}

/// A compute device. Implementations: `infr-vulkan`, `infr-cpu`, `infr-metal`.
pub trait Backend: Send + Sync {
    fn name(&self) -> &str;
    fn capabilities(&self) -> Capabilities;

    /// Whether this backend asks the runner for a block-diffusion canvas step's norm and
    /// self-conditioning in its graph, which its own kind would not get: an emulated CPU
    /// reference of a run that had them there asks, so that the two run the same graph. Vulkan
    /// and Metal answer `false`, since the runner builds them into their graphs unasked.
    fn asks_canvas_in_graph(&self) -> bool {
        false
    }

    /// Whether this backend's `Op::EbSample` writes the optional `dst_max`/`dst_z` outputs.
    /// Defaults to `true` — a backend whose sampler writes no statistics overrides it to `false`,
    /// and wrappers forward their inner backend's answer.
    fn eb_sample_stats(&self) -> bool {
        true
    }

    /// Whether this backend runs DiffusionGemma's dense in-graph self-conditioning softmax and
    /// its `sc_embT` projection as one [`Op::SoftmaxLinear`](crate::graph::Op::SoftmaxLinear) for
    /// a `rows`-row canvas of `vocab` logits into `ne` dims: the softmax applied to the GEMM's
    /// operand as it loads it, normalised by the previous step's `Op::EbSample` row `max` and `Z`.
    /// `false` (the default, and every backend whose own kind would not run the fused path) keeps
    /// the separate `Op::Softmax` and `Op::Linear`. An emulated CPU reference answers as the run
    /// it emulates did (`GraphShape::sc_softmax_linear`), so the two build the same graph.
    fn sc_softmax_linear(&self, rows: usize, vocab: usize, ne: usize) -> bool {
        let _ = (rows, vocab, ne);
        false
    }

    /// Whether this backend builds DiffusionGemma's transposed f16 `sc_embT` weight from a
    /// resident `token_embd` table of `dtype` on the device ([`Self::build_sc_embt`]). Where it
    /// does, the session start gathers the canvas rows in its graph and builds that weight on the
    /// device, so the host f32 table is never materialized; `false` (the default, Metal's today)
    /// keeps the host build and the host gather, which give the same values. An emulated CPU
    /// reference answers as the run it emulates did (`GraphShape::embed_transpose`), so the two
    /// build the same graph.
    fn embed_transpose(&self, dtype: crate::DType, ne: usize, vocab: usize) -> bool {
        let _ = (dtype, ne, vocab);
        false
    }

    /// Build [`Self::embed_transpose`]'s device path: dequantize the resident `table` (`[vocab,
    /// ne]` elements of `dtype`) and transpose it into `dst` (`[ne, vocab]`, f16).
    ///
    /// # Errors
    ///
    /// When the table's geometry is refused
    /// ([`check_embed_transpose`](crate::graph::check_embed_transpose)), the dtype has no kernel,
    /// or the dispatch fails. Never called where [`Self::embed_transpose`] answered `false`.
    fn build_sc_embt(
        &self,
        table: &dyn Buffer,
        dtype: crate::DType,
        dst: &dyn Buffer,
        ne: usize,
        vocab: usize,
    ) -> crate::Result<()> {
        let _ = (table, dtype, dst, ne, vocab);
        Err(crate::Error::Backend(
            "build_sc_embt: this backend has no device embed transpose".into(),
        ))
    }

    /// Whether this backend runs DiffusionGemma's entropy-bound canvas step — the acceptance
    /// (entropy order and cumulative bound), the renoise choice, the canvas update and the
    /// adaptive stop test — in its own kernel ([`Self::canvas_step`]) for a `rows`-row canvas,
    /// so the step loop needs no host round trip for them.
    ///
    /// `false` by default (the host loop, `diffusion.rs`'s `denoise_block`). Vulkan answers `true`
    /// where the device has `shaderFloat64` (the bound sums in f64 with the host's own operation
    /// sequence) and `rows` is within the kernel's
    /// [`MAX_ROWS`](crate::eb_step::MAX_ROWS); the CPU executes the reference over the same
    /// buffers, so an emulated session can run the device loop; Metal has no f64 and keeps the
    /// host step. `infr-llama`'s `device_step_loop` gates the loop further on the experimental
    /// `kernels.exp_device_step_loop` knob, off by default.
    fn device_canvas_step(&self, rows: usize) -> bool {
        let _ = rows;
        false
    }

    /// Run [`Self::device_canvas_step`]'s kernel: one entropy-bound canvas step over `bufs`,
    /// writing the next canvas, the accepted mask and the state words (see
    /// [`crate::eb_step::CanvasStepBufs`] for the layout and [`crate::eb_step`] for the
    /// arithmetic it must reproduce).
    ///
    /// # Errors
    ///
    /// When the canvas is refused (`rows` outside `1..=MAX_ROWS`, the lengths the buffers carry)
    /// or the dispatch fails. Never called where [`Self::device_canvas_step`] answered `false`.
    fn canvas_step(
        &self,
        _bufs: &crate::eb_step::CanvasStepBufs<'_>,
        _params: &crate::eb_step::StepParams,
    ) -> crate::Result<()> {
        Err(crate::Error::Backend(
            "canvas_step: this backend has no device canvas step".into(),
        ))
    }

    /// Whether this backend's batched and paged MoE expert GEMMs may run on the packed int8 dot —
    /// the Vulkan tuning parameter `moe.int8_experts`, which is on by default.
    ///
    /// `None` for a backend with no tuning layer (the CPU and Metal backends), which every caller
    /// reads as the parameter's default, on. A wrapper over several devices answers conservatively:
    /// `Some(false)` when any of its ranks would keep the small-batch expert path, since one such
    /// rank bounds the chunk the whole world may prefill.
    ///
    /// The seam's prefill chunk cap is why this exists: it decides from `Capabilities` alone, and
    /// the switch narrows the same `caps.i8_dot` fact the chunk depends on — a model whose batched
    /// expert GEMMs are off must be held to the small-batch path's measured chunk exactly as one on
    /// a device without the dot.
    fn moe_experts_int8(&self) -> Option<bool> {
        None
    }

    /// Whether this backend's batched fp32 K-quant MoE expert GEMM (`gemm.kq_fma` on Vulkan) serves
    /// one routed layer's `Op::MoeFfn`, whose expert banks, activation, shape and rows are `gemm`.
    ///
    /// `None` for a backend with no tuning layer (the CPU and Metal backends), which every caller
    /// reads as "no such arm": the seam's prefill chunk cap
    /// ([`crate::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS`]) then stands, as it does where the parameter
    /// is off. A wrapper over several devices answers conservatively: `Some(false)` when any of
    /// its ranks would not serve the layer from that arm.
    ///
    /// The seam's prefill chunk cap reads this beside [`Self::moe_experts_int8`]: the cap bounds
    /// chunks the small-m expert path would run, and this arm serves them at any height.
    fn moe_experts_kq_fma(&self, gemm: &MoeExpertGemm) -> Option<bool> {
        let _ = gemm;
        None
    }

    /// Whether this backend executes its forward passes through the planned activation arena
    /// (the Vulkan tuning parameter `memory.act_arena`), so placement sizes the activation
    /// reserve against the arena's peak rather than separate per-tensor buffers. Defaults to
    /// `false` for backends without a planned activation arena (CPU, Metal, and multi-device
    /// wrappers).
    fn act_arena(&self) -> bool {
        false
    }

    /// Whether a session on this backend can allocate attention scratch that grows with the
    /// context depth as the non-flash score tile does, so placement prices that tile. Defaults to
    /// `true`, which only over-reserves: the CPU and Metal backends and multi-device wrappers keep
    /// it. The Vulkan backend answers `false` where no route of it can take such scratch.
    fn attn_score_tile(&self) -> bool {
        true
    }

    /// Whether this backend routes `head_dim == 256` causal non-sliding-window attention through
    /// FlashAttention-2 (`attn_flash.hd256` with enough shared memory and 16x16x16 f16 coopmat),
    /// so `nonfa_s` score tiles are never allocated for that shape. Defaults to `false`.
    fn attn_flash_hd256(&self) -> bool {
        false
    }

    /// Whether this backend's `Op::Mla` accepts native `Q8_0` `wk_b`/`wv_b` matrices for a layer
    /// with the given shape (`n_head`, `kv_lora_rank`, `qk_nope_dim`, `v_head_dim`), rather than
    /// requiring the loader to widen them to `f32`.
    ///
    /// Defaults to `false` (widen to `f32`, which `mla.comp` and Metal's `mla_f16kv` read).
    /// Vulkan answers `true` when `mla.route` is `three_step` or `flash` and the device and shape
    /// satisfy the three-step lowering's static gates. CPU answers `true` because its interpreter
    /// reads quantized weights on demand without a widened copy. Multi-device wrappers answer
    /// `true` only when every rank does.
    fn mla_native_q8_weights(
        &self,
        _n_head: u32,
        _kv_lora_rank: u32,
        _qk_nope_dim: u32,
        _v_head_dim: u32,
    ) -> bool {
        false
    }

    /// The device memory this backend manages ([`DeviceMemory`]): `Some` for a backend with a room
    /// of its own, which only the Vulkan backend has. `None` leaves every caller on its estimate.
    /// A wrapper over several devices answers `None`: it must neither forward one rank's memory
    /// nor merge several. Required, so that no backend loses every hook by saying nothing.
    fn memory(&self) -> Option<&dyn DeviceMemory>;

    // ---- memory ----
    /// Allocate a buffer of `bytes`, **guaranteed zero-initialized** (calloc semantics). This is the
    /// safe default: code that reads a buffer before fully writing it (accumulators, recurrent state,
    /// KV caches, padding rows) behaves identically on every backend. GPU backends return recycled,
    /// uninitialized VRAM otherwise, so relying on implicit zeroing is a silent CPU-works/GPU-garbage
    /// trap — always `alloc` unless you can prove every element is written before it's read.
    fn alloc(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>>;
    /// Allocate a zero-initialized [`BufferUsage::KvCache`] buffer belonging to transformer `layer`.
    ///
    /// Backends that place every layer on the same device (CPU, Metal, single-device Vulkan, TP,
    /// EP) ignore `layer` and forward to [`alloc`](Self::alloc) with [`BufferUsage::KvCache`].
    /// Layer-split backends (`PipelineBackend`) use `layer` to place the buffer on the stage that
    /// owns that layer, so multiple KV sets (slot forks, recurrent checkpoints, depth snapshots)
    /// can allocate for any layer in any order.
    fn alloc_kv(&self, bytes: usize, _layer: usize) -> Result<Box<dyn Buffer>> {
        self.alloc(bytes, BufferUsage::KvCache)
    }
    /// Allocate WITHOUT zero-initialization — an explicit opt-out for hot buffers whose full extent is
    /// provably written before any read (e.g. weights, which are immediately uploaded). Faster (skips
    /// the zero-fill) but UNSAFE if misused. In debug builds the returned memory is POISONED (filled
    /// with a non-zero pattern) so a read-before-write surfaces loudly in tests instead of silently
    /// working on CPU. The default forwards to [`alloc`](Self::alloc) (safe); backends override for
    /// the perf win.
    fn alloc_uninit(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        self.alloc(bytes, usage)
    }
    /// Attempt to import a read-only host weight mapping directly as a zero-copy device buffer
    /// (for example via `VK_EXT_external_memory_host` under Vulkan `memory.placement=system`).
    ///
    /// Returns `Ok(Some(buf))` when the backend imported `bytes` in place (retaining the `Arc`
    /// for the buffer's lifetime), or `Ok(None)` when the backend, driver, alignment, or memory
    /// limits do not permit importing this mapping and the caller should fall back to allocating
    /// and uploading normally. Default returns `Ok(None)`.
    fn import_weight(
        &self,
        _bytes: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>,
    ) -> Result<Option<Box<dyn Buffer>>> {
        Ok(None)
    }
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()>;
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()>;
    /// Emit the one-shot KV-cache placement summary for a VRAM-first spill backend (the Vulkan
    /// `INFR_KV_OVERFLOW` path): how many `BufferUsage::KvCache` buffers landed in device-local VRAM
    /// vs spilled to system RAM. The runner calls this ONCE, right after the per-layer KV allocation
    /// loop, so the user sees the resident/spilled split. Default no-op (backends without host spill,
    /// or with the flag off, print nothing).
    fn kv_overflow_report(&self) {}
    /// Open a weight-load progress scope: while the returned guard lives, this backend's weight
    /// allocations (`BufferUsage::Weights`/`HostWeights`) advance a visible progress display;
    /// dropping the guard finishes and clears it. The ticking lives in each backend's `alloc`, so
    /// no loader can forget a tensor — a loader only opens the scope around its upload loop.
    /// Backends without a display (the CPU interpreter has no backend upload phase) keep this
    /// default no-op scope.
    fn weight_progress(&self, _total_bytes: Option<u64>) -> Box<dyn ProgressScope> {
        struct NoProgress;
        impl ProgressScope for NoProgress {}
        Box::new(NoProgress)
    }
    /// Copy the first `bytes` of `src` into the start of `dst` (both buffers this backend's).
    /// The KV prefix-sharing primitive: a new chat slot seeds its cache from another slot's
    /// common prefix instead of re-prefilling it. Default is a host bounce (download ONLY the
    /// prefix, then upload it) — correct everywhere; backends override with a device-side copy.
    /// Errors (rather than panics) if `bytes` exceeds `src`'s length.
    fn copy_buffer(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) -> Result<()> {
        check_copy_bytes(bytes, src.len_bytes())?;
        // Only the prefix crosses the bus — NOT the whole (potentially `max_ctx`) `src` buffer.
        let mut tmp = vec![0u8; bytes];
        self.download(src, &mut tmp)?;
        self.upload(dst, &tmp)
    }
    /// Copy the first `elems` elements of one KV cache side, a cache of `_cap` elements stored as
    /// `dtype`, from `src` into `dst` (same geometry), so they decode in `dst` as they do in `src`
    /// — the KV prefix-sharing seed. The default is the byte prefix [`copy_buffer`](Self::copy_buffer)
    /// of [`kv_fmt_bytes`](crate::budget::kv_fmt_bytes), right for every layout that stores the
    /// elements (or their GGUF blocks) in order. A backend whose cache layout puts part of a row
    /// elsewhere overrides this; `_cap` is what locates that part.
    fn copy_kv_prefix(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dtype: crate::tensor::DType,
        elems: usize,
        _cap: usize,
    ) -> Result<()> {
        self.copy_buffer(src, dst, crate::budget::kv_fmt_bytes(dtype, elems))
    }

    // ---- execution (compile once per shape, execute per token/step) ----
    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>>;
    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()>;
    /// Chained decode: run the record-once decode plan `n` times in ONE submission, the sampled
    /// token id flowing device-side from each iteration's `Op::Argmax`/`Op::Sample` into the next
    /// iteration's `Op::EmbedGather` — the caller MUST have bound the sampler output and the
    /// embed-gather ids input to the SAME buffer, seeded with the first token to feed. Returns
    /// the `n` sampled ids, or `None` when this backend/plan can't chain (the caller falls back
    /// to per-token `execute`). Positions/params self-advance (a chaining backend implies the
    /// device-side pos increment).
    ///
    /// `None` means no step ran: the caller feeds the same position again, which a step that did
    /// run would make a second advance of any recurrent state. A backend that stops after running
    /// some steps returns the ids of those it ran instead, fewer than `n`.
    fn execute_chain(
        &self,
        _plan: &dyn Plan,
        _bindings: &Bindings,
        _n: usize,
    ) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }

    /// The longest chain [`Backend::execute_chain`] may be asked for on this device.
    ///
    /// A chain is ONE submit carrying `n` back-to-back decode steps, and a GPU's hang watchdog is
    /// armed per SUBMIT — so on a slow device an unbounded chain is a device-lost waiting to
    /// happen (on the surveyed 2-CU integrated part a decode step is ~213 ms, so the default chain
    /// of 8 would be ~1.7 s in a single command buffer, against a device that kills a job at
    /// ~2.06 s).
    ///
    /// The CALLER clamps with this before it commits to `n`. That is the bound the whole device
    /// has; one that depends on the chain's own KV cache is applied by the backend, which may
    /// decline the chain or return fewer ids (see [`Backend::execute_chain`]); the runner advances
    /// its sampling stream by the ids returned, so neither moves a seeded run's tokens. Default
    /// `usize::MAX`: no bound (every backend whose forward is nowhere near a watchdog, which is all
    /// of them except a slow iGPU).
    fn max_decode_chain(&self) -> usize {
        usize::MAX
    }

    /// Does `plan`, executed once per token with the bound positions advanced, decode each
    /// position correctly? `plan` was compiled from a graph built for record-once decode replay
    /// ([`Graph::replay_only`]): positions and KV lengths baked for the first token, the one plan
    /// executed for every later token with `bindings` and only the bound positions changing.
    ///
    /// `true` is a promise about the result, not about the mechanism: the backend may replay a
    /// recorded tape, or walk the plan statically taking every position and length from live
    /// state rather than from the graph. `false` means neither holds, and the caller must build
    /// and compile a graph per token instead; executing the plan anyway is an error
    /// ([`Graph::replay_only`]).
    ///
    /// This is the backend's own decision, read off the compiled plan, so callers do not have to
    /// keep a copy of the backend's rules. Asked once, right after `compile`, with the bindings
    /// every later execute will use.
    ///
    /// Default `false`, the answer that is right for every backend that reads the baked positions
    /// (the CPU interpreter). A backend that can honour the contract overrides it; one that sets
    /// [`Capabilities::decode_replay`] and forgets to costs itself the fast decode path, never the
    /// right answer, where a default of `true` would turn the same omission into every token
    /// decoded at the baked position.
    fn decode_replay_ready(&self, _plan: &dyn Plan, _bindings: &Bindings) -> bool {
        false
    }

    fn sync(&self) -> Result<()>;

    /// Mark the forwards recorded from now on as part of `phase`, for a backend that reports what
    /// each dispatch computed in ([`crate::precision`]). Ignored by default. The phase is backend
    /// state that stays until the next call: the dense runner calls it before the batched prefill,
    /// before the per-token forwards and around a canvas denoise step (which it leaves in
    /// [`Phase::Decode`](crate::precision::Phase::Decode)), and nothing else does, so a forward
    /// recorded on another path (an MTP verify, a speculative draft) is filed under whichever
    /// phase was set last.
    fn op_phase(&self, _phase: crate::precision::Phase) {}

    /// Whether the currently loaded model is running any MoE expert layer through a paged VRAM
    /// cache (an expert bank too big to keep fully resident — see `infr_vulkan::pager::GpuPager`).
    /// Paged execution needs a host readback of the router's chosen expert ids BETWEEN a layer's
    /// GEMV stages (to resolve/upload cache misses before the id-indexed GEMV reads them), which a
    /// cached record-once decode replay can't express (the whole point of replay is recording
    /// every position-dependent op ONCE with no host round-trip in between). The seam's decode-loop
    /// gate and the Vulkan adapter's own `execute`/`execute_chain` both check this and force the
    /// per-execute static path instead — see `infr_vulkan::adapter::execute`'s doc.
    /// `false` for every backend but Vulkan, and for Vulkan whenever no paged model is loaded (the
    /// overwhelming common case: MoE experts that fit VRAM are fully resident with zero change).
    fn moe_paged(&self) -> bool {
        false
    }

    /// Whether the currently loaded DENSE model streams per-layer weight blocks through a paged
    /// VRAM cache (dense layer streaming — the `crate::pager::Pager::schedule` policy; see
    /// `infr_vulkan::pager`'s dense session). Unlike [`Backend::moe_paged`] no host readback is
    /// ever needed (dense layer order is deterministic, every "miss" is known in advance), but
    /// the record-once decode replay can't follow blocks that are re-staged into recycled slots
    /// every token, so the gates that force a paged-MoE model onto the per-execute static path
    /// check this too, unless [`Backend::dense_holds_every_block`] (no block then moves once
    /// placed, and Vulkan replays). `false` for every backend but Vulkan, and for
    /// Vulkan whenever the loaded model's dense weights fit VRAM (the overwhelming common case —
    /// zero change there).
    fn dense_paged(&self) -> bool {
        false
    }

    /// Whether every dense streaming pool has a slot for each of its blocks, so the cache, once
    /// filled, never evicts and each block is read off the tier below at most once per session.
    /// A runner keys read-saving reorderings off this (layer-major prefill saves nothing then),
    /// and admits such a session to the record-once decode replay.
    /// `false` whenever [`Backend::dense_paged`] is `false`.
    fn dense_holds_every_block(&self) -> bool {
        false
    }

    /// Whether the model whose bound weight buffers are `weights` reads them from the model file
    /// into a host cache that cannot hold them all (`paging.dram` on the CPU backend), so that a
    /// pass over every weight costs disk reads, and that cache has slots to keep a block in
    /// between two of its reads. The host-memory sibling of [`Backend::dense_paged`]; a runner
    /// keys the same read-saving reorderings off it. Asked about the run's own weights, not the
    /// backend, because one backend may serve several models. `false` unless a backend says
    /// otherwise.
    fn host_streams(&self, _weights: &mut dyn Iterator<Item = &dyn Buffer>) -> bool {
        false
    }

    /// Whether this backend honours [`crate::Op::DeltaNet`]'s `src_stride`: q/k/v read as
    /// per-row slices of ONE buffer instead of three packed ones. A runner emits the strided form
    /// only where this is true; a backend that ignored the stride would read k and v from q's
    /// prefix. `false` unless a backend says otherwise.
    fn deltanet_strided(&self) -> bool {
        false
    }

    /// Whether this backend honours strided source addressing on [`crate::Op::QkNormRope`],
    /// [`crate::Op::Rope`] (`x_off`/`x_stride`/`x_head_stride`), and [`crate::Op::WriteKv`]
    /// (`src_off`/`src_stride`). The runner emits the strided fused-QKV form only where this is
    /// true; a backend that ignored the fields would read the wrong elements. `false` unless a
    /// backend says otherwise.
    fn attn_strided(&self) -> bool {
        false
    }

    /// Whether this backend honours the optional projection-bias prologue on [`crate::Op::Rope`]
    /// and [`crate::Op::WriteKv`] (Qwen2/2.5 Q/K/V bias folded before rope/store). `false` unless
    /// a backend says otherwise.
    fn rope_kv_bias(&self) -> bool {
        false
    }

    /// How a runner rounds every KV cache's row capacity up ([`KvRowAlign`]). A backend whose
    /// prefill attention loads KV in fixed-size row blocks reads past the newest key to the next
    /// block boundary; padding the cache makes those rows exist (zeroed, as `alloc` guarantees)
    /// rather than leaving the backend to send such launches to slower kernels. The padding is
    /// capacity only — it never raises the context a session accepts. [`KvRowAlign::NONE`]
    /// unless a backend says otherwise.
    fn kv_row_align(&self) -> KvRowAlign {
        KvRowAlign::NONE
    }

    /// What one `BufferUsage::KvCache` buffer commits on this backend's device, as a function of
    /// its size ([`KvAllocCost::committed`]). KV footprint estimates price every buffer through
    /// it, so a context fitted to fill the device leaves room for the device's rounding and
    /// per-allocation cost. Vulkan gives every KV buffer its own allocation and measures both
    /// (see the backend's own caveats on where it could not). The default,
    /// [`KvAllocCost::IDENTITY`], prices neither and so makes no such promise: what a KV buffer
    /// commits on a backend that keeps it (Metal, the CPU, the multi-device wrappers) was not
    /// checked.
    fn kv_alloc_cost(&self) -> KvAllocCost {
        KvAllocCost::IDENTITY
    }
}

/// Fan [`Backend::kv_overflow_report`] out over the per-device backends a multi-device wrapper
/// owns. Each rank made its OWN placement decision against its OWN card's budget, so each prints
/// its own banner — the wrapper has nothing to add and nothing to merge.
///
/// One helper, so that every wrapper forwards the report the same way.
pub fn kv_overflow_report_each<B: Backend>(backends: &[B]) {
    for b in backends {
        b.kv_overflow_report();
    }
}

#[cfg(test)]
#[path = "backend/backend_tests.rs"]
mod tests;
