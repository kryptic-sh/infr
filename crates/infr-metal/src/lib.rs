// Apple-only: the `objc2`/`objc2-metal` crates link the Objective-C runtime and don't build off
// macOS. The whole crate compiles to nothing elsewhere (its consumers gate their use to macOS too),
// so the Linux-only CI still builds the workspace.
#![cfg(target_os = "macos")]
//! Reference Metal compute backend — a correctness-first implementation of the [`Backend`] seam
//! (the same one `infr-cpu` and `infr-vulkan` implement) on Apple's Metal API.
//!
//! Priorities are *correctness and clarity* first, then not being needlessly slow. Each op's
//! arithmetic runs in a small Metal compute kernel over f32 `MTLBuffer`s, following `infr-cpu`'s
//! dataflow closely so it stays in numeric parity (see `tests/parity/`).
//!
//! To avoid a CPU↔GPU round-trip per op, graph tensors stay *resident on the device*: a per-forward
//! executor (`exec::Resident`) tracks whether each tensor's current value is on the host or the
//! device, encodes consecutive GPU ops into a single command buffer (Metal hazard-tracks the
//! barriers), and only syncs to the host at a host-side op or the final write-back. A quantized
//! `Op::Linear` weight whose format has a native kernel (`exec`'s `NATIVE_QUANT_KERNELS`) is read
//! from the bound GGUF blocks as they are; any other is kept in a compact factored form
//! (`dequant_factored`) that the `linear_quik*` kernels decode inline. Neither blows a quant weight
//! up to f32. `prof.ops` (`INFR_PROF_OPS`) prints a per-op / GPU-wall breakdown on drop;
//! `prof.metal_device_time=flush` isolates per-op GPU wall by flushing after each op (distorts
//! totals), and `=counters` samples stage-boundary GPU timestamps around every dispatch inside ONE
//! command buffer, the in-context GPU time of each kernel (the decode tape is disabled so every
//! token's ops are walked and attributed).
//!
//! Not bit-for-bit identical to the CPU everywhere: quantized `Op::Linear` reconstructs the exact
//! `dequant` value but dots in f32, whereas the CPU path quantizes the *activation* to Q8 and uses
//! integer dots — so this backend is actually the slightly more accurate of the two. Faster matvec
//! kernels (GEMV occupancy / fusion) are future work.

use std::ptr::NonNull;
use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage, Capabilities, GraphPlan, Plan};
use infr_core::config::{Config, MetalCfg};
use infr_core::error::Result;
use infr_core::graph::Graph;
use infr_core::tensor::TensorId;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLCounterSamplingPoint, MTLCounterSet,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLResource, MTLResourceOptions,
};

mod counters;
mod exec;
mod idcache;
mod pcache;
mod pcache_blob;
mod policy;
mod profile;
mod route;
mod shaders;

use idcache::{BufId, IdCache};
use policy::BackendId;
pub use shaders::{PipelineCacheStats, compile_options, msl_source};

/// Terse local shorthand for the shared backend-error constructor.
use infr_core::error::backend as be;

/// The system's default Metal device as this process has it.
#[derive(Debug, Clone, Copy)]
pub struct WorkingSet {
    /// `recommendedMaxWorkingSetSize`: what the device's allocations should stay within.
    pub budget_bytes: u64,
    /// `currentAllocatedSize`: what this process has allocated on the device.
    pub allocated_bytes: u64,
    /// The device shares system memory.
    pub unified: bool,
}

/// Owned `MTLBuffer` wrapper with `Send + Sync`.
#[derive(Clone)]
pub(crate) struct MtlBuffer(Retained<ProtocolObject<dyn MTLBuffer>>);

/// Generation-aged pool of reusable `dev_dst` buffers: `forward_gen` increments on each completed
/// `run_graph` walk (recording or not; tape replays and failed forwards do not advance it), and
/// each entry records the last generation that used it.
#[derive(Default)]
pub(crate) struct DevPool {
    pub(crate) forward_gen: u64,
    pub(crate) entries: Vec<(u64, Arc<MtlBuffer>)>,
}

// SAFETY: Objective-C retain/release is atomic, Apple documents `MTLBuffer` as thread-safe for
// concurrent use, and `infr-metal` serializes all host reads/writes and GPU submits touching a
// buffer's contents under `MetalBackend::access`.
unsafe impl Send for MtlBuffer {}
// SAFETY: as above.
unsafe impl Sync for MtlBuffer {}

impl MtlBuffer {
    pub(crate) fn contents(&self) -> *mut std::ffi::c_void {
        self.0.contents().as_ptr()
    }

    pub(crate) fn length(&self) -> u64 {
        self.0.length() as u64
    }

    pub(crate) fn as_ptr(&self) -> *const std::ffi::c_void {
        Retained::as_ptr(&self.0).cast()
    }

    pub(crate) fn as_metal(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.0
    }

    pub(crate) fn as_resource(&self) -> &ProtocolObject<dyn MTLResource> {
        ProtocolObject::from_ref(&*self.0)
    }
}

/// Read the default device's [`WorkingSet`], without a backend and without its command queue.
/// `None` with no Metal device, or one that names no budget.
pub fn working_set() -> Option<WorkingSet> {
    let device = MTLCreateSystemDefaultDevice()?;
    let budget_bytes = device.recommendedMaxWorkingSetSize();
    (budget_bytes > 0).then(|| WorkingSet {
        budget_bytes,
        allocated_bytes: device.currentAllocatedSize() as u64,
        unified: device.hasUnifiedMemory(),
    })
}

/// A device buffer. On Apple Silicon `StorageModeShared` memory is CPU-visible, so `upload`/
/// `download` are plain `memcpy`s against `MtlBuffer::contents`.
pub struct MetalBuffer {
    raw: MtlBuffer,
    len: usize,
    /// **Allocation identity.** A process-unique serial stamped on every allocation and NEVER
    /// reused. `raw.contents()` is an ADDRESS, not an identity: releasing an `MTLBuffer` returns
    /// its pages to Metal's allocator and a later `newBuffer` hands the same pointer back for
    /// entirely different contents. Anything that memoizes state derived from a buffer's *bytes*
    /// (the [`weight_cache`](MetalBackend::weight_cache) /
    /// [`qui_cache`](MetalBackend::qui_cache)) must therefore compare uids, not pointers — see
    /// [`idcache`].
    uid: u64,
    /// The backend that allocated it, the only one that takes it (see `MetalBackend::own_buf`).
    owner: BackendId,
}

impl MetalBuffer {
    /// How this buffer identifies itself to the derived-state caches: recycled slot + unrecycled
    /// identity. See [`idcache::BufId`].
    fn id(&self) -> BufId {
        BufId {
            addr: self.raw.contents() as usize,
            len: self.len,
            uid: self.uid,
        }
    }
}

impl infr_core::backend::Buffer for MetalBuffer {
    fn len_bytes(&self) -> usize {
        self.len
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[derive(Default)]
struct ProfileGate {
    suppressions: std::sync::atomic::AtomicUsize,
}

impl ProfileGate {
    /// Both suppression mechanisms have to clear: this backend's own RAII counter
    /// ([`suppress`](Self::suppress), used by the Metal bench setup) AND the process-wide flag the
    /// other backends' warmup paths set (`infr_llama::with_profiling_suppressed`). They existed
    /// independently — the shared helper's doc said "the Metal path deliberately does NOT use it" —
    /// which meant a bench that suppressed through the shared helper still got Metal's untimed
    /// warmup folded into its profile.
    fn enabled(&self, configured: bool) -> bool {
        configured
            && !infr_core::prof::suppressed()
            && self.suppressions.load(std::sync::atomic::Ordering::Relaxed) == 0
    }

    fn suppress(&self) -> ProfileSuppression<'_> {
        self.suppressions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ProfileSuppression { gate: self }
    }
}

struct ProfileSuppression<'a> {
    gate: &'a ProfileGate,
}

impl Drop for ProfileSuppression<'_> {
    fn drop(&mut self) {
        self.gate
            .suppressions
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub struct MetalBackend {
    /// This backend's identity, stamped on every buffer it allocates.
    id: BackendId,
    /// Held by each `Backend` entry point that reads or writes a buffer's contents (`upload`,
    /// `download`, `execute`, `execute_chain`, `build_sc_embt`), from before its first access
    /// until the GPU work it submitted has been waited for, so no two of them run at once. Taken
    /// only there, never below them, and before any other lock of this backend.
    access: std::sync::Mutex<()>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: shaders::Pipelines,
    /// Dequantized-weight cache: bound weight buffer → device f32 buffer. Weights are bound the
    /// same every step, so a quantized weight is dequantized once and reused.
    ///
    /// Keyed on the buffer's IDENTITY, not its address (see [`idcache`]): a released
    /// `MTLBuffer`'s `contents()` pointer comes straight back out of Metal's allocator for the next
    /// allocation, so an address key would serve one weight's dequant for another, silently.
    weight_cache: std::sync::Mutex<IdCache<std::sync::Arc<MtlBuffer>>>,
    /// Quantized-weight cache (same keying and lifetime as `weight_cache`): what a `Linear` kernel
    /// binds for a quantized weight (see `exec::QuiWeight`), the bound buffer itself where the
    /// format has a native kernel and its factored form otherwise.
    qui_cache: std::sync::Mutex<IdCache<std::sync::Arc<exec::QuiWeight>>>,
    /// Active weight-load progress bar (see [`Backend::weight_progress`]): every
    /// `BufferUsage::Weights`/`HostWeights` allocation advances it (the funnel lives in `alloc`,
    /// so no loader can forget a tensor).
    weight_pb: std::sync::Arc<std::sync::Mutex<Option<indicatif::ProgressBar>>>,
    /// Opt-in execution profiler, on with the cross-backend `prof.ops` (`INFR_PROF_OPS`).
    /// Resolved-once fields so the hot path skips the `Instant` calls when off.
    ///
    /// `flush_per_op` (`prof.metal_device_time=flush`) additionally flushes after each op to
    /// attribute GPU wall per op — costs the batching, so it's an analysis mode, not the fast path.
    pub(crate) profiling: bool,
    pub(crate) flush_per_op: bool,
    /// GPU-counter profiling (`prof.metal_device_time=counters`): per-kernel GPU time from
    /// stage-boundary timestamp samples — one encoder per dispatch, named for its kernel, inside
    /// ONE command buffer, so the numbers are in-context (no per-op flush distortion). `None` when
    /// the device lacks stage-boundary sampling or the timestamp counter set.
    pub(crate) counter_set: Option<Retained<ProtocolObject<dyn MTLCounterSet>>>,
    profile_gate: ProfileGate,
    /// One (cpu_ns, gpu_ticks) correlation taken at init — with a second one at resolve time,
    /// the ratio converts GPU-clock ticks to nanoseconds (the domains drift only with clock
    /// rate changes; a long baseline keeps the estimate stable).
    pub(crate) ts_base: (u64, u64),
    pub(crate) prof: std::sync::Mutex<profile::Profile>,
    /// The recorded decode tape for the seam's record-once replay (`Capabilities::decode_replay`);
    /// single slot, same single-generation lifetime as the weight caches (one backend per
    /// generation, bindings stable across the decode loop).
    pub(crate) replay: std::sync::Mutex<Option<exec::Tape>>,
    /// Which kernels were dispatched, for tests (see [`route`]); off, and one relaxed load per
    /// dispatch, until a test turns it on.
    pub(crate) dispatch_log: route::DispatchLog,
    /// Op-scratch buffers reused across ops/executes: one per tag (distinct tags for buffers alive
    /// at once in one op), with its capacity in f32s, grown per [`policy::scratch_capacity`] and
    /// never shrunk. Reuse across layers is safe: the batch's hazard tracking orders each layer's
    /// writes after the previous layer's reads.
    pub(crate) scratch:
        std::sync::Mutex<std::collections::HashMap<u8, (usize, std::sync::Arc<MtlBuffer>)>>,
    /// Generation-aged pool of reusable `dev_dst` destination buffers (see [`DevPool`]). Entries
    /// checked out during a non-recording forward are re-tagged on return after `flush`, and
    /// entries idle for more than [`policy::POOL_IDLE_FORWARDS_MAX`] forwards are evicted. Keeps
    /// large intermediates (e.g. DiffusionGemma's 134 MiB `[128, 262144]` Softmax output) alive
    /// across interleaved graphs (e.g. a `denoise` step and a standalone sampler graph) while
    /// bounding growth on monotonically growing intermediates (e.g. MLA `TopkMask`).
    pub(crate) dev_pool: std::sync::Mutex<DevPool>,
    /// Cached host [`infr_core::math::rope_freqs`] tables in device buffers, keyed by
    /// `(theta.to_bits(), rope_dim)`. Kept for the backend's life so recorded decode-replay
    /// tapes that bind one never outlive it.
    pub(crate) rope_freq_tables:
        std::sync::Mutex<std::collections::HashMap<(u32, usize), Arc<MtlBuffer>>>,
    /// The engine configuration this backend reads its knobs from — HANDED IN by the caller
    /// ([`MetalBackend::new_with`]), held for the backend's whole life, and borrowed (never
    /// cloned) at every read site, including the per-forward exec walk. The
    /// `INFR_METAL_*` kill-switches, `INFR_METAL_LMHEAD_MRV`, `INFR_METAL_DELTANET`,
    /// `INFR_METAL_MOE` and the two profiler keys all come off it.
    cfg: Arc<Config>,
}

// SAFETY: Apple documents `MTLDevice`, `MTLCommandQueue`, and `MTLCounterSet` as thread-safe for
// concurrent use, Objective-C retain/release is atomic, all `Backend` entry points touching buffer
// contents or submitting GPU work serialize under `self.access`, and every other mutable field is
// behind a `Mutex` or atomic.
unsafe impl Send for MetalBackend {}
// SAFETY: as above.
unsafe impl Sync for MetalBackend {}

impl MetalBackend {
    /// Borrowed engine configuration — a REFERENCE, never a clone.
    ///
    /// `pub` so `infr-llama`'s seam and this crate's own probes read the knobs off the backend they
    /// already hold instead of growing a second env-sourced config.
    pub fn cfg(&self) -> &Config {
        &self.cfg
    }

    /// The Metal kernel-tier slice of [`cfg`](Self::cfg) — what the executor reads per op.
    pub(crate) fn metal(&self) -> &MetalCfg {
        &self.cfg.kernels.metal
    }

    /// What the persisted pipeline cache did this run: MSL-compile time, pipeline-creation time,
    /// archive hits vs misses, and where the blob lives. See [`PipelineCacheStats`].
    ///
    /// `pub` because it is the only way to MEASURE this backend's startup cost from a Mac — the
    /// dev box has no Metal device, so `tests/pcache.rs` and anyone benchmarking a launch read the
    /// numbers here rather than off a log line.
    pub fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        self.pipelines.cache_stats()
    }

    /// Default constructor for callers with no [`Config`] to hand in — this crate's own GPU
    /// tests/probes and external library users. Resolves `Default` < environment once and forwards
    /// to [`new_with`](Self::new_with). Fallible for the same reason `VulkanBackend::new` is:
    /// the loud-on-error keys are `Config`-sourced, so a layer error must not be swallowed.
    pub fn new() -> Result<Self> {
        let layer = infr_core::config::ConfigLayer::env().map_err(|e| be(e.to_string()))?;
        Self::new_with(Arc::new(Config::load_from_layers(&[layer])))
    }

    /// **The real constructor.** Build a backend reading every knob — the profiler level, the
    /// kernel kill-switches, the DeltaNet/MoE escape hatches, the lm_head mrv ceiling — from the
    /// `cfg` the caller hands in rather than the process environment.
    pub fn new_with(cfg: Arc<Config>) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| be("no Metal device found"))?;
        let counter_set = cfg
            .prof
            .metal_counters()
            .then(|| {
                if !device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
                    tracing::warn!(
                        "[infr-metal] prof.metal_device_time=counters: no stage-boundary counter \
                         sampling on this device — falling back to encode-only profiling"
                    );
                    return None;
                }
                let set = device.counterSets().and_then(|sets| {
                    sets.into_iter()
                        .find(|cs| cs.name().to_string() == "timestamp")
                });
                if set.is_none() {
                    tracing::warn!(
                        "[infr-metal] prof.metal_device_time=counters: no timestamp counter set \
                         — falling back"
                    );
                }
                set
            })
            .flatten();
        let ts_base = {
            let (mut c, mut g) = (0u64, 0u64);
            // SAFETY: both pointers point to valid, aligned, writable `u64` stack locals.
            unsafe {
                device.sampleTimestamps_gpuTimestamp(NonNull::from(&mut c), NonNull::from(&mut g));
            }
            (c, g)
        };
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| be("Metal could not create a command queue"))?;
        let pipelines = shaders::Pipelines::build(&device, &cfg)?;
        Ok(Self {
            id: BackendId::fresh(),
            access: std::sync::Mutex::new(()),
            device,
            queue,
            pipelines,
            weight_cache: std::sync::Mutex::new(IdCache::default()),
            qui_cache: std::sync::Mutex::new(IdCache::default()),
            weight_pb: std::sync::Arc::new(std::sync::Mutex::new(None)),
            // The cross-backend knob, so that one profiling command line works on every backend.
            profiling: cfg.prof.ops,
            flush_per_op: cfg.prof.metal_flush_per_op(),
            counter_set,
            profile_gate: ProfileGate::default(),
            ts_base,
            prof: std::sync::Mutex::new(profile::Profile::default()),
            replay: std::sync::Mutex::new(None),
            dispatch_log: route::DispatchLog::default(),
            scratch: std::sync::Mutex::new(std::collections::HashMap::new()),
            dev_pool: std::sync::Mutex::new(DevPool::default()),
            rope_freq_tables: std::sync::Mutex::new(std::collections::HashMap::new()),
            cfg,
        })
    }

    /// Temporarily exclude work from the configured profiler. Benchmark setup uses this so
    /// pipeline warmup and depth materialization do not contaminate measured forwards.
    pub fn suppress_profiling(&self) -> impl Drop + '_ {
        self.profile_gate.suppress()
    }

    /// Take the lock over the contents of this backend's buffers (see `access`).
    fn lock_access(&self) -> std::sync::MutexGuard<'_, ()> {
        // A holder that panicked left no GPU work running, which the SAFETY comments need: every
        // commit is followed directly by its wait, with nothing between them that can panic. It
        // may have left buffer contents part-way through a step, for the caller to discard.
        self.access
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// `b` as a buffer of this backend, or an error for one of any other.
    fn own_buf<'a>(&self, b: &'a dyn infr_core::backend::Buffer) -> Result<&'a MetalBuffer> {
        let buf = b
            .as_any()
            .downcast_ref::<MetalBuffer>()
            .ok_or_else(|| be("metal backend: the buffer is not a Metal buffer"))?;
        self.id.check_owns(buf.owner).map_err(be)?;
        Ok(buf)
    }

    /// Refuses `bindings` that hold a buffer this backend did not allocate for a tensor of
    /// `plan`'s graph, before anything reads one.
    fn check_bindings(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        let Some(p) = plan.as_any().downcast_ref::<GraphPlan>() else {
            return Ok(());
        };
        for i in 0..p.graph.tensors.len() {
            if let Some(b) = bindings.get(TensorId(i as u32)) {
                self.own_buf(b)?;
            }
        }
        Ok(())
    }

    pub(crate) fn profiling_enabled(&self) -> bool {
        self.profile_gate.enabled(self.profiling)
    }

    pub(crate) fn active_counter_set(&self) -> Option<&ProtocolObject<dyn MTLCounterSet>> {
        if self.profiling_enabled() {
            self.counter_set.as_deref()
        } else {
            None
        }
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        if self.profiling {
            self.prof
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .print_summary();
        }
    }
}

impl Backend for MetalBackend {
    fn name(&self) -> &str {
        "metal"
    }

    /// The Metal `dg_eb_sample` shader writes the optional `dst_max`/`dst_z` row statistics
    /// (`m = max_v logits[v] * temp_inv` and `Z = sum_v exp(z - m)`, the
    /// [`infr_core::sampling::eb_sample_row_stats`] definition) in the same one-read pass that
    /// reduces argmax/entropy/sampled, and the executor's host fallback runs that function. The
    /// runner therefore declares the statistics on Metal's denoise plan while still keeping the
    /// split `Op::Softmax` + `Op::Linear` for self-conditioning: Metal does not fuse them
    /// (`Backend::sc_softmax_linear` stays `false`), so the written row `max`/`Z` wait unused in
    /// the session's sampler buffers until Metal's `Op::SoftmaxLinear` path lands.
    fn eb_sample_stats(&self) -> bool {
        true
    }

    fn embed_transpose(&self, dtype: infr_core::DType, ne: usize, vocab: usize) -> bool {
        self.embed_transpose_ready(dtype, ne, vocab)
    }

    /// [`Self::embed_transpose`]'s build: one `embed_transpose_*` dispatch from the resident
    /// table, waited on.
    fn build_sc_embt(
        &self,
        table: &dyn infr_core::backend::Buffer,
        dtype: infr_core::DType,
        dst: &dyn infr_core::backend::Buffer,
        ne: usize,
        vocab: usize,
    ) -> Result<()> {
        let table = self.own_buf(table)?;
        let dst = self.own_buf(dst)?;
        let _access = self.lock_access();
        self.transpose_embedding(table, dtype, dst, ne, vocab)
    }

    fn weight_progress(
        &self,
        total_bytes: Option<u64>,
    ) -> Box<dyn infr_core::backend::ProgressScope> {
        let pb = infr_core::progress::bar(
            total_bytes,
            "loading weights",
            infr_core::progress::Unit::Bytes,
        );
        *self.weight_pb.lock().unwrap() = Some(pb);
        /// RAII scope over the shared bar cell: dropping finishes and clears the display.
        struct Scope(std::sync::Arc<std::sync::Mutex<Option<indicatif::ProgressBar>>>);
        impl Drop for Scope {
            fn drop(&mut self) {
                if let Some(pb) = self
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                {
                    infr_core::progress::retire(&pb);
                }
            }
        }
        impl infr_core::backend::ProgressScope for Scope {}
        Box::new(Scope(std::sync::Arc::clone(&self.weight_pb)))
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            name: self.device.name().to_string(),
            // Metal simdgroup_matrix / dp4a tiers aren't wired through these Vulkan-oriented flags
            // yet; the Metal exec arms select their own kernels. f16/i8 math is available; the
            // matrix/dot-primitive shapes are N-A → None/off.
            f16: true,
            coopmat_f16: None,
            f8: false,
            coopmat_f8: None,
            f4_coopmat: false,
            i8: true,
            i8_dot: false,
            coopmat_i8: None,
            bf16: false,
            bf16_dot: false,
            coopmat_bf16: None,
            coopmat2: false,
            coopvec: false,
            coopvec_f16_f32: false,
            subgroup_min: 0,
            subgroup_max: 0,
            sg_pref: 0, // Vulkan-only shader-pick field; Metal exec arms pick their own kernels
            subgroup_rotate: false,
            // Apple GPUs ARE integrated in the memory sense (`unified_memory` below says so), but
            // `integrated` here means "submits must stay under a GPU watchdog TDR" — the Vulkan/
            // amdgpu `gfx`-ring reset this guards against. Metal has no equivalent for compute and
            // an Apple GPU is nowhere near the ~2-CU class the smaller prefill chunk is calibrated
            // for, so leave it false and keep Metal's chunk exactly as tuned.
            integrated: false,
            compute_units: 0,
            default_ubatch: None,
            // Metal's per-threadgroup memory limit (MTLDevice.maxThreadgroupMemoryLength) — the
            // analogue of Vulkan's maxComputeSharedMemorySize (typically 32 KB, 64 KB on Apple
            // GPUs).
            max_shared_memory_bytes: self.device.maxThreadgroupMemoryLength() as u32,
            unified_memory: self.device.hasUnifiedMemory(),
            // Eligible decode graphs are recorded once as a flat dispatch tape and re-encoded
            // per token, with position-dependent ops on dynamic-pos kernels that read the bound
            // positions buffer (see `exec::Tape`). The engine may compile the decode graph once
            // and re-execute it across the whole decode loop.
            decode_replay: true,
            // The runner uploads one [2*nff, ne] gate+up weight read by a single Linear and a
            // `GatedActFused`, and, where the projections share a dtype, one wide QKV weight:
            // fewer dispatches over one contiguous weight stream.
            combined_gu: true,
            // `Op::EmbedGather` runs on-device (embed_gather.metal, the DEC16_* native decode).
            // The runner asks for the dtypes in `infr_core::tensor::embed_gather_supported`;
            // the exec arm refuses one that has no kernel here (`metal_embed_gather_kern`).
            embed_gather: true,
            gpu_sample: true,
            gpu_sample_full_vocab: false,
            gpu_penalties: true,
            // Multi-row argmax (`argmax_f32` / `argmax_f32_stage1`/`2`) supports MTP verify accept.
            argmax_rows: true,
            // Fused single-row argmax + softmax top-1 probability (`argmax_prob_f32*`) supports
            // the MTP draft loop on Metal without downloading `[vocab]` logits to the host.
            argmax_prob: true,
            // One 32-lane per-head reduction with the SiLU gate folded into its store pass.
            gated_rmsnorm: true,
            // Metal's KV writers, fused RoPE writers, and attention kernels all wrap row indices
            // modulo `cap_rows` (`pos % cap_rows`), enabling ring-sized KV caches on SWA layers.
            kv_swa_ring: true,
            // Same write-back set as the CPU reference (`infr_core::exec::writes_back`): a mutated
            // f32 `Input` is copied back into its bound buffer at the end of the call.
            graph_input_inplace: true,
            // EXL3 weights dequantize once at load to dense unpadded F16 and run on Metal's
            // native F16 linear kernels (`seam/exl3.rs`).
            exl3: policy::EXL3_WEIGHTS,
        }
    }

    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }

    fn alloc(
        &self,
        bytes: usize,
        usage: BufferUsage,
    ) -> Result<Box<dyn infr_core::backend::Buffer>> {
        let len = bytes.max(4);
        let raw = new_shared_buffer(&self.device, len)?;
        // calloc contract: MTL buffers are not guaranteed zeroed; memset the (host-visible)
        // contents.
        // SAFETY: `raw` was just allocated `len` bytes long in shared storage, and no one else
        // holds it.
        unsafe { std::ptr::write_bytes(raw.contents() as *mut u8, 0u8, len) };
        // Advance the weight-load progress bar (if a scope is open) — the single funnel every
        // weight upload passes through (mirrors the Vulkan backend).
        if matches!(usage, BufferUsage::Weights | BufferUsage::HostWeights)
            && let Some(pb) = self.weight_pb.lock().unwrap().as_ref()
        {
            pb.inc(bytes as u64);
        }
        Ok(Box::new(MetalBuffer {
            raw,
            len,
            uid: idcache::next_buffer_uid(),
            owner: self.id,
        }))
    }

    fn alloc_uninit(
        &self,
        bytes: usize,
        _usage: BufferUsage,
    ) -> Result<Box<dyn infr_core::backend::Buffer>> {
        // Opt-out: skip the zero-fill. Debug builds poison with 0xFF (= NaN as f32) so a misuse
        // (read-before-write) surfaces loudly in tests instead of relying on lucky zeros.
        let len = bytes.max(4);
        let raw = new_shared_buffer(&self.device, len)?;
        #[cfg(debug_assertions)]
        // SAFETY: as in `alloc`: a new shared-storage buffer of `len` bytes.
        unsafe {
            std::ptr::write_bytes(raw.contents() as *mut u8, 0xFFu8, len)
        };
        Ok(Box::new(MetalBuffer {
            raw,
            len,
            uid: idcache::next_buffer_uid(),
            owner: self.id,
        }))
    }

    fn upload(&self, dst: &dyn infr_core::backend::Buffer, src: &[u8]) -> Result<()> {
        let b = self.own_buf(dst)?;
        if src.len() > b.len {
            return Err(be(format!("upload: src {} > buffer {}", src.len(), b.len)));
        }
        let _access = self.lock_access();
        // SAFETY: `src` fits the buffer (checked above). No API hands out a slice into a
        // buffer's memory, so `src` does not overlap it. The buffer is this backend's and the
        // access lock is held, so nothing else reads or writes it meanwhile.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), b.raw.contents() as *mut u8, src.len());
        }
        Ok(())
    }

    fn download(&self, src: &dyn infr_core::backend::Buffer, dst: &mut [u8]) -> Result<()> {
        let b = self.own_buf(src)?;
        if dst.len() > b.len {
            return Err(be(format!(
                "download: dst {} > buffer {}",
                dst.len(),
                b.len
            )));
        }
        let _access = self.lock_access();
        // SAFETY: `dst` is no longer than the buffer (checked above), and it cannot be a view
        // of the buffer's memory, as no API hands one out. The buffer is this backend's and the
        // access lock is held, so nothing writes it meanwhile.
        unsafe {
            std::ptr::copy_nonoverlapping(
                b.raw.contents() as *const u8,
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        Ok(())
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        infr_core::graph::check_norm_weights_f32(graph)
            .and_then(|()| infr_core::graph::check_freq_factors(graph))
            .and_then(|()| policy::check_supported_graph(graph))
            .map_err(|e| be(format!("metal backend: {e}")))?;
        // Invalidate any recorded decode-replay tape: it belongs to the PREVIOUSLY compiled
        // plan. Its fingerprint hashes allocation uids, so another graph's buffers cannot match it,
        // and clearing here keeps a tape from outliving its plan. The seam's decode
        // loop — the ONLY intended replay user — compiles its plan ONCE and executes it per
        // token, so its tape survives and still replays; anything that recompiles gets a clean
        // slate and records afresh.
        *self.replay.lock().unwrap() = None;
        Ok(GraphPlan::boxed(graph))
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        self.check_bindings(plan, bindings)?;
        let _access = self.lock_access();
        self.execute_graph(plan, bindings)
    }

    fn execute_chain(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
        n: usize,
    ) -> Result<Option<Vec<u32>>> {
        self.check_bindings(plan, bindings)?;
        let _access = self.lock_access();
        self.execute_graph_chain(plan, bindings, n)
    }

    /// `true` when `execute` either replays the recorded tape for this graph over these bindings
    /// (`replay_capable`: the graph's shape, the bound buffers, the profiling mode and the
    /// device's pipeline limits decide it) or walks it statically with every position taken
    /// from the bound positions buffer (`policy::static_walk_live_positions`).
    fn decode_replay_ready(&self, plan: &dyn Plan, bindings: &Bindings) -> bool {
        self.check_bindings(plan, bindings).is_ok() && self.plan_replays(plan, bindings)
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }

    /// The f16 flash prefill kernels read whole KV blocks; a cache padded to their block holds
    /// every row they read, so the read-fit gate in the attention arm admits them for an ordinary
    /// prefill (see `policy::KV_ROW_ALIGN`).
    fn kv_row_align(&self) -> infr_core::KvRowAlign {
        infr_core::KvRowAlign::always(policy::KV_ROW_ALIGN)
    }
}

/// A new shared-storage buffer of `len` bytes, or an error naming the size.
///
/// Metal answers a request it cannot meet (longer than the device's maximum buffer length, or out
/// of memory) with `None` rather than an error.
fn new_shared_buffer(device: &ProtocolObject<dyn MTLDevice>, len: usize) -> Result<MtlBuffer> {
    let max = device.maxBufferLength() as u64;
    if len as u64 > max {
        return Err(be(format!(
            "Metal buffer of {len} bytes exceeds this device's maximum buffer length ({max} bytes)"
        )));
    }
    let raw = device
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| {
            be(format!(
                "Metal could not allocate a {len}-byte buffer (device memory exhausted)"
            ))
        })?;
    Ok(MtlBuffer(raw))
}

/// A bound buffer as the executor reads it; `MetalBackend::check_bindings` has refused any other
/// kind at the entry point.
fn metal_buf(b: &dyn infr_core::backend::Buffer) -> &MetalBuffer {
    b.as_any()
        .downcast_ref::<MetalBuffer>()
        .expect("metal backend: a bound buffer passed `check_bindings`")
}

#[cfg(test)]
mod tests {
    use super::ProfileGate;

    #[test]
    fn profile_gate_restores_nested_suppression() {
        let gate = ProfileGate::default();
        assert!(gate.enabled(true));

        {
            let _outer = gate.suppress();
            assert!(!gate.enabled(true));
            {
                let _inner = gate.suppress();
                assert!(!gate.enabled(true));
            }
            assert!(!gate.enabled(true));
        }

        assert!(gate.enabled(true));
        assert!(!gate.enabled(false));
    }
}
