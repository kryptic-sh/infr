//! Vulkan backend (`ash` + SPIR-V). The MVP `Backend` impl.
//!
//! Reference: `ref/llama.cpp/ggml/src/ggml-vulkan/` and its `vulkan-shaders/*.comp`
//! (reuse the tuned quant matmul / dequant / attention shaders). Enable device features
//! `VK_KHR_cooperative_matrix`, `shaderFloat16`, `VK_KHR_16bit_storage`,
//! `VK_KHR_shader_subgroup_extended_types`. See docs/architecture.md.
#![allow(dead_code)]
// GPU kernel record/dispatch APIs bind many distinct buffers (weights, scales, activations,
// scratch) — wide signatures are inherent here, not a refactor smell.
#![allow(clippy::too_many_arguments)]

mod adapter;
mod alloc;
mod attn_chunk;
#[cfg(test)]
mod attn_flash_few_rows_tests;
#[cfg(test)]
mod attn_mrows_gqa_tests;
#[cfg(test)]
mod attn_mrows_tests;
pub mod bench;
mod buffer;
mod caps;
mod device_select;
pub mod ep;
#[cfg(test)]
mod gemv_variant_tests;
mod gpu_wait;
mod init;
#[cfg(test)]
mod kernel_precision;
mod kernels;
#[cfg(test)]
mod kq_gemm_tests;
mod kv_spill;
pub mod linear;
mod llc;
mod matmul;
mod memory;
mod multi;
pub mod op_tap;
mod ops;
pub mod p2p;
mod pacing;
pub mod pager;
mod pcache;
pub mod pipeline;
mod pool;
mod precision;
mod precision_table;
#[cfg(test)]
mod precision_tokens;
mod probes;
mod recorder;
mod recycle;
mod residency;
#[cfg(test)]
mod run_decode_tests;
#[cfg(test)]
mod shader_scan;
mod shared;
mod spec;
#[cfg(test)]
mod spec_tests;
mod spirv;
mod staging;
mod telemetry;
pub mod tp;
pub mod tp_allreduce;
pub mod tp_sem;
pub mod tuning;
#[cfg(test)]
mod uma_probe;
mod vkext;
mod vram;
#[cfg(all(test, windows))]
mod wddm_probe;
mod work;

pub use alloc::{GENERIC_WEIGHT_OVERHEAD_BP, VRAM_GUARD_MIN_ALLOC};
pub use buffer::{decode_logits_direct, decode_logits_direct_for, mapped_device_local};
pub use device_select::DeviceInfo;
pub use ep::{EpBuffer, ExpertParallelBackend};
pub use gemm::Q2WarpMode;
pub use gpu_wait::{any_backend_poisoned, DEFAULT_GPU_WAIT_TIMEOUT_MS};
// Its callers across the crate still say `crate::gemm`.
use kernels as gemm;
pub use kv_spill::{
    kv_overflow_no_budget_warning, kv_overflow_vram_cap, kv_spill_armed, kv_stays_in_vram,
    kv_vram_bytes,
};
pub use llc::LlcFigure;
pub use p2p::{P2pExport, P2pHandleType};
pub use pacing::SegmentCuts;
pub use pipeline::{PipelineBackend, PipelineBuffer};
pub use recorder::{check_bda_chunk_cap, FlashStage, RecordedCmd, Recorder};
pub use staging::{
    staging_ring_bytes, staging_ring_charge_from, staging_ring_price_from, WeightLoadCost,
};
pub use telemetry::{I8cmKqCounts, LinearTierCounts, WeightProgress};
pub use tp::{TensorParallelBackend, TpBuffer, TpRole};
pub use tp_allreduce::{AllReduce, AllReduceMode};
pub use tp_sem::{TpExportSemaphore, TpImportSemaphore};
pub use vram::{heap_readings_of, prof_vram_checkpoint, prof_vram_session_init, VramInfo};

use alloc::*;
use buffer::*;
use device_select::*;
#[cfg(test)]
use init::*;
use kv_spill::*;
use pacing::*;
use probes::*;
use shared::*;
use staging::*;
use telemetry::*;
use vram::*;

/// Shared-memory bytes consumed per query row of a flash-attention prefill tile
/// (`Ss` + `Ps` + `Os` + softmax state + the masked V tiles, at `BN=64` / `HD=128`) of the default
/// builds: the most of `attn_flash` and `attn_flash_partial` (940) and `attn_flash_warp` (972).
/// The opt-in `-DSTAGE` builds hold 908 per row plus a 4096-byte slab instead, 1036 per row at
/// `BM=32` (33152 B), which this does not cover. The tile height is chosen so
/// `rows * FLASH_SHARED_PER_ROW <= maxComputeSharedMemorySize`, else the smallest tile
/// (`BM=32`) is taken; nothing checks that one fits (docs/backlog.md B-FLASH-STAGE-32K). Keep in
/// sync with `attn_flash{,_warp,_partial}.comp`.
pub const FLASH_SHARED_PER_ROW: u32 = 972;
/// Shared-memory bytes consumed per query row of the `attn_flash_own` prefill tile: `Ss`, `Ps`,
/// the per-subgroup rescale scratch, softmax state and the masked V tiles, at `BN=64` /
/// `HD=128`. 588, down from [`FLASH_SHARED_PER_ROW`] because the loop-carried O accumulators
/// need no `Os` slab. Keep in sync with `attn_flash_own.comp`.
pub const FLASH_OWN_SHARED_PER_ROW: u32 = 588;
/// Shared-memory bytes per query row of the GQA-folded `attn_flash_own` tile: identical to
/// [`FLASH_OWN_SHARED_PER_ROW`] (588) because the fold stages Q through `Ps` in `BN`-column
/// passes before the KV loop instead of keeping a dedicated `Qs` slab.
/// Keep in sync with `attn_flash_own.comp`.
pub const FLASH_OWN_FOLD_SHARED_PER_ROW: u32 = FLASH_OWN_SHARED_PER_ROW;
/// Same, for the register-O flash tile (`sfsh` + `Psh` + `pvsh` + state + the masked V tiles);
/// smallest tile is `BR=64`.
/// Keep in sync with `attn_flash_reg.comp`.
pub const FLASH_REG_SHARED_PER_ROW: u32 = 492;

use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use heapr::Allocation;
use heapr_vulkan::{DedicatedBuffer, Location};

use infr_core::{
    backend::{Bindings, Buffer, BufferUsage, Capabilities, KvAllocCost, KvRowAlign, Plan},
    budget::{spill_report_line, SpillNouns, SpillTally},
    config::Config,
    error::Result,
    graph::Graph,
    Backend, SizeSpec,
};

// ── helpers ───────────────────────────────────────────────────────────────────

/// Terse local shorthand for the shared [`infr_core::error::backend`] constructor.
use infr_core::error::backend as be;

// ── VulkanBackend ─────────────────────────────────────────────────────────────

/// RoPE frequency tables on the device, keyed by `(theta.to_bits(), rope_dim)`, the only inputs a
/// table depends on (a per-pair divisor is applied per angle, not baked in).
type RopeFreqTables = HashMap<(u32, usize), Arc<dyn Buffer>>;

/// Vulkan device + allocator + pipeline cache.
pub struct VulkanBackend {
    // NOTE: `moe_pager` is declared before `shared` so the session's buffers are freed first on
    // drop (each holds its own `Arc<VulkanShared>` clone, so the device outlives them either way).
    /// Paged MoE expert cache (see `pager::MoePagerSession`) — `Some` only when the loaded model's
    /// expert banks don't fit VRAM and the seam's placement policy chose paging over the legacy
    /// host-visible split (see `infr-llama`'s `generate_dense_vulkan_session`). `None` is the
    /// overwhelming common case (fits resident) and costs nothing beyond one `Mutex` lock check
    /// per `Backend::moe_paged` call.
    ///
    /// Owned by the BACKEND handle, NOT `VulkanShared`: the session's arena/LUT/ring buffers each
    /// hold an `Arc<VulkanShared>` clone, so parking the session on `VulkanShared` formed an Arc
    /// CYCLE — the shared state (device, allocator, weight arena, the pager arenas themselves:
    /// ~23 GiB after a Scout load) never dropped until process exit, and every LATER model load
    /// in the same process hit the VRAM budget guard with "N GiB already in use" (the
    /// `cpu_backend` gpu_ test-suite flake; see `backend_drop_frees_device_after_moe_pager`).
    /// The session still lives exactly as long as a loaded paged model can be generated with:
    /// `infr-llama`'s sessions own the `VulkanBackend`, and a new backend is a new device whose
    /// buffers couldn't read the old session anyway.
    moe_pager: crate::pager::MoePagerCell,
    /// Dense layer-streaming cache (see `pager::DensePagerSession`) — `Some` only when the loaded
    /// DENSE model's per-layer weights don't fit VRAM and the seam's placement chose streaming.
    /// Same drop-ordering/ownership story as `moe_pager` (declared before `shared` so its
    /// arena/ring buffers free first; owned by the backend HANDLE, never `VulkanShared` — the Arc
    /// cycle lesson on `moe_pager`'s doc applies unchanged).
    dense_pager: crate::pager::DensePagerCell,
    /// Resident-weight sub-allocator (see [`BdaWeightArena`]) — `None` until the first weight alloc;
    /// `make_alloc` routes every `BufferUsage::Weights` here (the sole weight path).
    ///
    /// Same drop-ordering/ownership story as `moe_pager`/`dense_pager` above and for the identical
    /// reason: each block's `BdaBlockHandle::buf` holds its own `Arc<VulkanShared>` clone, so
    /// parking this arena ON `VulkanShared` would form the same reference cycle that leaked the
    /// whole device for a paged-MoE session before `moe_pager` was moved off it — see
    /// `backend_drop_frees_device_after_moe_pager`.
    bda_weight_arena: Mutex<Option<BdaWeightArena>>,
    /// The native EXL3 path's `W_hat` scratch (see [`VulkanBackend::provision_exl3_scratch`]):
    /// one device-address buffer shared by every multi-row trellis linear, provisioned at compile,
    /// grown when a graph needs more and otherwise reused. Owned by the backend handle, not
    /// `VulkanShared`, for the reason `bda_weight_arena` gives.
    exl3_scratch: Mutex<Option<std::sync::Arc<dyn Buffer>>>,
    /// Resident replacements for paged MoE expert banks (plan 14, slices A/P): a paged
    /// placeholder's identity -> the owned `Weights` buffer that now holds its layer's bytes (see
    /// `pager::WeightAliases` and [`Self::promote_moe_layer`]). Empty for every run that never
    /// promotes a layer: [`Self::weight_aliases`] takes one uncontended read lock per forward and
    /// hands the adapter `None`, which costs one branch per resolved tensor and no lock per
    /// dispatch.
    ///
    /// Same drop-ordering/ownership story as `moe_pager`/`bda_weight_arena` above: each alias is a
    /// BDA sub-tensor whose block holds an `Arc<VulkanShared>` clone, so it must be dropped before
    /// `shared` (declared last) or the backend leaks the device.
    weight_aliases: std::sync::RwLock<crate::pager::WeightAliases>,
    /// The expert layers still served by `moe_pager`, in layer order: `(placeholder identities,
    /// resident bytes)` per layer (plan 14 Q). Recorded by the seam's weight-load closure
    /// ([`Self::note_paged_layer`]) beside `register_paged_expert`, and removed by a successful
    /// [`Self::promote_moe_layer`], so the safe-point policy's "next un-promoted layer" is the
    /// first entry — a small map read, never a scan of the tensor set. Empty whenever nothing is
    /// paged, and cleared when a pager session is installed.
    moe_paged_layers: Mutex<Vec<(Vec<usize>, u64)>>,
    /// Placeholder for kernel bindings an op leaves unused — see [`Self::unused_binding`].
    unused_binding: OnceLock<Box<dyn Buffer>>,
    /// RoPE frequency tables on the device — see [`Self::rope_freq_table`].
    rope_freq_tables: Mutex<RopeFreqTables>,
    /// The engine configuration this backend reads its knobs from — one value, held for the
    /// backend's whole life, borrowed (never cloned) at every read site.
    ///
    /// Handed in by [`VulkanBackend::new_with`]; the `Config::load_from_env()` bridge that
    /// used to build it inside `new_selected` is GONE. `infr-cli` resolves the four layers once in
    /// `main()` and the `Arc` reaches here through the seam, so nothing on the production path
    /// crosses this boundary through the environment. The env-only [`VulkanBackend::new`] entry
    /// point remains for this crate's own GPU tests and for external library callers.
    cfg: Arc<Config>,
    shared: Arc<VulkanShared>,
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        // The last `prof.vram` checkpoint, while the backend's own arenas and pagers still hold
        // their memory: whatever the session freed before this is already out of the figures.
        if self.cfg.prof.vram {
            vram_checkpoint(&self.shared, "end of run", true);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Per-test-thread stand-in for the device's [`caps::KernelLimits`], so a test can play a
    /// device with smaller compute limits than this one without changing it for the tests beside
    /// it. Read only through [`VulkanBackend::kernel_limits`].
    pub(crate) static TEST_KERNEL_LIMITS: std::cell::Cell<Option<caps::KernelLimits>> =
        const { std::cell::Cell::new(None) };
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// The limits every kernel is built against and every wide-vs-narrow kernel choice consults.
    pub(crate) fn kernel_limits(&self) -> caps::KernelLimits {
        #[cfg(test)]
        if let Some(l) = TEST_KERNEL_LIMITS.with(std::cell::Cell::get) {
            return l;
        }
        self.shared.kernel_limits
    }

    /// `maxComputeSharedMemorySize` for the active device — the per-workgroup shared-memory budget
    /// the flash-attention tile height is sized against (cheap accessor; avoids cloning caps).
    pub fn max_shared_memory_bytes(&self) -> u32 {
        self.shared.caps.max_shared_memory_bytes
    }

    /// Borrowed capabilities — the kernel-tier fallback ladder's gate (`caps.f16_coopmat`,
    /// `caps.f16`, `caps.i8_dot`). Cheap: a reference, not the [`Backend::capabilities`] clone (which
    /// copies the `name: String`) — safe to call per-op inside the adapter's hot lowering loop.
    pub(crate) fn caps(&self) -> &Capabilities {
        &self.shared.caps
    }

    /// A small zeroed buffer to bind where a kernel ignores the binding (`moe_topk`'s bias and
    /// hash-ids slots when the model has neither). One per backend, so it outlives every
    /// recording that binds it — replay tapes included — and costs no allocation per lowering.
    pub(crate) fn unused_binding(&self) -> Result<&dyn Buffer> {
        if let Some(b) = self.unused_binding.get() {
            return Ok(b.as_ref());
        }
        let b = self.alloc(4, BufferUsage::Activations)?;
        Ok(self.unused_binding.get_or_init(|| b).as_ref())
    }

    /// [`infr_core::math::rope_freqs`]`(theta, rope_dim)` in a device buffer, the per-pair
    /// frequencies every rotary kernel binds, so each angle is the CPU reference's
    /// `pos * freq` bit for bit. Uploaded on the first use of a shape and kept for the backend's
    /// life: recordings that bind it, replay tapes included, never outlive it.
    pub fn rope_freq_table(&self, theta: f32, rope_dim: usize) -> Result<Arc<dyn Buffer>> {
        let mut tables = self.rope_freq_tables.lock().unwrap();
        if let Some(b) = tables.get(&(theta.to_bits(), rope_dim)) {
            return Ok(Arc::clone(b));
        }
        let freqs = infr_core::math::rope_freqs(theta, rope_dim);
        let bytes: &[u8] = bytemuck::cast_slice(&freqs);
        // A zero-sized buffer cannot be bound; a table with no pairs is never read.
        let b = self.alloc(bytes.len().max(4), BufferUsage::Activations)?;
        if !bytes.is_empty() {
            self.upload(b.as_ref(), bytes)?;
        }
        let b: Arc<dyn Buffer> = Arc::from(b);
        tables.insert((theta.to_bits(), rope_dim), Arc::clone(&b));
        Ok(b)
    }

    /// The resolved per-device kernel parameters (see the `tuning` module).
    #[inline]
    pub(crate) fn tuning(&self) -> &tuning::Tuning {
        &self.shared.tuning
    }

    /// Every tuning parameter's value on this device and the level it came from — what `infr tune
    /// show` prints. Its [`tuning::TuningReport::hash`] is in the device banner.
    pub fn tuning_report(&self) -> &tuning::TuningReport {
        &self.shared.tuning_report
    }

    /// Borrowed engine configuration — every knob this backend (and the seam code holding it)
    /// steers on. A REFERENCE, never a clone: the adapter reads it inside per-op lowering.
    ///
    /// `pub` because `infr-llama`'s seam reads the paging/KV knobs off the backend it already
    /// holds rather than growing a second env-sourced config of its own.
    pub fn cfg(&self) -> &Config {
        &self.cfg
    }
}

// ── Backend impl ──────────────────────────────────────────────────────────────

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Backend for VulkanBackend {
    fn name(&self) -> &str {
        "vulkan"
    }

    fn capabilities(&self) -> Capabilities {
        self.shared.caps.clone()
    }

    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        Some(self)
    }

    /// `moe.int8_experts`, the tuning switch the batched and paged expert GEMMs read; the seam's
    /// prefill chunk cap asks for it because it only sees `Capabilities`.
    fn moe_experts_int8(&self) -> Option<bool> {
        Some(self.tuning().moe_int8_experts)
    }

    /// `VK_EXT_memory_budget` present: the free figure the guard reads is live, so the delta the
    /// safe-point MoE promotion policy measures is meaningful (plan 14 Q).
    fn live_budget(&self) -> bool {
        self.shared.has_mem_budget
    }

    fn moe_paged_layers(&self) -> Vec<infr_core::backend::PagedMoeLayer> {
        self.paged_moe_layers()
    }

    /// [`VulkanBackend::promote_moe_layer`], after which the layer leaves the live paged set the
    /// policy reads (plan 14 Q) — including when the pager no longer holds it, so a stale entry
    /// cannot be asked for on every safe point.
    fn promote_paged_moe_layer(&self, layer: usize, buf_ids: &[usize]) -> Result<()> {
        VulkanBackend::promote_moe_layer(self, buf_ids)?;
        let mut table = self.moe_paged_layers.lock().unwrap();
        if let Some(entry) = table.get_mut(layer) {
            if entry.0 == buf_ids {
                *entry = (Vec::new(), 0);
            }
        }
        Ok(())
    }

    fn kv_alloc_cost(&self) -> KvAllocCost {
        self.shared.kv_alloc_cost().0
    }

    /// The coopmat prefill kernels read KV in `NONFA_KV_TILE`-row tiles and the flash kernels in
    /// `FLASH_KV_TILE` ones, and their read-fit gate admits a kernel only when the padded read
    /// width fits the cache's row capacity. A cache sized for a context that is not already a
    /// multiple of the largest tile therefore refuses both for the last tile's worth of rows —
    /// which is exactly the short-suffix-prefill-at-depth shape (a 32000-token context pads to
    /// 32064 rows against a 32024-row cache, so the deep rows fell back to the split-K partial).
    /// Rounding the capacity up to the largest tile costs under one tile of rows per layer and,
    /// for a context that reaches `attn_flash.min_kv_deep` keys (the depth the short-suffix flash
    /// prefill starts at), makes every prefill that fits the context read-fit, as Metal's caches
    /// already are (`infr_metal::policy::KV_ROW_ALIGN`).
    ///
    /// The padding is for those deep contexts only. A shallower cache keeps the rows the session
    /// asked for: padding it would move the prefill chunk that ends within a tile of the context's
    /// end off the split-K partial (f32 scores and probabilities) onto the coopmat tier (f32
    /// scores, f16 probabilities) for no speed that matters, and would round a short
    /// sliding-window ring up to the context.
    fn kv_row_align(&self) -> KvRowAlign {
        KvRowAlign::from_ctx(
            crate::recorder::NONFA_KV_TILE,
            self.tuning().flash_min_kv_deep,
        )
    }

    fn weight_progress(
        &self,
        total_bytes: Option<u64>,
    ) -> Box<dyn infr_core::backend::ProgressScope> {
        Box::new(self.weight_progress_scope(total_bytes))
    }

    fn alloc(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        // calloc contract: zero-init so recycled/uninitialized VRAM can't leak into a read-before-write.
        let buf = self.make_alloc(bytes, usage)?;
        self.fill_buf(&buf, 0x00)?;
        Ok(Box::new(buf))
    }

    fn alloc_uninit(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        // A poisoned backend allocates nothing (see `gpu_wait`).
        self.shared.live()?;
        // Opt-out: skip the zero-fill (caller guarantees the full extent is written before any read).
        // Debug builds poison with 0xFF (= NaN as f32) so a misuse surfaces loudly in tests;
        // `debug.poison_uninit` (`INFR_POISON_UNINIT=1`) forces the poison in release too — for
        // hunting layout-sensitive read-before-write bugs whose output shifts with unrelated code
        // changes.
        //
        // KEEP (reviewed 2026-08-01; that report was folded into docs/backlog.md and deleted, so
        // the reasoning lives here rather than behind a citation). One read site —
        // the line below — and a YAGNI sweep flagged it as scaffolding. It stays: it costs one
        // branch on an allocation path that runs at load, nothing at all when unset, and it is the
        // only way to reproduce a read-before-write bug in a RELEASE build, where the debug poison
        // is compiled out and the symptom moves with unrelated code. YAGNI is about unused
        // abstraction; this is used, just rarely. Do not delete it for being one line.
        let buf = self.make_alloc(bytes, usage)?;
        #[cfg(debug_assertions)]
        self.fill_buf(&buf, 0xFF)?;
        #[cfg(not(debug_assertions))]
        if self.cfg.debug.poison_uninit {
            self.fill_buf(&buf, 0xFF)?;
        }
        Ok(Box::new(buf))
    }

    /// Copy `src` (host slice) into `dst` (device buffer).
    ///
    /// If `dst` is host-visible (`CpuToGpu`), writes directly through the
    /// Device-side prefix copy (`vkCmdCopyBuffer` region `[0, bytes)`) — no host bounce.
    fn copy_buffer(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) -> Result<()> {
        // A poisoned backend touches no device memory (see `gpu_wait`).
        self.shared.live()?;
        self.copy_ranges(src, dst, &[(0, 0, bytes)])
    }

    /// The Q8_0 KV cache is PLANAR here (`store_q8.comp`): element `i`'s int8 code at byte `i`, its
    /// block's f16 scale at byte `cap + (i / 32) * 2`. A prefix is therefore two ranges — the
    /// codes and the scales — copied in one submit. Every other KV format is in element (or GGUF
    /// block) order, where the default byte prefix is right.
    fn copy_kv_prefix(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dtype: infr_core::DType,
        elems: usize,
        cap: usize,
    ) -> Result<()> {
        if dtype != infr_core::DType::Q8_0 {
            return self.copy_buffer(src, dst, infr_core::budget::kv_fmt_bytes(dtype, elems));
        }
        // Past `cap` the codes would land on the scales, and the two regions would overlap.
        check_extent("copy_kv_prefix", "past the codes of", elems, cap)?;
        let scales = elems.div_ceil(32) * 2;
        self.copy_ranges(src, dst, &[(0, 0, elems), (cap, cap, scales)])
    }

    /// persistent mapped pointer.  Otherwise, creates a temporary staging buffer,
    /// writes there, then submits a `cmd_copy_buffer` to the compute queue.
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        // Poisoned: the GPU may still be using that memory (see `gpu_wait`).
        self.shared.live()?;
        let vk_dst = as_vk_buf(dst)?;
        // Same guard as `download`/`copy_buffer`, same wording — this one is the original, the
        // helper just stops the three from drifting apart again.
        check_extent("upload", "into", src.len(), vk_dst.size)?;
        // Vulkan rejects a 0-byte `vkCmdCopyBuffer` region (`VUID-VkBufferCopy-size-01988`).
        if src.is_empty() {
            return Ok(());
        }
        // The host's bytes replace whatever a dispatch last rounded into this buffer.
        self.shared.precision.forget(vk_dst.precision_key());

        // ── Direct write: any PERSISTENTLY MAPPED destination ─────────────────────────────────
        // Host-visible staging/readback buffers, AND a UMA overflow-spill buffer (`Backing::Vram`):
        // the host writes straight through the mapped pointer. One pass over the bytes, no staging
        // buffer, no `vkCmdCopyBuffer`, no queue stall. The memory is HOST_COHERENT (`mapped_ptr`
        // hands out no other mapping) so no explicit flush is needed, and the host writes are
        // made visible to the device by the implicit host-write domain operation that
        // `vkQueueSubmit` performs.
        if let Some(ptr) = vk_dst.mapped_ptr() {
            copy_to_mapped(src, ptr);
            return Ok(());
        }

        // ── Staged write: device-local destination with no host mapping ───────────────────────
        // During a weight load this goes through the REUSED, pipelined staging ring; anywhere else
        // (and for a tensor larger than the ring's slot on a non-load path) it is a single
        // synchronous copy.
        if self.shared.weight_pb.lock().unwrap().is_some() {
            return self.upload_staged_ring(vk_dst.buffer, vk_dst.sub_offset as u64, src);
        }

        let staging = self.make_buf(src.len(), Location::CpuToGpu, "upload_staging")?;
        let stg_ptr = staging
            .mapped_ptr()
            .ok_or_else(|| be("staging buffer is not mapped"))?;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), stg_ptr, src.len()) };

        let stg_buf = staging.buffer;
        let dst_buf = vk_dst.buffer;
        // `dst.sub_offset` — 0 for every ordinary buffer; a resident-BDA sub-tensor's offset within
        // its block's shared `vk::Buffer` otherwise (see `Backing::BdaSub`).
        let dst_off = vk_dst.sub_offset as u64;
        let size = src.len() as u64;
        // Clone the Arc so the closure is independent of `self`.
        let shared = Arc::clone(&self.shared);
        self.one_shot(move |cmd| {
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: dst_off,
                size,
            };
            unsafe {
                shared
                    .device
                    .cmd_copy_buffer(cmd, stg_buf, dst_buf, &[region])
            };
        })?;
        // `staging` is dropped here → frees vk::Buffer + pool allocation.
        Ok(())
    }

    /// Copy `src` (device buffer) into `dst` (host slice).
    ///
    /// If `src` is host-visible (persistently mapped — `Readback`/`GpuToCpu` OR `Staging`/CpuToGpu),
    /// reads STRAIGHT from the mapped pointer: zero submit/sync. Only a truly device-local
    /// (`GpuOnly`, unmapped) source copies via a temporary readback staging buffer + submit + wait.
    ///
    /// Covering CpuToGpu here matters on the hot decode loop: the record-once replay binds the
    /// device sampler's id output to a `Staging` buffer (`dec_ids_buf`, dual-purposed as the next
    /// iteration's on-device embed-gather input), and the per-token fallback / E2B path reads that
    /// id back every step. The old `GpuToCpu`-only check bounced it through a staging alloc +
    /// one_shot copy + `queue_wait_idle` PER TOKEN — the exact per-token full-sync cost `read_pos0`
    /// already dodges for `positions`. The mapped read carries the same contract the `GpuToCpu`
    /// path always had: the caller must have completed the GPU work that wrote `src` (every decode
    /// site does — `execute`/`replay` end in a wait on their last submit's fence). That command
    /// buffer ends with the host-read dependency (`end_for_host`), and the memory is
    /// HOST_COHERENT, so the write is visible with no explicit invalidate.
    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        // Poisoned: the memory may be what dropped work never wrote (see `gpu_wait`).
        self.shared.live()?;
        let vk_src = as_vk_buf(src)?;
        // The mirror of `upload`'s guard, and it is the one with TEETH: the mapped fast path below
        // is a raw `copy_nonoverlapping` of `dst.len()` bytes out of the mapping, so an oversize
        // `dst` is an out-of-bounds READ — undefined behaviour that hands the caller whatever
        // happens to follow the buffer (another tensor, another allocation) instead of failing.
        // The staging path's failure is tamer but still wrong: a `vkCmdCopyBuffer` whose `size`
        // overruns the source.
        check_extent("download", "out of", dst.len(), vk_src.size)?;
        // Vulkan rejects a 0-byte `vkCmdCopyBuffer` region (`VUID-VkBufferCopy-size-01988`).
        if dst.is_empty() {
            return Ok(());
        }

        if let Some(ptr) = vk_src.mapped_ptr() {
            // Host-visible (Readback or Staging): direct read from the persistently-mapped pointer.
            unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, dst.as_mut_ptr(), dst.len()) };
        } else {
            // Readback path: device-local → staging → host.
            let staging = self.make_buf(dst.len(), Location::GpuToCpu, "download_staging")?;

            let src_buf = vk_src.buffer;
            let stg_buf = staging.buffer;
            // `src.sub_offset` — see `upload`'s `dst_off`; a resident-BDA sub-tensor reads from its
            // offset within the block's shared `vk::Buffer`, not from byte 0.
            let src_off = vk_src.sub_offset as u64;
            let size = dst.len() as u64;
            let shared = Arc::clone(&self.shared);
            self.one_shot(move |cmd| {
                let region = vk::BufferCopy {
                    src_offset: src_off,
                    dst_offset: 0,
                    size,
                };
                unsafe {
                    shared
                        .device
                        .cmd_copy_buffer(cmd, src_buf, stg_buf, &[region])
                };
            })?;

            // GPU→staging transfer is complete and available to the host (`one_shot` ends with
            // `end_for_host` and waited for it).
            let ptr = staging
                .mapped_ptr()
                .ok_or_else(|| be("readback staging is not mapped"))?
                as *const u8;
            unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len()) };
            // `staging` dropped here.
        }
        Ok(())
    }

    /// VRAM-first KV-overflow placement banner (see `make_alloc`'s `KvCache` arm). One shot after the
    /// runner's KV loop: how many KV buffers stayed resident in VRAM vs spilled to system RAM, so the
    /// partial split is visible. All-resident (nothing spilled) and all-spilled (slice-1 whole-host)
    /// are both reported. Nothing printed with the flag off or when no KV was allocated.
    fn kv_overflow_report(&self) {
        if !self.spill_armed() {
            return;
        }
        let counts = self.shared.kv_spill.counts();
        if let Some(line) = spill_report_line(counts, &KV_SPILL, fmt_bytes) {
            // The spill is on by default, so a cache that stayed whole is the ordinary run: below
            // the default level, where a split cache is worth saying.
            if counts.host_bufs == 0 {
                tracing::debug!("{line}");
            } else {
                tracing::info!("{line}");
            }
        }
    }

    /// The dyn-`Backend` spelling of [`alloc_room`](Self::alloc_room) — always `Some` here, because
    /// this backend has a real allocation guard to report. What makes it worth reaching for through
    /// the trait: read AFTER the weights are resident and their upload staging is freed, it prices
    /// the arena's block tails and the driver's own memory as FACT, where every pre-load estimate
    /// of the same bytes is a model (measured on gemma-4-31B UD-Q5_K_XL: the weight footprint alone
    /// is 2.2% under what the arena commits, and 187 MiB of driver-side memory exists that no
    /// footprint has a term for).
    fn device_alloc_room(&self) -> Option<u64> {
        Some(self.alloc_room())
    }

    /// [`VramInfo::held`] as it reads now (`VulkanShared::reclaimable`): what this backend's KV
    /// placement and refused allocations give back before they give up on device memory.
    fn device_reclaimable(&self) -> Option<u64> {
        Some(self.shared.reclaimable())
    }

    /// `VulkanShared::release_recycled`: the held activation buffers and the pool's empty blocks,
    /// given back, and the driver's budget settled on the result.
    fn release_reclaimable(&self) {
        self.shared.release_recycled();
    }

    /// The reserve this backend's snapshot carries (`memory.post_kv_reserve_mib`), so the seam's
    /// post-load fit and every budget that follows the KV cache hold back the device's own value.
    fn post_kv_reserve(&self) -> Option<u64> {
        Some(self.vram().post_kv_reserve)
    }

    fn kv_spill_armed(&self) -> bool {
        self.spill_armed()
    }

    fn set_kv_spill_reserve(&self, bytes: u64) {
        self.shared.kv_spill_reserve.store(bytes, Ordering::Relaxed);
    }

    fn activation_peak(&self) -> Option<u64> {
        Some(self.shared.act_peak.load(Ordering::Relaxed))
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        // A poisoned backend builds no pipeline (see `gpu_wait`).
        self.shared.live()?;
        adapter::compile(self, graph)
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        if !self.cfg.prof.vram {
            return adapter::execute(self, plan, bindings);
        }
        let (done, counts) = vram_count_around(
            || self.shared.memory_counts(),
            || adapter::execute(self, plan, bindings),
        );
        done?;
        vram_sample_forward(&self.shared, counts);
        Ok(())
    }

    /// See `Backend::max_decode_chain`. A device that needs its FORWARD split into several
    /// submits (`submit_dispatch_cap` — every integrated part measured so far) cannot also afford
    /// to pack several decode steps into one: a decode graph is hundreds of dispatches, i.e.
    /// already at or past that cap on its own, so the honest bound there is a chain of ONE. A
    /// device that never splits (every discrete GPU) keeps the unbounded default, and the tuned
    /// chained-decode fast path is untouched.
    fn max_decode_chain(&self) -> usize {
        if self.decode_submit_cap() == 0 {
            usize::MAX
        } else {
            1
        }
    }

    fn execute_chain(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
        n: usize,
    ) -> Result<Option<Vec<u32>>> {
        if !self.cfg.prof.vram {
            return adapter::execute_chain(self, plan, bindings, n);
        }
        let (ids, counts) = vram_count_around(
            || self.shared.memory_counts(),
            || adapter::execute_chain(self, plan, bindings, n),
        );
        let ids = ids?;
        // A declined chain (`None`) ran nothing; the caller's per-token `execute` samples instead.
        if ids.is_some() {
            vram_sample_forward(&self.shared, counts);
        }
        Ok(ids)
    }

    /// The same contract as every backend's (`Backend::decode_replay_ready`), and here it is
    /// exactly "the adapter will replay this plan": the adapter's static path records every op
    /// with the positions and lengths baked into the graph and patches none of them from live
    /// state, so a plan it does not replay decodes every token at the baked position. The answer
    /// is the plan's eligibility (`VkDecodePlan::eligible`) unless a pager forces the static path;
    /// the bindings play no part in it.
    fn decode_replay_ready(&self, plan: &dyn Plan, _bindings: &Bindings) -> bool {
        adapter::decode_replay_ready(self, plan)
    }

    /// Every submit goes to the one queue this backend owns, so its idle is the device's idle.
    fn sync(&self) -> Result<()> {
        self.shared
            .wait_queue_idle(&|| "the backend's outstanding work (`sync`)".to_string())
    }

    fn op_phase(&self, phase: infr_core::precision::Phase) {
        self.shared.precision.set_phase(phase);
    }

    fn moe_paged(&self) -> bool {
        self.moe_pager.lock().unwrap().is_some()
    }

    fn dense_paged(&self) -> bool {
        self.dense_pager.lock().unwrap().is_some()
    }

    fn dense_holds_every_block(&self) -> bool {
        self.dense_pager
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(crate::pager::DensePagerSession::holds_every_block)
    }

    /// Single-row DeltaNet has a strided build (`Recorder::deltanet_strided`); the adapter
    /// refuses the stride on the multi-row paths, which the runner never strides.
    fn deltanet_strided(&self) -> bool {
        true
    }

    /// DiffusionGemma perf slice 3 (docs/models/diffusion-gemma.md): one eager dispatch of
    /// `dg_eb_sample` + a synchronous wait (`Recorder::finish`) — this isn't part of a cached
    /// [`Plan`], it runs once per denoise step right after that step's forward `execute()`, on
    /// the same `logits` buffer the forward just wrote (still GPU-resident).
    fn eb_sample_reduce(
        &self,
        logits: &dyn Buffer,
        u: &dyn Buffer,
        rows: usize,
        dim: usize,
        temp_inv: f32,
        argmax_out: &dyn Buffer,
        entropy_out: &dyn Buffer,
        sampled_out: &dyn Buffer,
    ) -> Result<bool> {
        let rec = self.recorder()?;
        rec.dg_eb_sample(
            logits,
            u,
            argmax_out,
            entropy_out,
            sampled_out,
            rows,
            dim,
            temp_inv,
        );
        rec.finish()?;
        Ok(true)
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────

/// Gate for unit tests that dispatch a cooperative-matrix kernel directly, bypassing the
/// adapter's tiering that would never pick one here: false (with a visible skip line) when `be`
/// lacks the f16 coopmat tier. Without it such a test compiles the kernel anyway, and RADV on an
/// RDNA2 iGPU aborts inside ACO on the unsupported WMMA opcode, taking the whole test binary down.
#[cfg(test)]
pub(crate) fn test_has_f16_coopmat(be: &VulkanBackend, test: &str) -> bool {
    let ok = be.caps().f16_coopmat();
    if !ok {
        eprintln!("skip: {test} needs the 16x16x16 f16 cooperative matrix tier");
    }
    ok
}

/// The default configuration on the device `INFR_DEV` names — and nothing else from the
/// environment — for unit tests that build a backend from an explicit [`Config`]. Without the
/// device, a run pinned to one GPU silently tests another.
#[cfg(test)]
pub(crate) fn test_config() -> Config {
    let mut cfg = Config::default();
    // The tests that count a forward's frees (the pool's block counts, the allocation tallies') see them
    // happen; the ones of the cache itself turn it on (`pool::gpu_tests::recycling_config`).
    cfg.kernels.vulkan.act_recycle_mb = 0;
    cfg.device.dev = VulkanBackend::cfg_from_env()
        .expect("test environment config")
        .device
        .dev
        .clone();
    cfg
}

/// The Vulkan devices the environment lists (GPUs only: CPU devices take no `VulkanN` index), for
/// the unit tests that use more than one device; `None`, saying so, when the listing fails
/// ([`infr_testkit::gpu_devices_or_skip_noted`]).
#[cfg(test)]
pub(crate) fn test_gpus() -> Option<Vec<DeviceInfo>> {
    infr_testkit::gpu_devices_or_skip_noted(VulkanBackend::enumerate_devices_from_env(), |d| {
        d.is_default_pick
    })
}

#[cfg(test)]
#[path = "lib_tests/mod.rs"]
mod tests;

// qwen35 (Qwen3.5) SSM kernels: the GPU conv1d+SiLU and gated-DeltaNet recurrence must match the CPU
// reference. `#[ignore]`d like the rest of the GPU suite: a self-skip without a device would be
// reported as a pass by CI, whose runners have none.
#[cfg(test)]
#[path = "ssm_tests.rs"]
mod ssm_tests;
