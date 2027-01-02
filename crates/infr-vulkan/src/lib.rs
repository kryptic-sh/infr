#![cfg(not(target_os = "macos"))]
//! Vulkan backend (`ash` + SPIR-V). The MVP `Backend` impl.
//!
//! Reference: `ref/llama.cpp/ggml/src/ggml-vulkan/` and its `vulkan-shaders/*.comp`
//! (reuse the tuned quant matmul / dequant / attention shaders). Enable device features
//! `VK_KHR_cooperative_matrix`, `shaderFloat16`, `VK_KHR_16bit_storage`,
//! `VK_KHR_shader_subgroup_extended_types`. See docs/architecture.md.

mod adapter;
mod admissions;
mod alloc;
mod attn_chunk;
#[cfg(test)]
mod attn_flash_few_rows_tests;
#[cfg(test)]
mod attn_mrows_gqa_tests;
#[cfg(test)]
mod attn_mrows_tests;
#[cfg(test)]
mod attn_split_sg_tests;
pub mod bench;
mod buffer;
#[cfg(test)]
mod builtin_accuracy_tests;
mod cached_kernels;
mod caps;
mod compute_kernel;
#[cfg(test)]
mod decode_gemv_sg_tests;
#[cfg(test)]
mod deltanet_sg_tests;
mod device_select;
pub mod ep;
#[cfg(test)]
mod gemv_variant_tests;
mod gpu_wait;
#[cfg(test)]
#[path = "../tests/gpuav_support/mod.rs"]
mod gpuav_support;
mod init;
#[cfg(test)]
mod kernel_precision;
mod kernels;
#[cfg(test)]
mod kq_gemm_tests;
mod kv_spill;
mod lease;
pub mod linear;
mod llc;
mod matmul;
mod memory;
mod memory_plan;
mod multi;
#[cfg(test)]
mod norm_softmax_quant_sg_tests;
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
mod residency;
#[cfg(test)]
mod run_decode_tests;
mod segmenter;
#[cfg(test)]
mod shader_scan;
mod shared;
mod spec;
#[cfg(test)]
mod spec_tests;
mod spirv;
mod staging;
mod subgroup;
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

pub use adapter::{ATTN_MROWS_CHUNK, ATTN_SPLIT, SPLIT_K_END_ROWS};
#[doc(hidden)]
pub use adapter::{FixtureExtraScratch, builtin_fixture_ids, collect_fixture_extra_scratch};
pub use alloc::{GENERIC_WEIGHT_OVERHEAD_BP, VRAM_GUARD_MIN_ALLOC};
pub use buffer::{decode_logits_direct, decode_logits_direct_for, mapped_device_local};
pub use device_select::{DeviceInfo, resolve_infr_dev_index};
pub use ep::{EpBuffer, ExpertParallelBackend, equal_ep_bands, validate_ep_bands};
pub use gpu_wait::{DEFAULT_GPU_WAIT_TIMEOUT_MS, any_backend_poisoned};
pub use kernels::Q2WarpMode;
pub use kv_spill::{
    kv_overflow_no_budget_warning, kv_overflow_vram_cap, kv_spill_armed, kv_stays_in_vram,
    kv_vram_bytes,
};
pub use llc::LlcFigure;
pub use memory_plan::{
    BufferClass, ClassPlacement, HeapInfo, MemoryPlan, PlacementMode, PlacementSetting, UploadMode,
    UploadSetting,
};
pub use p2p::{P2pExport, P2pHandleType, P2pPairOutcome, P2pPlacement, p2p_export_and_import_pair};
pub use pacing::SegmentCuts;
pub use pipeline::{PipelineBackend, PipelineBuffer};
pub use recorder::{
    ActBias, DELTANET_CHUNKED_SHARED_BYTES, DELTANET_PREP_NC_SHARED_BYTES,
    DELTANET_SCAN_Q8_SHARED_BYTES, DELTANET_SPLIT_SHARED_BYTES, EXL3_MROW_MAX, FlashStage,
    GEMV_MROW_M16_ROWS, GateUp, Q8Out, RecordedCmd, Recorder, check_bda_chunk_cap,
    flash_hd256_tile_shared_bytes,
};
pub use staging::{
    WeightLoadCost, staging_ring_bytes, staging_ring_charge_from, staging_ring_price_from,
};
pub use telemetry::{I8cmKqCounts, LinearTierCounts, PagedHandoffCounts, WeightProgress};
pub use tp::{TensorParallelBackend, TpBuffer, TpRole};
pub use tp_allreduce::{AllReduce, AllReduceMode};
pub use tp_sem::{TpExportSemaphore, TpImportSemaphore};
pub use vram::{
    VramInfo, VramProbe, heap_readings_of, prof_vram_checkpoint, prof_vram_session_init,
};

use alloc::*;
use buffer::*;
use device_select::*;
#[cfg(test)]
use init::*;
use kv_spill::*;
use pacing::*;
use probes::*;
use segmenter::*;
use shared::*;
use staging::*;
use telemetry::*;
use vram::*;

/// Shared-memory bytes consumed per query row of a flash-attention prefill tile
/// (`Ss` + `Ps` + `Os` + softmax state + the masked V tiles, at `BN=64` / `HD=128`) of the default
/// builds: the most of `attn_flash` and `attn_flash_partial` (940) and `attn_flash_warp` (972).
/// The opt-in `-DSTAGE` / `-DDEQUANT` builds hold 908 per row plus a 4096-byte slab instead
/// (33,152 B at `BM=32`, 62,208 B at `BM=64`; see `recorder::flash_tile_shared_bytes`). Both the
/// adapter gate and `attention_prefill_flash` check the chosen tile against
/// `maxComputeSharedMemorySize` rather than taking a tile that does not fit. Keep in sync with
/// `attn_flash{,_warp,_partial}.comp`.
pub const FLASH_SHARED_PER_ROW: u32 = 972;
/// Shared-memory bytes consumed per query row of the `attn_flash_own` prefill tile: `Ss`, `Ps`,
/// the per-subgroup rescale scratch, softmax state and the masked V tiles, at `BN=64` /
/// `HD=128`. 588, down from [`FLASH_SHARED_PER_ROW`] because the loop-carried O accumulators
/// need no `Os` slab. The hd=256 `BM=16` build (`attn_flash_own_bm16_hd256`) shares the same
/// per-row 588 B (`HD` splits across its two column bands), 9,408 B at `BM=16`.
/// Keep in sync with `attn_flash_own.comp`.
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
    Backend, SizeSpec,
    backend::{Bindings, Buffer, BufferUsage, Capabilities, KvAllocCost, KvRowAlign, Plan},
    budget::{SpillNouns, SpillTally, spill_report_line},
    config::Config,
    error::Result,
    graph::Graph,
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
    /// one device-address buffer shared by every trellis linear past `EXL3_MROW_MAX` rows,
    /// provisioned at compile, grown when a graph needs more and otherwise reused. Owned by the
    /// backend handle, not `VulkanShared`, for the reason `bda_weight_arena` gives.
    exl3_scratch: Mutex<Option<std::sync::Arc<dyn Buffer>>>,
    /// Resident replacements for paged MoE expert banks: a paged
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
    /// resident bytes)` per layer. Recorded by the seam's weight-load closure
    /// ([`Self::note_paged_layer`]) beside `register_paged_expert`, and removed by a successful
    /// [`Self::promote_moe_layer`], so the safe-point policy's "next un-promoted layer" is the
    /// first entry — a small map read, never a scan of the tensor set. Empty whenever nothing is
    /// paged, and cleared when a pager session is installed.
    moe_paged_layers: Mutex<Vec<(Vec<usize>, u64)>>,
    /// Placeholder for kernel bindings an op leaves unused — see [`Self::unused_binding`].
    unused_binding: OnceLock<Box<dyn Buffer>>,
    /// RoPE frequency tables on the device — see [`Self::rope_freq_table`].
    rope_freq_tables: Mutex<RopeFreqTables>,
    /// The engine configuration this backend reads its knobs from — borrowed (never cloned) at
    /// every read site. Construction-time settings stay fixed for the backend's life; per-run
    /// dispatch knobs may be swapped on a reused backend via [`Self::set_run_cfg`].
    ///
    /// Handed in by [`VulkanBackend::new_with`]: `infr-cli` resolves the config layers once in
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
    /// Stand-in for the group count the linear routes plan against on this test thread, leaving
    /// every dispatch held to the device's own ([`TEST_KERNEL_LIMITS`] moves both).
    pub(crate) static TEST_PLAN_MAX_X: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
    /// Hazard barriers recorded on this test thread take the form of a device without
    /// `synchronization2`.
    pub(crate) static TEST_NO_SYNC2: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The name of a kernel whose next builds on this test thread fail, as a driver error would.
    pub(crate) static TEST_KERNEL_FAIL: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
    /// Whether a build [`TEST_KERNEL_FAIL`] fails on this test thread also stops the server, so
    /// that the forward holds both a failure and a shutdown.
    pub(crate) static TEST_STOP_AT_KERNEL_FAIL: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// How many builds [`TEST_KERNEL_FAIL`] has failed on this test thread.
    pub(crate) static TEST_KERNEL_FAILED_BUILDS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// How many more descriptor sets a recorder on this test thread allocates before the
    /// allocation fails (`None`: no planted failure). A one-shot binding
    /// ([`VulkanBackend::eager_bind`]) fails its allocation at zero and counts nothing down.
    pub(crate) static TEST_DESC_SETS_LEFT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// How many recorders on this test thread have freed their transient Vulkan objects.
    pub(crate) static TEST_TRANSIENTS_FREED: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Whether `DISPATCH_BASE` twin pipeline builds on this test thread fail, as a driver error
    /// would.
    pub(crate) static TEST_TWIN_BUILD_FAIL: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Forces every `DISPATCH_BASE` twin pipeline build on this test thread to fail until dropped,
/// restoring the previous flag even if the test panics.
#[cfg(test)]
pub(crate) struct TwinBuildFailGuard(bool);

#[cfg(test)]
impl TwinBuildFailGuard {
    pub(crate) fn set() -> Self {
        Self(TEST_TWIN_BUILD_FAIL.with(|f| f.replace(true)))
    }
}

#[cfg(test)]
impl Drop for TwinBuildFailGuard {
    fn drop(&mut self) {
        TEST_TWIN_BUILD_FAIL.with(|f| f.set(self.0));
    }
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

    /// Whether the pipeline `shape` makes of `spv` fits this device
    /// ([`caps::KernelLimits::admits`] at the backend's wave64 path), asked once per kernel and
    /// shape.
    pub(crate) fn admits(&self, spv: &'static [u32], shape: spec::Shape) -> bool {
        let shared = &self.shared;
        shared
            .admissions
            .admits(self.kernel_limits(), spv, shape, shared.wave64)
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
        let mut tables = self
            .rope_freq_tables
            .lock()
            .expect("rope_freq_tables lock poisoned");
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

    /// Snapshot `VulkanN` index of the physical device this backend bound.
    pub fn device_index(&self) -> usize {
        self.shared.device_index
    }

    /// `VkPhysicalDeviceIDProperties::deviceUUID` of the physical device this backend bound, or
    /// `None` if the driver reported all zeros.
    pub fn device_uuid(&self) -> Option<[u8; 16]> {
        self.shared.device_uuid
    }

    /// Deterministic summary of this device's resolved [`MemoryPlan`]: heaps, per-class pinned
    /// memory types, fallback types, mapping, upload mode, and special types.
    pub fn memory_plan_dump(&self) -> String {
        self.shared.memory_plan.dump(&self.shared.caps.name)
    }

    /// Whether the int8 GEMVs declare the order they sum in on this device: whether the driver's
    /// part of it is measured there. Where it is not, a precision report files no order.
    pub fn declares_int8_order(&self) -> bool {
        precision::int8_reading(&self.shared.tuning_report.device).is_some()
    }

    /// Borrowed engine configuration — every knob this backend (and the seam code holding it)
    /// steers on. A REFERENCE, never a clone: the adapter reads it inside per-op lowering.
    ///
    /// `pub` because `infr-llama`'s seam reads the paging/KV knobs off the backend it already
    /// holds rather than growing a second env-sourced config of its own.
    pub fn cfg(&self) -> &Config {
        &self.cfg
    }

    /// Swap the [`Config`] read by per-run / dispatch-time knobs ([`Self::cfg`]), returning the
    /// previous one.
    ///
    /// Used by a resident lease so a reused backend observes the current run's dispatch switches
    /// (`kv.*`, `kernels.vulkan.{replay,mmv,mrow,f8_prepack,i8_row_scale,moe_sm_pool,gpu_pos,
    /// fuse_add,delta_strided,vram_guard}`, etc.) without rebuilding the device or re-uploading
    /// weights. Construction-time settings (capabilities, tuning, `max_vram`, `push_desc`,
    /// subgroup width, `gpu_wait_timeout_ms`, `prof.vram`) were resolved once at init and are
    /// unaffected.
    pub fn set_run_cfg(&mut self, cfg: Arc<Config>) -> Arc<Config> {
        std::mem::replace(&mut self.cfg, cfg)
    }
}

/// Whether some attention route of a device reporting `caps` under `cfg` holds scratch that grows
/// with the context depth. The score tile is the non-FA coopmat tier's, which needs the 16x16x16
/// f16 tile. Without it `attn_nc_fa` holds none, but with that tier off a long prefill can take
/// split-K, and a KV cache requested in another format than f16 is expanded whole into an f16
/// scratch: both keep the tile's price as their allowance.
fn attn_scratch_grows_with_depth(
    caps: &Capabilities,
    cfg: &Config,
    tuning: &tuning::Tuning,
) -> bool {
    let kv_prepass = [cfg.kv.type_k, cfg.kv.type_v]
        .into_iter()
        .flatten()
        .any(|dt| dt != infr_core::DType::F16);
    caps.f16_coopmat() || !tuning.attn_nc_fa_enabled || kv_prepass
}

/// Whether a device reporting `caps` under `tuning` routes causal non-SWA `head_dim == 256`
/// prefill through the coopmat FlashAttention-2 tile instead of `nonfa_s`.
fn attn_flash_hd256_active(caps: &Capabilities, tuning: &tuning::Tuning) -> bool {
    caps.f16_coopmat()
        && tuning.flash_hd256
        && caps.max_shared_memory_bytes >= flash_hd256_tile_shared_bytes()
}

// ── Backend impl ──────────────────────────────────────────────────────────────

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Backend for VulkanBackend {
    fn attn_strided(&self) -> bool {
        true
    }

    fn rope_kv_bias(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        "vulkan"
    }

    fn capabilities(&self) -> Capabilities {
        self.shared.caps.clone()
    }

    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        Some(self)
    }

    /// Whether the batched and paged int8 expert GEMMs may run (`moe.int8_experts` and the
    /// lineup is not all-float); the seam's prefill chunk cap asks for it because it only sees
    /// `Capabilities`.
    fn moe_experts_int8(&self) -> Option<bool> {
        Some(self.tuning().moe_int8_experts && !self.tuning().float_lineup(&self.shared.caps))
    }

    /// The batched fp32 K-quant expert GEMM (`gemm.kq_fma`): the seam's prefill chunk cap asks for
    /// it beside [`Self::moe_experts_int8`], since a device without an accelerated int8 dot serves
    /// its MoE chunks from this arm instead of the small-m path the cap bounds.
    fn moe_experts_kq_fma(&self, gemm: &infr_core::backend::MoeExpertGemm) -> Option<bool> {
        Some(adapter::moe_experts_kq_fma_ok(
            self.tuning(),
            self.shared.caps.max_shared_memory_bytes,
            gemm,
        ))
    }

    fn sc_softmax_linear(&self, rows: usize, vocab: usize, ne: usize) -> bool {
        adapter::sc_softmax_linear_plan(self, rows, vocab, ne).is_some()
    }

    /// DiffusionGemma's `sc_embT` build (`embed_transpose.comp`): a table dtype with a build, a
    /// geometry `check_embed_transpose` accepts, and a `[ne, vocab]` element count the kernel's
    /// u32 `dst` indexing holds.
    fn embed_transpose(&self, dtype: infr_core::DType, ne: usize, vocab: usize) -> bool {
        let elems = (ne as u64).saturating_mul(vocab as u64);
        elems <= u64::from(u32::MAX)
            && kernels::embed_transpose_spv(dtype).is_some()
            && infr_core::graph::check_embed_transpose(
                dtype,
                vocab.saturating_mul(ne),
                infr_core::DType::F16,
                vocab.saturating_mul(ne),
                ne,
                vocab,
            )
            .is_ok()
    }

    /// [`Self::embed_transpose`]'s build: one `embed_transpose_*` dispatch from the resident
    /// table's arena address, submitted and waited on.
    fn build_sc_embt(
        &self,
        table: &dyn Buffer,
        dtype: infr_core::DType,
        dst: &dyn Buffer,
        ne: usize,
        vocab: usize,
    ) -> infr_core::Result<()> {
        let rec = self.recorder()?;
        rec.embed_transpose(dtype, table, dst, ne, vocab)?;
        rec.finish()
    }

    /// DiffusionGemma's canvas step (`dg_canvas_step.comp`): a device with `shaderFloat64` (the
    /// kernel's f64 entropy bound) and a canvas within the kernel's workgroup.
    fn device_canvas_step(&self, rows: usize) -> bool {
        self.shared.has_float64 && (1..=infr_core::eb_step::MAX_ROWS).contains(&rows)
    }

    /// [`Self::device_canvas_step`]'s step: one `dg_canvas_step` dispatch, submitted and waited
    /// on.
    fn canvas_step(
        &self,
        bufs: &infr_core::eb_step::CanvasStepBufs<'_>,
        params: &infr_core::eb_step::StepParams,
    ) -> infr_core::Result<()> {
        let rec = self.recorder()?;
        rec.canvas_step(bufs, params)?;
        rec.finish()
    }

    fn act_arena(&self) -> bool {
        self.tuning().memory_act_arena
    }

    fn attn_score_tile(&self) -> bool {
        attn_scratch_grows_with_depth(&self.shared.caps, &self.cfg, self.tuning())
    }

    fn attn_flash_hd256(&self) -> bool {
        attn_flash_hd256_active(&self.shared.caps, self.tuning())
    }

    fn mla_native_q8_weights(
        &self,
        n_head: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        v_head_dim: u32,
    ) -> bool {
        adapter::mla_three_step_static_ok(
            self.tuning(),
            &self.shared.caps,
            self.kernel_limits().workgroup_count[0],
            n_head,
            kv_lora_rank,
            qk_nope_dim,
            v_head_dim,
        )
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
        // The release-build switch stays although one line reads it: it costs a branch at load,
        // and it is the only way to reproduce a read-before-write bug in a RELEASE build, where
        // the debug poison is compiled out and the symptom moves with unrelated code.
        let buf = self.make_alloc(bytes, usage)?;
        #[cfg(debug_assertions)]
        self.fill_buf(&buf, 0xFF)?;
        #[cfg(not(debug_assertions))]
        if self.cfg.debug.poison_uninit {
            self.fill_buf(&buf, 0xFF)?;
        }
        Ok(Box::new(buf))
    }

    fn import_weight(
        &self,
        bytes: std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>,
    ) -> Result<Option<Box<dyn Buffer>>> {
        self.import_weight_impl(bytes)
    }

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

    /// Copy `src` (host slice) into `dst` (device buffer).
    ///
    /// If `dst` is persistently mapped, writes directly through the mapping. Otherwise copies
    /// through staging, then submits a `cmd_copy_buffer` to the compute queue.
    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        // Poisoned: the GPU may still be using that memory (see `gpu_wait`).
        self.shared.live()?;
        let vk_dst = as_own_vk_buf(&self.shared, dst)?;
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
        // Host-visible staging/readback buffers, direct-mapped ReBAR weight blocks, and UMA
        // overflow-spill buffers (`Backing::Vram`): the host writes straight through the mapped
        // pointer. One pass over the bytes, no staging buffer, no `vkCmdCopyBuffer`, no queue
        // stall. Coherent mappings need no explicit flush (`flush_if_non_coherent` is a no-op);
        // non-coherent direct weight mappings flush their atom-aligned range before device use,
        // and `vkQueueSubmit` performs the implicit host-write domain operation.
        if let Some(ptr) = vk_dst.mapped_ptr() {
            // SAFETY: `ptr` maps the `vk_dst.size` bytes of `dst`, which `src` fits (checked
            // above), for as long as `dst` lives. That no other thread and no submitted work
            // uses them meanwhile is `Backend::upload`'s caller's; nothing checks it.
            unsafe { copy_to_mapped(src, ptr, UPLOAD_PAR_MIN, UPLOAD_PAR_CHUNK) };
            vk_dst.flush_if_non_coherent(0, src.len())?;
            return Ok(());
        }

        // ── Staged write: device-local destination with no host mapping ───────────────────────
        // During a weight load this goes through the REUSED, pipelined staging ring; anywhere else
        // (and for a tensor larger than the ring's slot on a non-load path) it is a single
        // synchronous copy.
        if self
            .shared
            .weight_pb
            .lock()
            .expect("weight_pb lock poisoned")
            .is_some()
        {
            return self.upload_staged_ring(vk_dst.buffer, vk_dst.sub_offset as u64, src);
        }

        let staging = self.make_buf(src.len(), Location::CpuToGpu, "upload_staging")?;
        let stg_ptr = staging
            .mapped_ptr()
            .ok_or_else(|| be("staging buffer is not mapped"))?;
        // SAFETY: `staging` was just made `src.len()` bytes long, is mapped at `stg_ptr` and is
        // held by nothing else.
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
            // SAFETY: `cmd` is recording (`one_shot`), which returns only once the copy has run, so
            // both buffers are alive for it. The region is inside both: `check_extent` above, and
            // `staging` is `src.len()` bytes. Both are this device's (`as_own_vk_buf`).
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
        let vk_src = as_own_vk_buf(&self.shared, src)?;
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
            vk_src.invalidate_if_non_coherent(0, dst.len())?;
            // Host-visible (Readback, Staging, or direct-mapped Weights): direct read from the
            // persistently-mapped pointer.
            // SAFETY: `ptr` maps the `vk_src.size` bytes of `src` for as long as `src` lives,
            // `dst.len()` fits them (`check_extent`), and `dst` is the caller's exclusive slice.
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
                // SAFETY: `cmd` is recording (`one_shot`), which returns only once the copy has
                // run. The region is inside both: `check_extent` above, and `staging` is
                // `dst.len()` bytes. Both are this device's (`as_own_vk_buf`).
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
            // SAFETY: `staging` is `dst.len()` bytes, mapped at `ptr`, and the copy that writes it
            // has been waited.
            unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len()) };
            // `staging` dropped here.
        }
        Ok(())
    }

    /// VRAM-first KV-overflow placement banner (see `make_alloc`'s `KvCache` arm). One shot after the
    /// runner's KV loop: how many KV buffers stayed resident in VRAM vs spilled to system RAM, so the
    /// partial split is visible. All-resident (nothing spilled) and all-spilled (whole-host)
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

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        // A poisoned backend builds no pipeline (see `gpu_wait`).
        self.shared.live()?;
        adapter::compile(self, graph)
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        if !self.cfg.prof.vram || !adapter::plan_is_forward(plan) {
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
    /// device that never splits (every healthy discrete GPU) answers no bound, and `execute_chain`
    /// then cuts each chain to the time its cache's last step took (`pacing::chain_steps`), which
    /// depends on the cache and the depth this is not told.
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
        self.moe_pager
            .lock()
            .expect("moe_pager lock poisoned")
            .is_some()
    }

    fn dense_paged(&self) -> bool {
        self.dense_pager
            .lock()
            .expect("dense_pager lock poisoned")
            .is_some()
    }

    fn dense_holds_every_block(&self) -> bool {
        self.dense_pager
            .lock()
            .expect("dense_pager lock poisoned")
            .as_ref()
            .is_some_and(crate::pager::DensePagerSession::holds_every_block)
    }

    /// Every DeltaNet route has a strided build (`-DSTRIDED` on the multi-row kernels and
    /// `deltanet_strided` / `deltanet_decode_strided` for the serial ones).
    fn deltanet_strided(&self) -> bool {
        true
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
        infr_testkit::note_skip(&format_args!(
            "{test} needs the 16x16x16 f16 cooperative matrix tier"
        ));
    }
    ok
}

/// The default configuration on the device `INFR_DEV` names — and nothing else from the
/// environment — for unit tests that build a backend from an explicit [`Config`]. Without the
/// device, a run pinned to one GPU silently tests another.
#[cfg(test)]
pub(crate) fn test_config() -> Config {
    let mut cfg = Config::default();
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
#[path = "lib_tests.rs"]
mod tests;

// qwen35 (Qwen3.5) SSM kernels: the GPU conv1d+SiLU and gated-DeltaNet recurrence must match the CPU
// reference. `#[ignore]`d like the rest of the GPU suite: a self-skip without a device would be
// reported as a pass by CI, whose runners have none.
#[cfg(test)]
#[path = "ssm_tests.rs"]
mod ssm_tests;
