//! `VulkanShared`, the device state a backend and its buffers share.

use super::*;

// ── shared GPU state ──────────────────────────────────────────────────────────

/// A kernel's place in the cache: by name, then by its parameters where it takes
/// `params.glsl`'s (`None` for every other kernel).
pub type KernelCache =
    HashMap<&'static str, HashMap<Option<crate::spec::KernelParams>, crate::ops::ComputeKernel>>;

/// Why the last failed build of each kernel failed, keyed as [`KernelCache`] is.
pub type BuildErrors = HashMap<(&'static str, Option<crate::spec::KernelParams>), String>;

pub struct VulkanShared {
    // NOTE: field declaration order matters for drop.
    // Rust drops struct fields in *declaration order*.  We keep `pool`
    // in a `ManuallyDrop` so we can drop it explicitly before calling
    // `destroy_device` in the `Drop` impl.
    /// The process's shared instance ([`SharedVk`]), which outlives every backend: `Drop` destroys
    /// only the device.
    pub(crate) instance: &'static ash::Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    /// Snapshot `VulkanN` index this backend bound (`select_physical_device`).
    pub(crate) device_index: usize,
    /// `VkPhysicalDeviceIDProperties::deviceUUID` of `physical_device`, if non-zero.
    pub(crate) device_uuid: Option<[u8; vk::UUID_SIZE]>,
    pub(crate) device: ash::Device,
    pub(crate) queue: vk::Queue,
    pub(crate) submit_queue: crate::lease::Queue,
    /// Destroyed by `Drop`, before the device.
    pub(crate) cmd_pools: crate::lease::CmdPools,
    pub(crate) queue_family_index: u32,
    /// The command pool of the one-shot submissions, the weight-staging ring and the
    /// tensor-parallel copies; recorders lease pools of their own ([`Self::cmd_pools`]). Every use
    /// copies the handle out and drops the guard in the same statement, so this lock serialises
    /// nothing: Vulkan's external synchronisation of the pool (allocate, record, free) rests on
    /// callers not driving one backend from two threads at once — under `infr serve` that is the
    /// per-step GPU baton (`StepGate`).
    pub(crate) cmd_pool: Mutex<vk::CommandPool>,
    /// The heap of device memory (see `pool`), the only way to reach it, which tells the VRAM guard
    /// whether a pooled buffer opens a block or lands in one already open. Must be dropped before
    /// the device is destroyed.
    pub(crate) pool: ManuallyDrop<pool::Pool>,
    pub(crate) caps: Capabilities,
    /// VK_EXT_memory_budget enabled → `vram()` can report live free bytes (else total only).
    pub(crate) has_mem_budget: bool,
    /// `shaderFloat64` enabled on the device: the DiffusionGemma canvas step sums its entropy
    /// bound in f64 (`Backend::device_canvas_step`).
    pub(crate) has_float64: bool,
    /// The per-heap ceilings every budget reading is held at ([`heap_free`]), set when the backend
    /// is built ([`probe_budget_ceiling`] or [`wddm_discrete_budget_ceiling`]): `None` where the
    /// driver's free figure drops reliably with this process's allocations, which is the reading
    /// used as it is; else each heap's capped budget. Covers Mesa ANV on a unified-memory iGPU
    /// (whose budget grows with unwritten allocations until pages are touched) and Windows WDDM
    /// discrete cards (whose `heapBudget` starts near 97% of physical VRAM when idle and can
    /// contract under heavy allocation; capped at `memory.wddm_budget_pct`). Unset during
    /// construction, where the readings are used as they are.
    pub(crate) budget_ceiling: OnceLock<Option<BudgetCeiling>>,
    /// `kernels.vulkan.max_vram`, copied off the backend's `Config` at construction: the cap
    /// [`vram_info`] puts on every snapshot (see [`VramInfo::capped`]).
    pub(crate) max_vram: Option<SizeSpec>,
    /// `maxMemoryAllocationSize` — the largest single `vkAllocateMemory` this device accepts
    /// (`VkPhysicalDeviceMaintenance3Properties`, ~4 GiB on RADV). The weight arena
    /// (`reserve_weights`) splits its up-front reservation into blocks no larger than this, since a
    /// single alloc of a whole multi-GiB model is impossible. Falls back to a conservative 1 GiB
    /// (the Vulkan-guaranteed floor) if the device reports 0.
    pub(crate) max_mem_alloc_size: u64,
    /// [`Backend::kv_alloc_cost`], with whether any of it was measured: probed when the backend is
    /// built ([`probe_kv_alloc_cost`]), which needs the rest of this struct to exist first.
    pub(crate) kv_alloc_cost: OnceLock<(KvAllocCost, bool)>,
    /// `maxMemoryAllocationCount`: how many `VkDeviceMemory` objects may exist at once. Every KV
    /// cache buffer is one, so a KV allocation that would pass it is refused by name
    /// ([`admit_memory_allocation`]) instead of failing inside the driver.
    pub(crate) max_memory_allocations: u64,
    /// `VkPhysicalDeviceLimits::nonCoherentAtomSize` (floored at 1): alignment granularity for
    /// `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges` on non-coherent direct
    /// weight mappings.
    pub(crate) non_coherent_atom_size: u64,
    /// Live `VkDeviceMemory` objects this backend allocated itself rather than through the pool:
    /// every [`Backing::External`] (a P2P export or import, `p2p.rs`, and the `uma_probe` test's
    /// host-pointer import) and every [`Backing::Imported`] (zero-copy host weight import under
    /// `memory.placement=system`, `alloc/import.rs`), each counted where it is made and balanced
    /// in `VkBuffer::drop`. The backend's mapped placements (`alloc_vram_mapped`) are heap blocks,
    /// so they are not here.
    pub(crate) raw_memory_allocations: AtomicU64,
    /// `maxPushConstantsSize` and the compute workgroup limits — every kernel's push block and
    /// `LocalSize` are checked against THESE rather than against the floors Vulkan merely
    /// guarantees (see `ops::try_make_compute_kernel`, which refuses an oversize kernel by name
    /// instead of building a pipeline the spec forbids).
    pub(crate) kernel_limits: crate::caps::KernelLimits,
    /// Which kernels have been asked against those limits, and the answers.
    pub(crate) admissions: crate::admissions::Admissions,
    /// Declare round-to-nearest-even for 16-bit floats on every kernel that has an f16 type (see
    /// [`spirv::with_rte_f16`]). Set once, during construction and before any such kernel is built,
    /// and only where the driver was OBSERVED to round an f32→f16 conversion some other way — see
    /// [`VulkanBackend::arm_f16_rounding`].
    pub(crate) rte_f16: AtomicBool,
    /// The native wave64 path (`SubgroupMode::Native { width: 64, .. }`): a wave64-only device
    /// (GCN), or one forced onto it by `kernels.vulkan.force_wave64` / `subgroup_width=64`. Every
    /// subgroup pipeline runs natively at 64 lanes, with cooperative-matrix tiers off.
    pub(crate) wave64: bool,
    /// The compute stage reports subgroup shuffle operations (`VK_SUBGROUP_FEATURE_SHUFFLE_BIT`),
    /// which `hadamard.comp`'s `-DHAD_SHUFFLE` builds (`subgroupShuffleXor`) need.
    pub(crate) subgroup_shuffle: bool,
    /// No matrix units and no fast int8 dot: seeds the submit splitter even on a discrete GPU.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the test of the seeded submit cap reads it")
    )]
    pub(crate) slow_device: bool,
    /// Set once the int8 coopmat accumulator-layout known-answer probe has run on this device:
    /// `Some(layout)` = this driver lays the fragment out in a layout an int8 coopmat GEMM build
    /// reads, `None` = the probe refused. UNSET when the probe was never run, which is every run
    /// that could not dispatch an int8 coopmat GEMM, so the probe's init cost is only paid by a
    /// run that could use one. Read through [`VulkanBackend::i8cm_layout`], where unset means "not
    /// usable".
    pub(crate) i8cm_layout: OnceLock<Option<crate::caps::I8cmLayout>>,
    /// Probed `VK_NV_cooperative_vector` INT8-in / INT32-result combo support (for quantized
    /// `Q8_0` / `Q4_K` / `INT8` coopvec GEMVs).
    pub(crate) coopvec_i8_i32: bool,
    /// Probed `VK_NV_cooperative_vector` E4M3 FP8-in / F32-result combo support.
    #[expect(
        dead_code,
        reason = "probed for opt-in E4M3 FP8 coopvec GEMV pending hardware validation"
    )]
    pub(crate) coopvec_f8_f32: bool,
    /// Whether the 8x8 f32 accumulator-layout probe passed on this device. Unset where
    /// `attn_flash.cm8` did not engage, and then the probe never ran. Read through
    /// [`VulkanBackend::attn_cm8_ready`].
    pub(crate) cm8_layout_ok: OnceLock<bool>,
    /// The `attn_flash_cm8` builds whose pipeline this device refused, so that each is tried once.
    /// Read through [`VulkanBackend::attn_cm8_takes`].
    pub(crate) cm8_refused: std::sync::Mutex<Vec<&'static str>>,
    /// `VK_KHR_push_descriptor` loader, when the device supports it — every dispatch's
    /// descriptor binding then records via `cmd_push_descriptor_set` (`recorder/binding.rs`,
    /// `bind_descriptors`) instead of a pooled `alloc_set` + `update_descriptor_sets` +
    /// `cmd_bind_descriptor_sets` per op. `None` falls back to the pooled path.
    pub(crate) push_descriptor: Option<ash::khr::push_descriptor::Device>,
    /// `VK_KHR_external_memory_fd` loader (`vkGetMemoryFdKHR` / `vkGetMemoryFdPropertiesKHR`), when
    /// the device enabled it. `Some` is the gate for the host-less cross-device P2P transport (a
    /// buffer's memory exported as an fd on one backend and imported on another — see `p2p.rs`).
    /// `None` on any device/driver without the extension, in which case no P2P path is offered and
    /// the default single-device behaviour is unchanged.
    pub(crate) external_memory_fd: Option<ash::khr::external_memory_fd::Device>,
    /// True when this device enabled `VK_EXT_external_memory_dma_buf`, so the P2P export/import may
    /// use the dma-buf handle type (the cross-GPU-portable one on Linux) in addition to opaque-fd.
    pub(crate) has_dma_buf: bool,
    /// True when this device enabled `VK_EXT_external_memory_host` (used by `alloc/import.rs`
    /// under `memory.placement=system` and by `uma_probe.rs`).
    pub(crate) external_memory_host: bool,
    /// Cached result of the one-time throwaway-backend safety check for importing a read-only
    /// host mapping via `VK_EXT_external_memory_host` (guards against drivers such as Mesa ANV
    /// that accept `vkAllocateMemory` and lose the device on the next submit). Unset until a
    /// host pointer first passes `vkGetMemoryHostPointerPropertiesEXT`.
    pub(crate) read_only_import_ok: OnceLock<bool>,
    /// The device's `VkPhysicalDeviceDriverProperties::driverID`, `None` when the device does not
    /// report one. A P2P import is refused unless both devices report the same driver
    /// (`p2p::import_same_driver`).
    pub(crate) driver_id: Option<vk::DriverId>,
    /// `VK_KHR_external_semaphore_fd` loader for the explicit timeline semaphore export/import
    /// primitives in `tp_sem.rs` (`tp_export_timeline`, `tp_import_timeline`,
    /// `tp_submit_copy_signal`, `tp_submit_copies_wait`). `crate::tp_allreduce::AllReduce` now
    /// orders P2P publish before gather via bounded sliced host publish-fence waits
    /// (`AllReduceMode::P2pHostFence`) so no cross-device wait is ever pending on a lost rank.
    pub(crate) external_semaphore_fd: Option<ash::khr::external_semaphore_fd::Device>,
    /// Generic cache of compute kernels by name and parameters (see `cached_kernels.rs`).
    pub(crate) kernels: Mutex<KernelCache>,
    /// Compute kernel names requested through `kernel_inner` since creation or the last
    /// [`VulkanBackend::reset_run_state`]. Used by [`VulkanBackend::used_kernel_names`] so a
    /// reused resident backend reports only the current run's kernels rather than every pipeline
    /// cached by earlier runs.
    pub(crate) used_kernels: Mutex<std::collections::HashSet<&'static str>>,
    /// For [`VulkanBackend::build_error`].
    pub(crate) build_errors: Mutex<BuildErrors>,
    /// `DISPATCH_BASE` twins of kernels whose dispatches the work bound cut into ranges, by
    /// kernel name and parameters (see `VulkanBackend::dispatch_base_pipeline`).
    pub(crate) base_pipelines:
        Mutex<HashMap<(&'static str, Option<crate::spec::KernelParams>), vk::Pipeline>>,
    /// The work bound on one dispatch and one submit (`crate::work`).
    pub(crate) work: crate::work::WorkModel,
    /// Device pipeline cache, seeded from disk at init and persisted back (see `pcache.rs`) so
    /// pipeline creation after the first-ever launch reuses cached driver binaries. Null when
    /// creation failed (caching is then simply off — Vulkan accepts a null cache everywhere).
    pub(crate) pipeline_cache: vk::PipelineCache,
    /// Disk persistence for `pipeline_cache`; `None` = INFR_PIPELINE_CACHE=0 or no cache dir.
    pub(crate) pcache: Option<crate::pcache::PcachePersist>,
    /// Active weight-load progress bar (see [`VulkanBackend::weight_progress`]). Every
    /// `BufferUsage::Weights` allocation advances it, so no model loader can forget to tick it.
    pub(crate) weight_pb: Mutex<Option<indicatif::ProgressBar>>,
    /// Cumulative device-local bytes THIS backend has committed (pooled/dedicated allocations +
    /// weight-arena blocks). The VRAM budget guard's fallback accounting when
    /// VK_EXT_memory_budget is absent — the live per-heap budget is preferred when present
    /// (it also sees other processes' VRAM).
    pub(crate) device_used: AtomicU64,
    /// Cumulative bytes currently held in dedicated mapped spill/staging allocations
    /// (`Backing::Vram { spilled: true, .. }`: UMA overflow spill, `kv.overflow` host KV,
    /// system-placed host staging). Excluded from `device_used` so `device_local_room` sees the
    /// device-local heap alone, and added to `device_used` by [`VulkanBackend::budget_snapshot`]
    /// on unified-memory devices without `VK_EXT_memory_budget`, where `total` counts every heap.
    pub(crate) spilled_used: AtomicU64,
    /// Concurrently-live [`BufferUsage::Activations`] bytes, and the high-water mark that figure
    /// has reached since this backend was built (`DeviceMemory::activation_peak`).
    ///
    /// The seam's activation reserve is a PREDICTION of `act_peak`, and nothing else in the tree
    /// observes the predicted quantity — so a reserve could be wrong by a factor and only show up
    /// as a mid-prefill allocation failure on some unrelated model. These two counters are what
    /// make the prediction checkable: the runner compares them against what it reserved when a
    /// generation ends. Charged in `make_alloc` (the single funnel every `Activations` allocation
    /// takes) and released in `VkBuffer::drop` via its `act_bytes`.
    pub(crate) act_live: AtomicU64,
    pub(crate) act_peak: AtomicU64,
    /// The `prof.vram` checkpoints' state ([`vram_checkpoint`]).
    pub(crate) vram_checkpoints: VramCheckpoints,
    /// Record-once decode recordings made since this backend was built
    /// ([`VulkanBackend::decode_recordings`]).
    pub(crate) decode_recordings: AtomicU64,
    /// Whether the replay binding-mismatch debug notice has already been emitted for this
    /// backend, so an alternating caller logs once per session rather than on every token.
    pub(crate) replay_rebound_logged: AtomicBool,
    /// [`VulkanBackend::decode_refusal`].
    pub(crate) decode_refusal: Mutex<Option<&'static str>>,
    /// Chains declined for want of a pace ([`VulkanBackend::chains_unpaced`]).
    pub(crate) chains_unpaced: AtomicU64,
    /// What each dispatch computed in, once a caller asks for it
    /// ([`VulkanBackend::record_precision`]).
    pub(crate) precision: precision::PrecisionLog,
    /// Countdown to a forced dense placement-epoch move
    /// ([`VulkanBackend::force_dense_epoch_move_after`]); `0` = none pending.
    pub(crate) dense_epoch_move_in: AtomicU64,
    /// What the int8 coopmat K-quant prefill GEMM has recorded ([`VulkanBackend::i8cm_kq_counts`]).
    pub(crate) i8cm_kq_counts: [AtomicU64; 3],
    /// What the multi-row GEMVs and the dp4a K-quant GEMM have recorded
    /// ([`VulkanBackend::linear_tier_counts`]).
    pub(crate) linear_tier_counts: [AtomicU64; 3],
    /// The adapter's `execute_static` calls ([`VulkanBackend::static_executes`]).
    pub(crate) static_executes: AtomicU64,
    /// The opt-in paged-MoE decode handoff's attempts, outcomes and id-GEMV dispatch form
    /// ([`VulkanBackend::paged_handoff_counts`]).
    pub(crate) paged_handoff: [AtomicU64; 5],
    /// Arena barriers recorded around pager staging copies ([`VulkanBackend::arena_barriers`]).
    pub(crate) arena_barriers: AtomicU64,
    /// SUBMIT SPLITTER: the most dispatches `execute_static` will record into one command buffer
    /// before submitting it and opening the next (`0` = unlimited, never split).
    ///
    /// The GPU hang watchdog is armed per SUBMIT, so a forward pass recorded as one command buffer
    /// is one indivisible watchdog job. On a 2-CU integrated part that job is ~2.05 s of real GPU
    /// work and the device kills it at ~2.06 s — a margin so thin it was a coin flip, which is the
    /// `ring gfx_0.0.0 timeout` -> `VK_ERROR_DEVICE_LOST` this exists to prevent. Splitting the
    /// SAME work across N command buffers divides the per-job duration by N without removing any
    /// work: the segments still run back-to-back on the queue (`finish_nowait`, no host sync), the
    /// watchdog just gets N short jobs to watch instead of one long one.
    ///
    /// Seeded from `infr_core::initial_submit_dispatch_cap` (a cap for integrated and slow
    /// discrete devices, unlimited on every other discrete one — a dGPU forward is tens of ms and
    /// must not pay for barriers it does not need; the slow-discrete seed protects prefill only,
    /// see `split_prefill_only` and `decode_submit_cap`) and then RE-TUNED from measurement after
    /// every forward (`infr_core::submit_cap_from_measurement`), so the bound tracks whatever the
    /// device actually is rather than a table of magic numbers.
    pub(crate) submit_dispatch_cap: AtomicUsize,
    /// Decode's own cap, where [`Self::separate_decode_cap`] gives it one: `0` until one decode
    /// step passes the danger threshold (`VulkanBackend::observe_replay`).
    pub(crate) decode_dispatch_cap: AtomicUsize,
    /// Decode has a cap apart from prefill's (`pacing::separate_decode_cap`), so a slow prefill
    /// leaves it whole. Fixed at start.
    pub(crate) separate_decode_cap: bool,
    /// Cap is only a `slow_device` seed: decode ignores it until a measured forward tightens it.
    pub(crate) split_prefill_only: AtomicBool,
    /// An explicit `submit.initial_dispatches = 0` (`INFR_TUNE=submit.initial_dispatches=0`) was
    /// configured: the splitter is OFF for the life of the backend, and `observe_forward` never
    /// arms it. Distinguished from the discrete non-slow-class derived default of `0`, which starts
    /// unsplit and arms if a forward exceeds `SUBMIT_DANGER_NS`.
    pub(crate) submit_split_disabled: bool,
    /// Nanoseconds per timestamp tick for the per-SEGMENT GPU timing every non-persistent
    /// [`Recorder`] writes (a timestamp before its first command and after its last), or `None`
    /// when the compute queue family reports no timestamp bits. See [`ForwardClock`].
    pub(crate) segment_ts_period: Option<f32>,
    /// The queue family's `timestampValidBits`: a timestamp counts modulo two to this power, so
    /// an interval is the difference of two stamps under that mask (`work::ticks_between`).
    pub(crate) segment_ts_bits: u32,
    /// `hostQueryReset` is enabled: query pools are reset from the host at creation, so a
    /// timestamp whose command buffer never ran reads as unavailable rather than undefined.
    pub(crate) host_query_reset: bool,
    /// `synchronization2` is enabled (every Vulkan 1.3 device): the recorder's hazard barriers name
    /// storage accesses alone (`recorder/hazard.rs`). Without it they name every shader read.
    pub(crate) sync2: bool,
    /// Sum of every completed segment's GPU interval (ns), added by `Recorder::finish` and
    /// `PendingSegment::wait`. [`ForwardClock`] diffs it around a forward.
    pub(crate) segment_gpu_ns: AtomicU64,
    /// Completed segments that carried no GPU interval (no timestamp support). A forward with any
    /// such segment is judged by its wall time instead — see [`ForwardClock::observe`].
    pub(crate) untimed_segments: AtomicU64,
    /// Segments a forward closed and submitted before its recording ended, by cause — see
    /// [`SegmentCuts`].
    pub(crate) segment_cuts: [AtomicU64; SegmentCut::COUNT],
    /// Dispatches the work bound recorded as several ranges ([`VulkanBackend::work_splits`]).
    pub(crate) work_splits: AtomicU64,
    /// The ranges those dispatches were recorded as ([`VulkanBackend::work_split_ranges`]).
    pub(crate) work_split_ranges: AtomicU64,
    /// The dispatch count of the last forward fed to `VulkanBackend::observe_forward`.
    pub(crate) last_forward_dispatches: AtomicU64,
    /// Estimated GPU time of every dispatch the work bound has counted, ns: what a forward's
    /// report sets beside its measured GPU time ([`ForwardClock`]).
    pub(crate) work_estimated_ns: AtomicU64,
    /// The per-device kernel parameters, resolved once at creation (`tuning::resolve`). Every
    /// kernel choice reads its field here; nothing looks a parameter up by name.
    pub(crate) tuning: tuning::Tuning,
    /// Where each of [`Self::tuning`]'s values came from, for `infr tune show`.
    pub(crate) tuning_report: tuning::TuningReport,
    /// The directory the last-level cache figure is kept in (`crate::llc`): the infr cache
    /// directory, `None` when `kernels.vulkan.pipeline_cache_disk` is off or there is none.
    pub(crate) llc_store: Option<std::path::PathBuf>,
    /// `device.llc_bytes` as settled on first read ([`VulkanBackend::llc`]): a setting or row, a
    /// kept measurement, or a sweep run then. Unset until something reads it, so an open costs
    /// nothing for a figure no decision reads yet.
    pub(crate) llc: OnceLock<llc::LlcFigure>,
    /// Per-device memory placement plan and per-heap byte accounting, resolved once at device open
    /// ([`memory_plan::MemoryPlan`]).
    pub(crate) memory_plan: memory_plan::MemoryPlan,
    /// VRAM-first KV-overflow placement tally (`INFR_KV_OVERFLOW`): how many `BufferUsage::KvCache`
    /// buffers landed in device-local VRAM vs spilled to system RAM, and their byte totals. Purely
    /// for the one-shot placement banner (`kv_overflow_report`) so the user sees the resident/spilled
    /// split; the actual budgeting is `device_used` alone. All 0 when the flag is off. The
    /// bookkeeping (and the cumulative-cap gate) is the shared [`SpillTally`].
    pub(crate) kv_spill: SpillTally,
    /// The device memory `INFR_KV_OVERFLOW`'s VRAM-first placement leaves free below the guard's
    /// budget: a KV buffer goes to device memory only when at least this much is left after it
    /// ([`kv_stays_in_vram`]). Set by the runner before it allocates a session's cache
    /// (`DeviceMemory::set_kv_spill_reserve`); `0` until then.
    pub(crate) kv_spill_reserve: AtomicU64,
    /// Reused staging ring for weight uploads (see [`StagingRing`]). Built lazily on
    /// the first staged weight upload of a load and torn down with the weight scope.
    pub(crate) staging_ring: Mutex<Option<StagingRing>>,
    /// Where the weight-load staging ring lives on this device, resolved on first use
    /// ([`VulkanBackend::weight_ring_placement`]) so the price a fit reads and the ring the load
    /// allocates are one answer even if the driver's budget reading moves between them.
    pub(crate) ring_placement: OnceLock<RingPlacement>,
    /// The bound on every host wait for GPU work, and the poisoned state a failed wait leaves
    /// (see `gpu_wait`).
    pub(crate) gpu_wait: gpu_wait::GpuWait,
    /// Query and descriptor pools from dropped `PendingSegment`/`RecordedCmd` instances whose wait
    /// was refused (e.g. under a `QueueHold`) while the device was still live; destroyed in
    /// `Drop(&mut self)` after `wait_queue_idle` drains the queue.
    pub(crate) leaked_transients: Mutex<LeakedTransients>,
    /// Bounded cache of idle timestamp query pools for reuse across segments (`open_segment_stamps`
    /// and `WatchStamps`), destroyed in `Drop(&mut self)` before `vkDestroyDevice`.
    pub(crate) stamp_query_pools: StampQueryPools,
}

/// Maximum idle timestamp query pools retained on [`VulkanShared`] for segment and work-watch
/// reuse; pools returned past this bound are destroyed immediately.
const MAX_IDLE_STAMP_POOLS: usize = 32;

/// A timestamp query pool handle paired with its allocated query count (`capacity`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StampQueryPool {
    pub(crate) pool: vk::QueryPool,
    pub(crate) capacity: u32,
}

impl StampQueryPool {
    /// Null handle sentinel (untimed segment or unallocated watch pool).
    pub(crate) const NULL: Self = Self {
        pool: vk::QueryPool::null(),
        capacity: 0,
    };

    /// Whether this handle is null (`vk::QueryPool::null()`).
    pub(crate) fn is_null(self) -> bool {
        self.pool == vk::QueryPool::null()
    }
}

/// Bounded best-fit cache of reusable query pool handles keyed by query capacity.
struct QueryPoolCache<H> {
    idle: Vec<(H, u32)>,
    cap: usize,
}

impl<H> QueryPoolCache<H> {
    fn new(cap: usize) -> Self {
        Self {
            idle: Vec::with_capacity(cap),
            cap,
        }
    }

    /// Take the smallest idle pool whose `capacity >= needed` (breaking ties by most recently
    /// returned), or `None` when `needed == 0` or no idle pool fits.
    fn take(&mut self, needed: u32) -> Option<(H, u32)> {
        if needed == 0 {
            return None;
        }
        let idx = self
            .idle
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, (_, cap))| *cap >= needed)
            .min_by_key(|(_, (_, cap))| *cap)
            .map(|(i, _)| i)?;
        Some(self.idle.swap_remove(idx))
    }

    /// Return `(handle, capacity)` to the cache, or return `Some(handle)` for immediate destruction
    /// when `capacity == 0` or the cache is already at `self.cap`.
    fn put(&mut self, handle: H, capacity: u32) -> Option<H> {
        if capacity == 0 || self.idle.len() >= self.cap {
            return Some(handle);
        }
        self.idle.push((handle, capacity));
        None
    }

    fn drain(&mut self) -> impl Iterator<Item = H> + '_ {
        self.idle.drain(..).map(|(handle, _)| handle)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.idle.len()
    }
}

/// Reusable timestamp `vk::QueryPool` cache on [`VulkanShared`], guarded by its own mutex and
/// destroyed in `VulkanShared::drop` before `vkDestroyDevice`.
pub struct StampQueryPools {
    cache: Mutex<QueryPoolCache<vk::QueryPool>>,
    #[cfg(test)]
    created: AtomicUsize,
}

impl Default for StampQueryPools {
    fn default() -> Self {
        Self {
            cache: Mutex::new(QueryPoolCache::new(MAX_IDLE_STAMP_POOLS)),
            #[cfg(test)]
            created: AtomicUsize::new(0),
        }
    }
}

#[cfg(test)]
impl StampQueryPools {
    /// Timestamp query pools created so far on this device.
    pub(crate) fn created(&self) -> usize {
        self.created.load(Ordering::Relaxed)
    }
}

/// Vulkan pools parked on [`VulkanShared`] when a segment or recording drops without waiting on a
/// still-live device (e.g. under a [`QueueHold`](crate::lease::QueueHold)).
#[derive(Default)]
pub struct LeakedTransients {
    query_pools: Vec<vk::QueryPool>,
    desc_pools: Vec<vk::DescriptorPool>,
}

// SAFETY: `VulkanShared` is safe to transfer across threads:
// - `instance` (`&'static ash::Instance`) comes from `SharedVk`, which is `Send + Sync` and
//   lives for the rest of the process (`vkDestroyInstance` is never called).
// - `physical_device` (`vk::PhysicalDevice`) is an immutable handle owned by that never-destroyed
//   instance.
// - `device` (`ash::Device`), `queue`, `cmd_pool`, `pipeline_cache`, and the extension loaders
//   (`push_descriptor`, `external_memory_fd`, `external_semaphore_fd`) belong solely to this
//   device state; `vkDestroyDevice` and handle teardown run only in `Drop(&mut self)` after
//   `wait_queue_idle` drains GPU work and `ManuallyDrop::drop(&mut self.pool)` frees the pool.
// - Every other field is either immutable, `OnceLock`, atomic, or `Mutex`-guarded (`pool`,
//   `cmd_pools`, `submit_queue`, `admissions`, `kernels`, `build_errors`, `base_pipelines`,
//   `work`, `pcache`, `weight_pb`, `vram_checkpoints`, `decode_refusal`, `precision`,
//   `staging_ring`, `gpu_wait`, `leaked_transients`, `stamp_query_pools`).
unsafe impl Send for VulkanShared {}

// SAFETY: Concurrent access through `&VulkanShared` is sound:
// - `instance` (`&'static ash::Instance` from `SharedVk`) is shared without a lock because
//   `ash::Instance` is `Send + Sync`, `vkDestroyInstance` (the only instance operation requiring
//   external host synchronization) is never called, and every instance/physical-device query and
//   `vkCreateDevice` call made through it is read-only / host-synchronized per the Vulkan spec.
// - `physical_device` is immutable and passed only to read-only physical-device queries and
//   `vkCreateDevice` while `instance` stays alive for the process.
// - `device` (`ash::Device`) and the extension loaders are `Send + Sync` dispatch tables whose
//   device stays alive until `Drop(&mut self)`; `pipeline_cache` is passed only to
//   `vkCreateComputePipelines` and `vkGetPipelineCacheData` (which require no external host
//   synchronization in Vulkan) until `Drop(&mut self)` destroys it.
// - Shared mutable fields synchronize via `OnceLock`, atomics (including `memory_plan` and
//   `kv_spill`), or `Mutex` (`pool`, `cmd_pools`, `submit_queue`, `admissions`, `kernels`,
//   `build_errors`, `base_pipelines`, `work`, `pcache`, `weight_pb`, `vram_checkpoints`,
//   `decode_refusal`, `precision`, `staging_ring`, `gpu_wait`, `leaked_transients`,
//   `stamp_query_pools`).
// - `cmd_pool` (whose `Mutex` only guards copying the handle out, not allocate/free calls) and
//   direct submits to `queue` that bypass `submit_queue` (in `staging.rs` and
//   `tp_sem.rs::tp_submit_wait_free`) rely on callers serialising use of a backend across
//   threads (e.g. `StepGate` under `infr serve`).
unsafe impl Sync for VulkanShared {}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanShared {
    /// Live `VkDeviceMemory` objects: every block the pool's heap holds (shared, personal and
    /// dedicated, the backend's mapped placements from `alloc_vram_mapped` among them) plus those
    /// this backend allocated itself, which are a P2P export or import (`p2p.rs`,
    /// `Backing::External`) and host-pointer imports (`Backing::Imported` and the UMA probe).
    /// Takes the pool's lock to sum the adapter's per-type counters, so it is for `prof.vram`,
    /// tests and the KV allocation-count check (`admit_memory_allocation`, once per KV buffer),
    /// not for every allocation. [`VulkanBackend::device_memory_allocations`] is this count.
    pub(crate) fn memory_objects(&self) -> u64 {
        self.pool.blocks() + self.raw_memory_allocations.load(Ordering::Relaxed)
    }

    /// What `prof.vram` reads around a forward: [`VulkanShared::memory_objects`] and the blocks
    /// the pool has opened so far ([`pool::Pool::opens`]).
    pub(crate) fn memory_counts(&self) -> MemoryCounts {
        MemoryCounts {
            objects: self.memory_objects(),
            opens: self.pool.opens(),
        }
    }

    /// Debounced disk save of the pipeline cache — call after a NEW pipeline lands so long-lived
    /// processes (serve) persist without waiting for a clean Drop.
    pub(crate) fn persist_pipeline_cache(&self) {
        if let Some(pc) = &self.pcache {
            pc.maybe_save(&self.device, self.pipeline_cache);
        }
    }

    /// Free an allocation of a buffer in `location`, and balance what `make_buf_ex` charged for
    /// it: per-heap accounting in [`MemoryPlan`] and the budget guard's fallback tally.
    pub(crate) fn free_pooled(&self, alloc: Allocation, location: Location) {
        self.memory_plan.release(alloc.memory_type(), alloc.size());
        if location == Location::GpuOnly {
            self.device_used.fetch_sub(alloc.size(), Ordering::Relaxed);
        }
        self.pool.free(alloc);
    }

    /// [`Backend::kv_alloc_cost`] and whether any of it was measured, probing if it has not been
    /// yet ([`probe_kv_alloc_cost`]; the backend's construction does it first).
    pub(crate) fn kv_alloc_cost(&self) -> (KvAllocCost, bool) {
        *self.kv_alloc_cost.get_or_init(|| probe_kv_alloc_cost(self))
    }

    /// Acquire a timestamp `vk::QueryPool` with at least `needed` queries, reusing an idle pooled
    /// handle when one fits or creating a new pool otherwise. Returns `None` if `needed == 0` or
    /// `vkCreateQueryPool` fails.
    pub(crate) fn acquire_stamp_query_pool(&self, needed: u32) -> Option<StampQueryPool> {
        if needed == 0 {
            return None;
        }
        {
            let mut cache = self
                .stamp_query_pools
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((pool, capacity)) = cache.take(needed) {
                return Some(StampQueryPool { pool, capacity });
            }
        }
        // SAFETY: `self.device` is live while `&self` is borrowed and the create info is a
        // temporary.
        let pool = unsafe {
            self.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(needed),
                None,
            )
        }
        .ok()?;
        #[cfg(test)]
        self.stamp_query_pools
            .created
            .fetch_add(1, Ordering::Relaxed);
        Some(StampQueryPool {
            pool,
            capacity: needed,
        })
    }

    /// Return a completed timestamp query pool to [`Self::stamp_query_pools`] for reuse, or
    /// destroy it immediately if the cache is already at capacity. No-op when `sqp` is null or
    /// the backend has been poisoned.
    ///
    /// # Safety
    ///
    /// `sqp.pool` is either null or a query pool created on `self.device` with `sqp.capacity`
    /// queries that no pending GPU submission references.
    pub(crate) unsafe fn release_stamp_query_pool(&self, sqp: StampQueryPool) {
        if sqp.is_null() || self.poisoned() {
            return;
        }
        let excess = {
            let mut cache = self
                .stamp_query_pools
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.put(sqp.pool, sqp.capacity)
        };
        if let Some(qp) = excess {
            // SAFETY: caller guarantees `qp` belongs to `self.device` and no pending submission
            // references it.
            unsafe { self.device.destroy_query_pool(qp, None) };
        }
    }

    /// Park pools owned by an unwaited segment or recording so [`Drop`] can destroy them once
    /// `wait_queue_idle` drains the device.
    pub(crate) fn park_leaked_transients(
        &self,
        query_pools: impl IntoIterator<Item = vk::QueryPool>,
        desc_pools: impl IntoIterator<Item = vk::DescriptorPool>,
    ) {
        let mut leaked = self
            .leaked_transients
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        leaked.query_pools.extend(
            query_pools
                .into_iter()
                .filter(|&p| p != vk::QueryPool::null()),
        );
        leaked.desc_pools.extend(
            desc_pools
                .into_iter()
                .filter(|&p| p != vk::DescriptorPool::null()),
        );
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for VulkanShared {
    fn drop(&mut self) {
        // Also the pipeline cache's TRIPWIRE verdict (see `pcache.rs`): a lost device, or work
        // that never completed, poisons the backend (`gpu_wait`), and that is sticky — so this
        // one bounded drain doubles as "did this run hang the GPU?", with no flag to thread
        // through every submit site.
        let hung = self
            .wait_queue_idle(&|| "the device's outstanding work at teardown".to_string())
            .is_err();
        if hung {
            // Something the GPU may still be running references the device's objects, and
            // destroying an object in use is undefined behaviour unless the device is lost. Only
            // the pipeline-cache verdict runs (it touches no device object when it discards);
            // the device, its allocator and everything else are leaked to the process exit.
            if let Some(pc) = &self.pcache {
                pc.finish(&self.device, self.pipeline_cache, true);
            }
            return;
        }
        // SAFETY: `Drop` holds `&mut self` (the last `Arc<VulkanShared>` is gone, so no buffer,
        // lease, pending segment or recording still references this device), and `wait_queue_idle`
        // succeeded above (a failed wait returned early and leaked everything). Every handle
        // destroyed below belongs to `self.device`, is no longer in use by the GPU, and is
        // destroyed once before `destroy_device`; the process-wide `&'static ash::Instance`
        // outlives the device.
        unsafe {
            self.gpu_wait.destroy(&self.device);
            {
                let map = self
                    .base_pipelines
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for p in map.values() {
                    self.device.destroy_pipeline(*p, None);
                }
            }
            {
                let map = self
                    .kernels
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for k in map.values().flat_map(HashMap::values) {
                    // SAFETY: built on this device; the queue drained above, so none is in use,
                    // and the cache goes with `self`.
                    crate::ops::destroy_compute_kernel(&self.device, k);
                }
            }
            // Persist the pipeline cache (final save — the debounced mid-run saves may have
            // missed the tail) and destroy it. On a LOST device this discards the file instead of
            // saving it, and either way it disarms this process's tripwire marker.
            if let Some(pc) = &self.pcache {
                pc.finish(&self.device, self.pipeline_cache, false);
            }
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            // Destroy command pool.
            let pool = *self
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.device.destroy_command_pool(pool, None);
            // Every `CmdLease` holds this struct alive, so none is left.
            self.cmd_pools.destroy();
            {
                let mut stamps = self
                    .stamp_query_pools
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for qp in stamps.drain() {
                    self.device.destroy_query_pool(qp, None);
                }
            }
            {
                let mut leaked = self
                    .leaked_transients
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for qp in leaked.query_pools.drain(..) {
                    self.device.destroy_query_pool(qp, None);
                }
                for dp in leaked.desc_pools.drain(..) {
                    self.device.destroy_descriptor_pool(dp, None);
                }
            }
            // Drop the allocator *before* destroying the device.
            ManuallyDrop::drop(&mut self.pool);
            // The device is the last object this backend owns. The instance is the process's
            // (`SharedVk`) and stays: it is never destroyed, so it outlives this device.
            self.device.destroy_device(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::QueryPoolCache;

    #[test]
    fn stamp_pool_cache_reuses_smallest_fitting_capacity() {
        let mut cache = QueryPoolCache::new(8);
        assert_eq!(cache.take(2), None);

        assert_eq!(cache.put(10u64, 128), None);
        assert_eq!(cache.put(20u64, 2), None);
        assert_eq!(cache.put(30u64, 8), None);
        assert_eq!(cache.put(40u64, 2), None);

        // Best-fit prefers capacity 2 over 8 and 128, breaking ties by most recently returned.
        assert_eq!(cache.take(2), Some((40, 2)));
        assert_eq!(cache.take(2), Some((20, 2)));
        // Next smallest >= 4 is 8.
        assert_eq!(cache.take(4), Some((30, 8)));
        // A request larger than the remaining pool misses without removing it.
        assert_eq!(cache.take(256), None);
        assert_eq!(cache.len(), 1);
        // A smaller request can still reuse the oversized 128-query pool.
        assert_eq!(cache.take(2), Some((10, 128)));
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn stamp_pool_cache_enforces_cap_and_drains_all() {
        let mut cache = QueryPoolCache::new(3);
        assert_eq!(cache.put(1u64, 2), None);
        assert_eq!(cache.put(2u64, 2), None);
        assert_eq!(cache.put(3u64, 2), None);
        // At capacity: excess handle is returned for immediate destruction.
        assert_eq!(cache.put(4u64, 2), Some(4));
        assert_eq!(cache.len(), 3);

        // Zero-capacity pools are never retained; zero-needed acquires miss.
        assert_eq!(cache.put(5u64, 0), Some(5));
        assert_eq!(cache.take(0), None);

        let drained: Vec<_> = cache.drain().collect();
        assert_eq!(drained, vec![1, 2, 3]);
        assert_eq!(cache.len(), 0);
    }
}
