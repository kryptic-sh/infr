//! Building a backend on one device.

use super::*;

mod banner;
mod capabilities;
mod cleanup;
mod coopmat;
mod device;
mod extensions;
mod features;
mod params;
mod pipeline_cache;
mod post_open;
mod properties;
mod select;

use banner::*;
use capabilities::*;
use cleanup::*;
use coopmat::*;
use device::*;
use extensions::*;
use features::*;
use params::*;
use pipeline_cache::*;
use post_open::*;
use properties::*;
use select::*;

/// Query `memory_type_bits` for a throwaway buffer with `usage` on `device`, used once at device
/// open to resolve [`memory_plan::MemoryPlan`].
fn probe_buffer_type_bits(device: &ash::Device, usage: vk::BufferUsageFlags) -> Result<u32> {
    let ci = vk::BufferCreateInfo::default()
        .size(4096)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: `ci` is a local with a non-zero size; the buffer is destroyed immediately after
    // reading its requirements and never bound or submitted.
    unsafe {
        let buffer = device
            .create_buffer(&ci, None)
            .map_err(|e| be(format!("probe buffer create_buffer: {e}")))?;
        let bits = device
            .get_buffer_memory_requirements(buffer)
            .memory_type_bits;
        device.destroy_buffer(buffer, None);
        Ok(bits)
    }
}

/// Device features the kernels rely on with no fallback: `shaderInt8` for the int8 arithmetic in
/// the quantized kernels, and `computeFullSubgroups` for the `REQUIRE_FULL_SUBGROUPS` flag
/// subgroup-pinned pipelines are created with (`ops::try_make_compute_kernel`). A device without
/// one is refused here, naming the feature, rather than failing `create_device` or pipeline
/// creation.
pub fn check_required_features(shader_int8: bool, compute_full_subgroups: bool) -> Result<()> {
    for (have, name) in [
        (shader_int8, "shaderInt8"),
        (compute_full_subgroups, "computeFullSubgroups"),
    ] {
        if !have {
            return Err(be(format!(
                "infr's Vulkan backend requires the {name} device feature, which this device does \
                 not report — falling back to another backend"
            )));
        }
    }
    Ok(())
}

/// Why a device is refused for lacking the device-address path: below Vulkan 1.1 the pool cannot
/// chain `VkMemoryAllocateFlagsInfo` (core in 1.1) into its allocations, whatever the feature
/// says; from 1.1 up it is the `bufferDeviceAddress` feature that is missing.
pub fn device_address_refusal(name: &str, api_version: u32) -> String {
    let (major, minor, patch) = (
        vk::api_version_major(api_version),
        vk::api_version_minor(api_version),
        vk::api_version_patch(api_version),
    );
    if api_version < vk::API_VERSION_1_1 {
        format!(
            "this GPU/driver reports Vulkan {major}.{minor}.{patch}, and infr's device-address \
             path (the paged-MoE arena and the pool's memory blocks) requires Vulkan 1.1 or \
             later — {name}; update the driver or use a newer device."
        )
    } else {
        format!(
            "this GPU/driver does not support bufferDeviceAddress (the 64-bit shader address \
             space), which infr's paged-MoE arena requires — {name} / Vulkan \
             {major}.{minor}.{patch}. bufferDeviceAddress is core in Vulkan 1.2; update the \
             driver or use a device that exposes it."
        )
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// **The real constructor.** Build a backend on the default device, reading every
    /// construction-time knob — device pick, capability masking, subgroup preference, the submit
    /// splitter, the VRAM guard, the pipeline-cache and pager diagnostics — from `cfg` instead of
    /// the process environment. The `Arc` is held for the backend's whole life and borrowed
    /// (never cloned) at each read site.
    ///
    /// Device pick: `cfg.device.dev` (`INFR_DEV`) if it names a `VulkanN`, else the first discrete
    /// GPU, else device 0, all counted in the process's first device listing and found again by
    /// UUID: a GPU that has left the enumeration since is an error, never another device. See
    /// [`new_on_with`](Self::new_on_with) to pin a SPECIFIC index.
    pub fn new_with(cfg: Arc<Config>) -> Result<Self> {
        Self::new_selected(None, cfg)
    }

    /// [`new_with`](Self::new_with) pinned to physical-device `index`. See
    /// [`new_on`](Self::new_on) for the index semantics.
    pub fn new_on_with(index: usize, cfg: Arc<Config>) -> Result<Self> {
        Self::new_selected(Some(index), cfg)
    }

    /// Default-device constructor for callers that have no [`Config`] to hand in — this crate's own
    /// `#[cfg(test)]` GPU tests and external library users. Resolves `Default` < environment once
    /// ([`Config::load_from_env`], so the device lists / `INFR_TUNE` / a malformed number reject a bad value LOUDLY here) and forwards to
    /// [`new_with`](Self::new_with). Every caller inside `infr-llama` and `infr-cli` passes its own
    /// `Arc<Config>` instead.
    pub fn new() -> Result<Self> {
        Self::new_with(Self::cfg_from_env()?)
    }

    /// Construct a backend pinned to physical-device `index` (enumeration order, matching
    /// [`enumerate_devices`](Self::enumerate_devices) and `INFR_DEV=VulkanN`), IGNORING the
    /// `device.dev` spec and the discrete-default rule. Like `INFR_DEV=VulkanN`, the index names the
    /// device that held it in this process's first listing: a later call binds that device by
    /// UUID or fails, never a device that has since taken its position. This is the multi-device
    /// foundation: two backends built with different indices can be held live simultaneously (each
    /// owns its own logical device + allocator, on the process's one shared instance), enabling
    /// later tensor/expert-parallel slices. An out-of-range `index` is a hard error, never a silent
    /// fallback.
    ///
    /// The environment-sourced twin of [`new_on_with`](Self::new_on_with); see [`new`](Self::new).
    pub fn new_on(index: usize) -> Result<Self> {
        Self::new_on_with(index, Self::cfg_from_env()?)
    }

    /// `Default` < environment, for the [`new`](Self::new)/[`new_on`](Self::new_on)/
    /// [`enumerate_devices_from_env`](Self::enumerate_devices_from_env) entry points that are handed
    /// no `Config`.
    ///
    /// No file layer — these knobs were env-only, and a second diagnostics banner would print.
    pub(crate) fn cfg_from_env() -> Result<Arc<Config>> {
        Config::load_from_env()
            .map(Arc::new)
            .map_err(|e| be(e.to_string()))
    }

    /// The constructor behind every other. It stays over 250 lines: each init phase is its own
    /// function, and what remains calls them in order, unpacks their outputs, guards the device,
    /// command pool, and pipeline cache with `DeviceCleanup` until `GpuWait::new` succeeds, builds
    /// the remaining single-call handles (`get_device_queue`, memory properties, `GpuWait`,
    /// `Pool`), and populates the `VulkanBackend`/`VulkanShared` literal from nearly all of them.
    fn new_selected(explicit_index: Option<usize>, cfg: Arc<Config>) -> Result<Self> {
        // Apple: the Vulkan backend is DELIBERATELY unsupported (the only Vulkan on Apple is
        // MoltenVK, which lacks features this backend depends on — e.g. `bufferDeviceAddress` for
        // the paged MoE arena — and is slower than talking to Metal directly). infr ships a NATIVE
        // Metal backend for Apple GPUs. The `?` on a runtime `Result` here does NOT trip
        // `unreachable_code`, so the Vulkan body below still compiles clean on macOS (it is simply
        // never reached). See `reject_on_apple`.
        Self::reject_on_apple()?;

        // Every knob below is resolved ONCE, here, from the caller's config — the construction-time
        // tier. Borrowed, never cloned (R6); `cfg` itself moves onto the backend at the bottom of
        // this function.
        let vkcfg = &cfg.kernels.vulkan;
        check_max_vram(vkcfg.max_vram)?;
        let gpu_wait_timeout_ms =
            gpu_wait::checked_timeout_ms(cfg.device.gpu_wait_timeout_ms).map_err(be)?;

        // ── instance: the process's, shared (see `SharedVk`) ───────────────────
        let SharedVk { entry, instance } = shared_vk()?;

        let mut cleanup = DeviceCleanup {
            device: None,
            pool: vk::CommandPool::null(),
            pipeline_cache: vk::PipelineCache::null(),
            pcache: None,
            armed: true,
        };

        let (physical_device, dev_props, device_index, device_uuid) =
            select_physical_device(instance, explicit_index, &cfg)?;
        // The probes below are Vulkan 1.1 calls, so an older device is refused before them.
        if dev_props.api_version < vk::API_VERSION_1_1 {
            let name = device_name(&dev_props);
            return Err(be(device_address_refusal(&name, dev_props.api_version)));
        }

        // ── probe device extensions ────────────────────────────────────────────
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed.
        let avail_exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| be(format!("enumerate device extensions: {e}")))?;

        let has_ext = |name: &CStr| lists_extension(&avail_exts, name);

        let (present, features) =
            probe_features(instance, physical_device, &dev_props, &has_ext, &cfg)?;
        let ExtPresence {
            has_mem_budget,
            has_ext_mem_fd,
            has_ext_mem_dma_buf,
            has_push_descriptor,
            ..
        } = present;
        let Features {
            has_ext_sem,
            host_query_reset,
            has_int8,
            has_sync2,
            sg_probe,
            wave64,
            ..
        } = features;

        let (tiers, mut support) = probe_support(
            entry,
            instance,
            physical_device,
            &dev_props,
            &has_ext,
            &present,
            &features,
            &cfg,
        )?;
        let (ext_ptrs, has_device_fault) = device_extensions(
            instance,
            physical_device,
            &dev_props,
            &has_ext,
            &present,
            &features,
            &tiers,
        );
        settle_tier_params(
            &mut support.tuned,
            &mut support.tuning_report,
            sg_probe.operations,
            tiers.has_coopmat2,
            support.coopmat_f16,
            tiers.coopmat_f8,
        );
        let caps = capabilities(&tiers, &support, has_int8);
        let DeviceSupport {
            device_probe,
            device_arch,
            driver_label,
            props,
            rte_f16_supported,
            max_mem_alloc_size,
            max_compute_workgroup_subgroups,
            integrated,
            facts,
            tuned,
            mut tuning_report,
            i8_dot_detected,
            ..
        } = support;

        let (queue_family_index, chosen_family) =
            choose_queue_family(instance, physical_device, &tuned, &mut tuning_report)?;
        note_memory_params(&tuned, &mut tuning_report, integrated, has_mem_budget);
        // Per-segment GPU timing for the submit splitter (`ForwardClock`): usable only when the
        // chosen queue family writes timestamps at all.
        let segment_ts_bits = chosen_family.timestamp_valid_bits;
        let segment_ts_period = (segment_ts_bits > 0)
            .then_some(dev_props.limits.timestamp_period)
            .filter(|p| *p > 0.0);

        // ── logical device ─────────────────────────────────────────────────────
        let device = create_logical_device(
            instance,
            physical_device,
            queue_family_index,
            &ext_ptrs,
            has_device_fault,
            &features,
            &tiers,
        )?;
        // Register the device so any Err below (the command pool, `GpuWait`) destroys it instead
        // of leaking it — see `DeviceCleanup`.
        cleanup.device = Some(device.clone());

        // SAFETY: `device` was just created with one queue of family `queue_family_index`, and this
        // takes that one.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let cmd_pool = create_command_pool(&device, queue_family_index, &mut cleanup)?;

        // Publish this device's descriptor-range ceiling before anything can record a binding
        // against it (see `MAX_STORAGE_BUFFER_RANGE`).
        MAX_STORAGE_BUFFER_RANGE
            .fetch_min(props.limits.max_storage_buffer_range, Ordering::Relaxed);

        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let storage_type_bits = probe_buffer_type_bits(&device, BUFFER_USAGE)?;
        let bda_type_bits = probe_buffer_type_bits(
            &device,
            BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;
        let memory_plan = memory_plan::MemoryPlan::resolve(
            &mem_props,
            caps.unified_memory,
            storage_type_bits,
            bda_type_bits,
            tuned.upload.into(),
            tuned.placement.into(),
        );
        let placement_noop = memory_plan.note_placement_noop(&mut tuning_report);

        let SubmitBudget {
            submit_split_disabled,
            slow_device,
            work,
            submit_dispatch_cap,
            split_prefill_only,
            separate_decode_cap,
        } = announce_device(
            &cfg,
            instance,
            physical_device,
            &caps,
            &facts,
            &tuned,
            &tuning_report,
            device_arch,
            &driver_label,
            i8_dot_detected,
        );

        let pipeline_cache =
            create_pipeline_cache(&device, &props, vkcfg.pipeline_cache_disk, &mut cleanup);

        let ExtensionLoaders {
            push_descriptor,
            external_memory_fd,
            external_semaphore_fd,
        } = create_extension_loaders(
            instance,
            &device,
            has_push_descriptor,
            has_ext_mem_fd,
            has_ext_sem,
        );

        if let Some(why) = placement_noop {
            tracing::info!(
                "[infr] vulkan: memory.placement=system is a no-op on {}: {why}",
                caps.name,
            );
        }
        if cfg.prof.vram {
            tracing::info!("{}", memory_plan.dump(&caps.name));
        } else {
            tracing::debug!("{}", memory_plan.dump(&caps.name));
        }

        let gpu_wait = gpu_wait::GpuWait::new(
            &device,
            gpu_wait_timeout_ms,
            has_device_fault.then(|| ash::ext::device_fault::Device::new(instance, &device)),
        )?;

        // Success: the device/pool/pipeline_cache/pcache now move into `VulkanShared` (which owns
        // their destruction and tripwire disarm). Disarm so `cleanup`'s Drop is a no-op and never
        // double-frees them.
        let pcache = cleanup.pcache.take();
        cleanup.armed = false;

        let max_vram = cfg.kernels.vulkan.max_vram;
        let vram_breakdown = cfg.prof.vram;
        // SAFETY: `Pool::new`'s contract, where each part is upheld:
        // - `device` outlives the pool, and the GPU is done with every block before it is freed or
        //   the pool is dropped: `VulkanShared` owns both, and its `Drop` drains the queue
        //   (`wait_queue_idle`), returns without touching either when that fails (a hung device
        //   leaks the pool and the device), and otherwise drops the pool (`ManuallyDrop::drop`)
        //   before `destroy_device`. A buffer's memory is freed in `VkBuffer::drop` next to its
        //   `vkDestroyBuffer`, which Vulkan already requires the GPU to be done with, and a
        //   poisoned backend (`gpu_wait`) leaks it instead of freeing it.
        // - the device is Vulkan 1.1 or later, and its
        //   `bufferDeviceAddress` feature is enabled: `has_bda` is hard-required by
        //   `probe_features`, and it includes the 1.1 floor.
        // - `mem_props` are `physical_device`'s.
        // - nothing else frees or unmaps a pooled block: the pool is the only holder of its
        //   `VkDeviceMemory` handles, which are used to bind buffers and nothing else, and the
        //   backend's own allocations (`p2p.rs`, the UMA probe's host import) are never pooled
        //   ones.
        let pool = unsafe {
            pool::Pool::new(
                device.clone(),
                mem_props,
                max_mem_alloc_size,
                pool::BlockSizing::from_tuning(&tuned, has_mem_budget),
                vram_breakdown,
            )
        };
        let llc_store = llc::store_dir(&cfg);
        let backend = Self {
            moe_pager: Mutex::new(None),
            dense_pager: Mutex::new(None),
            bda_weight_arena: Mutex::new(None),
            exl3_scratch: Mutex::new(None),
            weight_aliases: std::sync::RwLock::new(crate::pager::WeightAliases::default()),
            moe_paged_layers: Mutex::new(Vec::new()),
            unused_binding: OnceLock::new(),
            rope_freq_tables: Mutex::new(HashMap::new()),
            cfg,
            shared: Arc::new(VulkanShared {
                instance,
                physical_device,
                device_index,
                device_uuid,
                submit_queue: crate::lease::Queue::new(queue),
                cmd_pools: crate::lease::CmdPools::new(device.clone(), queue_family_index),
                device,
                queue,
                queue_family_index,
                cmd_pool: Mutex::new(cmd_pool),
                pool: ManuallyDrop::new(pool),
                caps,
                has_mem_budget,
                has_float64: features.has_float64,
                budget_ceiling: OnceLock::new(),
                max_vram,
                max_mem_alloc_size,
                kv_alloc_cost: OnceLock::new(),
                max_memory_allocations: u64::from(props.limits.max_memory_allocation_count),
                non_coherent_atom_size: props.limits.non_coherent_atom_size.max(1),
                raw_memory_allocations: AtomicU64::new(0),
                admissions: Default::default(),
                kernel_limits: crate::caps::KernelLimits::of(
                    &props.limits,
                    max_compute_workgroup_subgroups,
                    &sg_probe,
                ),
                rte_f16: AtomicBool::new(false),
                wave64,
                subgroup_shuffle: sg_probe
                    .operations
                    .contains(vk::SubgroupFeatureFlags::SHUFFLE),
                slow_device,
                i8cm_layout: OnceLock::new(),
                coopvec_i8_i32: support.has_coopvec_i8_i32,
                coopvec_f8_f32: support.has_coopvec_f8_f32,
                cm8_layout_ok: OnceLock::new(),
                cm8_refused: std::sync::Mutex::default(),
                push_descriptor,
                external_memory_fd,
                has_dma_buf: has_ext_mem_dma_buf,
                external_memory_host: present.has_ext_mem_host,
                read_only_import_ok: OnceLock::new(),
                driver_id: device_probe
                    .driver_id_reported
                    .then_some(device_probe.driver_id),
                external_semaphore_fd,
                kernels: Mutex::new(HashMap::new()),
                used_kernels: Mutex::new(std::collections::HashSet::new()),
                build_errors: Mutex::new(HashMap::new()),
                base_pipelines: Mutex::new(HashMap::new()),
                work,
                pipeline_cache,
                pcache,
                weight_pb: Mutex::new(None),
                device_used: AtomicU64::new(0),
                spilled_used: AtomicU64::new(0),
                act_live: AtomicU64::new(0),
                act_peak: AtomicU64::new(0),
                vram_checkpoints: VramCheckpoints::default(),
                decode_recordings: AtomicU64::new(0),
                replay_rebound_logged: AtomicBool::new(false),
                decode_refusal: Mutex::new(None),
                chains_unpaced: AtomicU64::new(0),
                precision: precision::PrecisionLog::default(),
                dense_epoch_move_in: AtomicU64::new(0),
                i8cm_kq_counts: [const { AtomicU64::new(0) }; 3],
                linear_tier_counts: [const { AtomicU64::new(0) }; 3],
                static_executes: AtomicU64::new(0),
                paged_handoff: [const { AtomicU64::new(0) }; 5],
                arena_barriers: AtomicU64::new(0),
                submit_dispatch_cap: AtomicUsize::new(submit_dispatch_cap),
                decode_dispatch_cap: AtomicUsize::new(0),
                separate_decode_cap,
                split_prefill_only: AtomicBool::new(split_prefill_only),
                submit_split_disabled,
                segment_ts_period,
                segment_ts_bits,
                host_query_reset,
                sync2: has_sync2,
                tuning: tuned,
                tuning_report,
                llc_store,
                llc: OnceLock::new(),
                segment_gpu_ns: AtomicU64::new(0),
                untimed_segments: AtomicU64::new(0),
                segment_cuts: [const { AtomicU64::new(0) }; SegmentCut::COUNT],
                work_splits: AtomicU64::new(0),
                work_split_ranges: AtomicU64::new(0),
                last_forward_dispatches: AtomicU64::new(0),
                work_estimated_ns: AtomicU64::new(0),
                memory_plan,
                kv_spill: SpillTally::default(),
                kv_spill_reserve: AtomicU64::new(0),
                staging_ring: Mutex::new(None),
                ring_placement: OnceLock::new(),
                gpu_wait,
                leaked_transients: Mutex::new(shared::LeakedTransients::default()),
                stamp_query_pools: shared::StampQueryPools::default(),
            }),
        };

        post_init_probes(&backend, &device_probe, max_vram, rte_f16_supported)?;

        Ok(backend)
    }
}
