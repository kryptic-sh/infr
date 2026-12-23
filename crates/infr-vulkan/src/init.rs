//! Building a backend on one device.

use super::*;

mod banner;
mod capabilities;
mod extensions;
mod features;
mod post_open;

use banner::*;
use capabilities::*;
use extensions::*;
use features::*;
use post_open::*;

/// Device features the kernels rely on with no fallback: `shaderInt8` for the int8 arithmetic in
/// the quantized kernels, and `computeFullSubgroups` for the `REQUIRE_FULL_SUBGROUPS` flag every
/// subgroup-pinned pipeline is created with (`ops::try_make_compute_kernel`). A device without one
/// is refused here, naming the feature, rather than failing `create_device` or pipeline creation.
pub(crate) fn check_required_features(
    shader_int8: bool,
    compute_full_subgroups: bool,
) -> Result<()> {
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
pub(crate) fn device_address_refusal(name: &str, api_version: u32) -> String {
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
    /// ([`Config::load_from_env`], so `INFR_SUBMIT_DISPATCHES` / the device lists / `INFR_TUNE` /
    /// a malformed number reject a bad value LOUDLY here) and forwards to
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
        check_vram_limit(vkcfg.vram_limit)?;
        let gpu_wait_timeout_ms =
            gpu_wait::checked_timeout_ms(cfg.device.gpu_wait_timeout_ms).map_err(be)?;

        // ── instance: the process's, shared (see `SharedVk`) ───────────────────
        let SharedVk { entry, instance } = shared_vk()?;

        // RAII cleanup for the partially-built device. `ash::Device` has NO `Drop` (only
        // `VulkanShared::Drop` frees it), so every `Err`/`?` return below `create_device` would
        // otherwise leak the `VkDevice`, command pool, and `VkPipelineCache` (and leave the
        // `.seeded.*` wipe tripwire armed) for the whole process life. That is a RECOVERABLE path
        // (the seam catches the `Err` and falls back to CPU), so the leak is permanent per launch:
        // the subgroup-32 rejection, the `INFR_SUBMIT_DISPATCHES` env guard, `!has_bda`, a failed
        // `create_command_pool`, allocator build, or `GpuWait::new` all return here. The instance
        // is the process's and is never destroyed here. Holds independent handle CLONES (ash
        // handles are trivially copyable and their `Drop` is a no-op), so the success path — which
        // transfers `pcache` out and DISARMS this just before the originals move into
        // `VulkanShared` — never double-frees.
        struct DeviceCleanup {
            device: Option<ash::Device>,
            pool: vk::CommandPool,
            pipeline_cache: vk::PipelineCache,
            pcache: Option<crate::pcache::PcachePersist>,
            armed: bool,
        }
        impl Drop for DeviceCleanup {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                if let Some(pc) = &self.pcache {
                    pc.disarm();
                }
                if let Some(device) = &self.device {
                    unsafe {
                        if self.pipeline_cache != vk::PipelineCache::null() {
                            device.destroy_pipeline_cache(self.pipeline_cache, None);
                        }
                        if self.pool != vk::CommandPool::null() {
                            device.destroy_command_pool(self.pool, None);
                        }
                        device.destroy_device(None);
                    }
                }
            }
        }
        let mut cleanup = DeviceCleanup {
            device: None,
            pool: vk::CommandPool::null(),
            pipeline_cache: vk::PipelineCache::null(),
            pcache: None,
            armed: true,
        };

        // ── physical device: `INFR_DEV` if set, else prefer discrete ──────────
        // `INFR_DEV=VulkanN` (set by the CLI's `--dev`) names the Nth GPU of the process's device
        // snapshot: its first listing, one entry per physical GPU and none for a CPU device (see
        // `physical_devices`), meant to match llama.cpp's `--dev VulkanN` naming so the two tools
        // address the same GPU on a multi-GPU box. Unset => the snapshot's first DISCRETE_GPU,
        // else its device 0. Either way the device is found again by UUID in today's listing.
        //
        // An out-of-range / unparseable INFR_DEV is a hard error, NOT a fallback: silently running
        // on a different GPU than the one asked for produces numbers that look plausible and are
        // wrong, which is far worse than refusing to start. So is a snapshot GPU that is gone,
        // even when nothing at all is listed now (see `pick_device`).
        let (pdevices, ids) = Self::physical_devices(instance)?;

        // Make enumeration VISIBLE (the campaign asked for it): one line per physical device at
        // init — index (the `VulkanN` / `INFR_DEV` / `new_on` handle), name, class, device-local
        // heap. Silent-picking one GPU on a multi-GPU box is exactly what hid device selection.
        let snapshot = device_snapshot_cell();
        for (i, pos) in snapshot_positions(device_snapshot(snapshot, &ids), &ids) {
            let (pd, name) = (pdevices[pos], &ids[pos].name);
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
            let dev_local: u64 = (0..mp.memory_heap_count as usize)
                .filter(|&h| {
                    mp.memory_heaps[h]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .map(|h| mp.memory_heaps[h].size)
                .sum();
            tracing::info!(
                "[infr] vulkan device Vulkan{i}: {name} ({}, {})",
                device_type_str(p.device_type),
                fmt_bytes(dev_local),
            );
        }

        // Explicit index (`new_on`) wins outright and bypasses the env/discrete rule — the
        // multi-device path.
        let (picked, pos) =
            Self::pick_device(snapshot, &ids, explicit_index, cfg.device.dev.as_deref())?;
        let physical_device = pdevices[pos];

        // Fetched once: the selection log, the queue-family choice and the timestamp period all
        // read the same properties.
        let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };

        // Selection log: which of the enumerated devices this backend actually bound.
        tracing::info!(
            "[infr] vulkan: selected Vulkan{picked}={} ({})",
            ids[pos].name,
            device_type_str(dev_props.device_type),
        );

        // ── probe device extensions ────────────────────────────────────────────
        let avail_exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| be(format!("enumerate device extensions: {e}")))?;

        let has_ext = |name: &CStr| -> bool {
            avail_exts
                .iter()
                .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) == name })
        };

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
            has_int16,
            has_int64,
            has_ext_sem,
            host_query_reset,
            has_16bit_storage,
            has_8bit_storage,
            has_memmodel,
            has_memmodel_dev,
            has_sgsize,
            has_full_sg,
            has_int8,
            sg_ops,
            wave64,
            ..
        } = features;

        let (tiers, support) = probe_support(
            entry,
            instance,
            physical_device,
            &dev_props,
            &has_ext,
            &present,
            &features,
            &cfg,
        )?;
        let Tiers {
            has_f16,
            coopmat_f8,
            coopmat_bf16,
            has_coop_matrix,
            has_f4_coopmat,
            has_bf16,
            has_bf16_dot,
            has_f8,
            has_coopmat2,
            has_coopvec,
            has_subgroup_rotate,
            enable_bf16_ext,
            enable_f8_ext,
            has_i8_dot,
        } = tiers;
        let DeviceSupport {
            device_probe,
            device_arch,
            driver_label,
            props,
            rte_f16_supported,
            max_mem_alloc_size,
            max_compute_workgroup_subgroups,
            device_name,
            subgroup_min,
            subgroup_max,
            integrated,
            compute_units,
            facts,
            mut tuned,
            mut tuning_report,
            coopmat_f16,
            coopmat_i8,
            has_coopvec_f16_f32,
            i8_dot_detected,
        } = support;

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
            &mut tuned,
            &mut tuning_report,
            sg_ops,
            has_coopmat2,
            coopmat_f16,
            coopmat_f8,
        );

        // ── compute queue family ───────────────────────────────────────────────
        // `queue.family` (see `tuning::families`) decides between a COMPUTE-only family and the
        // universal one; `pick_queue_family` holds the rule, including the refusal of a family
        // that writes no timestamps.
        let qf_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let (queue_family_index, queue_outcome) =
            Self::pick_queue_family(&qf_props, tuned.queue_family)
                .ok_or_else(|| be("no compute queue family found"))?;
        let chosen_family = &qf_props[queue_family_index as usize];
        // One line for the log and for `infr tune show`: the family, and why it was picked.
        let queue_note = format!(
            "queue family {queue_family_index} ({}, timestampValidBits {}): {}",
            if chosen_family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                "universal: graphics and compute"
            } else {
                "compute-only"
            },
            chosen_family.timestamp_valid_bits,
            queue_outcome.reason()
        );
        let queue_setting = tuned.queue_family.name();
        if queue_outcome.warns(tuned.queue_family) {
            tracing::warn!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
        } else {
            tracing::info!("[infr] vulkan: queue.family = {queue_setting}, picked {queue_note}");
        }
        tuning_report.note("queue.family", &format!("picked {queue_note}"));
        // `memory.wddm_budget_pct` caps only a Windows discrete device (`ceiling_kind`); say so
        // where nothing reads it, so `infr tune show` does not print a value that does nothing.
        if !cfg!(windows) {
            tuning_report.note("memory.wddm_budget_pct", "unread: this is not Windows");
        } else if integrated {
            tuning_report.note(
                "memory.wddm_budget_pct",
                "unread: the device has unified memory",
            );
        }
        // `memory.retain_mib` keeps empty blocks the guard sees only through a live budget: without
        // one it charges allocations from `device_used`, which a kept block is not in, so the pool
        // keeps none beyond a type's last (`pool::BlockSizing::from_tuning`).
        if !has_mem_budget {
            if tuned.retain_mib > 0 {
                tracing::warn!(
                    "[infr] vulkan: memory.retain_mib = {} is ignored: the device reports no \
                     VK_EXT_memory_budget, so the guard could not see the blocks it keeps",
                    tuned.retain_mib
                );
            }
            tuning_report.note("memory.retain_mib", "forced to 0: no VK_EXT_memory_budget");
        }
        // Per-segment GPU timing for the submit splitter (`ForwardClock`): usable only when the
        // chosen queue family writes timestamps at all.
        let segment_ts_bits = chosen_family.timestamp_valid_bits;
        let segment_ts_period = (segment_ts_bits > 0)
            .then_some(dev_props.limits.timestamp_period)
            .filter(|p| *p > 0.0);

        // ── logical device ─────────────────────────────────────────────────────
        let priorities = [1.0f32];
        let queue_ci = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);

        // Feature chain — needed for cooperative-matrix kernels:
        //   shaderFloat16 (f16 math), 16-bit storage (f16 SSBOs), Vulkan memory model
        //   (required by coopmat), cooperativeMatrix itself.
        let mut shader_f16_ci = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(has_f16)
            .shader_int8(has_int8);
        let mut storage16_ci = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(has_16bit_storage);
        let mut storage8_ci = vk::PhysicalDevice8BitStorageFeatures::default()
            .storage_buffer8_bit_access(has_8bit_storage);
        let mut memmodel_ci = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model(has_memmodel)
            .vulkan_memory_model_device_scope(has_memmodel_dev);
        // Chained below only when `has_coop_matrix` (ext AND probed feature) — see the probe.
        let mut coopmat_ci =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        // Lets us pin the subgroup size to 32 (RDNA3 coopmat is wave32) for the tiled GEMM.
        let mut sgsize_ci = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(has_sgsize)
            .compute_full_subgroups(has_full_sg);
        // Chained below only when `has_i8_dot` — see the ext_ptrs comment above.
        let mut intdot_ci = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        // Buffer-device-address — hard-required above, so always enabled (the paged-MoE arena is
        // addressed by a `VkDeviceAddress`). Core in 1.2, promoted from VK_KHR_buffer_device_address,
        // so it needs no device extension on a 1.3 device — only the feature enable.
        let mut bda_ci =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        // Timeline semaphore — enabled only when the external-semaphore all-reduce path is available
        // (chained below when `has_ext_sem`).
        let mut timeline_sem_ci =
            vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);

        // Core 1.0 features (shaderInt16 — see the probe comment above): passed via
        // `enabled_features`, NOT a pNext-chained `PhysicalDeviceFeatures2` (the two are mutually
        // exclusive per the spec; this device_ci never chains `PhysicalDeviceFeatures2` itself, only
        // extension-specific feature structs, so `enabled_features` is the correct, conflict-free
        // slot for it).
        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_int16(has_int16)
            .shader_int64(has_int64);
        let mut device_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_ci))
            .enabled_extension_names(&ext_ptrs)
            .enabled_features(&core_features);
        if has_f16 || has_int8 {
            device_ci = device_ci.push_next(&mut shader_f16_ci);
        }
        if has_16bit_storage {
            device_ci = device_ci.push_next(&mut storage16_ci);
        }
        if has_8bit_storage {
            device_ci = device_ci.push_next(&mut storage8_ci);
        }
        if has_memmodel || has_memmodel_dev {
            device_ci = device_ci.push_next(&mut memmodel_ci);
        }
        if has_sgsize || has_full_sg {
            device_ci = device_ci.push_next(&mut sgsize_ci);
        }
        device_ci = device_ci.push_next(&mut bda_ci);
        if has_i8_dot {
            device_ci = device_ci.push_next(&mut intdot_ci);
        }
        if has_coop_matrix {
            device_ci = device_ci.push_next(&mut coopmat_ci);
        }
        if has_ext_sem {
            device_ci = device_ci.push_next(&mut timeline_sem_ci);
        }
        let mut host_reset_ci =
            vk::PhysicalDeviceHostQueryResetFeatures::default().host_query_reset(true);
        if host_query_reset {
            device_ci = device_ci.push_next(&mut host_reset_ci);
        }
        let mut fault_ci = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if has_device_fault {
            device_ci = device_ci.push_next(&mut fault_ci);
        }
        // Post-ash feature structs (see `vkext`): chained by hand, asking for only the bits that
        // survived capability selection and masking (so masking coopmat off never requests
        // `shader*CooperativeMatrix` without `VK_KHR_cooperative_matrix`). All structs must
        // outlive `create_device`, which the block below guarantees.
        let post_ash_enable = crate::vkext::PostAshFeatures {
            bf16_type: has_bf16,
            bf16_dot: has_bf16_dot,
            bf16_coopmat: coopmat_bf16.is_some(),
            f8: has_f8,
            f8_coopmat: coopmat_f8.is_some(),
            f4: has_f4_coopmat,
            coopvec: has_coopvec,
            subgroup_rotate: has_subgroup_rotate,
        };
        let mut bf16_ci = crate::vkext::ShaderBfloat16Features::enable(&post_ash_enable);
        let mut f8_ci = crate::vkext::ShaderFloat8Features::enable(&post_ash_enable);
        let mut ocp_ci = crate::vkext::ShaderOcpMicroscalingFeatures::enable(&post_ash_enable);
        let mut coopmat2_ci = crate::vkext::Coopmat2FeaturesNv::enable_all();
        let mut coopvec_ci = crate::vkext::CooperativeVectorFeaturesNv::enable(&post_ash_enable);
        let mut sgrot_ci = crate::vkext::ShaderSubgroupRotateFeatures::enable(&post_ash_enable);
        if enable_bf16_ext {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut bf16_ci) };
        }
        if enable_f8_ext {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut f8_ci) };
        }
        if has_f4_coopmat {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut ocp_ci) };
        }
        if has_coopmat2 {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopmat2_ci) };
        }
        if has_coopvec {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut coopvec_ci) };
        }
        if has_subgroup_rotate {
            unsafe { crate::vkext::chain_into_device_ci(&mut device_ci, &mut sgrot_ci) };
        }

        let device = unsafe { instance.create_device(physical_device, &device_ci, None) }
            .map_err(|e| be(format!("create_device: {e}")))?;
        // Register the device so any Err below (subgroup-32/env guards, allocator build) destroys
        // it instead of leaking it — see `DeviceCleanup` above.
        cleanup.device = Some(device.clone());

        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        // ── command pool ───────────────────────────────────────────────────────
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| be(format!("create_command_pool: {e}")))?;
        // Register the pool too, so a later Err frees it alongside the device.
        cleanup.pool = cmd_pool;

        // ── sg_pref: pinned subgroup size for the decode GEMV/reduction family ────────────────
        // `device.sg_pref`: its generic default is the capability rule in `tuning::families`; a
        // value other than 16 or 32 was refused by the resolver above, which names the setting. A
        // 16 the device cannot pin (e.g. `INFR_TUNE=device.sg_pref=16` on RADV wave32:
        // subgroup_min == 32) already came back as 32, with a warning,
        // so the report and its hash carry the width in use (`tuning::families::in_use`). 32 is
        // always pinnable here (hard-required above).
        let sg_pref = tuned.sg_pref;

        let caps = Capabilities {
            name: device_name,
            f16: has_f16,
            coopmat_f16,
            // Extension AND feature bit, like every other capability here (see `vkext`).
            f8: has_f8,
            coopmat_f8,
            f4_coopmat: has_f4_coopmat,
            i8: has_int8,
            i8_dot: has_i8_dot,
            coopmat_i8,
            bf16: has_bf16,
            bf16_dot: has_bf16_dot,
            coopmat_bf16,
            coopmat2: has_coopmat2,
            coopvec: has_coopvec,
            coopvec_f16_f32: has_coopvec_f16_f32,
            subgroup_min,
            subgroup_max,
            sg_pref,
            subgroup_rotate: has_subgroup_rotate,
            integrated,
            compute_units,
            default_ubatch: Some(tuned.submit_ubatch_rows),
            max_shared_memory_bytes: props.limits.max_compute_shared_memory_size,
            // An INTEGRATED_GPU has no VRAM to be separate FROM: its "device-local" heap is system
            // DDR reached through the GART (proven on RADV RAPHAEL_MENDOCINO — see `vram_info`,
            // which is the only consumer that matters today). A DISCRETE_GPU is never UMA, and
            // that is the class this must not perturb, so key off the device type exactly like
            // `integrated` above (llama.cpp's Vulkan backend sets its `uma` flag the same way).
            // Note this is a strictly WEAKER claim than `integrated`, which additionally means
            // "submits must stay under a TDR watchdog" — the two happen to coincide on Vulkan.
            unified_memory: integrated,
            // The seam adapter records the decode graph once and replays it (params-driven `_dyn`
            // kernels); the runner compiles the eligible qwen3 decode graph once.
            decode_replay: true,
            combined_gu: true,
            embed_gather: true,
            gpu_sample: true,
            argmax_rows: true,
            argmax_prob: true,
            // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate) — the
            // `rmsnorm_gate` kernel (rmsnorm.comp's -DGATE build). Collapses QkNorm→GatedAct's
            // read-after-write barrier into one dispatch. INFR_NO_GATED_RMSNORM forces the split
            // form for A/B.
            gated_rmsnorm: true,
            // Every KV write/read kernel maps position -> row modulo the cache's row capacity
            // (identity on full-context caches), so SWA layers may get window-sized ring caches.
            kv_swa_ring: true,
            // `execute_static`/the replay tape dispatch straight against the bound buffers (only
            // `Internal` handles get backend scratch — see `alloc_scratch`), so an op writing a
            // bound `Input` writes the caller's memory and the next execute sees it.
            graph_input_inplace: true,
            // An EXL3 weight stays packed and runs on the trellis kernels (plan 31 S7d-3), or,
            // with `exl3.native` off, is dequantized on the host at load and uploaded as dense
            // F16 (plan 31 S7d-1).
            exl3: if tuned.exl3_native {
                infr_core::Exl3Weights::Native
            } else {
                infr_core::Exl3Weights::DenseF16Unpadded
            },
        };

        // Publish this device's descriptor-range ceiling before anything can record a binding
        // against it (see `MAX_STORAGE_BUFFER_RANGE`).
        MAX_STORAGE_BUFFER_RANGE
            .fetch_min(props.limits.max_storage_buffer_range, Ordering::Relaxed);

        let SubmitBudget {
            submit_split_disabled,
            slow_device,
            work,
            submit_dispatch_cap,
            split_prefill_only,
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

        // The held-buffer cache's budget, in bytes (`recycle.rs`).
        let act_recycle_bytes = vkcfg.act_recycle_mb.saturating_mul(1 << 20);

        // ── on-disk pipeline cache (see `pcache.rs`) ───────────────────────────
        cleanup.pcache = crate::pcache::PcachePersist::new(&props, vkcfg.pipeline_cache_disk);
        let initial = cleanup
            .pcache
            .as_ref()
            .and_then(|p| p.load())
            .unwrap_or_default();
        let mut pc_info = vk::PipelineCacheCreateInfo::default();
        if !initial.is_empty() {
            pc_info = pc_info.initial_data(&initial);
        }
        // A corrupt-but-well-enveloped blob can still fail creation: retry empty, never fatal.
        let pipeline_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
            .or_else(|_| unsafe {
                device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            })
            .unwrap_or(vk::PipelineCache::null());
        cleanup.pipeline_cache = pipeline_cache;

        // Built before `device` moves into `VulkanShared` below.
        let push_descriptor =
            has_push_descriptor.then(|| ash::khr::push_descriptor::Device::new(instance, &device));

        // External-memory fd loader (`vkGetMemoryFdKHR`/`vkGetMemoryFdPropertiesKHR`) — present only
        // when the device extension was enabled above. `Some` here is the sole gate the P2P path
        // checks (`p2p.rs`); `None` = this backend offers no host-less cross-device transport.
        let external_memory_fd =
            has_ext_mem_fd.then(|| ash::khr::external_memory_fd::Device::new(instance, &device));
        // External-semaphore fd loader (`vkGetSemaphoreFdKHR`/`vkImportSemaphoreFdKHR`) — the gate for
        // the tensor-parallel GPU-side all-reduce sync. `Some` only when the fd ext AND the timeline
        // feature are both present (both enabled above); else the all-reduce uses the host fence.
        let external_semaphore_fd =
            has_ext_sem.then(|| ash::khr::external_semaphore_fd::Device::new(instance, &device));

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        // Probed for UMA parts ONLY — on a discrete card the non-device-local heap is host RAM
        // across PCIe and must never receive a GpuOnly buffer (see `probe_uma_overflow_type`).
        let uma_overflow_type = caps
            .unified_memory
            .then(|| probe_uma_overflow_type(&mem_props))
            .flatten();
        // Same probe, but WITHOUT the UMA gate — on a discrete card this resolves to the GTT
        // host-visible type (system RAM over PCIe). Only the opt-in KV-overflow path uses it.
        let host_overflow_type = probe_uma_overflow_type(&mem_props);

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

        let vram_limit = cfg.kernels.vulkan.vram_limit;
        let vram_breakdown = cfg.prof.vram;
        // SAFETY (`Pool::new`'s contract, where each part is upheld):
        // - `device` outlives the pool, and the GPU is done with every block before it is freed or
        //   the pool is dropped: `VulkanShared` owns both, and its `Drop` drains the queue
        //   (`wait_queue_idle`), returns without touching either when that fails (a hung device
        //   leaks the pool and the device), and otherwise drops the pool (`ManuallyDrop::drop`)
        //   before `destroy_device`. A buffer's memory is freed in `VkBuffer::drop` next to its
        //   `vkDestroyBuffer`, which Vulkan already requires the GPU to be done with, and a
        //   poisoned backend (`gpu_wait`) leaks it instead of freeing it.
        // - the device is Vulkan 1.1 or later, and its
        //   `bufferDeviceAddress` feature is enabled: `has_bda` is hard-required above, and it
        //   includes the 1.1 floor.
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
                device,
                queue,
                queue_family_index,
                cmd_pool: Mutex::new(cmd_pool),
                pool: ManuallyDrop::new(pool),
                caps,
                has_mem_budget,
                budget_ceiling: OnceLock::new(),
                vram_limit,
                max_mem_alloc_size,
                kv_alloc_cost: OnceLock::new(),
                max_memory_allocations: u64::from(props.limits.max_memory_allocation_count),
                raw_memory_allocations: AtomicU64::new(0),
                kernel_limits: crate::caps::KernelLimits::of(
                    &props.limits,
                    max_compute_workgroup_subgroups,
                ),
                rte_f16: AtomicBool::new(false),
                wave64,
                slow_device,
                i8cm_layout: OnceLock::new(),
                push_descriptor,
                external_memory_fd,
                has_dma_buf: has_ext_mem_dma_buf,
                #[cfg(test)]
                external_memory_host: present.has_ext_mem_host,
                driver_id: device_probe
                    .driver_id_reported
                    .then_some(device_probe.driver_id),
                external_semaphore_fd,
                kernels: Mutex::new(HashMap::new()),
                base_pipelines: Mutex::new(HashMap::new()),
                work,
                pipeline_cache,
                pcache,
                weight_pb: Mutex::new(None),
                device_used: AtomicU64::new(0),
                act_live: AtomicU64::new(0),
                act_peak: AtomicU64::new(0),
                act_recycler: Mutex::new(recycle::Recycler::new(act_recycle_bytes)),
                act_held: AtomicU64::new(0),
                vram_checkpoints: VramCheckpoints::default(),
                decode_recordings: AtomicU64::new(0),
                precision: precision::PrecisionLog::default(),
                dense_epoch_move_in: AtomicU64::new(0),
                i8cm_kq_counts: [const { AtomicU64::new(0) }; 3],
                linear_tier_counts: [const { AtomicU64::new(0) }; 3],
                static_executes: AtomicU64::new(0),
                arena_barriers: AtomicU64::new(0),
                submit_dispatch_cap: AtomicUsize::new(submit_dispatch_cap),
                split_prefill_only: AtomicBool::new(split_prefill_only),
                submit_split_disabled,
                segment_ts_period,
                segment_ts_bits,
                host_query_reset,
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
                uma_overflow_type,
                host_overflow_type,
                kv_spill: SpillTally::default(),
                kv_spill_reserve: AtomicU64::new(0),
                staging_ring: Mutex::new(None),
                ring_placement: OnceLock::new(),
                gpu_wait,
            }),
        };

        post_init_probes(&backend, &device_probe, vram_limit, rte_f16_supported)?;

        Ok(backend)
    }
}
