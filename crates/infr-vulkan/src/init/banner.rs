//! The banner phase of device init: the startup lines and the submit splitter's budget.

use super::*;

/// The submit splitter's settings for a new backend.
pub(super) struct SubmitBudget {
    pub(super) submit_split_disabled: bool,
    pub(super) slow_device: bool,
    pub(super) work: crate::work::WorkModel,
    pub(super) submit_dispatch_cap: usize,
    pub(super) split_prefill_only: bool,
}

/// Print the device banner and its notes, and settle the submit budget on the way.
#[expect(
    clippy::too_many_arguments,
    reason = "the banner prints what the earlier phases found, one value each"
)]
pub(super) fn announce_device(
    cfg: &Config,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    caps: &Capabilities,
    facts: &tuning::DeviceFacts,
    tuned: &tuning::Tuning,
    tuning_report: &tuning::TuningReport,
    device_arch: crate::caps::DeviceArch,
    driver_label: &str,
    i8_dot_detected: bool,
) -> SubmitBudget {
    // One-line device banner (stderr) — the first thing to check on a portability bug report:
    // which GPU was picked and which kernel tiers are live. `y`/`n` per capability + the
    // subgroup range + shared-mem budget. Printed on every `VulkanBackend::new()` (no
    // process-wide dedup): a single run constructing several backends on the same device (an
    // `infr bench` MTP rep loop; a CPU/Vulkan parity check) now genuinely means one construction
    // per printed line, not a duplicate — `DenseSeamChat`'s MTP chat path shares ONE backend
    // across `warmup()` + every turn (see `chat/vulkan.rs`'s `mtp_vk`), so an ordinary
    // `INFR_MTP=1` run prints exactly one banner again without needing this dedup.
    let yn = |b: bool| if b { "y" } else { "n" };
    // `y(off)`: the device has the packed int8 dot and the backend does not use it
    // (`kernels.vulkan.i8_dot`, the config mask that leaves the dot off in the probe).
    let i8_dot_banner = match (i8_dot_detected, caps.i8_dot) {
        (true, false) => "y(off)",
        (_, used) => yn(used),
    };
    tracing::info!(
        "[infr] GPU: {} | {:?}/{} | f16:{} f16cm:{} bf16:{} bf16dot:{} bf16cm:{} f8:{} \
         f8cm:{} f4cm:{} i8:{} i8dot:{} i8cm:{} cm2:{} cvec:{} cvecf16:{} sgrot:{} \
         subgroup:{}-{} sgp:{} cores:{} shared:{}KB tune:{}",
        caps.name,
        device_arch,
        driver_label,
        yn(caps.f16),
        yn(caps.f16_coopmat()),
        yn(caps.bf16),
        yn(caps.bf16_dot),
        yn(caps.bf16_coopmat()),
        yn(caps.f8),
        yn(caps.f8_coopmat()),
        yn(caps.f4_coopmat()),
        yn(caps.i8),
        i8_dot_banner,
        yn(caps.i8_coopmat()),
        yn(caps.coopmat2),
        yn(caps.coopvec),
        yn(caps.coopvec_f16_f32),
        yn(caps.subgroup_rotate),
        caps.subgroup_min,
        caps.subgroup_max,
        caps.sg_pref,
        // Shader cores (AMD CUs / NVIDIA SMs / Intel Xe-cores), "?" when this device reports
        // none — see `caps::shader_core_count`.
        if caps.compute_units > 0 {
            caps.compute_units.to_string()
        } else {
            "?".to_string()
        },
        caps.max_shared_memory_bytes / 1024,
        tuning_report.hash(),
    );
    // The fp8 tier is opt-in and unvalidated (see `native_gemm_f8cm_q8_0.comp`): say so where
    // the tuning parameter is read, so its output is never mistaken for a supported path's.
    if tuned.gemm_f8cm_enabled {
        tracing::warn!(
            "[infr] gemm_f8cm.enabled: EXPERIMENTAL, not validated on hardware — the fp8 Q8_0 \
             prefill GEMM casts weights to E4M3 without a scale, losing most of their \
             precision ({} on this device)",
            if caps.f8_coopmat() {
                "ENGAGED"
            } else {
                "inert: no fp8 cooperative matrix"
            }
        );
    }
    // Submit splitter (see `VulkanShared::submit_dispatch_cap`): the initial, pre-measurement
    // cap. `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) overrides it (`0` = never
    // split) — the kill switch if this ever misjudges a device. A non-numeric value is still
    // rejected loudly, now by the env layer, with the SAME text
    // (`ConfigError::Env` renders as `INFR_SUBMIT_DISPATCHES: expected a dispatch count …`).
    // A configured 0 is the kill switch: never split, and never let a measurement arm it.
    let submit_split_disabled = cfg.device.submit_dispatches == Some(0);
    // The unset value is the tuning parameter `submit.initial_dispatches` (its default is
    // `infr_core::initial_submit_dispatch_cap` over the device facts, so `infr tune show`
    // says what the first forward runs with and why).
    let slow_device = facts.slow_class();
    // The work bound (`crate::work`).
    let work = crate::work::WorkModel::new(
        tuned.submit_budget_ms,
        tuned.submit_prior_gflops,
        facts.dot_accelerated,
        facts.reset_prone(),
    );
    let submit_dispatch_cap = cfg
        .device
        .submit_dispatches
        .unwrap_or(tuned.submit_initial_dispatches);
    // The slow-class seed (the parameter's derived default) protects prefill only (see
    // `decode_submit_cap`); a cap set anywhere else — `device.submit_dispatches`, or
    // `submit.initial_dispatches` from a tuning row, a tuning file or the user — applies to
    // every forward, as on an integrated device.
    let initial_cap_is_derived = tuning_report
        .params
        .iter()
        .any(|p| p.key == "submit.initial_dispatches" && p.source == "default");
    let split_prefill_only = prefill_only_seed(
        cfg.device.submit_dispatches,
        initial_cap_is_derived,
        caps.integrated,
        slow_device,
        submit_dispatch_cap,
    );
    // Integrated GPUs run a DIFFERENT shape of forward (smaller prefill chunk, and the whole
    // pass split across several submits so no single command buffer can trip the GPU's hang
    // watchdog), so say so out loud: it is the first thing to check when an iGPU run hangs or
    // prefills slowly. Silent on every discrete device (nothing changed there).
    if caps.integrated {
        tracing::info!(
            "[infr] GPU: INTEGRATED (cu:{}) — prefill chunk {} rows, forward split every {} \
             dispatches to stay under the GPU hang watchdog; INFR_UBATCH / \
             INFR_SUBMIT_DISPATCHES override",
            if caps.compute_units > 0 {
                caps.compute_units.to_string()
            } else {
                "?".to_string()
            },
            tuned.submit_ubatch_rows,
            submit_dispatch_cap,
        );
    }
    // On a unified-memory part the budget guard counts EVERY heap, not just the device-local
    // one (see `vram_info`) — a materially different capacity, and the second thing to check
    // when an iGPU either loads a model you didn't expect to fit or starts swapping. Print the
    // number it will actually budget against. Silent on every discrete device.
    if caps.unified_memory {
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed.
        let mp = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let (mut all, mut dev_local) = (0u64, 0u64);
        for heap in &mp.memory_heaps[..mp.memory_heap_count as usize] {
            all += heap.size;
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                dev_local += heap.size;
            }
        }
        tracing::info!(
            "[infr] GPU: UNIFIED MEMORY — budgeting against all {} heaps ({}), not the \
             device-local slice alone ({}); this GPU's memory IS system RAM{}",
            mp.memory_heap_count,
            fmt_bytes(all),
            fmt_bytes(dev_local),
            match vram_cap(cfg.kernels.vulkan.max_vram, all) {
                Some(cap) => format!("; INFR_MAX_VRAM caps that at {}", fmt_bytes(cap)),
                None => String::new(),
            },
        );
    }

    SubmitBudget {
        submit_split_disabled,
        slow_device,
        work,
        submit_dispatch_cap,
        split_prefill_only,
    }
}
