//! The probes of device init that need a built backend.

use super::*;

/// The allocation probes, the budget ceiling, the limit notes and the kernel checks a new backend
/// runs before it is handed out.
pub(super) fn post_init_probes(
    backend: &VulkanBackend,
    device_probe: &crate::caps::DeviceProbe,
    vram_limit: Option<SizeSpec>,
    rte_f16_supported: bool,
) -> Result<()> {
    // Before the backend allocates anything (the probes below are its first allocations), so
    // the line shows what the driver holds for the device, queue and pipeline cache alone.
    if backend.cfg.prof.vram {
        vram_checkpoint(&backend.shared, "backend open", false);
    }
    // Before anything reads the memory budget: see `probe_kv_alloc_cost`.
    backend.shared.kv_alloc_cost();
    // After it, so the ceilings are read with none of its probes held, and before anything
    // else reads the budget.
    let ceiling = match ceiling_kind(
        cfg!(windows),
        device_probe,
        backend.shared.caps.unified_memory,
        backend.shared.has_mem_budget,
        backend.shared.tuning.wddm_budget_pct,
    ) {
        CeilingKind::AnvProbe => {
            probe_budget_ceiling(&backend.shared).map(BudgetCeiling::AnvTracked)
        }
        CeilingKind::Wddm(pct) => {
            wddm_discrete_budget_ceiling(&backend.shared, pct).map(BudgetCeiling::WddmPhysical)
        }
        CeilingKind::None => None,
    };
    backend.shared.budget_ceiling.get_or_init(|| ceiling);

    // `kernels.vulkan.vram_limit`: say what every budget on this device will be measured
    // against, beside the device's own figure, so a limited run's numbers are not read as the
    // device's — and say so too when the limit is set but changes nothing.
    if let Some(limit) = vram_limit {
        let v = vram_info(&backend.shared, true);
        match v.limited_from {
            Some(real) => tracing::warn!(
                "[infr] GPU: VRAM LIMIT — budgeting against {} of this device's {} \
                 (INFR_VRAM_LIMIT / kernels.vulkan.vram_limit); the context fit, placement \
                 and the allocation guard all see the limit",
                fmt_bytes(v.total),
                fmt_bytes(real),
            ),
            None => tracing::info!(
                "[infr] GPU: VRAM LIMIT {} is at or above this device's {}: no effect",
                fmt_bytes(limit.resolve(v.total)),
                fmt_bytes(v.total),
            ),
        }
    }
    if let Some(msg) = kv_overflow_no_budget_warning(
        kv_overflow_enabled(&backend.cfg),
        backend.cfg.kv.overflow_specified,
        backend.shared.caps.unified_memory,
        backend.shared.has_mem_budget,
    ) {
        tracing::warn!("{msg}");
    }

    // Before any other kernel is built: every f16 kernel compiled from here on is patched or not
    // according to what this finds.
    backend.arm_f16_rounding(rte_f16_supported);
    // The int8 coopmat tier's accumulator-layout check — a real dispatch, so it can only run
    // once the backend exists. No-op unless that tier is actually asked for.
    backend.verify_i8_coopmat_layout();
    // The wave64 path's one assumption about the driver, measured before any kernel relies on
    // it: a failure refuses the device (or the forced path) instead of computing wrong.
    if backend.shared.wave64 {
        let layout = backend
            .run_wave64_probe()
            .and_then(|out| crate::caps::check_wave64_layout(&out).map_err(be));
        if let Err(e) = layout {
            return Err(be(format!(
                "the wave64 path is unsafe on this driver ({e}) — falling back to another \
                 backend"
            )));
        }
    }

    Ok(())
}
