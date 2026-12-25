//! The tuning parameters device init settles or notes for what the device cannot do.

use super::*;

/// Turn off the tuning parameters whose kernels this device cannot build, noting why.
pub(super) fn settle_tier_params(
    tuned: &mut tuning::Tuning,
    tuning_report: &mut tuning::TuningReport,
    sg_ops: vk::SubgroupFeatureFlags,
    has_coopmat2: bool,
    coopmat_f16: Option<(u32, u32, u32)>,
    coopmat_f8: Option<(u32, u32, u32)>,
) {
    // `attn_flash_sg` passes each row's correction by shuffle and votes on the rescale skip,
    // operations the device gate does not require: without them the build falls back to the
    // warp kernel rather than failing to create.
    if let Err(why) = crate::caps::settle_flash_sg_rows(&mut tuned.flash_sg_rows, sg_ops) {
        tuning_report.note("attn_flash.sg_rows", why);
    }
    // The opt-in coopmat2 builds need the coopmat2 gate and their operand tier; without them
    // the dispatch gates keep the parameter from acting, and the report says why.
    if let Err(why) =
        crate::caps::settle_flash_coopmat2(&mut tuned.flash_coopmat2, has_coopmat2, coopmat_f16)
    {
        tuning_report.note("attn_flash.coopmat2", why);
    }
    if let Err(why) = crate::caps::settle_gemm_f8cm_coopmat2(
        &mut tuned.gemm_f8cm_coopmat2,
        has_coopmat2,
        coopmat_f8,
    ) {
        tuning_report.note("gemm_f8cm.coopmat2", why);
    }
}

/// Note the memory parameters this device leaves unread or forces.
pub(super) fn note_memory_params(
    tuned: &tuning::Tuning,
    tuning_report: &mut tuning::TuningReport,
    integrated: bool,
    has_mem_budget: bool,
) {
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
    if !integrated && tuned.placement == tuning::MemoryPlacement::System {
        tuning_report.note("memory.placement", "no-op: discrete GPU uses device_local");
    }
}
