//! The device limits a kernel's workgroup and push constants are held to.

use super::*;
use crate::subgroup::StagePin;

// ── device limits ────────────────────────────────────────────────────────────────────────────────

/// The device limits every kernel is checked against before its pipeline is built
/// (`ops::try_make_compute_kernel`). Vulkan guarantees only a floor for each, so the number the
/// device reports is the one that decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelLimits {
    /// `maxPushConstantsSize`.
    pub(crate) push_constants: u32,
    /// `maxComputeWorkGroupInvocations`.
    pub(crate) workgroup_invocations: u32,
    /// `maxComputeWorkGroupSize`.
    pub(crate) workgroup_size: [u32; 3],
    /// `maxComputeWorkGroupCount`: the widest grid a dispatch may name in each dimension. Every
    /// recorded dispatch is held to it ([`Self::check_grid`]). The batched-MoE expert GEMMs, whose
    /// grid cannot be split, ask for x beforehand (`Recorder::expert_grid_x_or_refuse`);
    /// `Recorder::dispatch_wide` splits at the guaranteed minimum.
    pub(crate) workgroup_count: [u32; 3],
    /// `maxComputeWorkgroupSubgroups`: a pipeline that pins a width runs at most this many
    /// subgroups a workgroup. 0 where the driver reports none (which without subgroup size
    /// control is where nothing is pinned); no value can be true there, so nothing is checked
    /// against it.
    pub(crate) workgroup_subgroups: u32,
    /// [`SubgroupProbe::unrequired_size`]: the device's only subgroup width where no required
    /// size may be chained to a pipeline, `None` where one is.
    pub(crate) unrequired_subgroup_size: Option<u32>,
}

impl KernelLimits {
    pub(crate) fn of(
        limits: &ash::vk::PhysicalDeviceLimits,
        workgroup_subgroups: u32,
        subgroups: &SubgroupProbe,
    ) -> Self {
        Self {
            push_constants: limits.max_push_constants_size,
            workgroup_invocations: limits.max_compute_work_group_invocations,
            workgroup_size: limits.max_compute_work_group_size,
            workgroup_count: limits.max_compute_work_group_count,
            workgroup_subgroups,
            unrequired_subgroup_size: subgroups.unrequired_size(),
        }
    }

    /// Refuse a dispatch of kernel `name` whose `grid` exceeds [`Self::workgroup_count`] in any
    /// dimension.
    pub(crate) fn check_grid(&self, name: &str, grid: [u32; 3]) -> Result<(), String> {
        match (0..3).find(|&d| grid[d] > self.workgroup_count[d]) {
            None => Ok(()),
            Some(d) => Err(format!(
                "kernel {name:?} needs {} workgroups in dimension {d}, but this device's \
                 maxComputeWorkGroupCount[{d}] is {}",
                grid[d], self.workgroup_count[d]
            )),
        }
    }

    /// Whether the pipeline `shape` makes of `spv` passes [`check_kernel_workgroup`] on this
    /// device. A caller choosing between a wide kernel and a narrower drop-in asks THIS, with the
    /// shape and `wave64` the build will be given, so the choice and the pipeline-build refusal
    /// cannot disagree.
    pub(crate) fn admits(&self, spv: &[u32], shape: Shape, wave64: bool) -> bool {
        check_kernel_workgroup("", spv, shape, wave64, self).is_ok()
    }
}

/// [`check_workgroup_size`] over the workgroup `spv` runs as `shape` specializes it, at the width
/// `shape` pins it to (on the wave64 path that is not the width asked for). Returns the pin the
/// pipeline is to be created with, and refuses one the device cannot take
/// ([`crate::subgroup::SubgroupPin::for_stage`]). A module with no readable local size passes the
/// size check (no shader here lacks one — `spirv::tests` asserts it — so this skips nothing real).
pub fn check_kernel_workgroup(
    name: &str,
    spv: &[u32],
    shape: Shape,
    wave64: bool,
    limits: &KernelLimits,
) -> Result<Option<StagePin>, String> {
    let pin = shape
        .pin(wave64, spv)
        .map(|p| p.for_stage(limits.unrequired_subgroup_size))
        .transpose()
        .map_err(|e| format!("kernel {name:?} {e}"))?;
    if let Some(local) = crate::spirv::local_size_with(spv, &shape.constants(wave64, spv)) {
        check_workgroup_size(name, local, pin.map(StagePin::width), limits)?;
    }
    Ok(pin)
}

/// Refuse a kernel whose workgroup (its SPIR-V `LocalSize`) exceeds this device's
/// `maxComputeWorkGroupSize` in any dimension or `maxComputeWorkGroupInvocations` in total, or
/// one `pinned` to a subgroup width that exceeds that width times `maxComputeWorkgroupSubgroups`.
/// The sizes are fixed by the time the pipeline is built, so a device below them cannot run that
/// kernel at all; this names the kernel and the limit instead of building a pipeline the spec
/// forbids.
pub fn check_workgroup_size(
    name: &str,
    local: [u32; 3],
    pinned: Option<u32>,
    limits: &KernelLimits,
) -> Result<(), String> {
    for (axis, (have, max)) in ["x", "y", "z"]
        .iter()
        .zip(local.iter().zip(limits.workgroup_size))
    {
        if *have > max {
            return Err(format!(
                "kernel {name:?} has local_size_{axis} = {have}, but this device's \
                 maxComputeWorkGroupSize[{axis}] is {max}"
            ));
        }
    }
    let total: u64 = local.iter().map(|&d| u64::from(d)).product();
    if total > u64::from(limits.workgroup_invocations) {
        return Err(format!(
            "kernel {name:?} has {total} invocations per workgroup, but this device's \
             maxComputeWorkGroupInvocations is {}",
            limits.workgroup_invocations
        ));
    }
    if let Some(width) = pinned.filter(|_| limits.workgroup_subgroups > 0) {
        let max = u64::from(width) * u64::from(limits.workgroup_subgroups);
        if total > max {
            return Err(format!(
                "kernel {name:?} has {total} invocations per workgroup pinned to {width} lanes, \
                 but this device's maxComputeWorkgroupSubgroups is {} ({max} invocations)",
                limits.workgroup_subgroups
            ));
        }
    }
    Ok(())
}

/// Refuse a kernel whose push-constant block does not fit this device's `maxPushConstantsSize`.
///
/// Vulkan only guarantees 128 bytes and nothing here queried the real number before, so every
/// push block was safe by inspection rather than by check. `vkCreatePipelineLayout` would fail the
/// VUID anyway, but as a driver error at pipeline-build time naming nothing useful; this names the
/// kernel and the two numbers.
pub fn check_push_constant_size(name: &str, push_size: u32, limit: u32) -> Result<(), String> {
    if push_size > limit {
        return Err(format!(
            "kernel {name:?} pushes {push_size} bytes of push constants, but this device's \
             maxPushConstantsSize is {limit}"
        ));
    }
    Ok(())
}
