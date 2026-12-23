//! How the kernels' subgroup width and operations are met on a device.

use super::*;

// ── subgroup width ───────────────────────────────────────────────────────────────────────────────

/// What a device reports about its subgroups, as [`subgroup_mode`] needs it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubgroupProbe {
    /// `subgroupSizeControl` is enabled: a pipeline can pin `requiredSubgroupSize`.
    pub size_control: bool,
    /// `minSubgroupSize` (0 without size control).
    pub min: u32,
    /// `maxSubgroupSize` (0 without size control).
    pub max: u32,
    /// `VkPhysicalDeviceSubgroupProperties::supportedOperations`.
    pub operations: vk::SubgroupFeatureFlags,
    /// `VkPhysicalDeviceSubgroupProperties::supportedStages`.
    pub stages: vk::ShaderStageFlags,
    /// `VkPhysicalDeviceSubgroupSizeControlProperties::requiredSubgroupSizeStages` (empty without
    /// size control): a width can be pinned only in a stage listed here.
    pub required_size_stages: vk::ShaderStageFlags,
}

/// How the kernels' 32-lane subgroup arithmetic is met on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubgroupMode {
    /// Kernels that ask for a pinned width get it (32, or 16 for the Intel builds), and
    /// `shaders/wave64.glsl`'s `W64` stays false.
    Native,
    /// Every pipeline pins 64 and sets `W64`, so `wave64.glsl` gives each kernel 32-lane virtual
    /// subgroups (see the header's own notes). `forced` = the device could pin 32, and `kernels.vulkan.force_wave64` (a
    /// testing knob) asked for this path anyway.
    Wave64 { forced: bool },
}

/// Subgroup operations every kernel module needs: `wave64.glsl` is included by every kernel that
/// uses subgroups, and declares its clustered operations whether or not `W64` is live.
pub(crate) const REQUIRED_SUBGROUP_OPS: vk::SubgroupFeatureFlags =
    vk::SubgroupFeatureFlags::from_raw(
        vk::SubgroupFeatureFlags::BASIC.as_raw()
            | vk::SubgroupFeatureFlags::ARITHMETIC.as_raw()
            | vk::SubgroupFeatureFlags::CLUSTERED.as_raw(),
    );

/// Subgroup operations `attn_flash_sg` adds to [`REQUIRED_SUBGROUP_OPS`]; a device without them
/// keeps `attn_flash.sg_rows` off.
pub(crate) const FLASH_SG_SUBGROUP_OPS: vk::SubgroupFeatureFlags =
    vk::SubgroupFeatureFlags::from_raw(
        vk::SubgroupFeatureFlags::SHUFFLE.as_raw() | vk::SubgroupFeatureFlags::VOTE.as_raw(),
    );

/// Whether a device reporting `ops` in compute shaders can run `attn_flash_sg`.
pub(crate) fn flash_sg_supported(ops: vk::SubgroupFeatureFlags) -> bool {
    ops.contains(FLASH_SG_SUBGROUP_OPS)
}

/// Decide the [`SubgroupMode`], or refuse the device with the reason.
///
/// A device that can pin 32 runs natively; one that can pin only 64 (AMD GCN: Polaris, Vega) runs
/// the wave64 emulation; anything else (no size control, or a range holding neither) is refused,
/// as is a device whose compute stage lacks [`REQUIRED_SUBGROUP_OPS`]. `force_wave64` takes the
/// wave64 path on a device that can pin both widths, and is an error on one that cannot pin 64.
pub(crate) fn subgroup_mode(p: &SubgroupProbe, force_wave64: bool) -> Result<SubgroupMode, String> {
    let pins_compute = p
        .required_size_stages
        .contains(vk::ShaderStageFlags::COMPUTE);
    let can_pin = |w: u32| p.size_control && pins_compute && p.min <= w && w <= p.max;
    let mode = if can_pin(64) && (force_wave64 || !can_pin(32)) {
        SubgroupMode::Wave64 {
            forced: can_pin(32),
        }
    } else if force_wave64 {
        return Err(format!(
            "kernels.vulkan.force_wave64 is set, but this device cannot pin a subgroup size of 64 \
             (range [{}, {}], subgroup_size_control={}, required sizes in {:?})",
            p.min, p.max, p.size_control, p.required_size_stages
        ));
    } else if can_pin(32) {
        SubgroupMode::Native
    } else {
        return Err(format!(
            "infr's Vulkan backend requires a pinnable subgroup size of 32 or 64; this device's \
             subgroup range is [{}, {}], subgroup_size_control={} and required sizes are taken in \
             {:?}",
            p.min, p.max, p.size_control, p.required_size_stages
        ));
    };
    if !p.stages.contains(vk::ShaderStageFlags::COMPUTE)
        || !p.operations.contains(REQUIRED_SUBGROUP_OPS)
    {
        return Err(format!(
            "infr's Vulkan backend requires the basic, arithmetic and clustered subgroup \
             operations in compute shaders; this device reports operations {:?} in stages {:?}",
            p.operations, p.stages
        ));
    }
    Ok(mode)
}

/// Invocations in `wave64_probe.comp`'s one workgroup (its `local_size_x`).
pub(crate) const WAVE64_PROBE_INVOCATIONS: usize = 32;

/// Judge `wave64_probe.comp`'s readback: three words per invocation — the number of subgroups, the
/// lanes in its subgroup, its inclusive-scan rank — which must read `(1, 32, index + 1)` for the
/// wave64 path's assumptions to hold on this driver: a workgroup of at most 32 invocations is one
/// subgroup (so `wave64.glsl` may use the plain subgroup operations for it, wherever its lanes sit
/// in the wave), and the scan runs in invocation order (which `deltanet_gates.comp` reads).
pub(crate) fn check_wave64_layout(out: &[u32]) -> Result<(), String> {
    if out.len() != WAVE64_PROBE_INVOCATIONS * 3 {
        return Err(format!(
            "the wave64 probe returned {} words, expected {}",
            out.len(),
            WAVE64_PROBE_INVOCATIONS * 3
        ));
    }
    for (i, w) in out.as_chunks::<3>().0.iter().enumerate() {
        let want = [1, WAVE64_PROBE_INVOCATIONS as u32, i as u32 + 1];
        if *w != want {
            return Err(format!(
                "a {WAVE64_PROBE_INVOCATIONS}-wide workgroup at subgroup 64: invocation {i} saw \
                 (subgroups, lanes in its subgroup, scan rank) = {w:?}, expected {want:?}"
            ));
        }
    }
    Ok(())
}
