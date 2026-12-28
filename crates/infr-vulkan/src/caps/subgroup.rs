//! How the kernels' subgroup width and operations are met on a device.

use super::*;

// ── subgroup width ───────────────────────────────────────────────────────────────────────────────

/// What a device reports about its subgroups, as [`subgroup_mode`] needs it.
#[derive(Clone, Copy, Debug)]
pub struct SubgroupProbe {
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

impl SubgroupProbe {
    /// Whether a compute pipeline may chain a required subgroup size (VUID-02755).
    pub fn can_require_size(&self) -> bool {
        self.size_control
            && self
                .required_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
    }

    /// The device's only width, where compute cannot require a size; `None` where it can.
    /// [`subgroup_mode`] refuses a device that cannot and has a range of widths, so for one it
    /// accepted `min` is that width.
    pub fn unrequired_size(&self) -> Option<u32> {
        (!self.can_require_size()).then_some(self.min)
    }
}

/// How the kernels' 32-lane subgroup arithmetic is met on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupMode {
    /// Kernels that ask for a pinned width get it (32, or 16 for the Intel builds), and
    /// `shaders/wave64.glsl`'s `W64` stays false.
    Native,
    /// Every pipeline runs at 64 (required of the driver, or the device's only width) and sets
    /// `W64`, so `wave64.glsl` gives each kernel 32-lane virtual subgroups (see the header's own
    /// notes). `forced` = the device could pin 32, and `kernels.vulkan.force_wave64` (a testing
    /// knob) asked for this path anyway.
    Wave64 { forced: bool },
}

/// Subgroup operations every kernel module needs: `wave64.glsl` is included by every kernel that
/// uses subgroups, and declares its clustered operations whether or not `W64` is live.
pub const REQUIRED_SUBGROUP_OPS: vk::SubgroupFeatureFlags = vk::SubgroupFeatureFlags::from_raw(
    vk::SubgroupFeatureFlags::BASIC.as_raw()
        | vk::SubgroupFeatureFlags::ARITHMETIC.as_raw()
        | vk::SubgroupFeatureFlags::CLUSTERED.as_raw(),
);

/// Subgroup operations `attn_flash_sg` adds to [`REQUIRED_SUBGROUP_OPS`]; a device without them
/// keeps `attn_flash.sg_rows` off.
pub const FLASH_SG_SUBGROUP_OPS: vk::SubgroupFeatureFlags = vk::SubgroupFeatureFlags::from_raw(
    vk::SubgroupFeatureFlags::SHUFFLE.as_raw() | vk::SubgroupFeatureFlags::VOTE.as_raw(),
);

/// Whether a device reporting `ops` in compute shaders can run `attn_flash_sg`.
pub fn flash_sg_supported(ops: vk::SubgroupFeatureFlags) -> bool {
    ops.contains(FLASH_SG_SUBGROUP_OPS)
}

/// Decide the [`SubgroupMode`], or refuse the device with the reason.
///
/// A width is usable if a compute pipeline can require it, or if it is the only one the device has
/// (AMD GCN under RADV lists no stage in `requiredSubgroupSizeStages`, and has nothing to pin). A
/// device that can use 32 runs natively; one that can use only 64 (AMD GCN: Polaris, Vega, Renoir)
/// runs the wave64 emulation; anything else (no size control, neither width, or a range of widths
/// that compute cannot require one of) is refused, as is a device whose compute stage lacks
/// [`REQUIRED_SUBGROUP_OPS`]. `force_wave64` takes the wave64 path on a device that can use both
/// widths, and is an error on one that cannot use 64.
pub fn subgroup_mode(p: &SubgroupProbe, force_wave64: bool) -> Result<SubgroupMode, String> {
    let one_width = p.min == p.max;
    let usable =
        |w: u32| p.size_control && p.min <= w && w <= p.max && (one_width || p.can_require_size());
    let mode = if usable(64) && (force_wave64 || !usable(32)) {
        SubgroupMode::Wave64 { forced: usable(32) }
    } else if force_wave64 {
        return Err(format!(
            "kernels.vulkan.force_wave64 is set, but this device cannot pin a subgroup size of 64 \
             (range [{}, {}], subgroup_size_control={}, required sizes in {:?})",
            p.min, p.max, p.size_control, p.required_size_stages
        ));
    } else if usable(32) {
        SubgroupMode::Native
    } else {
        return Err(format!(
            "infr's Vulkan backend requires a subgroup size of 32 or 64 that it can pin or that is \
             the device's only one; this device's subgroup range is [{}, {}], \
             subgroup_size_control={} and required sizes are taken in {:?}",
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
pub const WAVE64_PROBE_INVOCATIONS: usize = 32;

/// Judge `wave64_probe.comp`'s readback: three words per invocation — the number of subgroups, the
/// lanes in its subgroup, its inclusive-scan rank — which must read `(1, 32, index + 1)` for the
/// wave64 path's assumptions to hold on this driver: a workgroup of at most 32 invocations is one
/// subgroup (so `wave64.glsl` may use the plain subgroup operations for it, wherever its lanes sit
/// in the wave), and the scan runs in invocation order (which `deltanet_gates.comp` reads).
pub fn check_wave64_layout(out: &[u32]) -> Result<(), String> {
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
