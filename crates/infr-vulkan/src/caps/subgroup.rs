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

/// How the kernels' subgroup arithmetic is met on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupMode {
    /// Kernels that ask for a pinned width get it (32, or 16 for the Intel builds), and
    /// `shaders/wave64.glsl`'s `W64` stays false.
    Native,
    /// Native execution at a width narrower than 32: `8` or `16` by default on a device that can
    /// use neither 32 nor 64, `4` behind opt-in `kernels.vulkan.subgroup_width=4`, or any of
    /// `4`, `8`, `16` forced via `kernels.vulkan.subgroup_width` on a wider device.
    Narrow { width: u32, forced: bool },
    /// Non-parameterized pipelines run at 64 (required of the driver, or the device's only width)
    /// and set `W64`, so `wave64.glsl` gives unconverted kernels 32-lane virtual subgroups, while
    /// converted `params.glsl` kernels run natively at `P_SG = 64` (`W64 = false`). `forced` =
    /// the device could pin 32, and `kernels.vulkan.force_wave64` or
    /// `kernels.vulkan.subgroup_width=64` asked for this path anyway.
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
/// takes [`SubgroupMode::Wave64`]; one whose largest usable width is 16 or 8 takes
/// [`SubgroupMode::Narrow`]; a width-4-only device is refused by default and accepted behind
/// `kernels.vulkan.subgroup_width=4` (`INFR_SUBGROUP_WIDTH=4`). Anything else (no size control,
/// no supported width, or a range of widths that compute cannot require one of) is refused, as is
/// a device whose compute stage lacks [`REQUIRED_SUBGROUP_OPS`]. `force_wave64` and
/// `subgroup_width` override the selection on a device that can pin the requested width, and are
/// errors on one that cannot.
pub fn subgroup_mode(
    p: &SubgroupProbe,
    force_wave64: bool,
    subgroup_width: Option<u32>,
) -> Result<SubgroupMode, String> {
    if force_wave64
        && let Some(w) = subgroup_width
        && w != 64
    {
        return Err(format!(
            "kernels.vulkan.force_wave64 and kernels.vulkan.subgroup_width={w} cannot both be set"
        ));
    }
    let one_width = p.min == p.max;
    let usable =
        |w: u32| p.size_control && p.min <= w && w <= p.max && (one_width || p.can_require_size());
    let mode = match (force_wave64, subgroup_width) {
        (true, _) | (false, Some(64)) => {
            if usable(64) {
                SubgroupMode::Wave64 { forced: usable(32) }
            } else {
                let knob = if force_wave64 {
                    "kernels.vulkan.force_wave64 is set"
                } else {
                    "kernels.vulkan.subgroup_width is set to 64"
                };
                return Err(format!(
                    "{knob}, but this device cannot pin a subgroup size of 64 \
                     (range [{}, {}], subgroup_size_control={}, required sizes in {:?})",
                    p.min, p.max, p.size_control, p.required_size_stages
                ));
            }
        }
        (false, Some(w)) => {
            if !matches!(w, 4 | 8 | 16 | 32) {
                return Err(format!(
                    "kernels.vulkan.subgroup_width={w} is not supported (expected 4, 8, 16, 32, \
                     or 64)"
                ));
            }
            if !usable(w) {
                return Err(format!(
                    "kernels.vulkan.subgroup_width is set to {w}, but this device cannot pin a \
                     subgroup size of {w} (range [{}, {}], subgroup_size_control={}, required \
                     sizes in {:?})",
                    p.min, p.max, p.size_control, p.required_size_stages
                ));
            }
            if w == 32 {
                SubgroupMode::Native
            } else {
                let wider_usable =
                    usable(32) || usable(64) || (w < 16 && usable(16)) || (w < 8 && usable(8));
                SubgroupMode::Narrow {
                    width: w,
                    forced: wider_usable,
                }
            }
        }
        (false, None) => {
            if usable(32) {
                SubgroupMode::Native
            } else if usable(64) {
                SubgroupMode::Wave64 { forced: false }
            } else if usable(16) {
                SubgroupMode::Narrow {
                    width: 16,
                    forced: false,
                }
            } else if usable(8) {
                SubgroupMode::Narrow {
                    width: 8,
                    forced: false,
                }
            } else if usable(4) {
                return Err(format!(
                    "this device's largest usable subgroup size is 4 (range [{}, {}]), which is \
                     untested and opt-in; set kernels.vulkan.subgroup_width=4 \
                     (INFR_SUBGROUP_WIDTH=4) to try it",
                    p.min, p.max
                ));
            } else {
                return Err(format!(
                    "infr's Vulkan backend requires a subgroup size of 8, 16, 32, or 64 (or 4 \
                     with kernels.vulkan.subgroup_width=4) that it can pin or that is the \
                     device's only one; this device's subgroup range is [{}, {}], \
                     subgroup_size_control={} and required sizes are taken in {:?}",
                    p.min, p.max, p.size_control, p.required_size_stages
                ));
            }
        }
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
