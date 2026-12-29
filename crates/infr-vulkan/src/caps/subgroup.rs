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
    /// Native execution at a standard width: `32` (or `16` for Intel builds) on wave32-capable
    /// devices, or `64` on wave64-only devices (AMD GCN) and when `kernels.vulkan.force_wave64`
    /// or `kernels.vulkan.subgroup_width=64` forces native 64-lane execution.
    Native { width: u32, forced: bool },
    /// Native execution at a width narrower than 32: `8` or `16` by default on a device that can
    /// use neither 32 nor 64, `4` behind opt-in `kernels.vulkan.subgroup_width=4`, or any of
    /// `4`, `8`, `16` forced via `kernels.vulkan.subgroup_width` on a wider device.
    Narrow { width: u32, forced: bool },
}

impl SubgroupMode {
    /// Whether the backend runs on the native 64-lane path (wave64-only hardware or forced via
    /// `force_wave64` / `subgroup_width=64`).
    pub const fn is_wave64(self) -> bool {
        matches!(self, Self::Native { width: 64, .. })
    }
}

/// Subgroup operations compute kernels require across the backend (`basic`, `arithmetic`, and
/// `clustered`, declared by `shaders/params.glsl` and clustered-reduction kernels).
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
/// device that can use 32 runs natively at 32; one that can use only 64 (AMD GCN: Polaris, Vega,
/// Renoir) runs natively at 64 (`SubgroupMode::Native { width: 64, forced: false }`); one whose
/// largest usable width is 16 or 8 takes [`SubgroupMode::Narrow`]; a width-4-only device is
/// refused by default and accepted behind `kernels.vulkan.subgroup_width=4`
/// (`INFR_SUBGROUP_WIDTH=4`). Anything else (no size control, no supported width, or a range of
/// widths that compute cannot require one of) is refused, as is a device whose compute stage lacks
/// [`REQUIRED_SUBGROUP_OPS`]. `force_wave64` and `subgroup_width` override the selection on a
/// device that can pin the requested width, and are errors on one that cannot.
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
                SubgroupMode::Native {
                    width: 64,
                    forced: usable(32),
                }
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
                SubgroupMode::Native {
                    width: 32,
                    forced: false,
                }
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
                SubgroupMode::Native {
                    width: 32,
                    forced: false,
                }
            } else if usable(64) {
                SubgroupMode::Native {
                    width: 64,
                    forced: false,
                }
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
