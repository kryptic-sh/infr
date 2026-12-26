//! Capability DECISIONS — the pure half of hardware detection.
//!
//! `init.rs` and `init/` PROBE the device (extension strings, feature bits, property structs,
//! cooperative-matrix enumeration); everything in here decides what to DO with those answers. The
//! split is deliberate and load-bearing: this box has one RX 7900 XTX (RDNA3, RADV) and no NVIDIA,
//! Intel or Apple part, so a decision that only exists inside the probe can never be exercised for
//! those vendors. As free functions over plain structs, each rule below is unit-tested against
//! synthetic NVIDIA / Intel Arc / AMD shapes — including the two drivers upstream has caught lying
//! (see [`coopmat_trust`]).
//!
//! Nothing here reads the environment, the config, or a `VkPhysicalDevice`.

use infr_core::{COOPMAT_TILE_8, COOPMAT_TILE_16};

use crate::spec::Shape;
use ash::vk;

mod arch;
mod coopmat;
mod coopmat2;
mod f32_layout;
mod i8_layout;
mod limits;
mod subgroup;

pub use arch::*;
pub use coopmat::*;
pub use coopmat2::*;
pub use f32_layout::*;
pub use i8_layout::*;
pub use limits::*;
pub use subgroup::*;

#[cfg(test)]
use arch::intel_shader_core_count;
#[cfg(test)]
use coopmat2::COOPMAT2_MIN_MAX_DIMENSION;
#[cfg(test)]
use i8_layout::{FRAG_ELEMS_PER_LANE, FRAG_SUBGROUP};

// ── pNext feature & property chain exposure ────────────────────────────────────────────────────────

/// Whether a Vulkan feature or property struct promoted to core in `core_version` (or defined by
/// an extension when `has_ext` is true) is legal to chain into `pNext` on a physical device
/// reporting `api_version`. Chaining a struct the driver does not expose is undefined behaviour.
pub fn feature_exposed(api_version: u32, core_version: u32, has_ext: bool) -> bool {
    api_version >= core_version || has_ext
}

/// Which core-or-extension feature and property structs are legal to chain into
/// `vkGetPhysicalDeviceFeatures2`, `vkGetPhysicalDeviceProperties2`, and `vkCreateDevice` on a
/// device reporting `api_version` with extension predicate `has_ext`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainSupport {
    pub subgroup_props: bool,
    pub subgroup_size_control: bool,
    pub coopmat: bool,
    pub storage_16bit: bool,
    pub storage_8bit: bool,
    pub shader_f16_int8: bool,
    pub memory_model: bool,
    pub bda: bool,
    pub timeline_semaphore: bool,
    pub host_query_reset: bool,
    pub integer_dot: bool,
    pub synchronization2: bool,
    pub maintenance3: bool,
    pub float_controls: bool,
}

impl ChainSupport {
    pub(crate) fn from_device(api_version: u32, has_ext: &dyn Fn(&std::ffi::CStr) -> bool) -> Self {
        Self {
            subgroup_props: api_version >= vk::API_VERSION_1_1,
            subgroup_size_control: feature_exposed(
                api_version,
                vk::API_VERSION_1_3,
                has_ext(c"VK_EXT_subgroup_size_control"),
            ),
            coopmat: has_ext(c"VK_KHR_cooperative_matrix"),
            storage_16bit: feature_exposed(
                api_version,
                vk::API_VERSION_1_1,
                has_ext(c"VK_KHR_16bit_storage"),
            ),
            storage_8bit: feature_exposed(
                api_version,
                vk::API_VERSION_1_2,
                has_ext(c"VK_KHR_8bit_storage"),
            ),
            shader_f16_int8: feature_exposed(
                api_version,
                vk::API_VERSION_1_2,
                has_ext(c"VK_KHR_shader_float16_int8"),
            ),
            memory_model: feature_exposed(
                api_version,
                vk::API_VERSION_1_2,
                has_ext(c"VK_KHR_vulkan_memory_model"),
            ),
            bda: feature_exposed(
                api_version,
                vk::API_VERSION_1_2,
                has_ext(c"VK_KHR_buffer_device_address"),
            ),
            timeline_semaphore: feature_exposed(
                api_version,
                vk::API_VERSION_1_2,
                has_ext(c"VK_KHR_timeline_semaphore"),
            ),
            host_query_reset: feature_exposed(
                api_version,
                vk::API_VERSION_1_2,
                has_ext(c"VK_EXT_host_query_reset"),
            ),
            integer_dot: integer_dot_exposed(
                api_version,
                has_ext(c"VK_KHR_shader_integer_dot_product"),
            ),
            // Core only: the barrier is recorded through the Vulkan 1.3 entry point, so the
            // extension on an older device does not count.
            synchronization2: api_version >= vk::API_VERSION_1_3,
            maintenance3: feature_exposed(
                api_version,
                vk::API_VERSION_1_1,
                has_ext(c"VK_KHR_maintenance3"),
            ),
            float_controls: feature_exposed(
                api_version,
                vk::API_VERSION_1_2,
                has_ext(c"VK_KHR_shader_float_controls"),
            ),
        }
    }
}

// ── packed int8 dot product ──────────────────────────────────────────────────────────────────────

/// Whether the driver exposes integer dot product at all: core from Vulkan 1.3, otherwise only
/// where `VK_KHR_shader_integer_dot_product` is listed. One rule for the property query, the
/// feature query, device creation and [`i8_dot_available`], so they cannot disagree.
pub fn integer_dot_exposed(api_version: u32, has_ext: bool) -> bool {
    feature_exposed(api_version, vk::API_VERSION_1_3, has_ext)
}

/// Whether the device has hardware-accelerated 4x8-bit packed signed integer dot product (dp4a).
///
/// Drivers may expose integer dot product and set `shaderIntegerDotProduct` while emulating it in
/// software (leaving `integerDotProduct4x8BitPackedSignedAccelerated` false, e.g. AMD
/// GCN/Polaris). Emulated dp4a is slower than native float, so `Capabilities::i8_dot` requires
/// all three: the dot is exposed ([`integer_dot_exposed`]), the feature bit, and the
/// hardware-acceleration property.
pub fn i8_dot_available(
    api_version: u32,
    has_ext: bool,
    feat_enabled: bool,
    signed_4x8_accelerated: bool,
) -> bool {
    integer_dot_exposed(api_version, has_ext) && feat_enabled && signed_4x8_accelerated
}

// ── post-resolve tuning settles ──────────────────────────────────────────────────────────────────

/// Settle one resolved boolean tuning flag against whether the device supports the path:
/// `Ok(false)` when not asked for, `Ok(true)` when asked for and supported; otherwise switches
/// `flag` off and returns `Err(reason)` for the tuning report's note (and any startup log).
fn settle_flag(
    flag: &mut bool,
    supported: bool,
    reason: &'static str,
) -> Result<bool, &'static str> {
    if !*flag {
        return Ok(false);
    }
    if supported {
        return Ok(true);
    }
    *flag = false;
    Err(reason)
}

/// Settle a resolved parameter whose `_cm8` builds pin a subgroup of `lanes` (8 or 16) against the
/// f16 tile the device was given ([`select_f16_coopmat_shape`]): `Ok(true)` when it engaged (the
/// tile is [`COOPMAT_TILE_8`] and the device can pin `lanes`), `Ok(false)` when it was not asked
/// for. The tile alone is not enough: another parameter may have picked it. Asked for and not
/// engaged, the parameter is switched off and `Err` says why, for the tuning report's note and the
/// startup log.
pub fn settle_cm8(
    param: &mut bool,
    f16_tile: Option<(u32, u32, u32)>,
    lanes: u32,
    pinned: bool,
) -> Result<bool, &'static str> {
    // The tile is there and the pin is not where another parameter, of the other width, picked it.
    let reason = match (f16_tile, lanes) {
        (Some(COOPMAT_TILE_16), _) => {
            "off: the device provides the default 16x16x16 f16 coopmat tile"
        }
        (Some(COOPMAT_TILE_8), 8) => {
            "off: the device cannot pin the subgroup of 8 its kernels need"
        }
        (Some(COOPMAT_TILE_8), _) => {
            "off: the device cannot pin the subgroup of 16 its kernels need"
        }
        (_, 8) => {
            "off: the device has no usable 8x8x16 f16 coopmat tile (none trusted, no pinnable \
             subgroup of 8, or coopmat masked off)"
        }
        _ => {
            "off: the device has no usable 8x8x16 f16 coopmat tile (none trusted, no pinnable \
             subgroup of 16, or coopmat masked off)"
        }
    };
    settle_flag(param, f16_tile == Some(COOPMAT_TILE_8) && pinned, reason)
}

/// Settle the resolved `attn_flash.sg_rows` against the device's compute-stage subgroup
/// operations (`sg_ops`). `attn_flash_sg` passes each row's correction by shuffle and votes on the
/// rescale skip, operations [`subgroup_mode`] does not require: without them
/// ([`flash_sg_supported`]), an enabled flag is switched off and `Err` carries the tuning-report
/// note.
pub fn settle_flash_sg_rows(
    flash_sg_rows: &mut bool,
    sg_ops: vk::SubgroupFeatureFlags,
) -> Result<bool, &'static str> {
    settle_flag(
        flash_sg_rows,
        flash_sg_supported(sg_ops),
        "off: the device lacks subgroup shuffle or vote in compute shaders",
    )
}

/// Settle the resolved `attn_flash.coopmat2` against the `VK_NV_cooperative_matrix2` gate and the
/// device's selected f16 cooperative-matrix tile. Requires `has_coopmat2` and the 16x16x16 f16
/// tile ([`COOPMAT_TILE_16`]); otherwise an enabled flag is switched off and `Err` carries the
/// tuning-report note.
pub fn settle_flash_coopmat2(
    flash_coopmat2: &mut bool,
    has_coopmat2: bool,
    f16_tile: Option<(u32, u32, u32)>,
) -> Result<bool, &'static str> {
    settle_flag(
        flash_coopmat2,
        has_coopmat2 && f16_tile == Some(COOPMAT_TILE_16),
        "off: the device lacks VK_NV_cooperative_matrix2 or the 16x16x16 f16 coopmat tier",
    )
}

/// Settle the resolved `gemm_f8cm.coopmat2` against the `VK_NV_cooperative_matrix2` gate and the
/// device's selected fp8 cooperative-matrix tile. Requires `has_coopmat2` and the 16x16x16 fp8
/// tile ([`COOPMAT_TILE_16`]); otherwise an enabled flag is switched off and `Err` carries the
/// tuning-report note.
pub fn settle_gemm_f8cm_coopmat2(
    gemm_f8cm_coopmat2: &mut bool,
    has_coopmat2: bool,
    f8_tile: Option<(u32, u32, u32)>,
) -> Result<bool, &'static str> {
    settle_flag(
        gemm_f8cm_coopmat2,
        has_coopmat2 && f8_tile == Some(COOPMAT_TILE_16),
        "off: the device lacks VK_NV_cooperative_matrix2 or the 16x16x16 fp8 coopmat tier",
    )
}

#[cfg(test)]
#[path = "caps_tests.rs"]
mod tests;
