//! The `VK_NV_cooperative_matrix2` gate.

use super::*;

// ── VK_NV_cooperative_matrix2 gate ───────────────────────────────────────────────────────────────

/// One row of `vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV` — a
/// (component types, granularity, workgroup size) combination the device can build a
/// flexible-dimension cooperative matrix for. Field-for-field
/// `VkCooperativeMatrixFlexibleDimensionsPropertiesNV` minus its `sType`/`pNext`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlexibleDimension {
    pub m_granularity: u32,
    pub n_granularity: u32,
    pub k_granularity: u32,
    pub a_type: vk::ComponentTypeKHR,
    pub b_type: vk::ComponentTypeKHR,
    pub c_type: vk::ComponentTypeKHR,
    pub result_type: vk::ComponentTypeKHR,
    pub saturating_accumulation: bool,
    pub scope: vk::ScopeKHR,
    pub workgroup_invocations: u32,
}

/// Everything `VK_NV_cooperative_matrix2` reports about a device, as probed. Every field is a
/// direct copy of a query result; the policy is [`check_coopmat2_support`] alone.
///
/// The `*_reported` flag matters even more here than [`DeviceProbe::driver_id_reported`], as a
/// coopmat2 kernel that runs on a device which merely LOOKS capable produces wrong numbers rather
/// than an error. A query that could not be made leaves its flag false, and the gate refuses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Coopmat2Probe {
    /// `VK_NV_cooperative_matrix2` in the device's extension list.
    pub has_ext: bool,
    /// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`, in declaration order. All false when the
    /// features struct could not be chained (i.e. when `has_ext` is false).
    pub workgroup_scope: bool,
    pub flexible_dimensions: bool,
    pub reductions: bool,
    pub conversions: bool,
    pub per_element_operations: bool,
    pub tensor_addressing: bool,
    pub block_loads: bool,
    /// `VkPhysicalDeviceVulkan12Features::bufferDeviceAddress` — not part of the extension, but
    /// upstream's gate requires it because its coopmat2 shaders address tensors by pointer.
    pub buffer_device_address: bool,
    /// `VkPhysicalDeviceCooperativeMatrix2PropertiesNV::cooperativeMatrixFlexibleDimensionsMaxDimension`.
    pub flexible_dimensions_max_dimension: u32,
    /// Whether `vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV` was actually
    /// resolved and called. False means the shape list below is UNKNOWN, not empty — and the gate
    /// treats the two the same way (refuse) rather than reading silence as agreement.
    pub flexible_dimensions_reported: bool,
    pub flexible_dimensions_list: Vec<FlexibleDimension>,
}

/// Required workgroup sizes and the largest granularity acceptable at each, from upstream's gate.
/// A granularity is a *minimum step*, so a device qualifies when its value is at or below the
/// number here — the tile upstream's shaders want is `32x16x16` at 128 invocations and `32x32x16`
/// at 256.
const COOPMAT2_REQUIRED_TILES: [(u32, u32, u32, u32); 2] = [
    // (workgroupInvocations, max MGranularity, max NGranularity, max KGranularity)
    (128, 32, 16, 16),
    (256, 32, 32, 16),
];

/// The smallest `cooperativeMatrixFlexibleDimensionsMaxDimension` upstream will accept.
pub(super) const COOPMAT2_MIN_MAX_DIMENSION: u32 = 512;

/// Whether this device may run a `VK_NV_cooperative_matrix2` path.
///
/// A transcription of llama.cpp's coopmat2 gate (`ggml-vulkan.cpp:6675-6776`, read at pin 030ebb5),
/// which is deliberately much more than the extension string: the extension can be present while the
/// features that make it usable are off (RADV exposes it only behind the `radv_cooperative_matrix2_nv`
/// driconf flag, and lavapipe exposes it with a different feature set again). Upstream requires all
/// seven feature bits, `bufferDeviceAddress`, then fp16 A/B with BOTH an fp16 and an fp32 accumulator
/// at BOTH the 128- and 256-invocation workgroup sizes, and `maxDimension >= 512`.
///
/// **Fails closed.** Every path that cannot establish a positive answer returns `Err`: no extension,
/// a clear feature bit, a flexible-dimensions list that could not be queried, a missing tile shape,
/// a `maxDimension` the device did not report (0 < 512). "Unknown" is never "supported".
///
/// infr does NOT copy upstream's optional bf16 probe: that only sets a separate
/// `coopmat2_bf16_support` flag feeding bf16 coopmat2 shaders, and infr has no bf16 coopmat2
/// shader yet (its coopmat2 shaders are the opt-in `gemm_f8cm.coopmat2` per-element epilogue and the
/// fp16 `attn_flash.coopmat2` flash partial).
///
/// **NEVER EXERCISED ON QUALIFYING HARDWARE.** This machine has an RX 7900 XTX (RADV, which does not
/// advertise the extension) and a lavapipe software device (which does). What has actually been run
/// here is the refusal path, on lavapipe; no device on this box has ever reached `Ok`, so the
/// accept side is checked by the unit tests of `caps` and by nothing else. lavapipe is no longer
/// listed (CPU devices take no `VulkanN` index), so the refusal path is not exercised any more.
pub(crate) fn check_coopmat2_support(p: &Coopmat2Probe) -> Result<(), String> {
    if !p.has_ext {
        return Err("VK_NV_cooperative_matrix2 is not in this device's extension list".into());
    }
    for (present, name) in [
        (p.workgroup_scope, "cooperativeMatrixWorkgroupScope"),
        (p.flexible_dimensions, "cooperativeMatrixFlexibleDimensions"),
        (p.reductions, "cooperativeMatrixReductions"),
        (p.conversions, "cooperativeMatrixConversions"),
        (
            p.per_element_operations,
            "cooperativeMatrixPerElementOperations",
        ),
        (p.tensor_addressing, "cooperativeMatrixTensorAddressing"),
        (p.block_loads, "cooperativeMatrixBlockLoads"),
        (p.buffer_device_address, "bufferDeviceAddress"),
    ] {
        if !present {
            return Err(format!(
                "VK_NV_cooperative_matrix2 is advertised but the {name} feature is not enabled — \
                 every one of the seven coopmat2 features plus bufferDeviceAddress is required"
            ));
        }
    }
    if !p.flexible_dimensions_reported {
        return Err(
            "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV could not be \
             called, so this device's flexible-dimension shapes are unknown — refusing rather than \
             assuming"
                .into(),
        );
    }
    for (invocations, max_m, max_n, max_k) in COOPMAT2_REQUIRED_TILES {
        for (acc, name) in [
            (vk::ComponentTypeKHR::FLOAT16, "fp16"),
            (vk::ComponentTypeKHR::FLOAT32, "fp32"),
        ] {
            let found = p.flexible_dimensions_list.iter().any(|d| {
                !d.saturating_accumulation
                    && d.scope == vk::ScopeKHR::WORKGROUP
                    && d.a_type == vk::ComponentTypeKHR::FLOAT16
                    && d.b_type == vk::ComponentTypeKHR::FLOAT16
                    && d.c_type == acc
                    && d.result_type == acc
                    && d.workgroup_invocations == invocations
                    && d.m_granularity <= max_m
                    && d.n_granularity <= max_n
                    && d.k_granularity <= max_k
            });
            if !found {
                return Err(format!(
                    "this device enumerates no fp16xfp16 -> {name} workgroup-scope flexible \
                     dimension at {invocations} invocations with granularity \
                     <= {max_m}x{max_n}x{max_k}"
                ));
            }
        }
    }
    if p.flexible_dimensions_max_dimension < COOPMAT2_MIN_MAX_DIMENSION {
        return Err(format!(
            "cooperativeMatrixFlexibleDimensionsMaxDimension is {}, below the \
             {COOPMAT2_MIN_MAX_DIMENSION} a coopmat2 path needs",
            p.flexible_dimensions_max_dimension
        ));
    }
    Ok(())
}
