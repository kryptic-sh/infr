//! Feature structs for Vulkan extensions that ash 0.38 (headers 1.3.281) predates.
//!
//! Several extensions this backend probes — `VK_KHR_shader_bfloat16`, `VK_EXT_shader_float8`,
//! `VK_EXT_shader_ocp_microscaling_types`, `VK_NV_cooperative_matrix2`,
//! `VK_NV_cooperative_vector`, and `VK_KHR_shader_subgroup_rotate` (core in Vulkan 1.4) — shipped
//! after ash's pinned headers, so ash has no type, no `StructureType` constant, and no
//! `ExtendsPhysicalDeviceFeatures2` / `ExtendsDeviceCreateInfo` impl for them.
//!
//! This module supplies the missing halves: the structs are transcribed from the Vulkan headers
//! (`vulkan_core.h`), whose layout and `sType` values are fixed ABI, and the chaining is done by
//! hand against the same `pNext` protocol ash's `push_next` implements.
//!
//! The raw-chaining mechanism is exercised against a real driver by
//! [`tests::raw_chaining_matches_ash`], which hand-rolls a struct ash DOES have
//! (`VkPhysicalDeviceShaderFloat16Int8Features`) and asserts the bits come back identical to ash's
//! typed query. Struct layouts (`sType`, size, and field offsets) and `enable()` helpers are
//! checked by the non-GPU unit tests below.

use std::ffi::c_void;
use std::ptr;

use ash::vk;

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR` (vulkan_core.h).
pub const ST_SHADER_BFLOAT16_FEATURES_KHR: i32 = 1_000_141_000;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR` / core 1.4
/// (vulkan_core.h).
pub const ST_SHADER_SUBGROUP_ROTATE_FEATURES_KHR: i32 = 1_000_416_000;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV` (vulkan_core.h).
pub const ST_COOPERATIVE_VECTOR_FEATURES_NV: i32 = 1_000_491_000;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT` (vulkan_core.h).
pub const ST_SHADER_FLOAT8_FEATURES_EXT: i32 = 1_000_567_000;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV` (vulkan_core.h).
pub const ST_COOPMAT2_FEATURES_NV: i32 = 1_000_593_000;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OCP_MICROSCALING_TYPES_FEATURES_EXT` (vulkan_core.h).
pub const ST_SHADER_OCP_MICROSCALING_FEATURES_EXT: i32 = 1_000_672_000;

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShaderBfloat16Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub shader_bfloat16_type: vk::Bool32,
    pub shader_bfloat16_dot_product: vk::Bool32,
    pub shader_bfloat16_cooperative_matrix: vk::Bool32,
}

/// `VkPhysicalDeviceShaderFloat8FeaturesEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShaderFloat8Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub shader_float8: vk::Bool32,
    pub shader_float8_cooperative_matrix: vk::Bool32,
}

/// `VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShaderOcpMicroscalingFeatures {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub shader_float4: vk::Bool32,
    pub shader_float6: vk::Bool32,
    pub shader_float8_unsigned_e8m0: vk::Bool32,
    pub shader_mx_int8: vk::Bool32,
}

/// `VkPhysicalDeviceCooperativeVectorFeaturesNV`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CooperativeVectorFeaturesNv {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub cooperative_vector: vk::Bool32,
    pub cooperative_vector_training: vk::Bool32,
}

/// `VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR` (core in Vulkan 1.4).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShaderSubgroupRotateFeatures {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub shader_subgroup_rotate: vk::Bool32,
    pub shader_subgroup_rotate_clustered: vk::Bool32,
}

/// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Coopmat2FeaturesNv {
    s_type: vk::StructureType,
    pub(crate) p_next: *mut c_void,
    pub workgroup_scope: vk::Bool32,
    pub flexible_dimensions: vk::Bool32,
    pub reductions: vk::Bool32,
    pub conversions: vk::Bool32,
    pub per_element_operations: vk::Bool32,
    pub tensor_addressing: vk::Bool32,
    pub block_loads: vk::Bool32,
}

impl Default for ShaderBfloat16Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_SHADER_BFLOAT16_FEATURES_KHR),
            p_next: ptr::null_mut(),
            shader_bfloat16_type: 0,
            shader_bfloat16_dot_product: 0,
            shader_bfloat16_cooperative_matrix: 0,
        }
    }
}

impl Default for ShaderFloat8Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_SHADER_FLOAT8_FEATURES_EXT),
            p_next: ptr::null_mut(),
            shader_float8: 0,
            shader_float8_cooperative_matrix: 0,
        }
    }
}

impl Default for ShaderOcpMicroscalingFeatures {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_SHADER_OCP_MICROSCALING_FEATURES_EXT),
            p_next: ptr::null_mut(),
            shader_float4: 0,
            shader_float6: 0,
            shader_float8_unsigned_e8m0: 0,
            shader_mx_int8: 0,
        }
    }
}

impl Default for CooperativeVectorFeaturesNv {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_COOPERATIVE_VECTOR_FEATURES_NV),
            p_next: ptr::null_mut(),
            cooperative_vector: 0,
            cooperative_vector_training: 0,
        }
    }
}

impl Default for ShaderSubgroupRotateFeatures {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_SHADER_SUBGROUP_ROTATE_FEATURES_KHR),
            p_next: ptr::null_mut(),
            shader_subgroup_rotate: 0,
            shader_subgroup_rotate_clustered: 0,
        }
    }
}

impl Default for Coopmat2FeaturesNv {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(ST_COOPMAT2_FEATURES_NV),
            p_next: ptr::null_mut(),
            workgroup_scope: 0,
            flexible_dimensions: 0,
            reductions: 0,
            conversions: 0,
            per_element_operations: 0,
            tensor_addressing: 0,
            block_loads: 0,
        }
    }
}

/// What the device reports for the post-ash extensions queried in one `get_physical_device_features2`
/// call. Every field is false when the matching extension is absent — the query is not even issued
/// then (chaining a struct the driver does not know is undefined behaviour).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostAshFeatures {
    /// `shaderBFloat16Type` — bf16 as a scalar/vector shader type.
    pub bf16_type: bool,
    /// `shaderBFloat16DotProduct` — hardware bf16 dot-product instruction support.
    pub bf16_dot: bool,
    /// `shaderBFloat16CooperativeMatrix` — bf16 as a cooperative-matrix COMPONENT type, which is
    /// what `native_gemm_warp.comp`'s `-DBF16CM` build declares (`GL_EXT_bfloat16`, operand type
    /// `bfloat16_t`). Enumerating a bf16 coopmat CONFIG is a separate, weaker statement.
    pub bf16_coopmat: bool,
    /// `shaderFloat8` — E4M3/E5M2 as a shader type (`GL_EXT_float_e4m3`'s `floate4m3_t`).
    pub f8: bool,
    /// `shaderFloat8CooperativeMatrix` — fp8 as a cooperative-matrix component type.
    pub f8_coopmat: bool,
    /// `shaderFloat4` (`VK_EXT_shader_ocp_microscaling_types`) — OCP FP4 (`E2M1`) shader type.
    pub f4: bool,
    /// `cooperativeVector` (`VK_NV_cooperative_vector`) — hardware cooperative-vector GEMV support.
    pub coopvec: bool,
    /// `shaderSubgroupRotate` (`VK_KHR_shader_subgroup_rotate`, core in Vulkan 1.4).
    pub subgroup_rotate: bool,
}

/// Query the post-ash feature structs, skipping any whose extension the device does not advertise.
///
/// # Safety
/// `physical_device` must belong to `instance` and report Vulkan 1.1 or later, for
/// `vkGetPhysicalDeviceFeatures2`. The `want_*` flags MUST be the result of an
/// extension-presence check: chaining a struct an implementation does not recognise is undefined
/// behaviour, not a graceful no-op.
pub unsafe fn query_post_ash_features(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    want_bf16: bool,
    want_f8: bool,
    want_ocp_microscaling: bool,
    want_coopvec: bool,
    want_subgroup_rotate: bool,
) -> PostAshFeatures {
    if !(want_bf16 || want_f8 || want_ocp_microscaling || want_coopvec || want_subgroup_rotate) {
        return PostAshFeatures::default();
    }
    let mut bf16 = ShaderBfloat16Features::default();
    let mut f8 = ShaderFloat8Features::default();
    let mut ocp = ShaderOcpMicroscalingFeatures::default();
    let mut coopvec = CooperativeVectorFeaturesNv::default();
    let mut sgrot = ShaderSubgroupRotateFeatures::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    // Hand-built pNext chain, newest first — the same prepend order ash's `push_next` uses.
    let mut head: *mut c_void = ptr::null_mut();
    if want_bf16 {
        bf16.p_next = head;
        head = std::ptr::from_mut(&mut bf16).cast();
    }
    if want_f8 {
        f8.p_next = head;
        head = std::ptr::from_mut(&mut f8).cast();
    }
    if want_ocp_microscaling {
        ocp.p_next = head;
        head = std::ptr::from_mut(&mut ocp).cast();
    }
    if want_coopvec {
        coopvec.p_next = head;
        head = std::ptr::from_mut(&mut coopvec).cast();
    }
    if want_subgroup_rotate {
        sgrot.p_next = head;
        head = std::ptr::from_mut(&mut sgrot).cast();
    }
    features2.p_next = head;
    // SAFETY: `physical_device` belongs to `instance` (Vulkan 1.1+) and every chained struct's
    // extension was checked as advertised by the caller (`# Safety` above).
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
    PostAshFeatures {
        bf16_type: want_bf16 && bf16.shader_bfloat16_type != 0,
        bf16_dot: want_bf16 && bf16.shader_bfloat16_dot_product != 0,
        bf16_coopmat: want_bf16 && bf16.shader_bfloat16_cooperative_matrix != 0,
        f8: want_f8 && f8.shader_float8 != 0,
        f8_coopmat: want_f8 && f8.shader_float8_cooperative_matrix != 0,
        f4: want_ocp_microscaling && ocp.shader_float4 != 0,
        coopvec: want_coopvec && coopvec.cooperative_vector != 0,
        subgroup_rotate: want_subgroup_rotate && sgrot.shader_subgroup_rotate != 0,
    }
}

impl ShaderBfloat16Features {
    /// The struct to CHAIN INTO `VkDeviceCreateInfo` to enable exactly the bits `f` reported (a
    /// device create that asks for a feature the device reports false FAILS, so this never asks for
    /// more than was found).
    pub(crate) fn enable(f: &PostAshFeatures) -> Self {
        Self {
            shader_bfloat16_type: f.bf16_type as vk::Bool32,
            shader_bfloat16_dot_product: f.bf16_dot as vk::Bool32,
            shader_bfloat16_cooperative_matrix: f.bf16_coopmat as vk::Bool32,
            ..Self::default()
        }
    }
}

impl ShaderFloat8Features {
    /// See [`ShaderBfloat16Features::enable`].
    pub(crate) fn enable(f: &PostAshFeatures) -> Self {
        Self {
            shader_float8: f.f8 as vk::Bool32,
            shader_float8_cooperative_matrix: f.f8_coopmat as vk::Bool32,
            ..Self::default()
        }
    }
}

impl ShaderOcpMicroscalingFeatures {
    /// Enable only `shaderFloat4` when reported; never requests `shaderFloat6`,
    /// `shaderFloat8UnsignedE8M0`, or `shaderMXInt8`.
    pub(crate) fn enable(f: &PostAshFeatures) -> Self {
        Self {
            shader_float4: f.f4 as vk::Bool32,
            shader_float6: 0,
            shader_float8_unsigned_e8m0: 0,
            shader_mx_int8: 0,
            ..Self::default()
        }
    }
}

impl CooperativeVectorFeaturesNv {
    /// Enable only `cooperativeVector` (inference) when reported; never requests
    /// `cooperativeVectorTraining`.
    pub(crate) fn enable(f: &PostAshFeatures) -> Self {
        Self {
            cooperative_vector: f.coopvec as vk::Bool32,
            cooperative_vector_training: 0,
            ..Self::default()
        }
    }
}

impl ShaderSubgroupRotateFeatures {
    /// Enable `shaderSubgroupRotate` when reported; does not request
    /// `shaderSubgroupRotateClustered`.
    pub(crate) fn enable(f: &PostAshFeatures) -> Self {
        Self {
            shader_subgroup_rotate: f.subgroup_rotate as vk::Bool32,
            shader_subgroup_rotate_clustered: 0,
            ..Self::default()
        }
    }
}

impl Coopmat2FeaturesNv {
    /// Enable all seven `VK_NV_cooperative_matrix2` feature bits. Only chain into
    /// `VkDeviceCreateInfo` after `caps::check_coopmat2_support` has verified all seven are
    /// supported by the physical device.
    pub(crate) fn enable_all() -> Self {
        Self {
            workgroup_scope: vk::TRUE,
            flexible_dimensions: vk::TRUE,
            reductions: vk::TRUE,
            conversions: vk::TRUE,
            per_element_operations: vk::TRUE,
            tensor_addressing: vk::TRUE,
            block_loads: vk::TRUE,
            ..Self::default()
        }
    }
}

/// A `#[repr(C)]` Vulkan feature struct this module defines: it owns an `sType` set at construction
/// and a `pNext` slot the chaining helper writes. Implemented by naming the FIELD (no offset
/// arithmetic), so the chain cannot go wrong if a struct's layout ever changes.
pub trait RawFeatureStruct: Sized {
    fn p_next_slot(&mut self) -> &mut *mut c_void;
}

impl RawFeatureStruct for ShaderBfloat16Features {
    fn p_next_slot(&mut self) -> &mut *mut c_void {
        &mut self.p_next
    }
}

impl RawFeatureStruct for ShaderFloat8Features {
    fn p_next_slot(&mut self) -> &mut *mut c_void {
        &mut self.p_next
    }
}

impl RawFeatureStruct for ShaderOcpMicroscalingFeatures {
    fn p_next_slot(&mut self) -> &mut *mut c_void {
        &mut self.p_next
    }
}

impl RawFeatureStruct for CooperativeVectorFeaturesNv {
    fn p_next_slot(&mut self) -> &mut *mut c_void {
        &mut self.p_next
    }
}

impl RawFeatureStruct for ShaderSubgroupRotateFeatures {
    fn p_next_slot(&mut self) -> &mut *mut c_void {
        &mut self.p_next
    }
}

impl RawFeatureStruct for Coopmat2FeaturesNv {
    fn p_next_slot(&mut self) -> &mut *mut c_void {
        &mut self.p_next
    }
}

/// Prepend a raw feature struct to `ci`'s `pNext` chain — the hand-rolled `push_next` for structs
/// ash has no `ExtendsDeviceCreateInfo` impl for. Every struct ash already pushed stays reachable
/// behind this one.
///
/// # Safety
/// `raw` must outlive the `vkCreateDevice` call that reads `ci`, and the extension defining it must
/// be in `ci`'s enabled-extension list.
pub unsafe fn chain_into_device_ci<T: RawFeatureStruct>(
    ci: &mut vk::DeviceCreateInfo<'_>,
    raw: &mut T,
) {
    *raw.p_next_slot() = ci.p_next as *mut c_void;
    ci.p_next = std::ptr::from_mut(raw).cast::<c_void>().cast_const();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn post_ash_struct_layouts_match_vulkan_abi() {
        let ptr_align = size_of::<*mut c_void>();
        let bool_base = 2 * ptr_align;
        let round_up = |n: usize| n.div_ceil(ptr_align) * ptr_align;

        // ShaderBfloat16Features (VkPhysicalDeviceShaderBfloat16FeaturesKHR)
        let bf16 = ShaderBfloat16Features::default();
        assert_eq!(bf16.s_type.as_raw(), 1_000_141_000);
        assert!(bf16.p_next.is_null());
        assert_eq!(offset_of!(ShaderBfloat16Features, s_type), 0);
        assert_eq!(offset_of!(ShaderBfloat16Features, p_next), ptr_align);
        assert_eq!(
            offset_of!(ShaderBfloat16Features, shader_bfloat16_type),
            bool_base
        );
        assert_eq!(
            offset_of!(ShaderBfloat16Features, shader_bfloat16_dot_product),
            bool_base + 4
        );
        assert_eq!(
            offset_of!(ShaderBfloat16Features, shader_bfloat16_cooperative_matrix),
            bool_base + 8
        );
        assert_eq!(
            size_of::<ShaderBfloat16Features>(),
            round_up(bool_base + 12)
        );

        // ShaderFloat8Features (VkPhysicalDeviceShaderFloat8FeaturesEXT)
        let f8 = ShaderFloat8Features::default();
        assert_eq!(f8.s_type.as_raw(), 1_000_567_000);
        assert!(f8.p_next.is_null());
        assert_eq!(offset_of!(ShaderFloat8Features, s_type), 0);
        assert_eq!(offset_of!(ShaderFloat8Features, p_next), ptr_align);
        assert_eq!(offset_of!(ShaderFloat8Features, shader_float8), bool_base);
        assert_eq!(
            offset_of!(ShaderFloat8Features, shader_float8_cooperative_matrix),
            bool_base + 4
        );
        assert_eq!(size_of::<ShaderFloat8Features>(), round_up(bool_base + 8));

        // CooperativeVectorFeaturesNv (VkPhysicalDeviceCooperativeVectorFeaturesNV)
        let cv = CooperativeVectorFeaturesNv::default();
        assert_eq!(cv.s_type.as_raw(), 1_000_491_000);
        assert!(cv.p_next.is_null());
        assert_eq!(offset_of!(CooperativeVectorFeaturesNv, s_type), 0);
        assert_eq!(offset_of!(CooperativeVectorFeaturesNv, p_next), ptr_align);
        assert_eq!(
            offset_of!(CooperativeVectorFeaturesNv, cooperative_vector),
            bool_base
        );
        assert_eq!(
            offset_of!(CooperativeVectorFeaturesNv, cooperative_vector_training),
            bool_base + 4
        );
        assert_eq!(
            size_of::<CooperativeVectorFeaturesNv>(),
            round_up(bool_base + 8)
        );

        // ShaderSubgroupRotateFeatures (VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR)
        let sr = ShaderSubgroupRotateFeatures::default();
        assert_eq!(sr.s_type.as_raw(), 1_000_416_000);
        assert!(sr.p_next.is_null());
        assert_eq!(offset_of!(ShaderSubgroupRotateFeatures, s_type), 0);
        assert_eq!(offset_of!(ShaderSubgroupRotateFeatures, p_next), ptr_align);
        assert_eq!(
            offset_of!(ShaderSubgroupRotateFeatures, shader_subgroup_rotate),
            bool_base
        );
        assert_eq!(
            offset_of!(
                ShaderSubgroupRotateFeatures,
                shader_subgroup_rotate_clustered
            ),
            bool_base + 4
        );
        assert_eq!(
            size_of::<ShaderSubgroupRotateFeatures>(),
            round_up(bool_base + 8)
        );

        // Coopmat2FeaturesNv (VkPhysicalDeviceCooperativeMatrix2FeaturesNV)
        let cm2 = Coopmat2FeaturesNv::default();
        assert_eq!(cm2.s_type.as_raw(), 1_000_593_000);
        assert!(cm2.p_next.is_null());
        assert_eq!(offset_of!(Coopmat2FeaturesNv, s_type), 0);
        assert_eq!(offset_of!(Coopmat2FeaturesNv, p_next), ptr_align);
        assert_eq!(offset_of!(Coopmat2FeaturesNv, workgroup_scope), bool_base);
        assert_eq!(
            offset_of!(Coopmat2FeaturesNv, flexible_dimensions),
            bool_base + 4
        );
        assert_eq!(offset_of!(Coopmat2FeaturesNv, reductions), bool_base + 8);
        assert_eq!(offset_of!(Coopmat2FeaturesNv, conversions), bool_base + 12);
        assert_eq!(
            offset_of!(Coopmat2FeaturesNv, per_element_operations),
            bool_base + 16
        );
        assert_eq!(
            offset_of!(Coopmat2FeaturesNv, tensor_addressing),
            bool_base + 20
        );
        assert_eq!(offset_of!(Coopmat2FeaturesNv, block_loads), bool_base + 24);
        assert_eq!(size_of::<Coopmat2FeaturesNv>(), round_up(bool_base + 28));

        // ShaderOcpMicroscalingFeatures (VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT)
        let ocp = ShaderOcpMicroscalingFeatures::default();
        assert_eq!(ocp.s_type.as_raw(), 1_000_672_000);
        assert!(ocp.p_next.is_null());
        assert_eq!(offset_of!(ShaderOcpMicroscalingFeatures, s_type), 0);
        assert_eq!(offset_of!(ShaderOcpMicroscalingFeatures, p_next), ptr_align);
        assert_eq!(
            offset_of!(ShaderOcpMicroscalingFeatures, shader_float4),
            bool_base
        );
        assert_eq!(
            offset_of!(ShaderOcpMicroscalingFeatures, shader_float6),
            bool_base + 4
        );
        assert_eq!(
            offset_of!(ShaderOcpMicroscalingFeatures, shader_float8_unsigned_e8m0),
            bool_base + 8
        );
        assert_eq!(
            offset_of!(ShaderOcpMicroscalingFeatures, shader_mx_int8),
            bool_base + 12
        );
        assert_eq!(
            size_of::<ShaderOcpMicroscalingFeatures>(),
            round_up(bool_base + 16)
        );
    }

    #[test]
    fn post_ash_enable_helpers_set_only_reported_bits() {
        let dot_only = PostAshFeatures {
            bf16_dot: true,
            ..Default::default()
        };
        let bf16_dot_en = ShaderBfloat16Features::enable(&dot_only);
        assert_eq!(bf16_dot_en.s_type.as_raw(), ST_SHADER_BFLOAT16_FEATURES_KHR);
        assert_eq!(bf16_dot_en.shader_bfloat16_type, 0);
        assert_eq!(bf16_dot_en.shader_bfloat16_dot_product, vk::TRUE);
        assert_eq!(bf16_dot_en.shader_bfloat16_cooperative_matrix, 0);

        let all = PostAshFeatures {
            bf16_type: true,
            bf16_dot: true,
            bf16_coopmat: true,
            f8: true,
            f8_coopmat: true,
            f4: true,
            coopvec: true,
            subgroup_rotate: true,
        };
        let bf16_all = ShaderBfloat16Features::enable(&all);
        assert_eq!(bf16_all.shader_bfloat16_type, vk::TRUE);
        assert_eq!(bf16_all.shader_bfloat16_dot_product, vk::TRUE);
        assert_eq!(bf16_all.shader_bfloat16_cooperative_matrix, vk::TRUE);

        let f8_scalar = ShaderFloat8Features::enable(&PostAshFeatures {
            f8: true,
            ..Default::default()
        });
        assert_eq!(f8_scalar.shader_float8, vk::TRUE);
        assert_eq!(f8_scalar.shader_float8_cooperative_matrix, 0);

        let ocp_on = ShaderOcpMicroscalingFeatures::enable(&all);
        assert_eq!(
            ocp_on.s_type.as_raw(),
            ST_SHADER_OCP_MICROSCALING_FEATURES_EXT
        );
        assert_eq!(ocp_on.shader_float4, vk::TRUE);
        assert_eq!(ocp_on.shader_float6, 0);
        assert_eq!(ocp_on.shader_float8_unsigned_e8m0, 0);
        assert_eq!(ocp_on.shader_mx_int8, 0);

        let ocp_off = ShaderOcpMicroscalingFeatures::enable(&PostAshFeatures::default());
        assert_eq!(ocp_off.shader_float4, 0);
        assert_eq!(ocp_off.shader_float6, 0);
        assert_eq!(ocp_off.shader_float8_unsigned_e8m0, 0);
        assert_eq!(ocp_off.shader_mx_int8, 0);

        let cv_on = CooperativeVectorFeaturesNv::enable(&all);
        assert_eq!(cv_on.s_type.as_raw(), ST_COOPERATIVE_VECTOR_FEATURES_NV);
        assert_eq!(cv_on.cooperative_vector, vk::TRUE);
        assert_eq!(cv_on.cooperative_vector_training, 0);

        let cv_off = CooperativeVectorFeaturesNv::enable(&PostAshFeatures::default());
        assert_eq!(cv_off.cooperative_vector, 0);
        assert_eq!(cv_off.cooperative_vector_training, 0);

        let sr_on = ShaderSubgroupRotateFeatures::enable(&all);
        assert_eq!(
            sr_on.s_type.as_raw(),
            ST_SHADER_SUBGROUP_ROTATE_FEATURES_KHR
        );
        assert_eq!(sr_on.shader_subgroup_rotate, vk::TRUE);
        assert_eq!(sr_on.shader_subgroup_rotate_clustered, 0);

        let sr_off = ShaderSubgroupRotateFeatures::enable(&PostAshFeatures::default());
        assert_eq!(sr_off.shader_subgroup_rotate, 0);
        assert_eq!(sr_off.shader_subgroup_rotate_clustered, 0);

        let cm2 = Coopmat2FeaturesNv::enable_all();
        assert_eq!(cm2.s_type.as_raw(), ST_COOPMAT2_FEATURES_NV);
        assert_eq!(cm2.workgroup_scope, vk::TRUE);
        assert_eq!(cm2.flexible_dimensions, vk::TRUE);
        assert_eq!(cm2.reductions, vk::TRUE);
        assert_eq!(cm2.conversions, vk::TRUE);
        assert_eq!(cm2.per_element_operations, vk::TRUE);
        assert_eq!(cm2.tensor_addressing, vk::TRUE);
        assert_eq!(cm2.block_loads, vk::TRUE);
    }

    /// The MECHANISM check: hand-roll a feature struct ash DOES have a type for, chain it the same
    /// way [`query_post_ash_features`] chains all four post-ash structs (`shader_bfloat16`,
    /// `shader_float8`, `coopvec`, `subgroup_rotate`) ash predates, and require the driver to fill
    /// it identically to ash's typed query.
    ///
    /// This exercises the raw `sType` + `pNext` protocol end-to-end against a real driver even on
    /// hardware that lacks some or all of those extensions. The shader-float16-int8 features struct
    /// is used because RDNA3 reports BOTH its bits true, so a chain that silently did nothing would
    /// leave them false and fail.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn raw_chaining_matches_ash() {
        #[repr(C)]
        struct RawFloat16Int8 {
            s_type: vk::StructureType,
            p_next: *mut c_void,
            shader_float16: vk::Bool32,
            shader_int8: vk::Bool32,
        }
        let be = crate::VulkanBackend::new().expect("vulkan backend");
        let (instance, pd) = (&be.shared.instance, be.shared.physical_device);

        let mut typed = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut typed);
        // SAFETY: `pd` is the test backend's physical device, and `typed`, chained by ash, outlives
        // the call.
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };

        let mut raw = RawFloat16Int8 {
            s_type: vk::StructureType::from_raw(1_000_082_000),
            p_next: ptr::null_mut(),
            shader_float16: 0,
            shader_int8: 0,
        };
        let mut f2_raw = vk::PhysicalDeviceFeatures2 {
            p_next: std::ptr::from_mut(&mut raw).cast(),
            ..Default::default()
        };
        // SAFETY: `raw` is `repr(C)` with the layout and `sType` of
        // `VkPhysicalDeviceShaderFloat16Int8Features`, and outlives the call.
        unsafe { instance.get_physical_device_features2(pd, &mut f2_raw) };

        assert_eq!(
            (raw.shader_float16 != 0, raw.shader_int8 != 0),
            (typed.shader_float16 != 0, typed.shader_int8 != 0),
            "a hand-chained feature struct must read back what ash's typed one does"
        );
        assert!(
            raw.shader_int8 != 0,
            "this device reports shaderInt8, so a chain that did nothing would be caught here"
        );
    }
}
