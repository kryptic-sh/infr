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

use infr_core::{COOPMAT_TILE_16, COOPMAT_TILE_8};

use crate::spec::Shape;
use ash::vk;

// ── cooperative-matrix tile selection ────────────────────────────────────────────────────────────

/// Pick ONE cooperative-matrix (M,N,K) tile for a component type from the device's enumerated
/// shape list, by preference order:
///
/// 1. [`COOPMAT_TILE_16`] (16x16x16) — the shape EVERY production coopmat shader is built for; a
///    device that enumerates it (RADV/RDNA3+, NVIDIA, and reportedly some Battlemage drivers)
///    always gets it, regardless of `allow_8x8x16` — the opt-in must never move a device off the
///    proven kernel set.
/// 2. [`COOPMAT_TILE_8`] (8x8x16, Intel Arc/ANV XMX) — only when `allow_8x8x16` (the
///    `gemm.cm8` tuning parameter for f16; only `native_gemm_warp`'s `_cm8` builds exist at this
///    shape, and Alchemist coopmat is a llama.cpp-documented regression, so it stays default-OFF).
/// 3. `None` — no shape any kernel here is built for; the non-coopmat tiers take over.
///
/// Pure function of the enumerated list + the opt-in flag (no env reads) so the selection is
/// unit-testable with synthetic property lists. The caller filters the list through
/// [`coopmat_shape_trusted`] FIRST, so a shape this driver may not be believed about never reaches
/// the preference order.
pub(crate) fn select_coopmat_shape(
    shapes: impl IntoIterator<Item = (u32, u32, u32)>,
    allow_8x8x16: bool,
) -> Option<(u32, u32, u32)> {
    let mut has_8x8x16 = false;
    for s in shapes {
        if s == COOPMAT_TILE_16 {
            return Some(COOPMAT_TILE_16);
        }
        has_8x8x16 |= s == COOPMAT_TILE_8;
    }
    (allow_8x8x16 && has_8x8x16).then_some(COOPMAT_TILE_8)
}

/// The f16 cooperative-matrix tile the device runs: [`select_coopmat_shape`] over the trusted f16
/// shapes with `gemm_cm8` (the `gemm.cm8` tuning parameter) as its 8x8x16 opt-in, `None` unless
/// the tier is `usable` (f16 and coopmat not masked off, not wave64), and [`COOPMAT_TILE_8`] only
/// where the device `pins_16`: the `_cm8` builds run 128 threads as 8 warps of 16 lanes
/// (XMX/DPAS is SIMD16-native) and reuse the kernel's 8-warp index math.
///
/// The probe calls it twice: once with `gemm_cm8 = false` for the tuning facts (`matrix_units`,
/// which only a 16x16x16 tile sets, so the opt-in cannot move it), then with the resolved
/// parameter for the tile the device is created with.
pub(crate) fn select_f16_coopmat_shape(
    trusted_f16_shapes: impl IntoIterator<Item = (u32, u32, u32)>,
    gemm_cm8: bool,
    usable: bool,
    pins_16: bool,
) -> Option<(u32, u32, u32)> {
    select_coopmat_shape(trusted_f16_shapes, gemm_cm8)
        .filter(|_| usable)
        .filter(|&s| s != COOPMAT_TILE_8 || pins_16)
}

/// Extension-added `VkComponentTypeKHR` raw values (ash 0.38 predates these variants, so match by
/// raw `i32`). All core types are `0..=10`; these are the KHR-standard extension values.
pub(crate) const CT_E4M3: i32 = 1_000_491_002; // VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
#[cfg(test)]
pub(crate) const CT_E5M2: i32 = 1_000_491_003; // VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT
pub(crate) const CT_BF16: i32 = 1_000_141_000; // VK_COMPONENT_TYPE_BFLOAT16_KHR
pub(crate) const CT_E2M1: i32 = 1_000_672_002; // VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT

/// Pick the 16x16x16 fp8 E4M3 cooperative-matrix tile from trusted `(M, N, K, a_raw, b_raw)`
/// configs. `native_gemm_f8cm_q8_0.comp` declares `floate4m3_t` A and B operands, so E5M2-only
/// (or mixed E4M3/E5M2) configs are rejected rather than advertising a tier whose shader would
/// fail pipeline creation.
pub(crate) fn select_coopmat_f8_shape(
    configs: impl IntoIterator<Item = (u32, u32, u32, i32, i32)>,
) -> Option<(u32, u32, u32)> {
    select_coopmat_shape(
        configs
            .into_iter()
            .filter(|&(_, _, _, a, b)| a == CT_E4M3 && b == CT_E4M3)
            .map(|(m, n, k, _, _)| (m, n, k)),
        false,
    )
}

/// Pick a subgroup-scoped cooperative-matrix tile for FP4 (`E2M1`,
/// `VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT`) with `FLOAT32` accumulator and result from trusted
/// `(M, N, K, a_raw, b_raw, c_type, result_type, scope)` configs, requiring `CT_E2M1` for both A
/// and B operands, `FLOAT32` for both C and Result, and `ScopeKHR::SUBGROUP`.
///
/// Prefers [`COOPMAT_TILE_16`] (16x16x16) when advertised; otherwise returns the first trusted
/// non-zero matching tile (FP4 hardware tiles commonly use wider K, e.g. 16x16x32 or 16x16x64).
pub(crate) fn select_coopmat_f4_shape(
    configs: impl IntoIterator<
        Item = (
            u32,
            u32,
            u32,
            i32,
            i32,
            vk::ComponentTypeKHR,
            vk::ComponentTypeKHR,
            vk::ScopeKHR,
        ),
    >,
) -> Option<(u32, u32, u32)> {
    let mut first = None;
    for (m, n, k, a, b, c, r, scope) in configs {
        if scope == vk::ScopeKHR::SUBGROUP
            && a == CT_E2M1
            && b == CT_E2M1
            && c == vk::ComponentTypeKHR::FLOAT32
            && r == vk::ComponentTypeKHR::FLOAT32
            && m > 0
            && n > 0
            && k > 0
        {
            let shape = (m, n, k);
            if shape == COOPMAT_TILE_16 {
                return Some(COOPMAT_TILE_16);
            }
            if first.is_none() {
                first = Some(shape);
            }
        }
    }
    first
}

/// One `VkCooperativeVectorPropertiesNV` entry: `(inputType, inputInterpretation,
/// matrixInterpretation, biasInterpretation, resultType)`. `transpose` is left out: the coopvec
/// GEMVs multiply untransposed.
pub(crate) type CoopvecCombo = (
    vk::ComponentTypeKHR,
    vk::ComponentTypeKHR,
    vk::ComponentTypeKHR,
    vk::ComponentTypeKHR,
    vk::ComponentTypeKHR,
);

/// Whether a device's cooperative-vector property list has the combination infr's coopvec GEMVs
/// use: FLOAT16 input interpreted as FLOAT16, a FLOAT16 matrix and a FLOAT32 result
/// (VUID-RuntimeSpirv-OpCooperativeVectorMatrixMulNV-10089 / -10095). The bias interpretation is
/// not checked: `coopVecMatMulNV` takes no bias.
pub(crate) fn coopvec_f16_f32_supported(combos: impl IntoIterator<Item = CoopvecCombo>) -> bool {
    use vk::ComponentTypeKHR as Ct;
    combos
        .into_iter()
        .any(|(input, input_interp, matrix, _bias, result)| {
            input == Ct::FLOAT16
                && input_interp == Ct::FLOAT16
                && matrix == Ct::FLOAT16
                && result == Ct::FLOAT32
        })
}

// ── architecture bucket ──────────────────────────────────────────────────────────────────────────

/// The raw device facts the architecture, trust and shader-core-count decisions key on. Every field
/// is a direct copy of a Vulkan query result — no policy, no env, no config — so a test can state a
/// device by writing one of these down. (`VK_NV_cooperative_matrix2` has its own probe struct,
/// [`Coopmat2Probe`], because its shape list is not `Copy`.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceProbe {
    /// `VkPhysicalDeviceProperties::vendorID` — the PCI vendor id (0x1002 AMD, 0x8086 Intel,
    /// 0x10de NVIDIA; see [`VENDOR_AMD`] and friends).
    pub vendor_id: u32,
    /// `VkPhysicalDeviceDriverProperties::driverID` (core Vulkan 1.2). [`vk::DriverId::default()`]
    /// (== `AMD_PROPRIETARY`, value 1) is NOT a safe "unknown": ash's Default is the first
    /// enumerant, so the probe must only fill this from a device that actually reports Vulkan 1.2+
    /// and leave `driver_id_reported` false otherwise.
    pub driver_id: vk::DriverId,
    /// Whether `driver_id` above came from a real query (see its note).
    pub driver_id_reported: bool,
    /// `VkPhysicalDeviceProperties::deviceType == INTEGRATED_GPU`.
    pub integrated: bool,
    /// `VkPhysicalDeviceSubgroupSizeControlProperties` min/max — `(0, 0)` when the device has no
    /// subgroup-size control (then no architecture below AMD/Intel can be identified).
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    /// `VkPhysicalDeviceProperties::deviceID` — the PCI device id. Read for Intel shader-core
    /// lookup ([`intel_shader_core_count`]) and NVIDIA post-Turing architecture bucketing
    /// ([`device_architecture`]).
    pub device_id: u32,
    /// `VkPhysicalDeviceShaderCorePropertiesAMD::wavefrontsPerSimd`, 0 when the AMD extension is
    /// absent (which is itself the signal that the AMD probe cannot classify).
    pub wavefronts_per_simd: u32,
    /// `VK_AMD_shader_core_properties` advertised.
    pub has_amd_shader_core: bool,
    /// The three `VkPhysicalDeviceShaderCorePropertiesAMD` counts whose PRODUCT is the device's
    /// total compute-unit count; all 0 when `VK_AMD_shader_core_properties` is absent.
    pub shader_engine_count: u32,
    pub shader_arrays_per_engine_count: u32,
    pub compute_units_per_shader_array: u32,
    /// `VK_AMD_shader_core_properties2` advertised.
    pub has_amd_shader_core2: bool,
    /// `VkPhysicalDeviceShaderCoreProperties2AMD::activeComputeUnitCount` — the count with harvested
    /// CUs already excluded, which the v1 product above does not do. 0 when the extension is absent.
    pub active_compute_unit_count: u32,
    /// The integer-dot properties struct could be queried: the device reports Vulkan 1.3, where
    /// it is core, or advertises `VK_KHR_shader_integer_dot_product`. Upstream keys off the
    /// extension string alone, so on a 1.3 driver that omits the string it never reads the dot bit
    /// and cannot reach RDNA3: a part this calls `AmdRdna3` is RDNA2 there (see
    /// [`device_architecture`]).
    pub has_integer_dot: bool,
    /// `VkPhysicalDeviceShaderIntegerDotProductProperties::integerDotProduct4x8BitPackedSignedAccelerated`.
    pub dot4x8_signed_accelerated: bool,
    /// …`integerDotProduct4x8BitPackedMixedSignednessAccelerated` — the bit that separates RDNA3
    /// from RDNA2 upstream.
    pub dot4x8_mixed_accelerated: bool,
    /// `VK_EXT_shader_float8` advertised — the string, as upstream's architecture probe reads it,
    /// and the bit that separates RDNA4 from RDNA3. Read from the device's extension list, never
    /// from the f8 capability, so a user mask cannot move the architecture bucket.
    pub has_shader_float8: bool,
    /// `VK_KHR_cooperative_matrix` advertised (the STRING; the feature bit is a separate gate).
    pub has_coopmat_ext: bool,
    /// `VK_NV_shader_sm_builtins` advertised.
    pub has_nv_sm_builtins: bool,
    /// `VkPhysicalDeviceShaderSMBuiltinsPropertiesNV::shaderWarpsPerSM`, 0 when absent.
    pub warps_per_sm: u32,
    /// `VkPhysicalDeviceShaderSMBuiltinsPropertiesNV::shaderSMCount`, 0 when absent. A DIFFERENT
    /// field from [`warps_per_sm`](Self::warps_per_sm) above: that one buckets the architecture,
    /// this one counts the cores.
    pub sm_count: u32,
}

/// PCI vendor ids (PCI-SIG registry values — fixed outside this codebase, same three llama.cpp
/// spells out in `ggml-vulkan.cpp`).
pub(crate) const VENDOR_AMD: u32 = 0x1002;
pub(crate) const VENDOR_INTEL: u32 = 0x8086;
pub(crate) const VENDOR_NVIDIA: u32 = 0x10de;

/// The GPU architecture generation, bucketed by llama.cpp's `get_device_architecture` rule (see
/// [`device_architecture`] for where infr differs) — from PROBES, never from PCI device ids. Read
/// by the cooperative-matrix trust rule ([`coopmat_trust`]) and by a tuning row's `match.arch`;
/// its name is printed by the `infr tune` report, the startup banner and the cooperative-matrix
/// refusal warnings.
///
/// `AmdRdna4` is told apart from `AmdRdna3` by `VK_EXT_shader_float8`, checked first because RDNA4
/// also sets the mixed-signedness packed-dot bit that identifies RDNA3. A rule meaning "RDNA3 or
/// newer" names both ([`DeviceArch::rdna3_or_newer`]), so a later bucket cannot fall into "older".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceArch {
    /// Not identified — every vendor this has no probe for, and any device whose probe extensions
    /// are missing. The neutral bucket: no rule may treat it as evidence of anything.
    Other,
    /// Wave64-only AMD (GCN/CDNA). Runs on the wave64 path ([`SubgroupMode::Wave64`], decided from
    /// the subgroup range, not from this bucket), which has no cooperative matrix; classified for
    /// the AMD coopmat trust rule, which is stated over architectures.
    AmdGcn,
    AmdRdna1,
    AmdRdna2,
    /// RDNA3: dual wave mode and the mixed-signedness packed dot, without `VK_EXT_shader_float8`.
    AmdRdna3,
    /// RDNA4: dual wave mode with `VK_EXT_shader_float8` (see the type note).
    AmdRdna4,
    /// Xe1/Gen (SIMD8) — Alchemist/Arc A-series and the Xe iGPUs.
    IntelXe1,
    /// Xe2 or newer (SIMD16) — Battlemage/Lunar Lake.
    IntelXe2,
    /// No cooperative matrix at all (pre-Turing, or Turing dies without tensor cores like MX550).
    NvidiaPreTuring,
    /// Turing (32 warps/SM, or Turing PCI ID with cooperative matrix).
    NvidiaTuring,
    /// Ampere (GA100 / GA102 / GA104 / GA106 / GA107 — RTX 30xx, A100).
    NvidiaAmpere,
    /// Ada Lovelace (AD102..AD107 — RTX 40xx, L4, L40/L40S).
    NvidiaAda,
    /// Blackwell (GB100 / GB20x — RTX 50xx, B100/B200).
    NvidiaBlackwell,
}

impl DeviceArch {
    /// An AMD part with RDNA3's matrix unit or a newer one: the generations whose cooperative-matrix
    /// enumeration the proprietary drivers report truthfully ([`coopmat_trust`]).
    pub(crate) fn rdna3_or_newer(self) -> bool {
        matches!(self, DeviceArch::AmdRdna3 | DeviceArch::AmdRdna4)
    }
}

/// Bucket the device into a [`DeviceArch`] from probed properties (with PCI device-ID bucketing
/// for NVIDIA post-Turing generations, where Vulkan probes do not distinguish Ampere, Ada, and
/// Blackwell).
///
/// Follows llama.cpp's `get_device_architecture` rule for AMD and Intel (an AMD driver too old to
/// advertise `VK_EXT_shader_float8` leaves an RDNA4 card in `AmdRdna3`, as upstream does). For
/// NVIDIA, `!has_coopmat_ext` still classifies as `NvidiaPreTuring` (including tensor-core-less
/// Turing dies such as MX550), `warps_per_sm == 32` classifies as `NvidiaTuring`, and post-Turing
/// generations are split into `NvidiaAmpere` / `NvidiaAda` / `NvidiaBlackwell` by PCI device ID
/// range (falling back to `Other` for unrecognized IDs such as Hopper or future parts). Where infr
/// differs from upstream:
///
/// - AMD needs the integer-dot properties ([`DeviceProbe::has_integer_dot`]) before any part is
///   classified, and is `Other` without them; upstream reads the dot bit only for RDNA3, so
///   without it an RDNA part is RDNA1, RDNA2 or RDNA4 there.
/// - Subgroup-size control counts as present on a Vulkan 1.3 device or with
///   `VK_EXT_subgroup_size_control`, where upstream keys on the string alone. An AMD part without
///   either is `Other` here and `AMD_GCN` upstream; a 1.3 driver that omits the string is
///   classified by its subgroup range here and is `AMD_GCN` upstream.
/// - `has_integer_dot` likewise is true on a Vulkan 1.3 device without the extension string,
///   where upstream's flag is the string alone, so such a part can be `AmdRdna3` here and RDNA2
///   upstream.
/// - Upstream's Qualcomm Adreno bucket has no counterpart here: such a part is `Other`.
pub(crate) fn device_architecture(p: &DeviceProbe) -> DeviceArch {
    match p.vendor_id {
        VENDOR_AMD => {
            // All three probes must be present before any AMD part is classified (the function doc
            // lists where this is stricter than upstream).
            if !(p.has_amd_shader_core && p.has_integer_dot && p.subgroup_min > 0) {
                return DeviceArch::Other;
            }
            if p.subgroup_max == 64 && p.subgroup_min == 64 {
                return DeviceArch::AmdGcn;
            }
            if p.subgroup_max == 64 && p.subgroup_min == 32 {
                // RDNA (dual wave mode). RDNA1 is the only generation with 20 wavefronts/SIMD;
                // RDNA4 is the only one with float8, and it also sets the dot bit below, so float8
                // is checked first; RDNA3 is then the only one accelerating the MIXED-SIGNEDNESS
                // packed dot product.
                if p.wavefronts_per_simd == 20 {
                    return DeviceArch::AmdRdna1;
                }
                if p.has_shader_float8 {
                    return DeviceArch::AmdRdna4;
                }
                if p.dot4x8_mixed_accelerated {
                    return DeviceArch::AmdRdna3;
                }
                return DeviceArch::AmdRdna2;
            }
            DeviceArch::Other
        }
        VENDOR_INTEL => {
            if !(p.has_integer_dot && p.subgroup_min > 0) {
                return DeviceArch::Other;
            }
            // minSubgroupSize IS the SIMD width: 16 on Xe2+, 8 on Xe1/Gen.
            if p.subgroup_min == 16 {
                return DeviceArch::IntelXe2;
            }
            if p.subgroup_min == 8 && p.dot4x8_signed_accelerated {
                return DeviceArch::IntelXe1;
            }
            DeviceArch::Other
        }
        VENDOR_NVIDIA => {
            if !p.has_coopmat_ext {
                return DeviceArch::NvidiaPreTuring;
            }
            if p.has_nv_sm_builtins && p.warps_per_sm == 32 {
                return DeviceArch::NvidiaTuring;
            }
            match p.device_id {
                // Turing: TU102/TU104/TU106/TU117 (0x1E00..=0x1FFF), TU116 (0x2180..=0x21FF).
                0x1E00..=0x1FFF | 0x2180..=0x21FF => DeviceArch::NvidiaTuring,
                // Ampere: GA100 (0x2080..=0x20FF, A100), GA102 (0x2200..=0x22FF, RTX 3080/3090),
                // GA104/GA106/GA107 (0x2400..=0x25FF, RTX 3050..3070). Excludes 0x23xx (Hopper).
                0x2080..=0x20FF | 0x2200..=0x22FF | 0x2400..=0x25FF => DeviceArch::NvidiaAmpere,
                // Ada Lovelace: AD102..AD107 (RTX 40xx, L4/L40/L40S).
                0x2600..=0x28FF => DeviceArch::NvidiaAda,
                // Blackwell: GB100/GB102 (0x2900..=0x29FF, B100/B200), GB20x (0x2B00..=0x2FFF,
                // RTX 50xx).
                0x2900..=0x29FF | 0x2B00..=0x2FFF => DeviceArch::NvidiaBlackwell,
                _ => DeviceArch::Other,
            }
        }
        _ => DeviceArch::Other,
    }
}

// ── shader core count ────────────────────────────────────────────────────────────────────────────

/// How many independent shader cores this device has — NVIDIA SMs, AMD compute units, Intel
/// Xe-cores — or **0 when it cannot be determined**.
///
/// 0 is the codebase's existing spelling of "unknown" for this quantity
/// (`Capabilities::compute_units`, and `infr_core::integrated_ubatch_rows` already branches on it),
/// and it must never be read as "zero cores": a caller that cannot answer without a count has to
/// keep whatever it did before rather than derive something from 0.
///
/// The source order is llama.cpp's, from the `shader_core_count` assignment in `ggml_vk_get_device`
/// (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:6363-6371`, read at pin 030ebb5):
///
/// 1. `VK_NV_shader_sm_builtins`' `shaderSMCount` — NVIDIA's only report of the number.
/// 2. `VK_AMD_shader_core_properties2`' `activeComputeUnitCount`.
/// 3. Intel: a device-id table, because Intel exposes the count nowhere ([`intel_shader_core_count`]).
///
/// infr adds a FOURTH step upstream does not have: the `VK_AMD_shader_core_properties` (v1) product,
/// which is what this codebase read before this function existed. Dropping it would hand 0 to
/// `integrated_ubatch_rows` on any AMD part whose driver advertises v1 but not v2 — a behaviour
/// change on the one consumer that exists, in the direction of a smaller prefill chunk, for no gain.
/// v2 is preferred over it because `activeComputeUnitCount` excludes harvested CUs and the v1 product
/// counts the physical array.
///
/// Hardware coverage per vendor: the AMD steps run on an RX 7900 XTX and a Raphael iGPU (both
/// advertising v1 and v2; observed under the AMD Windows driver, and the 7900 XTX under RADV per
/// the 2026-08-11 audit — no record says which driver the iGPU was read on there); the NVIDIA step
/// runs on an MX550 (`fixtures.toml` `mx550-nvidia`, `compute_units = 16`); and the Intel step
/// runs on a Raptor Lake-U / Xe-LP integrated `0xa721` part, where it returns 0 because
/// [`intel_shader_core_count`] does not list `0xa721` (it carries only discrete Arc and Panther
/// Lake Xe3 LPG `0xB080` entries). Positive Intel table hits are unvalidated on hardware and rest
/// on the transcription and the tests below.
pub(crate) fn shader_core_count(p: &DeviceProbe) -> u32 {
    if p.has_nv_sm_builtins && p.sm_count > 0 {
        return p.sm_count;
    }
    if p.has_amd_shader_core2 && p.active_compute_unit_count > 0 {
        return p.active_compute_unit_count;
    }
    if p.vendor_id == VENDOR_INTEL {
        let n = intel_shader_core_count(p.device_id);
        if n > 0 {
            return n;
        }
    }
    if p.has_amd_shader_core {
        return p.shader_engine_count
            * p.shader_arrays_per_engine_count
            * p.compute_units_per_shader_array;
    }
    0
}

/// Intel Xe-core counts keyed on PCI device id, because Intel reports the number in no property
/// struct at all.
///
/// **Transcribed verbatim** from llama.cpp's `ggml_vk_intel_shader_core_count`
/// (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:18805-18846`, read at pin 030ebb5). Every id and count
/// here is upstream's; none was inferred, and an id upstream does not list returns 0 (unknown)
/// rather than a nearby part's number. The comments are the SKU names upstream records.
///
/// UNVALIDATED for positive hits: the Intel GPU tested here is a Raptor Lake-U / Xe-LP integrated
/// `0xa721` part, which falls through to 0 because this table does not list `0xa721` (it carries
/// only discrete Arc and Panther Lake Xe3 LPG `0xB080` entries). None of the listed ids has been
/// matched against a real device; the test below checks the transcription, not the hardware.
fn intel_shader_core_count(device_id: u32) -> u32 {
    match device_id {
        0x56A6 => 6,  // A310
        0x5693 => 8,  // A370M
        0x56A5 => 8,  // A380
        0x56B1 => 8,  // Pro A40/A50
        0x5697 => 12, // A530M
        0x5692 => 16, // A550M
        0x56B3 => 16, // Pro A60
        0x56A2 => 24, // A580
        0x5691 => 28, // A730M
        0x56A1 => 28, // A750
        0x56A0 => 32, // A770
        0x5690 => 32, // A770M
        0xE212 => 16, // Pro B50
        0xE20C => 18, // B570
        0xE20B => 20, // B580
        0xE211 => 20, // Pro B60
        0xB080 => 12, // PTL Xe3 LPG 2x6 (12 subslices)
        _ => 0,
    }
}

// ── cooperative-matrix trust ─────────────────────────────────────────────────────────────────────

/// How far this driver's cooperative-matrix ENUMERATION may be believed.
///
/// infr is capability-first: it reads no vendor id for any other decision, and that is what lets
/// new hardware run with no code. This is the one narrow exception, because capability-first
/// assumes the device tells the truth and llama.cpp has documented two drivers that do not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoopmatTrust {
    /// Believe the enumeration — every shape the device listed is usable. Every device except the
    /// two cases below.
    Enumerated,
    /// The 16x16x16 tier is refused; only [`COOPMAT_TILE_8`] may be selected, and that shape
    /// already requires the default-off `gemm.cm8` tuning parameter whose own documentation carries
    /// this hardware's regression warning. Intel pre-Xe2 discrete (Arc A770 and friends).
    Tile8Only(&'static str),
    /// Refuse cooperative matrix outright: this driver reports the unit on hardware that does not
    /// have it.
    Refused(&'static str),
}

/// Decide how far to trust `probe`'s cooperative-matrix enumeration.
///
/// The two rules are llama.cpp's, from `ggml_vk_khr_cooperative_matrix_support`, which is the
/// evidence that both cases are real regressions upstream hit on hardware (its Qualcomm rule has no
/// counterpart here, since [`DeviceArch`] has no Adreno bucket):
///
/// * **AMD's proprietary drivers report cooperative matrix on all GPUs** (upstream's own comment).
///   `AMD_PROPRIETARY` (amdgpu-pro/Windows) and `AMD_OPEN_SOURCE` (AMDVLK) are therefore believed
///   only on RDNA3 or newer ([`DeviceArch::rdna3_or_newer`]). `MESA_RADV` — this box — is
///   believed on any architecture, exactly as upstream does, so RADV behaviour is unchanged by this
///   rule.
/// * **Intel pre-Xe2 regresses on cooperative matrix** (upstream allows Xe2, plus an INTEGRATED Xe1
///   on the Windows proprietary driver). infr refuses only the 16x16x16 tier there rather than all
///   coopmat: the 8x8x16 tile Alchemist actually enumerates is already behind a default-off opt-in
///   that says so, and keeping it reachable is what leaves the `_cm8` A/B path alive on the
///   hardware it was written for. The hole this closes is an Arc part that enumerates 16x16x16 and
///   would otherwise sail into the full kernel set.
///
/// Anything else — NVIDIA, RADV, MoltenVK, a vendor with no rule — is believed. That default is the
/// point: a deny-list must not become the thing new hardware has to be added to.
///
/// A device that never reported a `driverID` (pre-1.2, or a driver that ignored the query) is
/// believed too. The AMD rule needs a POSITIVE identification of a lying driver, and ash's
/// `DriverId::default()` is `AMD_PROPRIETARY` — so treating "unreported" as a driver id would
/// refuse coopmat on every device whose driver skipped the field.
pub(crate) fn coopmat_trust(p: &DeviceProbe, arch: DeviceArch) -> CoopmatTrust {
    match p.vendor_id {
        VENDOR_INTEL => {
            let allowed = arch == DeviceArch::IntelXe2
                || (arch == DeviceArch::IntelXe1
                    && p.integrated
                    && p.driver_id_reported
                    && p.driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS);
            if allowed {
                CoopmatTrust::Enumerated
            } else {
                CoopmatTrust::Tile8Only(
                    "Intel pre-Xe2: cooperative matrix is a documented performance regression on \
                     this generation (llama.cpp allows it only on Xe2+, or an integrated Xe1 on \
                     the Windows proprietary driver), so only the 8x8x16 tile stays reachable and \
                     only under gemm.cm8=true",
                )
            }
        }
        VENDOR_AMD => {
            let proprietary = p.driver_id_reported
                && matches!(
                    p.driver_id,
                    vk::DriverId::AMD_PROPRIETARY | vk::DriverId::AMD_OPEN_SOURCE
                );
            if proprietary && !arch.rdna3_or_newer() {
                return CoopmatTrust::Refused(
                    "AMD proprietary/AMDVLK driver: it reports cooperative-matrix support on ALL \
                     GPUs, and only RDNA3+ actually has the unit (llama.cpp restricts the same two \
                     driverIDs the same way). Use the Mesa RADV driver on this device, or run the \
                     non-coopmat tiers",
                );
            }
            CoopmatTrust::Enumerated
        }
        _ => CoopmatTrust::Enumerated,
    }
}

/// Whether `shape` may be selected under `trust` — the filter the enumerated shape list goes
/// through before [`select_coopmat_shape`] applies its preference order.
pub(crate) fn coopmat_shape_trusted(trust: CoopmatTrust, shape: (u32, u32, u32)) -> bool {
    match trust {
        CoopmatTrust::Enumerated => true,
        CoopmatTrust::Tile8Only(_) => shape == COOPMAT_TILE_8,
        CoopmatTrust::Refused(_) => false,
    }
}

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
/// The `*_reported` flag matters more here than anywhere else in this file, because a coopmat2
/// kernel that runs on a device which merely LOOKS capable produces wrong numbers rather than an
/// error. A query that could not be made leaves its flag false, and the gate refuses.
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
const COOPMAT2_MIN_MAX_DIMENSION: u32 = 512;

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
/// accept side is checked by the unit tests below and by nothing else. lavapipe is no longer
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

// ── int8 coopmat accumulator fragment layout ─────────────────────────────────────────────────────

/// Elements of a 16x16 accumulator each lane owns at subgroup size 32 (256 elements / 32 lanes).
/// `native_gemm_i8cm_q8_0.comp` unrolls its in-fragment epilogue over exactly this many.
const FRAG_ELEMS_PER_LANE: i32 = 8;
/// The subgroup size the int8 coopmat kernel is pinned to (`kernel_sg(..., 32)`) and whose lane
/// numbering its `lane>>4` / `lane&15` mapping is written for.
const FRAG_SUBGROUP: i32 = 32;
/// Header words the layout probe writes before the accumulator components: `[0]` elements per
/// lane, `[1]` subgroup size.
pub(crate) const FRAG_PROBE_HEADER: usize = 2;
/// Total i32 words the layout probe's output buffer holds: the header, then every lane's
/// components, lane-major.
pub(crate) const FRAG_PROBE_WORDS: usize =
    FRAG_PROBE_HEADER + (FRAG_SUBGROUP * FRAG_ELEMS_PER_LANE) as usize;

/// The known-answer inputs for the accumulator-layout probe: `(A row-major, B column-major)`, each
/// 16x16 int8, laid out exactly as `coopmat_i8_layout.comp` loads them.
///
/// `A[r][k] = [1, r, 0…]`, `B[k][c] = [c+1, 16, 0…]`, so the product is
/// `C[r][c] = 16*r + c + 1` — every element DISTINCT (so a component's value names the element it
/// holds) and every element NON-ZERO (a component the probe never writes stays at the output
/// buffer's zero-init and is therefore caught too).
pub(crate) fn frag_probe_inputs() -> (Vec<i8>, Vec<i8>) {
    let mut a = vec![0i8; 16 * 16];
    let mut b = vec![0i8; 16 * 16];
    for r in 0..16i8 {
        a[r as usize * 16] = 1; // A[r][0] = 1
        a[r as usize * 16 + 1] = r; // A[r][1] = r
    }
    for c in 0..16i8 {
        b[c as usize * 16] = c + 1; // B[0][c] = c+1 (column-major: b[c*16 + k])
        b[c as usize * 16 + 1] = 16; // B[1][c] = 16
    }
    (a, b)
}

/// The known product the probe must reproduce: `C[row][col]`.
pub(crate) fn frag_probe_expected(row: usize, col: usize) -> i32 {
    16 * row as i32 + col as i32 + 1
}

/// How a device lays out the 16x16 SINT32 accumulator fragment of an int8 cooperative matrix at
/// subgroup size 32: which matrix element accumulator component `csub[i]` of lane `lane` holds.
/// In both layouts the column is `lane & 15` and each half of the subgroup (`lane >> 4`) owns
/// eight rows; they differ in which eight.
///
/// The int8 coopmat GEMMs (`native_gemm_i8cm_q8_0.comp`, `native_gemm_i8cm_kq.comp`) have one
/// build per layout: the default one for [`Self::Rdna3Interleaved`] and the `-DI8CM_GFX12` one for
/// [`Self::Gfx12Blocked`]. The probe ([`check_i8_coopmat_layout`]) decides which a device gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum I8cmLayout {
    /// `row = 2*i + (lane >> 4)`: the two halves interleave row by row. RDNA3, under RADV and the
    /// AMD proprietary driver.
    Rdna3Interleaved,
    /// `row = 8*(lane >> 4) + i`: each half owns a contiguous block of eight rows. gfx12 (RDNA4),
    /// under RADV and the AMD proprietary driver.
    Gfx12Blocked,
}

impl I8cmLayout {
    /// Every layout a GEMM build exists for, in the order the probe tries them.
    pub(crate) const ALL: [I8cmLayout; 2] =
        [I8cmLayout::Rdna3Interleaved, I8cmLayout::Gfx12Blocked];

    /// The `(row, col)` of accumulator component `i` of `lane` under this layout.
    pub(crate) fn element(self, lane: usize, i: usize) -> (usize, usize) {
        let half = lane >> 4;
        let row = match self {
            I8cmLayout::Rdna3Interleaved => 2 * i + half,
            I8cmLayout::Gfx12Blocked => 8 * half + i,
        };
        (row, lane & 15)
    }

    /// A short name for log lines.
    pub(crate) fn name(self) -> &'static str {
        match self {
            I8cmLayout::Rdna3Interleaved => "RDNA3 interleaved (row = 2*i + (lane>>4))",
            I8cmLayout::Gfx12Blocked => "gfx12 blocked (row = 8*(lane>>4) + i)",
        }
    }
}

/// Classify a layout-probe readback: which [`I8cmLayout`] does this device lay its int8 coopmat
/// accumulator out in, if any?
///
/// The probe shader multiplies [`frag_probe_inputs`] and writes each lane's raw `csub[i]` to
/// word `FRAG_PROBE_HEADER + lane*8 + i`. Every product element is distinct and non-zero
/// ([`frag_probe_expected`]), so a value names the `(row, col)` it came from, and the readback is
/// the device's whole component-to-element map. `KHR_cooperative_matrix` fixes that map per
/// IMPLEMENTATION, not across implementations, so a map that matches no layout a GEMM build exists
/// for refuses the tier with the reason: the alternative is plausible wrong numbers on hardware
/// nobody here has tested.
pub(crate) fn check_i8_coopmat_layout(out: &[i32]) -> Result<I8cmLayout, String> {
    if out.len() < FRAG_PROBE_WORDS {
        return Err(format!(
            "layout probe returned {} words, expected {FRAG_PROBE_WORDS}",
            out.len()
        ));
    }
    if out[0] != FRAG_ELEMS_PER_LANE {
        return Err(format!(
            "this device's 16x16 int32 coopmat accumulator gives each lane {} elements, but the \
             kernel's in-fragment epilogue is written for {FRAG_ELEMS_PER_LANE}",
            out[0]
        ));
    }
    if out[1] != FRAG_SUBGROUP {
        return Err(format!(
            "the layout probe ran at subgroup size {}, not the {FRAG_SUBGROUP} the kernel pins — \
             its lane->(row,col) arithmetic does not hold at any other width",
            out[1]
        ));
    }
    // Decode every component to the element it holds.
    let lanes = FRAG_SUBGROUP as usize;
    let per_lane = FRAG_ELEMS_PER_LANE as usize;
    let mut held = Vec::with_capacity(lanes * per_lane);
    for lane in 0..lanes {
        for i in 0..per_lane {
            let v = out[FRAG_PROBE_HEADER + lane * per_lane + i];
            if !(1..=256).contains(&v) {
                return Err(format!(
                    "lane {lane} accumulator element {i} read back as {v}, which is no element of \
                     the probe's 16x16 product: this driver's int8 coopmat multiply is wrong or \
                     the element was never written"
                ));
            }
            let at = (v as usize - 1) / 16;
            held.push((at, (v as usize - 1) % 16));
        }
    }
    for layout in I8cmLayout::ALL {
        if (0..lanes * per_lane).all(|k| held[k] == layout.element(k / per_lane, k % per_lane)) {
            return Ok(layout);
        }
    }
    // Name the first component that departs from the layout closest to the readback.
    let mismatches = |l: I8cmLayout| {
        (0..lanes * per_lane)
            .filter(|&k| held[k] != l.element(k / per_lane, k % per_lane))
            .count()
    };
    let closest = I8cmLayout::ALL
        .into_iter()
        .min_by_key(|&l| mismatches(l))
        .expect("at least one layout");
    let k = (0..lanes * per_lane)
        .find(|&k| held[k] != closest.element(k / per_lane, k % per_lane))
        .expect("a mismatch, or the layout would have matched");
    let (lane, i) = (k / per_lane, k % per_lane);
    let (row, col) = held[k];
    let (want_row, want_col) = closest.element(lane, i);
    Err(format!(
        "lane {lane} accumulator element {i} holds C[{row}][{col}], where the closest known \
         layout, {}, puts C[{want_row}][{want_col}] ({} of {} elements differ) — this driver \
         lays a 16x16 SINT32 accumulator fragment out in a way no int8 coopmat GEMM build reads",
        closest.name(),
        mismatches(closest),
        lanes * per_lane,
    ))
}

// ── device limits ────────────────────────────────────────────────────────────────────────────────

/// The device limits every kernel is checked against before its pipeline is built
/// (`ops::try_make_compute_kernel`). Vulkan guarantees only a floor for each, so the number the
/// device reports is the one that decides.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelLimits {
    /// `maxPushConstantsSize`.
    pub(crate) push_constants: u32,
    /// `maxComputeWorkGroupInvocations`.
    pub(crate) workgroup_invocations: u32,
    /// `maxComputeWorkGroupSize`.
    pub(crate) workgroup_size: [u32; 3],
    /// `maxComputeWorkGroupCount[0]`: the widest grid a dispatch may name in x. Read by the
    /// batched-MoE expert GEMMs, whose grid cannot be split (`Recorder::expert_grid_x_or_refuse`);
    /// `Recorder::dispatch_wide` still splits at the guaranteed minimum.
    pub(crate) workgroup_count_x: u32,
    /// `maxComputeWorkgroupSubgroups`: a pipeline that pins a width runs at most this many
    /// subgroups a workgroup. 0 where the driver reports none (which without subgroup size
    /// control is where nothing is pinned); no value can be true there, so nothing is checked
    /// against it.
    pub(crate) workgroup_subgroups: u32,
}

impl KernelLimits {
    pub(crate) fn of(limits: &ash::vk::PhysicalDeviceLimits, workgroup_subgroups: u32) -> Self {
        Self {
            push_constants: limits.max_push_constants_size,
            workgroup_invocations: limits.max_compute_work_group_invocations,
            workgroup_size: limits.max_compute_work_group_size,
            workgroup_count_x: limits.max_compute_work_group_count[0],
            workgroup_subgroups,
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
/// `shape` pins it to (on the wave64 path that is not the width asked for). A module with no
/// readable local size passes (no shader here lacks one — `spirv::tests` asserts it — so this
/// skips nothing real).
pub(crate) fn check_kernel_workgroup(
    name: &str,
    spv: &[u32],
    shape: Shape,
    wave64: bool,
    limits: &KernelLimits,
) -> Result<(), String> {
    let pinned = shape.pin(wave64, spv).map(|p| p.size);
    match crate::spirv::local_size_with(spv, &shape.constants(wave64, spv)) {
        Some(local) => check_workgroup_size(name, local, pinned, limits),
        None => Ok(()),
    }
}

/// Refuse a kernel whose workgroup (its SPIR-V `LocalSize`) exceeds this device's
/// `maxComputeWorkGroupSize` in any dimension or `maxComputeWorkGroupInvocations` in total, or
/// one `pinned` to a subgroup width that exceeds that width times `maxComputeWorkgroupSubgroups`.
/// The sizes are fixed by the time the pipeline is built, so a device below them cannot run that
/// kernel at all; this names the kernel and the limit instead of building a pipeline the spec
/// forbids.
pub(crate) fn check_workgroup_size(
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
pub(crate) fn check_push_constant_size(
    name: &str,
    push_size: u32,
    limit: u32,
) -> Result<(), String> {
    if push_size > limit {
        return Err(format!(
            "kernel {name:?} pushes {push_size} bytes of push constants, but this device's \
             maxPushConstantsSize is {limit}"
        ));
    }
    Ok(())
}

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

// ── pNext feature & property chain exposure ────────────────────────────────────────────────────────

/// Whether a Vulkan feature or property struct promoted to core in `core_version` (or defined by
/// an extension when `has_ext` is true) is legal to chain into `pNext` on a physical device
/// reporting `api_version`. Chaining a struct the driver does not expose is undefined behaviour.
pub(crate) fn feature_exposed(api_version: u32, core_version: u32, has_ext: bool) -> bool {
    api_version >= core_version || has_ext
}

/// Which core-or-extension feature and property structs are legal to chain into
/// `vkGetPhysicalDeviceFeatures2`, `vkGetPhysicalDeviceProperties2`, and `vkCreateDevice` on a
/// device reporting `api_version` with extension predicate `has_ext`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChainSupport {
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
pub(crate) fn integer_dot_exposed(api_version: u32, has_ext: bool) -> bool {
    feature_exposed(api_version, vk::API_VERSION_1_3, has_ext)
}

/// Whether the device has hardware-accelerated 4x8-bit packed signed integer dot product (dp4a).
///
/// Drivers may expose integer dot product and set `shaderIntegerDotProduct` while emulating it in
/// software (leaving `integerDotProduct4x8BitPackedSignedAccelerated` false, e.g. AMD
/// GCN/Polaris). Emulated dp4a is slower than native float, so `Capabilities::i8_dot` requires
/// all three: the dot is exposed ([`integer_dot_exposed`]), the feature bit, and the
/// hardware-acceleration property.
pub(crate) fn i8_dot_available(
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

/// Settle the resolved `gemm.cm8` against the f16 tile the device was given
/// ([`select_f16_coopmat_shape`]): `Ok(true)` when it engaged (the tile is [`COOPMAT_TILE_8`]),
/// `Ok(false)` when it was not asked for. Asked for and not engaged, it is switched off and
/// `Err` says why, for the tuning report's note and the startup log.
pub(crate) fn settle_gemm_cm8(
    gemm_cm8: &mut bool,
    f16_tile: Option<(u32, u32, u32)>,
) -> Result<bool, &'static str> {
    let reason = if f16_tile.is_some() {
        "off: the device provides the default 16x16x16 f16 coopmat tile"
    } else {
        "off: the device has no usable 8x8x16 f16 coopmat tile (none trusted, no pinnable \
         subgroup of 16, or coopmat masked off)"
    };
    settle_flag(gemm_cm8, f16_tile == Some(COOPMAT_TILE_8), reason)
}

/// Settle the resolved `attn_flash.sg_rows` against the device's compute-stage subgroup
/// operations (`sg_ops`). `attn_flash_sg` passes each row's correction by shuffle and votes on the
/// rescale skip, operations [`subgroup_mode`] does not require: without them
/// ([`flash_sg_supported`]), an enabled flag is switched off and `Err` carries the tuning-report
/// note.
pub(crate) fn settle_flash_sg_rows(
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
pub(crate) fn settle_flash_coopmat2(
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
pub(crate) fn settle_gemm_f8cm_coopmat2(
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
