//! Who the device is: the probed facts, its architecture bucket and its shader-core count.

use super::*;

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
/// on the transcription and the tests of `caps`.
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
/// matched against a real device; the test in `caps_tests.rs` checks the transcription, not the
/// hardware.
pub(super) fn intel_shader_core_count(device_id: u32) -> u32 {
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
