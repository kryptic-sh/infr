//! Capability DECISIONS — the pure half of hardware detection.
//!
//! `lib.rs` PROBES the device (extension strings, feature bits, property structs, cooperative-matrix
//! enumeration); everything in here decides what to DO with those answers. The split is deliberate
//! and load-bearing: this box has one RX 7900 XTX (RDNA3, RADV) and no NVIDIA, Intel or Apple part,
//! so a decision that only exists inside the probe can never be exercised for those vendors. As
//! free functions over plain structs, each rule below is unit-tested against synthetic NVIDIA /
//! Intel Arc / AMD shapes — including the two drivers upstream has caught lying (see
//! [`coopmat_trust`]).
//!
//! Nothing here reads the environment, the config, or a `VkPhysicalDevice`.

use infr_core::{COOPMAT_TILE_16, COOPMAT_TILE_8};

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
}

impl KernelLimits {
    pub(crate) fn of(limits: &ash::vk::PhysicalDeviceLimits) -> Self {
        Self {
            push_constants: limits.max_push_constants_size,
            workgroup_invocations: limits.max_compute_work_group_invocations,
            workgroup_size: limits.max_compute_work_group_size,
            workgroup_count_x: limits.max_compute_work_group_count[0],
        }
    }

    /// Whether a kernel built from `spv` passes [`check_kernel_workgroup`] on this device. A caller
    /// choosing between a wide kernel and a narrower drop-in asks THIS, so the choice and the
    /// pipeline-build refusal cannot disagree.
    pub(crate) fn admits(&self, spv: &[u32]) -> bool {
        check_kernel_workgroup("", spv, self).is_ok()
    }
}

/// [`check_workgroup_size`] over the workgroup `spv` declares. A module with no literal `LocalSize`
/// passes (no shader here lacks one — `spirv::tests` asserts it — so this skips nothing real).
pub(crate) fn check_kernel_workgroup(
    name: &str,
    spv: &[u32],
    limits: &KernelLimits,
) -> Result<(), String> {
    match crate::spirv::local_size(spv) {
        Some(local) => check_workgroup_size(name, local, limits),
        None => Ok(()),
    }
}

/// Refuse a kernel whose workgroup (its SPIR-V `LocalSize`) exceeds this device's
/// `maxComputeWorkGroupSize` in any dimension or `maxComputeWorkGroupInvocations` in total. The
/// sizes are baked into the SPIR-V at build time, so a device below them cannot run that kernel at
/// all; this names the kernel and the limit instead of building a pipeline the spec forbids.
pub(crate) fn check_workgroup_size(
    name: &str,
    local: [u32; 3],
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
    let can_pin = |w: u32| p.size_control && p.min <= w && w <= p.max;
    let mode = if can_pin(64) && (force_wave64 || !can_pin(32)) {
        SubgroupMode::Wave64 {
            forced: can_pin(32),
        }
    } else if force_wave64 {
        return Err(format!(
            "kernels.vulkan.force_wave64 is set, but this device cannot pin a subgroup size of 64 \
             (range [{}, {}], subgroup_size_control={})",
            p.min, p.max, p.size_control
        ));
    } else if can_pin(32) {
        SubgroupMode::Native
    } else {
        return Err(format!(
            "infr's Vulkan backend requires a pinnable subgroup size of 32 or 64; this device's \
             subgroup range is [{}, {}] and subgroup_size_control={}",
            p.min, p.max, p.size_control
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

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── packed int8 dot product ─────────────────────────────────────────────────────────────────

    #[test]
    fn i8_dot_requires_exposure_feature_and_hardware_acceleration() {
        let v12 = vk::API_VERSION_1_2;
        // Pre-1.3 with the extension listed: feature + accelerated property all true.
        assert!(i8_dot_available(v12, true, true, true));
        // Software-emulated dp4a (exposed + feature present, accelerated bit false) is refused.
        assert!(!i8_dot_available(v12, true, true, false));
        // Missing feature bit is refused even if accelerated were set.
        assert!(!i8_dot_available(v12, true, false, true));
        // Pre-1.3 without the extension string: not exposed.
        assert!(!i8_dot_available(v12, false, true, true));
        assert!(!i8_dot_available(v12, false, false, false));
    }

    #[test]
    fn i8_dot_is_core_from_vulkan_1_3_without_the_extension_string() {
        // ash 0.38 predates a 1.4 constant.
        let v14 = vk::make_api_version(0, 1, 4, 0);
        let versions = [
            vk::API_VERSION_1_0,
            vk::API_VERSION_1_1,
            vk::API_VERSION_1_2,
            vk::API_VERSION_1_3,
            v14,
        ];
        for v in [vk::API_VERSION_1_3, v14] {
            assert!(integer_dot_exposed(v, false));
            assert!(i8_dot_available(v, false, true, true), "core at {v:#x}");
        }
        assert!(!i8_dot_available(vk::API_VERSION_1_2, false, true, true));
        assert!(i8_dot_available(vk::API_VERSION_1_2, true, true, true));
        for v in versions {
            for ext in [false, true] {
                // Emulated or missing feature: refused at every version.
                assert!(!i8_dot_available(v, ext, true, false));
                assert!(!i8_dot_available(v, ext, false, true));
                assert_eq!(
                    i8_dot_available(v, ext, true, true),
                    integer_dot_exposed(v, ext)
                );
            }
        }
    }

    #[test]
    fn chain_support_gates_each_struct_by_core_version_or_extension() {
        let none = |_: &std::ffi::CStr| false;
        let only = |target: &'static std::ffi::CStr| move |name: &std::ffi::CStr| name == target;

        // Vulkan 1.0 with no extensions: nothing is exposed.
        let v10 = ChainSupport::from_device(vk::API_VERSION_1_0, &none);
        assert!(!v10.subgroup_props);
        assert!(!v10.storage_16bit);
        assert!(!v10.maintenance3);
        assert!(!v10.storage_8bit);
        assert!(!v10.shader_f16_int8);
        assert!(!v10.memory_model);
        assert!(!v10.bda);
        assert!(!v10.timeline_semaphore);
        assert!(!v10.host_query_reset);
        assert!(!v10.float_controls);
        assert!(!v10.subgroup_size_control);
        assert!(!v10.integer_dot);
        assert!(!v10.coopmat);

        // Vulkan 1.1 promotes 16bit storage, maintenance3, and subgroup props; 1.2/1.3 stay off.
        let v11 = ChainSupport::from_device(vk::API_VERSION_1_1, &none);
        assert!(v11.subgroup_props);
        assert!(v11.storage_16bit);
        assert!(v11.maintenance3);
        assert!(!v11.storage_8bit);
        assert!(!v11.shader_f16_int8);
        assert!(!v11.memory_model);
        assert!(!v11.bda);
        assert!(!v11.timeline_semaphore);
        assert!(!v11.host_query_reset);
        assert!(!v11.float_controls);
        assert!(!v11.subgroup_size_control);
        assert!(!v11.integer_dot);
        assert!(!v11.coopmat);

        // Vulkan 1.2 promotes 8bit storage, f16/int8, memory model, BDA, timeline, host query
        // reset, float controls; 1.3 (subgroup size control, integer dot) and coopmat stay off.
        let v12 = ChainSupport::from_device(vk::API_VERSION_1_2, &none);
        assert!(v12.storage_16bit);
        assert!(v12.storage_8bit);
        assert!(v12.shader_f16_int8);
        assert!(v12.memory_model);
        assert!(v12.bda);
        assert!(v12.timeline_semaphore);
        assert!(v12.host_query_reset);
        assert!(v12.float_controls);
        assert!(!v12.subgroup_size_control);
        assert!(!v12.integer_dot);
        assert!(!v12.coopmat);

        // Vulkan 1.3 promotes subgroup size control and integer dot; coopmat still needs its ext.
        let v13 = ChainSupport::from_device(vk::API_VERSION_1_3, &none);
        assert!(v13.subgroup_size_control);
        assert!(v13.integer_dot);
        assert!(!v13.coopmat);

        // Pre-core extensions enable ONLY their matching struct.
        assert!(
            ChainSupport::from_device(vk::API_VERSION_1_0, &only(c"VK_KHR_16bit_storage"))
                .storage_16bit
        );
        assert!(
            ChainSupport::from_device(vk::API_VERSION_1_1, &only(c"VK_KHR_8bit_storage"))
                .storage_8bit
        );
        assert!(
            ChainSupport::from_device(vk::API_VERSION_1_2, &only(c"VK_EXT_subgroup_size_control"))
                .subgroup_size_control
        );
        assert!(
            ChainSupport::from_device(vk::API_VERSION_1_3, &only(c"VK_KHR_cooperative_matrix"))
                .coopmat
        );
    }

    // ── tile selection ──────────────────────────────────────────────────────────────────────────

    #[test]
    fn coopmat_shape_selection() {
        let t16 = COOPMAT_TILE_16;
        let t8 = COOPMAT_TILE_8;
        // RADV/RDNA3 + NVIDIA: 16x16x16 always wins, opt-in or not.
        let radv = [t16];
        assert_eq!(select_coopmat_shape(radv, false), Some(t16));
        assert_eq!(select_coopmat_shape(radv, true), Some(t16));
        // A device listing both keeps the production shape even with the knob set.
        let both = [t8, t16];
        assert_eq!(select_coopmat_shape(both, false), Some(t16));
        assert_eq!(select_coopmat_shape(both, true), Some(t16));
        // Intel Arc (ANV): 8x8x16 only — dark unless the opt-in asks for it.
        let anv = [t8];
        assert_eq!(select_coopmat_shape(anv, false), None);
        assert_eq!(select_coopmat_shape(anv, true), Some(t8));
        // Nothing enumerated, and a shape no kernel exists for.
        assert_eq!(select_coopmat_shape([], false), None);
        assert_eq!(select_coopmat_shape([], true), None);
        assert_eq!(select_coopmat_shape([(32, 32, 16)], true), None);
    }

    #[test]
    fn gemm_cm8_selects_the_8x8_tile_only_on_an_8x8_only_device_that_pins_16() {
        let t16 = COOPMAT_TILE_16;
        let t8 = COOPMAT_TILE_8;
        // Arc A770 (ANV) enumerates 8x8x16 only, and its trust keeps only that tile.
        let trust = trust_of(&arc_a770_anv());
        let anv = || {
            [t8].into_iter()
                .filter(move |&s| coopmat_shape_trusted(trust, s))
        };
        assert_eq!(select_f16_coopmat_shape(anv(), true, true, true), Some(t8));
        assert_eq!(select_f16_coopmat_shape(anv(), false, true, true), None);
        // The `_cm8` builds need a pinnable subgroup of 16, and a masked tier stays dark.
        assert_eq!(select_f16_coopmat_shape(anv(), true, true, false), None);
        assert_eq!(select_f16_coopmat_shape(anv(), true, false, true), None);
        // A 16x16x16 device keeps the production tile whatever the parameter says.
        for shapes in [vec![t16], vec![t8, t16], vec![t16, t8]] {
            for cm8 in [false, true] {
                assert_eq!(
                    select_f16_coopmat_shape(shapes.clone(), cm8, true, true),
                    Some(t16),
                    "{shapes:?} cm8={cm8}"
                );
                assert_eq!(
                    select_f16_coopmat_shape(shapes.clone(), cm8, true, false),
                    Some(t16),
                    "{shapes:?} cm8={cm8}, no pin of 16"
                );
            }
        }
    }

    #[test]
    fn gemm_cm8_stays_on_only_where_it_engaged_and_says_why_otherwise() {
        let settle = |on: bool, tile| {
            let mut flag = on;
            let out = settle_gemm_cm8(&mut flag, tile);
            (flag, out)
        };
        // Not asked for: nothing to settle, whatever the tile.
        for tile in [None, Some(COOPMAT_TILE_8), Some(COOPMAT_TILE_16)] {
            assert_eq!(settle(false, tile), (false, Ok(false)), "{tile:?}");
        }
        // Asked for on the 8x8x16 tile: it engaged and stays on.
        assert_eq!(settle(true, Some(COOPMAT_TILE_8)), (true, Ok(true)));
        // Asked for where it cannot act: switched off, with the reason for the report.
        let (flag, out) = settle(true, Some(COOPMAT_TILE_16));
        assert!(!flag);
        assert!(out.is_err_and(|why| why.contains("16x16x16")), "{out:?}");
        let (flag, out) = settle(true, None);
        assert!(!flag);
        assert!(
            out.is_err_and(|why| why.contains("no usable 8x8x16")),
            "{out:?}"
        );
    }

    #[test]
    fn flash_sg_rows_stays_on_only_when_shuffle_and_vote_are_supported() {
        let settle = |on: bool, ops| {
            let mut flag = on;
            let out = settle_flash_sg_rows(&mut flag, ops);
            (flag, out)
        };
        let all = REQUIRED_SUBGROUP_OPS | FLASH_SG_SUBGROUP_OPS;
        let no_shuffle = all & !vk::SubgroupFeatureFlags::SHUFFLE;
        let no_vote = all & !vk::SubgroupFeatureFlags::VOTE;
        let empty = vk::SubgroupFeatureFlags::empty();
        // Not asked for: no-op and no report note, whatever the device supports.
        for ops in [
            all,
            FLASH_SG_SUBGROUP_OPS,
            REQUIRED_SUBGROUP_OPS,
            no_shuffle,
            no_vote,
            empty,
        ] {
            assert_eq!(settle(false, ops), (false, Ok(false)), "{ops:?}");
        }
        // Asked for with both shuffle and vote: stays on, no report note.
        assert_eq!(settle(true, all), (true, Ok(true)));
        assert_eq!(settle(true, FLASH_SG_SUBGROUP_OPS), (true, Ok(true)));
        // Missing shuffle, vote, or both: switched off with the exact report note.
        let want_err = Err("off: the device lacks subgroup shuffle or vote in compute shaders");
        for ops in [no_shuffle, no_vote, REQUIRED_SUBGROUP_OPS, empty] {
            assert_eq!(settle(true, ops), (false, want_err), "{ops:?}");
        }
    }

    #[test]
    fn flash_coopmat2_stays_on_only_with_coopmat2_and_f16_16x16x16_tile() {
        let settle = |on: bool, has_coopmat2: bool, tile| {
            let mut flag = on;
            let out = settle_flash_coopmat2(&mut flag, has_coopmat2, tile);
            (flag, out)
        };
        let tiles = [None, Some(COOPMAT_TILE_8), Some(COOPMAT_TILE_16)];
        // Not asked for: no-op and no report note across every device shape.
        for has_cm2 in [false, true] {
            for tile in tiles {
                assert_eq!(
                    settle(false, has_cm2, tile),
                    (false, Ok(false)),
                    "cm2={has_cm2} tile={tile:?}"
                );
            }
        }
        // Asked for with coopmat2 AND the 16x16x16 f16 tile: stays on, no report note.
        assert_eq!(settle(true, true, Some(COOPMAT_TILE_16)), (true, Ok(true)));
        // Missing coopmat2, missing f16 tile, or non-16x16x16 f16 tile: switched off with exact note.
        let want_err =
            Err("off: the device lacks VK_NV_cooperative_matrix2 or the 16x16x16 f16 coopmat tier");
        for (has_cm2, tile) in [
            (false, Some(COOPMAT_TILE_16)),
            (true, None),
            (true, Some(COOPMAT_TILE_8)),
            (false, None),
            (false, Some(COOPMAT_TILE_8)),
        ] {
            assert_eq!(
                settle(true, has_cm2, tile),
                (false, want_err),
                "cm2={has_cm2} tile={tile:?}"
            );
        }
    }

    #[test]
    fn gemm_f8cm_coopmat2_stays_on_only_with_coopmat2_and_f8_16x16x16_tile() {
        let settle = |on: bool, has_coopmat2: bool, tile| {
            let mut flag = on;
            let out = settle_gemm_f8cm_coopmat2(&mut flag, has_coopmat2, tile);
            (flag, out)
        };
        let tiles = [None, Some(COOPMAT_TILE_8), Some(COOPMAT_TILE_16)];
        // Not asked for: no-op and no report note across every device shape.
        for has_cm2 in [false, true] {
            for tile in tiles {
                assert_eq!(
                    settle(false, has_cm2, tile),
                    (false, Ok(false)),
                    "cm2={has_cm2} tile={tile:?}"
                );
            }
        }
        // Asked for with coopmat2 AND the 16x16x16 fp8 tile: stays on, no report note.
        assert_eq!(settle(true, true, Some(COOPMAT_TILE_16)), (true, Ok(true)));
        // Missing coopmat2, missing fp8 tile, or non-16x16x16 fp8 tile: switched off with exact note.
        let want_err =
            Err("off: the device lacks VK_NV_cooperative_matrix2 or the 16x16x16 fp8 coopmat tier");
        for (has_cm2, tile) in [
            (false, Some(COOPMAT_TILE_16)),
            (true, None),
            (true, Some(COOPMAT_TILE_8)),
            (false, None),
            (false, Some(COOPMAT_TILE_8)),
        ] {
            assert_eq!(
                settle(true, has_cm2, tile),
                (false, want_err),
                "cm2={has_cm2} tile={tile:?}"
            );
        }
    }

    // ── architecture bucketing ──────────────────────────────────────────────────────────────────

    /// This box: RX 7900 XTX on RADV. Every other synthetic device below is written against
    /// llama.cpp's probe, since no such hardware exists here.
    fn rdna3_radv() -> DeviceProbe {
        DeviceProbe {
            vendor_id: VENDOR_AMD,
            driver_id: vk::DriverId::MESA_RADV,
            driver_id_reported: true,
            integrated: false,
            subgroup_min: 32,
            subgroup_max: 64,
            device_id: 0x744c,
            wavefronts_per_simd: 16,
            has_amd_shader_core: true,
            // Both AMD sources agree on this box: the v1 PRODUCT and the v2 active count each came
            // back as the banner's `cores:96` when the other branch was disabled. The three v1
            // factors below are a synthetic factorisation of that measured product — the individual
            // fields were never read out, only their product.
            shader_engine_count: 6,
            shader_arrays_per_engine_count: 2,
            compute_units_per_shader_array: 8,
            has_amd_shader_core2: true,
            active_compute_unit_count: 96,
            has_integer_dot: true,
            dot4x8_signed_accelerated: true,
            dot4x8_mixed_accelerated: true,
            has_shader_float8: false,
            has_coopmat_ext: true,
            has_nv_sm_builtins: false,
            warps_per_sm: 0,
            sm_count: 0,
        }
    }

    fn arc_a770_anv() -> DeviceProbe {
        DeviceProbe {
            vendor_id: VENDOR_INTEL,
            driver_id: vk::DriverId::INTEL_OPEN_SOURCE_MESA,
            driver_id_reported: true,
            integrated: false,
            subgroup_min: 8,
            subgroup_max: 32,
            device_id: 0x56A0,
            wavefronts_per_simd: 0,
            has_amd_shader_core: false,
            shader_engine_count: 0,
            shader_arrays_per_engine_count: 0,
            compute_units_per_shader_array: 0,
            has_amd_shader_core2: false,
            active_compute_unit_count: 0,
            has_integer_dot: true,
            dot4x8_signed_accelerated: true,
            dot4x8_mixed_accelerated: false,
            has_shader_float8: false,
            has_coopmat_ext: true,
            has_nv_sm_builtins: false,
            warps_per_sm: 0,
            sm_count: 0,
        }
    }

    fn nvidia(warps: u32, coopmat: bool) -> DeviceProbe {
        DeviceProbe {
            vendor_id: VENDOR_NVIDIA,
            driver_id: vk::DriverId::NVIDIA_PROPRIETARY,
            driver_id_reported: true,
            integrated: false,
            subgroup_min: 32,
            subgroup_max: 32,
            device_id: 0x2684,
            wavefronts_per_simd: 0,
            has_amd_shader_core: false,
            shader_engine_count: 0,
            shader_arrays_per_engine_count: 0,
            compute_units_per_shader_array: 0,
            has_amd_shader_core2: false,
            active_compute_unit_count: 0,
            has_integer_dot: true,
            dot4x8_signed_accelerated: true,
            dot4x8_mixed_accelerated: true,
            has_shader_float8: false,
            has_coopmat_ext: coopmat,
            has_nv_sm_builtins: warps > 0,
            warps_per_sm: warps,
            sm_count: if warps > 0 { 128 } else { 0 },
        }
    }

    #[test]
    fn amd_architectures_split_on_wave_mode_and_dot_bits() {
        // RDNA3 (this box): dual wave mode + the mixed-signedness packed dot.
        assert_eq!(device_architecture(&rdna3_radv()), DeviceArch::AmdRdna3);
        // RDNA2: same wave mode, no mixed-signedness bit.
        let mut rdna2 = rdna3_radv();
        rdna2.dot4x8_mixed_accelerated = false;
        assert_eq!(device_architecture(&rdna2), DeviceArch::AmdRdna2);
        // RDNA1: 20 wavefronts/SIMD, checked BEFORE the dot bit.
        let mut rdna1 = rdna3_radv();
        rdna1.wavefronts_per_simd = 20;
        assert_eq!(device_architecture(&rdna1), DeviceArch::AmdRdna1);
        // GCN/CDNA: wave64 only.
        let mut gcn = rdna3_radv();
        gcn.subgroup_min = 64;
        assert_eq!(device_architecture(&gcn), DeviceArch::AmdGcn);
        // A missing probe extension must NOT be guessed at.
        let mut no_core = rdna3_radv();
        no_core.has_amd_shader_core = false;
        assert_eq!(device_architecture(&no_core), DeviceArch::Other);
        let mut no_dot = rdna3_radv();
        no_dot.has_integer_dot = false;
        assert_eq!(device_architecture(&no_dot), DeviceArch::Other);
        let mut no_sgctl = rdna3_radv();
        no_sgctl.subgroup_min = 0;
        no_sgctl.subgroup_max = 0;
        assert_eq!(device_architecture(&no_sgctl), DeviceArch::Other);
    }

    /// An RX 9060 XT (GFX1200): RDNA's wave mode, the mixed-signedness dot bit RDNA3 also sets,
    /// and `VK_EXT_shader_float8`, which RADV and AMD's Windows driver both advertise on it.
    fn rdna4() -> DeviceProbe {
        DeviceProbe {
            device_id: 0x7590,
            has_shader_float8: true,
            ..rdna3_radv()
        }
    }

    #[test]
    fn float8_separates_rdna4_from_rdna3() {
        assert_eq!(device_architecture(&rdna4()), DeviceArch::AmdRdna4);
        let mut no_f8 = rdna4();
        no_f8.has_shader_float8 = false;
        assert_eq!(device_architecture(&no_f8), DeviceArch::AmdRdna3);
        // Float8 decides on its own: the mixed-signedness dot bit is not needed for RDNA4.
        let mut no_mixed = rdna4();
        no_mixed.dot4x8_mixed_accelerated = false;
        assert_eq!(device_architecture(&no_mixed), DeviceArch::AmdRdna4);
        // RDNA1's wavefront count is checked before float8, as upstream orders it.
        let mut rdna1 = rdna4();
        rdna1.wavefronts_per_simd = 20;
        assert_eq!(device_architecture(&rdna1), DeviceArch::AmdRdna1);
        // Float8 alone is not RDNA without RDNA's wave mode.
        let mut gcn = rdna4();
        gcn.subgroup_min = 64;
        assert_eq!(device_architecture(&gcn), DeviceArch::AmdGcn);
    }

    #[test]
    fn intel_architectures_split_on_simd_width() {
        assert_eq!(device_architecture(&arc_a770_anv()), DeviceArch::IntelXe1);
        let mut xe2 = arc_a770_anv();
        xe2.subgroup_min = 16;
        assert_eq!(device_architecture(&xe2), DeviceArch::IntelXe2);
        // SIMD8 without the signed packed-dot acceleration is not identified as Xe1.
        let mut odd = arc_a770_anv();
        odd.dot4x8_signed_accelerated = false;
        assert_eq!(device_architecture(&odd), DeviceArch::Other);
    }

    #[test]
    fn nvidia_architectures_split_by_generation() {
        let with_id = |device_id: u32, warps: u32, coopmat: bool| DeviceProbe {
            device_id,
            ..nvidia(warps, coopmat)
        };
        // Pre-Turing and tensor-core-less Turing dies (MX550, TU117 0x1F9F) are identified by the
        // ABSENCE of VK_KHR_cooperative_matrix before any PCI ID lookup.
        assert_eq!(
            device_architecture(&with_id(0x1B06, 0, false)),
            DeviceArch::NvidiaPreTuring
        );
        assert_eq!(
            device_architecture(&with_id(0x1F9F, 32, false)),
            DeviceArch::NvidiaPreTuring
        );
        // Turing: RTX 2080 Ti (0x1E07, 32 warps/SM), and Turing even without VK_NV_shader_sm_builtins.
        assert_eq!(
            device_architecture(&with_id(0x1E07, 32, true)),
            DeviceArch::NvidiaTuring
        );
        let mut turing_no_builtins = with_id(0x1E07, 32, true);
        turing_no_builtins.has_nv_sm_builtins = false;
        assert_eq!(
            device_architecture(&turing_no_builtins),
            DeviceArch::NvidiaTuring
        );
        // Ampere: RTX 3090 (GA102 0x2204, 48 warps/SM) and A100 (GA100 0x20B0, 64 warps/SM).
        assert_eq!(
            device_architecture(&with_id(0x2204, 48, true)),
            DeviceArch::NvidiaAmpere
        );
        assert_eq!(
            device_architecture(&with_id(0x20B0, 64, true)),
            DeviceArch::NvidiaAmpere
        );
        // Ada Lovelace: RTX 4090 (AD102 0x2684) and L40S (AD102 0x26B9).
        assert_eq!(
            device_architecture(&with_id(0x2684, 48, true)),
            DeviceArch::NvidiaAda
        );
        assert_eq!(
            device_architecture(&with_id(0x26B9, 48, true)),
            DeviceArch::NvidiaAda
        );
        // Blackwell: RTX 5090 (GB202 0x2B85) and B200 (GB100 0x2901).
        assert_eq!(
            device_architecture(&with_id(0x2B85, 48, true)),
            DeviceArch::NvidiaBlackwell
        );
        assert_eq!(
            device_architecture(&with_id(0x2901, 64, true)),
            DeviceArch::NvidiaBlackwell
        );
        // Unrecognized post-Turing PCI IDs (e.g. unknown 0x0 or Hopper 0x2330) stay Other.
        assert_eq!(
            device_architecture(&with_id(0x0, 48, true)),
            DeviceArch::Other
        );
        assert_eq!(
            device_architecture(&with_id(0x2330, 64, true)),
            DeviceArch::Other
        );
    }

    // ── shader core count ───────────────────────────────────────────────────────────────────────

    #[test]
    fn shader_core_count_per_vendor() {
        // (probe, expected count, what the case is)
        let mut amd_v1_only = rdna3_radv();
        amd_v1_only.has_amd_shader_core2 = false;
        amd_v1_only.active_compute_unit_count = 0;
        let mut amd_harvested = rdna3_radv();
        amd_harvested.active_compute_unit_count = 84; // v2 reports the harvested part, v1 the array
        let mut amd_none = rdna3_radv();
        amd_none.has_amd_shader_core = false;
        amd_none.has_amd_shader_core2 = false;
        amd_none.active_compute_unit_count = 0;
        let mut nv_no_builtins = nvidia(48, true);
        nv_no_builtins.has_nv_sm_builtins = false;
        let mut intel_unlisted = arc_a770_anv();
        intel_unlisted.device_id = 0xDEAD;
        let mut intel_b580 = arc_a770_anv();
        intel_b580.device_id = 0xE20B;
        let cases = [
            (rdna3_radv(), 96, "AMD with both extensions prefers v2"),
            (amd_v1_only, 96, "AMD v1 product is the fallback infr keeps"),
            (
                amd_harvested,
                84,
                "v2's active count wins over the v1 product",
            ),
            (amd_none, 0, "AMD with neither extension is unknown"),
            (nvidia(48, true), 128, "NVIDIA shaderSMCount"),
            (nv_no_builtins, 0, "NVIDIA without the extension is unknown"),
            (arc_a770_anv(), 32, "Intel A770 from the transcribed table"),
            (intel_b580, 20, "Intel B580 from the transcribed table"),
            (intel_unlisted, 0, "an Intel id upstream does not list"),
            (DeviceProbe::default(), 0, "a device that reported nothing"),
        ];
        for (probe, want, why) in cases {
            assert_eq!(shader_core_count(&probe), want, "{why}");
        }
    }

    #[test]
    fn intel_core_table_matches_upstream() {
        // The full transcription of `ggml_vk_intel_shader_core_count`, re-stated here so a typo in
        // either copy fails rather than silently mis-sizing an Intel part. Ids upstream groups on a
        // shared `return` are listed individually.
        let upstream = [
            (0x56A6u32, 6u32),
            (0x5693, 8),
            (0x56A5, 8),
            (0x56B1, 8),
            (0x5697, 12),
            (0x5692, 16),
            (0x56B3, 16),
            (0x56A2, 24),
            (0x5691, 28),
            (0x56A1, 28),
            (0x56A0, 32),
            (0x5690, 32),
            (0xE212, 16),
            (0xE20C, 18),
            (0xE20B, 20),
            (0xE211, 20),
            (0xB080, 12),
        ];
        for (id, want) in upstream {
            assert_eq!(intel_shader_core_count(id), want, "device id {id:#06x}");
        }
        // Anything not in the table is UNKNOWN, never a nearby part's count.
        for id in [0u32, 0x56A7, 0xE20D, 0xFFFF] {
            assert_eq!(intel_shader_core_count(id), 0, "device id {id:#06x}");
        }
        // …and the table is only consulted for Intel: an AMD part whose deviceID happens to collide
        // with an Arc id must not pick up its count.
        let mut collide = rdna3_radv();
        collide.device_id = 0x56A0;
        collide.has_amd_shader_core = false;
        collide.has_amd_shader_core2 = false;
        collide.active_compute_unit_count = 0;
        assert_eq!(shader_core_count(&collide), 0);
    }

    // ── coopmat trust (the two lying drivers) ───────────────────────────────────────────────────

    fn trust_of(p: &DeviceProbe) -> CoopmatTrust {
        coopmat_trust(p, device_architecture(p))
    }

    #[test]
    fn radv_and_nvidia_are_believed() {
        // This box, and the vendor with no rule at all: enumeration is authoritative.
        assert_eq!(trust_of(&rdna3_radv()), CoopmatTrust::Enumerated);
        let mut rdna2_radv = rdna3_radv();
        rdna2_radv.dot4x8_mixed_accelerated = false;
        assert_eq!(
            trust_of(&rdna2_radv),
            CoopmatTrust::Enumerated,
            "RADV is trusted on ANY architecture — the AMD rule is about the proprietary drivers"
        );
        assert_eq!(trust_of(&nvidia(48, true)), CoopmatTrust::Enumerated);
        assert_eq!(trust_of(&nvidia(32, true)), CoopmatTrust::Enumerated);
        // A device that never reported a driverID is believed (ash's DriverId default is
        // AMD_PROPRIETARY, so an "unreported" id must never be read as one).
        let mut unreported = rdna3_radv();
        unreported.driver_id = vk::DriverId::AMD_PROPRIETARY;
        unreported.driver_id_reported = false;
        unreported.dot4x8_mixed_accelerated = false; // i.e. RDNA2, which the rule would refuse
        assert_eq!(trust_of(&unreported), CoopmatTrust::Enumerated);
    }

    #[test]
    fn amd_proprietary_drivers_are_believed_only_on_rdna3_or_newer() {
        for driver in [vk::DriverId::AMD_PROPRIETARY, vk::DriverId::AMD_OPEN_SOURCE] {
            let mut rdna3 = rdna3_radv();
            rdna3.driver_id = driver;
            assert_eq!(
                trust_of(&rdna3),
                CoopmatTrust::Enumerated,
                "{driver:?} on RDNA3 is believed"
            );
            let mut rdna4 = rdna4();
            rdna4.driver_id = driver;
            assert_eq!(
                trust_of(&rdna4),
                CoopmatTrust::Enumerated,
                "{driver:?} on RDNA4 is believed: it is newer than RDNA3, not older"
            );
            // RDNA2 / RDNA1 / GCN / unidentified: the driver claims a unit the part lacks.
            let mut rdna2 = rdna3;
            rdna2.dot4x8_mixed_accelerated = false;
            let mut rdna1 = rdna3;
            rdna1.wavefronts_per_simd = 20;
            let mut gcn = rdna3;
            gcn.subgroup_min = 64;
            let mut unknown = rdna3;
            unknown.has_amd_shader_core = false;
            for p in [rdna2, rdna1, gcn, unknown] {
                assert!(
                    matches!(trust_of(&p), CoopmatTrust::Refused(_)),
                    "{driver:?} on {:?} must be refused",
                    device_architecture(&p)
                );
            }
        }
    }

    #[test]
    fn intel_pre_xe2_keeps_only_the_opt_in_tile() {
        // Arc A770 (discrete Xe1, ANV): the 16x16x16 tier is refused BY RULE. It already never
        // engaged here because A770 enumerates 8x8x16 only — this is what closes the hole for an
        // Arc part that DOES enumerate 16x16x16.
        let a770 = arc_a770_anv();
        let trust = trust_of(&a770);
        assert!(matches!(trust, CoopmatTrust::Tile8Only(_)), "{trust:?}");
        assert!(!coopmat_shape_trusted(trust, COOPMAT_TILE_16));
        assert!(coopmat_shape_trusted(trust, COOPMAT_TILE_8));
        // Xe2 (Battlemage) is trusted with everything it enumerates.
        let mut xe2 = arc_a770_anv();
        xe2.subgroup_min = 16;
        assert_eq!(trust_of(&xe2), CoopmatTrust::Enumerated);
        // An INTEGRATED Xe1 on the Windows proprietary driver is upstream's one exception…
        let mut xe1_win = arc_a770_anv();
        xe1_win.integrated = true;
        xe1_win.driver_id = vk::DriverId::INTEL_PROPRIETARY_WINDOWS;
        assert_eq!(trust_of(&xe1_win), CoopmatTrust::Enumerated);
        // …and it needs BOTH halves: integrated on Mesa, or discrete on Windows, stays refused.
        let mut xe1_mesa_igpu = xe1_win;
        xe1_mesa_igpu.driver_id = vk::DriverId::INTEL_OPEN_SOURCE_MESA;
        assert!(matches!(
            trust_of(&xe1_mesa_igpu),
            CoopmatTrust::Tile8Only(_)
        ));
        let mut xe1_win_dgpu = xe1_win;
        xe1_win_dgpu.integrated = false;
        assert!(matches!(
            trust_of(&xe1_win_dgpu),
            CoopmatTrust::Tile8Only(_)
        ));
    }

    #[test]
    fn trust_filters_the_shape_list_selection_sees() {
        // The filter is how a refusal reaches the tile picker: a refused device's enumeration is
        // emptied, so `select_coopmat_shape` returns None with no special case of its own.
        let refused = CoopmatTrust::Refused("test");
        let shapes = [COOPMAT_TILE_16, COOPMAT_TILE_8];
        let keep = |t| {
            shapes
                .into_iter()
                .filter(move |&s| coopmat_shape_trusted(t, s))
        };
        assert_eq!(select_coopmat_shape(keep(refused), true), None);
        assert_eq!(select_coopmat_shape(keep(refused), false), None);
        let tile8 = CoopmatTrust::Tile8Only("test");
        assert_eq!(
            select_coopmat_shape(keep(tile8), true),
            Some(COOPMAT_TILE_8)
        );
        assert_eq!(select_coopmat_shape(keep(tile8), false), None);
        assert_eq!(
            select_coopmat_shape(keep(CoopmatTrust::Enumerated), false),
            Some(COOPMAT_TILE_16)
        );
    }

    // ── coopmat2 gate ───────────────────────────────────────────────────────────────────────────

    fn flex(
        invocations: u32,
        (m, n, k): (u32, u32, u32),
        acc: vk::ComponentTypeKHR,
    ) -> FlexibleDimension {
        FlexibleDimension {
            m_granularity: m,
            n_granularity: n,
            k_granularity: k,
            a_type: vk::ComponentTypeKHR::FLOAT16,
            b_type: vk::ComponentTypeKHR::FLOAT16,
            c_type: acc,
            result_type: acc,
            saturating_accumulation: false,
            scope: vk::ScopeKHR::WORKGROUP,
            workgroup_invocations: invocations,
        }
    }

    /// A synthetic device that satisfies upstream's gate exactly. No hardware here produces this —
    /// it is the shape the gate is written against, not one that was observed.
    fn coopmat2_ok() -> Coopmat2Probe {
        Coopmat2Probe {
            has_ext: true,
            workgroup_scope: true,
            flexible_dimensions: true,
            reductions: true,
            conversions: true,
            per_element_operations: true,
            tensor_addressing: true,
            block_loads: true,
            buffer_device_address: true,
            flexible_dimensions_max_dimension: 512,
            flexible_dimensions_reported: true,
            flexible_dimensions_list: vec![
                flex(128, (32, 16, 16), vk::ComponentTypeKHR::FLOAT16),
                flex(128, (32, 16, 16), vk::ComponentTypeKHR::FLOAT32),
                flex(256, (32, 32, 16), vk::ComponentTypeKHR::FLOAT16),
                flex(256, (32, 32, 16), vk::ComponentTypeKHR::FLOAT32),
            ],
        }
    }

    #[test]
    fn coopmat2_gate_accepts_a_device_meeting_every_requirement() {
        assert_eq!(check_coopmat2_support(&coopmat2_ok()), Ok(()));
        // Finer granularity than required is still a pass (the value is a minimum STEP), and extra
        // rows the gate does not care about are ignored.
        let mut finer = coopmat2_ok();
        for d in &mut finer.flexible_dimensions_list {
            d.m_granularity = 16;
            d.n_granularity = 8;
            d.k_granularity = 8;
        }
        finer
            .flexible_dimensions_list
            .push(flex(64, (8, 8, 8), vk::ComponentTypeKHR::FLOAT64));
        finer.flexible_dimensions_max_dimension = 4096;
        assert_eq!(check_coopmat2_support(&finer), Ok(()));
    }

    #[test]
    fn coopmat2_gate_refuses_the_extension_string_alone() {
        // The case the gate exists for: the extension is advertised, so a string check would say
        // yes, and one required feature is off.
        for (name, clear) in [
            (
                "cooperativeMatrixWorkgroupScope",
                (|p: &mut Coopmat2Probe| p.workgroup_scope = false) as fn(&mut Coopmat2Probe),
            ),
            ("cooperativeMatrixFlexibleDimensions", |p| {
                p.flexible_dimensions = false
            }),
            ("cooperativeMatrixReductions", |p| p.reductions = false),
            ("cooperativeMatrixConversions", |p| p.conversions = false),
            ("cooperativeMatrixPerElementOperations", |p| {
                p.per_element_operations = false
            }),
            ("cooperativeMatrixTensorAddressing", |p| {
                p.tensor_addressing = false
            }),
            ("cooperativeMatrixBlockLoads", |p| p.block_loads = false),
            ("bufferDeviceAddress", |p| p.buffer_device_address = false),
        ] {
            let mut p = coopmat2_ok();
            clear(&mut p);
            let err =
                check_coopmat2_support(&p).expect_err(&format!("{name} cleared must be refused"));
            assert!(err.contains(name), "{err}");
        }
    }

    #[test]
    fn coopmat2_gate_fails_closed_on_anything_unknown() {
        // No extension at all.
        assert!(check_coopmat2_support(&Coopmat2Probe::default()).is_err());
        // The shape list could not be queried: UNKNOWN must not read as "the shapes are fine".
        let mut unqueried = coopmat2_ok();
        unqueried.flexible_dimensions_reported = false;
        let err = check_coopmat2_support(&unqueried).unwrap_err();
        assert!(err.contains("unknown"), "{err}");
        // Reported, but empty — same verdict by a different route.
        let mut empty = coopmat2_ok();
        empty.flexible_dimensions_list.clear();
        assert!(check_coopmat2_support(&empty).is_err());
        // A device that reported no maxDimension (the struct default) is below the floor.
        let mut no_dim = coopmat2_ok();
        no_dim.flexible_dimensions_max_dimension = 0;
        assert!(check_coopmat2_support(&no_dim).is_err());
        let mut small_dim = coopmat2_ok();
        small_dim.flexible_dimensions_max_dimension = COOPMAT2_MIN_MAX_DIMENSION - 1;
        assert!(check_coopmat2_support(&small_dim).is_err());
    }

    #[test]
    fn coopmat2_gate_requires_every_tile_shape() {
        // Drop each of the four required rows in turn.
        for drop in 0..4usize {
            let mut p = coopmat2_ok();
            p.flexible_dimensions_list.remove(drop);
            assert!(
                check_coopmat2_support(&p).is_err(),
                "row {drop} removed must refuse"
            );
        }
        // Present at the right workgroup size but too COARSE a granularity: 256-invocation rows
        // need N <= 32, and a device offering only 64 cannot build the tile.
        let mut coarse = coopmat2_ok();
        for d in &mut coarse.flexible_dimensions_list {
            if d.workgroup_invocations == 256 {
                d.n_granularity = 64;
            }
        }
        assert!(check_coopmat2_support(&coarse).is_err());
        // Right shapes, wrong scope — coopmat2's whole point is workgroup scope.
        let mut subgroup = coopmat2_ok();
        for d in &mut subgroup.flexible_dimensions_list {
            d.scope = vk::ScopeKHR::SUBGROUP;
        }
        assert!(check_coopmat2_support(&subgroup).is_err());
        // Saturating accumulation is a different operation and upstream excludes it explicitly.
        let mut saturating = coopmat2_ok();
        for d in &mut saturating.flexible_dimensions_list {
            d.saturating_accumulation = true;
        }
        assert!(check_coopmat2_support(&saturating).is_err());
        // bf16 inputs do not substitute for the required fp16 ones.
        let mut bf16 = coopmat2_ok();
        for d in &mut bf16.flexible_dimensions_list {
            d.a_type = vk::ComponentTypeKHR::from_raw(1_000_141_000);
            d.b_type = vk::ComponentTypeKHR::from_raw(1_000_141_000);
        }
        assert!(check_coopmat2_support(&bf16).is_err());
    }

    // ── int8 coopmat fragment layout ────────────────────────────────────────────────────────────

    /// Replay what the probe shader does on a device whose TRUE accumulator layout is `truth`:
    /// every lane writes each component it holds, raw, to its own slot.
    /// `truth(lane, i) -> (row, col)` is the device's real fragment layout.
    fn simulate_probe(truth: impl Fn(usize, usize) -> (usize, usize)) -> Vec<i32> {
        let mut out = vec![0i32; FRAG_PROBE_WORDS];
        out[0] = FRAG_ELEMS_PER_LANE;
        out[1] = FRAG_SUBGROUP;
        let per_lane = FRAG_ELEMS_PER_LANE as usize;
        for lane in 0..FRAG_SUBGROUP as usize {
            for i in 0..per_lane {
                let (row, col) = truth(lane, i);
                out[FRAG_PROBE_HEADER + lane * per_lane + i] = frag_probe_expected(row, col);
            }
        }
        out
    }

    /// RADV and the AMD proprietary driver on RDNA3.
    fn rdna3_layout(lane: usize, i: usize) -> (usize, usize) {
        (2 * i + (lane >> 4), lane & 15)
    }

    /// The RX 9060 XT (gfx1200) under Mesa RADV 25.3.5, as the probe read it back before it wrote
    /// raw components: each lane's `csub[i]` stored at the RDNA3 position `(2*i + (lane>>4),
    /// lane&15)`, one probed row per line. The AMD proprietary driver refused that probe at the
    /// same element.
    const RX9060XT_RADV_READBACK: &str = "\
        I8CM_READBACK row  0: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16\n\
        I8CM_READBACK row  1: 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144\n\
        I8CM_READBACK row  2: 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32\n\
        I8CM_READBACK row  3: 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160\n\
        I8CM_READBACK row  4: 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48\n\
        I8CM_READBACK row  5: 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 176\n\
        I8CM_READBACK row  6: 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64\n\
        I8CM_READBACK row  7: 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191 192\n\
        I8CM_READBACK row  8: 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80\n\
        I8CM_READBACK row  9: 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208\n\
        I8CM_READBACK row 10: 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96\n\
        I8CM_READBACK row 11: 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223 224\n\
        I8CM_READBACK row 12: 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112\n\
        I8CM_READBACK row 13: 225 226 227 228 229 230 231 232 233 234 235 236 237 238 239 240\n\
        I8CM_READBACK row 14: 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128\n\
        I8CM_READBACK row 15: 241 242 243 244 245 246 247 248 249 250 251 252 253 254 255 256\n";

    /// That readback, turned back into the raw component form the probe writes now: component
    /// `i` of `lane` is the value the old probe stored at `(2*i + (lane>>4), lane&15)`.
    fn rx9060xt_radv_raw() -> Vec<i32> {
        let probed: Vec<Vec<i32>> = RX9060XT_RADV_READBACK
            .lines()
            .map(|l| {
                let (_, vals) = l.split_once(':').expect("a row line");
                vals.split_whitespace()
                    .map(|v| v.parse().expect("an integer"))
                    .collect()
            })
            .collect();
        assert_eq!(probed.len(), 16);
        assert!(probed.iter().all(|r| r.len() == 16));
        let mut out = vec![0i32; FRAG_PROBE_WORDS];
        out[0] = FRAG_ELEMS_PER_LANE;
        out[1] = FRAG_SUBGROUP;
        let per_lane = FRAG_ELEMS_PER_LANE as usize;
        for lane in 0..FRAG_SUBGROUP as usize {
            for i in 0..per_lane {
                let (r, c) = rdna3_layout(lane, i);
                out[FRAG_PROBE_HEADER + lane * per_lane + i] = probed[r][c];
            }
        }
        out
    }

    #[test]
    fn layout_check_names_rdna3() {
        assert_eq!(
            check_i8_coopmat_layout(&simulate_probe(rdna3_layout)),
            Ok(I8cmLayout::Rdna3Interleaved)
        );
    }

    #[test]
    fn layout_check_names_the_gfx12_readback() {
        assert_eq!(
            check_i8_coopmat_layout(&rx9060xt_radv_raw()),
            Ok(I8cmLayout::Gfx12Blocked)
        );
        let gfx12 = |lane: usize, i: usize| (8 * (lane >> 4) + i, lane & 15);
        assert_eq!(simulate_probe(gfx12), rx9060xt_radv_raw());
    }

    /// The two definitions of the row macro `name` in `src`, `(gfx12, default)`: the `#define`
    /// lines under `#ifdef I8CM_GFX12` and under its `#else`. Each is `(parameters, body)`, the
    /// body with its whitespace removed.
    fn frag_row_macro(src: &str, name: &str) -> [(Vec<String>, String); 2] {
        let lines: Vec<&str> = src.lines().map(str::trim).collect();
        let start = lines
            .iter()
            .position(|l| *l == "#ifdef I8CM_GFX12")
            .expect("an #ifdef I8CM_GFX12 block");
        let block = &lines[start..];
        let at = |end: &str| block.iter().position(|l| *l == end).expect(end);
        let (else_at, end_at) = (at("#else"), at("#endif"));
        let def = |part: &[&str]| {
            let prefix = format!("#define {name}(");
            let line = part
                .iter()
                .find(|l| l.starts_with(&prefix))
                .unwrap_or_else(|| panic!("no `#define {name}` in the branch"));
            let rest = &line[prefix.len()..];
            let close = rest.find(')').expect("a parameter list");
            let params = rest[..close]
                .split(',')
                .map(|p| p.trim().to_string())
                .collect();
            let body: String = rest[close + 1..].split_whitespace().collect();
            (params, body)
        };
        [def(&block[1..else_at]), def(&block[else_at + 1..end_at])]
    }

    /// Evaluate a macro body of unsigned literals (`8u`), parameters, `+`, `*` and parentheses,
    /// with `args` bound to the parameters.
    fn eval_frag_row(body: &str, params: &[String], args: &[usize]) -> usize {
        fn sum(s: &[u8], p: &mut usize, env: &dyn Fn(&str) -> usize) -> usize {
            let mut v = product(s, p, env);
            while *p < s.len() && s[*p] == b'+' {
                *p += 1;
                v += product(s, p, env);
            }
            v
        }
        fn product(s: &[u8], p: &mut usize, env: &dyn Fn(&str) -> usize) -> usize {
            let mut v = atom(s, p, env);
            while *p < s.len() && s[*p] == b'*' {
                *p += 1;
                v *= atom(s, p, env);
            }
            v
        }
        fn atom(s: &[u8], p: &mut usize, env: &dyn Fn(&str) -> usize) -> usize {
            if s[*p] == b'(' {
                *p += 1;
                let v = sum(s, p, env);
                assert_eq!(s[*p], b')', "unbalanced macro body");
                *p += 1;
                return v;
            }
            let start = *p;
            while *p < s.len() && (s[*p].is_ascii_alphanumeric() || s[*p] == b'_') {
                *p += 1;
            }
            let tok = std::str::from_utf8(&s[start..*p]).unwrap();
            assert!(
                !tok.is_empty(),
                "unexpected `{}` in a macro body",
                s[*p] as char
            );
            match tok.strip_suffix('u').and_then(|n| n.parse().ok()) {
                Some(n) => n,
                None => env(tok),
            }
        }
        let env = |name: &str| {
            let k = params
                .iter()
                .position(|p| p == name)
                .unwrap_or_else(|| panic!("`{name}` is no macro parameter"));
            args[k]
        };
        let s = body.as_bytes();
        let mut p = 0;
        let v = sum(s, &mut p, &env);
        assert_eq!(p, s.len(), "trailing text in macro body `{body}`");
        v
    }

    #[test]
    fn layout_element_matches_the_shaders() {
        // The row macros the two GEMMs index their accumulator with, per build, must give the row
        // `I8cmLayout::element` gives: the probe's answer only picks the right build if the build
        // reads the layout the probe named.
        let q8_0 = include_str!("../shaders/native_gemm_i8cm_q8_0.comp");
        let kq = include_str!("../shaders/native_gemm_i8cm_kq.comp");
        let [q8_gfx12, q8_rdna3] = frag_row_macro(q8_0, "FRAG_ROW");
        let [kq_gfx12, kq_rdna3] = frag_row_macro(kq, "FRAG_ROW_AT");
        for (layout, (q8_params, q8_body), (kq_params, kq_body)) in [
            (I8cmLayout::Gfx12Blocked, &q8_gfx12, &kq_gfx12),
            (I8cmLayout::Rdna3Interleaved, &q8_rdna3, &kq_rdna3),
        ] {
            for lane in 0..32 {
                for i in 0..8 {
                    let (row, col) = layout.element(lane, i);
                    assert_eq!(col, lane & 15);
                    let h = lane >> 4;
                    assert_eq!(
                        eval_frag_row(q8_body, q8_params, &[i, h]),
                        row,
                        "native_gemm_i8cm_q8_0.comp FRAG_ROW `{q8_body}` for {layout:?}"
                    );
                    // FRAG_ROW_AT(base, e, h) counts from fragment row `base`.
                    assert_eq!(
                        eval_frag_row(kq_body, kq_params, &[48, i, h]),
                        48 + row,
                        "native_gemm_i8cm_kq.comp FRAG_ROW_AT `{kq_body}` for {layout:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn layout_check_refuses_an_unknown_layout() {
        // The lane indexes the row and `i` the column block.
        let transposed = |lane: usize, i: usize| (lane & 15, 2 * i + (lane >> 4));
        let err = check_i8_coopmat_layout(&simulate_probe(transposed)).unwrap_err();
        assert!(err.contains("no int8 coopmat GEMM build"), "{err}");
        // The halves swapped: every column right, the rows a permutation neither build reads.
        let swapped = |lane: usize, i: usize| (2 * i + 1 - (lane >> 4), lane & 15);
        assert!(check_i8_coopmat_layout(&simulate_probe(swapped)).is_err());
        // One pair of components exchanged in an otherwise RDNA3 map.
        let mut one_off = simulate_probe(rdna3_layout);
        one_off.swap(FRAG_PROBE_HEADER + 3, FRAG_PROBE_HEADER + 4);
        let err = check_i8_coopmat_layout(&one_off).unwrap_err();
        assert!(err.contains("lane 0 accumulator element 3"), "{err}");
        assert!(err.contains("RDNA3"), "{err}");
        // A value outside the product: a wrong multiply, not a layout.
        let mut wrong = simulate_probe(rdna3_layout);
        wrong[FRAG_PROBE_HEADER + 9] = 999;
        assert!(check_i8_coopmat_layout(&wrong)
            .unwrap_err()
            .contains("no element"));
        // The all-zero buffer a never-dispatched probe leaves behind, and a valid header over
        // components nobody wrote.
        assert!(check_i8_coopmat_layout(&vec![0i32; FRAG_PROBE_WORDS]).is_err());
        let mut unwritten = vec![0i32; FRAG_PROBE_WORDS];
        unwritten[0] = FRAG_ELEMS_PER_LANE;
        unwritten[1] = FRAG_SUBGROUP;
        assert!(check_i8_coopmat_layout(&unwritten)
            .unwrap_err()
            .contains("never written"));
    }

    #[test]
    fn layout_check_refuses_a_header_mismatch() {
        // A device that hands each lane a different element COUNT, or ran at another width.
        for layout in [
            rdna3_layout as fn(usize, usize) -> (usize, usize),
            |l, i| (8 * (l >> 4) + i, l & 15),
        ] {
            let mut short = simulate_probe(layout);
            short[0] = 4;
            assert!(check_i8_coopmat_layout(&short)
                .unwrap_err()
                .contains("elements"));
            let mut wide = simulate_probe(layout);
            wide[1] = 64;
            assert!(check_i8_coopmat_layout(&wide)
                .unwrap_err()
                .contains("subgroup size"));
        }
        // A truncated readback is a failure, not a panic.
        assert!(check_i8_coopmat_layout(&[]).is_err());
        assert!(
            check_i8_coopmat_layout(&simulate_probe(rdna3_layout)[..FRAG_PROBE_WORDS - 1])
                .unwrap_err()
                .contains("words")
        );
    }

    #[test]
    fn probe_inputs_multiply_to_the_expected_product() {
        // The host-side known answer, computed from the actual buffers the probe uploads: if this
        // and the shader ever disagree about A/B, every device would "fail" the layout check.
        let (a, b) = frag_probe_inputs();
        for r in 0..16usize {
            for c in 0..16usize {
                let mut sum = 0i32;
                for k in 0..16usize {
                    sum += a[r * 16 + k] as i32 * b[c * 16 + k] as i32;
                }
                assert_eq!(sum, frag_probe_expected(r, c), "C[{r}][{c}]");
            }
        }
        // Distinct and non-zero is what makes a scrambled layout detectable (see the doc).
        let mut seen = std::collections::HashSet::new();
        for r in 0..16usize {
            for c in 0..16usize {
                let v = frag_probe_expected(r, c);
                assert_ne!(v, 0);
                assert!(seen.insert(v), "duplicate product element {v}");
            }
        }
    }

    // ── limits ──────────────────────────────────────────────────────────────────────────────────

    /// The Vulkan floors (128 invocations, 128 wide in x and y, 64 in z), against the widest
    /// workgroup here: a device at the floor must refuse it by name, one with room must not.
    #[test]
    fn workgroup_size_is_checked_per_axis_and_in_total() {
        let floor = KernelLimits {
            push_constants: 128,
            workgroup_invocations: 128,
            workgroup_size: [128, 128, 64],
            workgroup_count_x: 65_535,
        };
        let desktop = KernelLimits {
            workgroup_invocations: 1024,
            workgroup_size: [1024, 1024, 1024],
            ..floor
        };
        assert_eq!(check_workgroup_size("k", [128, 1, 1], &floor), Ok(()));
        assert_eq!(check_workgroup_size("k", [1024, 1, 1], &desktop), Ok(()));
        let err = check_workgroup_size("rmsnorm_wide", [1024, 1, 1], &floor).unwrap_err();
        assert!(
            err.contains("rmsnorm_wide") && err.contains("maxComputeWorkGroupSize[x]"),
            "{err}"
        );
        let err = check_workgroup_size("k", [64, 4, 1], &floor).unwrap_err();
        assert!(err.contains("maxComputeWorkGroupInvocations"), "{err}");
        let err = check_workgroup_size("k", [1, 1, 128], &floor).unwrap_err();
        assert!(err.contains("maxComputeWorkGroupSize[z]"), "{err}");
    }

    #[test]
    fn push_constant_check_refuses_only_an_oversize_block() {
        // The Vulkan-guaranteed floor, which is what every kernel here was sized against.
        assert_eq!(check_push_constant_size("k", 128, 128), Ok(()));
        assert_eq!(check_push_constant_size("k", 0, 128), Ok(()));
        let err = check_push_constant_size("native_gemv", 132, 128).unwrap_err();
        assert!(
            err.contains("native_gemv") && err.contains("132") && err.contains("128"),
            "{err}"
        );
    }

    #[test]
    fn flash_sg_needs_shuffle_and_vote() {
        let all = REQUIRED_SUBGROUP_OPS | FLASH_SG_SUBGROUP_OPS;
        assert!(flash_sg_supported(all));
        assert!(!flash_sg_supported(REQUIRED_SUBGROUP_OPS));
        assert!(!flash_sg_supported(
            all & !vk::SubgroupFeatureFlags::SHUFFLE
        ));
        assert!(!flash_sg_supported(all & !vk::SubgroupFeatureFlags::VOTE));
    }

    fn sg(min: u32, max: u32) -> SubgroupProbe {
        SubgroupProbe {
            size_control: true,
            min,
            max,
            // What RADV and AMD's Windows driver report on RDNA3 (vulkaninfo).
            operations: vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::VOTE
                | vk::SubgroupFeatureFlags::ARITHMETIC
                | vk::SubgroupFeatureFlags::BALLOT
                | vk::SubgroupFeatureFlags::SHUFFLE
                | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
                | vk::SubgroupFeatureFlags::CLUSTERED
                | vk::SubgroupFeatureFlags::QUAD,
            stages: vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT,
        }
    }

    #[test]
    fn subgroup_mode_takes_wave64_only_where_32_cannot_be_pinned() {
        use SubgroupMode::*;
        // RDNA [32, 64], NVIDIA [32, 32], Intel Arc [8, 32], Xe2 [16, 32]: native.
        for (lo, hi) in [(32, 64), (32, 32), (8, 32), (16, 32)] {
            assert_eq!(
                subgroup_mode(&sg(lo, hi), false),
                Ok(Native),
                "[{lo}, {hi}]"
            );
        }
        // GCN (Polaris, Vega): wave64-only.
        assert_eq!(
            subgroup_mode(&sg(64, 64), false),
            Ok(Wave64 { forced: false })
        );
        // Neither width, or no size control at all: refused, naming the range.
        for p in [
            sg(8, 16),
            sg(128, 128),
            SubgroupProbe {
                size_control: false,
                min: 0,
                max: 0,
                ..sg(0, 0)
            },
        ] {
            let err = subgroup_mode(&p, false).unwrap_err();
            assert!(err.contains("32 or 64"), "{err}");
        }
    }

    #[test]
    fn force_wave64_needs_a_pinnable_64() {
        use SubgroupMode::*;
        assert_eq!(
            subgroup_mode(&sg(32, 64), true),
            Ok(Wave64 { forced: true })
        );
        // A wave64-only device is not "forced": it would take this path anyway.
        assert_eq!(
            subgroup_mode(&sg(64, 64), true),
            Ok(Wave64 { forced: false })
        );
        for (lo, hi) in [(32, 32), (8, 32)] {
            let err = subgroup_mode(&sg(lo, hi), true).unwrap_err();
            assert!(err.contains("force_wave64"), "[{lo}, {hi}]: {err}");
        }
    }

    #[test]
    fn subgroup_mode_refuses_a_device_missing_an_operation_or_the_compute_stage() {
        for missing in [
            vk::SubgroupFeatureFlags::BASIC,
            vk::SubgroupFeatureFlags::ARITHMETIC,
            vk::SubgroupFeatureFlags::CLUSTERED,
        ] {
            for (lo, hi) in [(32, 64), (64, 64)] {
                let mut p = sg(lo, hi);
                p.operations &= !missing;
                let err = subgroup_mode(&p, false).unwrap_err();
                assert!(err.contains("clustered subgroup"), "{missing:?}: {err}");
            }
        }
        let mut p = sg(64, 64);
        p.stages = vk::ShaderStageFlags::FRAGMENT;
        assert!(subgroup_mode(&p, false).is_err(), "no subgroups in compute");
        // Shuffle, ballot, vote and quad are not required: no kernel uses them.
        let mut p = sg(64, 64);
        p.operations = REQUIRED_SUBGROUP_OPS;
        assert_eq!(
            subgroup_mode(&p, false),
            Ok(SubgroupMode::Wave64 { forced: false })
        );
    }

    #[test]
    fn wave64_layout_check_accepts_only_one_ordered_subgroup() {
        let good: Vec<u32> = (0..WAVE64_PROBE_INVOCATIONS as u32)
            .flat_map(|i| [1, WAVE64_PROBE_INVOCATIONS as u32, i + 1])
            .collect();
        assert_eq!(check_wave64_layout(&good), Ok(()));
        // Split into two subgroups of 16, scanned out of order, or truncated: each refused.
        let mut split = good.clone();
        for (i, w) in split.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *w = [2, 16, (i % 16) as u32 + 1];
        }
        let mut reordered = good.clone();
        reordered.swap(2, 5);
        for bad in [split, reordered, good[..3].to_vec()] {
            assert!(check_wave64_layout(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn coopmat_f8_selects_16x16x16_e4m3_only() {
        assert_eq!(
            select_coopmat_f8_shape([(16, 16, 16, CT_E4M3, CT_E4M3)]),
            Some(COOPMAT_TILE_16)
        );
        // E5M2-only and mixed E4M3/E5M2 configs must be rejected: the shader declares floate4m3_t.
        assert_eq!(
            select_coopmat_f8_shape([(16, 16, 16, CT_E5M2, CT_E5M2)]),
            None
        );
        assert_eq!(
            select_coopmat_f8_shape([
                (16, 16, 16, CT_E4M3, CT_E5M2),
                (16, 16, 16, CT_E5M2, CT_E4M3),
            ]),
            None
        );
        // BF16 and non-16x16x16 E4M3 shapes must also be rejected.
        assert_eq!(
            select_coopmat_f8_shape(
                [(16, 16, 16, CT_BF16, CT_BF16), (8, 8, 16, CT_E4M3, CT_E4M3),]
            ),
            None
        );
    }

    #[test]
    fn coopvec_needs_an_f16_input_f16_matrix_f32_result_entry() {
        use vk::ComponentTypeKHR as Ct;
        let e4m3 = Ct::from_raw(CT_E4M3);
        // The guaranteed float entry (FLOAT16 result) alone does not qualify.
        assert!(!coopvec_f16_f32_supported([(
            Ct::FLOAT16,
            Ct::FLOAT16,
            Ct::FLOAT16,
            Ct::FLOAT16,
            Ct::FLOAT16
        )]));
        // Nor an FLOAT32 result over another input, interpretation or matrix type.
        assert!(!coopvec_f16_f32_supported([
            (
                Ct::FLOAT32,
                Ct::FLOAT16,
                Ct::FLOAT16,
                Ct::FLOAT16,
                Ct::FLOAT32
            ),
            (Ct::FLOAT16, e4m3, Ct::FLOAT16, Ct::FLOAT16, Ct::FLOAT32),
            (Ct::FLOAT16, Ct::FLOAT16, e4m3, Ct::FLOAT16, Ct::FLOAT32),
            (Ct::SINT8, Ct::SINT8, Ct::SINT8, Ct::SINT32, Ct::SINT32),
        ]));
        assert!(!coopvec_f16_f32_supported([]));
        // The entry the kernels use, among others and whatever its bias interpretation.
        assert!(coopvec_f16_f32_supported([
            (
                Ct::FLOAT16,
                Ct::FLOAT16,
                Ct::FLOAT16,
                Ct::FLOAT16,
                Ct::FLOAT16
            ),
            (
                Ct::FLOAT16,
                Ct::FLOAT16,
                Ct::FLOAT16,
                Ct::FLOAT32,
                Ct::FLOAT32
            ),
        ]));
    }

    #[test]
    fn coopmat_f4_selects_e2m1_operands_only() {
        let f32c = vk::ComponentTypeKHR::FLOAT32;
        let f16c = vk::ComponentTypeKHR::FLOAT16;
        let sg = vk::ScopeKHR::SUBGROUP;
        let wg = vk::ScopeKHR::WORKGROUP;

        assert_eq!(
            select_coopmat_f4_shape([(16, 16, 16, CT_E2M1, CT_E2M1, f32c, f32c, sg)]),
            Some(COOPMAT_TILE_16)
        );
        // Wider-K FP4 tiles (e.g. 16x16x32 / 16x16x64 on Blackwell/CDNA4) are accepted,
        // while 16x16x16 is preferred if also advertised.
        assert_eq!(
            select_coopmat_f4_shape([(16, 16, 32, CT_E2M1, CT_E2M1, f32c, f32c, sg)]),
            Some((16, 16, 32))
        );
        assert_eq!(
            select_coopmat_f4_shape([
                (16, 16, 64, CT_E2M1, CT_E2M1, f32c, f32c, sg),
                (16, 16, 16, CT_E2M1, CT_E2M1, f32c, f32c, sg),
            ]),
            Some(COOPMAT_TILE_16)
        );
        // Mixed, non-E2M1, non-FLOAT32 c/result, non-SUBGROUP scope, and zero-dim configs must be
        // rejected.
        assert_eq!(
            select_coopmat_f4_shape([
                (16, 16, 32, CT_E2M1, CT_E4M3, f32c, f32c, sg),
                (16, 16, 32, CT_E4M3, CT_E2M1, f32c, f32c, sg),
                (16, 16, 16, CT_E4M3, CT_E4M3, f32c, f32c, sg),
                (16, 16, 16, CT_BF16, CT_BF16, f32c, f32c, sg),
                (16, 16, 32, CT_E2M1, CT_E2M1, f16c, f32c, sg),
                (16, 16, 32, CT_E2M1, CT_E2M1, f32c, f16c, sg),
                (16, 16, 32, CT_E2M1, CT_E2M1, f16c, f16c, sg),
                (16, 16, 32, CT_E2M1, CT_E2M1, f32c, f32c, wg),
                (0, 16, 32, CT_E2M1, CT_E2M1, f32c, f32c, sg),
            ]),
            None
        );
    }
}
