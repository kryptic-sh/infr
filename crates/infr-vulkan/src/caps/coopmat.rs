//! Which cooperative-matrix and cooperative-vector shapes are picked, and how far a driver's
//! enumeration is believed.

use super::*;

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
pub fn select_coopmat_shape(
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
pub fn select_f16_coopmat_shape(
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
pub const CT_E4M3: i32 = 1_000_491_002; // VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
#[cfg(test)]
pub const CT_E5M2: i32 = 1_000_491_003; // VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT
pub const CT_BF16: i32 = 1_000_141_000; // VK_COMPONENT_TYPE_BFLOAT16_KHR
pub const CT_E2M1: i32 = 1_000_672_002; // VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT

/// Pick the 16x16x16 fp8 E4M3 cooperative-matrix tile from trusted `(M, N, K, a_raw, b_raw)`
/// configs. `native_gemm_f8cm_q8_0.comp` declares `floate4m3_t` A and B operands, so E5M2-only
/// (or mixed E4M3/E5M2) configs are rejected rather than advertising a tier whose shader would
/// fail pipeline creation.
pub fn select_coopmat_f8_shape(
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
pub fn select_coopmat_f4_shape(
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
pub type CoopvecCombo = (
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
pub fn coopvec_f16_f32_supported(combos: impl IntoIterator<Item = CoopvecCombo>) -> bool {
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

/// Whether a device's cooperative-vector property list has the INT8-in / INT32-result combination
/// used by the quantized (`Q8_0`, `Q4_K`, `INT8`) coopvec GEMVs.
pub fn coopvec_i8_i32_supported(combos: impl IntoIterator<Item = CoopvecCombo>) -> bool {
    use vk::ComponentTypeKHR as Ct;
    combos
        .into_iter()
        .any(|(input, input_interp, matrix, _bias, result)| {
            input == Ct::SINT8
                && input_interp == Ct::SINT8
                && matrix == Ct::SINT8
                && result == Ct::SINT32
        })
}

/// Whether a device's cooperative-vector property list has the E4M3 FP8 combination
/// (FLOAT16 input interpreted as E4M3, E4M3 matrix, FLOAT32 result) used by `native_coopvec_f8`.
pub fn coopvec_f8_e4m3_f32_supported(combos: impl IntoIterator<Item = CoopvecCombo>) -> bool {
    use vk::ComponentTypeKHR as Ct;
    combos
        .into_iter()
        .any(|(input, input_interp, matrix, _bias, result)| {
            input == Ct::FLOAT16
                && input_interp.as_raw() == CT_E4M3
                && matrix.as_raw() == CT_E4M3
                && result == Ct::FLOAT32
        })
}

// ── cooperative-matrix trust ─────────────────────────────────────────────────────────────────────

/// How far this driver's cooperative-matrix ENUMERATION may be believed.
///
/// infr is capability-first: it reads no vendor id for any other decision, and that is what lets
/// new hardware run with no code. This is the one narrow exception, because capability-first
/// assumes the device tells the truth and llama.cpp has documented two drivers that do not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoopmatTrust {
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
///   Known issue: docs/known-issues.md,
///   "AMD's proprietary and AMDVLK drivers report cooperative matrix on every GPU".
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
pub fn coopmat_trust(p: &DeviceProbe, arch: DeviceArch) -> CoopmatTrust {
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
pub fn coopmat_shape_trusted(trust: CoopmatTrust, shape: (u32, u32, u32)) -> bool {
    match trust {
        CoopmatTrust::Enumerated => true,
        CoopmatTrust::Tile8Only(_) => shape == COOPMAT_TILE_8,
        CoopmatTrust::Refused(_) => false,
    }
}
