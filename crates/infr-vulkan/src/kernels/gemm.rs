//! Cooperative-matrix GEMM (the production matmul primitive). Uses the GLSL coopmat shader
//! compiled by the build script. f16 inputs, f32 accumulate/output. v1 requires m,n,k multiples of
//! 16.
//!
//! The GEMM kernels: coopmat, warp-tile, int8, fp8 and packed-dot prefill builds, their tile
//! shapes and name tables, and the eager coopmat GEMMs.

use ash::vk;
use half::f16;
use infr_core::{backend::BufferUsage, error::Result, Backend};

use super::*;
use crate::caps::I8cmLayout;
use crate::{as_vk_buf, VulkanBackend};

// Generated `native_gemm_spv(name) -> &'static [u32]`: resident dense-GEMM kernel name to
// its `-DSTREAMED` arena-addressed twin (see build/codegen.rs and the Recorder's `matmul_native_*`
// streamed remap). Uses `spv_words`/`OnceLock` from this module scope.
include!(concat!(env!("OUT_DIR"), "/native_gemm_map.rs"));

/// Whether the opt-in `VK_NV_cooperative_matrix2` epilogue variant of the FP8 cooperative-matrix
/// Q8_0 prefill GEMM (`native_gemm_f8cm_cm2_q8_0{,_n128}`) may dispatch.
pub(crate) fn f8cm_coopmat2_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> bool {
    caps.f8_coopmat() && caps.coopmat2 && tuning.gemm_f8cm_enabled && tuning.gemm_f8cm_coopmat2
}
/// The `-DSTREAMED` dense tiled dp4a (mmq) GEMM (kernel-cache name + SPIR-V) — the weight read from
/// a `bufferDeviceAddress` arena; the sole weight build for the dense mmq set. Production
/// dispatches it via [`crate::recorder::Recorder::matmul_mmq_at`] (the adapter's
/// `nc_prefill_gemm`, with a resident weight's BDA or a streamed slot's arena base);
/// [`crate::recorder::Recorder::matmul_mmq`] is the bound-buffer wrapper the parity tests use. The
/// `_xp*` EXPERT_GRID twins are also emitted (same gate in build/main.rs) but get their lookup when
/// the expert router grows an `arena: Option<u64>` arm at integration time.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_mmq_dense_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => spv!("native_gemm_mmq_q4k_streamed"),
        Q6K => spv!("native_gemm_mmq_q6k_streamed"),
        Q8_0 => spv!("native_gemm_mmq_q8_0"),
        Q5_0 => spv!("native_gemm_mmq_q5_0"),
        Q5K => spv!("native_gemm_mmq_q5k"),
        Q5_1 => spv!("native_gemm_mmq_q5_1"),
        Q2K => spv!("native_gemm_mmq_q2_k"),
        Q3K => spv!("native_gemm_mmq_q3_k"),
        Q4_0 => spv!("native_gemm_mmq_q4_0"),
        Q4_1 => spv!("native_gemm_mmq_q4_1"),
        Iq4Nl => spv!("native_gemm_mmq_iq4_nl"),
        Iq4Xs => spv!("native_gemm_mmq_iq4_xs"),
        Iq2S => spv!("native_gemm_mmq_iq2_s"),
        Iq3S => spv!("native_gemm_mmq_iq3_s"),
        Mxfp4 => spv!("native_gemm_mmq_mxfp4"),
        Nvfp4 => spv!("native_gemm_mmq_nvfp4"),
        Q2_0 => spv!("native_gemm_mmq_q2_0"),
        Pq2_0 => spv!("native_gemm_mmq_pq2_0"),
        _ => return None,
    })
}
/// SPIR-V (kernel-cache name + words) for [`native_gemm_fma_kernel_name`]'s pick; the sole weight
/// build — production dispatches it via [`crate::recorder::Recorder::matmul_fma_at`] (the
/// adapter's `nc_prefill_gemm`, resident or streamed); [`crate::recorder::Recorder::matmul_fma`]
/// is the bound-buffer wrapper the parity tests use.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_fma_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match dtype {
        F16 => spv!("native_gemm_fma_f16"),
        Bf16 => spv!("native_gemm_fma_bf16"),
        F32 => spv!("native_gemm_fma_f32"),
        _ => return None,
    })
}
/// Output rows per workgroup of the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`'s `BM`):
/// the grid's row tiles are counted in it.
pub(crate) const KQ_FMA_BM: usize = 128;
/// k elements that GEMM stages per pass (its `BK`).
pub(super) const KQ_FMA_BK: usize = 32;
/// That GEMM's tile widths (its `-DBN` builds), narrowest first.
pub(crate) const KQ_FMA_BN: [usize; 2] = [64, 128];

/// Shared memory, in bytes, a `native_gemm_kq_fma` build of tile width `bn` declares: a `BK`-deep
/// f32 tile of activations (`BM` wide) and one of dequantized weights (`bn` wide). A device whose
/// `maxComputeSharedMemorySize` is below it cannot build that pipeline.
/// `kq_fma_shared_matches_shader` reads the declarations back out of the shader.
pub(crate) const fn native_gemm_kq_fma_shared_bytes(bn: usize) -> u32 {
    (KQ_FMA_BK * (KQ_FMA_BM + bn) * std::mem::size_of::<f32>()) as u32
}

/// SPIR-V (kernel-cache name + words) for the fp32 K-quant prefill GEMM
/// (`native_gemm_kq_fma.comp`), tiled [`KQ_FMA_BM`]` x bn`, weights dequantized in-shader; `None`
/// for dtypes or tile widths without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_kq_fma_spv(
    dtype: infr_core::DType,
    bn: usize,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, bn) {
        (Q4_0, 64) => spv!("native_gemm_kq_fma_q4_0_t64"),
        (Q4_0, 128) => spv!("native_gemm_kq_fma_q4_0_t128"),
        (Q4K, 64) => spv!("native_gemm_kq_fma_q4k_t64"),
        (Q4K, 128) => spv!("native_gemm_kq_fma_q4k_t128"),
        (Q6K, 64) => spv!("native_gemm_kq_fma_q6k_t64"),
        (Q6K, 128) => spv!("native_gemm_kq_fma_q6k_t128"),
        _ => return None,
    })
}
/// Whether `native_gemm_kq_fma` has a build for `dtype` at every tile width; linear.rs's
/// `kernel_name_gate_matches_spv_source` holds it to [`native_gemm_kq_fma_spv`].
pub(crate) fn native_gemm_kq_fma_supported(dtype: infr_core::DType) -> bool {
    matches!(
        dtype,
        infr_core::DType::Q4_0 | infr_core::DType::Q4K | infr_core::DType::Q6K
    )
}
/// SPIR-V for the non-coopmat float-weight prefill GEMM (the "fma-warp" tier, see
/// `native_gemm_fma.comp`): shared-memory fma warptile for f16/bf16/f32 weights on devices
/// without a usable f16 coopmat (the adapter's `nc_fma`). Returns the kernel-cache NAME (SPIR-V via
/// [`native_gemm_fma_spv`]);
/// `None` for any other dtype.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_fma_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V table the recorder loads, so the gate cannot name a missing build.
    native_gemm_fma_spv(dtype).map(|(name, _)| name)
}
/// `(kernel cache name, spv)` of one of the int8 coopmat GEMM builds named `$name`: the default
/// build for [`I8cmLayout::Rdna3Interleaved`], its `_gfx12` twin (`-DI8CM_GFX12`, build/main.rs)
/// for [`I8cmLayout::Gfx12Blocked`]. The two names differ, so the kernel cache never hands one
/// layout's pipeline to the other.
macro_rules! i8cm_spv {
    ($layout:expr, $name:literal) => {{
        match $layout {
            I8cmLayout::Rdna3Interleaved => {
                const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
                static S: OnceLock<Vec<u32>> = OnceLock::new();
                ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
            }
            I8cmLayout::Gfx12Blocked => {
                const NAME: &str = concat!($name, "_gfx12");
                const BYTES: &[u8] =
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_gfx12.spv"));
                static S: OnceLock<Vec<u32>> = OnceLock::new();
                (NAME, S.get_or_init(|| spv_words(BYTES)).as_slice())
            }
        }
    }};
}
/// SPIR-V for the int8 cooperative-matrix (WMMA) prefill GEMM, Q8_0 only — measurement kernel
/// gated behind `gemm.i8_coopmat_q8` (see `native_gemm_i8cm_q8_0.comp` for the design doc), in
/// the build that reads `layout`: `(kernel cache name, spv)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_i8cm_q8_0_spv(layout: I8cmLayout) -> (&'static str, &'static [u32]) {
    i8cm_spv!(layout, "native_gemm_i8cm_q8_0")
}
/// `-DSTREAMED` twin of [`native_gemm_i8cm_q8_0_spv`]: the raw Q8_0 weight bytes read through an
/// inline 64-bit buffer_reference into the resident arena instead of the bound binding-2 SSBO —
/// see the shader's STREAMED doc. Parity-test entry (the `-DROW_SCALE` twin
/// `native_gemm_i8cm_q8_0_rowscale_streamed.spv` also compiles — same `rb()`/`NW()` seam, only the
/// activation-scale binding differs — but isn't wired into Rust yet; covered by composition).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_i8cm_q8_0_streamed_spv(
    layout: I8cmLayout,
) -> (&'static str, &'static [u32]) {
    match layout {
        I8cmLayout::Rdna3Interleaved => {
            const BYTES: &[u8] = include_bytes!(concat!(
                env!("OUT_DIR"),
                "/native_gemm_i8cm_q8_0_streamed.spv"
            ));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                "native_gemm_i8cm_q8_0_streamed",
                S.get_or_init(|| spv_words(BYTES)),
            )
        }
        I8cmLayout::Gfx12Blocked => {
            const BYTES: &[u8] = include_bytes!(concat!(
                env!("OUT_DIR"),
                "/native_gemm_i8cm_q8_0_gfx12_streamed.spv"
            ));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                "native_gemm_i8cm_q8_0_gfx12_streamed",
                S.get_or_init(|| spv_words(BYTES)),
            )
        }
    }
}
/// SPIR-V + cache name for the row-wise (whole-K) activation quant pass — int8-coopmat GEMM
/// "Idea 2" measurement variant (see `quant_q8_row.comp`), gated behind `INFR_I8_ROW_SCALE=1`.
/// `sg16` selects the `-DSG=16` twin (`caps.sg_pref == 16`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn quant_q8_row_build_spv(sg16: bool) -> (&'static str, &'static [u32]) {
    if sg16 {
        const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_q8_row_sg16.spv"));
        static S: OnceLock<Vec<u32>> = OnceLock::new();
        ("quant_q8_row_sg16", S.get_or_init(|| spv_words(BYTES)))
    } else {
        const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_q8_row.spv"));
        static S: OnceLock<Vec<u32>> = OnceLock::new();
        ("quant_q8_row", S.get_or_init(|| spv_words(BYTES)))
    }
}
/// Workgroup tile of the int8 cooperative-matrix K-quant prefill GEMM
/// (`native_gemm_i8cm_kq.comp`). The extents MIRROR the `-DTILE_*` defines of the matching
/// builds in `build/shaders/gemm.rs`; `i8cm_kq_tiles_match_build` fails if they drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum I8cmTile {
    /// 128 tokens x 128 weight rows, two k blocks per stage, 512 threads.
    L,
    /// 64 tokens x 64 weight rows, four k blocks per stage, 128 threads.
    M,
}

impl I8cmTile {
    /// Tokens (output rows) per workgroup.
    pub(crate) fn tokens(self) -> usize {
        match self {
            I8cmTile::L => 128,
            I8cmTile::M => 64,
        }
    }
    /// Weight rows (output columns) per workgroup.
    pub(crate) fn rows(self) -> usize {
        match self {
            I8cmTile::L => 128,
            I8cmTile::M => 64,
        }
    }
    /// 32-element k blocks staged per step; `k / 32` must be a multiple of it.
    pub(crate) fn k_blocks(self) -> usize {
        match self {
            I8cmTile::L => 2,
            I8cmTile::M => 4,
        }
    }
}

/// SPIR-V for the int8 cooperative-matrix K-quant (`Q2_K`–`Q6_K`) / `Q2_0` / `IQ4_NL` / `IQ4_XS` /
/// legacy (`Q8_0`, `Q4_0`, `Q4_1`) prefill GEMM (`native_gemm_i8cm_kq.comp`): `(kernel cache name,
/// spv)` for `dtype` at `tile` in the build that reads `layout`, `None` for a dtype it has no
/// build for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_i8cm_kq_spv(
    dtype: infr_core::DType,
    tile: I8cmTile,
    layout: I8cmLayout,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {
            i8cm_spv!(layout, $name)
        };
    }
    use infr_core::DType::*;
    Some(match (dtype, tile) {
        (Q4K, I8cmTile::L) => spv!("native_gemm_i8cm_q4k_l"),
        (Q4K, I8cmTile::M) => spv!("native_gemm_i8cm_q4k_m"),
        (Q5K, I8cmTile::L) => spv!("native_gemm_i8cm_q5k_l"),
        (Q5K, I8cmTile::M) => spv!("native_gemm_i8cm_q5k_m"),
        (Q6K, I8cmTile::L) => spv!("native_gemm_i8cm_q6k_l"),
        (Q6K, I8cmTile::M) => spv!("native_gemm_i8cm_q6k_m"),
        (Q3K, I8cmTile::L) => spv!("native_gemm_i8cm_q3k_l"),
        (Q3K, I8cmTile::M) => spv!("native_gemm_i8cm_q3k_m"),
        (Q2K, I8cmTile::L) => spv!("native_gemm_i8cm_q2k_l"),
        (Q2K, I8cmTile::M) => spv!("native_gemm_i8cm_q2k_m"),
        (Q2_0, I8cmTile::L) => spv!("native_gemm_i8cm_q2_0_l"),
        (Q2_0, I8cmTile::M) => spv!("native_gemm_i8cm_q2_0_m"),
        (Pq2_0, I8cmTile::L) => spv!("native_gemm_i8cm_pq2_0_l"),
        (Pq2_0, I8cmTile::M) => spv!("native_gemm_i8cm_pq2_0_m"),
        (Q8_0, I8cmTile::L) => spv!("native_gemm_i8cm_q8_0_l"),
        (Q8_0, I8cmTile::M) => spv!("native_gemm_i8cm_q8_0_m"),
        (Q4_0, I8cmTile::L) => spv!("native_gemm_i8cm_q4_0_l"),
        (Q4_0, I8cmTile::M) => spv!("native_gemm_i8cm_q4_0_m"),
        (Q4_1, I8cmTile::L) => spv!("native_gemm_i8cm_q4_1_l"),
        (Q4_1, I8cmTile::M) => spv!("native_gemm_i8cm_q4_1_m"),
        (Iq4Nl, I8cmTile::L) => spv!("native_gemm_i8cm_iq4_nl_l"),
        (Iq4Nl, I8cmTile::M) => spv!("native_gemm_i8cm_iq4_nl_m"),
        (Iq4Xs, I8cmTile::L) => spv!("native_gemm_i8cm_iq4_xs_l"),
        (Iq4Xs, I8cmTile::M) => spv!("native_gemm_i8cm_iq4_xs_m"),
        _ => return None,
    })
}

/// Workgroup and thread tile of the packed-int8-dot K-quant prefill GEMM
/// (`native_gemm_dp4a_kq.comp`). The extents MIRROR the `-DTILE_*` defines of its builds in
/// `build/shaders/gemm.rs`; `dp4a_kq_tile_matches_build` fails if they drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dp4aKqTile {
    /// Tokens (output rows) per workgroup.
    pub(crate) tokens: usize,
    /// Weight rows (output columns) per workgroup.
    pub(crate) rows: usize,
    /// 32-element k blocks staged per step; `k / 32` must be a multiple of it.
    pub(crate) k_blocks: usize,
    /// Tokens per thread.
    pub(crate) thread_tokens: usize,
    /// Weight rows per thread.
    pub(crate) thread_rows: usize,
}

/// The one tile every `native_gemm_dp4a_*` build uses.
pub(crate) const DP4A_KQ_TILE: Dp4aKqTile = Dp4aKqTile {
    tokens: 128,
    rows: 64,
    k_blocks: 2,
    thread_tokens: 8,
    thread_rows: 8,
};

/// SPIR-V for the packed-int8-dot K-quant prefill GEMM (`native_gemm_dp4a_kq.comp`):
/// `(kernel cache name, spv)` for `dtype`, `None` for a dtype it has no build for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_dp4a_kq_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => spv!("native_gemm_dp4a_q4k"),
        Q5K => spv!("native_gemm_dp4a_q5k"),
        Q6K => spv!("native_gemm_dp4a_q6k"),
        _ => return None,
    })
}

/// Shared memory, in bytes, of the dp4a K-quant GEMM's `-DACT_LO` build for `dtype` at
/// [`DP4A_KQ_TILE`] (`kq_stage.glsl`'s arrays with the second code's): the adapter keeps a device
/// whose limit is below it on the plain build, run once per code.
pub(crate) fn dp4a_kq_lo_shared_bytes(dtype: infr_core::DType) -> usize {
    let t = DP4A_KQ_TILE;
    let qp = t.k_blocks * 8 + 4;
    let q6k = dtype == infr_core::DType::Q6K;
    let kscales = if q6k { 2 } else { 1 };
    let words = 2 * t.tokens * qp // As, As2
        + t.rows * qp // Bs
        + t.k_blocks * t.tokens // Ad
        + t.k_blocks * kscales * t.rows // Bd
        + if q6k { 0 } else { 2 * t.k_blocks * t.tokens + t.k_blocks * t.rows }; // Asum, Asum2, Bmin
    words * 4
}

/// [`native_gemm_dp4a_kq_spv`]'s `-DACT_LO` builds: the same GEMM reading both codes of the
/// two-code activations (`quant_q8.comp`'s `-DLO`) in one dispatch.
pub(crate) fn native_gemm_dp4a_kq_lo_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => spv!("native_gemm_dp4a_q4k_lo"),
        Q5K => spv!("native_gemm_dp4a_q5k_lo"),
        Q6K => spv!("native_gemm_dp4a_q6k_lo"),
        _ => return None,
    })
}

/// Tile width selection for the wide, low-register non-coopmat dp4a prefill MMQ GEMM
/// (`gemm.mmq_wide`, `native_gemm_mmq_wide.comp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MmqWideTile {
    #[default]
    Off,
    Tile128x64,
    Tile128x128,
}

impl MmqWideTile {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, MmqWideTile); 3] = [
        ("off", MmqWideTile::Off),
        ("128x64", MmqWideTile::Tile128x64),
        ("128x128", MmqWideTile::Tile128x128),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["off", "128x64", "128x128"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every MmqWideTile variant is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }

    pub(crate) const fn bm(self) -> Option<usize> {
        match self {
            MmqWideTile::Off => None,
            MmqWideTile::Tile128x64 | MmqWideTile::Tile128x128 => Some(128),
        }
    }

    pub(crate) const fn bn(self) -> Option<usize> {
        match self {
            MmqWideTile::Off => None,
            MmqWideTile::Tile128x64 => Some(64),
            MmqWideTile::Tile128x128 => Some(128),
        }
    }
}

/// SPIR-V for the wide non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide.comp`):
/// `(kernel cache name, spv)` for `(dtype, tile, lo)`, or `None` when `tile == Off` or `dtype`
/// has no wide build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_mmq_wide_spv(
    dtype: infr_core::DType,
    tile: MmqWideTile,
    lo: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    use MmqWideTile::*;
    Some(match (dtype, tile, lo) {
        (Q4K, Tile128x64, false) => spv!("native_gemm_mmq_wide_q4k_128x64"),
        (Q4K, Tile128x64, true) => spv!("native_gemm_mmq_wide_q4k_128x64_lo"),
        (Q4K, Tile128x128, false) => spv!("native_gemm_mmq_wide_q4k_128x128"),
        (Q4K, Tile128x128, true) => spv!("native_gemm_mmq_wide_q4k_128x128_lo"),
        (Q6K, Tile128x64, false) => spv!("native_gemm_mmq_wide_q6k_128x64"),
        (Q6K, Tile128x64, true) => spv!("native_gemm_mmq_wide_q6k_128x64_lo"),
        (Q6K, Tile128x128, false) => spv!("native_gemm_mmq_wide_q6k_128x128"),
        (Q6K, Tile128x128, true) => spv!("native_gemm_mmq_wide_q6k_128x128_lo"),
        (Q5_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_q5_0_128x64"),
        (Q5_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_q5_0_128x64_lo"),
        (Q5_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_q5_0_128x128"),
        (Q5_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_q5_0_128x128_lo"),
        (Q8_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_q8_0_128x64"),
        (Q8_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_q8_0_128x64_lo"),
        (Q8_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_q8_0_128x128"),
        (Q8_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_q8_0_128x128_lo"),
        (Q2_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_q2_0_128x64"),
        (Q2_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_q2_0_128x64_lo"),
        (Q2_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_q2_0_128x128"),
        (Q2_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_q2_0_128x128_lo"),
        (Pq2_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_pq2_0_128x64"),
        (Pq2_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_pq2_0_128x64_lo"),
        (Pq2_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_pq2_0_128x128"),
        (Pq2_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_pq2_0_128x128_lo"),
        _ => return None,
    })
}

/// Shared memory, in bytes, of `native_gemm_mmq_wide.comp` for `(dtype, tile, lo)`. The adapter
/// checks this against `caps.max_shared_memory_bytes` before routing to the wide tile.
pub(crate) fn mmq_wide_shared_bytes(dtype: infr_core::DType, tile: MmqWideTile, lo: bool) -> usize {
    let (Some(bm), Some(bn)) = (tile.bm(), tile.bn()) else {
        return 0;
    };
    const BK_BLKS: usize = 2;
    const ACT_WORDS_PER_ROW: usize = BK_BLKS * 8; // 4 uvec4s = 16 u32s, zero padding
    let mut words = bm * ACT_WORDS_PER_ROW + 16 * bn + bm * BK_BLKS; // As4, Bs[16 * BN], Ad
    if lo {
        words += bm * ACT_WORDS_PER_ROW; // As2_4
    }
    match dtype {
        infr_core::DType::Q4K => {
            words += bm * BK_BLKS + 2 * bn * BK_BLKS; // Asum, Bdl, Bmm
            if lo {
                words += bm * BK_BLKS; // Alo
            }
        }
        infr_core::DType::Q6K => {
            words += 2 * bn * BK_BLKS; // Bdl[BK_BLKS * 2 * BN]
        }
        _ => {
            words += bn * BK_BLKS; // Bdl[BK_BLKS * BN]
        }
    }
    words * 4
}

/// SPIR-V for the int8-coopmat GEMM's "Idea 2" whole-row-activation-scale measurement variant
/// (see `native_gemm_i8cm_q8_0.comp` #ifdef ROW_SCALE), gated behind `INFR_I8_ROW_SCALE=1`, in the
/// build that reads `layout`: `(kernel cache name, spv)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_i8cm_q8_0_rowscale_spv(
    layout: I8cmLayout,
) -> (&'static str, &'static [u32]) {
    i8cm_spv!(layout, "native_gemm_i8cm_q8_0_rowscale")
}

/// Kernel-cache NAME of the LARGE-WARPTILE native-block prefill GEMM (8-warp BM=64×BN=256,
/// gemm_proj_warp structure with in-shader native dequant) for `dtype`, or `None` if only the hot
/// formats are compiled (the caller falls back to the 64×64 `native_gemm` kernel). Availability +
/// kernel-cache NAME only — the SPIR-V is loaded via [`native_gemm_spv`]; the weight is read by
/// 64-bit device address from the arena, so no resident SSBO tile is bound.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Bf16 => "native_gemm_warp_bf16",
        Iq4Nl => "native_gemm_warp_iq4nl",
        Iq4Xs => "native_gemm_warp_iq4xs",
        Q2K => "native_gemm_warp_q2k",
        Q3K => "native_gemm_warp_q3k",
        Q5_0 => "native_gemm_warp_q5_0",
        Q5_1 => "native_gemm_warp_q5_1",
        Q4_0 => "native_gemm_warp_q4_0",
        Q4K => "native_gemm_warp_q4k",
        Q5K => "native_gemm_warp_q5k",
        Q6K => "native_gemm_warp_q6k",
        Q8_0 => "native_gemm_warp_q8_0",
        _ => return None,
    })
}

/// Kernel-cache NAME for the NARROW-N warptile (BN=128/BK=64) — same math per thread, 2× the workgroups; the
/// occupancy fix for n=1024/2048 GEMMs. `None` for formats without a warp build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Bf16 => "native_gemm_warp_bf16_n128",
        Iq4Nl => "native_gemm_warp_iq4nl_n128",
        Iq4Xs => "native_gemm_warp_iq4xs_n128",
        Q2K => "native_gemm_warp_q2k_n128",
        Q3K => "native_gemm_warp_q3k_n128",
        Q5_0 => "native_gemm_warp_q5_0_n128",
        Q5_1 => "native_gemm_warp_q5_1_n128",
        Q4_0 => "native_gemm_warp_q4_0_n128",
        Q4K => "native_gemm_warp_q4k_n128",
        Q5K => "native_gemm_warp_q5k_n128",
        Q6K => "native_gemm_warp_q6k_n128",
        Q8_0 => "native_gemm_warp_q8_0_n128",
        _ => return None,
    })
}

/// 8x8x16-fragment `_cm8` warptile variants (Intel Arc/ANV XMX; `-DCM_M=8 -DCM_N=8` on the
/// NARROW_N+BM32 tile, 128 threads / pinned subgroup 16) — dispatched ONLY when the device's
/// selected f16 coopmat shape is 8x8x16 (`caps.f16_coopmat_8x8()`, which itself requires the
/// `gemm.cm8` tuning parameter; see `caps::select_f16_coopmat_shape`). Name+SPIR-V so
/// `kernel_sg` caches distinct pipelines. Hot k-quants + Q8_0 only; `None` routes the shape to the
/// nc_mmq/nc_fma non-coopmat tier (the Arc default).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_cm8_build_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    Some(match dtype {
        Q4K => v!("native_gemm_warp_q4k_cm8"),
        Q6K => v!("native_gemm_warp_q6k_cm8"),
        Q8_0 => v!("native_gemm_warp_q8_0_cm8"),
        _ => return None,
    })
}

/// A_GLOBAL warptile variants: A pre-converted to f16 by the caller and coopMatLoad'd straight
/// from global memory — no As staging, no As LDS. Shrinking LDS to Bs-only lifts occupancy from
/// 2 to 3 workgroups/WGP, which is worth ~1.5x on the 8B prefill shapes (29→44 TF on the o
/// projection). Name+SPIR-V per tile so `kernel_sg` caches distinct pipelines.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_ag",
        Q2K => "native_gemm_warp_q2k_ag",
        Q3K => "native_gemm_warp_q3k_ag",
        Q4_0 => "native_gemm_warp_q4_0_ag",
        Q4K => "native_gemm_warp_q4k_ag",
        Q5K => "native_gemm_warp_q5k_ag",
        Q6K => "native_gemm_warp_q6k_ag",
        Q8_0 => "native_gemm_warp_q8_0_ag",
        Q2_0 => "native_gemm_warp_q2_0_ag",
        Pq2_0 => "native_gemm_warp_pq2_0_ag",
        _ => return None,
    })
}

/// Whether the A_GLOBAL warp tiles may take a `dtype` weight: Q2_0 and PQ2_0 only under
/// `gemm.q2_warp` for their format, every other format always. Those two have no other warp
/// build (their names are absent from the plain, narrow and non-A_GLOBAL split-K functions), so
/// this is the one place that switches them.
pub(crate) fn native_gemm_warp_on(t: &crate::tuning::Tuning, dtype: infr_core::DType) -> bool {
    !matches!(dtype, infr_core::DType::Q2_0 | infr_core::DType::Pq2_0) || t.gemm_q2_warp(dtype)
}

/// NARROW_N (BN=128) + A_GLOBAL.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_ag_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_n128_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_n128_ag",
        Q2K => "native_gemm_warp_q2k_n128_ag",
        Q3K => "native_gemm_warp_q3k_n128_ag",
        Q4_0 => "native_gemm_warp_q4_0_n128_ag",
        Q4K => "native_gemm_warp_q4k_n128_ag",
        Q5K => "native_gemm_warp_q5k_n128_ag",
        Q6K => "native_gemm_warp_q6k_n128_ag",
        Q8_0 => "native_gemm_warp_q8_0_n128_ag",
        Q2_0 => "native_gemm_warp_q2_0_n128_ag",
        Pq2_0 => "native_gemm_warp_pq2_0_n128_ag",
        _ => return None,
    })
}

/// SPLIT_K (NARROW_N tile) + A_GLOBAL.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_sk_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_sk_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_sk_ag",
        Q2K => "native_gemm_warp_q2k_sk_ag",
        Q3K => "native_gemm_warp_q3k_sk_ag",
        Q4_0 => "native_gemm_warp_q4_0_sk_ag",
        Q4K => "native_gemm_warp_q4k_sk_ag",
        Q5K => "native_gemm_warp_q5k_sk_ag",
        Q6K => "native_gemm_warp_q6k_sk_ag",
        Q8_0 => "native_gemm_warp_q8_0_sk_ag",
        Q2_0 => "native_gemm_warp_q2_0_sk_ag",
        Pq2_0 => "native_gemm_warp_pq2_0_sk_ag",
        _ => return None,
    })
}

/// BM=32 row-tile variant of [`native_gemm_warp_n128_ag_kernel_name`] — see the recorder's
/// `DENSE_SMALL_TILE_MAX_M` doc. Only the formats MTP verify's qwen35-4B-UD-Q4_K_XL run actually
/// hits (Q4_K/Q5_K/Q6_K/Q8_0) are built. NOT built for the sk_ag (split-K) family —
/// `dense_small_m_row_tile_bench` measured a net LOSS there (split-K's own `splits` dimension
/// already fills the device; see `matmul_native_splitk`'s doc).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_ag_bm32_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_ag_bm32",
        Q5K => "native_gemm_warp_q5k_n128_ag_bm32",
        Q6K => "native_gemm_warp_q6k_n128_ag_bm32",
        Q8_0 => "native_gemm_warp_q8_0_n128_ag_bm32",
        _ => return None,
    })
}

/// BM=16 row-tile variant of [`native_gemm_warp_n128_ag_kernel_name`] — one coopmat M-frag floor,
/// see the recorder's `DENSE_SMALL_TILE_MAX_M16` doc. Same format coverage as the BM=32 variant
/// (Q4_K/Q5_K/Q6_K/Q8_0), no sk_ag family.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_ag_bm16_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_ag_bm16",
        Q5K => "native_gemm_warp_q5k_n128_ag_bm16",
        Q6K => "native_gemm_warp_q6k_n128_ag_bm16",
        Q8_0 => "native_gemm_warp_q8_0_n128_ag_bm16",
        _ => return None,
    })
}

/// Kernel-cache NAME for the A_DIRECT n128 warptile (NARROW_N + A_DIRECT, BM=64/32/16) — f32
/// activations read directly, staged to As with f32→f16 cast. Same tile shapes as the n128_ag
/// family; replaces the store_f16 + n128_ag dispatch pair. Opt-in behind `gemm_warp.direct_a`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_direct_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_direct",
        Q5K => "native_gemm_warp_q5k_n128_direct",
        Q6K => "native_gemm_warp_q6k_n128_direct",
        Q8_0 => "native_gemm_warp_q8_0_n128_direct",
        _ => return None,
    })
}

/// A_DIRECT BM=32 variant — see [`native_gemm_warp_n128_direct_kernel_name`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_direct_bm32_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_direct_bm32",
        Q5K => "native_gemm_warp_q5k_n128_direct_bm32",
        Q6K => "native_gemm_warp_q6k_n128_direct_bm32",
        Q8_0 => "native_gemm_warp_q8_0_n128_direct_bm32",
        _ => return None,
    })
}

/// A_DIRECT BM=16 variant — see [`native_gemm_warp_n128_direct_kernel_name`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_direct_bm16_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_direct_bm16",
        Q5K => "native_gemm_warp_q5k_n128_direct_bm16",
        Q6K => "native_gemm_warp_q6k_n128_direct_bm16",
        Q8_0 => "native_gemm_warp_q8_0_n128_direct_bm16",
        _ => return None,
    })
}

/// Kernel-cache NAME for the SPLIT-K narrow warptile (NARROW_N + a k-split grid dimension writing partials).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_sk_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        // F16 weights are floats, not quants (native_dense_supported is false) — this sk build
        // exists ONLY for the adapter's targeted deep-k narrow-n F16 route (the DiffusionGemma
        // SC soft-embedding GEMM); see the matching arm in `matmul_native_splitk`.
        F16 => "native_gemm_warp_f16_sk",
        Iq4Nl => "native_gemm_warp_iq4nl_sk",
        Iq4Xs => "native_gemm_warp_iq4xs_sk",
        Q2K => "native_gemm_warp_q2k_sk",
        Q3K => "native_gemm_warp_q3k_sk",
        Q4_0 => "native_gemm_warp_q4_0_sk",
        Q4K => "native_gemm_warp_q4k_sk",
        Q5K => "native_gemm_warp_q5k_sk",
        Q6K => "native_gemm_warp_q6k_sk",
        Q8_0 => "native_gemm_warp_q8_0_sk",
        _ => return None,
    })
}

/// The dense-GEMM tile `name` as `gemm.coopmat_fresh_acc` (`fresh_acc`) routes it: its `_fa` twin
/// where the switch is on and the tile has one (the F16, BF16, K-quant, Q2_0 and PQ2_0 coopmat
/// warp tiles), otherwise `name` itself. A tile of any other format keeps its plain accumulate
/// with the switch on.
pub(crate) fn native_gemm_routed_name(name: &str, fresh_acc: bool) -> &str {
    if fresh_acc {
        native_gemm_fresh_acc_name(name).unwrap_or(name)
    } else {
        name
    }
}

/// The dense mmq tile that reads both codes of the two-code activations in one pass (`-DACT_LO`,
/// weight by 64-bit address), for the dtypes that have one: every format whose GEMM reads the
/// block sum (`infr_core::tensor::MOE_MMQ_SACT_DTYPES`) and the common symmetric ones. The other
/// symmetric formats run their plain tile once per code.
pub(crate) fn native_gemm_mmq_lo_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    Some(match dtype {
        infr_core::DType::Q4K => spv!("native_gemm_mmq_q4k_lo"),
        infr_core::DType::Q6K => spv!("native_gemm_mmq_q6k_lo"),
        infr_core::DType::Q5_0 => spv!("native_gemm_mmq_q5_0_lo"),
        infr_core::DType::Q8_0 => spv!("native_gemm_mmq_q8_0_lo"),
        infr_core::DType::Q4_1 => spv!("native_gemm_mmq_q4_1_lo"),
        infr_core::DType::Q5_1 => spv!("native_gemm_mmq_q5_1_lo"),
        infr_core::DType::Q5K => spv!("native_gemm_mmq_q5k_lo"),
        _ => return None,
    })
}
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// mul_mm-style warp-tiled coopmat GEMM `C[m,n]=A[m,k]·B[k,n]`. m,n %128, k %16.
    pub fn matmul_warp(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        assert!(m.is_multiple_of(128) && n.is_multiple_of(128) && k.is_multiple_of(16));
        let kern = self.kernel_sg("gemm_warp", gemm_warp_spv(), 3, 12, 32);
        self.run_gemm(kern, a, b, m, k, n, (n / 128) as u32, (m / 128) as u32)
    }

    /// Tiled cooperative-matrix GEMM (shared-memory, 64x64 tiles): `C[m,n]=A[m,k]*B[k,n]`.
    /// f16 inputs, f32 output. v1 requires m,n multiples of 64 and k multiple of 32.
    pub fn matmul_f16(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        assert!(
            m.is_multiple_of(64) && n.is_multiple_of(64) && k.is_multiple_of(32),
            "tiled coopmat GEMM needs m,n %64 and k %32 (got {m},{k},{n})"
        );
        let kern = self.kernel_sg("gemm_coopmat_tiled", gemm_tiled_spv(), 3, 12, 32);
        self.run_gemm(kern, a, b, m, k, n, (n / 64) as u32, (m / 64) as u32)
    }

    /// Benchmark ONLY the tiled GEMM dispatch (weights pre-uploaded as f16; no host
    /// conversion / transfer in the loop). Returns avg seconds per dispatch.
    #[doc(hidden)]
    pub fn bench_tiled_gemm(&self, m: usize, k: usize, n: usize, iters: usize) -> f64 {
        let kern = self.kernel_sg("gemm_coopmat_tiled", gemm_tiled_spv(), 3, 12, 32);
        let a16 = vec![0u16; m * k];
        let b16 = vec![0u16; k * n];
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_c = self.alloc(m * n * 4, BufferUsage::Activations).unwrap();
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))
            .unwrap();
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))
            .unwrap();

        // `expect` matches the surrounding `unwrap`s: this is a `#[doc(hidden)]` bench helper
        // returning `f64`, and it downcasts buffers IT just allocated three lines up, so a failure
        // here is impossible short of a refactor bug — and the bench harness has no error channel.
        let bufs = [
            as_vk_buf(buf_a.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_b.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_c.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
        ];
        let binding = self.eager_bind(&kern, &bufs).unwrap();

        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());
        let (gx, gy) = ((n / 64) as u32, (m / 64) as u32);

        let dispatch = || {
            let shared = &self.shared;
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
                binding.bind(shared, cmd, kern.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    kern.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                shared.device.cmd_dispatch(cmd, gx, gy, 1);
            })
            .unwrap();
        };
        dispatch(); // warm
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dispatch();
        }
        t.elapsed().as_secs_f64() / iters as f64
    }

    /// Benchmark the mul_mm-style warp-tiled GEMM (m,n %128, k %16). Returns avg sec/dispatch.
    #[doc(hidden)]
    pub fn bench_warp_gemm(&self, m: usize, k: usize, n: usize, iters: usize) -> f64 {
        let kern = self.kernel_sg("gemm_warp", gemm_warp_spv(), 3, 12, 32);
        let a16 = vec![0u16; m * k];
        let b16 = vec![0u16; k * n];
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_c = self.alloc(m * n * 4, BufferUsage::Activations).unwrap();
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))
            .unwrap();
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))
            .unwrap();
        // `expect` matches the surrounding `unwrap`s: this is a `#[doc(hidden)]` bench helper
        // returning `f64`, and it downcasts buffers IT just allocated three lines up, so a failure
        // here is impossible short of a refactor bug — and the bench harness has no error channel.
        let bufs = [
            as_vk_buf(buf_a.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_b.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_c.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
        ];
        let binding = self.eager_bind(&kern, &bufs).unwrap();
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());
        let (gx, gy) = ((n / 128) as u32, (m / 128) as u32);
        let dispatch = || {
            let shared = &self.shared;
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
                binding.bind(shared, cmd, kern.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    kern.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                shared.device.cmd_dispatch(cmd, gx, gy, 1);
            })
            .unwrap();
        };
        dispatch(); // warm
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dispatch();
        }
        t.elapsed().as_secs_f64() / iters as f64
    }

    fn run_gemm(
        &self,
        kern: crate::ops::ComputeKernel,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        gx: u32,
        gy: u32,
    ) -> Result<Vec<f32>> {
        assert_eq!(a.len(), m * k);
        assert_eq!(b.len(), k * n);

        let a16: Vec<u16> = a.iter().map(|x| f16::from_f32(*x).to_bits()).collect();
        let b16: Vec<u16> = b.iter().map(|x| f16::from_f32(*x).to_bits()).collect();
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging)?;
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging)?;
        let buf_c = self.alloc(m * n * 4, BufferUsage::Readback)?;
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))?;
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))?;

        let bufs = [
            as_vk_buf(buf_a.as_ref())?.buffer,
            as_vk_buf(buf_b.as_ref())?.buffer,
            as_vk_buf(buf_c.as_ref())?.buffer,
        ];
        let binding = self.eager_bind(&kern, &bufs)?;

        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());

        let shared = &self.shared;
        self.one_shot(|cmd| unsafe {
            shared
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
            binding.bind(shared, cmd, kern.pipeline_layout);
            shared.device.cmd_push_constants(
                cmd,
                kern.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push,
            );
            shared.device.cmd_dispatch(cmd, gx, gy, 1);
        })?;

        let mut c_bytes = vec![0u8; m * n * 4];
        self.download(buf_c.as_ref(), &mut c_bytes)?;
        Ok(bytemuck::cast_slice(&c_bytes).to_vec())
    }
}
