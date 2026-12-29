//! Tensor descriptors and data types (incl. GGUF quant types).

/// Element / block type of a tensor.
///
/// Quantized variants are stored as GGUF blocks; the backend owns dequant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DType {
    F32,
    F16,
    Bf16,
    I32,
    U32,
    I64,
    // legacy round quants
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    // GGUF k-quants
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    // i-quants (codebook)
    Iq1S,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Nl,
    Iq4Xs,
    // ternary quants
    Tq1_0,
    Tq2_0,
    /// Prism ML's `TQ1_0` at group size 128 (ggml type id 143, not in upstream llama.cpp): the same
    /// base-3 trit packing as [`DType::Tq1_0`] on 128-element blocks, 28 B = 24 B of 5-trit bytes,
    /// 2 B of 4-trit bytes and the f16 `d` at the tail (1.75 bpw).
    Ptq1_0,
    /// BitNet i2_s (microsoft/BitNet, ggml type 36): ternary {-1,0,+1} weights packed 2 bits per
    /// element (4/byte) with ONE per-TENSOR f32 scale stored after the packed codes (NOT a per-block
    /// scale). Element `e` (natural row-major order) lives in byte `(e/128)*32 + (e%128)%32`, bit
    /// field `6 - 2*((e%128)/32)`; code `q∈{0,1,2}` → `(q-1)·scale`. No native kernel yet — the seam
    /// host-dequants it to f16 at weight load (see `is_codebook_quant`), so it never reaches a
    /// backend as I2S; only [`crate::DType`]-exhaustive matches and the GGUF loader see this variant.
    I2S,
    /// Bonsai ternary (llama.cpp GGML_TYPE_Q2_0 = 42): 64-elem blocks, 18 B = f16 d + 16 B of
    /// 2-bit codes (2.25 bpw); w = (q - 1) · d, q ∈ {0,1,2,3} → {-d, 0, +d, +2d}.
    Q2_0,
    /// Prism ML's `Q2_0` at group size 128 (ggml type id 142, not in upstream llama.cpp): the same
    /// 2-bit codec as [`DType::Q2_0`] on 128-element blocks, 34 B = f16 d + 32 B of codes
    /// (2.125 bpw).
    Pq2_0,
    /// 1-bit sign quant (ggml type 41, upstream llama.cpp and Prism ML's Bonsai): 128-element
    /// blocks, 18 B = f16 d + 16 B of sign bits (1.125 bpw); w = bit ? +d : −d, bit `j` of the
    /// block at `qs[j / 8] >> (j % 8)`.
    Q1_0,
    /// Prism ML's `Q1_0` at group size 64 (ggml type id 144, not in upstream llama.cpp): the same
    /// sign codec as [`DType::Q1_0`] on 64-element blocks, 10 B = f16 d + 8 B of sign bits
    /// (1.25 bpw), for rows that are whole 64-blocks but not 128-blocks.
    Pq1_0,
    /// ExLlamaV3's EXL3 trellis codes (safetensors `.trellis`, int16): a whole weight matrix as a
    /// `[in / 16, out / 16, 16 * K]` grid of 16x16 tiles, `K` bits per weight, in a rotated basis.
    /// It is NOT a per-row block format: a tile is not a row segment, and the weight also needs its
    /// `suh` / `svh` scale vectors and the Hadamard rotations (`infr_gguf::Exl3Weight` names them).
    /// So it has no block geometry ([`crate::decode_spec::block_layout`] is `(0, 0)`), no per-row
    /// dequant and no GPU kernel yet: the CPU backend runs it from a whole-matrix host dequant at
    /// load, and every other path that would run or dequantize it refuses by name.
    Exl3,
    // fp4 quants
    Mxfp4,
    Nvfp4,
    // TurboQuant KV-cache-only formats (WHT rotation + PolarQuant centroids). NOT weight dtypes —
    // only used for the KV cache (like Q8_0-for-KV). 128-elem blocks: turbo2 = 34 B (2.125 bpw),
    // turbo3 = 50 B (3.125), turbo4 = 66 B (4.125).
    Turbo2,
    Turbo3,
    Turbo4,
}

/// The dtypes with the full dense native-block pipeline: a decode GEMV AND a prefill GEMM that
/// dequantize in-shader, so the weight is uploaded as raw GGUF block bytes. Every quant format
/// (affine k-quants, legacy round, codebook i-quants, fp4, ternary, grid i-quants) plus bf16;
/// F16/F32 are not here and stay on the plain float path. The single source behind
/// [`native_dense_supported`] and the iteration set of the Vulkan MoE-floor drift guard.
///
/// It lives here, not in `infr-vulkan`, because the CPU reference reads it (the fusion decision
/// of the runner) and the tolerance gate's reference-cache fingerprint hashes this crate but not
/// the GPU backends.
pub const NATIVE_DENSE_DTYPES: &[DType] = {
    use DType::*;
    &[
        Bf16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2K, Q3K, Q4K, Q5K, Q6K, Iq4Nl, Iq4Xs, Mxfp4, Nvfp4,
        Tq1_0, Tq2_0, Ptq1_0, Q2_0, Pq2_0, Q1_0, Pq1_0, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq1S,
        Iq1M,
    ]
};

/// True if `dtype` is in [`NATIVE_DENSE_DTYPES`].
pub fn native_dense_supported(dtype: DType) -> bool {
    NATIVE_DENSE_DTYPES.contains(&dtype)
}

/// The token-embedding table formats `Op::EmbedGather` is built for. The runner gates its
/// token-ids input path on [`embed_gather_supported`]; a backend that reports
/// `Capabilities::embed_gather` and gets a table outside this set keeps the host embed, which
/// dequantizes the whole table with the same `dequant_block` the CPU backend's `Op::EmbedGather`
/// applies per row. Like [`NATIVE_DENSE_DTYPES`] it is here because the CPU reference reads it;
/// `infr-vulkan` holds the SPIR-V for exactly this set (a test there keeps them equal).
pub const EMBED_GATHER_DTYPES: &[DType] = {
    use DType::*;
    &[
        Q8_0, Bf16, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q2K, Q3K, Q4K, Q5K, Q6K, Iq4Nl, Iq4Xs, Mxfp4,
        Nvfp4, Tq1_0, Tq2_0, Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Q2_0, Pq2_0, Ptq1_0,
        Q1_0, Pq1_0,
    ]
};

/// True if `dtype` is in [`EMBED_GATHER_DTYPES`].
pub fn embed_gather_supported(dtype: DType) -> bool {
    EMBED_GATHER_DTYPES.contains(&dtype)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DType {
    /// True for block-quantized weight types.
    pub fn is_quant(self) -> bool {
        matches!(
            self,
            Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q8_0
                | Self::Q2K
                | Self::Q3K
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
                | Self::Iq1S
                | Self::Iq1M
                | Self::Iq2Xxs
                | Self::Iq2Xs
                | Self::Iq2S
                | Self::Iq3Xxs
                | Self::Iq3S
                | Self::Iq4Nl
                | Self::Iq4Xs
                | Self::Tq1_0
                | Self::Tq2_0
                | Self::Ptq1_0
                | Self::Q2_0
                | Self::Pq2_0
                | Self::Q1_0
                | Self::Pq1_0
                | Self::Mxfp4
                | Self::Nvfp4
        )
    }

    /// True for the GGUF "k-quant" family (`Q2_K`..`Q6_K`) — super-block quants with a per-block
    /// scale/min hierarchy. A building block for the per-backend fusion/coverage predicates
    /// (see [`crate::fusion`]) so those stop re-enumerating raw `DType::Q4K | …` lists.
    pub fn is_kquant(self) -> bool {
        matches!(
            self,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K
        )
    }

    /// True for the "legacy round" quants (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`) — the original
    /// llama.cpp block formats (simple per-block `d`/`m` scale, no super-block hierarchy).
    pub fn is_legacy_round(self) -> bool {
        matches!(
            self,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0
        )
    }

    /// True for the codebook "i-quant" family (`IQ1`..`IQ4`) — grid/codebook lookups.
    pub fn is_iquant(self) -> bool {
        matches!(
            self,
            Self::Iq1S
                | Self::Iq1M
                | Self::Iq2Xxs
                | Self::Iq2Xs
                | Self::Iq2S
                | Self::Iq3Xxs
                | Self::Iq3S
                | Self::Iq4Nl
                | Self::Iq4Xs
        )
    }

    /// Bytes for `n` elements of a non-quant dtype. Returns `None` for quant types
    /// (those are sized by block, computed by the loader from the GGUF layout).
    pub fn dense_bytes(self, n: usize) -> Option<usize> {
        let sz = match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
            Self::F16 | Self::Bf16 => 2,
            _ => return None,
        };
        Some(n * sz)
    }
}

mod moe;
pub use moe::{
    MOE_EXPERT_GEMM_TILE_N, MOE_MMQ_DTYPES, MOE_MMQ_PAGED_DTYPES, MOE_MMQ_SACT_DTYPES,
    MOE_SMALL_M_CHUNK_MAX_ROWS, moe_expert_gemm_widths_ok, moe_mmq_needs_sact, moe_mmq_ok,
    moe_paged_mmq_ok,
};

pub type Shape = Vec<usize>;

/// Shape + dtype of a tensor value flowing through the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub shape: Shape,
    pub dtype: DType,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl TensorDesc {
    pub fn new(shape: impl Into<Shape>, dtype: DType) -> Self {
        Self {
            shape: shape.into(),
            dtype,
        }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Handle to a node's output value within a single [`crate::graph::Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(pub u32);
