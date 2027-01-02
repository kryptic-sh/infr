//! GEMM builds: the coopmat, warp-tile, int8, fp8 and packed-dot prefill kernels and their
//! weight repacks.

use super::Entry;

pub(super) const PROJ: &[Entry] = &[
    ("native_gemm_ab_f16", "native_gemm_ab_f16", &[]),
    ("native_gemm_warp_ab_f16", "native_gemm_warp_ab_f16", &[]),
    ("quant_q8", "quant_q8", &[]),
    ("native_gemm_f16", "native_gemm_f16", &[]),
    // Opt-in VK_NV_cooperative_matrix2 workgroup-scope F16 & BF16 projection GEMMs (also gets
    // automatic `_srow` twins via build/main.rs).
    ("native_gemm_f16", "native_gemm_cm2_f16", &["-DUSE_CM2"]),
    (
        "native_gemm_f16",
        "native_gemm_cm2_bf16",
        &["-DUSE_CM2", "-DFMT_BF16"],
    ),
    ("native_gemm_warp_f16", "native_gemm_warp_f16", &[]),
    // The 8x8x16 float tiles (Intel DG2/Alchemist XMX, `gemm.float_cm8`): the same source's -DCM8
    // body, an f16 or a bf16 weight, pinned at subgroup 8 by `Recorder::matmul_float_cm8_at`.
    (
        "native_gemm_warp_f16",
        "native_gemm_warp_f16_cm8_sg8",
        &["-DCM8", "-DFMT_F16"],
    ),
    (
        "native_gemm_warp_f16",
        "native_gemm_warp_bf16_cm8_sg8",
        &["-DCM8", "-DFMT_BF16"],
    ),
    // The same tile with wide, grouped staging reads, for k % 8 == 0 and an even weight offset.
    (
        "native_gemm_warp_f16",
        "native_gemm_warp_f16_cm8_sg8_wr",
        &["-DCM8", "-DFMT_F16", "-DWIDE_READS"],
    ),
    (
        "native_gemm_warp_f16",
        "native_gemm_warp_bf16_cm8_sg8_wr",
        &["-DCM8", "-DFMT_BF16", "-DWIDE_READS"],
    ),
];

pub(super) const KQ_FMA: &[Entry] = &[
    // fp32 quantized-weight prefill GEMM for GPUs without fast int8 dot, see
    // native_gemm_kq_fma.comp.
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_0_t64",
        &["-DFMT_Q4_0", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_0_t128",
        &["-DFMT_Q4_0", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_t64",
        &["-DFMT_Q4K", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_t128",
        &["-DFMT_Q4K", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_t64",
        &["-DFMT_Q6K", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_t128",
        &["-DFMT_Q6K", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5k_t64",
        &["-DFMT_Q5K", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5k_t128",
        &["-DFMT_Q5K", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q3k_t64",
        &["-DFMT_Q3K", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q3k_t128",
        &["-DFMT_Q3K", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2k_t64",
        &["-DFMT_Q2K", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2k_t128",
        &["-DFMT_Q2K", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_xs_t64",
        &["-DFMT_IQ4XS", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_xs_t128",
        &["-DFMT_IQ4XS", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_0_t64",
        &["-DFMT_Q5_0", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_0_t128",
        &["-DFMT_Q5_0", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q8_0_t64",
        &["-DFMT_Q8_0", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q8_0_t128",
        &["-DFMT_Q8_0", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_1_t64",
        &["-DFMT_Q4_1", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_1_t128",
        &["-DFMT_Q4_1", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_1_t64",
        &["-DFMT_Q5_1", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_1_t128",
        &["-DFMT_Q5_1", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_nl_t64",
        &["-DFMT_IQ4NL", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_nl_t128",
        &["-DFMT_IQ4NL", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2_0_t64",
        &["-DFMT_Q2_0", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2_0_t128",
        &["-DFMT_Q2_0", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_pq2_0_t64",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_pq2_0_t128",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DBN=128"],
    ),
];

pub(super) const MMQ: &[Entry] = &[
    ("native_gemm_mmq_q4_k", "native_gemm_mmq_q4k", &[]),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q6_k", "native_gemm_mmq_q6k", &[]),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_res",
        &["-DUSE_RES"],
    ),
    // DENSE (non-expert-grid) builds of the remaining mmq dtypes — the non-coopmat prefill
    // GEMM tier (the adapter's `nc_mmq`): on a device without a usable 16x16x16 f16 coopmat
    // (Intel Arc/ANV) but WITH packed int8 dot, dense prefill GEMMs of every
    // `infr_core::tensor::MOE_MMQ_DTYPES` member route through these instead of the per-row
    // scalar GEMVs. Same shader sources as the `_xp` expert-grid builds below — only the
    // grid mapping differs (base compile, no defines), so the dp4a math is the already
    // parity-proven code. The Q4_K/Q6_K dense builds are listed above, with the coopmat tier's
    // Q4_K-mmq arm. Every dense build has its `-DUSE_RES` residual-epilogue twin
    // (`<stem>_res`), the fused Linear+Add epilogue.
    ("native_gemm_mmq_q8_0", "native_gemm_mmq_q8_0", &[]),
    (
        "native_gemm_mmq_q8_0",
        "native_gemm_mmq_q8_0_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q5_0", "native_gemm_mmq_q5_0", &[]),
    (
        "native_gemm_mmq_q5_0",
        "native_gemm_mmq_q5_0_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q5_k", "native_gemm_mmq_q5k", &[]),
    (
        "native_gemm_mmq_q5_k",
        "native_gemm_mmq_q5k_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q5_1", "native_gemm_mmq_q5_1", &[]),
    (
        "native_gemm_mmq_q5_1",
        "native_gemm_mmq_q5_1_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q2_k", "native_gemm_mmq_q2_k", &[]),
    (
        "native_gemm_mmq_q2_k",
        "native_gemm_mmq_q2_k_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q3_k", "native_gemm_mmq_q3_k", &[]),
    (
        "native_gemm_mmq_q3_k",
        "native_gemm_mmq_q3_k_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q4_0", "native_gemm_mmq_q4_0", &[]),
    (
        "native_gemm_mmq_q4_0",
        "native_gemm_mmq_q4_0_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_q4_1", "native_gemm_mmq_q4_1", &[]),
    (
        "native_gemm_mmq_q4_1",
        "native_gemm_mmq_q4_1_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_iq4_nl", "native_gemm_mmq_iq4_nl", &[]),
    (
        "native_gemm_mmq_iq4_nl",
        "native_gemm_mmq_iq4_nl_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_iq4_xs", "native_gemm_mmq_iq4_xs", &[]),
    (
        "native_gemm_mmq_iq4_xs",
        "native_gemm_mmq_iq4_xs_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_mxfp4", "native_gemm_mmq_mxfp4", &[]),
    (
        "native_gemm_mmq_mxfp4",
        "native_gemm_mmq_mxfp4_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_nvfp4", "native_gemm_mmq_nvfp4", &[]),
    (
        "native_gemm_mmq_nvfp4",
        "native_gemm_mmq_nvfp4_res",
        &["-DUSE_RES"],
    ),
    // IQ2_S / IQ3_S grid-codebook mmq (Qwen3.6-35B-A3B-UD-IQ3_S's expert pair: IQ2_S gate/up,
    // IQ3_S down). The grid LUT is staged into shared memory via native_grids.glsl's
    // grid_init() (see the shaders' doc comments + MOE_MMQ_DTYPES's EXCLUSIONS doc).
    ("native_gemm_mmq_iq2_s", "native_gemm_mmq_iq2_s", &[]),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq2_s_res",
        &["-DUSE_RES"],
    ),
    ("native_gemm_mmq_iq3_s", "native_gemm_mmq_iq3_s", &[]),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq3_s_res",
        &["-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq2_xxs",
        &["-DFMT_IQ2XXS"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq2_xxs_res",
        &["-DFMT_IQ2XXS", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq2_xs",
        &["-DFMT_IQ2XS"],
    ),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq2_xs_res",
        &["-DFMT_IQ2XS", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq3_xxs",
        &["-DFMT_IQ3XXS"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq3_xxs_res",
        &["-DFMT_IQ3XXS", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq1_s",
        &["-DFMT_IQ1S"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq1_s_res",
        &["-DFMT_IQ1S", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq1_m",
        &["-DFMT_IQ1M"],
    ),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq1_m_res",
        &["-DFMT_IQ1M", "-DUSE_RES"],
    ),
    // Q2_0 / PQ2_0 (Bonsai ternary): symmetric small-int — codes-1 = {-1,0,+1,+2} feed dp4a
    // directly (IQ4_NL's treatment minus the codebook; see the shader's doc comment).
    ("native_gemm_mmq_q2_0", "native_gemm_mmq_q2_0", &[]),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q2_0_res",
        &["-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq2_0",
        &["-DQ2_0_QK=128u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq2_0_res",
        &["-DQ2_0_QK=128u", "-DUSE_RES"],
    ),
    // Q1_0 / PQ1_0 / TQ1_0 / PTQ1_0 (Bonsai 1-bit and ternary): symmetric {-d,+d} / {-d,0,+d}.
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q1_0",
        &["-DFMT_Q1_0"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q1_0_res",
        &["-DFMT_Q1_0", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq1_0_res",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq1_0",
        &["-DFMT_TQ1_0"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq1_0_res",
        &["-DFMT_TQ1_0", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_ptq1_0_res",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DUSE_RES"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq2_0",
        &["-DFMT_TQ2_0"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq2_0_res",
        &["-DFMT_TQ2_0", "-DUSE_RES"],
    ),
    // Non-coopmat float-weight prefill GEMM ("fma-warp" tier, see native_gemm_fma.comp): the
    // shared-memory fma warptile for f16/bf16/f32 weights on devices without a usable f16
    // coopmat (the adapter's `nc_fma`). No subgroup ops, no f16 extensions — dispatchable on
    // any device the backend accepts.
    ("native_gemm_fma", "native_gemm_fma_f16", &["-DFMT_F16"]),
    (
        "native_gemm_fma",
        "native_gemm_fma_f16_res",
        &["-DFMT_F16", "-DUSE_RES"],
    ),
    ("native_gemm_fma", "native_gemm_fma_bf16", &["-DFMT_BF16"]),
    (
        "native_gemm_fma",
        "native_gemm_fma_bf16_res",
        &["-DFMT_BF16", "-DUSE_RES"],
    ),
    ("native_gemm_fma", "native_gemm_fma_f32", &["-DFMT_F32"]),
    (
        "native_gemm_fma",
        "native_gemm_fma_f32_res",
        &["-DFMT_F32", "-DUSE_RES"],
    ),
    // Wide bank-conflict-free FMA prefill tile (128x64 and 128x128, double-buffered prefetch,
    // NW4/vec4 loads, split-K) for float weights when m > 64.
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f16_t64",
        &["-DWIDE", "-DFMT_F16", "-DBN=64"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f16_t64_res",
        &["-DWIDE", "-DFMT_F16", "-DBN=64", "-DUSE_RES"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f16_t128",
        &["-DWIDE", "-DFMT_F16", "-DBN=128"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f16_t128_res",
        &["-DWIDE", "-DFMT_F16", "-DBN=128", "-DUSE_RES"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_bf16_t64",
        &["-DWIDE", "-DFMT_BF16", "-DBN=64"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_bf16_t64_res",
        &["-DWIDE", "-DFMT_BF16", "-DBN=64", "-DUSE_RES"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_bf16_t128",
        &["-DWIDE", "-DFMT_BF16", "-DBN=128"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_bf16_t128_res",
        &["-DWIDE", "-DFMT_BF16", "-DBN=128", "-DUSE_RES"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f32_t64",
        &["-DWIDE", "-DFMT_F32", "-DBN=64"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f32_t64_res",
        &["-DWIDE", "-DFMT_F32", "-DBN=64", "-DUSE_RES"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f32_t128",
        &["-DWIDE", "-DFMT_F32", "-DBN=128"],
    ),
    // Op::SoftmaxLinear (DiffusionGemma's fused self-conditioning softmax and `sc_embT` GEMM):
    // the wide float FMA tile on an f16 weight with the row softmax applied to the activation as
    // it is loaded (`-DSC_SOFT`), its row `max`/`Z` and temperature divisor bound.
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f16_t64_sc",
        &["-DWIDE", "-DFMT_F16", "-DBN=64", "-DSC_SOFT"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f16_t128_sc",
        &["-DWIDE", "-DFMT_F16", "-DBN=128", "-DSC_SOFT"],
    ),
    (
        "native_gemm_fma",
        "native_gemm_fma_wide_f32_t128_res",
        &["-DWIDE", "-DFMT_F32", "-DBN=128", "-DUSE_RES"],
    ),
];

pub(super) const INT8: &[Entry] = &[
    // int8 coopmat (WMMA) prefill GEMM, Q8_0 only — measurement kernel gated behind
    // `gemm.i8_coopmat_q8` (see the adapter / docs in the .comp file). Default-off; correctness
    // validated against native_gemm_mmq_q8_0/native_gemm_warp_q8_0.
    ("native_gemm_i8cm_q8_0", "native_gemm_i8cm_q8_0", &[]),
    // "Idea 2" measurement variant: whole-row (block-invariant) activation scale instead of
    // per-32-block, gated behind INFR_I8_ROW_SCALE=1 (see native_gemm_i8cm_q8_0.comp #ifdef
    // ROW_SCALE + quant_q8_row.comp).
    (
        "native_gemm_i8cm_q8_0",
        "native_gemm_i8cm_q8_0_rowscale",
        &["-DROW_SCALE"],
    ),
    // int8 coopmat (WMMA) prefill GEMM for the K-quants, Q2_0, IQ4_NL, IQ4_XS and legacy
    // 32-element formats (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1), weight read by device address
    // (native_gemm_i8cm_kq.comp; the adapter's `i8cm_kq_choice`). Two tiles per format: `_l`
    // (128 tokens x 128 rows, 512 threads) for grids that fill the device, `_m` (64 x 64,
    // 128 threads) for the narrower ones.
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4k_l",
        &[
            "-DFMT_Q4K",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4k_m",
        &[
            "-DFMT_Q4K",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5k_l",
        &[
            "-DFMT_Q5K",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5k_m",
        &[
            "-DFMT_Q5K",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q6k_l",
        &[
            "-DFMT_Q6K",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q6k_m",
        &[
            "-DFMT_Q6K",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q2_0_l",
        &[
            "-DFMT_Q2_0",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q2_0_m",
        &[
            "-DFMT_Q2_0",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_pq2_0_l",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_pq2_0_m",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q1_0_l",
        &[
            "-DFMT_Q1_0",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q1_0_m",
        &[
            "-DFMT_Q1_0",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_pq1_0_l",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_pq1_0_m",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_tq1_0_l",
        &[
            "-DFMT_TQ1_0",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_tq1_0_m",
        &[
            "-DFMT_TQ1_0",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_ptq1_0_l",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_ptq1_0_m",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q8_0_l",
        &[
            "-DFMT_Q8_0",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q8_0_m",
        &[
            "-DFMT_Q8_0",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4_0_l",
        &[
            "-DFMT_Q4_0",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4_0_m",
        &[
            "-DFMT_Q4_0",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4_1_l",
        &[
            "-DFMT_Q4_1",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4_1_m",
        &[
            "-DFMT_Q4_1",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5_0_l",
        &[
            "-DFMT_Q5_0",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5_0_m",
        &[
            "-DFMT_Q5_0",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5_1_l",
        &[
            "-DFMT_Q5_1",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5_1_m",
        &[
            "-DFMT_Q5_1",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_iq4_nl_l",
        &[
            "-DFMT_IQ4_NL",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_iq4_nl_m",
        &[
            "-DFMT_IQ4_NL",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_iq4_xs_l",
        &[
            "-DFMT_IQ4_XS",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_iq4_xs_m",
        &[
            "-DFMT_IQ4_XS",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_mxfp4_l",
        &[
            "-DFMT_MXFP4",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_mxfp4_m",
        &[
            "-DFMT_MXFP4",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_nvfp4_l",
        &[
            "-DFMT_NVFP4",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_nvfp4_m",
        &[
            "-DFMT_NVFP4",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q3k_l",
        &[
            "-DFMT_Q3K",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q3k_m",
        &[
            "-DFMT_Q3K",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q2k_l",
        &[
            "-DFMT_Q2K",
            "-DTILE_BT=128u",
            "-DTILE_BW=128u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q2k_m",
        &[
            "-DFMT_Q2K",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
        ],
    ),
    // Packed-int8-dot K-quant prefill GEMM for devices without an int8 cooperative matrix
    // (native_gemm_dp4a_kq.comp; the adapter's `dp4a_kq_ok`): BT tokens x BW weight rows per
    // workgroup, TT x TW outputs per thread. MIRRORS `kernels::DP4A_KQ_TILE`.
    (
        "native_gemm_dp4a_kq",
        "native_gemm_dp4a_q4k",
        &[
            "-DFMT_Q4K",
            "-DTILE_BT=128u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DTILE_TT=8u",
            "-DTILE_TW=8u",
        ],
    ),
    (
        "native_gemm_dp4a_kq",
        "native_gemm_dp4a_q4k_lo",
        &[
            "-DFMT_Q4K",
            "-DTILE_BT=128u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DTILE_TT=8u",
            "-DTILE_TW=8u",
            "-DACT_LO",
        ],
    ),
    (
        "native_gemm_dp4a_kq",
        "native_gemm_dp4a_q5k",
        &[
            "-DFMT_Q5K",
            "-DTILE_BT=128u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DTILE_TT=8u",
            "-DTILE_TW=8u",
        ],
    ),
    (
        "native_gemm_dp4a_kq",
        "native_gemm_dp4a_q5k_lo",
        &[
            "-DFMT_Q5K",
            "-DTILE_BT=128u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DTILE_TT=8u",
            "-DTILE_TW=8u",
            "-DACT_LO",
        ],
    ),
    (
        "native_gemm_dp4a_kq",
        "native_gemm_dp4a_q6k",
        &[
            "-DFMT_Q6K",
            "-DTILE_BT=128u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DTILE_TT=8u",
            "-DTILE_TW=8u",
        ],
    ),
    (
        "native_gemm_dp4a_kq",
        "native_gemm_dp4a_q6k_lo",
        &[
            "-DFMT_Q6K",
            "-DTILE_BT=128u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DTILE_TT=8u",
            "-DTILE_TW=8u",
            "-DACT_LO",
        ],
    ),
    // Wide, low-register, barrier-amortized non-coopmat dp4a prefill MMQ GEMM
    // (`native_gemm_mmq_wide.comp`; `gemm.mmq_wide`): the formats it covers are the arm list in
    // that shader, each at both widths (128x64, 128x128) and both modes (plain, -DACT_LO), plus
    // `gemm.mmq_lo_joint`'s -DACT_LO_JOINT builds of the 128x64 two-code tile for the formats its
    // ACT_LO_JOINT gate admits. Resident BDA only.
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4k_128x64",
        &["-DFMT_Q4K", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4k_128x64_lo",
        &["-DFMT_Q4K", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4k_128x64_lo_joint",
        &["-DFMT_Q4K", "-DBN_TILE=64", "-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4k_128x128",
        &["-DFMT_Q4K", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4k_128x128_lo",
        &["-DFMT_Q4K", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q6k_128x64",
        &["-DFMT_Q6K", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q6k_128x64_lo",
        &["-DFMT_Q6K", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q6k_128x64_lo_joint",
        &["-DFMT_Q6K", "-DBN_TILE=64", "-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q6k_128x128",
        &["-DFMT_Q6K", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q6k_128x128_lo",
        &["-DFMT_Q6K", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5k_128x64",
        &["-DFMT_Q5K", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5k_128x64_lo",
        &["-DFMT_Q5K", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5k_128x64_lo_joint",
        &["-DFMT_Q5K", "-DBN_TILE=64", "-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5k_128x128",
        &["-DFMT_Q5K", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5k_128x128_lo",
        &["-DFMT_Q5K", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_0_128x64",
        &["-DFMT_Q5_0", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_0_128x64_lo",
        &["-DFMT_Q5_0", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_0_128x64_lo_joint",
        &["-DFMT_Q5_0", "-DBN_TILE=64", "-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_0_128x128",
        &["-DFMT_Q5_0", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_0_128x128_lo",
        &["-DFMT_Q5_0", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_1_128x64",
        &["-DFMT_Q5_1", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_1_128x64_lo",
        &["-DFMT_Q5_1", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_1_128x64_lo_joint",
        &["-DFMT_Q5_1", "-DBN_TILE=64", "-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_1_128x128",
        &["-DFMT_Q5_1", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q5_1_128x128_lo",
        &["-DFMT_Q5_1", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_1_128x64",
        &["-DFMT_Q4_1", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_1_128x64_lo",
        &["-DFMT_Q4_1", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_1_128x128",
        &["-DFMT_Q4_1", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_1_128x128_lo",
        &["-DFMT_Q4_1", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q8_0_128x64",
        &["-DFMT_Q8_0", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q8_0_128x64_lo",
        &["-DFMT_Q8_0", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q8_0_128x64_lo_joint",
        &["-DFMT_Q8_0", "-DBN_TILE=64", "-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q8_0_128x128",
        &["-DFMT_Q8_0", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q8_0_128x128_lo",
        &["-DFMT_Q8_0", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q2_0_128x64",
        &["-DFMT_Q2_0", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q2_0_128x64_lo",
        &["-DFMT_Q2_0", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q2_0_128x128",
        &["-DFMT_Q2_0", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q2_0_128x128_lo",
        &["-DFMT_Q2_0", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq2_0_128x64",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq2_0_128x64_lo",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq2_0_128x128",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq2_0_128x128_lo",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DBN_TILE=128", "-DACT_LO"],
    ),
    // Q1_0 / PQ1_0 / TQ1_0 / PTQ1_0 wide tiles.
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q1_0_128x64",
        &["-DFMT_Q1_0", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q1_0_128x64_lo",
        &["-DFMT_Q1_0", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q1_0_128x128",
        &["-DFMT_Q1_0", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q1_0_128x128_lo",
        &["-DFMT_Q1_0", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq1_0_128x64",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq1_0_128x64_lo",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq1_0_128x128",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_pq1_0_128x128_lo",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_tq1_0_128x64",
        &["-DFMT_TQ1_0", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_tq1_0_128x64_lo",
        &["-DFMT_TQ1_0", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_tq1_0_128x128",
        &["-DFMT_TQ1_0", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_tq1_0_128x128_lo",
        &["-DFMT_TQ1_0", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_ptq1_0_128x64",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_ptq1_0_128x64_lo",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_ptq1_0_128x128",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_ptq1_0_128x128_lo",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DBN_TILE=128", "-DACT_LO"],
    ),
    // Q4_0 / IQ4_NL / IQ4_XS / MXFP4 wide tiles.
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_0_128x64",
        &["-DFMT_Q4_0", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_0_128x64_lo",
        &["-DFMT_Q4_0", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_0_128x128",
        &["-DFMT_Q4_0", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_q4_0_128x128_lo",
        &["-DFMT_Q4_0", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_nl_128x64",
        &["-DFMT_IQ4_NL", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_nl_128x64_lo",
        &["-DFMT_IQ4_NL", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_nl_128x128",
        &["-DFMT_IQ4_NL", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_nl_128x128_lo",
        &["-DFMT_IQ4_NL", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_xs_128x64",
        &["-DFMT_IQ4_XS", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_xs_128x64_lo",
        &["-DFMT_IQ4_XS", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_xs_128x128",
        &["-DFMT_IQ4_XS", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq4_xs_128x128_lo",
        &["-DFMT_IQ4_XS", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_mxfp4_128x64",
        &["-DFMT_MXFP4", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_mxfp4_128x64_lo",
        &["-DFMT_MXFP4", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_mxfp4_128x128",
        &["-DFMT_MXFP4", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_mxfp4_128x128_lo",
        &["-DFMT_MXFP4", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq2_s_128x64",
        &["-DFMT_IQ2S", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq2_s_128x64_lo",
        &["-DFMT_IQ2S", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq2_s_128x128",
        &["-DFMT_IQ2S", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq2_s_128x128_lo",
        &["-DFMT_IQ2S", "-DBN_TILE=128", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq3_s_128x64",
        &["-DFMT_IQ3S", "-DBN_TILE=64"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq3_s_128x64_lo",
        &["-DFMT_IQ3S", "-DBN_TILE=64", "-DACT_LO"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq3_s_128x128",
        &["-DFMT_IQ3S", "-DBN_TILE=128"],
    ),
    (
        "native_gemm_mmq_wide",
        "native_gemm_mmq_wide_iq3_s_128x128_lo",
        &["-DFMT_IQ3S", "-DBN_TILE=128", "-DACT_LO"],
    ),
    // Row-wise activation quant for the int8-coopmat GEMM's "Idea 2" measurement (whole-K
    // scale instead of per-32-block; see quant_q8_row.comp). Gated by INFR_I8_ROW_SCALE=1.
    ("quant_q8_row", "quant_q8_row", &[]),
    // fp8 (E4M3) coopmat prefill GEMM, Q8_0 only — gated behind gemm_f8cm.enabled=true +
    // caps.f8_coopmat (RDNA4 native fp8 WMMA; see the adapter's `f8cm_ok` / the .comp file's
    // design doc). Default-off. Same 256-thread/8-warp warptile as
    // native_gemm_warp (BM=64xBN=256 wide); -DNARROW_N mirrors native_gemm_warp's n%128
    // occupancy-fix variant (BN=128/BK=64).
    ("native_gemm_f8cm_q8_0", "native_gemm_f8cm_q8_0", &[]),
    (
        "native_gemm_f8cm_q8_0",
        "native_gemm_f8cm_q8_0_n128",
        &["-DNARROW_N"],
    ),
    // Opt-in VK_NV_cooperative_matrix2 epilogue variant (`gemm_f8cm.coopmat2 = true`, gated
    // on `caps.f8_coopmat() && caps.coopmat2 && gemm_f8cm.enabled && gemm_f8cm.coopmat2`):
    // uses `coopMatPerElementNV` to descale each 16x16 accumulator fragment in-register and
    // `coopMatStore`s full interior tiles directly to `c[]`.
    (
        "native_gemm_f8cm_q8_0",
        "native_gemm_f8cm_cm2_q8_0",
        &["-DUSE_CM2"],
    ),
    (
        "native_gemm_f8cm_q8_0",
        "native_gemm_f8cm_cm2_q8_0_n128",
        &["-DUSE_CM2", "-DNARROW_N"],
    ),
    // Opt-in VK_NV_cooperative_matrix2 per-element-rescale K-quant (Q4_K / Q6_K) int8 coopmat
    // GEMMs (layout-independent via `coopMatPerElementNV`; gets automatic `_res` twins via
    // build/main.rs, no `_gfx12` twin).
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_cm2_q4k",
        &[
            "-DFMT_Q4K",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
            "-DUSE_CM2",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_cm2_q6k",
        &[
            "-DFMT_Q6K",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=4u",
            "-DUSE_CM2",
        ],
    ),
    // Row-wise activation quant for the fp8-coopmat GEMM (whole-K amax -> scale = amax/448,
    // range-scales activations into E4M3 before the cast; see quant_f8_row.comp). Gated by
    // the same gemm_f8cm.enabled=true + caps.f8_coopmat as native_gemm_f8cm_q8_0 above.
    ("quant_f8_row", "quant_f8_row", &[]),
    // -DPREPACK measurement variant: reads a pre-packed E4M3 weight buffer directly (no
    // in-shader Q8_0 dequant) — tests whether removing the dqblk bottleneck lets fp8 beat f16
    // (see native_gemm_f8cm_q8_0.comp header). Gated behind gemm_f8cm.enabled=true +
    // INFR_F8_PREPACK=1 (the INFR_F8_PREPACK arm of the adapter's `f8cm_ok`). Default path
    // (unset) is completely unaffected — these are new, additive SPIR-V entries.
    (
        "native_gemm_f8cm_q8_0",
        "native_gemm_f8cm_q8_0_prepack",
        &["-DPREPACK"],
    ),
    (
        "native_gemm_f8cm_q8_0",
        "native_gemm_f8cm_q8_0_prepack_n128",
        &["-DPREPACK", "-DNARROW_N"],
    ),
    // Bakes each Q8_0 32-block's scale into an E4M3 output (decode-once via dqblk), producing
    // the pre-packed weight buffer the PREPACK GEMM variants above read directly. Gated by the
    // same gemm_f8cm.enabled=true + INFR_F8_PREPACK=1.
    ("repack_q8_to_f8", "repack_q8_to_f8", &[]),
];

pub(super) const MMQ_CODES: &[Entry] = &[
    ("quant_q8", "quant_q8_gather", &["-DGATHER"]),
    // The routed experts' outlier quantizer and the expert GEMMs that read it (tuning
    // parameter `quant_q8.experts_hi`): quant_q8.comp's `-DHI` doc. Q4_K and Q6_K, every
    // resident expert tile.
    ("quant_q8", "quant_q8_hi", &["-DHI"]),
    // The non-coopmat tier's two-code activations (tuning parameter `gemm.mmq_lo`): quant_q8.comp's
    // `-DLO` doc.
    ("quant_q8", "quant_q8_lo", &["-DLO"]),
    // The dense mmq tiles that read both codes against one staged weight tile (`-DACT_LO`), and the
    // same tiles with both codes in one integer sum (`-DACT_LO_JOINT`, `gemm.mmq_lo_joint`).
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_lo_joint",
        &["-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_lo_joint",
        &["-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_q5_0",
        "native_gemm_mmq_q5_0_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q5_0",
        "native_gemm_mmq_q5_0_lo_joint",
        &["-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_q8_0",
        "native_gemm_mmq_q8_0_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q8_0",
        "native_gemm_mmq_q8_0_lo_joint",
        &["-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_q4_0",
        "native_gemm_mmq_q4_0_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_iq4_xs",
        "native_gemm_mmq_iq4_xs_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q4_1",
        "native_gemm_mmq_q4_1_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q4_1",
        "native_gemm_mmq_q4_1_lo_joint",
        &["-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_q5_1",
        "native_gemm_mmq_q5_1_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q5_1",
        "native_gemm_mmq_q5_1_lo_joint",
        &["-DACT_LO", "-DACT_LO_JOINT"],
    ),
    (
        "native_gemm_mmq_q5_k",
        "native_gemm_mmq_q5k_lo",
        &["-DACT_LO"],
    ),
    (
        "native_gemm_mmq_q5_k",
        "native_gemm_mmq_q5k_lo_joint",
        &["-DACT_LO", "-DACT_LO_JOINT"],
    ),
    ("quant_q8", "quant_q8_gather_hi", &["-DGATHER", "-DHI"]),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp_hi",
        &["-DEXPERT_GRID", "-DACT_HI"],
    ),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp128_hi",
        &["-DEXPERT_GRID", "-DBN_TILE=128u", "-DACT_HI"],
    ),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp32_hi",
        &["-DEXPERT_GRID", "-DBM_TILE=32u", "-DACT_HI"],
    ),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp32w_hi",
        &[
            "-DEXPERT_GRID",
            "-DBM_TILE=32u",
            "-DBN_TILE=128u",
            "-DACT_HI",
        ],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp_hi",
        &["-DEXPERT_GRID", "-DACT_HI"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp128_hi",
        &["-DEXPERT_GRID", "-DBN_TILE=128u", "-DACT_HI"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp32_hi",
        &["-DEXPERT_GRID", "-DBM_TILE=32u", "-DACT_HI"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp32w_hi",
        &[
            "-DEXPERT_GRID",
            "-DBM_TILE=32u",
            "-DBN_TILE=128u",
            "-DACT_HI",
        ],
    ),
];

pub(super) const WARP: &[Entry] = &[
    // Native-block prefill GEMMs: one .spv per quant format (coopmat tiled, no residual).
    ("native_gemm_warp", "native_gemm_warp_q4k", &["-DFMT_Q4K"]),
    ("native_gemm_warp", "native_gemm_warp_q6k", &["-DFMT_Q6K"]),
    ("native_gemm_warp", "native_gemm_warp_q8_0", &["-DFMT_Q8_0"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128",
        &["-DFMT_Q4K", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_n128",
        &["-DFMT_Q6K", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128",
        &["-DFMT_Q8_0", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n64",
        &["-DFMT_Q8_0", "-DNARROW_N64"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_sk",
        &["-DFMT_Q4K", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_sk",
        &["-DFMT_Q6K", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_sk",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        // BK64W (double k-stage, half the barriers) is for Q4K only: its cheap dqblk leaves the
        // tile barrier-bound, while the heavier Q5K/Q6K/Q8_0 decoders collide with the doubled
        // stage (docs/kernel-tuning.md, `gemm_warp.wide_tile`).
        "native_gemm_warp",
        "native_gemm_warp_q4k_ag",
        &["-DFMT_Q4K", "-DA_GLOBAL", "-DBK64W"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128_ag",
        &["-DFMT_Q4K", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    // BK=32 NARROW_N measurement variant — halves per-stage shared memory
    // (10 KB vs 18 KB) and doubles barriers. Hypothesized higher occupancy.
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128_ag_bk32",
        &["-DFMT_Q4K", "-DNARROW_N", "-DA_GLOBAL", "-DBK32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_sk_ag",
        &["-DFMT_Q4K", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_ag",
        &["-DFMT_Q6K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_n128_ag",
        &["-DFMT_Q6K", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_sk_ag",
        &["-DFMT_Q6K", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_ag",
        &["-DFMT_Q8_0", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_ag",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n64_ag",
        &["-DFMT_Q8_0", "-DNARROW_N64", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_sk_ag",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    // F16-weight SPLIT-K warptile, for deep-k GEMMs on an underfilled grid such as DiffusionGemma's
    // SC soft-embedding (k = vocab). Only the sk variant is instantiated: the adapter routes F16
    // here ONLY when the narrow-grid split-K policy fires; every other f16 GEMM keeps its
    // `matmul_proj` route.
    (
        "native_gemm_warp",
        "native_gemm_warp_f16_sk",
        &["-DFMT_F16", "-DNARROW_N", "-DSPLIT_K"],
    ),
    ("native_gemm_warp", "native_gemm_warp_bf16", &["-DFMT_BF16"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_bf16_n128",
        &["-DFMT_BF16", "-DNARROW_N"],
    ),
    // NATIVE bf16 cooperative-matrix (WMMA) variant of the SAME production warptile above — gated
    // behind gemm_bf16cm.enabled=true + caps.bf16_coopmat (RDNA4 native bf16 WMMA; see the
    // adapter's `bf16cm_ok` / native_gemm_warp.comp's BF16CM doc). -DBF16CM swaps ONLY the coopmat
    // A/B operand type (float16_t -> bfloat16_t, so FMT_BF16 weights are not narrowed to f16) —
    // every other structural choice (staging, tiling, dqblk, epilogue) is the IDENTICAL tuned
    // production kernel `native_gemm_warp_bf16` uses, so this should match its speed while keeping
    // bf16's full exponent range. Default-off. No A_GLOBAL variant: the existing
    // `native_gemm_warp_bf16` f16-operand path doesn't use A_GLOBAL either (Bf16 isn't in
    // `native_gemm_warp_ag_build_spv`'s dtype match), so there's nothing to mirror there.
    (
        "native_gemm_warp",
        "native_gemm_warp_bf16cm",
        &["-DFMT_BF16", "-DBF16CM"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_bf16cm_n128",
        &["-DFMT_BF16", "-DBF16CM", "-DNARROW_N"],
    ),
    // Q2_0 and PQ2_0 (`gemm.q2_warp`): the A_GLOBAL tiles only. Their weights' rows are whole
    // 64-element blocks or more, so the adapter always takes the f16 A path, and the f32-A plain,
    // narrow and split-K tiles would be unreachable.
    (
        "native_gemm_warp",
        "native_gemm_warp_q2_0_ag",
        &["-DFMT_Q2_0", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2_0_n128_ag",
        &["-DFMT_Q2_0", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2_0_sk_ag",
        &["-DFMT_Q2_0", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq2_0_ag",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq2_0_n128_ag",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq2_0_sk_ag",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DNARROW_N",
            "-DSPLIT_K",
            "-DA_GLOBAL",
        ],
    ),
    // Q1_0 / PQ1_0 / TQ1_0 / PTQ1_0 (Bonsai 1-bit and ternary): A_GLOBAL warp tiles only,
    // matching Q2_0 / PQ2_0 (every row is a multiple of >= 64 elements).
    (
        "native_gemm_warp",
        "native_gemm_warp_q1_0_ag",
        &["-DFMT_Q1_0", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q1_0_n128_ag",
        &["-DFMT_Q1_0", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q1_0_sk_ag",
        &["-DFMT_Q1_0", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq1_0_ag",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq1_0_n128_ag",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq1_0_sk_ag",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DNARROW_N",
            "-DSPLIT_K",
            "-DA_GLOBAL",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_tq1_0_ag",
        &["-DFMT_TQ1_0", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_tq1_0_n128_ag",
        &["-DFMT_TQ1_0", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_tq1_0_sk_ag",
        &["-DFMT_TQ1_0", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_ptq1_0_ag",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_ptq1_0_n128_ag",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_ptq1_0_sk_ag",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DNARROW_N",
            "-DSPLIT_K",
            "-DA_GLOBAL",
        ],
    ),
    ("native_gemm_warp", "native_gemm_warp_q3k", &["-DFMT_Q3K"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q3k_n128",
        &["-DFMT_Q3K", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q3k_sk",
        &["-DFMT_Q3K", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        // A_GLOBAL family (occupancy 2→3 wgs/WGP) + split-K (grid-fill for narrow-n
        // down/o/kv projections). Q3_K was the only warp K-quant missing these, so its GEMMs
        // ran the plain n128 tile at ~9.6 TF (vs 30-52 TF for the ag siblings) — the dominant
        // cost in unsloth's Q2_K mixed quant (down/o/kv are Q3_K). NO BK64W: like Q6K, the
        // heavy Q3_K decoder collides with the doubled k-stage (BK64W is a Q4K-only win).
        "native_gemm_warp",
        "native_gemm_warp_q3k_ag",
        &["-DFMT_Q3K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q3k_n128_ag",
        &["-DFMT_Q3K", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q3k_sk_ag",
        &["-DFMT_Q3K", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    ("native_gemm_warp", "native_gemm_warp_q5_0", &["-DFMT_Q5_0"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5_0_n128",
        &["-DFMT_Q5_0", "-DNARROW_N"],
    ),
    // Q5_0 A_GLOBAL family (wide, narrow, split-K). DiffusionGemma's Q4_K_M weights keep 16 of
    // its 30 dense FFN down projections as Q5_0; at m=256 the staged narrow tile above (f32 A
    // staged in LDS) measured 202 us on the RX 7900 XTX (RADV) against 56 us for the identical
    // Q8_0 A_GLOBAL shape, so the staged A stage and its occupancy cost, not the Q5_0 decode,
    // is what holds Q5_0 back. The narrow and split-K A_GLOBAL tiles are bit-identical to the
    // staged narrow tile (same BK=64, same MMA order, same f16 A rounding — only where A is
    // read from; the wide `_ag`, BN=256 / BK=32, is not compared). Opt-in behind
    // `gemm_warp.q5_0_ag` / the `radv-rdna3-dense-q5-0-ag` row.
    (
        "native_gemm_warp",
        "native_gemm_warp_q5_0_ag",
        &["-DFMT_Q5_0", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5_0_n128_ag",
        &["-DFMT_Q5_0", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5_0_sk_ag",
        &["-DFMT_Q5_0", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    ("native_gemm_warp", "native_gemm_warp_q5_1", &["-DFMT_Q5_1"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5_1_n128",
        &["-DFMT_Q5_1", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4xs",
        &["-DFMT_IQ4XS"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4xs_n128",
        &["-DFMT_IQ4XS", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4xs_sk",
        &["-DFMT_IQ4XS", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4xs_ag",
        &["-DFMT_IQ4XS", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4xs_n128_ag",
        &["-DFMT_IQ4XS", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4xs_sk_ag",
        &["-DFMT_IQ4XS", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        // IQ4_NL was the only codebook-4bit format without a warp family, so unsloth mixed
        // quants that put ffn_up/gate + attn_q on IQ4_NL (gemma-3-1b "Q2_K": 1152×13824 at
        // m=512) fell to the 64×64 native_gemm tile at ~8 TF while the same file's Q3_K
        // tensors ran the sk_ag warptile at ~48 TF — pp512 0.37× vs llama.cpp from this arm.
        "native_gemm_warp",
        "native_gemm_warp_iq4nl",
        &["-DFMT_IQ4NL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4nl_n128",
        &["-DFMT_IQ4NL", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4nl_sk",
        &["-DFMT_IQ4NL", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4nl_ag",
        &["-DFMT_IQ4NL", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4nl_n128_ag",
        &["-DFMT_IQ4NL", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4nl_sk_ag",
        &["-DFMT_IQ4NL", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    ("native_gemm_warp", "native_gemm_warp_q2k", &["-DFMT_Q2K"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2k_n128",
        &["-DFMT_Q2K", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2k_sk",
        &["-DFMT_Q2K", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2k_ag",
        &["-DFMT_Q2K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2k_n128_ag",
        &["-DFMT_Q2K", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2k_sk_ag",
        &["-DFMT_Q2K", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    ("native_gemm_warp", "native_gemm_warp_q4_0", &["-DFMT_Q4_0"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_0_n128",
        &["-DFMT_Q4_0", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_0_sk",
        &["-DFMT_Q4_0", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_0_ag",
        &["-DFMT_Q4_0", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_0_n128_ag",
        &["-DFMT_Q4_0", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_0_sk_ag",
        &["-DFMT_Q4_0", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    ("native_gemm_warp", "native_gemm_warp_q4_1", &["-DFMT_Q4_1"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_1_n128",
        &["-DFMT_Q4_1", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_1_sk",
        &["-DFMT_Q4_1", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_1_ag",
        &["-DFMT_Q4_1", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_1_n128_ag",
        &["-DFMT_Q4_1", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_1_sk_ag",
        &["-DFMT_Q4_1", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_mxfp4",
        &["-DFMT_MXFP4"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_mxfp4_n128",
        &["-DFMT_MXFP4", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_mxfp4_sk",
        &["-DFMT_MXFP4", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_mxfp4_ag",
        &["-DFMT_MXFP4", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_mxfp4_n128_ag",
        &["-DFMT_MXFP4", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_mxfp4_sk_ag",
        &["-DFMT_MXFP4", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_nvfp4",
        &["-DFMT_NVFP4"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_nvfp4_n128",
        &["-DFMT_NVFP4", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_nvfp4_sk",
        &["-DFMT_NVFP4", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_nvfp4_ag",
        &["-DFMT_NVFP4", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_nvfp4_n128_ag",
        &["-DFMT_NVFP4", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_nvfp4_sk_ag",
        &["-DFMT_NVFP4", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq2s_n128",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq2s_sk",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq2s_ag",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq2s_n128_ag",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq2s_sk_ag",
        &[
            "-DFMT_IQ2S",
            "-DUSE_GRID",
            "-DNARROW_N",
            "-DSPLIT_K",
            "-DA_GLOBAL",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq3s_n128",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq3s_sk",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq3s_ag",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq3s_n128_ag",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq3s_sk_ag",
        &[
            "-DFMT_IQ3S",
            "-DUSE_GRID",
            "-DNARROW_N",
            "-DSPLIT_K",
            "-DA_GLOBAL",
        ],
    ),
    ("native_gemm_warp", "native_gemm_warp_q5k", &["-DFMT_Q5K"]),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_n128",
        &["-DFMT_Q5K", "-DNARROW_N"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_sk",
        &["-DFMT_Q5K", "-DNARROW_N", "-DSPLIT_K"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_ag",
        &["-DFMT_Q5K", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_n128_ag",
        &["-DFMT_Q5K", "-DNARROW_N", "-DA_GLOBAL"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_sk_ag",
        &["-DFMT_Q5K", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
    ),
    // BM=32 row-tile variants of the A_GLOBAL dense warp GEMM's n128_ag (non-split-K) family
    // — MTP verify's batched-prefill draft window (m≈6-24, growing under the no-rewind
    // fallback) on the default BM=64 tile is mostly masked waste. Only the
    // formats the qwen35-4B-UD-Q4_K_XL verify GEMMs actually hit (Q4_K/Q5_K/Q6_K/Q8_0, per
    // INFR_PROF_OP_SHAPES profiling) get a variant; selected per-dispatch by the recorder from
    // `m` (see `DENSE_SMALL_TILE_MAX_M` in recorder.rs). Same K-accumulation order as BM=64 —
    // tile GRANULARITY only, bit-identical. NO sk_ag (split-K) variants: the split-K family's
    // own `splits` dimension already fills the device at these shapes, so a smaller row tile
    // there measured a net LOSS (`dense_small_m_row_tile_bench`) — BM=64 stays unconditional
    // on that path (see `matmul_native_splitk`'s doc).
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128_ag_bm32",
        &["-DFMT_Q4K", "-DNARROW_N", "-DA_GLOBAL", "-DBM32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_n128_ag_bm32",
        &["-DFMT_Q5K", "-DNARROW_N", "-DA_GLOBAL", "-DBM32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_n128_ag_bm32",
        &["-DFMT_Q6K", "-DNARROW_N", "-DA_GLOBAL", "-DBM32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_ag_bm32",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DA_GLOBAL", "-DBM32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n64_ag_bm32",
        &["-DFMT_Q8_0", "-DNARROW_N64", "-DA_GLOBAL", "-DBM32"],
    ),
    // BM=16 row-tile variants — one coopmat M-frag floor, mirroring the BM=32 family above but
    // for the m<=~12-16 sub-band where BM=32's own tile is still ~half masked waste (see
    // `DENSE_SMALL_TILE_MAX_M16` in recorder.rs for the measured crossover). Same formats as
    // BM32 (Q4_K/Q5_K/Q6_K/Q8_0), same NARROW_N + A_GLOBAL, no split-K variant (unmeasured;
    // BM32 already skips sk_ag for the same reason — see `matmul_native_splitk`'s doc).
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128_ag_bm16",
        &["-DFMT_Q4K", "-DNARROW_N", "-DA_GLOBAL", "-DBM16"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_n128_ag_bm16",
        &["-DFMT_Q5K", "-DNARROW_N", "-DA_GLOBAL", "-DBM16"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_n128_ag_bm16",
        &["-DFMT_Q6K", "-DNARROW_N", "-DA_GLOBAL", "-DBM16"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_ag_bm16",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DA_GLOBAL", "-DBM16"],
    ),
    // A_DIRECT variants — eliminate the separate store_f16 dispatch by reading f32 activations
    // directly and staging them to As with an f32→f16 cast. The same tile shapes as the n128_ag
    // family (BM=64/32/16), but coopMatLoad from As instead of from global. Saves the dispatch
    // + barrier per GEMM at the cost of As staging (shared memory + stage loop). Opt-in behind
    // `gemm_warp.direct_a`; the default A_GLOBAL path is unchanged.
    // BM=64 (standard):
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128_direct",
        &["-DFMT_Q4K", "-DNARROW_N", "-DA_DIRECT"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_n128_direct",
        &["-DFMT_Q5K", "-DNARROW_N", "-DA_DIRECT"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_n128_direct",
        &["-DFMT_Q6K", "-DNARROW_N", "-DA_DIRECT"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_direct",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DA_DIRECT"],
    ),
    // BM=32 (small-tile):
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128_direct_bm32",
        &["-DFMT_Q4K", "-DNARROW_N", "-DA_DIRECT", "-DBM32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_n128_direct_bm32",
        &["-DFMT_Q5K", "-DNARROW_N", "-DA_DIRECT", "-DBM32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_n128_direct_bm32",
        &["-DFMT_Q6K", "-DNARROW_N", "-DA_DIRECT", "-DBM32"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_direct_bm32",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DA_DIRECT", "-DBM32"],
    ),
    // BM=16 (min-tile):
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_n128_direct_bm16",
        &["-DFMT_Q4K", "-DNARROW_N", "-DA_DIRECT", "-DBM16"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_n128_direct_bm16",
        &["-DFMT_Q5K", "-DNARROW_N", "-DA_DIRECT", "-DBM16"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_n128_direct_bm16",
        &["-DFMT_Q6K", "-DNARROW_N", "-DA_DIRECT", "-DBM16"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_direct_bm16",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DA_DIRECT", "-DBM16"],
    ),
    // Batched multi-head Q8_0 GEMM (`-DBATCHED_HEADS`, grid Z = n_head, `BN=128`, `BK=32`,
    // per-warp shared-memory epilogue with exact `r < m && col < n` bounds and arbitrary row/head
    // strides): used by three-step `Op::Mla` for `wk_b` absorption and `wv_b` projection.
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_bh",
        &["-DFMT_Q8_0", "-DNARROW_N", "-DBK32", "-DBATCHED_HEADS"],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_bh_bm32",
        &[
            "-DFMT_Q8_0",
            "-DNARROW_N",
            "-DBK32",
            "-DBM32",
            "-DBATCHED_HEADS",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_n128_bh_bm16",
        &[
            "-DFMT_Q8_0",
            "-DNARROW_N",
            "-DBK32",
            "-DBM16",
            "-DBATCHED_HEADS",
        ],
    ),
    // Non-coopmat batched multi-head Q8_0 FMA GEMM (`BM=64, BN=64, BK=32`, no subgroup ops or
    // cooperative matrices): serves three-step `Op::Mla` on devices without 16x16x16 f16 coopmat.
    (
        "native_gemm_fma",
        "native_gemm_fma_q8_0_bh",
        &["-DFMT_Q8_0", "-DBATCHED_HEADS"],
    ),
    // 8x8x16-fragment `_cm8` builds — Intel Arc/ANV XMX, which enumerates f16 coopmat ONLY at
    // M=8,N=8,K=16 (no 16x16x16 config; all default coopmat kernels stay dark there). Runtime
    // selection requires the device to enumerate the 8x8x16 f16 shape AND the `gemm.cm8`
    // tuning parameter (default OFF: Alchemist coopmat is a llama.cpp-documented regression;
    // the nc_mmq/nc_fma tiers stay the Arc default) — see `caps::select_f16_coopmat_shape`
    // and the adapter's `cm8_gemm_ok`. Tile: NARROW_N+BM32 (BM=32, BN=128, BK=64) — the 8x8
    // fragments double CMS_M/CMS_N (2x4 = 8 frags/warp), so the wide 64x256 tile's 4x8 = 32
    // acc frags would blow the per-lane register budget; the small tile keeps 8 frags = the
    // default build's register footprint. -DWG_THREADS=128: pinned subgroup 16 x the warp
    // math's required 8 subgroups (DG2's `dpas` is SIMD8-native; the `_cm8_sg8` float builds pin 8).
    (
        "native_gemm_warp",
        "native_gemm_warp_f16_cm8",
        &[
            "-DFMT_F16",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_bf16_cm8",
        &[
            "-DFMT_BF16",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4_0_cm8",
        &[
            "-DFMT_Q4_0",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5_0_cm8",
        &[
            "-DFMT_Q5_0",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5_1_cm8",
        &[
            "-DFMT_Q5_1",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2k_cm8",
        &[
            "-DFMT_Q2K",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q3k_cm8",
        &[
            "-DFMT_Q3K",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q4k_cm8",
        &[
            "-DFMT_Q4K",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q5k_cm8",
        &[
            "-DFMT_Q5K",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q6k_cm8",
        &[
            "-DFMT_Q6K",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q8_0_cm8",
        &[
            "-DFMT_Q8_0",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4nl_cm8",
        &[
            "-DFMT_IQ4NL",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_iq4xs_cm8",
        &[
            "-DFMT_IQ4XS",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_mxfp4_cm8",
        &[
            "-DFMT_MXFP4",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_nvfp4_cm8",
        &[
            "-DFMT_NVFP4",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q2_0_cm8",
        &[
            "-DFMT_Q2_0",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq2_0_cm8",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_q1_0_cm8",
        &[
            "-DFMT_Q1_0",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_pq1_0_cm8",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_tq1_0_cm8",
        &[
            "-DFMT_TQ1_0",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
    (
        "native_gemm_warp",
        "native_gemm_warp_ptq1_0_cm8",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DNARROW_N",
            "-DBM32",
            "-DCM_M=8",
            "-DCM_N=8",
            "-DWG_THREADS=128",
        ],
    ),
];

pub(super) const NATIVE: &[Entry] = &[
    ("native_gemm", "native_gemm_q8_0", &["-DFMT_Q8_0"]),
    ("native_gemm", "native_gemm_bf16", &["-DFMT_BF16"]),
    ("native_gemm", "native_gemm_q4_0", &["-DFMT_Q4_0"]),
    ("native_gemm", "native_gemm_q4_1", &["-DFMT_Q4_1"]),
    ("native_gemm", "native_gemm_q5_0", &["-DFMT_Q5_0"]),
    ("native_gemm", "native_gemm_q5_1", &["-DFMT_Q5_1"]),
    ("native_gemm", "native_gemm_q2k", &["-DFMT_Q2K"]),
    ("native_gemm", "native_gemm_q3k", &["-DFMT_Q3K"]),
    ("native_gemm", "native_gemm_q4k", &["-DFMT_Q4K"]),
    ("native_gemm", "native_gemm_q5k", &["-DFMT_Q5K"]),
    ("native_gemm", "native_gemm_q6k", &["-DFMT_Q6K"]),
    ("native_gemm", "native_gemm_iq4nl", &["-DFMT_IQ4NL"]),
    ("native_gemm", "native_gemm_iq4xs", &["-DFMT_IQ4XS"]),
    ("native_gemm", "native_gemm_mxfp4", &["-DFMT_MXFP4"]),
    ("native_gemm", "native_gemm_nvfp4", &["-DFMT_NVFP4"]),
    ("native_gemm", "native_gemm_tq1_0", &["-DFMT_TQ1_0"]),
    ("native_gemm", "native_gemm_q1_0", &["-DFMT_Q1_0"]),
    (
        "native_gemm",
        "native_gemm_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_gemm",
        "native_gemm_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    ("native_gemm", "native_gemm_tq2_0", &["-DFMT_TQ2_0"]),
    ("native_gemm", "native_gemm_q2_0", &["-DFMT_Q2_0"]),
    (
        "native_gemm",
        "native_gemm_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    (
        "native_gemm",
        "native_gemm_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemm",
        "native_gemm_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "native_gemm",
        "native_gemm_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "native_gemm",
        "native_gemm_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemm",
        "native_gemm_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    (
        "native_gemm",
        "native_gemm_iq1s",
        &["-DFMT_IQ1S", "-DUSE_GRID"],
    ),
    (
        "native_gemm",
        "native_gemm_iq1m",
        &["-DFMT_IQ1M", "-DUSE_GRID"],
    ),
];
