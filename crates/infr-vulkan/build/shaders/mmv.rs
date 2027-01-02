//! Matrix-vector builds: the float-weight linears, the dequant and int8 GEMVs and their
//! multi-row forms.

use super::Entry;

pub(super) const LINEAR: &[Entry] = &[
    ("native_gemv_f16_anyk", "native_gemv_f16_anyk", &[]),
    // Opt-in VK_NV_cooperative_vector decode GEMVs (`gemv.coopvec = true`): F16 (with per-32-block
    // power-of-two overflow protection), Q8_0, Q4_K, raw INT8, and E4M3 FP8. Default-off;
    // compile-checked and spirv-val validated, ready for NVIDIA Ada/Blackwell.
    ("native_gemv_f16_coopvec", "native_f16_coopvec", &[]),
    (
        "native_gemv_f16_coopvec",
        "native_f16_coopvec_res",
        &["-DUSE_RES"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_q8_0",
        &["-DFMT_Q8_0"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_q8_0_res",
        &["-DFMT_Q8_0", "-DUSE_RES"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_q4k",
        &["-DFMT_Q4K"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_q4k_res",
        &["-DFMT_Q4K", "-DUSE_RES"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_i8",
        &["-DFMT_INT8"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_i8_res",
        &["-DFMT_INT8", "-DUSE_RES"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_f8",
        &["-DFMT_FP8"],
    ),
    (
        "native_gemv_f16_coopvec",
        "native_coopvec_f8_res",
        &["-DFMT_FP8", "-DUSE_RES"],
    ),
    // Small-batch MoE expert twins (`moe.coopvec = true`) over F16, Q8_0, and Q4_K expert banks.
    // Default-off; compile-checked and spirv-val validated only.
    ("native_gemv_id_f16_coopvec", "native_idm_f16_coopvec", &[]),
    (
        "native_gemv_id_f16_coopvec",
        "native_idm_coopvec_q8_0",
        &["-DFMT_Q8_0"],
    ),
    (
        "native_gemv_id_f16_coopvec",
        "native_idm_coopvec_q4k",
        &["-DFMT_Q4K"],
    ),
    // !caps.f16 fallback (no shaderFloat16 ext): reads the f16 weight buffer as packed u32 +
    // unpackHalf2x16 (core GLSL) instead of a float16_t SSBO read.
    (
        "native_gemv_f16_anyk_noext",
        "native_gemv_f16_anyk_noext",
        &[],
    ),
    ("native_gemv_bf16_anyk", "native_gemv_bf16_anyk", &[]),
    ("native_gemv_f32", "native_gemv_f32", &[]),
    ("native_gemv_f32_mo", "native_gemv_f32_mo", &[]),
    // Decode K-quant GEMV on f32 activations for GPUs without fast int8 dot (GCN).
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q4k",
        &["-DFMT_Q4K"],
    ),
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q4k_res",
        &["-DFMT_Q4K", "-DUSE_RES"],
    ),
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q6k",
        &["-DFMT_Q6K"],
    ),
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q6k_res",
        &["-DFMT_Q6K", "-DUSE_RES"],
    ),
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q4k_nr4",
        &["-DFMT_Q4K", "-DNR=4"],
    ),
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q4k_res_nr4",
        &["-DFMT_Q4K", "-DUSE_RES", "-DNR=4"],
    ),
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q6k_nr4",
        &["-DFMT_Q6K", "-DNR=4"],
    ),
    // Multi-row (verify) twin of the kq_fma decode GEMV above (MR=4 rows per workgroup
    // sharing each superblock's weight-word load — see native_gemv_kq_fma_mrow.comp). No
    // USE_RES builds: a multi-row fused add on this route records Linear then Add.
    (
        "native_gemv_kq_fma_mrow",
        "native_gemv_kq_fma_mrow_q4k",
        &["-DFMT_Q4K"],
    ),
    (
        "native_gemv_kq_fma_mrow",
        "native_gemv_kq_fma_mrow_q6k",
        &["-DFMT_Q6K"],
    ),
    (
        "native_gemv_kq_fma_mrow",
        "native_gemv_kq_fma_mrow_q4k_nr4",
        &["-DFMT_Q4K", "-DNR=4"],
    ),
    (
        "native_gemv_kq_fma_mrow",
        "native_gemv_kq_fma_mrow_q6k_nr4",
        &["-DFMT_Q6K", "-DNR=4"],
    ),
];

pub(super) const KQ_WARP: &[Entry] = &[
    (
        "native_gemv_kq_fma",
        "native_gemv_kq_fma_q6k_res_nr4",
        &["-DFMT_Q6K", "-DUSE_RES", "-DNR=4"],
    ),
    // 1-warp (local_size_x = 32), zero-barrier fp32 K-quant decode GEMV + bit-identical
    // multi-row verify twin (`native_gemv_kq_warp.comp` / `native_gemv_kq_warp_mrow.comp`).
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q4k",
        &["-DFMT_Q4K"],
    ),
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q4k_res",
        &["-DFMT_Q4K", "-DUSE_RES"],
    ),
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q6k",
        &["-DFMT_Q6K"],
    ),
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q6k_res",
        &["-DFMT_Q6K", "-DUSE_RES"],
    ),
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q4k_nr4",
        &["-DFMT_Q4K", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q4k_res_nr4",
        &["-DFMT_Q4K", "-DUSE_RES", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q6k_nr4",
        &["-DFMT_Q6K", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp",
        "native_gemv_kq_warp_q6k_res_nr4",
        &["-DFMT_Q6K", "-DUSE_RES", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "native_gemv_kq_warp_mrow_q4k",
        &["-DFMT_Q4K"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "native_gemv_kq_warp_mrow_q6k",
        &["-DFMT_Q6K"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "native_gemv_kq_warp_mrow_q4k_nr4",
        &["-DFMT_Q4K", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "native_gemv_kq_warp_mrow_q6k_nr4",
        &["-DFMT_Q6K", "-DNR=4"],
    ),
    // The same kernels on quant_q8's int8 activations (`gemv.kq_warp_act = exp_int8`).
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q4k",
        &["-DFMT_Q4K", "-DINT8"],
    ),
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q4k_nr4",
        &["-DFMT_Q4K", "-DINT8", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q4k_res",
        &["-DFMT_Q4K", "-DINT8", "-DUSE_RES"],
    ),
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q4k_res_nr4",
        &["-DFMT_Q4K", "-DINT8", "-DUSE_RES", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q6k",
        &["-DFMT_Q6K", "-DINT8"],
    ),
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q6k_nr4",
        &["-DFMT_Q6K", "-DINT8", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q6k_res",
        &["-DFMT_Q6K", "-DINT8", "-DUSE_RES"],
    ),
    (
        "native_gemv_kq_warp",
        "exp_native_gemv_kq_warp_i8_q6k_res_nr4",
        &["-DFMT_Q6K", "-DINT8", "-DUSE_RES", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "exp_native_gemv_kq_warp_mrow_i8_q4k",
        &["-DFMT_Q4K", "-DINT8"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "exp_native_gemv_kq_warp_mrow_i8_q4k_nr4",
        &["-DFMT_Q4K", "-DINT8", "-DNR=4"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "exp_native_gemv_kq_warp_mrow_i8_q6k",
        &["-DFMT_Q6K", "-DINT8"],
    ),
    (
        "native_gemv_kq_warp_mrow",
        "exp_native_gemv_kq_warp_mrow_i8_q6k_nr4",
        &["-DFMT_Q6K", "-DINT8", "-DNR=4"],
    ),
    ("native_gemv_f32", "native_gemv_f32_mrow8", &["-DMROW=8"]),
    // One row, vec4 K stream: the decode-hot router GEMV (ERNIE-4.5 2560→64, qwen3moe
    // 2048→128) — see `Recorder::linear_f32_at`.
    (
        "native_gemv_f32",
        "native_gemv_f32_v4",
        &["-DMROW=1", "-DVEC4"],
    ),
    (
        "native_gemv_f32",
        "native_gemv_f32_mrow4_v4",
        &["-DMROW=4", "-DVEC4"],
    ),
    (
        "native_gemv_f32",
        "native_gemv_f32_mrow8_v4",
        &["-DMROW=8", "-DVEC4"],
    ),
    ("e2b_gate", "e2b_gate", &[]),
    ("native_gemm_ab_f32", "native_gemm_ab_f32", &[]),
    ("native_gemv_f16_anyk_res", "native_gemv_f16_anyk_res", &[]),
];

pub(super) const GEMV: &[Entry] = &[
    // Native-block dequant GEMVs: one .spv per (quant format, residual) from one source.
    // BF16 uses the dedicated coalesced uvec4 shader (native_gemv_bf16.comp).
    ("native_gemv", "native_q8_0", &["-DFMT_Q8_0"]),
    ("native_gemv_bf16", "native_bf16", &[]),
    ("native_gemv_bf16", "native_bf16_res", &["-DUSE_RES"]),
    ("native_gemv_bf16", "native_bf16_dot", &["-DUSE_BF16_DOT"]),
    (
        "native_gemv_bf16",
        "native_bf16_dot_res",
        &["-DUSE_BF16_DOT", "-DUSE_RES"],
    ),
    ("native_gemv_bf16", "native_bf16_sgrot", &["-DUSE_SGROT"]),
    (
        "native_gemv_bf16",
        "native_bf16_sgrot_res",
        &["-DUSE_SGROT", "-DUSE_RES"],
    ),
    // F16 builds of the same body; `_rm<n>` owns n output rows per workgroup
    // (`gemv.f16_rows`).
    ("native_gemv_bf16", "native_f16", &["-DFMT_F16"]),
    (
        "native_gemv_bf16",
        "native_f16_res",
        &["-DFMT_F16", "-DUSE_RES"],
    ),
    (
        "native_gemv_bf16",
        "native_f16_rm2",
        &["-DFMT_F16", "-DNR=2"],
    ),
    (
        "native_gemv_bf16",
        "native_f16_rm2_res",
        &["-DFMT_F16", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_gemv_bf16",
        "native_f16_rm4",
        &["-DFMT_F16", "-DNR=4"],
    ),
    (
        "native_gemv_bf16",
        "native_f16_rm4_res",
        &["-DFMT_F16", "-DNR=4", "-DUSE_RES"],
    ),
    (
        "native_gemv",
        "native_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv",
        "native_iq2xxs_res",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv",
        "native_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "native_gemv",
        "native_iq2xs_res",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DUSE_RES"],
    ),
    ("native_gemv", "native_iq2s", &["-DFMT_IQ2S", "-DUSE_GRID"]),
    (
        "native_gemv",
        "native_iq2s_res",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv",
        "native_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv",
        "native_iq3xxs_res",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DUSE_RES"],
    ),
    ("native_gemv", "native_iq3s", &["-DFMT_IQ3S", "-DUSE_GRID"]),
    (
        "native_gemv",
        "native_iq3s_res",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DUSE_RES"],
    ),
    ("native_gemv", "native_iq1s", &["-DFMT_IQ1S", "-DUSE_GRID"]),
    (
        "native_gemv",
        "native_iq1s_res",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DUSE_RES"],
    ),
    ("native_gemv", "native_iq1m", &["-DFMT_IQ1M", "-DUSE_GRID"]),
    (
        "native_gemv",
        "native_iq1m_res",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DUSE_RES"],
    ),
    ("native_gemv", "native_iq4nl", &["-DFMT_IQ4NL"]),
    (
        "native_gemv",
        "native_iq4nl_res",
        &["-DFMT_IQ4NL", "-DUSE_RES"],
    ),
    ("native_gemv", "native_iq4xs", &["-DFMT_IQ4XS"]),
    (
        "native_gemv",
        "native_iq4xs_res",
        &["-DFMT_IQ4XS", "-DUSE_RES"],
    ),
    ("native_gemv", "native_mxfp4", &["-DFMT_MXFP4"]),
    (
        "native_gemv",
        "native_mxfp4_res",
        &["-DFMT_MXFP4", "-DUSE_RES"],
    ),
    ("native_gemv", "native_nvfp4", &["-DFMT_NVFP4"]),
    (
        "native_gemv",
        "native_nvfp4_res",
        &["-DFMT_NVFP4", "-DUSE_RES"],
    ),
    ("native_gemv", "native_tq1_0", &["-DFMT_TQ1_0"]),
    (
        "native_gemv",
        "native_tq1_0_res",
        &["-DFMT_TQ1_0", "-DUSE_RES"],
    ),
    // Q1_0 (1-bit signs, 128-element blocks) and Prism ML's PQ1_0 (its codec on 64-element
    // blocks), one decode.
    ("native_gemv", "native_q1_0", &["-DFMT_Q1_0"]),
    (
        "native_gemv",
        "native_q1_0_res",
        &["-DFMT_Q1_0", "-DUSE_RES"],
    ),
    (
        "native_gemv",
        "native_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_gemv",
        "native_pq1_0_res",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DUSE_RES"],
    ),
    // PTQ1_0 (Prism ML): TQ1_0's codec on 128-element blocks, the same decode.
    (
        "native_gemv",
        "native_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    (
        "native_gemv",
        "native_ptq1_0_res",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DUSE_RES"],
    ),
    ("native_gemv", "native_tq2_0", &["-DFMT_TQ2_0"]),
    (
        "native_gemv",
        "native_tq2_0_res",
        &["-DFMT_TQ2_0", "-DUSE_RES"],
    ),
    ("native_gemv", "native_q2_0", &["-DFMT_Q2_0"]),
    (
        "native_gemv",
        "native_q2_0_res",
        &["-DFMT_Q2_0", "-DUSE_RES"],
    ),
    // PQ2_0 (Prism ML): the Q2_0 codec on 128-element blocks, the same decode at Q2_0_QK=128.
    (
        "native_gemv",
        "native_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    (
        "native_gemv",
        "native_pq2_0_res",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DUSE_RES"],
    ),
    ("native_gemv", "native_q4_0", &["-DFMT_Q4_0"]),
    (
        "native_gemv",
        "native_q4_0_res",
        &["-DFMT_Q4_0", "-DUSE_RES"],
    ),
    ("native_gemv", "native_q4_1", &["-DFMT_Q4_1"]),
    (
        "native_gemv",
        "native_q4_1_res",
        &["-DFMT_Q4_1", "-DUSE_RES"],
    ),
    ("native_gemv", "native_q5_0", &["-DFMT_Q5_0"]),
    (
        "native_gemv",
        "native_q5_0_res",
        &["-DFMT_Q5_0", "-DUSE_RES"],
    ),
    ("native_gemv", "native_q5_1", &["-DFMT_Q5_1"]),
    (
        "native_gemv",
        "native_q5_1_res",
        &["-DFMT_Q5_1", "-DUSE_RES"],
    ),
    ("native_gemv", "native_q2k", &["-DFMT_Q2K"]),
    ("native_gemv", "native_q2k_res", &["-DFMT_Q2K", "-DUSE_RES"]),
    ("native_gemv", "native_q3k", &["-DFMT_Q3K"]),
    ("native_gemv", "native_q3k_res", &["-DFMT_Q3K", "-DUSE_RES"]),
    ("native_gemv", "native_q4k", &["-DFMT_Q4K"]),
    ("native_gemv", "native_q4k_res", &["-DFMT_Q4K", "-DUSE_RES"]),
    ("native_gemv", "native_q5k", &["-DFMT_Q5K"]),
    ("native_gemv", "native_q5k_res", &["-DFMT_Q5K", "-DUSE_RES"]),
    ("native_gemv", "native_q6k", &["-DFMT_Q6K"]),
    ("native_gemv", "native_q6k_res", &["-DFMT_Q6K", "-DUSE_RES"]),
    // Multi-output-row decode GEMV (RM rows/workgroup) — bit-identical to the RM=1 GEMV per
    // row, but RM× the in-flight weight streams per wave to saturate DRAM on the low-out_f
    // (out_f≈4096) projection GEMVs. K-quant dense/MoE-hot formats only.
    ("native_gemv_rm", "native_q4k_rm2", &["-DFMT_Q4K", "-DRM=2"]),
    (
        "native_gemv_rm",
        "native_q4k_rm2_res",
        &["-DFMT_Q4K", "-DRM=2", "-DUSE_RES"],
    ),
    ("native_gemv_rm", "native_q4k_rm4", &["-DFMT_Q4K", "-DRM=4"]),
    (
        "native_gemv_rm",
        "native_q4k_rm4_res",
        &["-DFMT_Q4K", "-DRM=4", "-DUSE_RES"],
    ),
    ("native_gemv_rm", "native_q6k_rm2", &["-DFMT_Q6K", "-DRM=2"]),
    (
        "native_gemv_rm",
        "native_q6k_rm2_res",
        &["-DFMT_Q6K", "-DRM=2", "-DUSE_RES"],
    ),
    ("native_gemv_rm", "native_q6k_rm4", &["-DFMT_Q6K", "-DRM=4"]),
    (
        "native_gemv_rm",
        "native_q6k_rm4_res",
        &["-DFMT_Q6K", "-DRM=4", "-DUSE_RES"],
    ),
    // ── RM kernel builds picked by `gemv.variant` (`reg` by default) ──────────────────────────
    // Subgroup shuffle tree-reduce (replaces shared-mem + 2 barriers per row)
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_sg",
        &["-DFMT_Q4K", "-DRM=2", "-DVARIANT_SG"],
    ),
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_sg_res",
        &["-DFMT_Q4K", "-DRM=2", "-DUSE_RES", "-DVARIANT_SG"],
    ),
    // Double-buffered dequant (pre-load next dqblk during current dot product)
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_dbuf",
        &["-DFMT_Q4K", "-DRM=2", "-DVARIANT_DBUF"],
    ),
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_dbuf_res",
        &["-DFMT_Q4K", "-DRM=2", "-DUSE_RES", "-DVARIANT_DBUF"],
    ),
    // 128-thread workgroup (2x memory requests in flight)
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_wg128",
        &["-DFMT_Q4K", "-DRM=2", "-DVARIANT_WG128"],
    ),
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_wg128_res",
        &["-DFMT_Q4K", "-DRM=2", "-DUSE_RES", "-DVARIANT_WG128"],
    ),
    // Register reduce via subgroup ops; a workgroup of several subgroups shares one slot each
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_reg",
        &["-DFMT_Q4K", "-DRM=2", "-DVARIANT_REG"],
    ),
    (
        "native_gemv_rm_v2",
        "native_q4k_rm2_reg_res",
        &["-DFMT_Q4K", "-DRM=2", "-DUSE_RES", "-DVARIANT_REG"],
    ),
    // Q6K subgroup variant
    (
        "native_gemv_rm_v2",
        "native_q6k_rm2_sg",
        &["-DFMT_Q6K", "-DRM=2", "-DVARIANT_SG"],
    ),
    (
        "native_gemv_rm_v2",
        "native_q6k_rm2_sg_res",
        &["-DFMT_Q6K", "-DRM=2", "-DUSE_RES", "-DVARIANT_SG"],
    ),
    // Reassociation-tolerant subgroup + NUM_ROWS decode GEMV (subgroupAdd, no shared reduce) for
    // the latency-STARVED out_f≈2048-8192 Q6_K projections (ffn_down / o / attn_qkv). NOT
    // bit-identical to the tree GEMV (reordered accumulation); gated to that band only. Q6_K
    // ONLY: no Q4_K SG build exists (see `native_sg_choice`). The subgroup width and the rows of
    // a workgroup are specialization constants (params.glsl), so one module serves them all.
    ("native_gemv_sg", "native_q6k_sg", &["-DFMT_Q6K"]),
    (
        "native_gemv_sg",
        "native_q6k_sg_res",
        &["-DFMT_Q6K", "-DUSE_RES"],
    ),
    // Multi-row GEMV (m = 2..8: spec verify / short suffix prefill) — mainstream dense
    // projection formats only; the rest fall back to the tiled GEMM. Every build has its
    // `-DUSE_RES` residual-epilogue twin (`native_mrow_*_res`), for a multi-row fused Linear+Add.
    ("native_gemv_mrow", "native_mrow_q8_0", &["-DFMT_Q8_0"]),
    (
        "native_gemv_mrow",
        "native_mrow_q8_0_res",
        &["-DFMT_Q8_0", "-DUSE_RES"],
    ),
    ("native_gemv_bf16", "native_mrow_bf16", &["-DMROW"]),
    (
        "native_gemv_bf16",
        "native_mrow_bf16_dot",
        &["-DMROW", "-DUSE_BF16_DOT"],
    ),
    (
        "native_gemv_bf16",
        "native_mrow_bf16_sgrot",
        &["-DMROW", "-DUSE_SGROT"],
    ),
    (
        "native_gemv_bf16",
        "native_mrow_f16",
        &["-DMROW", "-DFMT_F16"],
    ),
    (
        "native_gemv_bf16",
        "native_mrow_f16_rm2",
        &["-DMROW", "-DFMT_F16", "-DNR=2"],
    ),
    (
        "native_gemv_bf16",
        "native_mrow_f16_rm4",
        &["-DMROW", "-DFMT_F16", "-DNR=4"],
    ),
    (
        "native_gemv_bf16",
        "native_mrow_f16_m16",
        &["-DMROW", "-DFMT_F16", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    ("native_gemv_mrow", "native_mrow_q4_0", &["-DFMT_Q4_0"]),
    (
        "native_gemv_mrow",
        "native_mrow_q4_0_res",
        &["-DFMT_Q4_0", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q4_1", &["-DFMT_Q4_1"]),
    (
        "native_gemv_mrow",
        "native_mrow_q4_1_res",
        &["-DFMT_Q4_1", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_mxfp4", &["-DFMT_MXFP4"]),
    (
        "native_gemv_mrow",
        "native_mrow_mxfp4_res",
        &["-DFMT_MXFP4", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_nvfp4", &["-DFMT_NVFP4"]),
    (
        "native_gemv_mrow",
        "native_mrow_nvfp4_res",
        &["-DFMT_NVFP4", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q5_0", &["-DFMT_Q5_0"]),
    (
        "native_gemv_mrow",
        "native_mrow_q5_0_res",
        &["-DFMT_Q5_0", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q5_1", &["-DFMT_Q5_1"]),
    (
        "native_gemv_mrow",
        "native_mrow_q5_1_res",
        &["-DFMT_Q5_1", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q2k", &["-DFMT_Q2K"]),
    (
        "native_gemv_mrow",
        "native_mrow_q2k_res",
        &["-DFMT_Q2K", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q3k", &["-DFMT_Q3K"]),
    (
        "native_gemv_mrow",
        "native_mrow_q3k_res",
        &["-DFMT_Q3K", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q4k", &["-DFMT_Q4K"]),
    (
        "native_gemv_mrow",
        "native_mrow_q4k_res",
        &["-DFMT_Q4K", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q5k", &["-DFMT_Q5K"]),
    (
        "native_gemv_mrow",
        "native_mrow_q5k_res",
        &["-DFMT_Q5K", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q6k", &["-DFMT_Q6K"]),
    (
        "native_gemv_mrow",
        "native_mrow_q6k_res",
        &["-DFMT_Q6K", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_iq4nl", &["-DFMT_IQ4NL"]),
    (
        "native_gemv_mrow",
        "native_mrow_iq4nl_res",
        &["-DFMT_IQ4NL", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_iq4xs", &["-DFMT_IQ4XS"]),
    (
        "native_gemv_mrow",
        "native_mrow_iq4xs_res",
        &["-DFMT_IQ4XS", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q2_0", &["-DFMT_Q2_0"]),
    (
        "native_gemv_mrow",
        "native_mrow_q2_0_res",
        &["-DFMT_Q2_0", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq2_0_res",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_q1_0", &["-DFMT_Q1_0"]),
    (
        "native_gemv_mrow",
        "native_mrow_q1_0_res",
        &["-DFMT_Q1_0", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq1_0_res",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_tq1_0", &["-DFMT_TQ1_0"]),
    (
        "native_gemv_mrow",
        "native_mrow_tq1_0_res",
        &["-DFMT_TQ1_0", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_ptq1_0_res",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DUSE_RES"],
    ),
    ("native_gemv_mrow", "native_mrow_tq2_0", &["-DFMT_TQ2_0"]),
    (
        "native_gemv_mrow",
        "native_mrow_tq2_0_res",
        &["-DFMT_TQ2_0", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xxs_res",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xs_res",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2s_res",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3xxs_res",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3s_res",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1s",
        &["-DFMT_IQ1S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1s_res",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1m",
        &["-DFMT_IQ1M", "-DUSE_GRID"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1m_res",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DUSE_RES"],
    ),
    // Wide multi-row f32 GEMV (m = 9..=16, -DMRV=GEMV_MROW_M16_ROWS) for every quantized format
    // with a native dequant GEMV, plus its -DUSE_RES fused-residual twin.
    (
        "native_gemv_mrow",
        "native_mrow_q8_0_m16",
        &["-DFMT_Q8_0", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q8_0_m16_res",
        &["-DFMT_Q8_0", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q4_0_m16",
        &["-DFMT_Q4_0", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q4_0_m16_res",
        &["-DFMT_Q4_0", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q4_1_m16",
        &["-DFMT_Q4_1", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q4_1_m16_res",
        &["-DFMT_Q4_1", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_mxfp4_m16",
        &["-DFMT_MXFP4", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_mxfp4_m16_res",
        &["-DFMT_MXFP4", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_nvfp4_m16",
        &["-DFMT_NVFP4", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_nvfp4_m16_res",
        &["-DFMT_NVFP4", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q5_0_m16",
        &["-DFMT_Q5_0", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q5_0_m16_res",
        &["-DFMT_Q5_0", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q5_1_m16",
        &["-DFMT_Q5_1", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q5_1_m16_res",
        &["-DFMT_Q5_1", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q2k_m16",
        &["-DFMT_Q2K", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q2k_m16_res",
        &["-DFMT_Q2K", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q3k_m16",
        &["-DFMT_Q3K", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q3k_m16_res",
        &["-DFMT_Q3K", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q4k_m16",
        &["-DFMT_Q4K", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q4k_m16_res",
        &["-DFMT_Q4K", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q5k_m16",
        &["-DFMT_Q5K", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q5k_m16_res",
        &["-DFMT_Q5K", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q6k_m16",
        &["-DFMT_Q6K", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q6k_m16_res",
        &["-DFMT_Q6K", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq4nl_m16",
        &["-DFMT_IQ4NL", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq4nl_m16_res",
        &["-DFMT_IQ4NL", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq4xs_m16",
        &["-DFMT_IQ4XS", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq4xs_m16_res",
        &["-DFMT_IQ4XS", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q2_0_m16",
        &["-DFMT_Q2_0", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q2_0_m16_res",
        &["-DFMT_Q2_0", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq2_0_m16",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq2_0_m16_res",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q1_0_m16",
        &["-DFMT_Q1_0", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_q1_0_m16_res",
        &["-DFMT_Q1_0", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq1_0_m16",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_pq1_0_m16_res",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_tq1_0_m16",
        &["-DFMT_TQ1_0", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_tq1_0_m16_res",
        &["-DFMT_TQ1_0", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_ptq1_0_m16",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_ptq1_0_m16_res",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_tq2_0_m16",
        &["-DFMT_TQ2_0", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_tq2_0_m16_res",
        &["-DFMT_TQ2_0", "-DMRV=GEMV_MROW_M16_ROWS", "-DUSE_RES"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xxs_m16",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xxs_m16_res",
        &[
            "-DFMT_IQ2XXS",
            "-DUSE_GRID",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xs_m16",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2xs_m16_res",
        &[
            "-DFMT_IQ2XS",
            "-DUSE_GRID",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2s_m16",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq2s_m16_res",
        &[
            "-DFMT_IQ2S",
            "-DUSE_GRID",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3xxs_m16",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3xxs_m16_res",
        &[
            "-DFMT_IQ3XXS",
            "-DUSE_GRID",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3s_m16",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq3s_m16_res",
        &[
            "-DFMT_IQ3S",
            "-DUSE_GRID",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1s_m16",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1s_m16_res",
        &[
            "-DFMT_IQ1S",
            "-DUSE_GRID",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1m_m16",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DMRV=GEMV_MROW_M16_ROWS"],
    ),
    (
        "native_gemv_mrow",
        "native_mrow_iq1m_m16_res",
        &[
            "-DFMT_IQ1M",
            "-DUSE_GRID",
            "-DMRV=GEMV_MROW_M16_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_gemv",
        "native_q8_0_res",
        &["-DFMT_Q8_0", "-DUSE_RES"],
    ),
];

pub(super) const MMV: &[Entry] = &[
    // Int8 dp4a decode GEMV (m=1, NUM_ROWS=2): one .spv per (format, residual).
    ("native_mmv", "native_mmv_q4k", &["-DFMT_Q4K"]),
    (
        "native_mmv",
        "native_mmv_q4k_res",
        &["-DFMT_Q4K", "-DUSE_RES"],
    ),
    ("native_mmv", "native_mmv_q6k", &["-DFMT_Q6K"]),
    (
        "native_mmv",
        "native_mmv_q6k_res",
        &["-DFMT_Q6K", "-DUSE_RES"],
    ),
    // Multi-warp int8 dp4a decode GEMV (llama mul_mat_vec_q block, warp-per-row subgroupAdd).
    // WARPS ∈ {4,8} rows/block × {plain,res}. No decode tier dispatches it (the decode takes
    // native_mmv_mrow at rows=1); its parity tests do.
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w4",
        &["-DFMT_Q4K", "-DWARPS=4"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w4_res",
        &["-DFMT_Q4K", "-DWARPS=4", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w8",
        &["-DFMT_Q4K", "-DWARPS=8"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w8_res",
        &["-DFMT_Q4K", "-DWARPS=8", "-DUSE_RES"],
    ),
    // Dispatch-shape sweep (Q4_K only): WARPS ∈ {1,2,16} extends the {4,8} set above. WARPS=1 is
    // llama.cpp's rm_kq_int=1 shape (one output row per workgroup, single-subgroup reduce, no
    // cross-warp anything), its AMD non-GCN mmvq config. Reached by the parity tests only, like
    // {4,8}.
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w1",
        &["-DFMT_Q4K", "-DWARPS=1"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w1_res",
        &["-DFMT_Q4K", "-DWARPS=1", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w2",
        &["-DFMT_Q4K", "-DWARPS=2"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w2_res",
        &["-DFMT_Q4K", "-DWARPS=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w16",
        &["-DFMT_Q4K", "-DWARPS=16"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q4k_w16_res",
        &["-DFMT_Q4K", "-DWARPS=16", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q6k_w4",
        &["-DFMT_Q6K", "-DWARPS=4"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q6k_w4_res",
        &["-DFMT_Q6K", "-DWARPS=4", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q6k_w8",
        &["-DFMT_Q6K", "-DWARPS=8"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q6k_w8_res",
        &["-DFMT_Q6K", "-DWARPS=8", "-DUSE_RES"],
    ),
    // Q2_K / Q3_K mmv_mw (llama.cpp's measured Intel MMVQ table: Xe2 always-MMVQ for
    // Q2/Q3/Q6_K). Q2_K adds a per-16 min term (dp4a vs packed ones); Q3_K is symmetric after
    // the −4 rebias. Same {plain,res} × WARPS∈{4,8} set as Q4K/Q6K above.
    (
        "native_mmv_mw",
        "native_mmv_mw_q2k_w4",
        &["-DFMT_Q2K", "-DWARPS=4"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q2k_w4_res",
        &["-DFMT_Q2K", "-DWARPS=4", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q2k_w8",
        &["-DFMT_Q2K", "-DWARPS=8"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q2k_w8_res",
        &["-DFMT_Q2K", "-DWARPS=8", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q3k_w4",
        &["-DFMT_Q3K", "-DWARPS=4"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q3k_w4_res",
        &["-DFMT_Q3K", "-DWARPS=4", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q3k_w8",
        &["-DFMT_Q3K", "-DWARPS=8"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q3k_w8_res",
        &["-DFMT_Q3K", "-DWARPS=8", "-DUSE_RES"],
    ),
    // Q5_K mmv_mw: the one-row int8 kernel. No decode tier dispatches it, only its parity tests
    // do (see the adapter's `mmv_mw_choice` doc). Same {plain,res} × WARPS∈{4,8} set as
    // Q2_K/Q3_K; `native_mmv_mw` is in SG16_SOURCES in build/main.rs, so `_sg16` twins get
    // compiled too and wired in `kernels::native_mmv_mw_spv`.
    (
        "native_mmv_mw",
        "native_mmv_mw_q5k_w4",
        &["-DFMT_Q5K", "-DWARPS=4"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q5k_w4_res",
        &["-DFMT_Q5K", "-DWARPS=4", "-DUSE_RES"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q5k_w8",
        &["-DFMT_Q5K", "-DWARPS=8"],
    ),
    (
        "native_mmv_mw",
        "native_mmv_mw_q5k_w8_res",
        &["-DFMT_Q5K", "-DWARPS=8", "-DUSE_RES"],
    ),
    // IQ4_XS: codebook-gather-then-dp4a (the 4-bit code indexes KV_IQ4NL -> int8 before the dot).
    ("native_mmv", "native_mmv_iq4xs", &["-DFMT_IQ4XS"]),
    (
        "native_mmv",
        "native_mmv_iq4xs_res",
        &["-DFMT_IQ4XS", "-DUSE_RES"],
    ),
    // Multi-row int8 dp4a GEMV (m=2..8): weight sub-block unpacked once, dp4a per row.
    ("native_mmv_mrow", "native_mmv_mrow_q4k", &["-DFMT_Q4K"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_m4",
        &["-DFMT_Q4K", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_m4",
        &["-DFMT_Q6K", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_o4_m4",
        &["-DFMT_Q4K", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_o4_m4",
        &["-DFMT_Q6K", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    // One row, the decode shape (`mmv_mrow.m1_decode`): no code for rows that are not there.
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_m1",
        &["-DFMT_Q4K", "-DMRV=1"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_o4_m1",
        &["-DFMT_Q4K", "-DOUTS4", "-DMRV=1"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_m1",
        &["-DFMT_Q6K", "-DMRV=1"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_o4_m1",
        &["-DFMT_Q6K", "-DOUTS4", "-DMRV=1"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_o4",
        &["-DFMT_Q4K", "-DOUTS4"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q6k", &["-DFMT_Q6K"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_o4",
        &["-DFMT_Q6K", "-DOUTS4"],
    ),
    // Fused-residual builds (-DUSE_RES) of the narrow -DMRV tier; `build/main.rs` adds the twins
    // of the other layouts. Decode (m=1) dispatches THIS shader, not native_mmv_mw.comp, on every
    // vendor, for the dtypes that need decode/verify bit-identity, since the two associate their
    // sums differently (see the adapter's `mmv_mw_choice`).
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_m4_res",
        &["-DFMT_Q4K", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_o4_m4_res",
        &[
            "-DFMT_Q4K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_m4_res",
        &["-DFMT_Q6K", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_o4_m4_res",
        &[
            "-DFMT_Q6K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    // IQ4_XS multi-row (m=1..8): codebook-gather-then-dp4a, Q4_K-style single-dp accumulation.
    ("native_mmv_mrow", "native_mmv_mrow_iq4xs", &["-DFMT_IQ4XS"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4xs_m4",
        &["-DFMT_IQ4XS", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4xs_o4",
        &["-DFMT_IQ4XS", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4xs_o4_m4",
        &["-DFMT_IQ4XS", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4xs_m4_res",
        &["-DFMT_IQ4XS", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4xs_o4_m4_res",
        &[
            "-DFMT_IQ4XS",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    // Q2_K / Q3_K multi-row (m=2..8): symmetric-decode partners for `mmv_mw_choice`'s Q2_K/Q3_K
    // decode tier (the adapter) — without these the MTP verify batch would keep the f32-exact
    // dequant mrow for a dtype whose m=1 decode already went int8, an asymmetry that
    // breaks token identity between verify and decode. Math ported from native_mmv_mw.comp's
    // FMT_Q2K/FMT_Q3K.
    ("native_mmv_mrow", "native_mmv_mrow_q2k", &["-DFMT_Q2K"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2k_m4",
        &["-DFMT_Q2K", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2k_o4",
        &["-DFMT_Q2K", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2k_o4_m4",
        &["-DFMT_Q2K", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q3k", &["-DFMT_Q3K"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q3k_m4",
        &["-DFMT_Q3K", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q3k_o4",
        &["-DFMT_Q3K", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q3k_o4_m4",
        &["-DFMT_Q3K", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    // -DUSE_RES builds — see the Q4_K/Q6_K -DUSE_RES block above; same
    // reasoning, needed here too since Q2_K/Q3_K's decode tier is policy-gated symmetric with
    // their mrow tier (`mmv_mw.decode_int8`/`mrow_int8_dtype_ok`).
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2k_m4_res",
        &["-DFMT_Q2K", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2k_o4_m4_res",
        &[
            "-DFMT_Q2K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q3k_m4_res",
        &["-DFMT_Q3K", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q3k_o4_m4_res",
        &[
            "-DFMT_Q3K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    // Q5_K multi-row int8 arm. Gated by
    // the adapter's `mrow_int8_dtype_ok` the same way as Q2_K/Q3_K (tied to the decode policy
    // set, never unconditional) so this dtype can never ship verify-int8/decode-f32-exact by
    // default — that exact split makes MTP verify tokens diverge from decode.
    // This same shader serves BOTH the m>=2 verify/prefill tier and (on AMD)
    // the rows=1 decode tier, so the -DUSE_RES twins below are required for the decode
    // Linear+Add fusion.
    ("native_mmv_mrow", "native_mmv_mrow_q5k", &["-DFMT_Q5K"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5k_m4",
        &["-DFMT_Q5K", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5k_o4",
        &["-DFMT_Q5K", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5k_o4_m4",
        &["-DFMT_Q5K", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5k_m4_res",
        &["-DFMT_Q5K", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5k_o4_m4_res",
        &[
            "-DFMT_Q5K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    // The widest -DMRV tier (2-output layout only): the MTP spec-verify batch when the rollback
    // window has a few committed rows on top of the n_max drafts, which would otherwise fall off
    // the mrow tier onto the split-K coopmat tile at a higher per-row cost.
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_m16",
        &["-DFMT_Q4K", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_m16",
        &["-DFMT_Q6K", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4xs_m16",
        &["-DFMT_IQ4XS", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2k_m16",
        &["-DFMT_Q2K", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q3k_m16",
        &["-DFMT_Q3K", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5k_m16",
        &["-DFMT_Q5K", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    // FUSE_QUANT variants — inline the activation quantization into the GEMV kernel,
    // saving the separate quant_q8 dispatch. Opt-in behind `mmv_mw.fuse_quant`.
    // Decode only (m4=true, the narrow tier); Q4_K/Q6_K only (the two dtypes on the decode
    // int8 default set that use this kernel). m4+o4+res combos; no non-m4 or non-res
    // variants needed (decode always sets m4=true, and res is for the fused-add peephole).
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_m4_fuseq",
        &["-DFMT_Q4K", "-DMRV=MMV_MROW_M4_ROWS", "-DFUSE_QUANT"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_o4_m4_fuseq",
        &[
            "-DFMT_Q4K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DFUSE_QUANT",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_m4_res_fuseq",
        &[
            "-DFMT_Q4K",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DFUSE_QUANT",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4k_o4_m4_res_fuseq",
        &[
            "-DFMT_Q4K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DFUSE_QUANT",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_m4_fuseq",
        &["-DFMT_Q6K", "-DMRV=MMV_MROW_M4_ROWS", "-DFUSE_QUANT"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_o4_m4_fuseq",
        &[
            "-DFMT_Q6K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DFUSE_QUANT",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_m4_res_fuseq",
        &[
            "-DFMT_Q6K",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DFUSE_QUANT",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q6k_o4_m4_res_fuseq",
        &[
            "-DFMT_Q6K",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DFUSE_QUANT",
            "-DUSE_RES",
        ],
    ),
    // LEGACY 32-BLOCK int8 mrow tier — Q8_0/Q4_0/Q5_0/Q4_1/Q5_1/IQ4_NL, the integer formats
    // that are not k-quants: without it their decode and small-m prefill take the f32 dequant
    // path. Their int8 packing is a port of the dp4a GEMM's mmq unpack (same
    // nibble/qh/codebook/min conventions), word-parallelized — see native_mmv_mrow.comp's
    // legacy-format section. Full {plain,o4} x {default,narrow} MR + the narrow tier's -DUSE_RES
    // fused-residual builds (`build/main.rs` adds the twins of the other layouts) + the widest MR
    // tier, the matrix Q4_K/Q5_K carry.
    ("native_mmv_mrow", "native_mmv_mrow_q8_0", &["-DFMT_Q8_0"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_m4",
        &["-DFMT_Q8_0", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_o4",
        &["-DFMT_Q8_0", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_o4_m4",
        &["-DFMT_Q8_0", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_m4_res",
        &["-DFMT_Q8_0", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_o4_m4_res",
        &[
            "-DFMT_Q8_0",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_m16",
        &["-DFMT_Q8_0", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    // Any number of rows in one dispatch: a `Linear` past the bands that no GEMM tile fits
    // (`Recorder::linear_mmv_mrow_chunked_at`; Qwen3.5's 16-output `ssm_alpha` and `ssm_beta`).
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_m16_rt",
        &["-DFMT_Q8_0", "-DMRV=MMV_MROW_M16_ROWS", "-DROW_TILES"],
    ),
    // The same on two activation codes, where the phase's GEMMs run on two (`gemm.mmq_lo`).
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q8_0_m16_rt_lo",
        &[
            "-DFMT_Q8_0",
            "-DMRV=MMV_MROW_M16_ROWS",
            "-DROW_TILES",
            "-DACT_LO",
        ],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q4_0", &["-DFMT_Q4_0"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_0_m4",
        &["-DFMT_Q4_0", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_0_o4",
        &["-DFMT_Q4_0", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_0_o4_m4",
        &["-DFMT_Q4_0", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_0_m4_res",
        &["-DFMT_Q4_0", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_0_o4_m4_res",
        &[
            "-DFMT_Q4_0",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_0_m16",
        &["-DFMT_Q4_0", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q5_0", &["-DFMT_Q5_0"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_0_m4",
        &["-DFMT_Q5_0", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_0_o4",
        &["-DFMT_Q5_0", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_0_o4_m4",
        &["-DFMT_Q5_0", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_0_m4_res",
        &["-DFMT_Q5_0", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_0_o4_m4_res",
        &[
            "-DFMT_Q5_0",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_0_m16",
        &["-DFMT_Q5_0", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q4_1", &["-DFMT_Q4_1"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_1_m4",
        &["-DFMT_Q4_1", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_1_o4",
        &["-DFMT_Q4_1", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_1_o4_m4",
        &["-DFMT_Q4_1", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_1_m4_res",
        &["-DFMT_Q4_1", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_1_o4_m4_res",
        &[
            "-DFMT_Q4_1",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q4_1_m16",
        &["-DFMT_Q4_1", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_mxfp4", &["-DFMT_MXFP4"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_mxfp4_m4",
        &["-DFMT_MXFP4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_mxfp4_o4",
        &["-DFMT_MXFP4", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_mxfp4_o4_m4",
        &["-DFMT_MXFP4", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_mxfp4_m4_res",
        &["-DFMT_MXFP4", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_mxfp4_o4_m4_res",
        &[
            "-DFMT_MXFP4",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_mxfp4_m16",
        &["-DFMT_MXFP4", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_nvfp4", &["-DFMT_NVFP4"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_nvfp4_m4",
        &["-DFMT_NVFP4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_nvfp4_o4",
        &["-DFMT_NVFP4", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_nvfp4_o4_m4",
        &["-DFMT_NVFP4", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_nvfp4_m4_res",
        &["-DFMT_NVFP4", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_nvfp4_o4_m4_res",
        &[
            "-DFMT_NVFP4",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_nvfp4_m16",
        &["-DFMT_NVFP4", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q5_1", &["-DFMT_Q5_1"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_1_m4",
        &["-DFMT_Q5_1", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_1_o4",
        &["-DFMT_Q5_1", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_1_o4_m4",
        &["-DFMT_Q5_1", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_1_m4_res",
        &["-DFMT_Q5_1", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_1_o4_m4_res",
        &[
            "-DFMT_Q5_1",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q5_1_m16",
        &["-DFMT_Q5_1", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_iq4nl", &["-DFMT_IQ4NL"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4nl_m4",
        &["-DFMT_IQ4NL", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4nl_o4",
        &["-DFMT_IQ4NL", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4nl_o4_m4",
        &["-DFMT_IQ4NL", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4nl_m4_res",
        &["-DFMT_IQ4NL", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4nl_o4_m4_res",
        &[
            "-DFMT_IQ4NL",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq4nl_m16",
        &["-DFMT_IQ4NL", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q2_0", &["-DFMT_Q2_0"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2_0_m4",
        &["-DFMT_Q2_0", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2_0_o4",
        &["-DFMT_Q2_0", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2_0_o4_m4",
        &["-DFMT_Q2_0", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2_0_m4_res",
        &["-DFMT_Q2_0", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2_0_o4_m4_res",
        &[
            "-DFMT_Q2_0",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q2_0_m16",
        &["-DFMT_Q2_0", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq2_0_m4",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq2_0_o4",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq2_0_o4_m4",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq2_0_m4_res",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq2_0_o4_m4_res",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq2_0_m16",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_q1_0", &["-DFMT_Q1_0"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q1_0_m4",
        &["-DFMT_Q1_0", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q1_0_o4",
        &["-DFMT_Q1_0", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q1_0_o4_m4",
        &["-DFMT_Q1_0", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q1_0_m4_res",
        &["-DFMT_Q1_0", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q1_0_o4_m4_res",
        &[
            "-DFMT_Q1_0",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_q1_0_m16",
        &["-DFMT_Q1_0", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq1_0_m4",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq1_0_o4",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq1_0_o4_m4",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq1_0_m4_res",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq1_0_o4_m4_res",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_pq1_0_m16",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_tq1_0", &["-DFMT_TQ1_0"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq1_0_m4",
        &["-DFMT_TQ1_0", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq1_0_o4",
        &["-DFMT_TQ1_0", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq1_0_o4_m4",
        &["-DFMT_TQ1_0", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq1_0_m4_res",
        &["-DFMT_TQ1_0", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq1_0_o4_m4_res",
        &[
            "-DFMT_TQ1_0",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq1_0_m16",
        &["-DFMT_TQ1_0", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_ptq1_0_m4",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_ptq1_0_o4",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_ptq1_0_o4_m4",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_ptq1_0_m4_res",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_ptq1_0_o4_m4_res",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_ptq1_0_m16",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    ("native_mmv_mrow", "native_mmv_mrow_tq2_0", &["-DFMT_TQ2_0"]),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq2_0_m4",
        &["-DFMT_TQ2_0", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq2_0_o4",
        &["-DFMT_TQ2_0", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq2_0_o4_m4",
        &["-DFMT_TQ2_0", "-DOUTS4", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq2_0_m4_res",
        &["-DFMT_TQ2_0", "-DMRV=MMV_MROW_M4_ROWS", "-DUSE_RES"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq2_0_o4_m4_res",
        &[
            "-DFMT_TQ2_0",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_tq2_0_m16",
        &["-DFMT_TQ2_0", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xxs_m4",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xxs_o4",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xxs_o4_m4",
        &[
            "-DFMT_IQ2XXS",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xxs_m4_res",
        &[
            "-DFMT_IQ2XXS",
            "-DUSE_GRID",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xxs_o4_m4_res",
        &[
            "-DFMT_IQ2XXS",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xxs_m16",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xs_m4",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xs_o4",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xs_o4_m4",
        &[
            "-DFMT_IQ2XS",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xs_m4_res",
        &[
            "-DFMT_IQ2XS",
            "-DUSE_GRID",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xs_o4_m4_res",
        &[
            "-DFMT_IQ2XS",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2xs_m16",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2s_m4",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2s_o4",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2s_o4_m4",
        &[
            "-DFMT_IQ2S",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2s_m4_res",
        &[
            "-DFMT_IQ2S",
            "-DUSE_GRID",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2s_o4_m4_res",
        &[
            "-DFMT_IQ2S",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq2s_m16",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3xxs_m4",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3xxs_o4",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3xxs_o4_m4",
        &[
            "-DFMT_IQ3XXS",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3xxs_m4_res",
        &[
            "-DFMT_IQ3XXS",
            "-DUSE_GRID",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3xxs_o4_m4_res",
        &[
            "-DFMT_IQ3XXS",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3xxs_m16",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3s_m4",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3s_o4",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3s_o4_m4",
        &[
            "-DFMT_IQ3S",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3s_m4_res",
        &[
            "-DFMT_IQ3S",
            "-DUSE_GRID",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3s_o4_m4_res",
        &[
            "-DFMT_IQ3S",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq3s_m16",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1s",
        &["-DFMT_IQ1S", "-DUSE_GRID"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1s_m4",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1s_o4",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1s_o4_m4",
        &[
            "-DFMT_IQ1S",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1s_m4_res",
        &[
            "-DFMT_IQ1S",
            "-DUSE_GRID",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1s_o4_m4_res",
        &[
            "-DFMT_IQ1S",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1s_m16",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1m",
        &["-DFMT_IQ1M", "-DUSE_GRID"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1m_m4",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DMRV=MMV_MROW_M4_ROWS"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1m_o4",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DOUTS4"],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1m_o4_m4",
        &[
            "-DFMT_IQ1M",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1m_m4_res",
        &[
            "-DFMT_IQ1M",
            "-DUSE_GRID",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1m_o4_m4_res",
        &[
            "-DFMT_IQ1M",
            "-DUSE_GRID",
            "-DOUTS4",
            "-DMRV=MMV_MROW_M4_ROWS",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_mrow",
        "native_mmv_mrow_iq1m_m16",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DMRV=MMV_MROW_M16_ROWS"],
    ),
    // 1-warp (32-lane) int8 dp4a Q2_0 / PQ2_0 decode GEMV + bit-identical multi-row
    // MTP-verify twin (`mmv_mw.q2_warp`: 32-K-lane `nr2`, or 2×16-K-lane `-DK16`
    // `k16_nr1`/`k16_nr2`).
    ("native_mmv_q2_warp", "native_mmv_q2_warp_nr2", &["-DNR=2"]),
    (
        "native_mmv_q2_warp",
        "native_mmv_q2_warp_nr2_res",
        &["-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q2_warp_k16_nr1",
        &["-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q2_warp_k16_nr1_res",
        &["-DK16", "-DNR=1", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q2_warp_k16_nr2",
        &["-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q2_warp_k16_nr2_res",
        &["-DK16", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_q2_warp_mrow_nr2",
        &["-DNR=2"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_q2_warp_mrow_k16_nr1",
        &["-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_q2_warp_mrow_k16_nr2",
        &["-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq2_warp_nr2",
        &["-DQ2_0_QK=128u", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq2_warp_nr2_res",
        &["-DQ2_0_QK=128u", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq2_warp_k16_nr1",
        &["-DQ2_0_QK=128u", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq2_warp_k16_nr1_res",
        &["-DQ2_0_QK=128u", "-DK16", "-DNR=1", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq2_warp_k16_nr2",
        &["-DQ2_0_QK=128u", "-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq2_warp_k16_nr2_res",
        &["-DQ2_0_QK=128u", "-DK16", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_pq2_warp_mrow_nr2",
        &["-DQ2_0_QK=128u", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_pq2_warp_mrow_k16_nr1",
        &["-DQ2_0_QK=128u", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_pq2_warp_mrow_k16_nr2",
        &["-DQ2_0_QK=128u", "-DK16", "-DNR=2"],
    ),
    // Q1_0 (QK=128) and PQ1_0 (QK=64) 1-warp decode + MTP-verify builds sharing the same body.
    (
        "native_mmv_q2_warp",
        "native_mmv_q1_warp_nr2",
        &["-DFMT_Q1_0", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q1_warp_nr2_res",
        &["-DFMT_Q1_0", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q1_warp_k16_nr1",
        &["-DFMT_Q1_0", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q1_warp_k16_nr1_res",
        &["-DFMT_Q1_0", "-DK16", "-DNR=1", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q1_warp_k16_nr2",
        &["-DFMT_Q1_0", "-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_q1_warp_k16_nr2_res",
        &["-DFMT_Q1_0", "-DK16", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_q1_warp_mrow_nr2",
        &["-DFMT_Q1_0", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_q1_warp_mrow_k16_nr1",
        &["-DFMT_Q1_0", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_q1_warp_mrow_k16_nr2",
        &["-DFMT_Q1_0", "-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq1_warp_nr2",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq1_warp_nr2_res",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq1_warp_k16_nr1",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq1_warp_k16_nr1_res",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DK16",
            "-DNR=1",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq1_warp_k16_nr2",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_pq1_warp_k16_nr2_res",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DK16",
            "-DNR=2",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_pq1_warp_mrow_nr2",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_pq1_warp_mrow_k16_nr1",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_pq1_warp_mrow_k16_nr2",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DK16", "-DNR=2"],
    ),
    // TQ1_0 (QK=256) and PTQ1_0 (QK=128) 1-warp decode + MTP-verify builds sharing the same body.
    (
        "native_mmv_q2_warp",
        "native_mmv_tq1_warp_nr2",
        &["-DFMT_TQ1_0", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_tq1_warp_nr2_res",
        &["-DFMT_TQ1_0", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_tq1_warp_k16_nr1",
        &["-DFMT_TQ1_0", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_tq1_warp_k16_nr1_res",
        &["-DFMT_TQ1_0", "-DK16", "-DNR=1", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_tq1_warp_k16_nr2",
        &["-DFMT_TQ1_0", "-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_tq1_warp_k16_nr2_res",
        &["-DFMT_TQ1_0", "-DK16", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_tq1_warp_mrow_nr2",
        &["-DFMT_TQ1_0", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_tq1_warp_mrow_k16_nr1",
        &["-DFMT_TQ1_0", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_tq1_warp_mrow_k16_nr2",
        &["-DFMT_TQ1_0", "-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_ptq1_warp_nr2",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_ptq1_warp_nr2_res",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DNR=2", "-DUSE_RES"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_ptq1_warp_k16_nr1",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_ptq1_warp_k16_nr1_res",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DK16",
            "-DNR=1",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_ptq1_warp_k16_nr2",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DK16", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp",
        "native_mmv_ptq1_warp_k16_nr2_res",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DK16",
            "-DNR=2",
            "-DUSE_RES",
        ],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_ptq1_warp_mrow_nr2",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DNR=2"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_ptq1_warp_mrow_k16_nr1",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DK16", "-DNR=1"],
    ),
    (
        "native_mmv_q2_warp_mrow",
        "native_mmv_ptq1_warp_mrow_k16_nr2",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DK16", "-DNR=2"],
    ),
];
