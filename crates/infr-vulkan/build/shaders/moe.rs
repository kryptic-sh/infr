//! Expert builds: the id-indexed GEMVs, the expert-grid GEMMs, the router, the bucketing passes
//! and the expert accumulate.

use super::Entry;

pub(super) const MOE: &[Entry] = &[
    // Id-indexed native GEMVs for GPU-resident MoE decode (expert chosen from a GPU buffer): one
    // .spv per weight format experts can be stored in — the FULL dense-GEMV format set (plus
    // F16/F32 for float banks), so `moe_expert_dtype_ok` never rejects a dense-supported bank.
    ("native_gemv_id", "native_id_q8_0", &["-DFMT_Q8_0"]),
    ("native_gemv_id", "native_id_q4_0", &["-DFMT_Q4_0"]),
    ("native_gemv_id", "native_id_q4_1", &["-DFMT_Q4_1"]),
    ("native_gemv_id", "native_id_q5_0", &["-DFMT_Q5_0"]),
    ("native_gemv_id", "native_id_q5_1", &["-DFMT_Q5_1"]),
    ("native_gemv_id", "native_id_q2k", &["-DFMT_Q2K"]),
    ("native_gemv_id", "native_id_q3k", &["-DFMT_Q3K"]),
    ("native_gemv_id", "native_id_q4k", &["-DFMT_Q4K"]),
    ("native_gemv_id", "native_id_q5k", &["-DFMT_Q5K"]),
    ("native_gemv_id", "native_id_q6k", &["-DFMT_Q6K"]),
    // Codebook id-GEMV (native_decode.glsl's generic FMT_IQ4NL/FMT_IQ4XS dequant already
    // exists for the dense id-less GEMV; these are the id-indexed twins so GPU-resident MoE
    // decode can pick an IQ4_NL/IQ4_XS expert from a GPU buffer too).
    ("native_gemv_id", "native_id_iq4nl", &["-DFMT_IQ4NL"]),
    ("native_gemv_id", "native_id_iq4xs", &["-DFMT_IQ4XS"]),
    // Full dense-parity id coverage (fp4 / ternary / grid i-quants / floats): every remaining
    // dtype the dense native GEMV decodes gets its id twin so `moe_expert_dtype_ok` accepts
    // everything dense accepts. Grid formats add -DUSE_GRID exactly like their dense builds (the
    // codebook LUTs are compile-time consts from native_grids.glsl — no extra binding). F16/F32
    // serve FLOAT expert banks: resident float banks bind as effective f16 (`bind_weight`
    // converts), paged float banks stage raw GGUF bytes — hence both variants exist.
    ("native_gemv_id", "native_id_mxfp4", &["-DFMT_MXFP4"]),
    ("native_gemv_id", "native_id_nvfp4", &["-DFMT_NVFP4"]),
    ("native_gemv_id", "native_id_tq1_0", &["-DFMT_TQ1_0"]),
    ("native_gemv_id", "native_id_q1_0", &["-DFMT_Q1_0"]),
    (
        "native_gemv_id",
        "native_id_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_gemv_id",
        "native_id_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    ("native_gemv_id", "native_id_tq2_0", &["-DFMT_TQ2_0"]),
    ("native_gemv_id", "native_id_q2_0", &["-DFMT_Q2_0"]),
    (
        "native_gemv_id",
        "native_id_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    (
        "native_gemv_id",
        "native_id_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id",
        "native_id_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id",
        "native_id_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id",
        "native_id_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id",
        "native_id_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id",
        "native_id_iq1s",
        &["-DFMT_IQ1S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id",
        "native_id_iq1m",
        &["-DFMT_IQ1M", "-DUSE_GRID"],
    ),
    ("native_gemv_id", "native_id_bf16", &["-DFMT_BF16"]),
    ("native_gemv_id", "native_id_f16", &["-DFMT_F16"]),
    ("native_gemv_id", "native_id_f32", &["-DFMT_F32"]),
    // Paged twins (`infr_vulkan::pager::GpuPager`): one extra LUT-buffer hop, `slot =
    // lut[expert_id]` — see native_gemv_id.comp's `-DPAGED` doc comment. Same format coverage
    // as the resident-bank kernels above (the pager only ever holds native-block formats).
    (
        "native_gemv_id",
        "native_id_q8_0_paged",
        &["-DFMT_Q8_0", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q4_0_paged",
        &["-DFMT_Q4_0", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q4_1_paged",
        &["-DFMT_Q4_1", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q5_0_paged",
        &["-DFMT_Q5_0", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q5_1_paged",
        &["-DFMT_Q5_1", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q2k_paged",
        &["-DFMT_Q2K", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q3k_paged",
        &["-DFMT_Q3K", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q4k_paged",
        &["-DFMT_Q4K", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q5k_paged",
        &["-DFMT_Q5K", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q6k_paged",
        &["-DFMT_Q6K", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq4nl_paged",
        &["-DFMT_IQ4NL", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq4xs_paged",
        &["-DFMT_IQ4XS", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_mxfp4_paged",
        &["-DFMT_MXFP4", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_nvfp4_paged",
        &["-DFMT_NVFP4", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_tq1_0_paged",
        &["-DFMT_TQ1_0", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_ptq1_0_paged",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q1_0_paged",
        &["-DFMT_Q1_0", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_pq1_0_paged",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_tq2_0_paged",
        &["-DFMT_TQ2_0", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_q2_0_paged",
        &["-DFMT_Q2_0", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_pq2_0_paged",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq2xxs_paged",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq2xs_paged",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq2s_paged",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq3xxs_paged",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq3s_paged",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq1s_paged",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_iq1m_paged",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_bf16_paged",
        &["-DFMT_BF16", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_f16_paged",
        &["-DFMT_F16", "-DPAGED"],
    ),
    (
        "native_gemv_id",
        "native_id_f32_paged",
        &["-DFMT_F32", "-DPAGED"],
    ),
    // Multi-slot id GEMV: all n_used experts in one dispatch (concurrent, no inter-expert barrier).
    ("native_gemv_id_multi", "native_idm_q8_0", &["-DFMT_Q8_0"]),
    ("native_gemv_id_multi", "native_idm_q4_0", &["-DFMT_Q4_0"]),
    ("native_gemv_id_multi", "native_idm_q4_1", &["-DFMT_Q4_1"]),
    ("native_gemv_id_multi", "native_idm_q5_0", &["-DFMT_Q5_0"]),
    ("native_gemv_id_multi", "native_idm_q5_1", &["-DFMT_Q5_1"]),
    ("native_gemv_id_multi", "native_idm_q2k", &["-DFMT_Q2K"]),
    ("native_gemv_id_multi", "native_idm_q3k", &["-DFMT_Q3K"]),
    ("native_gemv_id_multi", "native_idm_q4k", &["-DFMT_Q4K"]),
    ("native_gemv_id_multi", "native_idm_q5k", &["-DFMT_Q5K"]),
    ("native_gemv_id_multi", "native_idm_q6k", &["-DFMT_Q6K"]),
    ("native_gemv_id_multi", "native_idm_iq4nl", &["-DFMT_IQ4NL"]),
    ("native_gemv_id_multi", "native_idm_iq4xs", &["-DFMT_IQ4XS"]),
    // Full dense-parity idm coverage — same rationale/defines as the native_gemv_id set above.
    ("native_gemv_id_multi", "native_idm_mxfp4", &["-DFMT_MXFP4"]),
    ("native_gemv_id_multi", "native_idm_nvfp4", &["-DFMT_NVFP4"]),
    ("native_gemv_id_multi", "native_idm_tq1_0", &["-DFMT_TQ1_0"]),
    ("native_gemv_id_multi", "native_idm_q1_0", &["-DFMT_Q1_0"]),
    (
        "native_gemv_id_multi",
        "native_idm_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    ("native_gemv_id_multi", "native_idm_tq2_0", &["-DFMT_TQ2_0"]),
    ("native_gemv_id_multi", "native_idm_q2_0", &["-DFMT_Q2_0"]),
    (
        "native_gemv_id_multi",
        "native_idm_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq2xxs",
        &["-DFMT_IQ2XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq2xs",
        &["-DFMT_IQ2XS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq2s",
        &["-DFMT_IQ2S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq3xxs",
        &["-DFMT_IQ3XXS", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq3s",
        &["-DFMT_IQ3S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq1s",
        &["-DFMT_IQ1S", "-DUSE_GRID"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq1m",
        &["-DFMT_IQ1M", "-DUSE_GRID"],
    ),
    ("native_gemv_id_multi", "native_idm_bf16", &["-DFMT_BF16"]),
    ("native_gemv_id_multi", "native_idm_f16", &["-DFMT_F16"]),
    ("native_gemv_id_multi", "native_idm_f32", &["-DFMT_F32"]),
    // Paged twins — same LUT hop as above, for the decode/small-m multi-expert dispatch.
    (
        "native_gemv_id_multi",
        "native_idm_q8_0_paged",
        &["-DFMT_Q8_0", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q4_0_paged",
        &["-DFMT_Q4_0", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q4_1_paged",
        &["-DFMT_Q4_1", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q5_0_paged",
        &["-DFMT_Q5_0", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q5_1_paged",
        &["-DFMT_Q5_1", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q2k_paged",
        &["-DFMT_Q2K", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q3k_paged",
        &["-DFMT_Q3K", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q4k_paged",
        &["-DFMT_Q4K", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q5k_paged",
        &["-DFMT_Q5K", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q6k_paged",
        &["-DFMT_Q6K", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq4nl_paged",
        &["-DFMT_IQ4NL", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq4xs_paged",
        &["-DFMT_IQ4XS", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_mxfp4_paged",
        &["-DFMT_MXFP4", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_nvfp4_paged",
        &["-DFMT_NVFP4", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_tq1_0_paged",
        &["-DFMT_TQ1_0", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_ptq1_0_paged",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q1_0_paged",
        &["-DFMT_Q1_0", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_pq1_0_paged",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_tq2_0_paged",
        &["-DFMT_TQ2_0", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_q2_0_paged",
        &["-DFMT_Q2_0", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_pq2_0_paged",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq2xxs_paged",
        &["-DFMT_IQ2XXS", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq2xs_paged",
        &["-DFMT_IQ2XS", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq2s_paged",
        &["-DFMT_IQ2S", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq3xxs_paged",
        &["-DFMT_IQ3XXS", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq3s_paged",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq1s_paged",
        &["-DFMT_IQ1S", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_iq1m_paged",
        &["-DFMT_IQ1M", "-DUSE_GRID", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_bf16_paged",
        &["-DFMT_BF16", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_f16_paged",
        &["-DFMT_F16", "-DPAGED"],
    ),
    (
        "native_gemv_id_multi",
        "native_idm_f32_paged",
        &["-DFMT_F32", "-DPAGED"],
    ),
    // Reassociation-tolerant subgroup+NR variant of the multi-slot id GEMV (wave32, subgroupAdd,
    // no shared reduce) for the latency-STARVED Q6_K MoE expert down-projection (out_f≈2048 — the
    // largest SG win of any decode shape). NOT bit-identical (reordered accumulation); gated to
    // the Q6_K projection band in the recorder. Q6_K ONLY (mirrors the dense native_gemv_sg
    // discipline — Q4_K idm already saturates). NR ∈ {2,4,8}.
    (
        "native_gemv_id_multi_sg",
        "native_idm_q6k_sg2",
        &["-DFMT_Q6K", "-DNR=2"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_q6k_sg4",
        &["-DFMT_Q6K", "-DNR=4"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_q6k_sg8",
        &["-DFMT_Q6K", "-DNR=8"],
    ),
    // Q5_K SG id variant: the Qwen3.6-A3B UD-quant stores most expert down-projections as Q5_K
    // (not Q6_K) at the same out_f≈2048 down shape — the heavy K-quant decode still nets out on
    // wave32+subgroupAdd (A/B-confirmed a win; Q4_K stays on the tree). NR ∈ {2,4,8}.
    (
        "native_gemv_id_multi_sg",
        "native_idm_q5k_sg2",
        &["-DFMT_Q5K", "-DNR=2"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_q5k_sg4",
        &["-DFMT_Q5K", "-DNR=4"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_q5k_sg8",
        &["-DFMT_Q5K", "-DNR=8"],
    ),
    // IQ3_S SG id variant: the Qwen3.6-35B-A3B UD-IQ3_S quant stores the expert DOWN projection
    // as IQ3_S at the same out_f≈2048 shape the Q5_K/Q6_K band was cut for, and the grid
    // codebook is the heaviest unpack of the set — NR rows/workgroup ALSO amortizes
    // grid_init()'s per-workgroup LDS staging, which the one-row-per-workgroup tree kernel pays
    // for every output row (A/B-confirmed a win: native_idm_iq3s 42.0 → 34.8ms). IQ2_S is
    // deliberately absent — its mirrored gate/up shape (out_f=512) LOSES badly on this tier;
    // see native_id_sg_choice's doc for the measured numbers. NR ∈ {2,4,8}.
    (
        "native_gemv_id_multi_sg",
        "native_idm_iq3s_sg2",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DNR=2"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_iq3s_sg4",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DNR=4"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_iq3s_sg8",
        &["-DFMT_IQ3S", "-DUSE_GRID", "-DNR=8"],
    ),
    // MXFP4 SG id variant: 17-byte blocks fused into one 5-word (b128 + b32) load per sub-block,
    // vec4 activation loads shared across NR output rows, and a 16-entry float LUT in LDS.
    (
        "native_gemv_id_multi_sg",
        "native_idm_mxfp4_sg2",
        &["-DFMT_MXFP4", "-DNR=2"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_mxfp4_sg4",
        &["-DFMT_MXFP4", "-DNR=4"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_mxfp4_sg8",
        &["-DFMT_MXFP4", "-DNR=8"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_nvfp4_sg2",
        &["-DFMT_NVFP4", "-DNR=2"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_nvfp4_sg4",
        &["-DFMT_NVFP4", "-DNR=4"],
    ),
    (
        "native_gemv_id_multi_sg",
        "native_idm_nvfp4_sg8",
        &["-DFMT_NVFP4", "-DNR=8"],
    ),
    ("moe_accumulate", "moe_accumulate", &[]),
    ("moe_accumulate", "moe_accumulate_res", &["-DUSE_RES"]),
    ("moe_accumulate", "moe_accumulate_bias", &["-DDOWN_BIAS"]),
    (
        "moe_accumulate",
        "moe_accumulate_bias_res",
        &["-DDOWN_BIAS", "-DUSE_RES"],
    ),
    ("moe_accumulate_scaled", "moe_accumulate_scaled", &[]),
    (
        "moe_accumulate_scaled",
        "moe_accumulate_scaled_res",
        &["-DUSE_RES"],
    ),
    ("native_mmv_id_q4_k", "native_mmv_id_q4k", &[]),
    // Multi-row int8 dp4a id-indexed GEMV (wave32/16, subgroupAdd, NR=2, zero shared reduce):
    // shares one quant_q8 pass over `xb` across gate and up on small-batch MoE (`rows > 1`).
    ("native_mmv_id_multi", "native_mmv_idm_q4k", &["-DFMT_Q4K"]),
    ("native_mmv_id_multi", "native_mmv_idm_q5k", &["-DFMT_Q5K"]),
    ("native_mmv_id_multi", "native_mmv_idm_q6k", &["-DFMT_Q6K"]),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q8_0",
        &["-DFMT_Q8_0"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q4_0",
        &["-DFMT_Q4_0"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_iq4nl",
        &["-DFMT_IQ4NL"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_mxfp4",
        &["-DFMT_MXFP4"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_nvfp4",
        &["-DFMT_NVFP4"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q2_0",
        &["-DFMT_Q2_0"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_pq2_0",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q1_0",
        &["-DFMT_Q1_0"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_pq1_0",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_tq1_0",
        &["-DFMT_TQ1_0"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_ptq1_0",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_tq2_0",
        &["-DFMT_TQ2_0"],
    ),
    // Paged twins of the multi-row int8 dp4a id-indexed GEMV: LUT window hop over the pager arena
    // (`-DPAGED`), matching the resident format set above (plus automatic `_sg16` twins).
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q4k_paged",
        &["-DFMT_Q4K", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q5k_paged",
        &["-DFMT_Q5K", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q6k_paged",
        &["-DFMT_Q6K", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q8_0_paged",
        &["-DFMT_Q8_0", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q4_0_paged",
        &["-DFMT_Q4_0", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_iq4nl_paged",
        &["-DFMT_IQ4NL", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_mxfp4_paged",
        &["-DFMT_MXFP4", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_nvfp4_paged",
        &["-DFMT_NVFP4", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q2_0_paged",
        &["-DFMT_Q2_0", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_pq2_0_paged",
        &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_q1_0_paged",
        &["-DFMT_Q1_0", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_pq1_0_paged",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_tq1_0_paged",
        &["-DFMT_TQ1_0", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_ptq1_0_paged",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DPAGED"],
    ),
    (
        "native_mmv_id_multi",
        "native_mmv_idm_tq2_0_paged",
        &["-DFMT_TQ2_0", "-DPAGED"],
    ),
];

pub(super) const EXPERT_MMQ: &[Entry] = &[
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        // BN=128 wide-N twin of the DEFAULT (BM=64) expert tile — the big-tile sibling of the
        // `_xp32w` small-tile variant below. At the mid rows/expert band (qwen3-30B-A3B:
        // 128 experts × top-8 ⇒ ~32 rows/expert at pp512) BM=64 is already the right row tile
        // (one row-tile per expert ⇒ each expert's weight bank is staged exactly ONCE, the
        // floor); the remaining staging cost is the ACTIVATION tile, re-read once per N-tile.
        // Doubling BN to 128 halves that As traffic and halves the workgroup count, without
        // adding a second row tile (which is what makes `_xp32*` lose here — it re-reads the
        // much larger weight bank). THREADS = (64/4)·(128/4) = 512. Needs n%128.
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp128",
        &["-DEXPERT_GRID", "-DBN_TILE=128u"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        // BN=128 wide-N twin of the default BM=64 expert tile — see q4k_xp128 above.
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp128",
        &["-DEXPERT_GRID", "-DBN_TILE=128u"],
    ),
    (
        "native_gemm_mmq_q8_0",
        "native_gemm_mmq_q8_0_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q5_0",
        "native_gemm_mmq_q5_0_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q5_k",
        "native_gemm_mmq_q5k_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q5_1",
        "native_gemm_mmq_q5_1_xp",
        &["-DEXPERT_GRID"],
    ),
    // Llama-4-Scout's shipped MoE expert dtypes (gate/up=Q2_K, down=Q3_K) — see the two
    // shaders' doc comments for the block layout / sact conventions.
    (
        "native_gemm_mmq_q2_k",
        "native_gemm_mmq_q2_k_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q3_k",
        "native_gemm_mmq_q3_k_xp",
        &["-DEXPERT_GRID"],
    ),
    // Q4_0 (symmetric trivial family member) / Q4_1 (min-carrying, Q5_1 minus the highbit) /
    // IQ4_NL (codebook, 32-elem block) / IQ4_XS (codebook, 256-elem superblock) — no shipped
    // MoE GGUF in the audited cache uses Q4_0/Q4_1 for expert banks, but unsloth's UD quants
    // mix IQ4_XS into most of Qwen3.6-35B-A3B's gate/up banks (see the shader doc comments).
    (
        "native_gemm_mmq_q4_0",
        "native_gemm_mmq_q4_0_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q4_1",
        "native_gemm_mmq_q4_1_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_iq4_nl",
        "native_gemm_mmq_iq4_nl_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_iq4_xs",
        "native_gemm_mmq_iq4_xs_xp",
        &["-DEXPERT_GRID"],
    ),
    // Q2_0 (Bonsai ternary): symmetric trivial member like Q4_0 — no shipped MoE GGUF uses it
    // for expert banks (Bonsai models are dense), synthetic parity only.
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q2_0_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq2_0_xp",
        &["-DQ2_0_QK=128u", "-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q1_0_xp",
        &["-DFMT_Q1_0", "-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq1_0_xp",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq1_0_xp",
        &["-DFMT_TQ1_0", "-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_ptq1_0_xp",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq2_0_xp",
        &["-DFMT_TQ2_0", "-DEXPERT_GRID"],
    ),
    // IQ2_S (gate/up) / IQ3_S (down) — the Qwen3.6-35B-A3B-UD-IQ3_S expert pair.
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq2_s_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq3_s_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq2_s_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq3_s_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq2_s_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq3_s_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_iq2_s",
        "native_gemm_mmq_iq2_s_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_iq3_s",
        "native_gemm_mmq_iq3_s_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    // BM=32 row-tile variants of the expert-grid GEMM (see matmul_mmq_experts' `n_used` doc):
    // at small rows-per-expert (Qwen3.6-MoE's 256-expert pool averages ~16/expert at pp512)
    // the default BM=64 tile is mostly masked waste — a BM=32 tile halves that. Selected
    // per-dispatch by the recorder based on the caller's actual avg rows/expert; qwen3-30B-A3B
    // (128 experts, ~32/expert) still gets BM=64 by default at pp512, so this is additive, not
    // a blanket swap.
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        // BN=128 wide-N twin of the small tile (Q4_K/Q6_K only): halves the workgroup
        // count and the per-output As staging at the shallow-k (k=512-768) 256-expert
        // down shapes. Selected by matmul_mmq_experts when n%128==0
        // (docs/kernel-tuning.md, `moe_mmq.wide_bn_small_tile`); n%128!=0 keeps the BN=64 tile.
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xp32w",
        &["-DEXPERT_GRID", "-DBM_TILE=32u", "-DBN_TILE=128u"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        // BN=128 wide-N twin of the small tile (Q4_K/Q6_K only): halves the workgroup
        // count and the per-output As staging at the shallow-k (k=512-768) 256-expert
        // down shapes. Selected by matmul_mmq_experts when n%128==0
        // (docs/kernel-tuning.md, `moe_mmq.wide_bn_small_tile`); n%128!=0 keeps the BN=64 tile.
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xp32w",
        &["-DEXPERT_GRID", "-DBM_TILE=32u", "-DBN_TILE=128u"],
    ),
    (
        "native_gemm_mmq_q8_0",
        "native_gemm_mmq_q8_0_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q5_0",
        "native_gemm_mmq_q5_0_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q5_k",
        "native_gemm_mmq_q5k_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q5_1",
        "native_gemm_mmq_q5_1_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_k",
        "native_gemm_mmq_q2_k_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q3_k",
        "native_gemm_mmq_q3_k_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q4_0",
        "native_gemm_mmq_q4_0_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q4_1",
        "native_gemm_mmq_q4_1_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_iq4_nl",
        "native_gemm_mmq_iq4_nl_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_iq4_xs",
        "native_gemm_mmq_iq4_xs_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q2_0_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq2_0_xp32",
        &["-DQ2_0_QK=128u", "-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q1_0_xp32",
        &["-DFMT_Q1_0", "-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq1_0_xp32",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DEXPERT_GRID",
            "-DBM_TILE=32u",
        ],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq1_0_xp32",
        &["-DFMT_TQ1_0", "-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_ptq1_0_xp32",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DEXPERT_GRID",
            "-DBM_TILE=32u",
        ],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq2_0_xp32",
        &["-DFMT_TQ2_0", "-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    // PAGED expert-grid variants (Scout's batched prefill through the GpuPager arena+LUT — see the
    // shaders' PAGED doc): every dtype the batched-MoE gate (`mmq_ok`) covers; `paged_mmq_ok`
    // mirrors that gate in full (`moe_mmq_drift_test` checks the mirror).
    (
        "native_gemm_mmq_q2_k",
        "native_gemm_mmq_q2_k_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q3_k",
        "native_gemm_mmq_q3_k_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_k",
        "native_gemm_mmq_q2_k_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q3_k",
        "native_gemm_mmq_q3_k_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q4_0",
        "native_gemm_mmq_q4_0_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q4_0",
        "native_gemm_mmq_q4_0_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q2_0_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q2_0_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq2_0_xpg",
        &["-DQ2_0_QK=128u", "-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq2_0_xpg32",
        &[
            "-DQ2_0_QK=128u",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32u",
        ],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q1_0_xpg",
        &["-DFMT_Q1_0", "-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_q1_0_xpg32",
        &["-DFMT_Q1_0", "-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq1_0_xpg",
        &["-DFMT_Q1_0", "-DQ1_0_QK=64u", "-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_pq1_0_xpg32",
        &[
            "-DFMT_Q1_0",
            "-DQ1_0_QK=64u",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32u",
        ],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq1_0_xpg",
        &["-DFMT_TQ1_0", "-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq1_0_xpg32",
        &["-DFMT_TQ1_0", "-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_ptq1_0_xpg",
        &["-DFMT_TQ1_0", "-DTQ1_0_QK=128", "-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_ptq1_0_xpg32",
        &[
            "-DFMT_TQ1_0",
            "-DTQ1_0_QK=128",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32u",
        ],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq2_0_xpg",
        &["-DFMT_TQ2_0", "-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q2_0",
        "native_gemm_mmq_tq2_0_xpg32",
        &["-DFMT_TQ2_0", "-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    // Cooperative-matrix (int8 WMMA) batched-MoE expert GEMMs (`-DEXPERT_GRID`, gated behind
    // `moe.coopmat_experts` for Q4_K/Q6_K, `moe.coopmat_mxfp4` for MXFP4 and
    // `moe.coopmat_q5_0_q8_0` for Q5_0/Q8_0). `TILE_BW=64` matches
    // `MOE_EXPERT_GEMM_TILE_N`, and `TILE_BKS=2` covers `k % 64 == 0` shapes such as
    // `gpt-oss-20b` (`2880`). Each entry also gets an automatic `_gfx12` twin in `build/main.rs`.
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4k_xp",
        &[
            "-DFMT_Q4K",
            "-DEXPERT_GRID",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4k_xp32",
        &[
            "-DFMT_Q4K",
            "-DEXPERT_GRID",
            "-DTILE_BT=32u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        // 16-token tile (`_xp16`): one 16-row coopmat fragment per subgroup, for the ~16 rows
        // per active expert a small expert pool gets at 256 rows × top-8 (`moe_mmq.bm16_max_avg_rows`).
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q4k_xp16",
        &[
            "-DFMT_Q4K",
            "-DEXPERT_GRID",
            "-DTILE_BT=16u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q6k_xp",
        &[
            "-DFMT_Q6K",
            "-DEXPERT_GRID",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q6k_xp32",
        &[
            "-DFMT_Q6K",
            "-DEXPERT_GRID",
            "-DTILE_BT=32u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        // 16-token tile (`_xp16`), the q6k twin of `native_gemm_i8cm_q4k_xp16`.
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q6k_xp16",
        &[
            "-DFMT_Q6K",
            "-DEXPERT_GRID",
            "-DTILE_BT=16u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_mxfp4_xp",
        &[
            "-DFMT_MXFP4",
            "-DEXPERT_GRID",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_mxfp4_xp32",
        &[
            "-DFMT_MXFP4",
            "-DEXPERT_GRID",
            "-DTILE_BT=32u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5_0_xp",
        &[
            "-DFMT_Q5_0",
            "-DEXPERT_GRID",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q5_0_xp32",
        &[
            "-DFMT_Q5_0",
            "-DEXPERT_GRID",
            "-DTILE_BT=32u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q8_0_xp",
        &[
            "-DFMT_Q8_0",
            "-DEXPERT_GRID",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_q8_0_xp32",
        &[
            "-DFMT_Q8_0",
            "-DEXPERT_GRID",
            "-DTILE_BT=32u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
        ],
    ),
    // Opt-in VK_NV_cooperative_matrix2 per-element-rescale K-quant MoE expert GEMMs
    // (`-DEXPERT_GRID -DUSE_CM2`, layout-independent via `coopMatPerElementNV`).
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_cm2_q4k_xp",
        &[
            "-DFMT_Q4K",
            "-DEXPERT_GRID",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DUSE_CM2",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_cm2_q4k_xp32",
        &[
            "-DFMT_Q4K",
            "-DEXPERT_GRID",
            "-DTILE_BT=32u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DUSE_CM2",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_cm2_q6k_xp",
        &[
            "-DFMT_Q6K",
            "-DEXPERT_GRID",
            "-DTILE_BT=64u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DUSE_CM2",
        ],
    ),
    (
        "native_gemm_i8cm_kq",
        "native_gemm_i8cm_cm2_q6k_xp32",
        &[
            "-DFMT_Q6K",
            "-DEXPERT_GRID",
            "-DTILE_BT=32u",
            "-DTILE_BW=64u",
            "-DTILE_BKS=2u",
            "-DUSE_CM2",
        ],
    ),
    (
        "native_gemm_mmq_q4_1",
        "native_gemm_mmq_q4_1_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q4_1",
        "native_gemm_mmq_q4_1_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_iq4_nl",
        "native_gemm_mmq_iq4_nl_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_iq4_nl",
        "native_gemm_mmq_iq4_nl_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_iq4_xs",
        "native_gemm_mmq_iq4_xs_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_iq4_xs",
        "native_gemm_mmq_iq4_xs_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q8_0",
        "native_gemm_mmq_q8_0_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q8_0",
        "native_gemm_mmq_q8_0_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q5_0",
        "native_gemm_mmq_q5_0_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q5_0",
        "native_gemm_mmq_q5_0_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q5_1",
        "native_gemm_mmq_q5_1_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q5_1",
        "native_gemm_mmq_q5_1_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q4_k",
        "native_gemm_mmq_q4k_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q5_k",
        "native_gemm_mmq_q5k_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q5_k",
        "native_gemm_mmq_q5k_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_q6_k",
        "native_gemm_mmq_q6k_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    // MXFP4 / NVFP4 batched expert GEMMs (the MXFP4_MOE quant family): both share the signed
    // E2M1 codebook (kvalues_mxfp4), so they get the IQ4_NL treatment — codebook LUT → signed
    // dp4a int path, no sact. NVFP4's per-16 UE4M3 sub-block scales split each 32-block's
    // dp4a accumulation into two halves (see the shader doc). Same _xp/_xp32/_xpg/_xpg32
    // variant set as every other mmq dtype.
    (
        "native_gemm_mmq_mxfp4",
        "native_gemm_mmq_mxfp4_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_mxfp4",
        "native_gemm_mmq_mxfp4_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_mxfp4",
        "native_gemm_mmq_mxfp4_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_mxfp4",
        "native_gemm_mmq_mxfp4_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_nvfp4",
        "native_gemm_mmq_nvfp4_xp",
        &["-DEXPERT_GRID"],
    ),
    (
        "native_gemm_mmq_nvfp4",
        "native_gemm_mmq_nvfp4_xp32",
        &["-DEXPERT_GRID", "-DBM_TILE=32u"],
    ),
    (
        "native_gemm_mmq_nvfp4",
        "native_gemm_mmq_nvfp4_xpg",
        &["-DEXPERT_GRID", "-DPAGED"],
    ),
    (
        "native_gemm_mmq_nvfp4",
        "native_gemm_mmq_nvfp4_xpg32",
        &["-DEXPERT_GRID", "-DPAGED", "-DBM_TILE=32u"],
    ),
];

/// Batched-MoE fp32 expert-grid builds of `native_gemm_kq_fma.comp`: resident (`_xp` / `_xp32`
/// plus `_xp128` / `_xp32w` for Q4_K and Q6_K) and paged (`_xpg` / `_xpg32`), covering every
/// format `native_gemm_kq_fma` supports.
pub(super) const EXPERT_KQ_FMA: &[Entry] = &[
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_xp",
        &["-DFMT_Q4K", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_xp32",
        &["-DFMT_Q4K", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_xp128",
        &["-DFMT_Q4K", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_xp32w",
        &["-DFMT_Q4K", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_xpg",
        &[
            "-DFMT_Q4K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4k_xpg32",
        &[
            "-DFMT_Q4K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_xp",
        &["-DFMT_Q6K", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_xp32",
        &["-DFMT_Q6K", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_xp128",
        &["-DFMT_Q6K", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_xp32w",
        &["-DFMT_Q6K", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=128"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_xpg",
        &[
            "-DFMT_Q6K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q6k_xpg32",
        &[
            "-DFMT_Q6K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_0_xp",
        &["-DFMT_Q4_0", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_0_xp32",
        &["-DFMT_Q4_0", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_0_xpg",
        &[
            "-DFMT_Q4_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_0_xpg32",
        &[
            "-DFMT_Q4_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_0_xp",
        &["-DFMT_Q5_0", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_0_xp32",
        &["-DFMT_Q5_0", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_0_xpg",
        &[
            "-DFMT_Q5_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_0_xpg32",
        &[
            "-DFMT_Q5_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q8_0_xp",
        &["-DFMT_Q8_0", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q8_0_xp32",
        &["-DFMT_Q8_0", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q8_0_xpg",
        &[
            "-DFMT_Q8_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q8_0_xpg32",
        &[
            "-DFMT_Q8_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_1_xp",
        &["-DFMT_Q4_1", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_1_xp32",
        &["-DFMT_Q4_1", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_1_xpg",
        &[
            "-DFMT_Q4_1",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q4_1_xpg32",
        &[
            "-DFMT_Q4_1",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_1_xp",
        &["-DFMT_Q5_1", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_1_xp32",
        &["-DFMT_Q5_1", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_1_xpg",
        &[
            "-DFMT_Q5_1",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5_1_xpg32",
        &[
            "-DFMT_Q5_1",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_nl_xp",
        &["-DFMT_IQ4NL", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_nl_xp32",
        &["-DFMT_IQ4NL", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_nl_xpg",
        &[
            "-DFMT_IQ4NL",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_nl_xpg32",
        &[
            "-DFMT_IQ4NL",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5k_xp",
        &["-DFMT_Q5K", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5k_xp32",
        &["-DFMT_Q5K", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5k_xpg",
        &[
            "-DFMT_Q5K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q5k_xpg32",
        &[
            "-DFMT_Q5K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q3k_xp",
        &["-DFMT_Q3K", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q3k_xp32",
        &["-DFMT_Q3K", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q3k_xpg",
        &[
            "-DFMT_Q3K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q3k_xpg32",
        &[
            "-DFMT_Q3K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2k_xp",
        &["-DFMT_Q2K", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2k_xp32",
        &["-DFMT_Q2K", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2k_xpg",
        &[
            "-DFMT_Q2K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2k_xpg32",
        &[
            "-DFMT_Q2K",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_xs_xp",
        &["-DFMT_IQ4XS", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_xs_xp32",
        &["-DFMT_IQ4XS", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_xs_xpg",
        &[
            "-DFMT_IQ4XS",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_iq4_xs_xpg32",
        &[
            "-DFMT_IQ4XS",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2_0_xp",
        &["-DFMT_Q2_0", "-DEXPERT_GRID", "-DBM_TILE=64", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2_0_xp32",
        &["-DFMT_Q2_0", "-DEXPERT_GRID", "-DBM_TILE=32", "-DBN=64"],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2_0_xpg",
        &[
            "-DFMT_Q2_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_q2_0_xpg32",
        &[
            "-DFMT_Q2_0",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_pq2_0_xp",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DEXPERT_GRID",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_pq2_0_xp32",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DEXPERT_GRID",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_pq2_0_xpg",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=64",
            "-DBN=64",
        ],
    ),
    (
        "native_gemm_kq_fma",
        "native_gemm_kq_fma_pq2_0_xpg32",
        &[
            "-DFMT_Q2_0",
            "-DQ2_0_QK=128u",
            "-DEXPERT_GRID",
            "-DPAGED",
            "-DBM_TILE=32",
            "-DBN=64",
        ],
    ),
];

pub(super) const ROUTER: &[Entry] = &[
    ("moe_scatter_reduce", "moe_scatter_reduce", &[]),
    (
        "moe_scatter_reduce",
        "moe_scatter_reduce_res",
        &["-DUSE_RES"],
    ),
    (
        "moe_scatter_reduce",
        "moe_scatter_reduce_bias",
        &["-DDOWN_BIAS"],
    ),
    (
        "moe_scatter_reduce",
        "moe_scatter_reduce_bias_res",
        &["-DDOWN_BIAS", "-DUSE_RES"],
    ),
    ("moe_topk", "moe_topk", &[]),
    ("moe_topk", "moe_topk_router_bias", &["-DROUTER_BIAS"]),
    ("moe_topk", "moe_topk_scores", &["-DWRITE_SCORES"]),
    (
        "moe_topk",
        "moe_topk_router_bias_scores",
        &["-DROUTER_BIAS", "-DWRITE_SCORES"],
    ),
    // GPU-side residency hit-check for the opt-in paged-MoE decode handoff: reads the router's
    // routed ids and the layer's frozen LUT tape windows, writes the role GEMVs' indirect
    // dispatch args and the layer's miss flag.
    ("moe_paged_hit", "moe_paged_hit", &[]),
];

pub(super) const BUCKET: &[Entry] = &[
    ("moe_bucket_count", "moe_bucket_count", &[]),
    ("moe_bucket_scan", "moe_bucket_scan", &[]),
    ("moe_bucket_scatter", "moe_bucket_scatter", &[]),
    (
        "moe_bucket_scatter",
        "moe_bucket_scatter_scaled",
        &["-DDSCALE"],
    ),
    (
        "moe_bucket_scatter",
        "moe_bucket_scatter_ids",
        &["-DBUCKET_IDS"],
    ),
    (
        "moe_bucket_scatter",
        "moe_bucket_scatter_scaled_ids",
        &["-DDSCALE", "-DBUCKET_IDS"],
    ),
    ("add_scaled_id", "add_scaled_id", &[]),
    // llama4 weight-before-FFN: in-place per-row scale of gate/up outputs by the routing
    // weight (see Op::MoeFfn's `weight_before`).
    ("moe_weight_scale", "moe_weight_scale", &[]),
    // Per-expert input-side weight scale (`Op::MoeFfn::in_scale`): `y[row, i] *= scale[ids[row]]`.
    ("moe_id_scale", "moe_id_scale", &[]),
    // Expert-parallel (multi-GPU EP) band remap: rewrite router-selected GLOBAL expert ids into
    // this rank's LOCAL expert-shard indices (out-of-band → id 0, weight 0). See Op::MoeFfn's
    // `ep_band`.
    ("moe_ep_band_remap", "moe_ep_band_remap", &[]),
];
