//! Attention builds: the partial and split-K families, decode, flash, MLA, the scalar `attn_kv`
//! kernels and the no-combine prefill.

use super::Entry;

pub(super) const ATTN: &[Entry] = &[
    ("attn_partial", "attn_partial", &[]),
    // RB=4 rows-batched pass 1, not dispatched; `attn_mrows.mode` selects the `_c256` form
    // below.
    ("attn_partial_mrows", "attn_partial_mrows", &[]),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256",
        &["-DSC_MAX=ATTN_MROWS_CHUNK"],
    ),
    // A/B escape (INFR_ATTN_HD_SPEC=0): compile out the hd=256/512 fast paths so a regression
    // on those shapes is diagnosable against the general loops (f16 form-factors only).
    ("attn_partial", "attn_partial_nohd", &["-DNO_HD_SPEC"]),
    // Row-major small-m grid (rows * g, n_chunks, nkv) for static rows > 1
    // dispatches (`attn_split.rows_x`); bit-identical to the default grid order.
    ("attn_partial", "attn_partial_rx", &["-DROWS_X"]),
    (
        "attn_partial",
        "attn_partial_nohd_rx",
        &["-DNO_HD_SPEC", "-DROWS_X"],
    ),
    ("attn_partial", "attn_partial_dyn", &["-DUSE_PARAMS"]),
    (
        "attn_partial",
        "attn_partial_dyn_nohd",
        &["-DUSE_PARAMS", "-DNO_HD_SPEC"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac",
        &["-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_nohd",
        &["-DUSE_PARAMS", "-DSELF_CHUNK", "-DNO_HD_SPEC"],
    ),
    // Planar Q8_0 KV cache: coalesced split-K decode reading Q8 blocks (halves KV read traffic).
    // K and V decouple (-DKQ8 / -DVQ8) → 3 quant combos (kq8, vq8, both) for the STATIC split.
    ("attn_partial", "attn_partial_q8", &["-DKQ8", "-DVQ8"]),
    ("attn_partial", "attn_partial_kq8", &["-DKQ8"]),
    ("attn_partial", "attn_partial_vq8", &["-DVQ8"]),
    // The coupled variant alone has a record-once build: a replayed Q8 cache runs
    // `attn_partial_dynac_q8`.
    (
        "attn_partial",
        "attn_partial_dynac_q8",
        &["-DKQ8", "-DVQ8", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_f32",
        &["-DKV_F32", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_bf16",
        &["-DKV_BF16", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    // KV-cache u64/BDA twins: `-DKV_BDA` reads the K/V cache by 64-bit device
    // address (kv_addr.glsl, wide KV2 b64 for the f16 vec4 loads / scalar kv_word for Q8) instead
    // of bound SSBOs at bindings 1/2 — the flash-decoding mirror of the scalar attn_kv's.
    // The bound builds above stay compiled — attn_partial stays DUAL-ARM (its .comp also serves
    // the quantized-KV-prefill split read off the dequant f16 scratch, which is Activations with no
    // device address → bound). Production forks to these when the KV buffers report a device address
    // (see Recorder::attn_kv_split_at / _dynac_at and adapter/lower/attention/record.rs's
    // `device_addr()` fork).
    ("attn_partial", "attn_partial_bda", &["-DKV_BDA"]),
    (
        "attn_partial",
        "attn_partial_nohd_bda",
        &["-DNO_HD_SPEC", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_bda_rx",
        &["-DKV_BDA", "-DROWS_X"],
    ),
    (
        "attn_partial",
        "attn_partial_nohd_bda_rx",
        &["-DNO_HD_SPEC", "-DKV_BDA", "-DROWS_X"],
    ),
    (
        "attn_partial",
        "attn_partial_kq8_bda",
        &["-DKQ8", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_vq8_bda",
        &["-DVQ8", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_q8_bda",
        &["-DKQ8", "-DVQ8", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_dyn_bda",
        &["-DUSE_PARAMS", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_dyn_nohd_bda",
        &["-DUSE_PARAMS", "-DNO_HD_SPEC", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_bda",
        &["-DUSE_PARAMS", "-DSELF_CHUNK", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_nohd_bda",
        &["-DUSE_PARAMS", "-DSELF_CHUNK", "-DNO_HD_SPEC", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_q8_bda",
        &["-DKQ8", "-DVQ8", "-DUSE_PARAMS", "-DSELF_CHUNK", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_f32_bda",
        &["-DKV_F32", "-DUSE_PARAMS", "-DSELF_CHUNK", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_bf16_bda",
        &["-DKV_BF16", "-DUSE_PARAMS", "-DSELF_CHUNK", "-DKV_BDA"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_bda",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DKV_BDA"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g2",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DGQA_G=2"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g2_bda",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DGQA_G=2", "-DKV_BDA"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g4",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DGQA_G=4"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g4_bda",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DGQA_G=4", "-DKV_BDA"],
    ),
    // The 16-lane twins of the six builds above (`-DSG=16`, `attn_mrows.subgroup`): the host
    // pins requiredSubgroupSize 16 for them. Named `<build>_sg16`, bound and device-address,
    // since `kv_addr` decides the form factor per call (`Recorder::attn_kv_split_impl`).
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_sg16",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DSG=16"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_bda_sg16",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DKV_BDA", "-DSG=16"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g2_sg16",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DGQA_G=2", "-DSG=16"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g2_bda_sg16",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DGQA_G=2",
            "-DKV_BDA",
            "-DSG=16",
        ],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g4_sg16",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DGQA_G=4", "-DSG=16"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_g4_bda_sg16",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DGQA_G=4",
            "-DKV_BDA",
            "-DSG=16",
        ],
    ),
    // hd <= 256 builds of `attn_partial_mrows_c256` (`-DHD_MAX=256u`), mirroring the 12 hd <= 128
    // builds above across GQA_G = 1/2/4, bound/BDA, and SG = 32/16.
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DHD_MAX=256"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_bda",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DHD_MAX=256", "-DKV_BDA"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g2",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DHD_MAX=256", "-DGQA_G=2"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g2_bda",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DHD_MAX=256",
            "-DGQA_G=2",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g4",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DHD_MAX=256", "-DGQA_G=4"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g4_bda",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DHD_MAX=256",
            "-DGQA_G=4",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_sg16",
        &["-DSC_MAX=ATTN_MROWS_CHUNK", "-DHD_MAX=256", "-DSG=16"],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_bda_sg16",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DHD_MAX=256",
            "-DKV_BDA",
            "-DSG=16",
        ],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g2_sg16",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DHD_MAX=256",
            "-DGQA_G=2",
            "-DSG=16",
        ],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g2_bda_sg16",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DHD_MAX=256",
            "-DGQA_G=2",
            "-DKV_BDA",
            "-DSG=16",
        ],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g4_sg16",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DHD_MAX=256",
            "-DGQA_G=4",
            "-DSG=16",
        ],
    ),
    (
        "attn_partial_mrows",
        "attn_partial_mrows_c256_hd256_g4_bda_sg16",
        &[
            "-DSC_MAX=ATTN_MROWS_CHUNK",
            "-DHD_MAX=256",
            "-DGQA_G=4",
            "-DKV_BDA",
            "-DSG=16",
        ],
    ),
    // PROBE (tests/attn_ktile_probe.rs only — NOTHING in production dispatches
    // these): LDS-staged K-tile flash-decoding pass 1, one whole 128-dim dot per THREAD out of
    // shared memory, so attn_partial's per-key `subgroupAdd` disappears. Four configurations:
    // two workgroup/tile sizes (64 and 128 keys), a half-depth stage (KDW=32 → half the LDS,
    // two dim passes per tile) and a KPAD=0 build whose only purpose is to MEASURE the LDS
    // bank-conflict penalty the padding avoids.
    ("attn_ktile", "attn_ktile_w64", &["-DKWG=64"]),
    (
        "attn_ktile",
        "attn_ktile_w64_nopad",
        &["-DKWG=64", "-DKPAD=0"],
    ),
    ("attn_ktile", "attn_ktile_w128", &["-DKWG=128"]),
    (
        "attn_ktile",
        "attn_ktile_w64_dw32",
        &["-DKWG=64", "-DKDW=32"],
    ),
    // PROBE (tests/attn_dsplit_probe.rs only — NOTHING in production dispatches
    // these): attn_partial's hd==128 QK loop with the subgroup-reduction WIDTH as a build-time
    // constant. `-DDSW=w` makes w lanes cooperate on one key (128/w dims each, reduced with
    // subgroupClusteredAdd(., w)) so 32/w keys are in flight per wave; DSW=32 is the shipped
    // behaviour, DSW=1 the k-tile probe's per-thread dot, DSW=8 what llama.cpp picks for this
    // shape on RDNA3. `-DDWG=128` is the second axis: llama.cpp's 4-wave workgroup vs our 2.
    ("attn_partial_dsplit", "attn_dsplit_w1", &["-DDSW=1"]),
    ("attn_partial_dsplit", "attn_dsplit_w2", &["-DDSW=2"]),
    ("attn_partial_dsplit", "attn_dsplit_w4", &["-DDSW=4"]),
    ("attn_partial_dsplit", "attn_dsplit_w8", &["-DDSW=8"]),
    ("attn_partial_dsplit", "attn_dsplit_w16", &["-DDSW=16"]),
    ("attn_partial_dsplit", "attn_dsplit_w32", &["-DDSW=32"]),
    (
        "attn_partial_dsplit",
        "attn_dsplit_w1_wg128",
        &["-DDSW=1", "-DDWG=128"],
    ),
    (
        "attn_partial_dsplit",
        "attn_dsplit_w2_wg128",
        &["-DDSW=2", "-DDWG=128"],
    ),
    (
        "attn_partial_dsplit",
        "attn_dsplit_w4_wg128",
        &["-DDSW=4", "-DDWG=128"],
    ),
    (
        "attn_partial_dsplit",
        "attn_dsplit_w8_wg128",
        &["-DDSW=8", "-DDWG=128"],
    ),
    (
        "attn_partial_dsplit",
        "attn_dsplit_w16_wg128",
        &["-DDSW=16", "-DDWG=128"],
    ),
    (
        "attn_partial_dsplit",
        "attn_dsplit_w32_wg128",
        &["-DDSW=32", "-DDWG=128"],
    ),
    // DECODE-ONLY specialization of the split-K pass 1 (`attn_decode.enabled =
    // false` falls the whole thing back to `attn_partial`). Same kernel source in the two
    // form-factors production dispatches: the STATIC push-constant build
    // (Recorder::attn_kv_split_impl, used under INFR_SEAM_REPLAY=0 and by small-m callers at
    // rows==1) and the record-once SELF_CHUNK replay build (attn_kv_split_dynac_impl, what real
    // decode runs). K/V are always read by device address, so there is no bound-SSBO twin — the
    // host gate requires it.
    ("attn_decode", "attn_decode", &[]),
    (
        "attn_decode",
        "attn_decode_dynac",
        &["-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    // `attn_split.decode_gqa_heads`: one workgroup takes 2 or 4 query heads of one kv head, so
    // each K/V row it loads serves them all (hd 128 without a window; the arithmetic of the
    // one-head builds above).
    ("attn_decode", "attn_decode_g2", &["-DGQA_G=2"]),
    (
        "attn_decode",
        "attn_decode_g2_dynac",
        &["-DGQA_G=2", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    ("attn_decode", "attn_decode_g4", &["-DGQA_G=4"]),
    (
        "attn_decode",
        "attn_decode_g4_dynac",
        &["-DGQA_G=4", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    // `attn_decode.g4_rowsplit`: 4×SIMD32 two-phase row-split (128 threads, 1 query head per
    // pinned 32-lane subgroup) for hd=128 without a window at GQA_G=4.
    (
        "attn_decode",
        "attn_decode_g4_rowsplit",
        &["-DGQA_G=4", "-DG4_ROWSPLIT"],
    ),
    (
        "attn_decode",
        "attn_decode_g4_rowsplit_dynac",
        &["-DGQA_G=4", "-DG4_ROWSPLIT", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    // The same decode-only kernel widened to the other head dims and to sliding windows,
    // as a FAMILY of build-time specializations (one kernel handling every axis at runtime is
    // just `attn_partial` again, and the whole win was deleting arms). Two axes:
    //   `-DSWA -DRING`  sliding-window layers (gemma3/gemma4 run SWA on most layers) INCLUDING
    //                   the ring cache those layers allocate (`window + ubatch` rows, position
    //                   j at row `j % rcap`). SWA always pairs with RING: the modulo is the
    //                   identity on a full-context cache, so one build covers both and the
    //                   host gate needs no cap reasoning.
    //   `-DDHD4=64/128` hd 256 / 512 (gemma4's per-layer head dims, qwen3.5) — `attn_partial`'s
    //                   dedicated hd4==64 / hd4==128 arms, ported with literal strides.
    ("attn_decode", "attn_decode_swa", &["-DSWA", "-DRING"]),
    (
        "attn_decode",
        "attn_decode_swa_dynac",
        &["-DSWA", "-DRING", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    ("attn_decode", "attn_decode_hd64", &["-DDHD4=16"]),
    (
        "attn_decode",
        "attn_decode_hd64_dynac",
        &["-DDHD4=16", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_g2",
        &["-DDHD4=16", "-DGQA_G=2"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_g2_dynac",
        &["-DDHD4=16", "-DGQA_G=2", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_g4",
        &["-DDHD4=16", "-DGQA_G=4"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_g4_dynac",
        &["-DDHD4=16", "-DGQA_G=4", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_g8",
        &["-DDHD4=16", "-DGQA_G=8"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_g8_dynac",
        &["-DDHD4=16", "-DGQA_G=8", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_swa",
        &["-DDHD4=16", "-DSWA", "-DRING"],
    ),
    (
        "attn_decode",
        "attn_decode_hd64_swa_dynac",
        &[
            "-DDHD4=16",
            "-DSWA",
            "-DRING",
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
        ],
    ),
    ("attn_decode", "attn_decode_hd256", &["-DDHD4=64"]),
    (
        "attn_decode",
        "attn_decode_hd256_dynac",
        &["-DDHD4=64", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_decode",
        "attn_decode_hd256_swa",
        &["-DDHD4=64", "-DSWA", "-DRING"],
    ),
    (
        "attn_decode",
        "attn_decode_hd256_swa_dynac",
        &[
            "-DDHD4=64",
            "-DSWA",
            "-DRING",
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
        ],
    ),
    ("attn_decode", "attn_decode_hd512", &["-DDHD4=128"]),
    (
        "attn_decode",
        "attn_decode_hd512_dynac",
        &["-DDHD4=128", "-DUSE_PARAMS", "-DSELF_CHUNK"],
    ),
    (
        "attn_decode",
        "attn_decode_hd512_swa",
        &["-DDHD4=128", "-DSWA", "-DRING"],
    ),
    (
        "attn_decode",
        "attn_decode_hd512_swa_dynac",
        &[
            "-DDHD4=128",
            "-DSWA",
            "-DRING",
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
        ],
    ),
    // Short-pipeline twins (`-DQK_SHORT`, `attn_decode.short_pipeline`): half the keys in registers
    // in the QK loop, for threads that spill in the full one (128 registers, ANV).
    (
        "attn_decode",
        "attn_decode_g2_short",
        &["-DGQA_G=2", "-DQK_SHORT"],
    ),
    (
        "attn_decode",
        "attn_decode_g2_dynac_short",
        &["-DGQA_G=2", "-DUSE_PARAMS", "-DSELF_CHUNK", "-DQK_SHORT"],
    ),
    (
        "attn_decode",
        "attn_decode_hd256_short",
        &["-DDHD4=64", "-DQK_SHORT"],
    ),
    (
        "attn_decode",
        "attn_decode_hd256_dynac_short",
        &["-DDHD4=64", "-DUSE_PARAMS", "-DSELF_CHUNK", "-DQK_SHORT"],
    ),
    (
        "attn_decode",
        "attn_decode_hd256_swa_short",
        &["-DDHD4=64", "-DSWA", "-DRING", "-DQK_SHORT"],
    ),
    (
        "attn_decode",
        "attn_decode_hd256_swa_dynac_short",
        &[
            "-DDHD4=64",
            "-DSWA",
            "-DRING",
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DQK_SHORT",
        ],
    ),
    // Lever 1 (kv-decode-perf-levers #1): mainline low-bit KV decode reads the compact GGUF
    // block format INLINE (native_decode `dq()` on the cache via `dq_addr`=k_addr/v_addr), so
    // Q4/Q5 decode moves ¼ the traffic vs the dequant→f16 prepass + f16-scratch read. K and V
    // always share the cache dtype, so both sides route through one FMT (-DKMAINLINE -DVMAINLINE).
    // Always -DKV_BDA (the inline decode reads by device address). `_nohd` twin for
    // INFR_ATTN_HD_SPEC=0 A/B (matches the f16 `attn_partial_nohd_bda`). Selected by
    // Recorder::attn_kv_split_impl's `kv_ml` arm; adapter/lower/attention/route.rs's
    // `decode_inline` gate.
    (
        "attn_partial",
        "attn_partial_ml_q4_0_bda",
        &["-DKMAINLINE", "-DVMAINLINE", "-DFMT_Q4_0", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_ml_q4_0_nohd_bda",
        &[
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q4_0",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_ml_q4_1_bda",
        &["-DKMAINLINE", "-DVMAINLINE", "-DFMT_Q4_1", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_ml_q4_1_nohd_bda",
        &[
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q4_1",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_ml_q5_0_bda",
        &["-DKMAINLINE", "-DVMAINLINE", "-DFMT_Q5_0", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_ml_q5_0_nohd_bda",
        &[
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q5_0",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_ml_q5_1_bda",
        &["-DKMAINLINE", "-DVMAINLINE", "-DFMT_Q5_1", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_ml_q5_1_nohd_bda",
        &[
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q5_1",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_ml_iq4_nl_bda",
        &["-DKMAINLINE", "-DVMAINLINE", "-DFMT_IQ4NL", "-DKV_BDA"],
    ),
    (
        "attn_partial",
        "attn_partial_ml_iq4_nl_nohd_bda",
        &[
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_IQ4NL",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    // Record-once decode replay (`-DUSE_PARAMS -DSELF_CHUNK`) inline low-bit KV builds for all
    // mainline formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`): read the compact cache
    // directly via `dqv4`, skipping the per-token f16 prepass and command-buffer re-recording.
    (
        "attn_partial",
        "attn_partial_dynac_ml_q4_0_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q4_0",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_q4_0_nohd_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q4_0",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_q4_1_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q4_1",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_q4_1_nohd_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q4_1",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_q5_0_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q5_0",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_q5_0_nohd_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q5_0",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_q5_1_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q5_1",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_q5_1_nohd_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_Q5_1",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_iq4_nl_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_IQ4NL",
            "-DKV_BDA",
        ],
    ),
    (
        "attn_partial",
        "attn_partial_dynac_ml_iq4_nl_nohd_bda",
        &[
            "-DUSE_PARAMS",
            "-DSELF_CHUNK",
            "-DKMAINLINE",
            "-DVMAINLINE",
            "-DFMT_IQ4NL",
            "-DNO_HD_SPEC",
            "-DKV_BDA",
        ],
    ),
    ("attn_qk", "attn_qk", &[]),
    ("attn_qk", "attn_qk_s16", &["-DF16_SCORES"]),
    ("attn_qk_warp", "attn_qk_warp", &[]),
    ("attn_qk_warp", "attn_qk_warp_s16", &["-DF16_SCORES"]),
    ("attn_flash", "attn_flash", &[]),
    ("attn_flash", "attn_flash_bm32", &["-DBM_TILE=32"]),
    ("attn_flash_partial", "attn_flash_partial", &[]),
    (
        "attn_flash_partial",
        "attn_flash_partial_bm32",
        &["-DBM_TILE=32"],
    ),
    // KV-cache u64/BDA twin: `-DKV_COOPMAT_BDA` reads the K/V cache by 64-bit device address
    // (kv_addr.glsl `KvMat(k_addr)/(v_addr)` coopMatLoad base) instead of the bound SSBOs at
    // bindings 1/2 — which stay bound as INERT descriptors for Recorder::sync's store→read hazard
    // edge. OPT-IN (`attn_flash.kv_bda`), default OFF: on RADV/RDNA3 the coopmat load gets no saddr
    // from a buffer_reference base, which makes the kernel longer and slower, so the bound build
    // stays the default; kept for silicon that addresses coopmat loads better. All new code is
    // under `#ifdef KV_COOPMAT_BDA`, so the base .spv above is byte-identical. Not combined with
    // the STAGE/DEQUANT builds (a separate, mutually-exclusive experimental flag family).
    (
        "attn_flash_partial",
        "attn_flash_partial_bda",
        &["-DKV_COOPMAT_BDA"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_bm32_bda",
        &["-DKV_COOPMAT_BDA", "-DBM_TILE=32"],
    ),
    // Levers 2 & 5 (kv-decode-perf-levers): shmem-staged coopMatLoad variants of the coopmat
    // prefill partial. `_stage` = f16 K/V staged into a 32-wide `KVstg` slab then coopMatLoad
    // from shmem (Lever 5, `attn_flash.stage`). `_deq_<fmt>` = the quantized KV cache decoded to
    // f16 in the stage via native_decode's coalesced `dqblk`, skipping the dequant_kv_f16
    // prepass (Lever 2, `attn_flash.dequant`). Both keep the default path (above) untouched — the
    // staging code is entirely under `#ifdef STAGE`, so the base .spv is byte-identical. bm32
    // twins mirror the base tile pick (small-m split tiles / `attn_flash.force_bm32` parity
    // coverage).
    (
        "attn_flash_partial",
        "attn_flash_partial_stage",
        &["-DSTAGE"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_stage_bm32",
        &["-DSTAGE", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q4_0",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_0"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q4_0_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_0", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q4_1",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_1"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q4_1_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_1", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q5_0",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_0"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q5_0_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_0", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q5_1",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_1"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q5_1_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_1", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_iq4_nl",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_IQ4NL"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_iq4_nl_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_IQ4NL", "-DBM_TILE=32"],
    ),
    // Planar Q8_0 in-flash dequant: decodes infr's planar Q8_0 cache (codes[cap] + scales[cap/32])
    // directly in the 32-wide KVstg slab via `attn_kv_q8_blk.glsl`, skipping `dequant_q8_f16`.
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q8_0",
        &["-DSTAGE", "-DDEQUANT", "-DKV_Q8_PLANAR"],
    ),
    (
        "attn_flash_partial",
        "attn_flash_partial_deq_q8_0_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DKV_Q8_PLANAR", "-DBM_TILE=32"],
    ),
    ("attn_flash_warp", "attn_flash_warp", &[]),
    // BM=32 tile: 31104 B shared (vs 62208 B), fits NVIDIA (48 KB) / MoltenVK (32 KB) devices
    // whose maxComputeSharedMemorySize is under the 64 KB the default BM=64 tile needs.
    ("attn_flash_warp", "attn_flash_warp_bm32", &["-DBM_TILE=32"]),
    // O in the loop-carried accumulators, rescale through a per-subgroup scratch
    // instead of the Os slab (BM*588 B: BM=64 → 37632 B, BM=32 → 18816, BM=16 → 9408).
    // Selected by `attn_flash.row_own`; bit-identical to the attn_flash_warp builds.
    ("attn_flash_own", "attn_flash_own", &[]),
    ("attn_flash_own", "attn_flash_own_bm32", &["-DBM_TILE=32"]),
    ("attn_flash_own", "attn_flash_own_bm16", &["-DBM_TILE=16"]),
    // The hd=256 accumulator-O build: HD splits across the same two column bands (WARPS_N = 2), so
    // the per-row shared footprint stays 588 B and BM=16 holds 9,408 B (inside the 32 KiB every
    // device guarantees). The hd<=128 builds above keep HD_TILE=128 (`ATTN_FLASH_MAX_HD`), so
    // their shared-O siblings' 32 KiB `Os` slabs and shared footprints are untouched.
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256",
        &["-DBM_TILE=16", "-DHD_TILE=256u"],
    ),
    // Latent-attention (MLA) 576/512 accumulator-O flash build: keys are 576 wide
    // (kv_lora_rank + qk_rope_dim), values are the first 512 columns at row stride 576
    // (MQA over the shared latent KV cache). WARPS_N=4 halves per-warp output accumulators
    // to 8 tiles (12,480 B shared at BM=16, fitting every 32 KiB device).
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd576_512",
        &[
            "-DBM_TILE=16",
            "-DHD_K_TILE=576u",
            "-DHD_V_TILE=512u",
            "-DV_STRIDE_TILE=576u",
            "-DWARPS_N_TILE=4",
        ],
    ),
    // Head-folded twin of `attn_flash_own_bm16_hd576_512` (`-DHEAD_FOLD`): each workgroup packs
    // 16 consecutive query heads of one token into the BM=16 tile over the shared latent KV head,
    // cutting decode KV bandwidth by up to 16x (e.g. 2 tiles instead of 20 for 20 heads).
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd576_512_hfold",
        &[
            "-DBM_TILE=16",
            "-DHD_K_TILE=576u",
            "-DHD_V_TILE=512u",
            "-DV_STRIDE_TILE=576u",
            "-DWARPS_N_TILE=4",
            "-DHEAD_FOLD",
        ],
    ),
    // In-flash KV dequantization at hd=256 (`attn_flash.dequant`): decodes GGUF block caches
    // (Q4_0/Q4_1/Q5_0/Q5_1) through the 32-wide KVstg slab inside `attn_flash_own` (BM=16,
    // 12,480 B shared — fits 32 KiB devices), skipping the f16 dequant prepass.
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256_deq_q4_0",
        &[
            "-DBM_TILE=16",
            "-DHD_TILE=256u",
            "-DSTAGE",
            "-DDEQUANT",
            "-DFMT_Q4_0",
        ],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256_deq_q4_1",
        &[
            "-DBM_TILE=16",
            "-DHD_TILE=256u",
            "-DSTAGE",
            "-DDEQUANT",
            "-DFMT_Q4_1",
        ],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256_deq_q5_0",
        &[
            "-DBM_TILE=16",
            "-DHD_TILE=256u",
            "-DSTAGE",
            "-DDEQUANT",
            "-DFMT_Q5_0",
        ],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256_deq_q5_1",
        &[
            "-DBM_TILE=16",
            "-DHD_TILE=256u",
            "-DSTAGE",
            "-DDEQUANT",
            "-DFMT_Q5_1",
        ],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256_deq_iq4_nl",
        &[
            "-DBM_TILE=16",
            "-DHD_TILE=256u",
            "-DSTAGE",
            "-DDEQUANT",
            "-DFMT_IQ4NL",
        ],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256_deq_q8_0",
        &[
            "-DBM_TILE=16",
            "-DHD_TILE=256u",
            "-DSTAGE",
            "-DDEQUANT",
            "-DKV_Q8_PLANAR",
        ],
    ),
    // The GQA fold over the accumulator-O build — a tile row is a (token, query
    // head) pair, so a few tokens fill the BM-row tile at depth. Off by default, selected by
    // `attn_flash.gqa_fold`; stages Q through `Ps` in BN-column passes (same BM*588 B shared).
    ("attn_flash_own", "attn_flash_own_fold", &["-DGQA_FOLD"]),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm32",
        &["-DGQA_FOLD", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm16",
        &["-DGQA_FOLD", "-DBM_TILE=16"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_hd64",
        &["-DGQA_FOLD", "-DHD_TILE=64u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm32_hd64",
        &["-DGQA_FOLD", "-DBM_TILE=32", "-DHD_TILE=64u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm16_hd64",
        &["-DGQA_FOLD", "-DBM_TILE=16", "-DHD_TILE=64u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_hd256",
        &["-DGQA_FOLD", "-DHD_TILE=256u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm32_hd256",
        &["-DGQA_FOLD", "-DBM_TILE=32", "-DHD_TILE=256u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm16_hd256",
        &["-DGQA_FOLD", "-DBM_TILE=16", "-DHD_TILE=256u"],
    ),
    // Each subgroup owns 16 rows outright (attn_flash.sg_rows): bit-identical to the above.
    ("attn_flash_sg", "attn_flash_sg", &[]),
    ("attn_flash_sg", "attn_flash_sg_hd64", &["-DHD_TILE=64u"]),
    // Prefill flash attention on 8x8x16 f16 cooperative matrices (Intel DG2 XMX,
    // `attn_flash.cm8`), at exactly these head dims; `-DGQA_G` heads of one kv group a workgroup.
    ("attn_flash_cm8", "attn_flash_cm8_hd128", &["-DHD_DIM=128"]),
    (
        "attn_flash_cm8",
        "attn_flash_cm8_hd128_g2",
        &["-DHD_DIM=128", "-DGQA_G=2u"],
    ),
    (
        "attn_flash_cm8",
        "attn_flash_cm8_hd128_g4",
        &["-DHD_DIM=128", "-DGQA_G=4u"],
    ),
    ("attn_flash_cm8", "attn_flash_cm8_hd256", &["-DHD_DIM=256"]),
    (
        "attn_flash_cm8",
        "attn_flash_cm8_hd256_g2",
        &["-DHD_DIM=256", "-DGQA_G=2u"],
    ),
    (
        "attn_flash_cm8",
        "attn_flash_cm8_hd256_g4",
        &["-DHD_DIM=256", "-DGQA_G=4u"],
    ),
    // Fresh-accumulator twins (`-DFRESH_ACC`, `attn_flash.fresh_acc`) of the hd=128, hd=64, and
    // hd=256 builds the coopmat flash prefill takes over a bound or BDA f16 cache: each KV block's
    // P.V sums in a zeroed tile added into the running O in f32. The plain builds stay
    // byte-identical. The staged and dequant-in-flash builds get none.
    ("attn_flash_sg", "attn_flash_sg_fa", &["-DFRESH_ACC"]),
    (
        "attn_flash_sg",
        "attn_flash_sg_hd64_fa",
        &["-DHD_TILE=64u", "-DFRESH_ACC"],
    ),
    ("attn_flash_own", "attn_flash_own_fa", &["-DFRESH_ACC"]),
    (
        "attn_flash_own",
        "attn_flash_own_bm32_fa",
        &["-DFRESH_ACC", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_bm16_fa",
        &["-DFRESH_ACC", "-DBM_TILE=16"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_bm16_hd256_fa",
        &["-DFRESH_ACC", "-DBM_TILE=16", "-DHD_TILE=256u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_fa",
        &["-DFRESH_ACC", "-DGQA_FOLD"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm32_fa",
        &["-DFRESH_ACC", "-DGQA_FOLD", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm16_fa",
        &["-DFRESH_ACC", "-DGQA_FOLD", "-DBM_TILE=16"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_hd64_fa",
        &["-DFRESH_ACC", "-DGQA_FOLD", "-DHD_TILE=64u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm32_hd64_fa",
        &["-DFRESH_ACC", "-DGQA_FOLD", "-DBM_TILE=32", "-DHD_TILE=64u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm16_hd64_fa",
        &["-DFRESH_ACC", "-DGQA_FOLD", "-DBM_TILE=16", "-DHD_TILE=64u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_hd256_fa",
        &["-DFRESH_ACC", "-DGQA_FOLD", "-DHD_TILE=256u"],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm32_hd256_fa",
        &[
            "-DFRESH_ACC",
            "-DGQA_FOLD",
            "-DBM_TILE=32",
            "-DHD_TILE=256u",
        ],
    ),
    (
        "attn_flash_own",
        "attn_flash_own_fold_bm16_hd256_fa",
        &[
            "-DFRESH_ACC",
            "-DGQA_FOLD",
            "-DBM_TILE=16",
            "-DHD_TILE=256u",
        ],
    ),
    ("attn_flash_warp", "attn_flash_warp_fa", &["-DFRESH_ACC"]),
    (
        "attn_flash_warp",
        "attn_flash_warp_bm32_fa",
        &["-DFRESH_ACC", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_bda_fa",
        &["-DFRESH_ACC", "-DKV_COOPMAT_BDA"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_bm32_bda_fa",
        &["-DFRESH_ACC", "-DKV_COOPMAT_BDA", "-DBM_TILE=32"],
    ),
    // Opt-in VK_NV_cooperative_matrix2 builds (`attn_flash.coopmat2`, gated on caps.coopmat2 +
    // the f16 coopmat tier): workgroup-scope S/P/O with the softmax done in-fragment
    // (coopMatPerElementNV / coopMatReduceNV). Covers hd=64/128/256/512 and MLA 576/512.
    // Compile-checked and spirv-val validated only.
    ("attn_flash_cm2", "attn_flash_cm2_hd64", &["-DHD_K=64"]),
    ("attn_flash_cm2", "attn_flash_cm2", &[]),
    ("attn_flash_cm2", "attn_flash_cm2_hd256", &["-DHD_K=256"]),
    (
        "attn_flash_cm2",
        "attn_flash_cm2_hd512",
        &["-DHD_K=512", "-DBR_TILE=32"],
    ),
    (
        "attn_flash_cm2",
        "attn_flash_cm2_hd576_512",
        &["-DHD_K=576", "-DHD_V=512", "-DBR_TILE=32"],
    ),
    // KV-cache u64/BDA twins: the hd==128 register-O DEFAULT prefill
    // kernel reading K/V by device address (`attn_flash.kv_bda`, default OFF). See the
    // attn_flash_partial_bda note above; base .spv byte-identical (all new code under the ifdef).
    (
        "attn_flash_warp",
        "attn_flash_warp_bda",
        &["-DKV_COOPMAT_BDA"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_bm32_bda",
        &["-DKV_COOPMAT_BDA", "-DBM_TILE=32"],
    ),
    // Lever 2 on the WARP kernel (kv-decode-perf-levers): dequant-in-flash that KEEPS the fast
    // register-tiled warp path (unlike attn_flash_partial's Lever-2 arm, which forfeits warp).
    // The quantized GGUF block cache is decoded to f16 in the QK/PV stage via native_decode's
    // coalesced `dqblk` (32-wide KVstg slab, +4096 B), skipping the dequant_kv_f16 prepass. The
    // staging is entirely under `#ifdef STAGE`, so the base warp .spv above stays
    // byte-identical. bm32 twins mirror the small-m deep-kv split tiles (rows 24..64) /
    // `attn_flash.force_bm32` parity.
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q4_0",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_0"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q4_0_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_0", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q4_1",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_1"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q4_1_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q4_1", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q5_0",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_0"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q5_0_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_0", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q5_1",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_1"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q5_1_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_Q5_1", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_iq4_nl",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_IQ4NL"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_iq4_nl_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DFMT_IQ4NL", "-DBM_TILE=32"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q8_0",
        &["-DSTAGE", "-DDEQUANT", "-DKV_Q8_PLANAR"],
    ),
    (
        "attn_flash_warp",
        "attn_flash_warp_deq_q8_0_bm32",
        &["-DSTAGE", "-DDEQUANT", "-DKV_Q8_PLANAR", "-DBM_TILE=32"],
    ),
    ("attn_flash_reg", "attn_flash_reg", &[]),
    // BR=64 tile: 31488 B shared (vs 62976 B) for sub-64 KB shared devices (NVIDIA, MoltenVK).
    ("attn_flash_reg", "attn_flash_reg_br64", &["-DBR_TILE=64"]),
    // KV-cache u64/BDA twins: K/V by device address (`attn_flash.kv_bda`
    // =1, default OFF). See the attn_flash_partial_bda note; base .spv byte-identical.
    (
        "attn_flash_reg",
        "attn_flash_reg_bda",
        &["-DKV_COOPMAT_BDA"],
    ),
    (
        "attn_flash_reg",
        "attn_flash_reg_br64_bda",
        &["-DKV_COOPMAT_BDA", "-DBR_TILE=64"],
    ),
    ("attn_flash_combine", "attn_flash_combine", &[]),
    (
        "attn_flash_combine",
        "attn_flash_combine_sinks",
        &["-DSINKS"],
    ),
    ("attn_softmax", "attn_softmax", &[]),
    ("attn_softmax", "attn_softmax_s16", &["-DF16_SCORES"]),
    ("attn_softmax", "attn_softmax_sinks", &["-DSINKS"]),
    (
        "attn_softmax",
        "attn_softmax_s16_sinks",
        &["-DF16_SCORES", "-DSINKS"],
    ),
    ("attn_pv", "attn_pv", &[]),
    ("attn_pv_warp", "attn_pv_warp", &[]),
    ("attn_pv_reduce", "attn_pv_reduce", &[]),
    // MLA attention (DeepSeek V2/V3/V4, hy_v4, kimi, glm): one workgroup per (token, head), 128
    // lanes on that head's math. Dispatched by `Recorder::mla`.
    ("mla", "mla", &[]),
    // YaRN freq_factors variant: the internal q_pe rope DIVIDES its angle by ff[pair]
    // (`-DFREQ_FACTORS` adds the ff buffer — see `Recorder::mla`).
    ("mla", "mla_ff", &["-DFREQ_FACTORS"]),
    // deepseek32: `-DKEY_BIAS` adds the `[rows, kv_len]` additive score mask the lightning
    // indexer's top-k expands into (`Op::Mla::key_bias`).
    ("mla", "mla_bias", &["-DKEY_BIAS"]),
    ("mla", "mla_ff_bias", &["-DFREQ_FACTORS", "-DKEY_BIAS"]),
    // Per-head attention sinks (`-DSINKS`, `Op::Mla::sinks`) and unroped MLA (`-DNO_ROPE`,
    // `theta == 0.0`, mutually exclusive with `-DFREQ_FACTORS`).
    ("mla", "mla_sinks", &["-DSINKS"]),
    ("mla", "mla_ff_sinks", &["-DFREQ_FACTORS", "-DSINKS"]),
    ("mla", "mla_bias_sinks", &["-DKEY_BIAS", "-DSINKS"]),
    (
        "mla",
        "mla_ff_bias_sinks",
        &["-DFREQ_FACTORS", "-DKEY_BIAS", "-DSINKS"],
    ),
    ("mla", "mla_norope", &["-DNO_ROPE"]),
    ("mla", "mla_norope_bias", &["-DNO_ROPE", "-DKEY_BIAS"]),
    ("mla", "mla_norope_sinks", &["-DNO_ROPE", "-DSINKS"]),
    (
        "mla",
        "mla_norope_bias_sinks",
        &["-DNO_ROPE", "-DKEY_BIAS", "-DSINKS"],
    ),
    // `-DMLA_SG`: the subgroup single-pass tier — one pass over the keys with an online
    // softmax, and `subgroupAdd` in place of the 128-lane shared-memory tree. Needs the
    // pinned wave32 the plain builds do not (`kernel_sg`), so it is a separate SPIR-V rather
    // than a runtime branch; `mla.sg_enabled = false` selects the scalar builds above instead.
    ("mla", "mla_sg", &["-DMLA_SG"]),
    ("mla", "mla_sg_ff", &["-DMLA_SG", "-DFREQ_FACTORS"]),
    ("mla", "mla_sg_bias", &["-DMLA_SG", "-DKEY_BIAS"]),
    (
        "mla",
        "mla_sg_ff_bias",
        &["-DMLA_SG", "-DFREQ_FACTORS", "-DKEY_BIAS"],
    ),
    ("mla", "mla_sg_sinks", &["-DMLA_SG", "-DSINKS"]),
    (
        "mla",
        "mla_sg_ff_sinks",
        &["-DMLA_SG", "-DFREQ_FACTORS", "-DSINKS"],
    ),
    (
        "mla",
        "mla_sg_bias_sinks",
        &["-DMLA_SG", "-DKEY_BIAS", "-DSINKS"],
    ),
    (
        "mla",
        "mla_sg_ff_bias_sinks",
        &["-DMLA_SG", "-DFREQ_FACTORS", "-DKEY_BIAS", "-DSINKS"],
    ),
    ("mla", "mla_sg_norope", &["-DMLA_SG", "-DNO_ROPE"]),
    (
        "mla",
        "mla_sg_norope_bias",
        &["-DMLA_SG", "-DNO_ROPE", "-DKEY_BIAS"],
    ),
    (
        "mla",
        "mla_sg_norope_sinks",
        &["-DMLA_SG", "-DNO_ROPE", "-DSINKS"],
    ),
    (
        "mla",
        "mla_sg_norope_bias_sinks",
        &["-DMLA_SG", "-DNO_ROPE", "-DKEY_BIAS", "-DSINKS"],
    ),
    // `-DABSORBED`: three-step MLA core — starts from a pre-absorbed, pre-roped query
    // `[rows, n_head, kv_lora_rank + qk_rope_dim]` and writes the latent attention output
    // `[rows, n_head, kv_lora_rank]` without the scalar `wk_b`/`wv_b` loops.
    ("mla", "mla_abs", &["-DABSORBED"]),
    ("mla", "mla_abs_bias", &["-DABSORBED", "-DKEY_BIAS"]),
    ("mla", "mla_abs_sinks", &["-DABSORBED", "-DSINKS"]),
    (
        "mla",
        "mla_abs_bias_sinks",
        &["-DABSORBED", "-DKEY_BIAS", "-DSINKS"],
    ),
    ("mla", "mla_sg_abs", &["-DMLA_SG", "-DABSORBED"]),
    (
        "mla",
        "mla_sg_abs_bias",
        &["-DMLA_SG", "-DABSORBED", "-DKEY_BIAS"],
    ),
    (
        "mla",
        "mla_sg_abs_sinks",
        &["-DMLA_SG", "-DABSORBED", "-DSINKS"],
    ),
    (
        "mla",
        "mla_sg_abs_bias_sinks",
        &["-DMLA_SG", "-DABSORBED", "-DKEY_BIAS", "-DSINKS"],
    ),
    // Three-step MLA rotary query tail: rotates (or copies verbatim under `-DNO_ROPE`) `q_pe`
    // into the rotary tail of the absorbed query buffer.
    ("mla_q_rope", "mla_q_rope", &[]),
    ("mla_q_rope", "mla_q_rope_ff", &["-DFREQ_FACTORS"]),
    ("mla_q_rope", "mla_q_rope_norope", &["-DNO_ROPE"]),
];

pub(super) const ATTN_KV: &[Entry] = &[
    ("attn", "attention", &[]),
    ("attn_combine", "attn_combine", &[]),
    ("attn_combine", "attn_combine_q8", &["-DQ8"]),
    ("attn_combine", "attn_combine_sinks", &["-DSINKS"]),
    (
        "attn_combine",
        "attn_combine_q8_sinks",
        &["-DQ8", "-DSINKS"],
    ),
    ("attn_combine", "attn_combine_live", &["-DUSE_LIVE"]),
    (
        "attn_combine",
        "attn_combine_live_q8",
        &["-DUSE_LIVE", "-DQ8"],
    ),
    (
        "attn_combine",
        "attn_combine_live_sinks",
        &["-DUSE_LIVE", "-DSINKS"],
    ),
    (
        "attn_combine",
        "attn_combine_live_q8_sinks",
        &["-DUSE_LIVE", "-DQ8", "-DSINKS"],
    ),
    (
        "attn_combine",
        "attn_combine_live_fast",
        &["-DUSE_LIVE", "-DCOMBINE_FAST"],
    ),
    (
        "attn_combine",
        "attn_combine_live_fast_q8",
        &["-DUSE_LIVE", "-DQ8", "-DCOMBINE_FAST"],
    ),
    ("attn_live", "attn_live", &[]),
    ("attn_kv", "attn_kv", &[]),
    ("attn_kv", "attn_kv_dyn", &["-DUSE_PARAMS"]),
    // Per-head attention sinks (`Op::Attention::sinks`) on the scalar / replay-scalar fallback
    // (when a shape falls below split-K's chunk floor or fails hd%4==0).
    ("attn_kv", "attn_kv_sinks", &["-DSINKS"]),
    ("attn_kv", "attn_kv_sinks_bda", &["-DSINKS", "-DKV_BDA"]),
    (
        "attn_kv",
        "attn_kv_q8_sinks",
        &["-DKQ8", "-DVQ8", "-DSINKS"],
    ),
    ("attn_kv", "attn_kv_kq8_sinks", &["-DKQ8", "-DSINKS"]),
    ("attn_kv", "attn_kv_vq8_sinks", &["-DVQ8", "-DSINKS"]),
    (
        "attn_kv",
        "attn_kv_q8_sinks_bda",
        &["-DKQ8", "-DVQ8", "-DSINKS", "-DKV_BDA"],
    ),
    (
        "attn_kv",
        "attn_kv_kq8_sinks_bda",
        &["-DKQ8", "-DSINKS", "-DKV_BDA"],
    ),
    (
        "attn_kv",
        "attn_kv_vq8_sinks_bda",
        &["-DVQ8", "-DSINKS", "-DKV_BDA"],
    ),
    ("attn_kv", "attn_kv_dyn_sinks", &["-DUSE_PARAMS", "-DSINKS"]),
    (
        "attn_kv",
        "attn_kv_dyn_sinks_bda",
        &["-DUSE_PARAMS", "-DSINKS", "-DKV_BDA"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_q8_sinks",
        &["-DKQ8", "-DVQ8", "-DUSE_PARAMS", "-DSINKS"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_q8_sinks_bda",
        &["-DKQ8", "-DVQ8", "-DUSE_PARAMS", "-DSINKS", "-DKV_BDA"],
    ),
    ("attn_kv", "attn_kv_dyn_f32", &["-DKV_F32", "-DUSE_PARAMS"]),
    (
        "attn_kv",
        "attn_kv_dyn_f32_bda",
        &["-DKV_F32", "-DUSE_PARAMS", "-DKV_BDA"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_f32_sinks",
        &["-DKV_F32", "-DUSE_PARAMS", "-DSINKS"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_f32_sinks_bda",
        &["-DKV_F32", "-DUSE_PARAMS", "-DSINKS", "-DKV_BDA"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_bf16",
        &["-DKV_BF16", "-DUSE_PARAMS"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_bf16_bda",
        &["-DKV_BF16", "-DUSE_PARAMS", "-DKV_BDA"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_bf16_sinks",
        &["-DKV_BF16", "-DUSE_PARAMS", "-DSINKS"],
    ),
    (
        "attn_kv",
        "attn_kv_dyn_bf16_sinks_bda",
        &["-DKV_BF16", "-DUSE_PARAMS", "-DSINKS", "-DKV_BDA"],
    ),
    // `Op::Attention::key_bias` (deepseek4 CSA's top-k mask, `Op::TopkMask`'s output): the same
    // ONE-build rule as SINKS above, and the two combine independently (`-DBIAS`, and
    // `-DSINKS -DBIAS` for CSA layers which carry both) — the mirror of `mla`'s
    // FREQ_FACTORS x KEY_BIAS axes.
    ("attn_kv", "attn_kv_bias", &["-DBIAS"]),
    ("attn_kv", "attn_kv_sinks_bias", &["-DSINKS", "-DBIAS"]),
    // Bidirectional non-causal scalar fallback (Canvas / BidirectionalSwa / BidirectionalAlibi).
    ("attn_kv", "attn_kv_bidir", &["-DBIDIR"]),
    // `Op::Attention::comp` (deepseek4's compressed CSA/HCA keys): the same ONE-build rule,
    // on the sinks and segment-bias axes V4 actually combines it with (HCA: sinks; CSA: sinks
    // and the top-k bias). The raw-side `-DBIAS` never combines with it.
    ("attn_kv", "attn_kv_comp", &["-DCOMP"]),
    ("attn_kv", "attn_kv_comp_bias", &["-DCOMP", "-DCOMP_BIAS"]),
    ("attn_kv", "attn_kv_comp_sinks", &["-DCOMP", "-DSINKS"]),
    (
        "attn_kv",
        "attn_kv_comp_sinks_bias",
        &["-DCOMP", "-DSINKS", "-DCOMP_BIAS"],
    ),
    // Planar Q8_0 KV cache: scalar dequant-on-read variants. K/V decouple (-DKQ8 / -DVQ8) → 3
    // quant combos for the STATIC scalar path; coupled-only for the record-once (dead for Q8).
    ("attn_kv", "attn_kv_q8", &["-DKQ8", "-DVQ8"]),
    ("attn_kv", "attn_kv_kq8", &["-DKQ8"]),
    ("attn_kv", "attn_kv_vq8", &["-DVQ8"]),
    (
        "attn_kv",
        "attn_kv_dyn_q8",
        &["-DKQ8", "-DVQ8", "-DUSE_PARAMS"],
    ),
    // KV-cache u64/BDA twins: `-DKV_BDA` reads the K/V cache by 64-bit device
    // address (kv_addr.glsl) instead of bound SSBOs at bindings 1/2 — the mirror of the weight
    // side's `-DSTREAMED`. The bound builds above stay compiled — attn_kv stays DUAL-ARM (its
    // .comp also serves the quantized-KV-prefill scalar read off the dequant f16 scratch, which is
    // Activations with no device address → bound). Production forks to these when the KV buffers
    // report a device address (see Recorder::attn_kv_at / adapter/lower/attention/record.rs's
    // `device_addr()` fork).
    ("attn_kv", "attn_kv_bda", &["-DKV_BDA"]),
    ("attn_kv", "attn_kv_dyn_bda", &["-DUSE_PARAMS", "-DKV_BDA"]),
    ("attn_kv", "attn_kv_q8_bda", &["-DKQ8", "-DVQ8", "-DKV_BDA"]),
    ("attn_kv", "attn_kv_kq8_bda", &["-DKQ8", "-DKV_BDA"]),
    ("attn_kv", "attn_kv_vq8_bda", &["-DVQ8", "-DKV_BDA"]),
    (
        "attn_kv",
        "attn_kv_dyn_q8_bda",
        &["-DKQ8", "-DVQ8", "-DUSE_PARAMS", "-DKV_BDA"],
    ),
];

pub(super) const NC_FA: &[Entry] = &[
    // Non-coopmat shared-memory fma flash-attention prefill (adapter/lower/attention/route.rs
    // `nc_fa_ok`, see attn_nc_fa.comp): the attention companion of the fma GEMM tier above. No
    // subgroup ops. One build per head-dim ceiling (hd<=128, hd<=256, hd<=512), the recorder
    // picking the smallest that fits the layer. Shared memory depends on `HD_MAX` and on
    // `Q_ONCE` (which stages the whole query tile for hd<=128 and the base hd<=512 build, and is
    // off for hd<=256 and the `_r32` tile): every non-`_r64` build stays within the 32 KB every
    // device guarantees (hd<=128 BM=32: 27520 B, hd<=256 BM=32: 21632 B, hd<=512 BM=16: 31168 B,
    // the tiled hd<=512 BM=32 `_r32`: 23680 B), while the BM=64 (`_r64`) builds use more
    // (`kernels::NC_FA_ROWS64_SHARED_BYTES`, up to 46848 B).
    ("attn_nc_fa", "attn_nc_fa_hd128", &[]),
    ("attn_nc_fa", "attn_nc_fa_hd256", &["-DHD_MAX=256"]),
    ("attn_nc_fa", "attn_nc_fa_hd512", &["-DHD_MAX=512"]),
    // Bidirectional non-causal FlashAttention (Canvas / BidirectionalSwa / BidirectionalAlibi).
    ("attn_nc_fa", "attn_nc_fa_bidir_hd128", &["-DBIDIR"]),
    (
        "attn_nc_fa",
        "attn_nc_fa_bidir_hd256",
        &["-DHD_MAX=256", "-DBIDIR"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_bidir_hd512",
        &["-DHD_MAX=512", "-DBIDIR"],
    ),
    // Tiled bidirectional build for the Canvas mask at head dim > 256 (host:
    // `kernels::attn_nc_fa_bidir_tiled`): the base `_hd512` tile's 16 rows doubled to 32 without
    // `Q_ONCE`, so one staged K/V stream serves twice the canvas rows. Output bit-identical to the
    // base bidirectional build on Canvas.
    (
        "attn_nc_fa",
        "attn_nc_fa_bidir_hd512_r32",
        &["-DHD_MAX=512", "-DBIDIR", "-DROWS32"],
    ),
    ("attn_nc_fa", "attn_nc_fa_hd128_sinks", &["-DSINKS"]),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_sinks",
        &["-DHD_MAX=256", "-DSINKS"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd512_sinks",
        &["-DHD_MAX=512", "-DSINKS"],
    ),
    // Each again with the P·V loop left whole for the driver to unroll (`-DPV_FULL_UNROLL`):
    // the builds `attn_nc_fa.pv_unroll8 = false` selects.
    (
        "attn_nc_fa",
        "attn_nc_fa_hd128_pvfull",
        &["-DPV_FULL_UNROLL"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_pvfull",
        &["-DHD_MAX=256", "-DPV_FULL_UNROLL"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd512_pvfull",
        &["-DHD_MAX=512", "-DPV_FULL_UNROLL"],
    ),
    // Each of the six again with GQA-shared tiles (`-DGQA_G`): 2 or 4 heads of one kv group
    // per workgroup, the builds `attn_nc_fa.gqa_heads` selects.
    ("attn_nc_fa", "attn_nc_fa_hd128_g2", &["-DGQA_G=2u"]),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd128_pvfull_g2",
        &["-DPV_FULL_UNROLL", "-DGQA_G=2u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_g2",
        &["-DHD_MAX=256", "-DGQA_G=2u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_pvfull_g2",
        &["-DHD_MAX=256", "-DPV_FULL_UNROLL", "-DGQA_G=2u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd512_g2",
        &["-DHD_MAX=512", "-DGQA_G=2u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd512_pvfull_g2",
        &["-DHD_MAX=512", "-DPV_FULL_UNROLL", "-DGQA_G=2u"],
    ),
    ("attn_nc_fa", "attn_nc_fa_hd128_g4", &["-DGQA_G=4u"]),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd128_pvfull_g4",
        &["-DPV_FULL_UNROLL", "-DGQA_G=4u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_g4",
        &["-DHD_MAX=256", "-DGQA_G=4u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_pvfull_g4",
        &["-DHD_MAX=256", "-DPV_FULL_UNROLL", "-DGQA_G=4u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd512_g4",
        &["-DHD_MAX=512", "-DGQA_G=4u"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd512_pvfull_g4",
        &["-DHD_MAX=512", "-DPV_FULL_UNROLL", "-DGQA_G=4u"],
    ),
    // Latent-attention (MLA) 576/512 non-coopmat flash builds (keys 576 wide, values first 512
    // columns at stride 576; Q streamed per KC=32 chunk so shared memory stays at 15,936 B <= 32
    // KiB on every Vulkan device). GQA_G=2/4 share one K/V tile across 2 or 4 heads of the MQA
    // latent cache.
    (
        "attn_nc_fa",
        "attn_nc_fa_hd576_512",
        &[
            "-DHD_MAX=576",
            "-DHD_K_MAX=576",
            "-DHD_V_MAX=512",
            "-DV_STRIDE_MAX=576",
            "-DUNEQUAL_KV",
        ],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd576_512_g2",
        &[
            "-DHD_MAX=576",
            "-DHD_K_MAX=576",
            "-DHD_V_MAX=512",
            "-DV_STRIDE_MAX=576",
            "-DUNEQUAL_KV",
            "-DGQA_G=2u",
        ],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd576_512_g4",
        &[
            "-DHD_MAX=576",
            "-DHD_K_MAX=576",
            "-DHD_V_MAX=512",
            "-DV_STRIDE_MAX=576",
            "-DUNEQUAL_KV",
            "-DGQA_G=4u",
        ],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd576_512_sinks",
        &[
            "-DHD_MAX=576",
            "-DHD_K_MAX=576",
            "-DHD_V_MAX=512",
            "-DV_STRIDE_MAX=576",
            "-DUNEQUAL_KV",
            "-DSINKS",
        ],
    ),
    // The hd<=128 and hd<=256 GQA builds again with the doubled row tile (`-DROWS64`, 64 rows a
    // workgroup): the builds `attn_nc_fa.rows = 64` selects where the device's shared memory
    // covers them. No hd=512 or one-head twin (see attn_nc_fa.comp).
    (
        "attn_nc_fa",
        "attn_nc_fa_hd128_g2_r64",
        &["-DGQA_G=2u", "-DROWS64"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd128_pvfull_g2_r64",
        &["-DPV_FULL_UNROLL", "-DGQA_G=2u", "-DROWS64"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_g2_r64",
        &["-DHD_MAX=256", "-DGQA_G=2u", "-DROWS64"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_pvfull_g2_r64",
        &["-DHD_MAX=256", "-DPV_FULL_UNROLL", "-DGQA_G=2u", "-DROWS64"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd128_g4_r64",
        &["-DGQA_G=4u", "-DROWS64"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd128_pvfull_g4_r64",
        &["-DPV_FULL_UNROLL", "-DGQA_G=4u", "-DROWS64"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_g4_r64",
        &["-DHD_MAX=256", "-DGQA_G=4u", "-DROWS64"],
    ),
    (
        "attn_nc_fa",
        "attn_nc_fa_hd256_pvfull_g4_r64",
        &["-DHD_MAX=256", "-DPV_FULL_UNROLL", "-DGQA_G=4u", "-DROWS64"],
    ),
    // MiniMax M3 sparse grouped-query attention (Op::MsaAttention).
    ("msa_attention", "msa_attention", &[]),
    ("msa_attention", "msa_attention_dyn", &["-DUSE_PARAMS"]),
];
