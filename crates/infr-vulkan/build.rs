use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

#[path = "build/accessors.rs"]
mod accessors;

/// Compile GLSL compute shaders (which need features WGSL/naga can't express, e.g.
/// cooperative matrix) to SPIR-V via `glslc` at build time. Output to OUT_DIR.
fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    gen_grids(&out);
    gen_rope_limits(&out);
    accessors::gen_accessors(&out);
    // (source stem, output stem, extra glslc defines)
    let builds: &[(&str, &str, &[&str])] = &[
        // Reports what a specialization of params.glsl's constants really runs (test-only, read by
        // `spec_tests`).
        ("spec_probe", "spec_probe", &[]),
        ("gemm_coopmat_tiled", "gemm_coopmat_tiled", &[]),
        ("gemm_warp", "gemm_warp", &[]),
        ("quant_q8", "quant_q8", &[]),
        ("gemm_proj", "gemm_proj", &[]),
        ("gemm_proj_warp", "gemm_proj_warp", &[]),
        ("attn_partial", "attn_partial", &[]),
        // RB=4 rows-batched pass 1, not dispatched; `attn_mrows.mode` selects the `_c256` form
        // below.
        ("attn_partial_mrows", "attn_partial_mrows", &[]),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256",
            &["-DSC_MAX=256u"],
        ),
        // A/B escape (INFR_NO_ATTN_HD=1): compile out the hd=256/512 fast paths so a regression
        // on those shapes is diagnosable against the general loops (f16 form-factors only).
        ("attn_partial", "attn_partial_nohd", &["-DNO_HD_SPEC"]),
        // Plan 27 S6: row-major small-m grid (rows * g, n_chunks, nkv) for static rows > 1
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
        // Record-once (USE_PARAMS) is disabled for a Q8 cache (forced static), so only the coupled
        // variant is kept for the dyn/dynac form-factors (referenced but unreachable at runtime).
        (
            "attn_partial",
            "attn_partial_dyn_q8",
            &["-DKQ8", "-DVQ8", "-DUSE_PARAMS"],
        ),
        (
            "attn_partial",
            "attn_partial_dynac_q8",
            &["-DKQ8", "-DVQ8", "-DUSE_PARAMS", "-DSELF_CHUNK"],
        ),
        // KV-cache u64/BDA twins (#74, slice 2): `-DKV_BDA` reads the K/V cache by 64-bit device
        // address (kv_addr.glsl, wide KV2 b64 for the f16 vec4 loads / scalar kv_word for Q8) instead
        // of bound SSBOs at bindings 1/2 — the flash-decoding mirror of slice 1's scalar attn_kv.
        // The bound builds above stay compiled — attn_partial stays DUAL-ARM (its .comp also serves
        // the quantized-KV-prefill split read off the dequant f16 scratch, which is Activations with no
        // device address → bound). Production forks to these when the KV buffers report a device address
        // (see Recorder::attn_kv_split_at / _dynac_at and adapter/lower/attention.rs's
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
            "attn_partial_mrows",
            "attn_partial_mrows_c256_bda",
            &["-DSC_MAX=256u", "-DKV_BDA"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g2",
            &["-DSC_MAX=256u", "-DGQA_G=2"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g2_bda",
            &["-DSC_MAX=256u", "-DGQA_G=2", "-DKV_BDA"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g4",
            &["-DSC_MAX=256u", "-DGQA_G=4"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g4_bda",
            &["-DSC_MAX=256u", "-DGQA_G=4", "-DKV_BDA"],
        ),
        // The 16-lane twins of the six builds above (`-DSG=16`, `attn_mrows.subgroup`): the host
        // pins requiredSubgroupSize 16 for them. Named `<build>_sg16`, bound and device-address,
        // since `kv_addr` decides the form factor per call (`Recorder::attn_kv_split_impl`).
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_sg16",
            &["-DSC_MAX=256u", "-DSG=16"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_bda_sg16",
            &["-DSC_MAX=256u", "-DKV_BDA", "-DSG=16"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g2_sg16",
            &["-DSC_MAX=256u", "-DGQA_G=2", "-DSG=16"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g2_bda_sg16",
            &["-DSC_MAX=256u", "-DGQA_G=2", "-DKV_BDA", "-DSG=16"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g4_sg16",
            &["-DSC_MAX=256u", "-DGQA_G=4", "-DSG=16"],
        ),
        (
            "attn_partial_mrows",
            "attn_partial_mrows_c256_g4_bda_sg16",
            &["-DSC_MAX=256u", "-DGQA_G=4", "-DKV_BDA", "-DSG=16"],
        ),
        // PROBE (B7 slice 1, tests/attn_ktile_probe.rs only — NOTHING in production dispatches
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
        // PROBE (B7 slice 2, tests/attn_dsplit_probe.rs only — NOTHING in production dispatches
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
        // B7 slice 3a — DECODE-ONLY specialization of the split-K pass 1 (`attn_decode.enabled =
        // false` falls the whole thing back to `attn_partial`). Same kernel source in the two
        // form-factors production dispatches: the STATIC push-constant build
        // (Recorder::attn_kv_split_impl, used under INFR_SEAM_NO_REPLAY and by small-m callers at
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
        // each K/V row it loads serves them all (hd 128 without a window; bit-identical to the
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
        // B7 slice 3b — the same decode-only kernel widened to the shapes that were falling back,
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
        // Lever 1 (kv-decode-perf-levers #1): mainline low-bit KV decode reads the compact GGUF
        // block format INLINE (native_decode `dq()` on the cache via `dq_addr`=k_addr/v_addr), so
        // Q4/Q5 decode moves ¼ the traffic vs the dequant→f16 prepass + f16-scratch read. K and V
        // always share the cache dtype, so both sides route through one FMT (-DKMAINLINE -DVMAINLINE).
        // Always -DKV_BDA (the inline decode reads by device address). `_nohd` twin for
        // INFR_NO_ATTN_HD A/B (matches the f16 `attn_partial_nohd_bda`). Selected by
        // Recorder::attn_kv_split_impl's `kv_ml` arm; adapter/lower/attention.rs's `decode_inline`
        // gate.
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
        // KV-cache u64/BDA twin (#74 slice 4 resurrection): `-DKV_COOPMAT_BDA` reads the K/V cache by
        // 64-bit device address (kv_addr.glsl `KvMat(k_addr)/(v_addr)` coopMatLoad base) instead of the
        // bound SSBOs at bindings 1/2 — which stay bound as INERT descriptors for Recorder::sync's
        // store→read hazard edge. OPT-IN (`attn_flash.kv_bda`), default OFF: on RADV/RDNA3 the coopmat
        // load gets no saddr from a buffer_reference base (~+33-40% code, ~0.8x prefill) so the bound
        // build stays the default; kept for silicon that addresses coopmat loads better. All new code is
        // under `#ifdef KV_COOPMAT_BDA`, so the base .spv above is byte-identical. Not combined with the
        // STAGE/DEQUANT builds (a separate, mutually-exclusive experimental flag family).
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
        // Q8_0 is DEFERRED: infr's Q8_0 KV cache is PLANAR (codes[cap] then scales[cap/32]; see
        // store_q8 / dequant_q8_f16), NOT 34-byte interleaved GGUF Q8_0 blocks — so native_decode's
        // FMT_Q8_0 `dqblk` (which this shared substrate uses) would misread it. A Q8 dequant-in-flash
        // needs a bespoke planar decoder + a `cap` push constant; out of scope for the GGUF-block
        // substrate. iq4_nl (codebook gather) is likewise left on the prepass.
        ("attn_flash_warp", "attn_flash_warp", &[]),
        // BM=32 tile: 31104 B shared (vs 62208 B), fits NVIDIA (48 KB) / MoltenVK (32 KB) devices
        // whose maxComputeSharedMemorySize is under the 64 KB the default BM=64 tile needs.
        ("attn_flash_warp", "attn_flash_warp_bm32", &["-DBM_TILE=32"]),
        // Plan 27 S1: O in the loop-carried accumulators, rescale through a per-subgroup scratch
        // instead of the Os slab (BM*588 B: BM=64 → 37632 B, BM=32 → 18816, BM=16 → 9408).
        // Selected by `attn_flash.row_own`; bit-identical to the attn_flash_warp builds.
        ("attn_flash_own", "attn_flash_own", &[]),
        ("attn_flash_own", "attn_flash_own_bm32", &["-DBM_TILE=32"]),
        ("attn_flash_own", "attn_flash_own_bm16", &["-DBM_TILE=16"]),
        // Plan 27 S5: the GQA fold over the accumulator-O build — a tile row is a (token, query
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
        // Each subgroup owns 16 rows outright (attn_flash.sg_rows): bit-identical to the above.
        ("attn_flash_sg", "attn_flash_sg", &[]),
        // Fresh-accumulator twins (`-DFRESH_ACC`, `attn_flash.fresh_acc`) of the hd=128 builds the
        // coopmat flash prefill takes over a bound or BDA f16 cache: each KV block's P.V sums in a
        // zeroed tile added into the running O in f32. The plain builds stay byte-identical. The
        // staged and dequant-in-flash builds get none.
        ("attn_flash_sg", "attn_flash_sg_fa", &["-DFRESH_ACC"]),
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
        // Opt-in VK_NV_cooperative_matrix2 build (`attn_flash.coopmat2`, gated on caps.coopmat2 +
        // the f16 coopmat tier): workgroup-scope S/P/O with the softmax done in-fragment
        // (coopMatPerElementNV / coopMatReduceNV). Compile-checked only on this box.
        ("attn_flash_cm2", "attn_flash_cm2", &[]),
        // KV-cache u64/BDA twins (#74 slice 4 resurrection): the hd==128 register-O DEFAULT prefill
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
        ("attn_flash_reg", "attn_flash_reg", &[]),
        // BR=64 tile: 31488 B shared (vs 62976 B) for sub-64 KB shared devices (NVIDIA, MoltenVK).
        ("attn_flash_reg", "attn_flash_reg_br64", &["-DBR_TILE=64"]),
        // KV-cache u64/BDA twins (#74 slice 4 resurrection): K/V by device address (`attn_flash.kv_bda`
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
        ("attn_softmax", "attn_softmax", &[]),
        ("attn_softmax", "attn_softmax_s16", &["-DF16_SCORES"]),
        ("attn_pv", "attn_pv", &[]),
        ("attn_pv_warp", "attn_pv_warp", &[]),
        ("attn_pv_reduce", "attn_pv_reduce", &[]),
        // MLA attention (DeepSeek V2/V3): one workgroup per (token, head), 128 lanes on that
        // head's math. Dispatched by `Recorder::mla`.
        ("mla", "mla", &[]),
        // YaRN freq_factors variant: the internal q_pe rope DIVIDES its angle by ff[pair]
        // (`-DFREQ_FACTORS` adds the binding-5 ff buffer — see `Recorder::mla`).
        ("mla", "mla_ff", &["-DFREQ_FACTORS"]),
        // deepseek32: `-DKEY_BIAS` adds the `[rows, kv_len]` additive score mask the lightning
        // indexer's top-k expands into (`Op::Mla::key_bias`). Independent of FREQ_FACTORS, so all
        // four combinations exist; the optional reads bind before `dst`, which stays last.
        ("mla", "mla_bias", &["-DKEY_BIAS"]),
        ("mla", "mla_ff_bias", &["-DFREQ_FACTORS", "-DKEY_BIAS"]),
        // `-DMLA_SG`: the subgroup single-pass tier — one pass over the keys with an online
        // softmax, and `subgroupAdd` in place of the 128-lane shared-memory tree. Needs the
        // pinned wave32 the plain builds do not (`kernel_sg`), so it is a separate SPIR-V rather
        // than a runtime branch; `mla.sg_enabled = false` selects the four builds above instead.
        ("mla", "mla_sg", &["-DMLA_SG"]),
        ("mla", "mla_sg_ff", &["-DMLA_SG", "-DFREQ_FACTORS"]),
        ("mla", "mla_sg_bias", &["-DMLA_SG", "-DKEY_BIAS"]),
        (
            "mla",
            "mla_sg_ff_bias",
            &["-DMLA_SG", "-DFREQ_FACTORS", "-DKEY_BIAS"],
        ),
        ("rmsnorm", "rmsnorm", &[]),
        // Decode twin of `rmsnorm`: 1024 threads + vec4 loads in the single rows==1 workgroup, to
        // buy back the memory-level parallelism the 256-thread build lacks (see rmsnorm.comp).
        ("rmsnorm", "rmsnorm_wide", &["-DWIDE"]),
        // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate, Op::GatedRmsNorm) —
        // same reduction as `rmsnorm`, one extra buffer + the gate multiply on store.
        ("rmsnorm", "rmsnorm_gate", &["-DGATE"]),
        ("rmsnorm", "rmsnorm_add", &["-DADD"]),
        // f16-in/f16-out RMSNorm (llama4's post-rope weightless Q/K L2-norm, `Op::QkNorm` on the
        // f16 rope scratch — `w` stays f32).
        ("rmsnorm", "rmsnorm_f16", &["-DF16IO"]),
        // Weightless RMSNorm — no `w` binding, no multiply (`Op::QkNorm { weight: None }`,
        // deepseek4's bare per-head `ggml_rms_norm` on Q). f32 only; the adapter refuses a
        // weightless f16 QkNorm rather than carry a build nothing dispatches.
        ("rmsnorm", "rmsnorm_nw", &["-DNO_WEIGHT"]),
        // Mean-centred LayerNorm (deepseek32's `indexer_k_norm`, Op::LayerNorm) — a separate
        // shader, not an rmsnorm build: it needs two cooperative reductions and a bias binding.
        ("layernorm", "layernorm", &[]),
        // DeepSeek V3.2 lightning indexer top-k key selection (Op::LightningIndexer), and the
        // expansion of its indices into the additive score mask `Op::Mla` adds (Op::TopkMask).
        ("lightning_indexer", "lightning_indexer", &[]),
        ("topk_mask", "topk_mask", &[]),
        // DeepSeek V4 Sinkhorn hyper-connections (Op::HyperConnectMix / Pre / Post). `-DGATES`
        // adds the `post` + `comb` outputs; without it the mix kernel is `build_hc_head`'s
        // pre-only form, whose `mixes` is the pre chunk alone.
        ("hyper_mix", "hyper_mix", &[]),
        ("hyper_mix", "hyper_mix_gates", &["-DGATES"]),
        ("hyper_pre", "hyper_pre", &[]),
        ("hyper_post", "hyper_post", &[]),
        // DeepSeek V4 compressor pooling (Op::CompressPool) — per-channel softmax over the window
        // axis, then the weighted average.
        ("compress_pool", "compress_pool", &[]),
        // DeepSeek V4 compressor source gather (Op::GatherRows) — f32 rows by i32 index, a column
        // window of each, into the grouped `[blocks, window, n]` layout compress_pool reads.
        ("gather_rows", "gather_rows", &[]),
        ("softmax", "softmax", &[]),
        // DiffusionGemma denoise self-conditioning perf: scale read from a device buffer instead
        // of a push constant (see `Op::Softmax::scale_buf`'s doc + `Recorder::softmax_dyn`).
        ("softmax", "softmax_dyn", &["-DUSE_SCALE_BUF"]),
        ("deltanet", "deltanet", &[]),
        // Strided variant: q/k/v read from single convout buffer with offsets (env-gated).
        ("deltanet_strided", "deltanet_strided", &[]),
        ("deltanet_chunked", "deltanet_chunked", &[]),
        ("deltanet_prep", "deltanet_prep", &[]),
        ("deltanet_gates", "deltanet_gates", &[]),
        ("deltanet_scan", "deltanet_scan", &[]),
        // Token-serial prefill scan with the state column register-resident (norm + gates + seq).
        // Replaces the chunked prep/gates/scan trio at kd==128; see deltanet_seq.comp.
        ("deltanet_norm", "deltanet_norm", &[]),
        ("deltanet_gates_seq", "deltanet_gates_seq", &[]),
        ("deltanet_seq", "deltanet_seq", &[]),
        ("conv1d_silu", "conv1d_silu", &[]),
        ("conv1d_silu_par", "conv1d_silu_par", &[]),
        ("conv1d_shift", "conv1d_shift", &[]),
        // LFM's gated short convolution (Op::ShortConv): the same three conv sources, reading
        // B ⊙ X from the [rows, 3*cc] in-projection and writing C ⊙ conv (no SiLU).
        ("conv1d_silu", "shortconv", &["-DSHORTCONV"]),
        ("conv1d_silu_par", "shortconv_par", &["-DSHORTCONV"]),
        ("conv1d_shift", "shortconv_shift", &["-DSHORTCONV"]),
        // LFM3 attention output gate (Op::HeadGate): one sigmoid per (row, head).
        ("head_gate", "head_gate", &[]),
        ("copy_strided", "copy_strided", &[]),
        ("mul_sigmoid", "mul_sigmoid", &[]),
        ("add", "add", &[]),
        ("add_bias", "add_bias", &[]),
        ("mul_vec", "mul_vec", &[]),
        // Prism's block Walsh-Hadamard transform (Op::Hadamard): `-DHAD_S` is the shared array of
        // one workgroup; the narrow build serves blocks up to its width, several to a workgroup,
        // and the wide one takes one block per workgroup (`-DHAD_ONE_BLOCK`).
        ("hadamard", "hadamard_s128", &["-DHAD_S=128"]),
        ("hadamard", "hadamard", &["-DHAD_S=4096", "-DHAD_ONE_BLOCK"]),
        // EXL3 trellis kernels (plan 31 S7d): `-DTILES` tiles per dequant workgroup and `-DWARPS`
        // 16-column strips per GEMV workgroup are the `exl3_dequant.tiles` and `exl3_mmv.warps`
        // builds, one per value they admit.
        ("exl3_dequant", "exl3_dequant_t2", &["-DTILES=2"]),
        ("exl3_dequant", "exl3_dequant_t4", &["-DTILES=4"]),
        ("exl3_dequant", "exl3_dequant_t8", &["-DTILES=8"]),
        ("exl3_mmv", "exl3_mmv_w1", &["-DWARPS=1"]),
        ("exl3_mmv", "exl3_mmv_w2", &["-DWARPS=2"]),
        ("exl3_mmv", "exl3_mmv_w4", &["-DWARPS=4"]),
        // Decode with the rotations folded in: `-DFWD_HAD` rotates the activation in the GEMV,
        // and `exl3_reduce_had` reduces the split-K planes and rotates the output back.
        ("exl3_mmv", "exl3_mmv_had_w1", &["-DWARPS=1", "-DFWD_HAD"]),
        ("exl3_mmv", "exl3_mmv_had_w2", &["-DWARPS=2", "-DFWD_HAD"]),
        ("exl3_mmv", "exl3_mmv_had_w4", &["-DWARPS=4", "-DFWD_HAD"]),
        ("exl3_reduce_had", "exl3_reduce_had", &[]),
        ("attn_temp", "attn_temp", &[]),
        ("moe_shared_expert_add", "moe_shared_expert_add", &[]),
        ("add_scaled", "add_scaled", &[]),
        ("scale", "scale", &[]),
        ("softcap", "softcap", &[]),
        ("silu_mul", "silu_mul", &[]),
        ("silu_mul", "gelu_mul", &["-DGELU"]),
        ("silu_mul_fused", "silu_mul_fused", &[]),
        ("silu_mul_fused", "gelu_mul_fused", &["-DGELU"]),
        ("store_f16", "store_f16", &[]),
        ("store_f16", "store_f16_dyn", &["-DUSE_PARAMS"]),
        // Quantize a KV row into the Q8_0 cache. f32 source (V) + f16 source (un-fused roped K),
        // each with a record-once (pos from params) variant.
        ("store_q8", "store_q8", &[]),
        ("store_q8", "store_q8_dyn", &["-DUSE_PARAMS"]),
        ("store_q8", "store_q8_f16", &["-DSRC_F16"]),
        // Expand a Q8_0 KV prefix → f16 scratch so the f16 flash/non-FA prefill kernels can run.
        ("dequant_q8_f16", "dequant_q8_f16", &[]),
        (
            "store_q8",
            "store_q8_f16_dyn",
            &["-DSRC_F16", "-DUSE_PARAMS"],
        ),
        // Mainline low-bit KV quants (standard GGUF blocks): a quantize kernel per format (f32 V +
        // f16 K sources) and a dequant→f16 prefix expander per format (reuses native_decode `dq()`).
        // Static only — a quantized KV cache forces per-execute static decode (see decode_eligible).
        ("quant_kv", "quant_kv_q4_0", &["-DFMT_Q4_0"]),
        (
            "quant_kv",
            "quant_kv_q4_0_f16",
            &["-DFMT_Q4_0", "-DSRC_F16"],
        ),
        ("quant_kv", "quant_kv_q4_1", &["-DFMT_Q4_1"]),
        (
            "quant_kv",
            "quant_kv_q4_1_f16",
            &["-DFMT_Q4_1", "-DSRC_F16"],
        ),
        ("quant_kv", "quant_kv_q5_0", &["-DFMT_Q5_0"]),
        (
            "quant_kv",
            "quant_kv_q5_0_f16",
            &["-DFMT_Q5_0", "-DSRC_F16"],
        ),
        ("quant_kv", "quant_kv_q5_1", &["-DFMT_Q5_1"]),
        (
            "quant_kv",
            "quant_kv_q5_1_f16",
            &["-DFMT_Q5_1", "-DSRC_F16"],
        ),
        ("quant_kv", "quant_kv_iq4_nl", &["-DFMT_IQ4NL"]),
        (
            "quant_kv",
            "quant_kv_iq4_nl_f16",
            &["-DFMT_IQ4NL", "-DSRC_F16"],
        ),
        ("dequant_kv_f16", "dequant_kv_q4_0", &["-DFMT_Q4_0"]),
        ("dequant_kv_f16", "dequant_kv_q4_1", &["-DFMT_Q4_1"]),
        ("dequant_kv_f16", "dequant_kv_q5_0", &["-DFMT_Q5_0"]),
        ("dequant_kv_f16", "dequant_kv_q5_1", &["-DFMT_Q5_1"]),
        ("dequant_kv_f16", "dequant_kv_iq4_nl", &["-DFMT_IQ4NL"]),
        // Dense KV caches (f32/bf16): a cast-store per (dst, src) + the bf16→f16 read (native_decode
        // FMT_BF16). f32→f16 read reuses store_f16. K = f16 source, V = f32 source.
        ("store_kv_dense", "store_kv_f32", &["-DDST_F32"]),
        (
            "store_kv_dense",
            "store_kv_f32_from_f16",
            &["-DDST_F32", "-DSRC_F16"],
        ),
        ("store_kv_dense", "store_kv_bf16", &["-DDST_BF16"]),
        (
            "store_kv_dense",
            "store_kv_bf16_from_f16",
            &["-DDST_BF16", "-DSRC_F16"],
        ),
        ("dequant_kv_f16", "dequant_kv_bf16", &["-DFMT_BF16"]),
        // TurboQuant KV (WHT-rotated): quantize (f32 V + f16 K) + dequant→f16, per width.
        ("quant_turbo", "quant_turbo_t2", &["-DTURBO2"]),
        (
            "quant_turbo",
            "quant_turbo_t2_f16",
            &["-DTURBO2", "-DSRC_F16"],
        ),
        ("quant_turbo", "quant_turbo_t3", &["-DTURBO3"]),
        (
            "quant_turbo",
            "quant_turbo_t3_f16",
            &["-DTURBO3", "-DSRC_F16"],
        ),
        ("quant_turbo", "quant_turbo_t4", &["-DTURBO4"]),
        (
            "quant_turbo",
            "quant_turbo_t4_f16",
            &["-DTURBO4", "-DSRC_F16"],
        ),
        ("dequant_turbo_f16", "dequant_turbo_t2", &["-DTURBO2"]),
        ("dequant_turbo_f16", "dequant_turbo_t3", &["-DTURBO3"]),
        ("dequant_turbo_f16", "dequant_turbo_t4", &["-DTURBO4"]),
        ("rope", "rope", &[]),
        // Test-only: drives rope_angle.glsl for `ops::tests::rope_angle_matches_f64`.
        ("rope_angle_test", "rope_angle_test", &[]),
        // YaRN freq_factors variant: the rotation angle is DIVIDED by ff[pair] (`-DFREQ_FACTORS`
        // adds the ff buffer after the frequency table — see `Recorder::rope`).
        ("rope", "rope_ff", &["-DFREQ_FACTORS"]),
        // NEOX split-half pairing (`Op::Rope::neox`) — deepseek32's lightning indexer, whose rope
        // is NEOX where the MLA rope beside it is NORM. Static f32 in place only, which is the one
        // shape that caller has; the adapter refuses neox on the f16/dyn paths.
        ("rope", "rope_neox", &["-DNEOX"]),
        ("rope", "rope_ff_neox", &["-DFREQ_FACTORS", "-DNEOX"]),
        // De-roping (`Op::Rope::backward`, llama.cpp's `ggml_rope_ext_back`): `sin` negated, `cos`
        // untouched. deepseek4 de-ropes its attention OUTPUT, an f32 scratch, and its rope is NORM
        // — so the same static-f32 rule as NEOX above, with and without YaRN freq_factors (V4's
        // ratio-0 layers rope plain, its compressed layers rope YaRN). The adapter refuses
        // backward on the f16/dyn/neox paths.
        ("rope", "rope_back", &["-DBACKWARD"]),
        ("rope", "rope_ff_back", &["-DFREQ_FACTORS", "-DBACKWARD"]),
        ("rope", "rope_f16", &["-DOUT_F16"]),
        ("rope", "rope_f16_dyn", &["-DOUT_F16", "-DUSE_PARAMS"]),
        // The llama/llama4 q/k rope with the llama3 `rope_freqs.weight` divisors: the f16-out
        // and record-once forms above, each with the ff binding (see `Recorder::rope_f16`).
        ("rope", "rope_f16_ff", &["-DOUT_F16", "-DFREQ_FACTORS"]),
        (
            "rope",
            "rope_f16_dyn_ff",
            &["-DOUT_F16", "-DUSE_PARAMS", "-DFREQ_FACTORS"],
        ),
        ("linear_f16", "linear_f16", &[]),
        // Opt-in VK_NV_cooperative_vector F16 decode GEMV (`gemv.coopvec = true`, gated on
        // `caps.f16 && caps.coopvec_f16_f32 && rows == 1 && in_f % 32 == 0 &&
        // out_f % 16 == 0` and 64-byte BDA alignment). Default-off; compile-checked and spirv-val
        // validated, ready for NVIDIA Ada/Blackwell.
        ("native_gemv_f16_coopvec", "native_f16_coopvec", &[]),
        (
            "native_gemv_f16_coopvec",
            "native_f16_coopvec_res",
            &["-DUSE_RES"],
        ),
        // Its small-batch MoE expert twin over an F16 expert bank (`moe.coopvec = true`, gated on
        // `caps.f16 && caps.coopvec_f16_f32`, the same shape gate and 64-byte alignment of the
        // arena and the per-expert stride). Default-off; compile-checked and spirv-val validated only.
        ("native_gemv_id_f16_coopvec", "native_idm_f16_coopvec", &[]),
        // !caps.f16 fallback (no shaderFloat16 ext): reads the f16 weight buffer as packed u32 +
        // unpackHalf2x16 (core GLSL) instead of a float16_t SSBO read.
        ("linear_f16_noext", "linear_f16_noext", &[]),
        ("linear_bf16", "linear_bf16", &[]),
        // `linear_f32.comp` (the eager thread-per-output f32 GEMV) is GONE from this list: its sole
        // consumer was the now-deleted eager `VulkanBackend::linear` (linear.rs) — production's f32
        // Linear was ALREADY routing through the separate `linear_f32r` family below (rows>1 mrow/
        // vec4 tiles + a plain rows<=1 arm), never through `linear_f32.comp`. So unlike
        // linear_f16/linear_bf16 (whose `-DSTREAMED` twin IS the live production kernel), both of
        // `linear_f32`'s builds were dead — same as `e2b_proj` below, just not called out in the
        // audit by name.
        ("linear_f32r", "linear_f32r", &[]),
        ("linear_f32_mo", "linear_f32_mo", &[]),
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
        // USE_RES builds: the fused residual is a decode-only (m=1) shape.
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
        // fp32 K-quant prefill GEMM for GPUs without fast int8 dot, see native_gemm_kq_fma.comp.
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
        ("linear_f32r", "linear_f32r_mrow8", &["-DMROW=8"]),
        // One row, vec4 K stream: the decode-hot router GEMV (ERNIE-4.5 2560→64, qwen3moe
        // 2048→128) — see `Recorder::linear_f32_at`.
        ("linear_f32r", "linear_f32r_v4", &["-DMROW=1", "-DVEC4"]),
        (
            "linear_f32r",
            "linear_f32r_mrow4_v4",
            &["-DMROW=4", "-DVEC4"],
        ),
        (
            "linear_f32r",
            "linear_f32r_mrow8_v4",
            &["-DMROW=8", "-DVEC4"],
        ),
        ("e2b_gate", "e2b_gate", &[]),
        // e2b_proj (fused E2B per-layer proj GEMV+RMSNorm+Add) landed but was NEVER wired into
        // production — the E2B proj side runs unfused; only tests/weight_addr_parity.rs's
        // `e2b_proj_streamed_matches_resident` dispatched it (both the resident and streamed
        // builds), and that test is deleted along with it — there's no surviving entry point left
        // to exercise. Both builds and the shader itself (shaders/e2b_proj.comp) are gone too.
        ("matmul_f32", "matmul_f32", &[]),
        ("linear_res", "linear_res", &[]),
        ("attn", "attention", &[]),
        ("attn_combine", "attn_combine", &[]),
        ("attn_combine", "attn_combine_live", &["-DUSE_LIVE"]),
        ("attn_live", "attn_live", &[]),
        ("attn_kv", "attn_kv", &[]),
        ("attn_kv", "attn_kv_dyn", &["-DUSE_PARAMS"]),
        // Per-head attention sinks (`Op::Attention::sinks`, deepseek4's `attn_sinks`): one extra
        // logit per head in the softmax max + denominator, no value contribution. ONE build — plain
        // f16 KV, static, bound (no Q8 / BDA / params twins): the adapter forces a sinks op onto
        // this scalar path and errors on the shapes it can't serve.
        ("attn_kv", "attn_kv_sinks", &["-DSINKS"]),
        // `Op::Attention::key_bias` (deepseek4 CSA's top-k mask, `Op::TopkMask`'s output): the same
        // ONE-build rule as SINKS above, and the two combine independently (`-DBIAS`, and
        // `-DSINKS -DBIAS` for CSA layers which carry both) — the mirror of `mla`'s
        // FREQ_FACTORS x KEY_BIAS axes.
        ("attn_kv", "attn_kv_bias", &["-DBIAS"]),
        ("attn_kv", "attn_kv_sinks_bias", &["-DSINKS", "-DBIAS"]),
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
        // KV-cache u64/BDA twins (#74, slice 1): `-DKV_BDA` reads the K/V cache by 64-bit device
        // address (kv_addr.glsl) instead of bound SSBOs at bindings 1/2 — the mirror of the weight
        // side's `-DSTREAMED`. The bound builds above stay compiled — attn_kv stays DUAL-ARM (its
        // .comp also serves the quantized-KV-prefill scalar read off the dequant f16 scratch, which is
        // Activations with no device address → bound). Production forks to these when the KV buffers
        // report a device address (see Recorder::attn_kv_at / adapter/lower/attention.rs's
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
        ("qk_norm_rope", "qk_norm_rope", &[]),
        ("qk_norm_rope", "qk_norm_rope_dyn", &["-DUSE_PARAMS"]),
        ("qk_norm_rope", "qk_norm_rope_ff", &["-DFREQ_FACTORS"]),
        (
            "qk_norm_rope",
            "qk_norm_rope_dyn_ff",
            &["-DUSE_PARAMS", "-DFREQ_FACTORS"],
        ),
        // Interleaved q+g variant: reads query elements from strided buffer, eliminates per-head
        // CopyStrided dispatches (qwen35 attention layers).
        ("qk_norm_rope_interleaved", "qk_norm_rope_interleaved", &[]),
        (
            "qk_norm_rope_interleaved",
            "qk_norm_rope_interleaved_dyn",
            &["-DUSE_PARAMS"],
        ),
        // KV-cache u64/BDA store + dequant-read twins (#74, slice 3): `-DKV_BDA` writes the DEST cache
        // (store kernels) or reads the SOURCE cache (dequant) by 64-bit device address (kv_addr.glsl's
        // writable KvHalfW/KvF32W/KvU16W/KvByteW stores + the kv_word* reads) instead of the bound KV
        // SSBO — the KV descriptor slot disappears from the shader but stays BOUND at the recorder (the
        // dst at its write slot / the src at its read slot) purely so Recorder::sync's descriptor hazard
        // tracker keeps the store→read barrier a BDA access is invisible to. The store_f16 twin below
        // keeps its bound build because it ALSO writes a non-KV f16 scratch (the f32-cast dequant read,
        // Activations, no device address → bound); the store_q8/quant_kv/store_kv_dense/dequant_q8_f16/
        // dequant_kv_f16 kernels went BDA-only (slice 5): their base builds compile the (now
        // unconditional) BDA shader and their bound twins were deleted — always-KV-cache, no scratch
        // caller. See the adapter's `device_addr()` forks (`adapter/lower/`) and
        // tests/kv_addr_parity.rs.
        ("store_f16", "store_f16_bda", &["-DKV_BDA"]),
        (
            "store_f16",
            "store_f16_dyn_bda",
            &["-DUSE_PARAMS", "-DKV_BDA"],
        ),
        ("rope", "rope_f16_bda", &["-DOUT_F16", "-DKV_BDA"]),
        (
            "rope",
            "rope_f16_dyn_bda",
            &["-DOUT_F16", "-DUSE_PARAMS", "-DKV_BDA"],
        ),
        (
            "rope",
            "rope_f16_ff_bda",
            &["-DOUT_F16", "-DFREQ_FACTORS", "-DKV_BDA"],
        ),
        (
            "rope",
            "rope_f16_dyn_ff_bda",
            &["-DOUT_F16", "-DUSE_PARAMS", "-DFREQ_FACTORS", "-DKV_BDA"],
        ),
        ("qk_norm_rope", "qk_norm_rope_bda", &["-DKV_BDA"]),
        (
            "qk_norm_rope",
            "qk_norm_rope_dyn_bda",
            &["-DUSE_PARAMS", "-DKV_BDA"],
        ),
        (
            "qk_norm_rope",
            "qk_norm_rope_ff_bda",
            &["-DFREQ_FACTORS", "-DKV_BDA"],
        ),
        (
            "qk_norm_rope",
            "qk_norm_rope_dyn_ff_bda",
            &["-DUSE_PARAMS", "-DFREQ_FACTORS", "-DKV_BDA"],
        ),
        (
            "qk_norm_rope_interleaved",
            "qk_norm_rope_interleaved_bda",
            &["-DKV_BDA"],
        ),
        (
            "qk_norm_rope_interleaved",
            "qk_norm_rope_interleaved_dyn_bda",
            &["-DUSE_PARAMS", "-DKV_BDA"],
        ),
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
        // ── Experimental RM kernel variants (env-gated, default OFF) ──────────────────────────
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
        // Register-only reduce via subgroup ops (no shared memory at all)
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
        // projection formats only; the rest fall back to the tiled GEMM.
        ("native_gemv_mrow", "native_mrow_q8_0", &["-DFMT_Q8_0"]),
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
        ("native_gemv_mrow", "native_mrow_q4_0", &["-DFMT_Q4_0"]),
        ("native_gemv_mrow", "native_mrow_q4_1", &["-DFMT_Q4_1"]),
        ("native_gemv_mrow", "native_mrow_q5_0", &["-DFMT_Q5_0"]),
        ("native_gemv_mrow", "native_mrow_q5_1", &["-DFMT_Q5_1"]),
        ("native_gemv_mrow", "native_mrow_q2k", &["-DFMT_Q2K"]),
        ("native_gemv_mrow", "native_mrow_q3k", &["-DFMT_Q3K"]),
        ("native_gemv_mrow", "native_mrow_q4k", &["-DFMT_Q4K"]),
        ("native_gemv_mrow", "native_mrow_q5k", &["-DFMT_Q5K"]),
        ("native_gemv_mrow", "native_mrow_q6k", &["-DFMT_Q6K"]),
        ("native_gemv_mrow", "native_mrow_iq4nl", &["-DFMT_IQ4NL"]),
        ("native_gemv_mrow", "native_mrow_iq4xs", &["-DFMT_IQ4XS"]),
        ("native_gemv_mrow", "native_mrow_q2_0", &["-DFMT_Q2_0"]),
        (
            "native_gemv_mrow",
            "native_mrow_pq2_0",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
        ),
        (
            "native_gemv",
            "native_q8_0_res",
            &["-DFMT_Q8_0", "-DUSE_RES"],
        ),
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
        // decode can pick an IQ4_NL/IQ4_XS expert from a GPU buffer too — previously absent).
        ("native_gemv_id", "native_id_iq4nl", &["-DFMT_IQ4NL"]),
        ("native_gemv_id", "native_id_iq4xs", &["-DFMT_IQ4XS"]),
        // Full dense-parity id coverage (fp4 / ternary / grid i-quants / floats): every remaining
        // dtype the dense native GEMV decodes gets its id twin so `moe_expert_dtype_ok` accepts
        // everything dense accepts (field report: MXFP4_MOE expert banks used to be clean-rejected
        // at load). Grid formats add -DUSE_GRID exactly like their dense builds (the codebook LUTs
        // are compile-time consts from native_grids.glsl — no extra binding). F16/F32 serve FLOAT
        // expert banks: resident float banks bind as effective f16 (`bind_weight` converts), paged
        // float banks stage raw GGUF bytes — hence both variants exist.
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
        ("moe_accumulate", "moe_accumulate", &[]),
        ("moe_accumulate_scaled", "moe_accumulate_scaled", &[]),
        ("native_mmv_id_q4_k", "native_mmv_id_q4k", &[]),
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
        // Dispatch-shape sweep (Q4_K only, root cause #2 in README footnote 3): WARPS ∈ {1,2,16}
        // extends the {4,8} set above. WARPS=1 is llama.cpp's rm_kq_int=1 shape (one output row
        // per workgroup, single-subgroup reduce, no cross-warp anything) — the AMD non-GCN mmvq
        // config footnote 3 names as the untried lever. Reached by the parity tests only, like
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
        // Q2_K / Q3_K mmv_mw (Intel R3, llama.cpp's measured Intel MMVQ table: Xe2 always-MMVQ for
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
        // Q2_K/Q3_K; `native_mmv_mw` is in SG16_SOURCES below, so `_sg16` twins get compiled too
        // and wired in `gemm::native_mmv_mw_spv`.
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
            &["-DFMT_Q4K", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_m4",
            &["-DFMT_Q6K", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_o4_m4",
            &["-DFMT_Q4K", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_o4_m4",
            &["-DFMT_Q6K", "-DOUTS4", "-DMRV=4"],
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
        // rows=1 DECODE builds (-DUSE_RES, always -DMRV=4 since decode's rows is always 1): the fix
        // for the mmv_mw/mrow reassociation gap (README footnote 3) — decode (m=1) now
        // dispatches THIS shader, not native_mmv_mw.comp, on every vendor, for the dtypes that
        // need decode/verify bit-identity (see the adapter's `mmv_mw_choice`).
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_m4_res",
            &["-DFMT_Q4K", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_o4_m4_res",
            &["-DFMT_Q4K", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_m4_res",
            &["-DFMT_Q6K", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_o4_m4_res",
            &["-DFMT_Q6K", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        // IQ4_XS multi-row (m=1..8): codebook-gather-then-dp4a, Q4_K-style single-dp accumulation.
        ("native_mmv_mrow", "native_mmv_mrow_iq4xs", &["-DFMT_IQ4XS"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4xs_m4",
            &["-DFMT_IQ4XS", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4xs_o4",
            &["-DFMT_IQ4XS", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4xs_o4_m4",
            &["-DFMT_IQ4XS", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4xs_m4_res",
            &["-DFMT_IQ4XS", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4xs_o4_m4_res",
            &["-DFMT_IQ4XS", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        // Q2_K / Q3_K multi-row (m=2..8): symmetric-decode partners for `mmv_mw_choice`'s Q2_K/Q3_K
        // decode tier (the adapter) — without these the MTP verify batch would keep the f32-exact
        // dequant mrow for a dtype whose m=1 decode already went int8, exactly the asymmetry that
        // broke Q5_K token-identity. Math ported from native_mmv_mw.comp's FMT_Q2K/FMT_Q3K.
        ("native_mmv_mrow", "native_mmv_mrow_q2k", &["-DFMT_Q2K"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2k_m4",
            &["-DFMT_Q2K", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2k_o4",
            &["-DFMT_Q2K", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2k_o4_m4",
            &["-DFMT_Q2K", "-DOUTS4", "-DMRV=4"],
        ),
        ("native_mmv_mrow", "native_mmv_mrow_q3k", &["-DFMT_Q3K"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q3k_m4",
            &["-DFMT_Q3K", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q3k_o4",
            &["-DFMT_Q3K", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q3k_o4_m4",
            &["-DFMT_Q3K", "-DOUTS4", "-DMRV=4"],
        ),
        // rows=1 DECODE builds (-DUSE_RES) — see the Q4_K/Q6_K -DUSE_RES block above; same
        // reasoning, needed here too since Q2_K/Q3_K's decode tier is policy-gated symmetric with
        // their mrow tier (`mmv_mw.decode_int8`/`mrow_int8_dtype_ok`).
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2k_m4_res",
            &["-DFMT_Q2K", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2k_o4_m4_res",
            &["-DFMT_Q2K", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q3k_m4_res",
            &["-DFMT_Q3K", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q3k_o4_m4_res",
            &["-DFMT_Q3K", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        // Q5_K multi-row: NEW int8 arm — previously no int8 tier in either stream. Gated by
        // the adapter's `mrow_int8_dtype_ok` the same way as Q2_K/Q3_K (tied to the decode policy
        // set, never unconditional) so this dtype can never ship verify-int8/decode-f32-exact by
        // default — that exact split is the historical Q5_K MTP token-divergence bug.
        // Post-unification this same shader serves BOTH the m>=2 verify/prefill tier and (on AMD)
        // the rows=1 decode tier, so the -DUSE_RES twins below are required for the decode
        // Linear+Add fusion.
        ("native_mmv_mrow", "native_mmv_mrow_q5k", &["-DFMT_Q5K"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5k_m4",
            &["-DFMT_Q5K", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5k_o4",
            &["-DFMT_Q5K", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5k_o4_m4",
            &["-DFMT_Q5K", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5k_m4_res",
            &["-DFMT_Q5K", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5k_o4_m4_res",
            &["-DFMT_Q5K", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        // rows 9..=16 tier (-DMRV=16, 2-output layout only): the MTP spec-verify batch when the
        // rollback window has a few committed rows on top of the n_max drafts — these previously
        // fell off the mrow tier onto the split-K coopmat tile at 2-4x the per-row cost (measured
        // 9B mtp128: sk_ag m=11 down-proj 148us vs mmvr m=7 67.5us for the same weight stream).
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_m16",
            &["-DFMT_Q4K", "-DMRV=16"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_m16",
            &["-DFMT_Q6K", "-DMRV=16"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4xs_m16",
            &["-DFMT_IQ4XS", "-DMRV=16"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2k_m16",
            &["-DFMT_Q2K", "-DMRV=16"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q3k_m16",
            &["-DFMT_Q3K", "-DMRV=16"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5k_m16",
            &["-DFMT_Q5K", "-DMRV=16"],
        ),
        // FUSE_QUANT variants — inline the activation quantization into the GEMV kernel,
        // saving the separate quant_q8 dispatch. Opt-in behind `mmv_mw.fuse_quant`.
        // Decode only (m4=true, rows<=4); Q4_K/Q6_K only (the two dtypes on the decode
        // int8 default set that use this kernel). m4+o4+res combos; no non-m4 or non-res
        // variants needed (decode always sets m4=true, and res is for the fused-add peephole).
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_m4_fuseq",
            &["-DFMT_Q4K", "-DMRV=4", "-DFUSE_QUANT"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_o4_m4_fuseq",
            &["-DFMT_Q4K", "-DOUTS4", "-DMRV=4", "-DFUSE_QUANT"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_m4_res_fuseq",
            &["-DFMT_Q4K", "-DMRV=4", "-DFUSE_QUANT", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4k_o4_m4_res_fuseq",
            &[
                "-DFMT_Q4K",
                "-DOUTS4",
                "-DMRV=4",
                "-DFUSE_QUANT",
                "-DUSE_RES",
            ],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_m4_fuseq",
            &["-DFMT_Q6K", "-DMRV=4", "-DFUSE_QUANT"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_o4_m4_fuseq",
            &["-DFMT_Q6K", "-DOUTS4", "-DMRV=4", "-DFUSE_QUANT"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_m4_res_fuseq",
            &["-DFMT_Q6K", "-DMRV=4", "-DFUSE_QUANT", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q6k_o4_m4_res_fuseq",
            &[
                "-DFMT_Q6K",
                "-DOUTS4",
                "-DMRV=4",
                "-DFUSE_QUANT",
                "-DUSE_RES",
            ],
        ),
        // LEGACY 32-BLOCK int8 mrow tier — Q8_0/Q4_0/Q5_0/Q4_1/Q5_1/IQ4_NL. The dp4a *GEMM*
        // (native_gemm_mmq_*) has covered these for a while; the dp4a *GEMV* did not, so decode and
        // small-m prefill fell to the f32 dequant path for every non-k-quant integer file. Their
        // int8 packing is a port of the already-shipped mmq unpack (same nibble/qh/codebook/min
        // conventions), word-parallelized — see native_mmv_mrow.comp's legacy-format section. Full
        // {plain,o4} x {MR=8,MR=4} + the rows=1 -DUSE_RES decode twins + the rows 9..=16 MR=16 tier,
        // i.e. the same 7-build matrix Q4_K/Q5_K carry (IQ4_XS's missing _res builds are a historical
        // gap, not a pattern to copy: these dtypes need the res twin to be decode-A/B-able at all).
        ("native_mmv_mrow", "native_mmv_mrow_q8_0", &["-DFMT_Q8_0"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q8_0_m4",
            &["-DFMT_Q8_0", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q8_0_o4",
            &["-DFMT_Q8_0", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q8_0_o4_m4",
            &["-DFMT_Q8_0", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q8_0_m4_res",
            &["-DFMT_Q8_0", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q8_0_o4_m4_res",
            &["-DFMT_Q8_0", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q8_0_m16",
            &["-DFMT_Q8_0", "-DMRV=16"],
        ),
        ("native_mmv_mrow", "native_mmv_mrow_q4_0", &["-DFMT_Q4_0"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_0_m4",
            &["-DFMT_Q4_0", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_0_o4",
            &["-DFMT_Q4_0", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_0_o4_m4",
            &["-DFMT_Q4_0", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_0_m4_res",
            &["-DFMT_Q4_0", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_0_o4_m4_res",
            &["-DFMT_Q4_0", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_0_m16",
            &["-DFMT_Q4_0", "-DMRV=16"],
        ),
        ("native_mmv_mrow", "native_mmv_mrow_q5_0", &["-DFMT_Q5_0"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_0_m4",
            &["-DFMT_Q5_0", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_0_o4",
            &["-DFMT_Q5_0", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_0_o4_m4",
            &["-DFMT_Q5_0", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_0_m4_res",
            &["-DFMT_Q5_0", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_0_o4_m4_res",
            &["-DFMT_Q5_0", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_0_m16",
            &["-DFMT_Q5_0", "-DMRV=16"],
        ),
        ("native_mmv_mrow", "native_mmv_mrow_q4_1", &["-DFMT_Q4_1"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_1_m4",
            &["-DFMT_Q4_1", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_1_o4",
            &["-DFMT_Q4_1", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_1_o4_m4",
            &["-DFMT_Q4_1", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_1_m4_res",
            &["-DFMT_Q4_1", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_1_o4_m4_res",
            &["-DFMT_Q4_1", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q4_1_m16",
            &["-DFMT_Q4_1", "-DMRV=16"],
        ),
        ("native_mmv_mrow", "native_mmv_mrow_q5_1", &["-DFMT_Q5_1"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_1_m4",
            &["-DFMT_Q5_1", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_1_o4",
            &["-DFMT_Q5_1", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_1_o4_m4",
            &["-DFMT_Q5_1", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_1_m4_res",
            &["-DFMT_Q5_1", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_1_o4_m4_res",
            &["-DFMT_Q5_1", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q5_1_m16",
            &["-DFMT_Q5_1", "-DMRV=16"],
        ),
        ("native_mmv_mrow", "native_mmv_mrow_iq4nl", &["-DFMT_IQ4NL"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4nl_m4",
            &["-DFMT_IQ4NL", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4nl_o4",
            &["-DFMT_IQ4NL", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4nl_o4_m4",
            &["-DFMT_IQ4NL", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4nl_m4_res",
            &["-DFMT_IQ4NL", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4nl_o4_m4_res",
            &["-DFMT_IQ4NL", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_iq4nl_m16",
            &["-DFMT_IQ4NL", "-DMRV=16"],
        ),
        ("native_mmv_mrow", "native_mmv_mrow_q2_0", &["-DFMT_Q2_0"]),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2_0_m4",
            &["-DFMT_Q2_0", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2_0_o4",
            &["-DFMT_Q2_0", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2_0_o4_m4",
            &["-DFMT_Q2_0", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2_0_m4_res",
            &["-DFMT_Q2_0", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2_0_o4_m4_res",
            &["-DFMT_Q2_0", "-DOUTS4", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_q2_0_m16",
            &["-DFMT_Q2_0", "-DMRV=16"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_pq2_0",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_pq2_0_m4",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_pq2_0_o4",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DOUTS4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_pq2_0_o4_m4",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DOUTS4", "-DMRV=4"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_pq2_0_m4_res",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DMRV=4", "-DUSE_RES"],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_pq2_0_o4_m4_res",
            &[
                "-DFMT_Q2_0",
                "-DQ2_0_QK=128u",
                "-DOUTS4",
                "-DMRV=4",
                "-DUSE_RES",
            ],
        ),
        (
            "native_mmv_mrow",
            "native_mmv_mrow_pq2_0_m16",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u", "-DMRV=16"],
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
        ("native_gemm_mmq_q4_k", "native_gemm_mmq_q4k", &[]),
        ("native_gemm_mmq_q6_k", "native_gemm_mmq_q6k", &[]),
        // DENSE (non-expert-grid) builds of the remaining mmq dtypes — the non-coopmat prefill
        // GEMM tier (the adapter's `nc_mmq`): on a device without a usable 16x16x16 f16 coopmat
        // (Intel Arc/ANV) but WITH packed int8 dot, dense prefill GEMMs of every
        // `infr_core::tensor::MOE_MMQ_DTYPES` member route through these instead of the per-row
        // scalar GEMVs. Same shader sources as the `_xp` expert-grid builds below — only the
        // grid mapping differs (base compile, no defines), so the dp4a math is the already
        // parity-proven code. Q4_K/Q6_K dense builds pre-existed above (the coopmat tier's
        // Q4_K-mmq arm); these 12 complete the set.
        ("native_gemm_mmq_q8_0", "native_gemm_mmq_q8_0", &[]),
        ("native_gemm_mmq_q5_0", "native_gemm_mmq_q5_0", &[]),
        ("native_gemm_mmq_q5_k", "native_gemm_mmq_q5k", &[]),
        ("native_gemm_mmq_q5_1", "native_gemm_mmq_q5_1", &[]),
        ("native_gemm_mmq_q2_k", "native_gemm_mmq_q2_k", &[]),
        ("native_gemm_mmq_q3_k", "native_gemm_mmq_q3_k", &[]),
        ("native_gemm_mmq_q4_0", "native_gemm_mmq_q4_0", &[]),
        ("native_gemm_mmq_q4_1", "native_gemm_mmq_q4_1", &[]),
        ("native_gemm_mmq_iq4_nl", "native_gemm_mmq_iq4_nl", &[]),
        ("native_gemm_mmq_iq4_xs", "native_gemm_mmq_iq4_xs", &[]),
        ("native_gemm_mmq_mxfp4", "native_gemm_mmq_mxfp4", &[]),
        ("native_gemm_mmq_nvfp4", "native_gemm_mmq_nvfp4", &[]),
        // IQ2_S / IQ3_S grid-codebook mmq (Qwen3.6-35B-A3B-UD-IQ3_S's expert pair: IQ2_S gate/up,
        // IQ3_S down). The grid LUT is staged into shared memory via native_grids.glsl's
        // grid_init() — the shared-staging fix that invalidated the original grid-mmq exclusion
        // (see the shaders' doc comments + MOE_MMQ_DTYPES's EXCLUSIONS doc).
        ("native_gemm_mmq_iq2_s", "native_gemm_mmq_iq2_s", &[]),
        ("native_gemm_mmq_iq3_s", "native_gemm_mmq_iq3_s", &[]),
        // Q2_0 / PQ2_0 (Bonsai ternary): symmetric small-int — codes-1 = {-1,0,+1,+2} feed dp4a
        // directly (IQ4_NL's treatment minus the codebook; see the shader's doc comment).
        ("native_gemm_mmq_q2_0", "native_gemm_mmq_q2_0", &[]),
        (
            "native_gemm_mmq_q2_0",
            "native_gemm_mmq_pq2_0",
            &["-DQ2_0_QK=128u"],
        ),
        // Non-coopmat float-weight prefill GEMM ("fma-warp" tier, see native_gemm_fma.comp): the
        // shared-memory fma warptile for f16/bf16/f32 weights on devices without a usable f16
        // coopmat (the adapter's `nc_fma`). No subgroup ops, no f16 extensions — dispatchable on
        // any device the backend accepts.
        ("native_gemm_fma", "native_gemm_fma_f16", &["-DFMT_F16"]),
        ("native_gemm_fma", "native_gemm_fma_bf16", &["-DFMT_BF16"]),
        ("native_gemm_fma", "native_gemm_fma_f32", &["-DFMT_F32"]),
        // Non-coopmat shared-memory fma flash-attention prefill (adapter/lower/attention.rs
        // `nc_fa_ok`, see attn_nc_fa.comp): the attention companion of the fma GEMM tier above. No
        // subgroup ops. One build per head-dim ceiling (hd<=128, hd<=256, hd<=512), the recorder
        // picking the smallest that fits the layer. Shared memory depends on `HD_MAX` (because
        // `Q_ONCE` stages the whole query tile for hd<=128 and hd<=512): every non-`_r64` build
        // stays within the 32 KB every device guarantees (hd<=128 BM=32: 27520 B, hd<=256 BM=32:
        // 21632 B, hd<=512 BM=16: 31168 B), while the BM=64 (`_r64`) builds use more
        // (`gemm::NC_FA_ROWS64_SHARED_BYTES`, up to 46848 B).
        ("attn_nc_fa", "attn_nc_fa_hd128", &[]),
        ("attn_nc_fa", "attn_nc_fa_hd256", &["-DHD_MAX=256"]),
        ("attn_nc_fa", "attn_nc_fa_hd512", &["-DHD_MAX=512"]),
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
        // 32-element formats (Q8_0, Q4_0, Q4_1), weight read by device address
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
        // workgroup, TT x TW outputs per thread. MIRRORS `gemm::DP4A_KQ_TILE`.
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
        // (`native_gemm_mmq_wide.comp`; `gemm.mmq_wide`): 5 formats x 2 widths (128x64, 128x128)
        // x 2 modes (plain, -DACT_LO). Resident BDA only.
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
        // Row-wise activation quant for the int8-coopmat GEMM's "Idea 2" measurement (whole-K
        // scale instead of per-32-block; see quant_q8_row.comp). Gated by INFR_I8_ROW_SCALE=1.
        ("quant_q8_row", "quant_q8_row", &[]),
        // fp8 (E4M3) coopmat prefill GEMM, Q8_0 only — gated behind gemm_f8cm.enabled=true +
        // caps.f8_coopmat (RDNA4 native fp8 WMMA; see the adapter's `f8cm_ok` / the .comp file's
        // design doc). Default-off; correctness UNVALIDATED on this box (no fp8 coopmat hardware
        // here — compile-checked only), pending an RDNA4 run. Same 256-thread/8-warp warptile as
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
        // the default BM=64 tile is ~75% masked waste — a BM=32 tile halves that. Selected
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
            // down shapes. Selected by matmul_mmq_experts when n%128==0 (Ornith-35B pp512
            // +6.5%, Qwen3.6-35B +4.5%, measured interleaved); n%128!=0 keeps the BN=64 tile.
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
            // down shapes. Selected by matmul_mmq_experts when n%128==0 (Ornith-35B pp512
            // +6.5%, Qwen3.6-35B +4.5%, measured interleaved); n%128!=0 keeps the BN=64 tile.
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
        // PAGED expert-grid variants (Scout's batched prefill through the GpuPager arena+LUT —
        // see the shaders' PAGED doc): every dtype the batched-MoE gate (`mmq_ok`) covers, now
        // that `paged_mmq_ok` mirrors it in full (`moe_mmq_drift_test` checks the mirror).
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
        ("quant_q8", "quant_q8_gather", &["-DGATHER"]),
        // The routed experts' outlier quantizer and the expert GEMMs that read it (tuning
        // parameter `quant_q8.experts_hi`): quant_q8.comp's `-DHI` doc. Q4_K and Q6_K, every
        // resident expert tile.
        ("quant_q8", "quant_q8_hi", &["-DHI"]),
        // The non-coopmat tier's two-code activations (tuning parameter `gemm.mmq_lo`): quant_q8.comp's
        // `-DLO` doc.
        ("quant_q8", "quant_q8_lo", &["-DLO"]),
        // The dense mmq tiles that read both codes against one staged weight tile (`-DACT_LO`).
        (
            "native_gemm_mmq_q4_k",
            "native_gemm_mmq_q4k_lo",
            &["-DACT_LO"],
        ),
        (
            "native_gemm_mmq_q6_k",
            "native_gemm_mmq_q6k_lo",
            &["-DACT_LO"],
        ),
        (
            "native_gemm_mmq_q5_0",
            "native_gemm_mmq_q5_0_lo",
            &["-DACT_LO"],
        ),
        (
            "native_gemm_mmq_q8_0",
            "native_gemm_mmq_q8_0_lo",
            &["-DACT_LO"],
        ),
        (
            "native_gemm_mmq_q4_1",
            "native_gemm_mmq_q4_1_lo",
            &["-DACT_LO"],
        ),
        (
            "native_gemm_mmq_q5_1",
            "native_gemm_mmq_q5_1_lo",
            &["-DACT_LO"],
        ),
        (
            "native_gemm_mmq_q5_k",
            "native_gemm_mmq_q5k_lo",
            &["-DACT_LO"],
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
        ("moe_scatter_reduce", "moe_scatter_reduce", &[]),
        ("moe_topk", "moe_topk", &[]),
        // Embedding-row gather+dequant (Op::EmbedGather): one .spv per table format.
        ("embed_gather", "embed_gather_q8_0", &["-DFMT_Q8_0"]),
        ("embed_gather", "embed_gather_bf16", &["-DFMT_BF16"]),
        ("embed_gather", "embed_gather_f16", &["-DFMT_F16"]),
        ("embed_gather", "embed_gather_q4_0", &["-DFMT_Q4_0"]),
        ("embed_gather", "embed_gather_q4_1", &["-DFMT_Q4_1"]),
        ("embed_gather", "embed_gather_q5_0", &["-DFMT_Q5_0"]),
        ("embed_gather", "embed_gather_q5_1", &["-DFMT_Q5_1"]),
        ("embed_gather", "embed_gather_q2k", &["-DFMT_Q2K"]),
        ("embed_gather", "embed_gather_q3k", &["-DFMT_Q3K"]),
        ("embed_gather", "embed_gather_q4k", &["-DFMT_Q4K"]),
        ("embed_gather", "embed_gather_q5k", &["-DFMT_Q5K"]),
        ("embed_gather", "embed_gather_q6k", &["-DFMT_Q6K"]),
        ("embed_gather", "embed_gather_iq4nl", &["-DFMT_IQ4NL"]),
        ("embed_gather", "embed_gather_iq4xs", &["-DFMT_IQ4XS"]),
        // Q2_0 (Bonsai ternary): the shipped Bonsai GGUFs quantize token_embd.weight itself as
        // Q2_0, so the gather kernel needs the format or prefill falls back to host embedding.
        ("embed_gather", "embed_gather_q2_0", &["-DFMT_Q2_0"]),
        // PQ2_0 Bonsai 2 files quantize token_embd.weight as PQ2_0 too.
        (
            "embed_gather",
            "embed_gather_pq2_0",
            &["-DFMT_Q2_0", "-DQ2_0_QK=128u"],
        ),
        // Bonsai's Q1_0 files quantize token_embd.weight as Q1_0; PQ1_0 rides along.
        ("embed_gather", "embed_gather_q1_0", &["-DFMT_Q1_0"]),
        (
            "embed_gather",
            "embed_gather_pq1_0",
            &["-DFMT_Q1_0", "-DQ1_0_QK=64u"],
        ),
        // PTQ1_0 Bonsai 2 files quantize token_embd.weight as PTQ1_0.
        (
            "embed_gather",
            "embed_gather_ptq1_0",
            &["-DFMT_TQ1_0", "-DTQ1_0_QK=128"],
        ),
        // I32 lookup-table row gather (Op::GatherI32): DeepSeek V4's token-id → expert-id
        // `ffn_gate_tid2eid` selection. Format-free (integers are copied), so one build.
        ("gather_i32", "gather_i32", &[]),
        // Chained-decode id ring log (ring[pos & 63] = sampled id) — see id_log.comp.
        ("id_log", "id_log", &[]),
        // Device-side decode-replay params advance ([pos, kv_len] += 1) — see params_advance.comp.
        ("params_advance", "params_advance", &[]),
        // Two-stage vocab-scale stochastic sampler (Op::Sample): per-slice top-k candidates,
        // then select+softmax+nucleus+CDF over the union.
        ("sample_topk", "sample_topk_part", &[]),
        ("sample_topk", "sample_topk", &["-DPASS2"]),
        // Chained-decode variant: stage 2 reads `u` from a 64-slot ring keyed by the self-advancing
        // `params[0]` instead of a 1-float buffer — see sample_topk.comp's CHAIN doc.
        ("sample_topk", "sample_topk_chain", &["-DPASS2", "-DCHAIN"]),
        // Two-stage greedy argmax (Op::Argmax): slice partials, then a one-workgroup reduce.
        ("argmax", "argmax_part", &[]),
        ("argmax", "argmax", &["-DPASS2"]),
        // Two-stage fused argmax+top1-prob (Op::ArgmaxProb, MTP draft-loop accept): same shape as
        // argmax, plus an online-softmax sum_exp carried alongside the (max, idx) reduction.
        ("argmax_prob", "argmax_prob_part", &[]),
        ("argmax_prob", "argmax_prob", &["-DPASS2"]),
        ("moe_sample", "moe_sample", &[]),
        // DiffusionGemma perf slice 3 (docs/models/diffusion-gemma.md): fused per-row entropy-bound
        // sampler reduction — argmax/entropy/CDF-sample over [rows, vocab] logits on-GPU.
        ("dg_eb_sample", "dg_eb_sample", &[]),
        ("moe_bucket_count", "moe_bucket_count", &[]),
        ("moe_bucket_scan", "moe_bucket_scan", &[]),
        ("moe_bucket_scatter", "moe_bucket_scatter", &[]),
        (
            "moe_bucket_scatter",
            "moe_bucket_scatter_scaled",
            &["-DDSCALE"],
        ),
        ("add_scaled_id", "add_scaled_id", &[]),
        // llama4 weight-before-FFN: in-place per-row scale of gate/up outputs by the routing
        // weight (see Op::MoeFfn's `weight_before`).
        ("moe_weight_scale", "moe_weight_scale", &[]),
        // Expert-parallel (multi-GPU EP) band remap: rewrite router-selected GLOBAL expert ids into
        // this rank's LOCAL expert-shard indices (out-of-band → id 0, weight 0). See Op::MoeFfn's
        // `ep_band`.
        ("moe_ep_band_remap", "moe_ep_band_remap", &[]),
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
            // BK64W (double k-stage, half the barriers) measured +14% on the qwen35-4B wide
            // prefill GEMMs (pp512 3811→4330) — Q4K's cheap dqblk leaves the tile barrier-bound.
            // Q5K/Q6K/Q8_0 measured a NET LOSS with it (all-formats build 4330→4000: their
            // heavier decoders collide with the doubled stage), so Q4K only.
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
            "native_gemm_warp_q8_0_sk_ag",
            &["-DFMT_Q8_0", "-DNARROW_N", "-DSPLIT_K", "-DA_GLOBAL"],
        ),
        // F16-weight SPLIT-K warptile (DG slice-7): the SC soft-embedding GEMM (m=canvas,
        // k=vocab=262144, n=ne=2816) sat on the legacy `gemm_proj` BN=64 tile at ~6.5 TFLOPS —
        // 4x slower than llama.cpp's same-shape f16 GEMM. Only the sk variant is instantiated:
        // the adapter routes F16 here ONLY when the narrow-grid split-K policy fires (deep-k,
        // underfilled grid); every other f16 GEMM keeps its existing `matmul_proj` route.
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
        // NATIVE bf16 cooperative-matrix (WMMA) variant of the SAME production warptile above —
        // gated behind gemm_bf16cm.enabled=true + caps.bf16_coopmat (RDNA4 native bf16 WMMA; see
        // the adapter's `bf16cm_ok` / native_gemm_warp.comp's BF16CM doc). -DBF16CM swaps ONLY the
        // coopmat A/B operand type (float16_t -> bfloat16_t, so FMT_BF16 weights are not
        // narrowed to f16) — every other structural choice (staging, tiling, dqblk, epilogue) is
        // the IDENTICAL tuned production kernel `native_gemm_warp_bf16` uses, so this should match
        // its speed while keeping bf16's full exponent range. Replaces the old standalone
        // native_gemm_bf16cm.comp measurement kernel (retired: this variant subsumes it).
        // Default-off; correctness UNVALIDATED on this box (no bf16 coopmat hardware here —
        // compile-checked only), pending an RDNA4 run. No A_GLOBAL variant: the existing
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
        // fallback) on the default BM=64 tile is mostly masked waste (m=8 → 87.5%). Only the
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
        // 8x8x16-fragment `_cm8` builds — Intel Arc/ANV XMX, which enumerates f16 coopmat ONLY at
        // M=8,N=8,K=16 (no 16x16x16 config; all default coopmat kernels stay dark there). Runtime
        // selection requires the device to enumerate the 8x8x16 f16 shape AND the `gemm.cm8`
        // tuning parameter (default OFF: Alchemist coopmat is a llama.cpp-documented regression;
        // the nc_mmq/nc_fma tiers stay the Arc default) — see `caps::select_f16_coopmat_shape`
        // and the adapter's `cm8_ok`. Tile: NARROW_N+BM32 (BM=32, BN=128, BK=64) — the 8x8
        // fragments double CMS_M/CMS_N (2x4 = 8 frags/warp), so the wide 64x256 tile's 4x8 = 32
        // acc frags would blow the per-lane register budget; the small tile keeps 8 frags = the
        // default build's register footprint. -DWG_THREADS=128: pinned subgroup 16 (XMX/DPAS is
        // SIMD16-native) x the warp math's required 8 subgroups. Hot k-quants + Q8_0 only (the
        // field testers' model set); other formats keep the nc tier — extend after first A/B
        // reports.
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
        ("splitk_reduce", "splitk_reduce", &[]),
        ("bw_scan", "bw_scan", &[]),
        ("bw_check", "bw_check", &[]),
        // The last-level cache sweep's read (`llc.rs`), run when the figure is first read.
        ("bw_check", "bw_sweep", &["-DSWEEP"]),
        // Known-answer probe for the int8 coopmat accumulator fragment layout the i8cm GEMMs read
        // their `csub[i]` elements with — dispatched at init when such a tier could run; the
        // readback picks the GEMM build, and the tier is REFUSED when it is a layout no build
        // reads (see caps.rs `check_i8_coopmat_layout`).
        ("coopmat_i8_layout", "coopmat_i8_layout", &[]),
        // Known-answer probe for the wave64 path's one-subgroup-per-small-workgroup assumption —
        // dispatched at init on a device that takes that path, which is REFUSED when it fails
        // (see caps.rs `check_wave64_layout`).
        ("wave64_probe", "wave64_probe", &[]),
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
    // Subgroup-16 twins for the bandwidth-critical decode GEMV/reduction family (Intel R2, see
    // caps.sg_pref): every build of these SOURCES also gets a `<stem>_sg16` variant compiled with
    // -DSG=16 (subgroup width parameterized in the shader — shared-array sizing and lane strides
    // derive from SG; subgroup ops are width-agnostic). The base (SG=32) builds are byte-identical
    // to the pre-SG SPIR-V — the define only folds to the constants they already contained.
    // Selected at kernel-cache time by `caps.sg_pref == 16` (Intel); never created elsewhere.
    const SG16_SOURCES: &[&str] = &["native_gemv_id_multi_sg", "native_mmv_mw", "quant_q8_row"];
    let builds: Vec<(String, String, Vec<String>)> = builds
        .iter()
        .flat_map(|(src_stem, dst_stem, defines)| {
            let base = (
                src_stem.to_string(),
                dst_stem.to_string(),
                defines.iter().map(|d| d.to_string()).collect::<Vec<_>>(),
            );
            let mut out = vec![base.clone()];
            // Packed-metadata Q4_K twin of the OUTS4 int8 decode/verify layout (`-DQ4K_PACKED_META`):
            // one aligned 16-byte header load per sub-block instead of the byte/half loads of d,
            // dmin and the twelve packed scale bytes. Same dots, same lane layout — the scalar build
            // stays beside it for an exact A/B. The fused-quant builds get no twin, so
            // `mmv_mrow.q4k_packed_meta` does not reach them.
            let f = &base.2;
            if base.0 == "native_mmv_mrow"
                && f.iter().any(|d| d == "-DFMT_Q4K")
                && f.iter().any(|d| d == "-DOUTS4")
                && !f.iter().any(|d| d == "-DFUSE_QUANT")
            {
                let mut meta = base.2.clone();
                meta.push("-DQ4K_PACKED_META".to_string());
                out.push((base.0.clone(), format!("{}_packed_meta", base.1), meta));
            }
            // gfx12 twin of every int8 coopmat GEMM build (`-DI8CM_GFX12`): the same kernel
            // reading its accumulator elements through the gfx12 (RDNA4) fragment layout instead
            // of the RDNA3 one. The layout is the hardware's, so the backend picks the build the
            // init-time probe recognised (`caps::I8cmLayout`); the define only swaps the
            // `FRAG_ROW` macro, so the default build stays byte-identical.
            if matches!(*src_stem, "native_gemm_i8cm_q8_0" | "native_gemm_i8cm_kq") {
                let mut gfx12 = base.2.clone();
                gfx12.push("-DI8CM_GFX12".to_string());
                out.push((base.0.clone(), format!("{}_gfx12", base.1), gfx12));
            }
            // Fresh-accumulator twin of the coopmat f16 GEMMs float and K-quant weights take
            // (`-DFRESH_ACC`, suffix `_fa`, picked by `gemm.coopmat_fresh_acc` through
            // `native_gemm_fresh_acc_name` / the `gemm_proj*_fa` getters): each BK k-tile
            // accumulates from zero and is added into the running accumulators in f32. The default
            // builds stay byte-identical. `_cm8` and `_bf16cm` (resident-only, opt-in tiles) get
            // none.
            const FRESH_ACC_FORMATS: &[&str] = &[
                "-DFMT_F16",
                "-DFMT_BF16",
                "-DFMT_Q2K",
                "-DFMT_Q3K",
                "-DFMT_Q4K",
                "-DFMT_Q5K",
                "-DFMT_Q6K",
            ];
            let fresh_acc = match *src_stem {
                "gemm_proj" | "gemm_proj_warp" => true,
                "native_gemm_warp" => {
                    f.iter().any(|d| FRESH_ACC_FORMATS.contains(&d.as_str()))
                        && !f.iter().any(|d| d == "-DBF16CM" || d == "-DCM_M=8")
                }
                _ => false,
            };
            if fresh_acc {
                let mut fa = base.2.clone();
                fa.push("-DFRESH_ACC".to_string());
                out.push((base.0.clone(), format!("{}_fa", base.1), fa));
            }
            if SG16_SOURCES.contains(src_stem) {
                let mut sg_defines = base.2.clone();
                sg_defines.push("-DSG=16".to_string());
                out.push((src_stem.to_string(), format!("{dst_stem}_sg16"), sg_defines));
            }
            out
        })
        .collect();
    // STREAMED weight builds (resident-BDA): the `-DSTREAMED` build reads the weight from a
    // `bufferDeviceAddress` arena pool (native_weight_addr.glsl) instead of a bound SSBO, lifting the
    // ~4 GiB `maxStorageBufferRange` cap one SSBO binding imposes. `wants_streamed_twin` marks the
    // families that get a STREAMED build; `mechanism_b_resident` (below) marks the few whose
    // bound-SSBO build is STILL dispatched — every eager-runner / parity-recorder / production
    // consumer that used to justify a resident build for native_gemv(_sg/_rm/_rm_v2),
    // linear_f16/linear_bf16, or conv1d_silu(_par)/e2b_gate is gone (retired alongside the resident
    // paths themselves — production's `Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate` now
    // resolve the weight's own BDA address and dispatch the STREAMED build directly, same as every
    // other ported family), so those families dropped out of the resident whitelist too. For every
    // other family STREAMED is now the SOLE weight build — the bound-SSBO "resident" build is no
    // longer emitted, and the only families with a genuinely-live resident build left are the
    // mechanism-(b) ones (below), which is why the whitelist is named for that. The list below
    // still enumerates which families qualify for a STREAMED twin at all:
    //   * native_gemv / native_gemv_mrow / native_gemv_sg / native_gemv_rm / native_gemv_rm_v2 —
    //     decode/small-m GEMV family (any-m rows loop, spec-decode multi-row, subgroup-reduce
    //     projection band, multi-output-row, and its experimental variants). Both plain and
    //     -DUSE_RES builds get a twin: production DOES dispatch fused-residual GEMVs on resident
    //     weights (the decode Linear+Add fusion — the recorder's `linear_add_native`), and the
    //     resident-BDA endgame needs every bound-SSBO weight path covered, residual or not
    //     (`native_gemv_mrow` itself has no `-DUSE_RES` build today — the multi-row spec-decode path
    //     never fuses a residual — so the guard is a no-op there). The STREAMED arm only reroutes
    //     the weight-word chokepoint (NW), which is independent of the USE_RES residual-buffer
    //     binding shuffle — see native_gemv.comp's binding layout (WB dropped under STREAMED; RB2/YB
    //     shift is driven purely by USE_RES, unaffected by STREAMED).
    //   * native_gemm / native_gemm_warp — the prefill coopmat-dequant GEMM family (base 64×64 and
    //     the 8-warp warptile: wide/NARROW_N/A_GLOBAL/SPLIT_K/BM* × every quant format, plus the
    //     opt-in -DBF16CM / `_cm8` (-DCM_M=8) coopmat variants and the -DFMT_F16 split-K build). A
    //     streamed dense prefill Linear routes through the SAME tile the resident path picks, just
    //     arena-addressed (the adapter's `quant_linear`). Previously EXCLUDED BF16CM/CM_M=8/
    //     FMT_F16 as opt-in-only or float-upload-only — re-audited: none of the three change the
    //     weight-READ source. BF16CM/CM_M only retype/resize the coopmat A/B fragment (CMTYPE /
    //     CM_M/CM_N), and FMT_F16's dq/dqblk (native_decode.glsl) route through the exact same
    //     ru16->rb->NW() chokepoint every other format uses — so all three compile a working
    //     `_streamed` twin off the STREAMED arm this file already carries. Every native_gemm /
    //     native_gemm_warp variant now gets a twin.
    let wants_streamed_twin = |src_stem: &str, defines: &[String]| -> bool {
        match src_stem {
            "native_gemv" => true,
            "native_gemm" | "native_gemm_warp" => true,
            "native_gemv_mrow" | "native_gemv_sg" | "native_gemv_rm" | "native_gemv_rm_v2" => true,
            // Token-embedding gather (Op::EmbedGather): reads the GGUF table via the shared NW()
            // chokepoint, same as native_gemv. Every format variant gets a twin.
            "embed_gather" => true,
            // The int8 dp4a GEMV family. Same additive reasoning as the dequant GEMVs above
            // (including -DUSE_RES: production dispatches fused-residual int8 GEMVs on resident
            // weights too — the recorder's `linear_add_mmv`/`linear_mmv_mrow`); these carry their own
            // decode (not native_decode.glsl's), so each declares the `NW(i)` chokepoint locally —
            // see native_mmv.comp.
            "native_mmv" | "native_mmv_mrow" | "native_mmv_mw" => true,
            // `native_gemm_mmq_wide` is natively BDA-only (no bound-SSBO or `-DSTREAMED` toggle)
            // and dispatched through `gemm::native_gemm_mmq_wide_spv`, not `native_gemm_map.rs`.
            "native_gemm_mmq_wide" => false,
            // The tiled dp4a expert-GEMM family (base + every EXPERT_GRID tile variant). The
            // `-DPAGED` builds already read the arena by device address (LUT/slot form) and never
            // get a `_streamed` twin — STREAMED is the LUT-less resident form of the same read.
            stem if stem.starts_with("native_gemm_mmq_") => !defines.iter().any(|d| d == "-DPAGED"),
            // The id-indexed resident expert family. STREAMED repurposes `stride` as the
            // per-expert BYTE stride applied on the 64-bit pointer (ids picks the expert, no
            // LUT), killing the u32 element-space multiply's overflow reach; same PAGED
            // exclusion.
            "native_gemv_id"
            | "native_gemv_id_multi"
            | "native_gemv_id_multi_sg"
            | "native_mmv_id_q4_k" => !defines.iter().any(|d| d == "-DPAGED"),
            // The float-weight resident family: the dedicated f16/bf16 linear GEMVs (typed
            // buffer_reference reads — see linear_f16.comp's STREAMED doc), the mrow/vec4-tiled
            // `linear_f32r` family, and the non-coopmat fma prefill GEMM. `linear_f32.comp` (the
            // eager thread-per-output f32 GEMV) is NOT here — see the base builds list above for why
            // it's gone entirely. linear_res IS the fused-residual f16 GEMV file, included since
            // the resident-BDA endgame deletes every bound-SSBO weight path.
            "linear_f16" | "linear_f16_noext" | "linear_bf16" | "linear_f32r" | "linear_f32_mo"
            | "native_gemv_kq_fma" | "linear_res" | "native_gemm_fma" => true,
            // Model-specific float-weight kernels: qwen35's SSM depthwise conv1d+SiLU (both the
            // sequential and batch-pass-1 variants — conv1d_shift never reads the weight) and
            // gemma4 E2B's per-layer fused inp_gate GEMV. Same typed buffer_reference seam as the
            // linear family above (see conv1d_silu.comp's STREAMED doc). Every variant of these
            // sources gets a twin; NOT in `mechanism_b_resident` below — production's
            // `Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate` now resolve the weight's own
            // BDA address and dispatch this STREAMED build directly (the old bound-SSBO resident
            // build is dead), same as linear_f16/linear_bf16 above. (e2b_proj — the per-layer PROJ
            // counterpart — is gone entirely: see the base builds list above.)
            "conv1d_silu" | "conv1d_silu_par" | "e2b_gate" => true,
            // The coopmat f16/repacked-quant projection GEMM (prefill C=A·Wᵀ): the quant arms ride
            // along on the shared WQ() seam — see gemm_proj.comp's STREAMED doc.
            "gemm_proj" | "gemm_proj_warp" => true,
            // int8-coopmat Q8_0 prefill GEMM (`gemm.i8_coopmat_q8` measurement kernel, base +
            // -DROW_SCALE): the raw Q8_0 weight byte read (a local `rb()`/`NW()` chokepoint, not
            // native_decode.glsl's) gets the same inline-buffer_reference seam as gemm_proj — see
            // native_gemm_i8cm_q8_0.comp's STREAMED doc. Both defines only affect the ACTIVATION
            // scale source, never the weight binding.
            "native_gemm_i8cm_q8_0" => true,
            // Load-time Q8_0->E4M3 repack (feeds the -DPREPACK fp8-coopmat GEMM's prepacked weight
            // buffer): reads the Q8_0 source via the same native_decode.glsl NW() chokepoint as
            // native_gemm_warp — see repack_q8_to_f8.comp's STREAMED doc. The E4M3 output buffer
            // (binding 1) is a derived scratch buffer the arena doesn't own, so it stays bound.
            "repack_q8_to_f8" => true,
            _ => false,
        }
    };
    // Resident-BDA endgame: for every twin family the recorder now dispatches STREAMED-only
    // (weights read by 64-bit device address), the resident (non-`-DSTREAMED`) build is dead — the
    // `_streamed` twin is the SOLE weight build, emitted under the base (unsuffixed) name (see the
    // `else` arm below). `mechanism_b_resident` is the whitelist of twin-family builds whose
    // RESIDENT SPV is still genuinely dispatched (bound-descriptor read), so it must keep compiling
    // alongside the SUFFIXED streamed twin instead. Every surviving entry is mechanism-(b): the
    // standalone mmq Q4_K/Q6_K, the int8/fp8-coopmat GEMMs, the Q8_0→E4M3 repack, and
    // native_gemm_warp's `_cm8`/`_bf16cm` coopmat tiles all bind a `BdaSub` sub-range via vkb and
    // read through the bound descriptor — their resident build IS live, which is why the whitelist
    // is named for that mechanism (nothing else qualifies any more). native_gemv/_sg/_rm/_rm_v2,
    // linear_f16/linear_bf16, and conv1d_silu/conv1d_silu_par/e2b_gate used to be here too (the
    // eager `VulkanBackend::linear_native`/`linear_{f16,bf16}`, the `Recorder::linear_native_{sg,
    // rm,rm_v2}` parity dispatchers, and production's own `Recorder::conv1d_silu`/
    // `conv1d_silu_batch`/`e2b_gate` all bound the weight as an SSBO), but every one of those
    // callers is gone — the STREAMED twin is now the sole route everywhere
    // (`linear_native_at` and its `_sg`/`_rm`/`_rm_v2` siblings,
    // `Recorder::linear_at`/`linear_bf16_at`, and `Recorder::conv1d_silu`/
    // `conv1d_silu_batch`/`e2b_gate` themselves now resolve `device_addr()` and delegate to their
    // own `_streamed` twin), so dropping them from this whitelist just stops compiling the now-dead
    // bound-SSBO half. Everything else in a twin family (the dense/expert coopmat GEMM tiles, the
    // mmv/mrow/id float and dequant GEMVs, embed_gather, gemm_proj, native_gemm_fma) was ALREADY
    // STREAMED-only.
    // NOTE: `-DSTREAMED` is the ONLY reason the source of a dual family compiles twice, so it names
    // a real second build for EXACTLY these mechanism-(b) entries — the 5 emitted `_streamed` twins
    // (native_gemm_i8cm_q8_0 base + `_rowscale`, native_gemm_mmq_q4k/_q6k standalone, repack_q8_to_f8;
    // native_gemm_warp's cm8/bf16cm are whitelisted but resident-ONLY via `dead_streamed_twin`, so
    // they carry no twin). Elsewhere the define rides unconditionally on the sole build. Once these
    // dual sources lose their resident builds, `-DSTREAMED` becomes unconditional everywhere and
    // folds away with them — which is why it is NOT renamed/removed in isolation.
    let mechanism_b_resident = |src: &str, defines: &[String]| -> bool {
        match src {
            "native_gemm_i8cm_q8_0" | "repack_q8_to_f8" => true,
            "native_gemm_warp" => defines.iter().any(|d| d == "-DCM_M=8" || d == "-DBF16CM"),
            "native_gemm_mmq_q4_k" | "native_gemm_mmq_q6_k" => defines.is_empty(),
            _ => false,
        }
    };
    // Dead `_streamed` twins (#75): a few `mechanism_b_resident` families keep their
    // bound-descriptor resident build but nothing ever dispatches the arena-addressed twin.
    // `native_gemm_warp`'s native-coopmat `_cm8`/`_bf16cm` tiles are read straight from the
    // resident SPV by `Recorder::matmul_native_cm8` (and its bf16cm sibling) — never through the
    // `native_gemm_spv` arena map — so their STREAMED twin was compiled but unreachable. Emit
    // resident-only for them.
    let dead_streamed_twin = |src: &str, defines: &[String]| -> bool {
        src == "native_gemm_warp" && defines.iter().any(|d| d == "-DCM_M=8" || d == "-DBF16CM")
    };
    let builds: Vec<(String, String, Vec<String>)> = builds
        .into_iter()
        .flat_map(|(src_stem, dst_stem, defines)| {
            if !wants_streamed_twin(&src_stem, &defines) {
                return vec![(src_stem, dst_stem, defines)];
            }
            let mut sd = defines.clone();
            sd.push("-DSTREAMED".to_string());
            if mechanism_b_resident(&src_stem, &defines) {
                if dead_streamed_twin(&src_stem, &defines) {
                    // Resident is dispatched directly; the STREAMED twin has no caller — drop it.
                    vec![(src_stem, dst_stem, defines)]
                } else {
                    // Dual build: the resident SPV is live and the SUFFIXED streamed twin is too
                    // (parity recorders / production mmq / int8-coopmat parity). Keep both names.
                    let streamed = (src_stem.clone(), format!("{dst_stem}_streamed"), sd);
                    vec![(src_stem, dst_stem, defines), streamed]
                }
            } else {
                // STREAMED is the SOLE weight build — emit it under the base name (no `_streamed`
                // suffix): there is no resident sibling to disambiguate against.
                vec![(src_stem, dst_stem, sd)]
            }
        })
        .collect();
    let glslc = glslc_path();
    // The compiler the kernel-to-precision test preprocesses with (`glslc -E`), test-only.
    println!("cargo:rustc-env=INFR_TEST_GLSLC={}", glslc.display());
    if let Err(msg) = compile_shaders(&glslc, &out, &builds) {
        // `cargo::error` prints each line once as `error: infr-vulkan@…: <line>` and fails the
        // build when the script returns. Exiting non-zero instead would make cargo also dump the
        // script's stdout, printing the whole message a second time.
        for line in msg.lines() {
            println!("cargo::error={line}");
        }
        return;
    }
    // Shader-set fingerprint for the on-disk vkPipelineCache (see src/pcache.rs): FNV-1a over
    // every compiled SPIR-V blob in the (stable) build-list order. Any shader edit, new variant,
    // or glslc/define change flips it, and the persisted cache file is discarded wholesale —
    // stale pipeline entries never accumulate across shader-set changes.
    let mut h: u64 = 0xcbf29ce484222325;
    for (_, dst_stem, _) in &builds {
        let bytes = std::fs::read(format!("{out}/{dst_stem}.spv")).expect("read spv for hash");
        for b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    std::fs::write(
        format!("{out}/shader_fingerprint.rs"),
        format!("pub(crate) const SHADER_SET_FINGERPRINT: u64 = {h:#x};\n"),
    )
    .expect("write shader_fingerprint.rs");
    // Every output stem this build was asked to write, for the kernel-to-precision table's
    // coverage test (`precision_table.rs`, test-only). Read from `builds`, not from a scan of
    // OUT_DIR, which this script never clears: a removed kernel's stale `.spv` would stay in it.
    let mut stems: Vec<&str> = builds.iter().map(|(_, dst, _)| dst.as_str()).collect();
    stems.sort_unstable();
    stems.dedup();
    let mut list = String::from("pub(crate) const BUILT_STEMS: &[&str] = &[\n");
    for stem in stems {
        list += &format!("    {stem:?},\n");
    }
    list += "];\n";
    // Each stem with the arguments it is compiled with, for the shader scan of the same test
    // module.
    let mut sources: Vec<&(String, String, Vec<String>)> = builds.iter().collect();
    sources.sort_by(|a, b| a.1.cmp(&b.1));
    list += "pub(crate) const BUILT_ARGS: &[(&str, &[&str])] = &[\n";
    for (src, dst, defines) in sources {
        list += &format!("    ({dst:?}, &{:?}),\n", glslc_args(&out, src, defines));
    }
    list += "];\n";
    std::fs::write(format!("{out}/built_stems.rs"), list).expect("write built_stems.rs");
    // Generated dense-GEMM kernel-name → SPIR-V lookup for the prefill GEMM family (native_gemm /
    // native_gemm_warp). `Recorder::matmul_native_{off,f16a,splitk}` compute the kernel name for the
    // tile they want, then load its SPIR-V here — a runtime `&str` → compile-time `include_bytes!`
    // bridge, single-sourced in the recorder (no hand-kept parallel match to drift). Since STREAMED
    // is the sole weight build for these tiles, the name and the emitted `.spv` stem are identical:
    // the map is the exhaustive name→SPV switch, not a resident→twin remap. Keyed by dst_stem; the
    // arena is read by 64-bit address, so nothing binds a resident SSBO. native_gemv keeps its own
    // selector. Excludes dst names ending in `_streamed` (the dual-build keepers' suffixed twins:
    // mmq / int8-coopmat, dispatched through their own getters).
    let mut gemm_names: Vec<String> = builds
        .iter()
        .filter(|(_, dst, defines)| {
            dst.starts_with("native_gemm")
                && !dst.ends_with("_streamed")
                && defines.iter().any(|d| d == "-DSTREAMED")
        })
        .map(|(_, dst, _)| dst.clone())
        .collect();
    gemm_names.sort();
    gemm_names.dedup();
    let mut map = String::from(
        "// Generated by build.rs — dense-GEMM kernel name to its (name, SPIR-V). The weight build is\n\
         // STREAMED-only, so the name IS the emitted .spv stem; 'static literals cache distinctly.\n\
         pub(crate) fn native_gemm_spv(name: &str) -> (&'static str, &'static [u32]) {\n\
         \x20   macro_rules! v {\n\
         \x20       ($n:literal) => {{\n\
         \x20           static S: OnceLock<Vec<u32>> = OnceLock::new();\n\
         \x20           (\n\
         \x20               $n,\n\
         \x20               S.get_or_init(|| spv_words(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/\", $n, \".spv\"))))\n\
         \x20                   .as_slice(),\n\
         \x20           )\n\
         \x20       }};\n\
         \x20   }\n\
         \x20   match name {\n",
    );
    for r in &gemm_names {
        map += &format!("        {r:?} => v!({r:?}),\n");
    }
    map += "        _ => panic!(\"no dense GEMM SPIR-V for kernel {name}\"),\n    }\n}\n";
    // The fresh-accumulator twin of each dense-GEMM tile that has one: `Some(<name>_fa)`, `None`
    // for a tile without (a format outside `FRESH_ACC_FORMATS`).
    map += "\n// Generated by build.rs — a dense-GEMM kernel name to its `gemm.coopmat_fresh_acc` twin.\n\
            pub(crate) fn native_gemm_fresh_acc_name(name: &str) -> Option<&'static str> {\n\
            \x20   match name {\n";
    for r in &gemm_names {
        let twin = format!("{r}_fa");
        if gemm_names.contains(&twin) {
            map += &format!("        {r:?} => Some({twin:?}),\n");
        }
    }
    map += "        _ => None,\n    }\n}\n";
    // Every fresh-accumulator build, the `gemm_proj*` twins included, for the test that creates
    // each one's pipeline (`every_fresh_acc_twin_builds`).
    let mut fresh: Vec<&str> = builds
        .iter()
        .map(|(_, dst, _)| dst.as_str())
        .filter(|dst| dst.ends_with("_fa"))
        .collect();
    fresh.sort_unstable();
    fresh.dedup();
    map += "\n// Generated by build.rs: the stem of every `-DFRESH_ACC` build.\n\
            #[cfg(test)]\n\
            pub(crate) const FRESH_ACC_STEMS: &[&str] = &[\n";
    for stem in fresh {
        map += &format!("    {stem:?},\n");
    }
    map += "];\n";
    std::fs::write(format!("{out}/native_gemm_map.rs"), map).expect("write native_gemm_map.rs");
}

/// Generate `rope_limits.glsl`: `ROPE_SINCOS_MAX`, the largest angle `rope_angle.glsl` takes,
/// from `infr_core::math::ROPE_ANGLE_MAX`, the same constant the seam's context refusal reads, so
/// the two cannot drift. Written as a decimal literal, because older glslang (shaderc 2026.3) does
/// not fold `uintBitsToFloat` in a global `const` initializer. `{:?}` prints the shortest decimal
/// that parses back to the same `f32`, so the literal is the constant's exact value.
fn gen_rope_limits(out: &str) {
    let literal = format!("{:?}", infr_core::math::ROPE_ANGLE_MAX);
    let s = format!(
        "// Generated by build.rs from infr_core::math::ROPE_ANGLE_MAX. Do not edit.\n\
         const float ROPE_SINCOS_MAX = {literal};\n"
    );
    std::fs::write(format!("{out}/rope_limits.glsl"), s).expect("write rope_limits.glsl");
}

/// Generate `native_grids.glsl` (the i-quant lookup tables) from `infr_core::iquant_grids` —
/// single source of truth, baked into the per-format SPIR-V at build time. Each table is
/// `#if`-guarded by the formats that use it. WGSL/GLSL has no u64, so u64 grids are emitted as u32
/// pairs (lo, hi).
///
/// Each table is emitted TWICE: the raw data as a `const` array (`C_<name>`) plus a `shared`
/// mirror (`<name>`) that `grid_init()` fills cooperatively once per workgroup. The dequant code
/// only ever indexes the shared mirror: a dynamically-indexed large `const` array is lowered
/// (glslang emits one initialized Function-storage copy PER ACCESS SITE; RADV/ACO puts them in
/// per-invocation scratch) to a full table materialization in scratch memory by every invocation —
/// the IQ2_S id-GEMV carried 1 MB of scratch per wave and ran ~400x slower than its memory
/// traffic, stacking one real MoE decode step (40 layers x gate/up/down, 8 experts) past amdgpu's
/// ~10 s gfx-ring timeout (device-lost TDR on Qwen3.6-35B-A3B IQ3_S; `ring gfx_0.0.0 timeout` in
/// dmesg). The single sequential access site inside `grid_init()`'s copy loop is promoted to
/// SPIR-V constant data by Mesa (`nir_opt_large_constants`) instead — no scratch at all. Every
/// USE_GRID includer must run `GRID_INIT;` (see native_decode.glsl) at the top of main() — it
/// contains a barrier(), so it must sit in uniform control flow.
fn gen_grids(out: &str) {
    use infr_core::iquant_grids as g;
    // (name, guard, u32 word count) for every emitted table, driving grid_init()'s copy loops.
    let mut tables: Vec<(String, String, usize)> = Vec::new();
    let mut decl = |name: &str, guard: &str, words: &mut dyn Iterator<Item = u32>| -> String {
        let mut t = format!("#if {guard}\nconst uint C_{name}[] = uint[](");
        let mut n = 0usize;
        for v in words {
            t += &format!("{v}u,");
            n += 1;
        }
        t.pop();
        t += &format!(");\nshared uint {name}[{n}];\n#endif\n");
        tables.push((name.to_string(), guard.to_string(), n));
        t
    };
    let mut s =
        String::from("// Generated by build.rs from infr_core::iquant_grids. Do not edit.\n");
    let ks_guard = "defined(FMT_IQ2XXS) || defined(FMT_IQ2XS) || defined(FMT_IQ3XXS)";
    s += &decl(
        "KSIGNS",
        ks_guard,
        &mut g::KSIGNS_IQ2XS.iter().map(|&v| v as u32),
    );
    let lohi = |grid: &'static [u64]| grid.iter().flat_map(|&v| [v as u32, (v >> 32) as u32]);
    s += &decl(
        "G_IQ2XXS",
        "defined(FMT_IQ2XXS)",
        &mut lohi(&g::IQ2XXS_GRID),
    );
    s += &decl("G_IQ2XS", "defined(FMT_IQ2XS)", &mut lohi(&g::IQ2XS_GRID));
    s += &decl("G_IQ2S", "defined(FMT_IQ2S)", &mut lohi(&g::IQ2S_GRID));
    s += &decl(
        "G_IQ3XXS",
        "defined(FMT_IQ3XXS)",
        &mut g::IQ3XXS_GRID.iter().copied(),
    );
    s += &decl(
        "G_IQ3S",
        "defined(FMT_IQ3S)",
        &mut g::IQ3S_GRID.iter().copied(),
    );
    s += &decl(
        "G_IQ1S",
        "defined(FMT_IQ1S) || defined(FMT_IQ1M)",
        &mut lohi(&g::IQ1S_GRID),
    );
    s += "void grid_init() {\n";
    s += "    uint gstep = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;\n";
    for (name, guard, n) in &tables {
        s += &format!("#if {guard}\n");
        s += &format!(
            "    for (uint gi = gl_LocalInvocationIndex; gi < {n}u; gi += gstep) {{ {name}[gi] = C_{name}[gi]; }}\n"
        );
        s += "#endif\n";
    }
    s += "    barrier();\n}\n";
    std::fs::write(format!("{out}/native_grids.glsl"), s).expect("write native_grids.glsl");
}

/// The arguments `glslc` compiles one build with, less its output path: the fixed flags, the
/// include directory, the build's defines and its source. The kernel-to-precision test replays
/// them under `-E` (see `BUILT_ARGS`), so it preprocesses what is compiled.
fn glslc_args(out: &str, src_stem: &str, defines: &[String]) -> Vec<String> {
    let mut args: Vec<String> = GLSLC_FLAGS.iter().map(|f| f.to_string()).collect();
    args.push(format!("-I{out}"));
    args.extend(defines.iter().cloned());
    let src = format!("shaders/{src_stem}.comp");
    // A source that takes `params.glsl` declares its workgroup size by specialization constant.
    // Targeting SPIR-V 1.5 keeps that a `WorkgroupSize` constant; 1.6 would make it `LocalSizeId`,
    // which needs the `maintenance4` device feature.
    let text = std::fs::read_to_string(&src).unwrap_or_else(|e| panic!("read {src}: {e}"));
    if text.contains("#include \"params.glsl\"") {
        args.push("--target-spv=spv1.5".to_string());
    }
    args.push(src);
    args
}

/// The `glslc` flags every shader compiles with.
const GLSLC_FLAGS: [&str; 3] = ["-fshader-stage=comp", "--target-env=vulkan1.3", "-O"];

/// Output stems of the builds [`compile_shaders`] compiles first, before the rest fan out: the
/// ones an old `glslc` is most likely to reject. `deltanet_prep` is the cooperative-matrix shader
/// shaderc 2023.8 failed on (#93); the others each carry one of the newest constructs the shaders
/// use — E4M3 and bf16 cooperative matrices, int8 cooperative matrices with buffer references,
/// packed integer dot products, buffer references, clustered subgroup reductions.
///
/// They are entries of the real build list rather than a hand-written probe shader, so they
/// cannot drift from what the build needs, and compiling them first costs nothing: their output
/// is the real output. They only make a too-old toolchain fail in seconds; a failure anywhere
/// else gets the same message from [`glslc_failure`].
const CANARIES: &[&str] = &[
    "deltanet_prep",
    "native_gemm_f8cm_q8_0",
    "native_gemm_warp_bf16cm",
    "native_gemm_i8cm_q8_0_streamed",
    "native_gemm_dp4a_q4k",
    "linear_f16",
    "attn_flash_warp",
];

/// What is known about which `glslc` builds the shaders, and which one the build runs (see
/// [`glslc_path`]). Known-good and known-bad releases only: the first release that compiles
/// every shader has not been pinned down.
const GLSLC_HELP: &str = "Known to build every shader: shaderc 2026.1, 2026.3 and 2026.4. \
Known not to: shaderc 2023.8 (Ubuntu 24.04's package).\n\
Install a current Vulkan SDK (https://vulkan.lunarg.com/sdk/home), or shaderc 2026 or newer.\n\
The build runs the glslc on PATH, else the Vulkan SDK's ($VULKAN_SDK/Bin, or bin on Linux and macOS).";

/// Why one `glslc` run did not produce its SPIR-V.
enum GlslcError {
    /// The process could not be started at all.
    Spawn(std::io::Error),
    /// It ran and exited unsuccessfully, printing `stderr`.
    Failed {
        status: std::process::ExitStatus,
        stderr: String,
    },
}

type Build = (String, String, Vec<String>);

/// Compile every `(source stem, output stem, defines)` build to `{out}/{output stem}.spv`, the
/// [`CANARIES`] first, and return the message to stop the build with if any compile fails.
fn compile_shaders(glslc: &Path, out: &str, builds: &[Build]) -> Result<(), String> {
    for (src_stem, _, _) in builds {
        println!("cargo:rerun-if-changed=shaders/{src_stem}.comp");
    }
    let (canaries, rest): (Vec<&Build>, Vec<&Build>) = builds
        .iter()
        .partition(|(_, dst_stem, _)| CANARIES.contains(&dst_stem.as_str()));
    for name in CANARIES {
        assert!(
            canaries.iter().any(|(_, dst_stem, _)| dst_stem == name),
            "canary build `{name}` is not in the build list; update CANARIES"
        );
    }
    compile_parallel(glslc, out, &canaries)?;
    compile_parallel(glslc, out, &rest)
}

/// Compile `builds`, spread over the build script's job allowance (`NUM_JOBS`, which cargo sets
/// from `-j`).
///
/// One `glslc` process per variant, one after another, made every shader edit a multi-minute
/// rebuild — worst on Windows, where starting a process costs several times what it does on Linux.
/// The builds are independent (each writes only its own `.spv`), and everything downstream reads
/// the outputs back in list order, so completion order is irrelevant. The first failure wins:
/// workers start no new compile once one has failed, and failures already in flight are only
/// counted, so the build stops with one message rather than one per worker.
fn compile_parallel(glslc: &Path, out: &str, builds: &[&Build]) -> Result<(), String> {
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first: Mutex<Option<String>> = Mutex::new(None);
    let others = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(builds.len()) {
            scope.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let Some((src_stem, dst_stem, defines)) =
                        builds.get(next.fetch_add(1, Ordering::Relaxed))
                    else {
                        break;
                    };
                    let src = format!("shaders/{src_stem}.comp");
                    let run = Command::new(glslc)
                        .args(glslc_args(out, src_stem, defines))
                        .arg("-o")
                        .arg(format!("{out}/{dst_stem}.spv"))
                        .output();
                    let err = match run {
                        Ok(o) if o.status.success() => continue,
                        Ok(o) => GlslcError::Failed {
                            status: o.status,
                            stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
                        },
                        Err(e) => GlslcError::Spawn(e),
                    };
                    failed.store(true, Ordering::Relaxed);
                    let mut first = first.lock().unwrap_or_else(|e| e.into_inner());
                    if first.is_none() {
                        let what = if defines.is_empty() {
                            format!("{src} (output {dst_stem}.spv)")
                        } else {
                            format!("{src} with {} (output {dst_stem}.spv)", defines.join(" "))
                        };
                        *first = Some(glslc_failure(glslc, &what, err));
                    } else {
                        others.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    match first.into_inner().unwrap_or_else(|e| e.into_inner()) {
        None => Ok(()),
        Some(msg) => match others.into_inner() {
            0 => Err(msg),
            n => Err(format!(
                "{msg}\n({n} more shader(s) failed while this one was being reported.)"
            )),
        },
    }
}

/// The message a failed `glslc` run stops the build with: which shader, which `glslc` and its
/// version, what it printed, and what to do about it. The wording follows the evidence — a
/// diagnostic on stderr usually means a shaderc too old for the shader; silence or a failure to
/// start means `glslc` itself is broken or missing.
fn glslc_failure(glslc: &Path, what: &str, err: GlslcError) -> String {
    let shown = glslc_display(glslc);
    let (status, stderr) = match err {
        GlslcError::Spawn(e) => return format!("cannot run {shown}: {e}\n{GLSLC_HELP}"),
        GlslcError::Failed { status, stderr } => (status, stderr),
    };
    let version = Command::new(glslc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|v| {
            let text = String::from_utf8_lossy(&v.stdout).into_owned();
            text.lines().next().map(|l| l.trim().to_string())
        })
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let head = format!(
        "glslc failed to compile {what} ({status})\n  glslc:   {shown}\n  version: {version}\n"
    );
    if stderr.trim().is_empty() {
        return format!(
            "{head}It printed nothing. A glslc that exits without a diagnostic most likely \
             crashed or could not load (a missing library, a broken install) rather than \
             rejecting the shader.\n{GLSLC_HELP}"
        );
    }
    let diagnostic: String = stderr.lines().map(|l| format!("  {l}\n")).collect();
    format!(
        "{head}glslc said:\n{diagnostic}\
         The usual cause is a shaderc too old for infr's shaders.\n{GLSLC_HELP}"
    )
}

/// How a failure message names the `glslc` that ran: the path itself when [`glslc_path`] chose
/// one, else the bare name the OS resolves from `PATH`, with the first `glslc` file there as a
/// hint. That file is only what is most likely to have run: the OS skips a non-executable file
/// on Unix, and searches its own directories first on Windows.
fn glslc_display(glslc: &Path) -> String {
    if glslc.components().count() > 1 {
        return glslc.display().to_string();
    }
    let exe = format!("glslc{}", std::env::consts::EXE_SUFFIX);
    let first = std::env::var_os("PATH").and_then(|p| {
        std::env::split_paths(&p)
            .map(|dir| dir.join(&exe))
            .find(|cand| cand.is_file())
    });
    match first {
        Some(found) => format!("glslc (from PATH, first match {})", found.display()),
        None => "glslc (not found on PATH)".to_string(),
    }
}

/// The `glslc` to run: the one on `PATH`, else the Vulkan SDK's (`$VULKAN_SDK/Bin`).
///
/// The SDK installer sets `VULKAN_SDK` and adds its `Bin` to the system `PATH`, but a shell
/// opened before the install still has the old `PATH` — the usual first-build failure on a fresh
/// Windows setup. Falling back to `VULKAN_SDK` covers that without changing which `glslc` wins
/// when one is already on `PATH`. (`Bin` is the Windows SDK's spelling, `bin` the Linux and macOS
/// SDKs'; Windows paths are case-insensitive, so trying both is right everywhere.)
fn glslc_path() -> PathBuf {
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let exe = format!("glslc{}", std::env::consts::EXE_SUFFIX);
    let on_path = std::env::var_os("PATH")
        .is_some_and(|p| std::env::split_paths(&p).any(|dir| dir.join(&exe).is_file()));
    if !on_path {
        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            let sdk = PathBuf::from(sdk);
            if let Some(found) = ["Bin", "bin"]
                .iter()
                .map(|bin| sdk.join(bin).join(&exe))
                .find(|cand| cand.is_file())
            {
                return found;
            }
        }
    }
    PathBuf::from("glslc")
}
