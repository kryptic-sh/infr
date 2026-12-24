# LFM3 against llama.cpp: CPU closed, Vulkan items left

2026-11-14.

**Tag:** perf · lfm3 · **Blocked on:** nothing; what is left is the owed
device-page figures, the Vulkan0 attention and head gate, and the Vulkan1 items
below, each its own slice (the CPU remainder is in
[`cpu-prefill-decode-remaining`](cpu-prefill-decode-remaining.md))

- **Owed to the Windows install's device pages** (`rx7900xtx-amdwin.md`,
  `raphael-amdwin-ddr5-6000-64gb.md`, edited only by that machine); no newer
  LFM3 figure is on either page. Vulkan0, the int8 coopmat K-quant GEMM
  (CHANGELOG): LFM3 pp512 7165.3 / 7045.8 to 12098.1 / 12075.9 t/s against
  llama.cpp's 10172.32. Vulkan1, the register-blocked `native_gemm_dp4a_kq`
  GEMM, `attn_nc_fa` and a four-output int8 decode GEMV at every width
  (2026-11-15, CHANGELOG; three reps interleaved with the previous build against
  `llama-bench`): LFM3-1.7B pp512 236.7-236.8 against 195.95, tg128 26.7 against
  25.27.
- **Vulkan0 pp512 profile** (`INFR_PROF_OPS`, 2 reps): the head-gate GEMV at
  80.8 us per attention layer (after the int8 coopmat GEMM; the 75.3 us per
  layer below is from the profile before it), attention (`attn_flash_warp_bm32`
  275.5 us, `attn_pv_warp` 215.9 us) and the quant passes at 14.7 us each. The
  head-gate projection (2048x16) at m=512 runs as the per-row GEMV
  (`gemv_streamed`, one workgroup per output): 75.3 us per layer on Vulkan0
  against llama.cpp's 3.956 us, 1.25% of device time; 162.6 us per chunk on the
  integrated GPU. No prefill GEMM tiles n below 64, so a fix is a small-n
  kernel, or a padded weight plus a gate stride on `Op::HeadGate` on all three
  backends.
- **Vulkan1 (integrated), open.** The pp512 profile (one rep): LFM3 2.16 s of
  device time, of it the fused gate/up 971.0 ms (10.1 ms per call), `ffn_down`
  250.0 / 243.1 ms (Q6_K / Q4_K), attention 94.2 ms.
  - `native_gemm_dp4a_kq` reaches about 805 GFLOPS on the Qwen3-1.7B gate/up
    shape (2·128·2048·12288 in 8.0 ms); the device's dp4a peak was not measured.
    Untried: nibble-packed Q4_K in shared memory (half the weight reads,
    llama.cpp's layout) and a wider k step with fewer staging registers; the
    larger per-thread tiles lost to register spills (`perf/playbook.md`).
  - Chunks of 64 rows or fewer keep the `native_gemm_mmq_*` tile
    (`gemm.dp4a_kq_min_rows`, `kernel-tuning.md`). The shipped dp4a tile is 128
    tokens by 64 rows; the sweep's 64-token tile was never timed at pp64 or
    below.
  - Saturating against non-saturating dp4a on the RDNA2 iGPU: the one AMD figure
    for the plain form went the other way (gate/up 13.6 to 14.5 ms, Windows
    driver; `perf/playbook.md`), yet `07732677` (2026-12-05) made it the default
    everywhere, measured on the MX550 only. The Raphael amdwin sweep at
    `9c47268e`, which contains it, has Qwen3-1.7B pp512 at 211 t/s against
    231.9-232.0 on 2026-11-15; other commits (`2abeb482`) may explain the drop.
    Under RADV it costs nothing at pp512 or tg128 and 1.8% at pp64
    (`perf/playbook.md`, 2026-12-20). Owed: the same A/B on the Windows install.
    `no_shader_calls_dot_packed_4x8_acc_sat` (`shader_builtin_lint.rs`) now
    rejects the saturating call and no tuning switch picks between the forms, so
    the A/B needs a temporary local build of the saturating form, which cannot
    land as is.
  - The Q6_K lm_head decode is behind: 7.6 ms (LFM3) and 9.0 ms (Qwen3) against
    llama.cpp's 7319.04 and 8460.76 us. llama.cpp runs Q6_K on its dequant GEMV
    on AMD; infr's scalar Q6_K GEMV is far slower there (19.5 ms for the LFM3
    lm_head with `kernels.vulkan.mmv_mw=false`, now `mmv_mw.decode_int8=false`).
  - Not measured: any other non-coopmat GPU. Intel Arc, a discrete RDNA1/RDNA2
    card or anything else without an f16 cooperative matrix takes the dp4a GEMM
    and the new attention unmeasured. The four-output GEMV, gated on
    `Capabilities::integrated`, reaches no discrete GPU but every other
    integrated one (Intel iGPUs, Apple GPUs under MoltenVK), measured on
    neither; small-m prefill (rows 2-8) at `in_f` of 2048 or more takes it too,
    unmeasured.
  - Verify batches past 8 rows take the two-output m16 GEMV build, so on an
    integrated GPU decode and such a verify no longer share a reduction when
    `in_f` is 2048 or more (they already did not below 2048 on any device).
  - `kquant_linear_*_within_int8_bound` (`seam_op_parity`) runs through the
    adapter and so through the dp4a GEMM on this device, but asserts which GEMM
    ran only for the int8 coopmat one; a dp4a counter like `i8cm_kq_counts`
    would make it say so.
