# What still separates Vulkan MoE prefill and decode from llama.cpp on the RX 7900 XTX

2026-11-14.

**Tag:** vulkan · perf · **Blocked on:** nothing; each item is its own slice

The RADV column of this gap is in
[`perf/devices/rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md), run 13
(2026-12-26, `25f3a9b5`). On `Qwen3-30B-A3B Q4_K_M` it is behind llama.cpp at
`pp512@d0`, `tg128@d0`, `pp2@d0` to `pp8@d0` and `tg64@d4k` (0.787 to 0.990),
and at depth at `pp2`, `tg256` and `pg2048,256`, 16k and 32k (0.649 to 0.858);
the other context loads and short turns are ahead. The paragraphs below are the
AMD Windows driver's, and the experts' int8 prefill tier the Windows driver runs
is off under RADV (the dense GEMM lost there: `docs/kernel-tuning.md`, the
`gemm_i8cm_kq` RADV paragraph), which is the first difference to explain in the
prefill row.

Measured on the RX 7900 XTX with the AMD Windows driver (not RADV), pp512 / tg,
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1` against llama.cpp `5676dfbe0`'s
`GGML_VK_PERF_LOGGER=1`, after the Q6_K expert GEMM, split-K window, router
top-k and router GEMV fixes. ERNIE-4.5-21B-A3B Q4_K_M pp512 device time is 157.5
ms against llama.cpp's 129.4 ms; what is left, largest first:

- **Dense K-quant prefill now runs on int8 coopmat (2026-11-15, CHANGELOG); what
  that slice left:**
  - The GEMM is gated on the AMD proprietary driver (`i8cm_kq_ready`). RADV
    RDNA4 was not measured; the old Q8_0 int8 kernel lost to f16 there
    (`docs/perf/playbook.md`), but that kernel staged a 16-column tile per
    workgroup and is not evidence about this one. Measure there before widening.
    RDNA3 RADV was measured and declined (`docs/kernel-tuning.md`, the
    `gemm_i8cm_kq` RADV paragraph).
  - Q5_0, Q5_1 and MXFP4 have no int8 coopmat build. Q5_0 and Q5_1 prefill
    dequantize into `native_gemm_warp_*`; MXFP4 has no warp build
    (`native_gemm_warp_kernel_name` returns `None` for it). llama.cpp runs all
    of them on the same int8 coopmat MMQ on RDNA3. Each is a weight decode in
    `prefetch` / `store_to_shared` of `native_gemm_i8cm_kq.comp` plus a build.
  - Q8_0 runs on the kq GEMM wherever `gemm_i8cm_kq.enabled` is on (the
    `amd-proprietary-i8cm-kq` row). `native_gemm_i8cm_q8_0.comp` is reached only
    through the `gemm.i8_coopmat_q8` opt-in (off by default, set by no row),
    which wins over the kq tier for Q8_0 in `quant_linear`
    (`adapter/linear_route/coopmat_gemm.rs`). It also carries the
    `INFR_I8_ROW_SCALE` experiment and a `-DSTREAMED` twin, so retiring it means
    moving that experiment first.
  - The MoE expert GEMMs run int8 coopmat tiers of their own for every format
    that has one behind a tuning parameter: `Q4_K`/`Q6_K`
    (`moe.coopmat_experts`, on for discrete RDNA3 RADV), `Q5_0`/`Q8_0`
    (`moe.coopmat_q5_0_q8_0`, on for the same cards) and `MXFP4`
    (`moe.coopmat_mxfp4`, off: it regressed); the dp4a `native_gemm_mmq_*_xp*`
    tiles are the fallback. The streamed dense path has used the tier since
    2026-11-15 (`internals/disk-streaming.md` §9, step 4).
  - No split-K variant; no tile between the two was tried (the tile figures are
    in `docs/kernel-tuning.md`, the `gemm_i8cm_kq` tile paragraph).
  - Precision:
    [`int8-prefill-accuracy-default`](int8-prefill-accuracy-default.md) has the
    measured cost on real text.
  - Q6_K reads `d` and its scale pair as the whole 32-bit word holding them, as
    `native_decode.glsl`'s `ru16` does: for a word-aligned superblock the `d`
    word runs 2 bytes past the superblock's end. That stays in bounds because
    every weight upload is padded to a 4-byte multiple
    (`linear::pad_to_u32_align`): only an odd superblock count ends a buffer on
    a word-aligned last superblock, and its 210-byte tail is then 2 bytes short
    of a word, which the pad fills. The `ql`/`qh` reads end inside the
    superblock.
- **Expert gate/up dp4a GEMM (`native_gemm_mmq_q4k_xp`):** 946.3 us vs 903.8 us
  per call (54 calls), ~2.3 ms per pp512. Small; the Q6_K down that was 3x
  behind is now at parity (1087.5 vs 1071.3 us).
- **Activation quant passes:** `quant_q8_gather` 97.9 us + `quant_q8` 73.2 us
  per MoE layer; llama.cpp's `MUL_MAT_ID` quantizes inside its own pipeline.
  Both batched arms quantize once per row now, the paged one since `e55aa96c1`
  (see [`kernel-tuning/moe.md`](../kernel-tuning/moe.md), "Batched MoE
  activation quantize"); the figure has not been taken again on this driver.
- **Decode:** the figures are in `perf/devices/rx7900xtx-amdwin.md`. Per-op the
  id-indexed expert GEMVs are close; per-token device time (no replay) is below
  the wall time, so part of the rest is host/submit side and was not profiled.
  Qwen3-30B-A3B decode per-op is at or below llama.cpp's.
- **Decode, like for like (2026-12-01).** The Qwen3-30B-A3B tg64 d0 gap on the
  XTX stands (`docs/perf/benchmarking.md`), and ERNIE on the RX 9060 XT under
  RADV is in `perf/vulkan-long-context.md`, "ERNIE re-measured". The per-op
  parity above says the remainder is outside the expert GEMVs: profile a whole
  decode token against llama.cpp's, host and submit side included, before
  choosing a kernel.

**Paged decode throughput** is no longer here: the early-submit cadence
(`paging.early_submit_dispatches`) replaced the overlap the accidental watchdog
split used to give, and the measured breakdown of a paged decode step and the
larger options it points to are in `docs/internals/disk-streaming.md` ("The
paged MoE decode step" and step 5). What that slice found and left is
[`paged-early-submit-left`](paged-early-submit-left.md).

**Not re-measured:** the README / `docs/perf/results.md` table, which is a RADV
snapshot.
