# The integer block sum on the XTX: decode cost and a shadow line

2026-12-28.

**Tag:** speed, accuracy · **Blocked on:** nothing

Left by storing the int8 block sum as an integer code sum, on an RX 7900 XTX
(RADV). The figures below are against `f627af3be`, the base the change was first
measured on.

- **Decode is 0.5% slower** on `Qwen3-8B-Q4_K_M` `tg64` (149.43 to 148.62 t/s,
  reps 149.25-149.66 against 148.44-148.86), 0.4% on the 1.7B, nothing on the
  0.6B; 8B `tg64` at depth 16384 lost 0.3%. `infr bench`, ABBA under
  `gatr perf`, the last 10 of 20 reps. The `Q4_K` multi-row GEMV readers
  (`native_mmv_mrow`) compile to 13 to 31 more instructions: an `int16` load and
  a conversion where the f16 sum loaded as `d16`. Moving the conversion in the
  source changed no machine code, and a float reduction in the quantizers
  changed no time. `Q6_K` readers compile to identical code.
- **Prefill at depth, 8B:** `pp512@d16384` 1971 to 1975 t/s (`f627af3be` against
  the change, the same method).
- **Not measured: 8B `pp512@d32768` on the XTX.** Still to do, `infr` built from
  `56a4c56ba` against this change, under `gatr perf` in ABBA order. The card's
  page has 1,282 t/s for `infr` and 1,055 for llama.cpp.
- **A cheaper reader, not timed:** factor the term as `da * (f0*dp - f1*sum)`,
  one VALU instruction less per row and step (the `Q4_K` reader goes from 855 to
  839 instructions on a Raphael iGPU). It gives other output bits and needs a
  new `Form`; only a timing decides.
- **Untried fix, a slice of its own:** store `sact` as f32, preferably the
  scaled sum `dact·Σq`, which f32 holds exactly (11 bits by 12), so that a
  reader loads one f32 with no conversion and no multiply and the values stay as
  now. Storing `Σq` as f32 drops the conversion and keeps the multiply. Either
  way it costs 4 bytes a block instead of 2 in every `sact` buffer (rows times
  `in_f`/32 blocks), and changes every allocation of one, every producer and
  reader shader, their token snapshots and the test harnesses that decode
  `int16`, then the bit checks, the tolerance gates and the timings again. That
  it wins the time back is a guess until measured.
- **`gpu_seam_tolerance_qwen3` logs one new `UNEXPECTED` shadow line**, advisory
  on this card: prompt 0's `decode [Int8]` `kl_max` is 2.25e-2 at position 33
  against its 1e-2 row (5.25e-3 before). The logit deviation from the f32
  reference is unchanged there and in the other int8 cells, and the `ernie_q4`
  run lost a like line (1.12e-2) it had before. The table gate passes.
- **The int8 cooperative-matrix GEMM on this card under Windows.** AMD's Windows
  driver takes `gemm_i8cm_kq` there by default, and no run has covered it since
  the change. On the RX 9060 XT, where a row turns it off, the large-activation
  and `kernel_precision::int8` tests pass with
  `INFR_TUNE=gemm_i8cm_kq.enabled=true` (24 tests, `2a3a5a905`, driver 26.12.1;
  the `native_gemm_i8cm_*_m_gfx12` builds ran, every output finite). Still to
  do: `linear_large_activations_on_vulkan` and those tests on the RX 7900 XTX
  under Windows, which takes the builds for the RDNA3 layout.
- **No loss on the RX 9060 XT** under AMD's Windows driver 26.12.1: `1213914b3`
  against `2a3a5a905`, `Q4_K_M`, `infr bench` under `gatr perf`, arms
  alternated. 0.6B `tg64` 453.59 to 454.30 t/s and 8B `tg64` 61.94 to 61.96
  (four runs an arm, the later half of 20 and 10 reps); 8B `pp512@d16384` 865.39
  to 866.08 and `pp512@d32768` 585.85 to 586.65 (two runs an arm, 3 reps).
- **About 0.6% on the Raphael's prefill** (same driver and method, two runs an
  arm): 0.6B `pp512` 567.58 to 564.16 t/s (10 reps), 0.6B `pp512@d4096` 182.12
  to 181.07 (3 reps), 8B `pp512` 47.38 to 47.06 (3 reps; one run of the old
  build, two of the new, then the PC was restarted). Its 0.6B `tg64` runs spread
  from 44.7 to 63.1 t/s and say nothing. Still to do there: 0.6B and 8B `tg64`.
  The 8B at depth was left out: about an hour per context fill.
