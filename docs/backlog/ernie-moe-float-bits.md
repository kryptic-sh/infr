# ERNIE-21B does not repeat bit for bit on RDNA4 under AMD Windows

2026-12-02, cause found 2026-12-27.

**Kind:** defect, cause known, fix not written. Two identical runs of
ERNIE-4.5-21B-A3B-PT (`Q4_K_M`) differ, so
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`, which compares
two runs bit for bit, fails.

**Cause**, on the RX 9060 XT (RDNA4), AMD Windows driver 26.12.1, at
`2da866610`: a row's last bits depend on its slot in the tile.

- `moe_bucket_scatter` gives a token its place in an expert's run in arrival
  order (`atomicAdd`), so the place changes from run to run.
- In the Q6_K outlier builds (`native_gemm_mmq_q6k_xp_hi`, `_xp32_hi`,
  `_xp128_hi`, `_xp32w_hi`; `quant_q8.experts_hi`) the row at place % 4 == 3
  sums differently from the other three, by at most 1.4e-7 of the largest
  output, with or without an outlier in the row. Every dispatch repeats itself.
- The other expert GEMM builds of the `moe_mmq` cases (Q4_0, Q8_0, Q4_K with and
  without outliers, plain Q6_K) show no such difference. 13 of the model's 27
  `ffn_down_exps` are Q6_K.

**Shown by** three runs in one process, done twice, 36 prompt tokens and 31
forced rows: as shipped, all 67 rows differ in every pair, KL between two runs
2.6e-4 to 5.6e-4 on average and at most 1.5e-2, and the top token never moves.
Bit-equal with buckets filled by rank, with a `precise` accumulator in the Q6_K
outlier builds, with `quant_q8.experts_hi` off, and at one row per chunk.

**Not checked:** the RX 7900 XTX under AMD Windows, where the test failed first
(2026-12-02) and where the cause is likely but not shown to be the same. The
integrated RDNA2 GPU shows no slot difference in the kernels; the model does not
fit there. The test passes under RADV.

**To do**, after v0.11.0, as a slice of its own:

- Start from `windows-9060xt/ernie-repeat-probes` (not to land; never built as
  it stands): two probe tests with the `precise` accumulator, then rank-ordered
  buckets in its place. The kernel probe runs on any card.
- Fix it with the `precise` accumulator or with rank-ordered buckets. Measure
  both: ERNIE's pp512 on the RX 9060 XT. `quant_q8.experts_hi` off is no fix, it
  gives up the accuracy the switch is for.
- Show that the SPIR-V of every other build is unchanged, and that ERNIE's runs
  are bit-equal.
- Add a kernel test that puts the same row in every slot, for every expert GEMM
  build: a row that depends on its place breaks repeatability wherever buckets
  fill in arrival order.
