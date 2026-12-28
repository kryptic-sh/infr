# Vulkan float prefill: F32 route, crossovers and the wide `lm_head`

2026-12-26.

Three gaps Metal closed on an M3 Pro (pull requests 43, 62, 64, 65, 67) that
were not settled on Vulkan. Found by reading; nothing was timed.

- **F32 weights on a cooperative-matrix device** take the row-tiled f32 GEMV at
  every row count (`float_linear`, `adapter/linear_route/float.rs`).
  `native_gemm_fma_f32`, with its wide tile above 64 rows (`NcGemm::FmaWide`),
  exists, but `gemm_route_caps` keeps F32 out of the switch that hands a coopmat
  device to the non-coopmat tier, so it is never reached. On RDNA3 under RADV
  and on RDNA4 under both drivers F16 and BF16 already take that tier
  (`gemm.float_coopmat = false` by row). First step: route F32 to it and time
  it, 8 to 512 rows, on gemma-4 E2B's per-layer projections. A new tile only if
  that shows room.
- **Float crossovers.** F16 at 9 to 16 rows is settled on the RX 7900 XTX
  (`docs/perf/vulkan-decode.md`, "The `m=9..16` band": the multi-row GEMV beats
  the FMA tile there) and above 16 rows is owed by
  [`f16-gemv-structure`](f16-gemv-structure.md). F32 and BF16, and F16 on other
  cards, have no sweep.
- **A vocabulary-wide quantized `lm_head` at 2 to 4 rows** (speculative verify)
  takes the multi-row GEMV: `mmv_mrow.max_out_f` keeps it off int8, but the
  narrow band ignores the output ceiling, so the dequant GEMV runs. Metal gained
  8% by sending it to GEMM. ERNIE-0.3B's tied Q6_K head takes it, in F32, on a
  3-row prefill tail (the Xe1 and the MX550).

What it would take: the RX 7900 XTX and RX 9060 XT.
