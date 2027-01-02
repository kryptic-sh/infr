# Open Vulkan routing questions only other vendors' hardware can answer

2026-12-08.

**Tag:** vulkan · perf · **Blocked on:** an Intel Arc Alchemist card (the Arc
items) and an NVIDIA GPU with cooperative matrix (the NVIDIA item)

What is left of the 2026-07-31 multi-vendor review
(`docs/perf/vulkan-long-context.md`, "Multi-vendor Vulkan routing and prefill
gaps"). None of these has been measured. The review's other Arc questions are
settled: attention takes the 8x8x16 tile on a discrete Xe1 (`attn_flash.cm8`),
and its non-coopmat GEMM arms were tuned on an A750 and an A770 (the
`intel-xe1-discrete-*` rows).

- **`gemm.cm8` on Arc, quantized weights.** Default `false` (`gemm.cm8` in
  `crates/infr-vulkan/src/tuning/families/gemm.rs`), because llama.cpp documents
  a cooperative-matrix regression on Intel pre-Xe2. The `nc_mmq` vs `_cm8`
  `native_gemm_warp` prefill gap was never measured in infr, and the regression
  may be stale on current Mesa. (Its float builds were: slower than the default
  on an A750; `gemm.float_cm8` covers those weights.) Measure
  `INFR_TUNE=gemm.cm8=true infr bench <gguf> -p 512 -n 0 -r 3` alternated with
  the default, plus the GPU-gated parity tests; a win becomes a `table.toml`
  row. The Xe1 iGPU is not the right part.
- **NVIDIA flash tile.** 48 KB of shared memory makes `flash_bm` and
  `flash_reg_br` pick the half-size tiles. Profile pp512 with `INFR_PROF_OPS=1`:
  under about 20% of prefill in attention the tile is not the lever; over about
  40% a register-heavy redesign is worth scoping.
