# Open Vulkan routing questions only other vendors' hardware can answer

2026-12-08.

**Tag:** vulkan · perf · **Blocked on:** an Intel Arc Alchemist card (the Arc
items) and an NVIDIA GPU with cooperative matrix (the NVIDIA item)

What is left of the 2026-07-31 multi-vendor review
(`docs/perf/vulkan-long-context.md`, "Multi-vendor Vulkan routing and prefill
gaps"). Each was read off the tree on 2026-12-08 and none has been measured.

- **`gemm.cm8` on Arc.** Default `false` (`gemm.cm8` in
  `crates/infr-vulkan/src/tuning/families/gemm.rs`), because llama.cpp documents
  a cooperative-matrix regression on Intel pre-Xe2. The `nc_mmq` vs `_cm8`
  `native_gemm_warp` prefill gap was never measured in infr, and the regression
  may be stale on current Mesa. Measure
  `INFR_TUNE=gemm.cm8=true infr bench <gguf> -p 512 -n 0 -r 3` alternated with
  the default, plus the GPU-gated parity tests; a win becomes a `table.toml`
  row. The Xe1 iGPU is not the right part.
- **A bm=64 `attn_nc_fa` build.** `attn_nc_fa_spv` (`kernels/attn.rs`) has bm=32
  and bm=16 builds only. Worth building only if `gemm.cm8` stays opt-in on Arc
  and attention is a measured share of its prefill.
- **`nc_mmq` and `nc_fma` on Arc.** Whether both non-coopmat GEMM arms are tuned
  for Alchemist was never measured (no Arc card here).
- **Note, not a question: decode int8 dtype set.** The review's question of
  unifying it across Intel and NVIDIA is moot: `mmv_mw.decode_int8@<dtype>` is a
  per-format tuning parameter now.
- **NVIDIA flash tile.** 48 KB of shared memory makes `flash_bm` and
  `flash_reg_br` pick the half-size tiles. Profile pp512 with `INFR_PROF_OPS=1`:
  under about 20% of prefill in attention the tile is not the lever; over about
  40% a register-heavy redesign is worth scoping.
