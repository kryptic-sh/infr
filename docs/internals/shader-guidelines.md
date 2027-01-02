# Shader guidelines

The eight rules below are distilled from infr's fastest Vulkan compute kernels
(`native_mmv_mrow.comp`, `native_gemv_bf16.comp`, `native_gemm_i8cm_kq.comp`,
`qk_norm_rope.comp`, `attn_decode.comp`, `attn_flash_own.comp`, `rmsnorm.comp`
and `quant_q8.comp`). Apply them whenever writing, specializing or auditing a
Vulkan shader under `crates/infr-vulkan/shaders/`.
[Section 9](#9-gaps-found-on-one-backend-to-look-for-on-the-others) lists gaps
found on Metal and Intel; check it for a kernel on any backend.

## 1. Subgroup-first reductions and wave-width portability

- Reduce across lanes with `subgroupAdd` / `subgroupMax` first, then merge
  across subgroups through a tiny `shared` staging array (`part[NSGMAX]`), or
  use a zero-barrier single-warp workgroup when one subgroup covers the work.
  Avoid full-workgroup tree reductions in shared memory.
- Every new Vulkan compute shader that uses subgroup ops or a tunable workgroup
  width must include `params.glsl` (`P_SG`, `P_WARPS`, `P_WG_X`, `P_ROWS`,
  `P_SG_DEFAULT`, and `P_WARPS_DEFAULT` for multi-subgroup workgroups) and
  specialize at pipeline creation via `kernel_params` rather than hardcoding
  `local_size_x = 32` / `64` / `256` or baking `-D` width builds (unless the
  kernel is strictly subgroup-free or fixed by a hardware matrix-tile shape).
  This lets every subgroup-using kernel compile and run natively across subgroup
  widths 4, 8, 16, 32 and 64 without hardcoding wave32 assumptions (`NSGMAX`,
  lane/subgroup indexing and cross-subgroup merges). Classify new stems in
  `crates/infr-vulkan/src/tuning/classes.rs` and add them to `spec_tests.rs`.
- Pin the pipeline's required subgroup width whenever two builds of a shader
  must agree bit for bit (for example decode and multi-row verify twins): an
  unpinned floating-point `subgroupAdd` can compile at different widths and
  round differently.
- Never swap `subgroupAdd` for `subgroupClusteredAdd` casually. Clustered
  operations have driver- and width-specific constraints and can serialize or
  regress on some hardware; only use them behind explicit capability/width
  guards and an alternated measurement.

## 2. Coalesced wide loads and packed weight reads

- Issue coalesced 128-bit or 64-bit loads (`uvec4`, `vec4`, `NW4`, `NW2`) along
  contiguous memory rather than scalar element loads.
- Read quantized block headers as packed words where the format allows it
  (`-DQ4K_PACKED_META` via `wb_k4.glsl`) instead of byte-by-byte unpacking.
- For odd-stride quantized blocks, use funnel-shifted wide loads (`rw4`) to keep
  transactions 128-bit aligned instead of falling back to narrow unaligned
  reads. `native_decode.glsl`'s `rw4` comment is the source of truth for which
  formats call `rw4` (BF16, Q4_0, Q5_0, Q3_K, MXFP4, TQ1_0, TQ2_0) and which
  call `NW4` directly (Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, NVFP4, IQ4_XS, PTQ1_0, and
  IQ2_S's STREAMED path).
- Never read packed 16-bit weights through native `float16_t[]` or
  `bfloat16_t[]` SSBO declarations: on RADV those narrow storage loads measure
  roughly 27% slower than 32-bit/128-bit `uint` / `uvec4` loads unpacked in
  registers (`unpackHalf2x16` or shift/mask).

## 3. Scalar-base BDA (`saddr`) addressing and binding order

- Pass each 64-bit BDA base pointer as a `(lo, hi)` `uint` pair in push
  constants (such as `arena_lo` / `arena_hi`), reconstruct
  `uint64_t w_addr = packUint2x32(uvec2(lo, hi))` once uniformly in `main()`,
  and index via `BufferRef(w_addr + uint64_t(byte_off)).v[0..3]` (or the shared
  `native_weight_addr.glsl` helpers). Keeping the base in scalar registers
  avoids per-lane 64-bit VGPR carry-add pairs in the inner loop.
- Keep descriptor bindings ordered consistently across shaders: read-only inputs
  first, outputs last.
- Bind device memory through storage buffers or device addresses only: a kernel
  may not declare a uniform buffer, image or sampler. The recorder's hazard
  barrier names storage reads and writes alone (`recorder/hazard.rs`), so a read
  through one of those would not be ordered after the write before it; the host
  test `spirv::tests::every_built_shader_reads_memory_as_storage` scans every
  built module and fails on one.

## 4. Dispatch and barrier amortization

- Fuse activation quantization into the producer (`-DQ8` on `rmsnorm.comp`,
  `silu_mul`, and similar producers) to eliminate a standalone quantize
  dispatch, barrier and global-memory round trip.
- Fuse adjacent memory-bound ops: residual adds (`-DUSE_RES`,
  `rmsnorm.comp -DADD`) and Q/K norm + RoPE + KV write (`qk_norm_rope.comp`).
- Cover `m = 1..8` with unified multi-row kernels (`MROW`) so decode and
  short-turn prefill share one fast path instead of dropping to a fallback.
- Amortize launch and reduction overhead with multi-output and multi-block
  workgroups (`-DOUTS4`, `QUANT_Q8_BLOCKS_PER_WG = 8`).
- Wire decode-path kernels for record-once replay (`-DUSE_PARAMS`,
  `-DSELF_CHUNK`, `params.glsl`) so steady-state decode chains avoid
  re-recording command buffers.
- Flatten 1-D grids that can exceed `maxComputeWorkGroupCount[0]` into 2-D
  dispatches (`dispatch_wide`).
- Place every uniform early-return before any `barrier()` or subgroup operation
  so control flow stays uniform across the workgroup and subgroup.

## 5. Occupancy protection and compile-time specialization

- Specialize hot dimensions and modes at compile time so the compiler can unroll
  inner loops and hold accumulators in registers. Examples: `attn_decode.comp`
  specialization dropped register pressure from 120 to 96 VGPRs and LDS from
  4.75 to 2.75 KB for +6–9% bit-identical speed; `attn_flash_own.comp` keeps `O`
  in registers instead of shared memory.
- Guard `shared` arrays with `#ifdef` so builds that do not use them pay zero
  LDS.
- Keep lookup tables compact (4 bytes per entry or smaller packed tables).
- Provide sub-32 KB LDS tile variants and check the chosen build's actual
  shared-memory footprint against the device limit before dispatch so 32 KB-LDS
  devices never fail pipeline creation.
- Expose every new kernel variant, tile geometry, split-K / chunking policy and
  crossover threshold through `crates/infr-vulkan/src/tuning/` (`families/` +
  `table.toml`), keeping safe defaults for untested GPUs.

## 6. Deterministic math

Known issue:
[An older `glslc` rejects `uintBitsToFloat` in a global `const`](../known-issues.md#an-older-glslc-rejects-uintbitstofloat-in-a-global-const),
[`glslang` puts no `NoContraction` on an explicit `fma`](../known-issues.md#glslang-puts-no-nocontraction-on-an-explicit-fma).

- Use the shared deterministic includes (`rope_angle.glsl`, `safe_tanh.glsl`)
  instead of ad-hoc inline formulas. Use `exact_div.glsl` only for bit-exact
  quantizers (and currently RoPE's `ff` divide), not for general norm or
  elementwise divisions — those intentionally use native `/` per
  [`docs/internals/math.md`](math.md).
- Use `roundEven` for quantization rounding to match CPU tie-to-even behavior.
- Existing decode and verify twins mark their accumulators `precise` and use an
  explicit `fma`. That they agree bit for bit is measured, not guaranteed: see
  the next bullet.
- glslang puts no `NoContraction` on an explicit `fma`, under `precise` either.
  Compiling `precise float x = fma(a, b, c);` beside
  `precise float y = a * b + c;` with shaderc v2026.4 (glslang
  11.1.0-1566-ge1b562a8), at `-O` and `-O0`, `spirv-dis` shows
  `OpDecorate … NoContraction` on the `OpFMul` and the `OpFAdd`, and none on the
  `OpExtInst … Fma`. So where the order of a sum must hold, spell its
  multiply-add `a * b + c`.
  [`mla-sg-batch-order`](../backlog/mla-sg-batch-order.md) lists the kernels
  that use `precise` with `fma`. What Mesa does with an `fma`, and how far
  `precise` reaches, are in [`math.md`](math.md).
- Use bit-level `f16_ceil` / `f16_read_ceil` (`quant_q8.comp`) where exact
  half-float rounding is required.
- Keep global `const` initializers to plain literals: never use
  `uintBitsToFloat(...)` in a global `const` (older `glslc` builds in CI reject
  it).
- Never use value-affecting atomics for floating-point accumulation.

## 7. Measured hardware choices

- Prefer `dotPacked4x8EXT` plus an explicit add over `dotPacked4x8AccSatEXT`
  where measured faster or cleaner on target drivers.
- Probe cooperative-matrix memory layouts at runtime (`coopmat_i8_layout.comp`)
  rather than hardcoding vendor assumptions.
- Do not switch a dequant-bound low-bit format onto cooperative-matrix GEMM
  without a native low-bit weight format or a measured net win: dequantization
  into LDS/registers dominates and negates matrix-unit throughput.

## 8. Single-body `#ifdef` discipline and build parity

- Keep variants in one `.comp` file driven by `#ifdef` defines rather than
  copied `.comp` files; move shared helpers into `<topic>.glsl` includes.
- Guard mutually exclusive or required defines with `#error` so misconfigured
  builds fail at compile time.
- Keep shared-memory and workgroup limits in sync with `shared_limits.glsl`.
- Keep push-constant layouts identical across interchangeable builds of a kernel
  family so dispatch code does not silently mismatch byte offsets.
- Update `crates/infr-vulkan/src/precision_table.rs` and
  `crates/infr-vulkan/src/precision_tokens/*.snap` whenever adding or changing a
  kernel build so precision-tag verification stays in sync.
- `crates/infr-vulkan/tests/shader_builtin_lint.rs` validates every compiled
  `.spv` module in `BUILT_STEMS` (`every_compiled_spv_passes_spirv_val` via
  `spirv-val --target-env vulkan1.3` when `spirv-val` is on `PATH` or under
  `$VULKAN_SDK/{Bin,bin}`, skipping via `infr_testkit::note_skip` when absent),
  paired with `spirv_val_rejects_malformed_spirv` as a self-test on an all-zero
  module.

## 9. Gaps found on one backend, to look for on the others

Mostly from digitaloten's pull requests (numbers below), Metal on an M3 Pro and
Vulkan on an Arc A750 (Mesa ANV). Metal detail lives in
[`backends/metal.md`](../backends/metal.md). "Elsewhere" is what the tree showed
on 2026-12-26, or on the date an entry gives.

### Routing and weight reads

- **Weights converted on read** (#56, #57, #58). F16, BF16 and F32 Linears were
  dequantized on the host to a cached f32 buffer. Look for a `dequant` or repack
  in the weight load of a type the kernel could read. Native reads: one-row GEMV
  2x (F16), 1.9x (BF16), F32 cold load 4.4x. Elsewhere: Vulkan and the CPU read
  all three natively.
- **No native kernel for a quant** (#44, #45). IQ2/IQ3 cached f32 at 4 to 8
  times their size and could not run; Q5_K repacked to 8 bits (+10-14% native).
  Native is not always faster: Q3_K and Q2_K measured 8% and 2% slower, yet
  Metal reads them natively by default (`kernels.metal.kquant_native`).
  Elsewhere: Vulkan has a tile and multi-row builds for every grid format since
  `bcb9c51ec`, untimed without cooperative matrices
  ([open](../backlog/codebook-prefill-unmeasured.md)).
- **Small row counts restream the weight** (#59, #60, #63). A multi-row batch in
  a one-row GEMV; time grows with rows. A row tile: BF16 1.9x to 3.9x (2 to 32
  rows), F32 1.8x to 5.6x (2 to 8). Elsewhere: Vulkan has multi-row builds for
  F16, BF16, F32 and every quant.
- **No matrix-unit tile for a float type** (#61, #62). BF16 3x to 5x over the
  row tile; F32 13x to 25x over per-row GEMV at 16 and 32 rows. Elsewhere: on a
  coopmat device Vulkan keeps F32 on the row-tiled GEMV, never reaching its FMA
  tile ([open](../backlog/vulkan-float-prefill-gaps.md)).
- **Crossover too high or too low** (#50, #64, #65, #67, #84). Probe both sides
  of each threshold. 16 rows down to 8 (F32, F16) or 6 (BF16) gained 1.2x to
  1.35x; IQ4_NL at 2 to 4 rows took 8-39% less time on the row tile, Q5_K at
  exactly 4 gained 4.7%. Elsewhere: F16 on the RX 7900 XTX goes the other way at
  9 to 16 rows ([`vulkan-decode.md`](../perf/vulkan-decode.md)) and above 16 is
  [open](../backlog/f16-gemv-structure.md), as are F32, BF16 and other cards.
- **Vocabulary-wide `lm_head` on the small-batch GEMV** (#43). At 2 to 8 verify
  rows it spawned per-output work; the GEMM tile gave +8% (MTP cycle), +3%
  (spec). Elsewhere: Vulkan sends 5 to 8 rows past `mmv_mrow.wide_out_f_max` to
  GEMM, but 2 to 4 rows keep the multi-row GEMV, not A/B'd
  ([open](../backlog/vulkan-float-prefill-gaps.md)).
- **Few query rows re-read a deep KV** (#86, #89). Exactly 4 rows: cooperative
  flash +30% (2, 3 and 5 to 7 rows keep the vector kernel below 128 row-heads),
  then 128 KV positions per tile +12% (one-op latency on CI's `macos-15`).
  Elsewhere: **open on Vulkan.** `attn_mrows.min_rows` is 12 by default, and
  only some rows lower it or send 4 rows to flash
  ([turns](../backlog/short-turns-at-depth.md),
  [flash row](../backlog/rdna4-flash-few-rows-row.md),
  [mrows row](../backlog/rdna4-mrows-min-rows-row.md),
  [AMD Windows](../backlog/amdwin-mrows-row-depth4096.md)). A 128-key flash tile
  was [declined](../perf/vulkan-long-context.md) at BM=64 (shared memory); BM 16
  or 32 was not tried.
- **A guard in the innermost loop** (Metal's f16 flash prefill, 2026-12-27). The
  mask that zeroes a dead key's V ran per 8-key piece of every KV block;
  deciding once per block gave Qwen3-0.6B Q4_K_M (Apple M3 Pro, macOS 26.7.1)
  2.5x at `pp4@d16k` (39 -> 96 t/s) and 1.55x at `pp512@d16k` (449 -> 696 t/s),
  plus `pp4@d4k` 130 -> 256 t/s and `pp512@d32k` 233 -> 374 t/s with the same
  output. Elsewhere: Vulkan's `attn_flash_partial`, `_reg` and `_warp` decide
  once per block already.

### Kernel shape and compiler output

- **Register spills** (#194, #26). Intel's 32-lane kernels get 128 registers per
  thread: see spills and fills in `INTEL_DEBUG=cs`. Holding two keys, not four,
  in `attn_decode` gave 1.06x to 1.35x decode (`attn_decode.short_pipeline`;
  gemma at head 256 loses). Runtime-indexed arrays spill too (Metal DeltaNet ran
  1.7x slower). Elsewhere: `attn_mrows.subgroup` defaults to 32; only integrated
  Xe1 under ANV has the 16 row ([open](../backlog/xe-anv-register-spills.md)).
- **Decode cost in the unpack** (#52, #54, #79). Per-code extracts, loops left
  rolled, scalar header loads: SWAR +6%, `[[unroll]]` +5%. A wide header load
  helped prefill 1-2% but cost decode 1.9% until limited to the GEMM build.
  Elsewhere: Vulkan has these (`mmv_mrow.q4k_packed_meta`, `[[unroll]]`).
- **Inactive rows of an MoE tile computed** (#51). A partial expert tile ran the
  whole 32-row multiply: skipping dead fragments cut 25-37% of the layer. Look
  for a store guarded by `rowEnd` while the math is not. Elsewhere: all Vulkan
  `EXPERT_GRID` `native_gemm_mmq_*` builds now mask dead rows with `live`.
- **Shared values recomputed per consumer** (#71, #72). DeltaNet normalized q/k
  and built the gates once per value head; one pass per token gave 9-36% (21%
  end to end) and 2-7%, from 8 rows. Elsewhere: Vulkan prefill has the prepasses
  (`deltanet_norm`, `deltanet_gates_seq`); decode stays inline on both; the CPU
  renormalizes per value head, negligible beside the state update.
- **Recurrence on too few threads** (#26, #78). One group per head, or per
  channel with a serial row loop. A SIMD group per value column: 1.6x; all rows
  of the convolution in parallel: +7%. Elsewhere: Vulkan has both
  (`deltanet_seq`, `conv1d_silu_par`).
- **Narrow or separate passes** (#68, #69). A wide-row RMSNorm on `float4`:
  23-43% less dispatch time; gate folded into the norm: 1.1x to 1.5x. Elsewhere:
  Vulkan has both (`rmsnorm` wide at one row, from `rmsnorm.wide_min_dim`;
  Metal's takes up to 4 rows; `rmsnorm_gate`). Vulkan's 1024-thread wide norm
  lost to 256 on Apple; [not A/B'd](../backlog/intel-igpu-performance.md) on
  integrated GPUs.

### Host, memory and accuracy

- **Decode goes back to the host** (#49). Sampling or embed gather outside the
  replay tape, or a single-threaded vocabulary argmax: +28% greedy, 2.75x
  sampled. Elsewhere: Vulkan has a chained replay with device samplers
  (`adapter/replay.rs`, `argmax`, `sample_topk`).
- **Quantized KV expanded to f16 every token** (#27). Decode re-dequantizes the
  whole prefix; Metal's native Q4_0 read was about 3x faster. Elsewhere:
  Vulkan's `kv.inline_decode` is off by default, tied on the RX 7900 XTX and
  unmeasured elsewhere.
- **Reserve priced for scratch never allocated** (#189). A score tile a card
  cannot use put the whole activation reserve at 2160 MiB (700 after) and cut
  prefill chunks from 1024 to 256 rows. Compare the reserve with the logged
  peak. Elsewhere: fixed on Vulkan with `nc_fa` on and f16 KV; CPU and Metal
  allocate no tile either but keep the price
  ([open](../backlog/memory-fit-estimates-left.md)).
- **Int8 prefill defaults can lose speed and accuracy** (issue #191, #194). On
  the A750 the default missed the deep int8 logit bound; three `gemm.*` settings
  passed it. Gate each card before trusting a default. Elsewhere: integrated Xe1
  has rows, discrete Xe1 has `intel-xe1-discrete-no-dp4a-kq`,
  `intel-xe1-discrete-gemm-mmq-wide` and `intel-xe1-discrete-gemm-mmq-lo` (the
  Arc A750 was measured;
  [other discrete cards are untimed](../backlog/xe1-discrete-rows-untimed.md)).
- **Width the driver picks** (#184). An array of one slot per subgroup sized for
  16 lanes overflows at 8. Size by the smallest width or pin it. Elsewhere:
  fixed in the Vulkan `reg` GEMV; every FP reduction is pinned, and
  `unpinned_fp_subgroup_add_kernels_are_explicitly_listed` refuses a new
  unpinned one.
- **Silent fallback** (#27, #28, #82). On Metal a kernel missing from the
  library, or a route mapped to another format's kernel, gave slow or wrong
  output with no error (35 against 104 t/s; zeros and NaN). Assert the
  dispatched name. Elsewhere: Metal has a tripwire; Vulkan's SPIR-V is compiled
  in.
- **Activations rounded to f16 on the matrix unit** (#66). Metal's F16 tile went
  past its bound and now stages f32. Elsewhere: the same rounding is why
  `gemm.float_coopmat` is off on RDNA3 RADV, and still applies where it is on; a
  two-term split is declined there
  ([`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md)).
- **A fast path that computes something else** (#38, #187, #188). Metal: a
  replay tape keyed by buffer addresses replayed zeros. Vulkan: an in-place
  output with only a shared-memory `barrier()` (no wrong output seen), and an
  add claimed by two folds (garbage). A new tape, fusion or in-place build needs
  these checks.
- **A benchmark measuring another shape** (#85). Metal's `ppN` ran N-1 rows on a
  reset KV. Elsewhere: the CPU and Vulkan benches already feed `depth + 1`
  (`seam/model`).
