# Vulkan shader guidelines

The eight rules below are distilled from infr's fastest Vulkan compute kernels
(`native_mmv_mrow.comp`, `native_gemv_bf16.comp`, `native_gemm_i8cm_kq.comp`,
`qk_norm_rope.comp`, `attn_decode.comp`, `attn_flash_own.comp`, `rmsnorm.comp`
and `quant_q8.comp`). Apply them whenever writing, specializing or auditing a
Vulkan shader under `crates/infr-vulkan/shaders/`.

## 1. Subgroup-first reductions and wave-width portability

- Reduce across lanes with `subgroupAdd` / `subgroupMax` first, then merge
  across subgroups through a tiny `shared` staging array (`part[NSGMAX]`), or
  use a zero-barrier single-warp workgroup when one subgroup covers the work.
  Avoid full-workgroup tree reductions in shared memory.
- Include `wave64.glsl` so every subgroup-using kernel compiles and runs cleanly
  across subgroup widths 8, 16, 32 and 64 without hardcoding wave32 assumptions
  (`NSGMAX`, lane/subgroup indexing and cross-subgroup merges).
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
- For odd-stride quantized blocks (`Q6_K`, `Q3_K`, `Q8_0`, `Q4_0`), use
  funnel-shifted wide loads (`rw4`) to keep transactions 128-bit aligned instead
  of falling back to narrow unaligned reads.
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

- Use the shared deterministic includes (`rope_angle.glsl`, `safe_tanh.glsl`)
  instead of ad-hoc inline formulas. Use `exact_div.glsl` only for bit-exact
  quantizers (and currently RoPE's `ff` divide), not for general norm or
  elementwise divisions — those intentionally use native `/` per
  [`docs/internals/math.md`](math.md).
- Use `roundEven` for quantization rounding to match CPU tie-to-even behavior.
- Mark accumulators `precise` and use explicit `fma` where decode and verify
  twins must agree bit for bit, so the driver cannot contract multiply-adds
  differently between builds.
- Use bit-level `f16_round` / `f16_ceil` where exact half-float rounding is
  required.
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
