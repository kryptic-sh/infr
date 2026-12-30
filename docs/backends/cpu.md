# infr-cpu — CPU reference and production backend

`crates/infr-cpu` implements the `Backend` seam (`infr_core::Backend`) on the
host CPU. It serves two roles:

1. **Portable execution** across `x86_64`, `aarch64`, and scalar targets with no
   GPU required, including tiered weight paging when a model exceeds host RAM.
2. **The correctness oracle** (`kernels.cpu.reference = true`) against which
   [`infr-vulkan`](vulkan.md) and [`infr-metal`](metal.md) are held by the
   tolerance gate ([`testing/gpu-tolerance.md`](../testing/gpu-tolerance.md)).

For per-feature ISA status see
[`hardware-features.md`](../hardware-features.md); for cross-backend kernel
coverage see [`perf/kernels.md`](../perf/kernels.md); for measurements and
optimization history see [`perf/cpu.md`](../perf/cpu.md).

## Memory residency and arena paging

- **Zero-copy weight streaming (`lib.rs`, `buffer.rs`):** Bulk projection and
  expert weights (`Op::Linear`, `Op::MoeFfn`) stream one row at a time straight
  from the GGUF `mmap` (`CpuStore::Mapped(TensorBytes)`), keeping resident
  memory near the on-disk weight size with no host repack or f32 materialization
  of the full model. Only small tensors (norms, biases) dequantize lazily into a
  small `WeightCache`, and `RoPE` frequency tables cache by `(theta, rope_dim)`.
- **In-place KV/state access & buffer recycling:** `infr_core::exec::provisions`
  skips loading/storing full `max_ctx` KV/state tensors so `WriteKv` and
  `Attention` touch only active sequence positions. Intermediate f32 op outputs
  reuse allocations through `Recycler` (`recycle.rs`) to avoid repeated OS page
  faults across layers.
- **Static walk only:** `CpuBackend` walks the compiled `Graph` statically and
  refuses `Graph::replay_only` graphs (`exec.rs`).
- **Bounded DRAM arena paging (`paged.rs`,
  [`internals/disk-streaming.md`](../internals/disk-streaming.md)):** When a
  model exceeds RAM, `PagedWeights` reads weights from disk through
  `infr_core::hostpager::HostPager` into a bounded arena. Rather than sizing one
  pool to the largest tensor, `plan_pools` creates one uniform-slot pool per
  distinct tensor byte size (matching repeated transformer layer shapes with
  zero padding) and splits MoE expert banks into per-expert blocks
  (`Reads::Experts`) so `Op::MoeFfn` pins only routed experts. Weights below
  `MIN_PAGED_BYTES` (1 MiB) and unseated classes remain on the zero-copy `mmap`
  path.

## SIMD tiers, `CAPPED`, and the bit-identity contract

Runtime dispatch (`crates/infr-core/src/simd.rs`) selects the widest cumulative
`SimdTier` supported by the host CPU, clamped by the process-wide ceiling
`kernels.cpu.max_tier` (`INFR_CPU_MAX_TIER`):

| Architecture | Tiers (narrowest to widest)                                                                                                               |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `x86_64`     | `Scalar` (SSE2 baseline) < `Avx2` (AVX2 + FMA + F16C; also detects `avxvnni` 256-bit `vpdpbusd`) < `Avx512` (F+DQ+VL+BW) < `Avx512Vnni`   |
| `aarch64`    | `Scalar` (ARMv8.0-A NEON 8-lane float dots) < `Dotprod` (Armv8.2-A `sdot` / `vdotq_s32`; compile-time constant on `aarch64-apple-darwin`) |
| Other        | `Scalar`                                                                                                                                  |

**Cross-platform bit-identity** ([`internals/math.md`](../internals/math.md)):

- **Deterministic transcendentals:** `exp`, `ln`, `ln_1p`, `tanh`, `sin_cos`,
  `powf`, and vectorizable slice loops live in `infr_core::math` (correctly
  rounded binary32 CORE-MATH algorithms with canonical `math::NAN` =
  `0x7fc00000`), replacing platform `libm` calls (enforced by
  `no_platform_libm.rs`) so Linux, Windows, and macOS produce identical bits.
- **SIMD-to-scalar parity:** Every quantized integer dot across `Scalar`, `Avx2`
  / `avxvnni`, `Avx512`, `Avx512Vnni`, and `Dotprod` computes the exact same
  bits as its scalar kernel (`kernels/tier_tests.rs`).
- **Float dots (`kernels::Dots`):** `dot`, `dot_n`, `dot_mn`, `dot_f16`,
  `dot_bf16`, `axpy`, `mul_add_into`, and `dequant_dot_rows` execute 8-lane
  `mul_add` chains in a fixed order; on baseline `x86_64` builds without
  compile-time FMA, `fma_twin!` provides an explicit `avx2,fma,f16c` copy
  resolved once per graph (`Dots::resolve_with`). The sole intentional fast-path
  exception is 16-wide `AVX-512F` `dot_f16` / `dot_bf16` outside reference mode;
  `kernels.cpu.reference = true` pins 8-lane order everywhere and decodes
  weights to f32 instead of quantizing activations.
- **Two-compilation `CAPPED` interpreter (`crates/infr-cpu/src/simd.rs`):**
  Checking `simd::allows` on every inner dispatch slowed `target-cpu=native`
  prefills, so `CpuBackend::execute` selects `execute_with::<false>` when
  uncapped (folding CPU feature checks to compile-time constants on native or
  Apple builds) and `execute_with::<true>` when `kernels.cpu.max_tier` is active
  (checking the atomic `STATE` ceiling per dispatch across all worker threads).
- **Bit-identical op fusion (`CpuPlan`, `exec/fusion.rs`, `kernels.cpu.fuse`):**
  Planned at `CpuBackend::compile` without altering the unfused IR graph seen by
  probes and hashes: absorbs residual `Op::Add` (`add_ordered` preserves NaN
  operand order), fuses `RmsNorm`/`GatedAct` directly into `Q8`/`Q8x32` emission
  (`quant_only` skips unused f32 writes), caches quantized activation rows
  across sibling consumers (`q8_cache`), and fuses MLA/indexer KV writes, `Rope`
  gain, and `TopkMask`.

## Activation quantization (`Q8` / `Q8x32`) and outlier split

In production mode (`kernels.cpu.reference = false`), `infr-cpu` has native int8
activation-dot kernels for every quantized weight format
([`perf/kernels.md`](../perf/kernels.md)) without expanding weights to f32:

- **`Q8` (`quant::quantize_q8`):** 256-element super-blocks with precomputed
  32-element `bsums` and 16-element `bsums16`, used for K-quants, IQ, TQ, and
  256-aligned `Q8_0` weights.
- **`Q8x32` (`quant::quantize_q8_32`):** 32-element blocks, used for
  native-32-block formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `MXFP4`,
  and unaligned `Q8_0`) as well as 64/128-block formats (`Q2_0`, `PQ2_0`,
  `PTQ1_0`, `Q1_0`, `PQ1_0`, `NVFP4`).
- **Outlier split (`HI_KEEP = 2`, `HI_RATIO = 16.0`, `HI_LEVELS = 3`):** Both
  `Q8` and `Q8x32` peel up to two outliers per block that exceed `16×` the next
  largest magnitude into sparse `HiPart` entries (`Q8::hi` / `Q8x32::hi`), so
  the remaining elements keep their own dense scale instead of rounding to 0 or
  ±1 on massive-activation rows (sequence position 0 in attention/FFN
  projections, and FFN-down inputs across sequences). `kernels/hi.rs` (`HiBatch`
  / `HiBatch32`) evaluates only the nonzero outlier indices using the scalar
  kernel's exact epilogue, bit-identical to `vec_dot_hi_reference`
  ([`internals/cpu-activations.md`](../internals/cpu-activations.md)).

## Thread pool (`SpinPool`) and prefill cache blocking

- **`SpinPool` (`pool.rs`, `kernels.cpu.spinpool`, `max_spins = 32768`):**
  Maintains `N - 1` persistent worker threads across a graph walk using a
  128-byte cache-line-padded generation counter (`seq`) and dynamic `fetch_add`
  task cursor (`cursor`), eliminating rayon's per-op fork-join wake overhead.
  Idle workers park after `max_spins` iterations; `CpuBackend::release_pool`
  tears the pool down between requests because keeping one warm across requests
  measured ~10% slower
  ([`perf/cpu.md`](../perf/cpu.md#a-spin-pool-kept-across-requests)).
  `kernels.cpu.core_spread` keeps workers on one logical processor per physical
  core where `infr_plat::cpu::spread_placement` supports it (Windows).
  `SpinPool` and `workers_write_disjoint` are verified weekly under Miri in
  [`.github/workflows/cron.yml`](../testing/ci-matrix.md).
- **Prefill cache blocking (`prefill.rs`):** Sizes task weight units, L2 token
  blocks (`1 / L2_PARTS` = 1/4 of a compute thread's L2 share from
  `infr_plat::cache`), and last-level cache token spans (`1 / LLC_PARTS` = 1/2
  of the smallest LLC instance) automatically (overridable via
  `kernels.cpu.prefill_rows`, `prefill_tokens`, `prefill_span_tokens`, and
  `packed_tile` in `{4, 6, 8}`). Packed AVX-512 VNNI GEMMs block at all three
  levels; decode-once per-row kernels (`Q6_K`, `Q5_0`, and `Q8_0`/`Q4_K` below
  AVX-512) fix 8 rows/task with automatic token blocks and spans; re-decoding
  batch kernels keep an unblocked 8-row schedule unless overridden.

## Bottlenecks, config knobs, and tests

- **Regimes:** Decode (`m == 1`) is DRAM-bandwidth-bound (shifting to KV-cache
  attention bandwidth at deep context), whereas prefill (`m > 1`) is compute-
  and L1/L2-reuse-bound. See [`perf/cpu.md`](../perf/cpu.md) for measurements
  and `target-cpu=native` guidance.
- **Configuration (`[kernels.cpu]`):** `reference`, `max_tier`
  (`INFR_CPU_MAX_TIER`), `fuse` (`INFR_CPU_FUSE`), `spinpool`
  (`INFR_CPU_SPINPOOL`), `max_spins` (`INFR_CPU_MAX_SPINS`), `core_spread`,
  `repack_mib` (`INFR_CPU_REPACK_MIB`), `packed_tile`, `prefill_rows` /
  `prefill_tokens` / `prefill_span_tokens` (`INFR_CPU_PREFILL_*`),
  `moe_blocking`, `moe_largest_first`.
- **Verification:** `kernels/tier_tests.rs` (SIMD tiers bit-identical to
  scalar), `tests/op_hashes.rs` (every `Op` across tiers and thread counts
  `1, 2, 3, 7, 33`, and host threads), `row_identity` (prefill chunk height
  invariance), `cpu_act_quant` (per-position KL vs. reference),
  `crates/infr-core/tests/no_platform_libm.rs` (no platform libm in production),
  and `cpu-goldens` in CI across Linux, Windows, and macOS (`aarch64`).
