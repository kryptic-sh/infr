# 51 — CPU kernel speed and format coverage (Bonsai, AVX-512/VNNI, aarch64 NEON)

**Status:** in progress (2026-12-25) — x86_64 S1–S5 done; aarch64 S6–S8 remain

## Goal

Close the remaining CPU throughput and SIMD format-coverage gaps across x86_64
and aarch64: bring Bonsai `Q2_0` and the other ternary/1-bit formats up to
parity with llama.cpp on x86_64 (starting from 0.36× decode / 0.16× at `d16384`
on Ryzen 9 9950X3D), complete AVX-512 VNNI / FP16 / BF16 and op-fusion gaps on
x86_64, and build out aarch64 prefill GEMM and NEON format coverage.

Every slice maintains CPU bit-identity where the summation order is unchanged,
or explicitly moves onto the tolerance gate when a new SIMD accumulation order
or precision changes float rounding, and records before/after benchmarks in
`docs/perf/cpu.md`.

## Gap matrix and dependencies

| Area                       | Open gap                                                                             | Ordering / gate                                           | Slice |
| -------------------------- | ------------------------------------------------------------------------------------ | --------------------------------------------------------- | ----- |
| Bonsai `Q2_0` unpack       | `q2_0_expand_codes` allocates 2 `Vec`s per weight row per call (0.36× decode)        | Done (`1705b41a9`); bit-identical                         | S1    |
| `avxvnni` + Bonsai formats | No 256-bit `avxvnni` tier; `TQ2_0`/`TQ1_0`/`PTQ1_0`/`Q1_0`/`PQ1_0` have no SIMD tier | Done (`7092ebc89`); bit-identical                         | S2    |
| `IQ4_XS` AVX-512 VNNI      | `kernels/iq4xs.rs` stops at AVX-512BW                                                | Done (`133fdf18f`); bit-identical                         | S3    |
| AVX-512-FP16 & BF16 dots   | `f16`/`bf16` weights widen to `f32` today                                            | Done (`34f67f38a`); tolerance-gated, `vdpbf16ps` removed  | S4    |
| Wider CPU op fusion        | Only `GatedActFused` and `RmsNormAdd` fused; norm-into-linear / residual chains open | Done (`38ad3d184`); bit-identical; benched at `34f67f38a` | S5    |
| aarch64 prefill + `Q4_K`   | Prefill gain only 1.9× vs 8.5× decode; `Q4_K` 2-/8-row tiles run row-by-row          | Profile aarch64 prefill first                             | S6    |
| aarch64 NEON format wave   | Only `Q4_K`, `Q6_K`, `Q8_0` have `dotprod` kernels; quiet-Mac checks owed            | Follows S6; quiet Mac needed for host checks              | S7    |
| aarch64 `i8mm` tier        | `vmmlaq_s32` still unstable in Rust `stdarch`                                        | Blocked on Rust toolchain stabilization                   | S8    |

## Ordered slices

### S1 — Bonsai `Q2_0` zero-alloc register unpack (done `1705b41a9`)

Eliminate the per-row heap allocations in `q2_0_expand_codes` so every decoded
token no longer allocates two `Vec`s per weight row, closing the 0.36× decode
gap on Ternary-Bonsai-1.7B `Q2_0` toward ≥1.0× of the Bonsai llama.cpp fork.

- **Targets:**
  - `crates/infr-cpu/src/kernels/ternary.rs` (unpack 2-bit codes in registers
    using shift, mask, and `pshufb` with zero allocations)
  - `crates/infr-cpu/src/kernels/tier_tests.rs` and
    `crates/infr-cpu/src/kernels/batch_tier_tests.rs`
- **Verification:**
  - Bit-identical output against the scalar reference across all SIMD tiers.
  - Benchmark Ternary-Bonsai-1.7B `Q2_0` on Ryzen 9 9950X3D against the Bonsai
    llama.cpp fork (`pp512`, `tg128`, `d16384`, and `d32768`); target ≥1.0×
    decode (up from 0.36×) and update `docs/perf/cpu.md`.
- **Tracks:** [`bonsai-cpu-speed`](../backlog/bonsai-cpu-speed.md).

### S2 — 256-bit `avxvnni` tier & remaining Bonsai formats (done `7092ebc89`)

Add a 256-bit `avxvnni` (`vpdpbusd`) dispatch tier for Intel 12th–14th gen CPUs
without AVX-512, bring the remaining five Bonsai formats onto AVX2 and AVX-VNNI,
and evaluate cross-block vector accumulators.

- **Targets:**
  - `crates/infr-cpu/src/simd.rs` (add 256-bit `avxvnni` capability tier)
  - `crates/infr-cpu/src/kernels/ternary.rs` (AVX2 and AVX-VNNI register-unpack
    kernels for `TQ2_0`, `TQ1_0`, `PTQ1_0`, `Q1_0`, and `PQ1_0`, plus optional
    cross-block vector accumulators)
  - `crates/infr-cpu/src/kernels/tier_tests.rs`
- **Verification:**
  - Per-format tier parity tests pass against scalar reference.
  - Cross-block vector accumulators change float summation order and must pass
    tolerance rows (not bit-identity) before enabling.
  - Benchmark all five formats against the Bonsai llama.cpp fork and record in
    `docs/perf/cpu.md`.
- **Tracks:** [`bonsai-cpu-speed`](../backlog/bonsai-cpu-speed.md).

### S3 — `IQ4_XS` AVX-512 VNNI tier (done `133fdf18f`)

Extend `IQ4_XS` past AVX-512BW with an AVX-512 VNNI dot-product tier.

- **Targets:**
  - `crates/infr-cpu/src/kernels/iq4xs.rs`
  - `crates/infr-cpu/src/kernels/tier_tests.rs`
- **Verification:**
  - Tier parity tests pass against scalar and AVX-512BW paths.
  - Prefill and decode A/B on Ryzen 9 9950X3D recorded in `docs/perf/cpu.md`.

### S4 — Native AVX-512-FP16 & BF16 dots (done `34f67f38a`)

Add 16-wide AVX-512F (`vcvtph2ps` / `vpmovzxwd` + `vfmadd231ps`) dot-product
kernels for `f16` and `bf16` weights, over f32 activations, gated off in
`CpuBackend::reference()` so the reference oracle stays bit-exact with scalar. A
native AVX-512-BF16 `vdpbf16ps` dot was built too and removed
([`perf/cpu.md`](../perf/cpu.md)).

- **Targets:**
  - `crates/infr-cpu/src/kernels/dots.rs` and `crates/infr-cpu/src/simd.rs`
  - `crates/infr-cpu/src/kernels/tier_tests.rs` and
    `crates/infr-cpu/src/kernels/kernel_tests/dots.rs`
- **Verification:**
  - Because 16-wide AVX-512F accumulation changes the summation order, verified
    against analytical f32 tolerance bounds across all tail lengths while
    keeping `reference` mode bit-identical to scalar.
  - Prefill and decode ABBA benchmarks on Ryzen 9 9950X3D (`34f67f38a`) recorded
    in `docs/perf/cpu.md` (`ERNIE-4.5-0.3B-PT F16` pp512 866.5 → 1,190.7 t/s,
    +37.4%). The BF16 accuracy and Ryzen 5 7600 speed are in the same page.

### S5 — Wider CPU op fusion (done `38ad3d184`)

Fuse norm-into-linear and residual chains beyond `GatedActFused` and
`RmsNormAdd` so intermediate activations stay in cache instead of round-tripping
through DRAM.

- **Targets:**
  - `crates/infr-cpu/src/exec` and `crates/infr-llama` CPU lowering/fusion pass
- **Verification:**
  - Strictly bit-identical output against unfused execution (preserving the
    exact order of operations and values).
  - Decode and prefill ABBA benchmarks across dense (`Qwen3-0.6B Q4_K_M` pp512
    1,962.4 → 2,223.0 t/s, +13.3%; tg128 117.4 → 123.7 t/s, +5.4%) and MoE
    (`ERNIE-4.5-21B-A3B-PT Q4_K_M` pp512 537.8 → 576.1 t/s, +7.1%) recorded in
    `docs/perf/cpu.md` at `34f67f38a`.

### S6 — aarch64 packed/tiled prefill GEMM & `Q4_K` multi-row tiles

Close the aarch64 prefill gap (currently 1.9× over scalar vs 8.5× in decode) and
replace the row-by-row `Q4_K` 2-row and 8-row tile fallbacks with real multi-row
NEON tiles.

- **Targets:**
  - `crates/infr-cpu/src/kernels/neon.rs`, `crates/infr-cpu/src/kernels/q4k.rs`,
    and `crates/infr-cpu/src/kernels/rows.rs`
- **Verification:**
  - Profile aarch64 prefill first to confirm time is spent in GEMM before
    committing to a packing layout.
  - Bit-identical (or tolerance-gated where summation order changes) parity on
    aarch64 CI and Apple Silicon.
  - Prefill and decode A/B recorded in `docs/perf/cpu.md`.
- **Tracks:** [`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md).

### S7 — aarch64 NEON format coverage wave & quiet-Mac checks

Expand aarch64 NEON coverage beyond `Q4_K`, `Q6_K`, and `Q8_0` in priority
order, and settle the two pending quiet-Mac CPU measurements.

- **Targets (in implementation order):**
  1. `Q5_K` (`crates/infr-cpu/src/kernels/q5k.rs`)
  2. `block32` batch family: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, narrow `Q8_0`,
     `IQ4_NL`, `MXFP4`, `NVFP4` (`crates/infr-cpu/src/kernels/block32.rs`,
     `crates/infr-cpu/src/kernels/block32/`,
     `crates/infr-cpu/src/kernels/fp4.rs`)
  3. `Q3_K`, `Q2_K`, `IQ4_XS` (`q3k.rs`, `q2k.rs`, `iq4xs.rs`)
  4. Grid (`iquant.rs`) and ternary / Bonsai formats (`ternary.rs`, including
     `Q2_0` NEON arm and optional repacked layout if decode is not
     memory-bandwidth bound)
  5. `f32`, `f16`, and `bf16` dots (`dots.rs`)
- **Quiet-Mac checks:**
  - Measure `b0dbceea`'s scale hoist before and after in a single process to
    resolve the `Q8_0` batch ratio shift (1.68 → 1.27 across noisy CI runs).
  - Run `measure_math_against_std` (`crates/infr-core/tests/math_bench.rs`) on
    macOS against Apple's `libm`.
- **Verification:**
  - Tier parity tests pass for every added NEON kernel; aarch64 before/after
    numbers recorded in `docs/perf/cpu.md`.
- **Tracks:** [`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md),
  [`bonsai-cpu-speed`](../backlog/bonsai-cpu-speed.md).

### S8 — aarch64 `i8mm` tier (`vmmlaq_s32`, toolchain-blocked)

Add an aarch64 `i8mm` (`vmmlaq_s32`) dispatch tier once Rust stabilizes the
`stdarch` intrinsic (still unstable in Rust 1.100).

- **Targets:**
  - `crates/infr-cpu/src/simd.rs` and `crates/infr-cpu/src/kernels/neon.rs`
- **Verification:**
  - Blocked on stable Rust `stdarch` `i8mm` intrinsics. Once unblocked, verify
    tier parity and benchmark prefill/decode on `i8mm`-capable ARM64 hardware.
- **Tracks:** [`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md).
