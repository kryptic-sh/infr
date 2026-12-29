# CPU SIMD completeness and next-generation ISA tiers

**Status:** in progress (2026-12-30): Slices 1–2 done; Slices 3–4 not started.
Continues CPU kernel work after the closed CPU kernel speed and format coverage
plan ([`docs/perf/cpu.md`](../perf/cpu.md)), preserving bit-identity across all
`CAPPED` tiers and host `SimdTierGuard` tests.

## Slice 1 — `x86_64` `iquant.rs` SIMD (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) — done

- Implemented AVX2, AVX-VNNI (`avxvnni`), and AVX-512-VNNI twins of
  `iquant_dot_groups` and `iquant_dot_groups_delta` in
  `crates/infr-cpu/src/kernels/iquant.rs` (matching the NEON helpers in
  `crates/infr-cpu/src/kernels/neon/iquant.rs`).
- Replaced per-row `Vec` allocations with reusable thread-local expand scratch.
- **Verified by:** bit-identical `kernel_tests` / `tier_tests` outputs against
  the scalar oracle across all 7 formats and every active `SimdTierGuard` tier,
  plus direct AVX2 / AVX-VNNI / AVX-512-VNNI kernel parity tests.

## Slice 2 — `x86_64` 256-bit `avxvnni` (`vpdpbusd`) rollout — done

- Extended `simd::avxvnni` (`_mm256_dpbusd_avx_epi32`) across `q4k`, `q5k`,
  `q6k`, `q3k`, `q2k`, `q8_0`, `rows.rs` (`Q4kRows`, `Q6kRows`, `Q8_0Rows`,
  `Q5_0Rows`), `block32/*` (`q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`), `fp4`
  (`IQ4_NL`, `MXFP4`, `NVFP4`), `iq4xs`, and `q2_0` / `pq2_0` (`ternary.rs`).
- **Verified by:** bit-identical `tier_tests`, `batch_tier_tests`
  (`Host::AvxVnni` pairings), and direct `avxvnni` unit tests
  (`kernel_tests/avxvnni.rs`) against scalar across single-row, batched, and
  adversarial `i8::MIN`/`i8::MAX` inputs.

## Slice 3 — Stack-buffered block decode for codebook, FP4, and `Q2_0` routed experts

- `dequant_dot_rows` (`crates/infr-cpu/src/dequant_row.rs`) currently provides a
  block decode only for the affine formats; the IQ and TQ formats, `MXFP4`,
  `NVFP4`, and `Q2_0` still fall back to `bytes_to_f32` for every row of every
  routed expert on a one-token step (the path that made affine decode 3.4× to
  3.5× slower before those formats left it,
  [`docs/perf/cpu.md`](../perf/cpu.md)).
- Implement block-at-a-time decode into a stack buffer inside `dequant_dot_rows`
  across those formats, bit-for-bit identical to `bytes_to_f32`.
- **Verified by:** `dequant_dot_rows` bit-identity tests against `bytes_to_f32`
  plus routed-expert decode measurements recorded in `docs/perf/cpu.md`.

## Slice 4 — Next-gen CPU ISA tiers (gated on toolchain / hardware)

- **`aarch64` `i8mm` (`vmmlaq_s32`):** blocked until Rust `stdarch` stabilizes
  `i8mm` intrinsics; verify tier parity and benchmark on `i8mm`-capable ARM64
  hardware once unblocked (tracked with the quiet-Mac host checks in
  [`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md)).
- **`aarch64` `bf16` (`vbfdotq_f32` / `bfmmla`):** gated on Rust `stdarch`
  stabilization and `bf16`-capable ARM64 hardware validation.
- **`aarch64` `SVE` / `SVE2`:** gated on Rust `stdarch` SVE stabilization and
  SVE hardware validation.
- **`x86_64` `AMX`:** tracked as future / blocked on Rust `stdarch` AMX
  stabilization and target hardware.
