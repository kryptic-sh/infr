# CPU instruction sets not used yet, and three untimed kernels

2026-12-30, updated 2027-01-02.

**Blocked** until Rust's `stdarch` has the intrinsics on stable and a machine
with the instructions is at hand:

- `aarch64` `bf16` (`vbfdotq_f32`, `bfmmla`), `SVE` and `SVE2`;
- `x86_64` `AMX`.

Each would be a `SimdTier` of its own (`crates/infr-core/src/simd.rs`), checked
against scalar by `tier_tests`, and timed before it is on by default. `i8mm` is
in [`aarch64-cpu-kernels`](aarch64-cpu-kernels.md).

**Not timed**, on a quiet machine and for [`perf/cpu.md`](../perf/cpu.md):
decode of a routed-expert model in a codebook format (the stack-buffered
`dequant_dot_rows`), the seven grid formats, and 256-bit `avxvnni` on the K- and
legacy quants.
