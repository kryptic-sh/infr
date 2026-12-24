# CPU tuning per CPU and per data type

2026-12-01.

Owner's direction, 2026-12-01: rows per CPU model and per data type. Needs a
design.

`kernels.cpu.packed_tile`, `moe_blocking`, `moe_largest_first` and the
decode-once choices in `crates/infr-cpu/src/exec/linear.rs` are single global
values. Cases that need more (`docs/perf/cpu.md`, "Packed GEMM token tiles,
measured" and "MoE expert GEMMs: blocking and task order, measured"):

- The token tile: six beats eight for Q6_K on the Ryzen 5 7600 and loses on the
  9950X3D.
- The MoE blocking, which may pay at AVX2 only.

Settled: a row keys on the CPU model alone, holds per-format values, cites a
measurement and can be overridden like `INFR_TUNE`. `INFR_CPU_MAX_TIER` is a
test knob, not an axis.

To design: how to read the CPU model on x86-64, Apple silicon and other ARM;
what a model without a row gets; whether to share the Vulkan table's code.
