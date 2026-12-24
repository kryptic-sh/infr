# Speed up the CPU path for every Bonsai format

2026-12-06.

Owner request.

Ternary-Bonsai-1.7B `Q2_0` on a Ryzen 9 9950X3D runs at about 0.64x of llama.cpp
in prefill and 0.36x in decode, falling to 0.16x at d16384 (`docs/perf/cpu.md`,
"Ternary-Bonsai-1.7B Q2_0 against llama.cpp"; prefill at depth and the 32k cells
are not measured). Queued after [`bonsai-fork-parity`](bonsai-fork-parity.md).

Read in `infr-cpu/src/kernels/ternary.rs`:

- `q2_0_expand_codes` allocates two `Vec`s and writes each 2-bit code out as a
  byte, for every weight row on every call, so each decoded token pays for it.
  Each 32-element group then ends in a horizontal add and a scalar multiply-add.
- `TQ2_0`, `TQ1_0`, `PTQ1_0`, `Q1_0` and `PQ1_0` expand each row the same way
  and have no SIMD tier of their own. None has been measured against the fork.
- `Q2_0` has no NEON arm; aarch64 runs the scalar code.

In order:

1. Unpack `Q2_0` in registers (shift, mask, `pshufb`), with no allocation.
2. A 256-bit `avxvnni` (`vpdpbusd`) tier in `simd.rs`, for Intel 12th to 14th
   generation CPUs without AVX-512.
3. AVX2 and AVX-VNNI kernels for the other five formats.
4. Vector accumulators kept across blocks. This changes the float summation
   order, so it is held to the tolerance rows, not to bit identity.
5. A NEON arm; and a repacked layout if a measurement says decode is not bound
   by memory bandwidth.
