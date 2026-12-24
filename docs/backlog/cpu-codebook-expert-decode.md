# Codebook and fp4 experts decode a whole row per dot on the CPU

2026-11-14.

`dequant_dot_rows` has a block decode only for the affine formats. The IQ and TQ
formats, MXFP4, NVFP4 and Q2_0 still go through `bytes_to_f32` for every row of
every routed expert on a one-token step. That path made affine decode 3.4 to 3.5
times slower before those formats left it (`docs/perf/cpu.md`). Not measured on
such a model. The fix is the same shape: decode one block at a time into a stack
buffer, bit for bit like `bytes_to_f32`.
