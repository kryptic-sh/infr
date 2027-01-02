# A float weight past the u32 addressing cap can wrap or panic in the fallback GEMVs

2026-12-26.

Found while testing that `gemm.float_cm8` declines such a weight. Both cases are
there with every tuning parameter at its default. A dense weight is past the cap
when its elements or bytes reach 2^32 (`bda_weight_breaches`,
`kernels.vulkan.bda_chunk_elems` and `bda_chunk_bytes`).

- **F16 reads wrong weights without an error.** Where no native GEMV and no
  tiled GEMM takes the Linear (`float_linear`: for example more than 16 rows and
  an `out_f` that is no multiple of 64), it runs `Recorder::linear_at`, or
  `linear_f16_noext_at` without `shaderFloat16`. Neither chunks, and both
  shaders (`native_gemv_f16_anyk.comp`, `native_gemv_f16_anyk_noext.comp`)
  compute the element index `o * in_f + i` as a 32-bit `uint`, which wraps at
  2^32 elements. Read in the code, not run: such a tensor is 8 GiB.
- **BF16 panics.** With more than one row, `Recorder::dispatch_gemv_chunked`
  asserts that `in_f` and `out_f` are multiples of 64. A 65-row Linear with a
  128x70 BF16 weight reached the assert in a GPU test with `bda_chunk_elems`
  lowered to the weight's size (Arc A750, Mesa ANV 26.3.3).

No model we know has such a tensor. Not checked: the F32 GEMVs.

What it would take: check the breach in `float_linear`'s GEMV arms and in the
route that leads to `dispatch_gemv_chunked`, and return an error that names the
shape, as the tiled GEMMs do. Running the weight instead needs `linear_at` to
split its output rows as `bda_out_f_chunks` does, and a copy of the activations
or the output where a row's offset misses the device's binding alignment. A test
can lower the cap for the error; the wrap itself needs the real size.
