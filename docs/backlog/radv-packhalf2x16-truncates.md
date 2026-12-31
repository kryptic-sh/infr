# RADV's `packHalf2x16` truncates instead of rounding to nearest even

2026-12-31.

**Tag:** accuracy · vulkan

RADV lowers GLSL `packHalf2x16` to its round-toward-zero pack instruction, not
to round-to-nearest-even. Measured while writing `embed_transpose.comp` on the
RX 7900 XTX (RADV 26.3.3): the test
`embed_transpose_writes_the_transposed_f16_table` in
`crates/infr-vulkan/src/recorder/recorder_tests/embed.rs` fed the kernel a
320-entry f32 table of exact f16 midpoints and midpoints-plus-one, and the first
version of the kernel (which packed with `packHalf2x16`) differed from
`half::f16::from_f32` on 136 entries — every value below the next f16 step was
truncated down too, not only the ties, so it is not a tie-break difference. The
kernel now stores `float16_t(x)` (`OpFConvert`) and matches the host bit for bit
on the same table.

Open:

- **`cast_half.comp` (`-DF16`) is the only other f32→f16 pack site in the shader
  tree** (`grep` over `crates/infr-vulkan/shaders/`): `cast_f32_to_f16`, the
  half-precision all-reduce publish (tensor-parallel), so its f16 words are
  truncated rather than rounded. Its dispatch declares `Rounds::F16`
  (`Recorder::cast_f32_to_f16`), which is a round-to-nearest-even claim the
  driver does not keep, and no precision-token count flags it (the token scan
  counts `packHalf2x16` as a rounding call). Whether the truncation matters is
  unmeasured, and a TP-vs-single-GPU comparison on two devices is itself unrun
  ([tensor-parallel-two-gpus](tensor-parallel-two-gpus.md)).
- **What to do:** switch `cast_half.comp`'s `-DF16` pair pack to `float16_t(x)`
  (a `pack_f16_rne` helper shared with `embed_transpose.comp` would do), and
  update the precision-token snapshot for `cast_f32_to_f16`. The other shaders
  that mention `packHalf2x16` only _unpack_ with `unpackHalf2x16`.

Recorded in
[diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md#s1--session-start-on-the-gpu-sc_embt-and-the-canvas-embedding)
(S1) and
[diffusion-gemma.md](../models/diffusion-gemma.md#session-start-on-the-device-vulkan).
