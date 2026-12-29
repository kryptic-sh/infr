# The EXL3 CPU path keeps a dense F16 copy of every weight

2026-12-08.

[model-formats](../plan/model-formats.md) S7c dequantizes each EXL3 linear once
at load (`seam/exl3.rs`, `wload`), so the dense F16 weight, `16 / K` times the
packed trellis, sits in RAM (measured: peak RSS was 2,153,216 KiB (about 2.05
GiB), about 3.7 times the 594,777,400-byte `model.safetensors`, against 471,608
KiB, about 1.2 times the 396,705,472-byte file, for the same model as a Q4_K_M
GGUF (unsloth). One run each, on an i7-1355U laptop under Linux, a release
build, peak RSS from the kernel's maxrss for the child, command
`infr run <model> "The capital of France is" --dev cpu --ctx 512 --max-new 4 --temp 0 --no-think`.).
The packed bytes stay mapped. Finishing it: a CPU trellis dot that keeps the
weight packed, over activations rotated with `Op::Hadamard` (`x · diag(suh)`,
the left Hadamard, the product with `W_hat`, the right Hadamard, `· diag(svh)`),
held to the dense path's logits (the synthetic twin test, then the S7a dump).
Not started; the native dot would need its own bound, since it sums in a
different order. The tolerance harness's reference is not this path: in
reference mode the CPU takes the unrounded f32 `W`
([model-formats](../plan/model-formats.md) S7d-1). Coverage gap: the S7a model
has no padded width, so the padding slice is checked only by the synthetic twin
test, whose twin is built with the same formula as the slice; no real padded
EXL3 model was run. Also open: the padded weight's price in
`weights::tensor_resident_bytes` counts the stored (padded) shape.
