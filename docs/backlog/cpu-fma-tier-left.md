# What the FMA tier left

2026-11-18.

Figures: `docs/internals/math.md`, "The f32 dots on baseline builds".

- **Reference-mode `Linear` is missing from the per-op profile:** it leaves the
  op loop before the timer. Record the time first.
- **A baseline build trails a native one** (about 90% on Qwen3-1.7B prefill),
  mostly in the int8 `Linear` kernels' surrounding code. Not investigated.
- **Native reference mode is about 8% slower than baseline**, in the row decode
  of `bytes_to_f32`. Costs test time only; cause not traced.
- **`seam/sc.rs`** (Diffusion-Gemma's host self-conditioning) is not on the
  tier; `kernels::Dots` would have to be public.
- **`dequant_dot_rows` decodes at baseline** inside its FMA copy. It serves
  expert banks without an int8 kernel.
- **Short dots pay a call** that cannot inline into the interpreter; moving a
  whole op's loop into the FMA copy would remove it.
- **AVX2 without FMA or F16C** is checked by reading only.
- **No F16-weight model** was benched on the production CPU.
