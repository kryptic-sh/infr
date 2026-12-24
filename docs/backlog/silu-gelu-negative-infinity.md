# SiLU and GELU return NaN at negative infinity

2026-11-17.

Waiting on the owner.

`silu(-inf)` and `gelu_tanh(-inf)` are NaN in `infr_core::math`; the limits are
0 and -0 (`docs/internals/math.md`, "Special values and NaN"). An activation of
`-inf` already means a broken forward.

- **Keep NaN:** nothing to do, and the broken forward stays visible.
- **Return the limits:** changes every SiLU/GELU site (`act_slice`, the gated
  norms, the short convolution, Metal's `act_fn`, Diffusion-Gemma's
  self-conditioning), the tables in math.md and `helper_special_values`.

The GPU shaders compute their own and were not checked.

Recommendation (not an answer): keep NaN, since the only gain is hiding an
already broken forward.
