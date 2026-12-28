# Rope factors, rope bases and norm epsilons load unchecked

2026-12-26.

**Tag:** correctness · **Blocked on:** nothing

Values that are not finite positive numbers load, as no shared check exists:

- **Scaling factor** (`rope.scaling.factor`, else `rope.scale_linear`): the
  `deepseek4` arm of `ArchCtx::rope_scaling`, `Yarn::declared` (the qwen archs
  and gpt-oss) and `gemma3_linear_factor` (`config/gemma.rs`) turn a zero into 1
  and check nothing else, so a negative, NaN, infinite or tiny factor reaches
  the angle divisors (on gemma3, the global layers' angles) and, on the
  `Yarn::declared` archs, the YaRN magnitude. The MLA arm refuses such a factor
  by key name, unless the type is `none`.
- **Rope base** (`rope.freq_base`, `rope.freq_base_swa`) and **norm epsilon**
  (`rms_eps`), on every arch.

Synthetic gpt-oss files with a rope base of 0, an infinite factor and a NaN
epsilon loaded and generated `[0, 0, 0]`. A factor of -4, a NaN factor and a NaN
base were refused there, but only incidentally.

It would take one check, by key name, in each place (where the scaling type uses
the factor), and a test for each.
