# Some rope paths accept a negative or non-finite factor

2026-12-26.

**Tag:** correctness · **Blocked on:** nothing

The `deepseek4` arm of `ArchCtx::rope_scaling`, `Yarn::declared` (the qwen
archs) and `gemma3_linear_factor` (`config/gemma.rs`) turn a zero
`rope.scaling.factor` (or `rope.scale_linear`) into 1 and check nothing else, so
a negative, NaN, infinite or tiny factor reaches the angle divisors (on gemma3,
the global layers' angles) and, on the qwen archs, the YaRN magnitude. The MLA
arm refuses such a factor by key name, unless the type is `none`.

It would take the same check in all three places, where the type uses the
factor, and a test for each. Found by reading; no file with such a value has
been loaded on these paths.
