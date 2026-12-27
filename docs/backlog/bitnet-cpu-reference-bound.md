# BitNet's CPU test misses its bound on AVX-512

2026-12-27.

**Tag:** cpu · bitnet · accuracy test

`cpu_bitnet_prefill_matches_transformers` is red on the Ryzen 9 9950X3D since
the 16-lane AVX-512F dot over F16 weights: at 64 tokens the largest logit
difference is 0.575 against `MAX_DIFFERENCE` of 0.55. With
`INFR_CPU_MAX_TIER=avx2` it passes, with the figures of
[`docs/models/bitnet.md`](../models/bitnet.md).

| Prompt tokens | Cosine, 8 lanes | Cosine, 16 lanes | Largest, 8 lanes | Largest, 16 lanes |
| ------------- | --------------- | ---------------- | ---------------- | ----------------- |
| 6             | 0.99953         | 0.99964          | 0.456            | 0.462             |
| 64            | 0.99829         | 0.99844          | 0.460            | 0.575             |

Both orders are valid sums of the same products. BitNet rounds its activations
to 8 bits, so a last-bit difference can flip a whole step, and the bound was set
on one order's figures.

**Open:** a bound that does not depend on the order: several prompts or files
with one-ulp noise, or a computed one. Only the owner widens this one. The
512-token prompt was not reached in the red run.
