# The Arc A750 deep in a long context

2026-12-28.

Needs a discrete Xe1 card; the only one we get figures from is a contributor's.

- **Prefill is behind llama.cpp.** Qwen3-0.6B `Q4_K_M` at 64c810e43 (Mesa ANV
  26.3.3, figures from pull request #205): `pp512` at depth 16384 runs at 812.3
  t/s against llama.cpp's 922.9 (0.88), at depth 32768 at 377.1 against 493.4
  (0.76). No profile was taken there.
- **gemma-3-1b misses its deep row at one position.** The 8,192-token deep
  tolerance test fails at position 8275 in the one-code Int8 configuration's
  decode, with the discrete rows and, further off, with the defaults before
  them. gemma-3-1b is documented as unstable in
  [`int8-activations.md`](../internals/int8-activations.md); whether this is the
  same effect was not checked.
