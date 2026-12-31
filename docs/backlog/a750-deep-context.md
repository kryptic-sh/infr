# The Arc A750 deep in a long context

2026-12-28.

Needs a discrete Xe1 card; the only one we get figures from is a contributor's.

- **Qwen3-8B prefill is behind llama.cpp.** At `4b6542248`, with both tools
  cold, Qwen3-8B `Q4_K_M` `pp512` runs at 0.771 of llama.cpp at depth 16384
  (0.663 at depth 0). Qwen3-0.6B, Qwen3-1.7B and gemma-3-1b-it `Q4_K_M` are
  ahead at 16384 and 32768. The `Q4_0`, `IQ4_XS` and `Q8_0` files of Qwen3-0.6B
  were last measured behind at depth, a warm infr against a cold llama.cpp,
  before `attn_flash.cm8` was on by default for this card, and not since. No
  profile of the 8B was taken there. Figures:
  [the card's page](../perf/devices/arc-a750-anv.md).
- **gemma-3-1b misses its deep row at one position.** The 8,192-token deep
  tolerance test fails at position 8275 in the one-code Int8 configuration's
  decode, with the discrete rows and, further off, with the defaults before
  them. gemma-3-1b is documented as unstable in
  [`int8-activations.md`](../internals/int8-activations.md); whether this is the
  same effect was not checked.
