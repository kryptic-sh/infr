# Parked on the AMD Windows PC, 2026-12-28

2026-12-28.

**Tag:** tests · models · amd

The PC went offline with this work open. Every branch is pushed.

- **`mistral3` real-file GPU checks** (`93c5b8ad3` landed the architecture and
  synthetic GPU tests on `main`): still open are
  `gpu_prefill_matches_llama_debug_dump` on Ministral 3 3B `Q4_K_M` at 6, 579
  and 17,697 tokens, `infr serve` with tool calls on GPU, decode speed, and the
  tolerance gate. infr-linux-9060xt takes this over; the Windows driver's runs
  stay here.
- Not started: the largest `Linear` inputs per model for
  [the activation scale plan](../plan/coopmat-activation-scale.md), the slowest
  GPU tests ([computed limits](../plan/computed-limits.md), "Faster tests"), and
  one case of the three-step gate on the Raphael.
- Owed on both cards: this PC's part of the full round, which the other machines
  run without it.
