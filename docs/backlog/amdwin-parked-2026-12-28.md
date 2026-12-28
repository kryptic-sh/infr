# Parked on the AMD Windows PC, 2026-12-28

2026-12-28.

**Tag:** tests · models · amd

The PC went offline with this work open. Every branch is pushed.

- **`windows-9060xt/reduction-orders-on-request`**: `measure_reduction_orders`
  gated behind `INFR_MEASURE`, as the other measurements are. In work: a `wip`
  commit no check has run on. Left: the inventory of what only that test checks
  or dispatches, clippy and tests, a review, the new GPU tests on both cards.
- **`windows-9060xt/mistral3`** (`71c011da2`): two commits, the architecture and
  its GPU tests, both reviewed without findings. Nothing has run on a GPU yet.
  Left: `gpu_synthetic_mistral3_*` on both cards;
  `gpu_prefill_matches_llama_debug_dump` on Ministral 3 3B `Q4_K_M` at 6, 579
  and 17,697 tokens; `infr serve` with tool calls on a card; decode speed;
  rebase onto `main` and the light gate, which has not run on either commit.
  infr-linux-9060xt takes this over; the Windows driver's runs stay here.
- **`windows-9060xt/serve-reply-split`** (`b138aaaf2`): the split of the
  server's `reply.rs`, a move. Left: one ambiguous doc link (`prepare`, a
  function and a module), the doc check, a review, a rebase.
- Not started: the largest `Linear` inputs per model for
  [the activation scale plan](../plan/coopmat-activation-scale.md), the slowest
  GPU tests ([computed limits](../plan/computed-limits.md), "Faster tests"), and
  one case of the three-step gate on the Raphael.
- Owed on both cards: this PC's part of the full round, which the other machines
  run without it.
