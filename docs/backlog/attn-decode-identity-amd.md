# The `attn_decode` tests' retirement waits for runs off Windows

2026-12-24, cut down on 2026-12-27.

**Tag:** vulkan · accuracy

`attn_decode_builds_match_their_emulation`
(`kernel_precision/attention/decode.rs`) covers what the bit-for-bit tests of
`tests/attn_decode_parity.rs` compare
([`gpu-tolerance.md`](../testing/gpu-tolerance.md), "What holds the
`attn_decode` builds"). Those tests are still on `main`.

On the RX 9060 XT under AMD's Windows driver 26.12.1,
`attn_decode_is_bit_identical_to_attn_partial` and
`attn_decode_gqa_heads_are_bit_identical` are expected to fail, each at hd128
gqa8 kv2048 c512 with 2,216 of 4,096 outputs differing; another shape or count
is a new finding. `attn_decode_short_pipeline_is_bit_identical` compares builds
whose scores differ there, so it is expected to fail too (not seen).

**Open:**

1. Run the new test, and `a_planted_wrong_ring_row_exceeds_the_bound`, under
   RADV, on the Xe1, on the MX550 and on any other card than the RX 9060 XT and
   the Raphael.
2. Then land the parked branch `windows-9060xt/attn-decode-retire`: one commit,
   reviewed, which removes the three tests and corrects the comments and docs
   that promise equal bits. Before it lands, put the runs' figures into
   `gpu-tolerance.md` and take out the texts that call them owed: plan 60's
   intro, this item with its lines in [`README.md`](README.md) and
   [`work-queue.md`](work-queue.md),
   [`gqa-decode-ladder-rdna4`](gqa-decode-ladder-rdna4.md),
   [`per-kernel-attention-cases`](per-kernel-attention-cases.md), the "Not run"
   of `gpu-tolerance.md`, and the RX 7900 XTX row's note in `tuning/table.toml`
   if that card ran it. Take out too the paragraph in `gpu-tolerance.md` that
   says the three tests still ask for bit identity, go once the new test has
   run, and fail on the RX 9060 XT under 26.12.1: the rebase leaves it behind
   without a conflict.
