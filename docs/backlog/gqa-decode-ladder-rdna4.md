# The RX 9060 XT's decode ladder on other RDNA4 cards, and a `1` step

2026-12-07.

The row `radv-rx9060xt-decode-gqa-ladder` sets `attn_split.decode_gqa_heads` to
`2@0;4@4` on that one card. Its only clear win is Qwen3-8B tg64 at d32768, +2.7%
over `2` (`docs/perf/devices/rx9060xt-radv.md`).

- **Other RDNA4 cards.** The steps are in units of `device.llc_bytes`, so the
  ladder may carry to the 9070 class under RADV; that is a guess. Before
  widening the match, A/B `2` against `2@0;4@4` on such a card: tg128 at d0 and
  tg64 at d4096, d16384 and d32768, Qwen3-1.7B and 8B, `-r 3`, arms alternated.
- **A `1` step below `2`** is unmeasured. `1` beat `2` on Qwen3-8B by 4.1% at
  d16384 and 1.2% at d4096 and lost 20.5% at d32768, in two rounds of one run
  (`docs/perf/vulkan-decode.md`). A ladder such as `1@x;2@y;4@4` could take
  that; its thresholds are not known.
- **Not run:** a deep tolerance run with the ladder. The evidence at depth is
  `attn_decode_builds_match_their_emulation`, which holds the `_g4` build at
  Qwen3-8B's d32768 shape to the CPU reference and passed on this card under
  RADV on 2026-12-27 ([`findings.md`](../testing/gpu-tolerance/findings.md),
  "What holds the `attn_decode` builds").
