# Two sizes that might follow the last-level cache

2026-12-02.

What is left of the closed LLC-sizing plan's S3 and S5.

- **The decode attention chunk (S3): no evidence it matters.** The one finding
  at depth, on the Intel Xe1, is elsewhere
  ([`decode-attention-replay-anv`](decode-attention-replay-anv.md)). Take it up
  only if a profile at depth shows the chunk moving the rate on a device we
  have, or when that gap is fixed and probed again.
- **`split_k.fixed_grid`'s default (S5).** 256 and 512 beat 128 by about 2% on
  the RX 7900 XTX and tie or win on the Raphael iGPU, so the choice does not
  depend on the cache size. The owner decided on 2026-12-02 not to move it until
  the kernel work of that time was in (`docs/perf/vulkan-long-context.md`,
  "Split-K window and tile defaults"). Then: measure 128, 256 and 512 on more
  than one model and decide. Any move needs the tolerance gate.

Also open, from the same work: how often a flash prefill chunk re-reads the K/V
prefix, and the flash tile, on every card (the flash rewrite they waited for has
landed); and batching routed tokens per expert so an expert's weights are read
once a batch, after the MoE profile. Each gets its own tuning parameter, an A/B
at both ends of depth on Qwen3, gemma-3 and a ternary Bonsai (the decisions
branch on `nh/nkv`, `hd` and the quant), and bit-identical output.
