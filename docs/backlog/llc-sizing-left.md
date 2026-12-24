# Two sizes that might follow the last-level cache

2026-12-02.

What is left of plan 26's S3 and S5.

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
