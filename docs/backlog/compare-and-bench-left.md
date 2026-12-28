# What `infr compare` and `infr bench` leave open

2026-12-28.

- **`infr compare` does not react to SIGTERM.** It and the `llama-bench` it
  started run on, outside the perf lock that a wrapper's timeout has released.
  It should stop its child and exit.
- **`--standard` starts infr once per cell.** A 0.6B model takes about 11
  minutes at the default depths, much of it loading and filling the same
  context. One start per depth could run every cell of that depth.
- **`infr bench --pg 0,G -d D`** times the whole prefill of the depth on models
  whose cache cannot be cut back (recurrent ones, DeepSeek-V4).
- **Restoring a copy of the depth covers Vulkan only.** Metal's bench and
  DiffusionGemma's fill the context again before every rep.
- **The speculative-decode (MTP) arms average every rep**, the first one too,
  where the other cells leave the warm-up out.
