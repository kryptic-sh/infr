# What `infr compare` and `infr bench` leave open

2026-12-28.

- **`infr bench --pg 0,G -d D`** times the whole prefill of the depth on models
  whose cache cannot be cut back (recurrent ones, DeepSeek-V4).
- **Restoring a copy of the depth covers Vulkan only.** Metal's bench and
  DiffusionGemma's fill the context again before every rep.
- **The speculative-decode (MTP) arms average every rep**, the first one too,
  where the other cells leave the warm-up out.

`--standard` starting infr once per cell is S2 of
[benchmark-standard](../plan/benchmark-standard.md).
