# What `infr compare` and `infr bench` leave open

2026-12-28.

- **`infr bench --pg 0,G -d D`** times the whole prefill of the depth on models
  whose cache cannot be cut back (recurrent ones, DeepSeek-V4).
- **Restoring a copy of the depth covers Vulkan only.** Metal's bench and
  DiffusionGemma's fill the context again before every rep.
- **The speculative-decode (MTP) arms average every rep**, the first one too,
  where the other cells leave the warm-up out.
- **A DiffusionGemma run with sizes and `-n` above one canvas (256) times
  one-time work.** The second block's pipelines are built inside the first rep's
  decode, and each later rep rebuilds the first block's denoise plan on the
  clock. The chat-prompt lines warm and prepare off the clock
  ([`diffusion-gemma.md`](../models/diffusion-gemma.md#benchmarking)); runs with
  `-p`, `-n` or `-d` do neither.
- **The masked text-diffusion models (`dream`, `llada`, `llada-moe`) have no
  arm.** `infr bench` sends only DiffusionGemma to a diffusion arm; these three
  reach the normal prefill and decode, which refuses them ("text diffusion
  models do not use autoregressive decode"). They need one that times a denoise
  step and a whole reply, as DiffusionGemma's does.
- **Speculative decoding is timed only for a built-in MTP head** (`--mtp`, dense
  `qwen35`). A draft model (`--draft`), the drafters (`eagle3`, `dflash`,
  `gemma4-assistant`) and `--spec-ngram` have no arm, so whether one pays off is
  not measured. It depends on the text, so the arm needs `--workload text`.
- **Embedding models** have [an item of their own](bench-embedding-models.md).

`--standard` starting infr once per cell is S2 of
[benchmark-standard](../plan/benchmark-standard.md).
