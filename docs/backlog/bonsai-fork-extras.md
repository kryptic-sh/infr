# Which of the Bonsai fork's optional extras to build

2026-12-15.

**Waiting on the owner**, two separate answers. What the fork does is in
`docs/models/bonsai.md`.

1. **MTP draft head** (`nextn.draft_head`, and the `dspark` / `dflash`
   drafters). infr refuses the MTP head of a folded `prism.hadamard` model
   (`load_mtp_head`); `dflash` is now wired in `SpecChat`
   (`docs/models/mtp.md`), while `nextn.draft_head` / `dspark` remain unbuilt.
   Options: (a) decline folded-head MTP; (b) wire the folded head into
   `mtp::load_mtp_head`; (c) port the fork's `dspark` drafter, size not scoped.
   Trade-off: llama.cpp reports MTP at about 1.5 to 2 times generation speed,
   against work on a single model family while accuracy and performance come
   first. Recommendation (not an answer): (a).
2. **K-cache mean-centering** (`--kv-mean-center FNAME`, `q4_0` K only). It
   reads a per-model bias file from a separate calibration tool, and refuses a
   file whose recorded rotation (`kv_mean_center.k_rot`) differs from the run's.
   Options: (a) an opt-in setting on CPU, Vulkan and Metal with a tolerance row
   showing what it buys, plus the calibration tool and file format; (b) decline,
   with the reason; (c) take it up with the KV rotation item
   ([`kv-hadamard-rotation`](kv-hadamard-rotation.md)), since in the common case
   the bias is defined in the rotated basis. Trade-off: a possible accuracy
   gain, not measured in infr, against one more KV path on three backends.
   Recommendation (not an answer): (c).
