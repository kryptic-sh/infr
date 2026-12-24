# Which of the Bonsai fork's optional extras to build

2026-12-15.

**Waiting on the owner**, three separate answers. What the fork does is in
`docs/models/bonsai.md`.

1. **MTP draft head** (`nextn.draft_head`, and the `dspark` / `dflash`
   drafters). infr refuses the MTP head of a folded model (`load_mtp_head`), and
   its own MTP is parked (`docs/models/mtp.md`). Options: (a) decline until MTP
   is unparked; (b) wire the folded head into the parked path, which nobody can
   run meanwhile; (c) port the fork's drafters, size not scoped. Trade-off:
   llama.cpp reports MTP at about 1.5 to 2 times generation speed, against work
   on a parked feature while accuracy and performance come first. Recommendation
   (not an answer): (a).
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
3. **Reasoning-effort fallback** (`--reasoning-effort-allow/-fallback`; Bonsai
   2's template raises on `high`). `infr serve` reads no `reasoning_effort`
   field, so nothing fails today. Options: (a) decline until the field is
   supported; (b) then map a refused effort to an allowed one, which silently
   changes the request; (c) then answer 400 naming the allowed efforts, which
   breaks clients that always send `high`. Recommendation (not an answer): (a)
   now, and (c) over (b) when the field lands.
