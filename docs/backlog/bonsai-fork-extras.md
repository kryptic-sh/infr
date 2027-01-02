# Should infr build the Bonsai fork's K-cache mean-centering?

2026-12-15.

Waiting on the owner. What the fork does is in `docs/models/bonsai.md`.

**K-cache mean-centering** (`--kv-mean-center FNAME`, `q4_0` K only). It reads a
per-model bias file from a separate calibration tool, and refuses a file whose
recorded rotation (`kv_mean_center.k_rot`) differs from the run's. Options: (a)
an opt-in setting on CPU, Vulkan and Metal with a tolerance row showing what it
buys, plus the calibration tool and file format; (b) decline, with the reason;
(c) take it up with the KV rotation item
([`kv-hadamard-rotation`](kv-hadamard-rotation.md)), since in the common case
the bias is defined in the rotated basis. Trade-off: a possible accuracy gain,
not measured in infr, against one more KV path on three backends. Recommendation
(not an answer): (c).
