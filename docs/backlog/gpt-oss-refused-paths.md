# Paths that refuse gpt-oss

2026-12-28, updated 2026-12-30.

`gpt-oss` runs on the CPU, on one Vulkan device with resident or paged experts,
and on multi-GPU Vulkan via expert parallelism
([gpt-oss.md](../models/gpt-oss.md)). Refused, by name:

- **Metal** (`check_unimplemented_gated_fields` / S2c): Metal MXFP4 MoE and
  gated bias fields remain open in
  [`hot-models-real-file-checks`](hot-models-real-file-checks.md).

Real-file `20b`/`120b` checks (S2g) are in
[`hot-models-real-file-checks`](hot-models-real-file-checks.md).
