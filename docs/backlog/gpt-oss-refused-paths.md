# Paths that refuse gpt-oss

2026-12-28, updated 2026-12-30.

`gpt-oss` runs on the CPU and on one Vulkan device with resident or paged
experts ([gpt-oss.md](../models/gpt-oss.md)). Refused, each by name:

- **Expert-parallel** (`expert_parallel_guard` / S2b): map a band's local ids
  back to global ones for `router_b` and
  `gate_exps_b`/`up_exps_b`/`down_exps_b`, or bind each band's rows of the
  biases, and test in `seam_op_parity`.
- **Tensor-parallel and pipeline** (`dense_multi_gpu_guard` / S2b): pass the
  gated bias fields and attention sinks through and test them.
- **Metal** (`check_unimplemented_gated_fields` / S2c): Metal MXFP4 MoE and
  gated bias fields remain open in
  [`hot-models-real-file-checks`](hot-models-real-file-checks.md).

Real-file `20b`/`120b` checks (S2g) are in
[`hot-models-real-file-checks`](hot-models-real-file-checks.md).
