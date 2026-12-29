# Paths that refuse gpt-oss

2026-12-28.

`gpt-oss` runs on the CPU and on one Vulkan device with resident or paged
experts ([gpt-oss.md](../models/gpt-oss.md)). Refused, each by name:

- **Expert-parallel** (`expert_parallel_guard`): a band's local ids must map to
  global ones for the biases, or each band bind its rows of them.
- **Tensor-parallel and pipeline** (`dense_multi_gpu_guard`): pass the fields
  and the sinks through and test them.
- **Metal** (`check_unimplemented_gated_fields`):
  [frontier-and-emerging-models](../plan/frontier-and-emerging-models.md)'s S2c.

S2c, S2f (fast attention with sinks) and S2g (tolerance row, speed) are in
[frontier-and-emerging-models](../plan/frontier-and-emerging-models.md).
