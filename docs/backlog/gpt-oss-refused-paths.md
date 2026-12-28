# Paths that refuse gpt-oss

2026-12-28.

`gpt-oss` runs on the CPU and on one Vulkan device with resident experts
([gpt-oss.md](../models/gpt-oss.md)). Refused, each by name:

- **Paged and streamed experts** (`GatedFields::for_backend`): the paged routes
  need the bias builds, and the paged bucket path each packed row's expert id.
  This keeps gpt-oss-120b off a single 24 GB card.
- **Expert-parallel** (`expert_parallel_guard`): a band's local ids must map to
  global ones for the biases, or each band bind its rows of them.
- **Tensor-parallel and pipeline** (`dense_multi_gpu_guard`): pass the fields
  and the sinks through and test them.
- **Metal** (`check_unimplemented_gated_fields`): plan 58's S2c.

S2c, S2e (harmony), S2f (fast attention with sinks) and S2g (tolerance row,
speed) are in [plan 58](../plan/58-frontier-and-emerging-models.md).
