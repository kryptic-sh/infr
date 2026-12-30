# `infr bench` ignores `[multi]` multi-GPU settings

2026-12-30.

`cmd_run` (`crates/infr-cli/src/cmd/run.rs`) honors `MultiCfg`
(`multi.pipeline`, `multi.tensor_parallel`, `multi.expert_parallel`), whereas
`cmd_bench` (`crates/infr-cli/src/cmd/bench.rs`) delegates straight to
`SeamModel::bench_vulkan` (`crates/infr-llama/src/seam/model/vulkan.rs`), which
opens a single `VulkanBackend::new_with` and ignores `[multi]`.

- **Evidence (#219, commit `b34efab`):** multi-GPU throughput on 2× Arc A770 had
  to be measured via `infr run`, with no `infr bench` pp/tg/pg sweep for
  `pipeline`, `tensor_parallel`, or `expert_parallel`.
- **To do:** route `cmd_bench` / `SeamModel::bench_vulkan` through
  `PipelineBackend`, `TensorParallelBackend`, or `ExpertParallelBackend` (or a
  shared `Backend` bench path) when `MultiCfg` configures a split, label the
  multi-GPU mode in `BenchDevice` / `BenchPlacement`, and test config routing
  and refusals (for unsupported `[multi]` + CPU/Metal/diffusion combinations).
