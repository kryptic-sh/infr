# The multi-GPU modes have not been timed since their 2026-12-30 rework

2027-01-02.

Needs two GPUs. The rework made ranks run at the same time, put an all-reduce in
one submission per rank, turned decode replay and GPU sampling back on, fused
QKV and gate+up under tensor parallel and added the `f16`/`bf16` wire types
([`backends/vulkan.md`](../backends/vulkan.md)). Unit tests cover each; no
throughput was measured.

- `pp512`, `pp2048` and `tg128` of a dense and a MoE model that fit one card:
  one GPU, `multi.pipeline`, `multi.tensor_parallel`, `multi.expert_parallel`.
- The same with `multi.allreduce_dtype` at `f16` and `bf16`, and the tolerance
  gate under each, before the `f32` default may change.

[`tensor-parallel-two-gpus`](tensor-parallel-two-gpus.md) has the parity run and
[`bounded-all-reduce-wait`](bounded-all-reduce-wait.md) the cost of the host
wait.
