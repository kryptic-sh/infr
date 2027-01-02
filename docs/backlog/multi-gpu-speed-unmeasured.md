# The multi-GPU modes have only a reporter's timings on two Arc cards

2027-01-02.

Needs two GPUs. The rework made ranks run at the same time, put an all-reduce in
one submission per rank, turned decode replay and GPU sampling back on, fused
QKV and gate+up under tensor parallel and added the `f16`/`bf16` wire types
([`backends/vulkan.md`](../backends/vulkan.md)). Unit tests cover each. The
reporter of issue #219 timed it on two Arc A770s, and on one of them with an
integrated Vega 7; the figures are in that doc. Not measured:

- Two cards of another vendor, and `pp2048`.
- `multi.pipeline` at prefill, and on a MoE model at all.
- One card against `multi.expert_parallel` on a MoE model that fits it, in the
  same session and at the same micro-batch.
- `multi.allreduce_dtype` at `bf16`, and the tolerance gate under `f16` and
  `bf16`, before the `f32` default may change. In the reporter's runs `f16`
  gains at prefill and loses at decode.
- **MoE offload to an iGPU** (`expert_parallel_split = "auto"`, primary-offload
  mode), on a 26B to 35B MoE model larger than the discrete card: the paged
  single GPU, equal bands on both, and primary offload, alternating the order.
  The reporter's run has equal bands and primary offload (2.2x at `pp512`), not
  the paged single GPU. The RX 7900 XTX with the 2-CU Raphael can run it; the
  case the mode is for is an APU with 12 or more CUs beside a discrete card
  ([trade-off](../setup.md#dgpu--igpu-moe-offload-asymmetric-expert-parallel)).

[`tensor-parallel-two-gpus`](tensor-parallel-two-gpus.md) has the parity run and
[`bounded-all-reduce-wait`](bounded-all-reduce-wait.md) the cost of the host
wait.
