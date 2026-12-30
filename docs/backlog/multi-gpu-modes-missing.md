# Multi-GPU modes infr does not have

2026-12-02.

**Waits for** the single-GPU performance and correctness work to close (owner,
2026-12-02: "we will need to support those later as well"). Each is then its own
plan.

infr has, on Vulkan: a pipeline layer split (`multi.pipeline`), tensor parallel
(`multi.tensor_parallel`), expert parallel with a replicated router
(`multi.expert_parallel`), and `infr multi`, several models each on its own
device. Missing, from general knowledge of vLLM, SGLang, TensorRT-LLM and
llama.cpp in 2026-12, not checked against their releases:

- **Replicas of one model behind one endpoint.** `infr multi` routes by model id
  to one entry (`AppState::multi`). Wanted: a router that spreads requests by
  load, later by which replica holds the prefix.
- **Prefill and decode on different devices**, with the KV cache moved between
  them.
- **All-to-all MoE dispatch:** each token goes only to the ranks that own its
  experts, instead of attention and routing being replicated.
- **Sequence parallel:** one long sequence's attention split across devices.
- **Host waits in the all-reduce:** a device pair without the external semaphore
  path waits on the host twice a layer (`AllReduceMode::P2pHostFence`).
- **Mixed devices:** each mode must keep resolving memory paths and cache sizes
  per device (`docs/internals/vulkan-memory.md` and `docs/kernel-tuning.md`),
  and a multi-device run belongs in their gates.

The owed two-GPU run of tensor parallel is
[`tensor-parallel-two-gpus`](tensor-parallel-two-gpus.md).

Optimization plan: [`multi-gpu-perf`](../plan/multi-gpu-perf.md).
