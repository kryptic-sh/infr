# Multi-GPU modes infr does not have

2026-12-02, updated 2027-01-02.

**Waits for** the single-GPU performance and correctness work to close (owner,
2026-12-02: "we will need to support those later as well"). Each is then its own
plan.

infr has, on Vulkan: a pipeline layer split (`multi.pipeline`), tensor parallel
(`multi.tensor_parallel`), expert parallel with a replicated router
(`multi.expert_parallel`), and `infr multi`, several models each on its own
device, or replicas of one model behind one id, each request going to the least
loaded (`ModelManager::route`). Missing, from general knowledge of vLLM, SGLang,
TensorRT-LLM and llama.cpp in 2026-12, not checked against their releases:

- **Routing by prefix:** a replica that already holds a request's prefix is not
  preferred, so a conversation can land on one that reads it all again.
- **Prefill and decode on different devices**, with the KV cache moved between
  them.
- **All-to-all MoE dispatch:** each token goes only to the ranks that own its
  experts, instead of attention and routing being replicated.
- **Sequence parallel:** one long sequence's attention split across devices.
- **Host waits in the all-reduce:** twice a layer, every rank's publish fence is
  waited for on the host
  ([`bounded-all-reduce-wait`](bounded-all-reduce-wait.md) has the measurement
  to make).
- **Mixed devices:** each mode must keep resolving memory paths and cache sizes
  per device (`docs/internals/vulkan-memory.md` and `docs/kernel-tuning.md`),
  and a multi-device run belongs in their gates.

The owed two-GPU run of tensor parallel is
[`tensor-parallel-two-gpus`](tensor-parallel-two-gpus.md).

What the modes do today is in
[`backends/vulkan.md`](../backends/vulkan.md#tuning-pipeline-cache-and-multi-gpu);
their speed is [`multi-gpu-speed-unmeasured`](multi-gpu-speed-unmeasured.md).
