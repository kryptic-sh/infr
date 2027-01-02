# Long-context performance is a priority: infr should serve coding agents

2026-11-29.

Owner request.

**Kind:** priority, agreed with the owner; the work itself is spread over the
entries named below. Coding agents send the longest contexts (tens of thousands
of tokens of code, tool output and history, growing turn by turn), so the
numbers that matter are prefill at 32K to 128K tokens, decode at that depth, and
the time to the first token of each new turn. What is recorded so far is in
`docs/perf/vulkan-long-context.md`.

**What matters most, in the owner's words:** "low latency input processing (fast
prefill) and then good performing decode on output". So the first target is
prefill throughput at depth, the time an agent waits before any output, and the
second is decode throughput at that depth; both are measured and optimized
together, prefill first.

In order:

1. **Measure first
   ([`deep-context-model-matrix`](deep-context-model-matrix.md)).**
   [`deep-context-model-matrix`](deep-context-model-matrix.md) owns the model
   matrix at the request's own shape (pp35000 plus tg512 at depth 35000, with an
   `INFR_PROF_OPS` profile). Also owed here: CPU prefill at depth and decode at
   d32768 (`docs/perf/cpu.md`, "Decode attention at depth, measured
   2026-12-08"), the iGPU for models other than Qwen3-1.7B where they fit, and
   the RX 7900 XTX's per-op profile at depth beyond what
   `docs/perf/vulkan-long-context.md` records (not re-audited which models have
   one); the XTX's cells against llama.cpp are in
   `docs/perf/devices/rx7900xtx-radv.md`. The profile, not the throughput, says
   which ops degrade with depth.
2. **Attention at depth.**
   [`decode-at-depth-workgroup-width`](decode-at-depth-workgroup-width.md)
   (decode at depth: the design still open), the split-K and flash prefill
   policies at long `kv_len`, and
   [`cpu-decode-attention-depth`](cpu-decode-attention-depth.md) on the CPU
   (decode attention at depth). The kernel half of the prefill work is
   [`flash-prefill-kv-staging`](flash-prefill-kv-staging.md) (never built); what
   is measured is in `docs/perf/vulkan-long-context.md`, "Flash prefill at
   depth: what limits the kernel".
3. **Turn-to-turn reuse.** An agent resends the same growing prefix, so KV
   prefix reuse across requests in `infr serve` decides the time to first token:
   check what is reused today, how far it reaches, and what breaks it.
   **Appending to a long KV cache must be fast** (owner, 2026-11-29): when a
   context is already long and more input arrives, the cost should be the new
   tokens' prefill only (their attention over the cached prefix), never a
   recompute, re-upload, re-quantization or copy of the cached prefix. Measure
   the append cost against the prefix length (e.g. 1K new tokens on 8K, 32K and
   longer prefixes) and find any step that scales with the whole cache.
4. **Memory.** The KV cache at long context (formats, the q8/q4 V variants'
   accuracy rows, [kv-disk-store](../plan/kv-disk-store.md)'s disk tier, the
   closed streaming plan's streaming) so the longest context fits the device.

Accuracy rules still apply: a long-context speedup is held to the tolerance gate
and to the deep-context tolerance tests (`-E 'test(gpu_deep_tolerance)'`).

Plans from the review of 2027-01-02:
[conversation-checkpoints](../plan/conversation-checkpoints.md),
[reuse-across-agent-requests](../plan/reuse-across-agent-requests.md) and
[batched-decode](../plan/batched-decode.md).
