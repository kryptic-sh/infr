# Final end-of-wave perf sweep

2026-12-26.

**Tag:** perf · **Blocked on:** the active perf plans finishing

Deferred end-of-wave clean-load ABBA sweep once the active perf plans finish, on
both local Vulkan devices:

- RX 7900 XTX (Vulkan0), Mesa RADV.
- Raphael iGPU (Vulkan1), Mesa RADV.

Each device covers `Qwen3-8B` `Q4_K_M`/`Q6_K`, `Qwen3-30B-A3B`,
`ERNIE-4.5-0.3B-PT` and `Qwen3.6-35B-A3B` (f16 and q8_0 KV).

Run `infr compare --standard` under `gatr perf`, starting each cell below a
1-minute load of 1, in ABBA arm order at `-r 3`. Record both tools' raw `t/s`,
the load range and the run's provenance, including `pp512@d16384` and
`pp512@d32768`; refresh the device pages and `docs/perf/results.md`.

Once the active perf plans finish, also run the post-fusion multi-family check
on `qwen35`, `qwen35moe`, `gemma3` and `gemma4` to confirm the landed fusions
did not regress any of those families.
