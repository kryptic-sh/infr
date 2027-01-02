# The `llama-bench` workload decodes unchained on a GPU

2026-12-01.

**Kind:** measurement gap, not fixed. `infr bench`'s default workload feeds its
decode fixed random ids (`RequestCtx::with_decode_feed`), and the chained decode
(`spec.decode_chain`, `Backend::execute_chain`) feeds each step the id the
device sampled, so `generate_dense_backend_bound` turns the chain off for a fed
decode (`can_chain`). The default tg figure therefore times one submit per step,
which `infr run` does not. On Qwen3-30B-A3B Q4_K_M on the RX 7900 XTX the chain
is worth +1.0% at tg64 d0 (`docs/perf/benchmarking.md`, "The workloads on an
MoE"), +2.6% on dense Qwen3-1.7B and +1.6% on Qwen3-8B; other devices and depth
were not measured. Fix, if the gap matters: a 64-slot fed-id ring the chained
replay reads at its position (as `Op::Sample` reads its uniform ring), written
by the host before each chain, so the embed gather takes the fed id instead of
the sampled one; it touches the graph's decode inputs and the Vulkan and Metal
replays.

[real-text-benches](../plan/real-text-benches.md) S4 would feed decode a fixed
text and needs this first, or a note on its line.
