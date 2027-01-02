# The GPU waits while the next prefill chunk is prepared

2027-01-02.

**Kind:** idea from reading the code, not measured.

`batched_prefill` (`crates/infr-llama/src/seam/runner/prefill.rs`) waits for a
chunk to finish on the GPU before it builds, plans and records the next one.
`docs/internals/vulkan-memory.md` puts that host work at about 1 ms per short
forward. By arithmetic that is about 4% of a 1,024-row chunk at 40,000 t/s and
under 1% at 4,600 t/s, so it matters for small models at shallow depth and
hardly at 32k.

To decide: the GPU's idle time between chunks for `pp4096@d0` with Qwen3-0.6B on
the RX 7900 XTX. Worth building above about 5%: an execute that does not wait,
and two chunks in flight. Making the planning itself cheaper is
[`arena-plan-every-forward`](arena-plan-every-forward.md); the same work is item
6 of [`long-context-prefill-audit`](long-context-prefill-audit.md).
