# Llama 4 past its first attention chunk

2026-11-12.

`Config::faithful_ctx_limit` caps llama4 one token short of its attention chunk,
because the mask past it is missing. A query at p attends the keys in
`[floor(p/N)*N, p]`: a subset of a window of N whose lower bound never falls, so
the sliding-window kernels can carry it.

Design (2026-11-13, not built): `AttnMask::Chunked(n)`, with one `attn_lo`
helper for the lower bound in every Vulkan and Metal attention kernel; `Causal`
while the batch is inside the first chunk, so nothing under today's cap changes;
the ring holds N + ubatch rows. Flash is causal only, so chunked prefill takes
the slower path. Llama 4's NoPE layers also need a temperature by position;
`Op::AttnTemp` exists now, check that it covers them.

**Hazard:** adapter sites that match `SlidingWindow(w) => *w, _ => 0` compile
with a new variant and would run causal attention. Every tier needs a test
against an f64 reference with a small N. Order: core, CPU and config; Vulkan;
Metal and the cap. No real Llama 4 is cached.
