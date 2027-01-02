# Batched decode: one forward for every active request

**Status:** planned (2027-01-02).

**Goal:** when several requests are active on `infr serve` or `infr launch`,
their next tokens are computed in one forward, so that the total rate rises with
the number of requests. Sub-agents of a coding agent are the case that matters.

## What exists today

- `ParallelSeam` (`crates/infr-llama/src/parallel.rs`) lets N slots take turns
  through `StepGate`, one decode step or one short chain each. Its module doc
  says what follows: total throughput is roughly flat in N, because every step
  reads all the weights for one row.
- `Op::Attention` binds one K and one V cache, one `kv_len` and one `pos` for
  all its rows, so rows of different conversations cannot share a dispatch.
- On the CPU and on Metal, requests queue behind whole replies (`SeamGenerator`
  in `crates/infr-cli/src/cmd/serve/generator.rs`).
- llama.cpp batches its slots and has a tool that measures it
  (`llama-batched-bench`). [benchmark-standard](benchmark-standard.md) notes
  that infr has no such bench.

## What it can bring

An upper bound, from the RX 7900 XTX's page for Qwen3-8B `Q4_K_M`, taking a
short prefill as a stand-in for a batched step: 4 rows at depth 0 take 10.6 ms
(`pp4` 378 t/s) where four decode steps take 26.8 ms (`tg128` 149 t/s), 2.5
times; 8 rows, 4.3 times. Those rows share one cache. Rows of separate
conversations each read their own K and V, which decides the gain at 16k and
32k. That gain is unmeasured.

## Slices

1. **B0: measure first.** `llama-batched-bench` against `infr serve` with as
   many slots under the same load, only in cells whose KV fits in VRAM, since a
   spilled cache measures something else. Qwen3-1.7B (1.75 GiB of f16 KV per
   16k): 1, 2, 4 and 8 sequences at 0 and 16k and up to 4 at 32k on the RX 7900
   XTX, up to 4 at 16k and 2 at 32k on the RX 9060 XT. Qwen3-8B on the RX 7900
   XTX: up to 4 at 16k and 2 at 32k. Xe1 with Qwen3-0.6B: up to 4 at 16k. Add an
   `infr bench` mode for N sequences. **Stop here** if llama.cpp's total rate
   with 4 sequences is less than 1.3 times its rate with one, at 16k on both
   discrete cards.
2. **B1: a step API.** Split the generation loop into "give me the next token's
   inputs" and "here are the logits", with no change in output. One slot must
   stay as fast as today.
3. **B2: rows with their own cache, on the CPU.** A per-row table of cache,
   `kv_len` and `pos` for attention, KV writes and RoPE. The CPU is the
   reference: a batch of N conversations gives each the bits it gets alone.
4. **B3: the same on Vulkan,** for decode attention and the KV writes, with
   tolerance cases for 2, 4 and 8 mixed-depth rows. Int8 GEMVs already take
   several rows. Measured on the RX 7900 XTX, RX 9060 XT, Xe1 and MX550.
5. **B4: replay** (RX 7900 XTX, Xe1). One recorded tape per batch size, padded
   or recorded again when a request joins or leaves; sampling per row on the
   device.
6. **B5: the scheduler** (RX 7900 XTX, RX 9060 XT, Xe1). It gathers the slots
   that are ready, never waits for one that is not, and keeps a serial path for
   what cannot batch yet: recurrent state, paged experts, latent attention,
   grammar.
7. **B6: prefill rows in the same forward,** if B5 shows that prompts still
   stall the other conversations.

Order with the other plans:
[reuse-across-agent-requests](reuse-across-agent-requests.md) R4 (turn lengths)
is useful without this plan, and B5 replaces it. A KV pool shared by all slots
needs the same per-row table, so decide on it after B2.

## Proof for the other cards

New kernels are new builds beside the existing ones: the SPIR-V of every
existing build stays identical, shown by the shader snapshots, and one active
request keeps today's route.

## Risks

- At depth, attention dominates and is not shared, so the gain may be small
  where it matters most. B0 decides.
- A wrong table row mixes two conversations. Every batched test therefore uses
  different prompts per row and compares each with its run alone.
- The tenant rule of `ParallelSeam::checkout` stays: batching shares a forward,
  never a cache.
