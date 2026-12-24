# Deep-context performance: the model matrix is only partly measured

2026-08-12.

**Tag:** perf · coverage-gap · **Blocked on:** nothing

User, 2026-08-12: _"benchmark deep context for some models and optimize deep
context, i.e. 35k context prefill + tg512 at depth 35k, so we can see which
parts of infr are slow at those deeper context … I want to be able to run Qwen
3.6 27b locally with larger context for agentic workflow"_, then: _"We should
probably have the same perf sweep for all our supported models."_

**What exists now:** `docs/perf/vulkan-long-context.md` is step 1 of
[`long-context-priority`](long-context-priority.md): pp512 and tg64 at depth up
to d32768 against llama.cpp on the same GGUF, with a per-op profile at depth,
for Qwen3-1.7B, Qwen3-8B, gemma-3-4b-it and ERNIE-4.5-21B-A3B on the RX 9060 XT
(and Qwen3-1.7B on the Raphael iGPU). The per-device sweeps under
`docs/perf/devices/` carry the 16384 and 32768 columns (`docs/perf/results.md`).

**What is left:** the request's own shape, `pp35000` plus `tg512 @ depth 35000`
with an `INFR_PROF_OPS` profile at that depth (the profile is the deliverable:
the question is WHICH parts degrade), for each family in README's
supported-model table (that table is the authority; one size per family that
fits 24 GiB, the quant named). Not re-audited: which of those families beyond
the four above already have a depth profile in `docs/perf/`. Two cells are worth
more than the rest:

- **SWA models (`gemma3`, and anything with a sliding window) should be FLAT in
  depth by construction**; if not, that is a BUG, not a perf item. (The gemma
  decode attention's SWA layers were measured flat, 18.4 us from d4096 to
  d32768, in `perf/vulkan-long-context.md`, "Why the `attn_decode` gains are
  model-shaped"; the whole-model curve was not.)
- **`qwen35` / `qwen35moe` are hybrid**: DeltaNet layers are linear in sequence
  length, the attention layers are not, so their depth curve should bend
  differently from every dense model, and this is the family the user's
  Qwen3.6-27B target rides.

Methodology: benches run ONE AT A TIME, arms alternate across reps, and the
spread is reported rather than just the mean.
