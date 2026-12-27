# `infr compare`: other ways to one state at depth, and short prompts

2026-12-28.

**At depth.** `llama-bench` restores its state before every rep and its card
clocks down meanwhile; `infr compare` now pauses infr's reps as long
([benchmarking](../perf/benchmarking.md#depth-cells-start-from-an-idle-card)).
Both are cold, which is not how a busy session runs. That the low clock is what
lowers llama.cpp's figure is not proven. The options for measuring both warm,
for the owner:

- a patched `llama-bench` that truncates (`llama_memory_seq_rm`) instead of
  restoring;
- a pinned clock (needs root).

The device pages' depth cells were recorded without the pause and are owed
again.

**Short prompts at depth 0.** infr's `pp4@d0` reps on the XTX (Qwen3-0.6B) run
at 1352 MHz p50 against llama.cpp's 2916, most likely because of the host time
between dispatches. Warm, llama.cpp reads about 2300 t/s there and infr 1400:
this gap is what remains once both tools are warm.
