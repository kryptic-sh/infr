# `infr compare`: the tools do not start a rep in the same state

2026-12-28.

**Waits on the owner** for how to go on at depth. Figures and method:
[benchmarking](../perf/benchmarking.md#depth-cells-start-from-a-different-state).

**At depth.** `llama-bench` restores its saved state before every rep, about 20
ms with no GPU work on the RX 7900 XTX, whose clock drops; `infr bench`
truncates, so its reps follow each other. Ratios at depth may flatter infr
there. The owner chose to have both start cold: infr's `compare` children pause
as long as llama's restore takes. The other options:

- a patched `llama-bench` that truncates (`llama_memory_seq_rm`) instead of
  restoring;
- a pinned clock (needs root).

Not proven: that the low clock is what lowers llama.cpp's figure.

**Short prompts at depth 0.** infr's `pp4@d0` reps on the XTX (Qwen3-0.6B) run
at 1352 MHz p50 against llama.cpp's 2916, most likely because of the host time
between dispatches. Warm, llama.cpp reads about 2300 t/s there and infr 1400:
this gap is what remains once both tools are warm.
