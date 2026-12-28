# `infr compare`: other ways to one state at depth, and short prompts

2026-12-28.

**At depth.** `llama-bench` restores its state before every rep and its card
clocks down meanwhile; `infr compare` now pauses infr's reps as long
([benchmarking](../perf/benchmarking.md#depth-cells-start-from-an-idle-card)).
On the RX 9060 XT a pause near 100 ms leaves the two tools at different clocks,
so the ratio mixes a warm and a cold card; no pause, or 1000 ms, gave stable
ratios
([measured](../perf/benchmarking.md#what-a-pause-does-to-the-rx-9060-xts-clock)).
Not checked on other cards. The options for one state, for the owner:

- a patched `llama-bench` that truncates (`llama_memory_seq_rm`) instead of
  restoring, with no pause or a long one for both tools;
- a pinned clock (needs root).

The device pages' depth cells recorded without the pause are owed again.

**Short prompts at depth 0.** infr's `pp4@d0` reps on the XTX (Qwen3-0.6B) run
at 1352 MHz p50 against llama.cpp's 2916, most likely because of the host time
between dispatches. Warm, llama.cpp reads about 2300 t/s there and infr 1400:
this gap is what remains once both tools are warm.
