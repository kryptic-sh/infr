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

**Short turns lose more to an idle card than llama.cpp's do** (RX 7900 XTX, RADV
26.3.3, `6250bde24`, llama.cpp build 13368, 2027-01-02). Qwen3-0.6B Q4_K_M
`pp4@d16384`: infr 843 to 851 t/s with no pause, 479 to 493 with the 86 ms one,
llama.cpp 655 to 741 after its restore. Ruled out:

- the memory clock: 1249 MHz throughout, for both tools;
- when the card gets its first work: `submit.early_dispatches` at 0, 4, 16 and
  64 stays within 4% there, and within 2% on Qwen3-8B.

So the core clock's ramp is what is left, and why infr's work suffers more from
it is open. Of the GPU time warm, 72% is flash attention and its combine. Next:
the core clock and the time of each dispatch inside a cold rep, for both tools.
A chat with pauses between turns meets this, so it is not only a matter of the
benchmark.

**Short prompts at depth 0.** infr's `pp4@d0` reps on the XTX (Qwen3-0.6B) run
at 1352 MHz p50 against llama.cpp's 2916, most likely because of the host time
between dispatches. Warm, llama.cpp reads about 2300 t/s there and infr 1400:
this gap is what remains once both tools are warm.
