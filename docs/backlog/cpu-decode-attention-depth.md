# CPU attention at depth trails llama.cpp

2026-11-11, updated 2027-01-02.

Every model on the CPU.

On a Ryzen 5 7600 with Qwen3-0.6B Q4_K_M, decode is 0.75x of llama.cpp at d4096
and 0.67x at d16384, and pp512 at d4096 is 0.29x. Profile, tables and method:
`docs/perf/cpu.md`, "Decode attention at depth". These figures predate
`b3c521c67` (2026-12-30), which made the query heads that share a KV head one
unit and split each such group's tasks.

An earlier branch with one task per KV head (`rdna4-linux/b108-gqa-share`) lost
about 18% of tg64 at d4096 there, 8 tasks over 6 threads instead of 16. No loss
shows for `b3c521c67` on the i7-1355U; the other hosts, and the rest of the
work, are in [cpu-attention-at-depth](../plan/cpu-attention-at-depth.md). That
branch can go once the Ryzen 5 7600 has been measured.

**Not measured:** decode at d32768, prefill at d16384 and d32768,
Ternary-Bonsai-1.7B since the fix.
