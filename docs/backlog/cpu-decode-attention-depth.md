# CPU attention at depth trails llama.cpp

2026-11-11.

Every model on the CPU.

On a Ryzen 5 7600 with Qwen3-0.6B Q4_K_M, decode is 0.75x of llama.cpp at d4096
and 0.67x at d16384, and pp512 at d4096 is 0.29x. Profile, tables and method:
`docs/perf/cpu.md`, "Decode attention at depth".

**Parked: one task per KV head.** Branch `rdna4-linux/b108-gqa-share`
(`cd3575ea`, not built since its rebase). Bit-identical and reviewed, but tg64
at d4096 fell about 18%, so it does not land as it is. The likely cause, not
confirmed: 8 tasks over 6 threads instead of 16. To do:

- Profile the branch to confirm the cause.
- Try a variant with at least as many tasks as threads: share only when the KV
  head count is a multiple of the thread count (keeps the bits), or split each
  group's key range (changes the summation order, so tolerance gate).
- Then the full A/B at d0, 4096, 16384 and 32768 for tg64 and pp512.

**Not measured:** decode at d32768, prefill at d16384 and d32768,
Ternary-Bonsai-1.7B since the fix.

`b3c521c67` (2026-12-30) put a task split of this kind on main. No loss shows on
the i7-1355U; the other hosts, and the rest of this item, are in
[cpu-attention-at-depth](../plan/cpu-attention-at-depth.md).
