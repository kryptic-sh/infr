# Owed on AMD Windows: a sweep per model and two profiles

2026-12-28.

- **The RX 9060 XT, one model at a time** ([how](../perf/README.md), "One model
  at a time"). The sweeps on `docs/perf/devices/rx9060xt-amdwin.md` date from
  2026-12-08 and 2026-12-14, on an older driver than today's 26.12.1, so every
  model there is due once, between slices. `Qwen3-0.6B` and `Qwen3-8B` `Q4_K_M`
  come first, once the integer block sum
  ([`int8-code-sum-xtx`](int8-code-sum-xtx.md)) has landed.
- **The Ryzen 5 7600 iGPU at depth.** Qwen3-0.6B's 8- and 16-row and pp512 cells
  at 16k and 32k, and every depth cell of Qwen3-1.7B and Qwen3-8B Q6_K
  (`docs/perf/devices/raphael-amdwin-ddr5-5600-32gb.md` marks them owed). Part
  of the 0.6B's took about 5 hours, so plan a narrower run first; the 8B at 32k
  may not be worth it.
- **Two `INFR_PROF_OPS=1` profiles on the RX 9060 XT**, never quoted as t/s:
  - (a) Qwen3-8B Q6_K pp512: which GEMM prefill takes, and its share (this
    item);
  - (b) Qwen3-0.6B pp4 at d32768: attention against the rest
    ([`short-turns-at-depth`](short-turns-at-depth.md)).

(a) also covers this: Qwen3-8B Q6_K prefill is at 0.74x to 0.76x of llama.cpp at
pp512, 16k and 32k (`docs/perf/devices/rx9060xt-amdwin.md`, run 3), against
0.79x to 0.89x for the Q4_K_M models. Not diagnosed: this profile, for the GEMM
it takes and its share, is the first step.
