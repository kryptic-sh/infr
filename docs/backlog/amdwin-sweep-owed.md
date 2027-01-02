# Owed on AMD Windows: two profiles on the RX 9060 XT

2026-12-28.

- **Two `INFR_PROF_OPS=1` profiles on the RX 9060 XT**, never quoted as t/s:
  - (a) Qwen3-8B Q6_K pp512: which GEMM prefill takes, and its share (this
    item);
  - (b) Qwen3-0.6B pp4 at d32768: attention against the rest
    ([`short-turns-at-depth`](short-turns-at-depth.md)).

(a) also covers this: Qwen3-8B Q6_K prefill is at 0.74x to 0.76x of llama.cpp at
pp512, 16k and 32k (`docs/perf/devices/rx9060xt-amdwin.md`, run 3), against
0.83x to 0.99x for the same model in Q4_K_M (run 6). Not diagnosed: this
profile, for the GEMM it takes and its share, is the first step.

The sweep per model there and on the Ryzen 5 7600 iGPU is S4 of
[benchmark-standard](../plan/benchmark-standard.md).
