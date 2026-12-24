# What `gemm.kq_fma` costs a 12-token prefill is half recorded

2026-12-22.

`docs/kernel-tuning.md` gives the profiler's device time with `kq_f32_prefill`
(60.3 ms on LFM3-Q4, 67.8 ms on Qwen3-1.7B-Q6_K, RX 9060 XT RADV, one rep). It
used to say 68.6 and 68.0 ms, against 11.0 and 12.1 ms before, "about 6x"; none
of the run's own output held those. To do, on linux-9060xt: profile both arms at
12 tokens and state both. In the same pass, recompute the fma row of the
run-length table in "The coopmat accumulate bias and the fresh accumulators,
measured" (about 0 / 0.46), which nothing on record produced; it is a CPU model,
described above that table.
