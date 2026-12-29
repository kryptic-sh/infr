# gemma-3 decode got 19% faster from the RoPE table, and why is unknown

2026-11-28.

The closed Intel iGPU work (S2c) made the rotary shaders read the CPU's
frequency table from a buffer. On the Intel iGPU (Mesa ANV, with the int8 dot
on, quiet machine, builds alternated; the run set it with
`--set kernels.vulkan.tune.device.i8_dot=true`, a parameter since removed: the
dot is now on wherever the device has the hardware-accelerated 4x8 signed packed
int8 dot, and `kernels.vulkan.i8_dot` only masks it), the gemma-3-1b-it Q4_K_M
tg128 gain is in `perf/devices/xe1-anv.md` (`infr bench -p 0 -n 128 -r 3`, two
rounds each). The build before the RoPE work ran lower still, so this is more
than RoPE ever cost. Qwen3-1.7B decode barely moved, and prefill is unchanged on
both. The output did not change: the kernel dumps are bit-identical to the build
before, the tolerance rows are identical, and greedy `infr run` text is
identical.

What is known:

- The decode dispatch structure is the same. `prof.stages` shows the same
  barrier counts per submit; the exec time per token is in
  `perf/devices/xe1-anv.md`.
- In prefill, the `qk_norm_rope` dispatch time is in `perf/devices/xe1-anv.md`,
  which is far too little to explain 11 ms a token.
- A review of the diff found no skipped or shortened work: the workgroup counts,
  fused KV writes and record-once path are unchanged.

It is Intel-only. The Windows session ran the same three builds alternated
(72e8d84f, 0642de45, 100302da; `infr bench -r 3`, six rounds, AMD Windows driver
2.0.353); its gemma-3-1b tg128 rows are in `perf/devices/rx7900xtx-amdwin.md`
and `perf/devices/raphael-amdwin-ddr5-6000-64gb.md`. On neither GPU is the
result above the pre-RoPE build. It is not the GLSL built-ins being slow on Xe1
either: the pre-RoPE build used `pow`, `sin` and `cos` and decoded at the same
rate as 0642de45.

A guess, not shown: the decode path's record-once `qk_norm_rope` variants
(`USE_PARAMS`, BDA) were slow on ANV in a way the static ones are not. Examples
are register spills, or a heavy per-workgroup lane-0 prologue that serialised a
latency-bound dispatch. To find out, get per-op device times for the decode
submits on both builds (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`;
`INFR_SEAM_NO_REPLAY` is those builds' name).
