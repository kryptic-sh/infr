# The non-coopmat tier has no tiled K-quant GEMM without int8 dot or `gemm.kq_fma`

2026-11-30.

**Kind:** performance defect, cause found, not fixed. On the NVIDIA MX550
(TU117, no tensor cores, driver 620.73.04), one Qwen3-0.6B Q4_K_M forward on the
gate's float path (`gpu-float`, `gpu-kv-q8-float`) took seconds of GPU time and
armed the submit splitter. An `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1` profile on
2026-11-30 (release build of `485f7bce`, the float config given as a config
file): the figures are in `perf/devices/mx550.md`. Every prefill matmul was
`native_q4k` / `native_q6k`, the one-row GEMV, where the default path's
`native_gemm_dp4a_q4k` ran the tiled GEMM. So the slow forwards are prefills.

The cause is `nc_gemm_choice` in `adapter/linear_route/nc_tier.rs`, the
non-coopmat tiled tier: with no f16 coopmat and `i8_dot` off, `Mmq` is out;
`gemm.kq_fma` is off by default there; `Fma` covers only float weights. So it
returns `None` for Q4_K and Q6_K and the Linear falls to the per-row GEMV.
Decode has the same shape: with `mrow` and the int8 kernels off there is no fast
float decode GEMV unless `gemv.kq_fma` is on.

**Not only the MX550's float config.** That combination (no coopmat, no int8
dot, `gemm.kq_fma` off) is [reference-kernels](../plan/reference-kernels.md)'s
reference tier: `device.i8_dot` off, and `device.coopmat` off once its S7 flips.
On every untested GPU, K-quant prefill would then fall to the one-row GEMV,
about 30 times slower in the profile above.
[reference-kernels](../plan/reference-kernels.md)'s S2/S8 must rank
`gemm.kq_fma` and `gemv.kq_fma` for accuracy before those flips, and no flip
lands while K-quant prefill would fall to the GEMV.

**With both on**, on the default config, three rounds alternated under
`agent-lock perf`
(`--set kernels.vulkan.tune.gemm.kq_fma=true --set kernels.vulkan.tune.gemv.kq_fma=true`
against no override): the figures are in `perf/devices/mx550.md`. In rounds 2
and 3 one pp2048 rep armed the submit splitter. **Accuracy with both on**,
`infr tune check --dev Vulkan1` on `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` (release
build of `909fa2f8`, 2026-11-30): both runs pass every row. On the `gpu`
configuration, the one users run, the fp32 tiles are far closer to the CPU
reference than the int8 path (prefill `kl_max` 0.0211 to 8.0e-06, `topk_cos_min`
0.99295 to 0.999995, decode `kl_max` 0.00359 to 8.3e-06). The float
configurations move by summation order only, both ways, at the 1e-7 level of
`kl`. `gpu-kv-q8-float` prefill moves away (`topk_cos_min` 0.989731 to 0.978804
against a 0.9479 bound, `logit_dev_max` 0.01677 to 0.02116) while its decode
moves closer (`kl_max` 0.00849 to 0.00532). With both on, the gate's float runs
chained their greedy decode (`not_exercised` empty), where the default build
named four float runs with a chain of 1. The tolerance-test suite itself was not
run with them.

**The splitter at pp2048:** the figures are in `perf/devices/mx550.md`; one of
the three pp2048 reps ran slow, past the splitter's danger threshold. That is
the device's slow mode ([`mx550-slow-mode`](mx550-slow-mode.md)), which the
default int8 path meets too on a deep fill; the fp32 GEMM brings it on sooner,
split or not.

**No row (2026-11-30).** With split-K off as well
(`gemm.kq_fma_split_k = false`, [`mx550-slow-mode`](mx550-slow-mode.md)),
`infr tune check --dev Vulkan1` on six models, the default against both on:
Qwen3-0.6B, Llama-3.2-1B, Qwen3.5-0.8B and ERNIE-4.5-0.3B (Q4_K_M and F16) pass
every row, the `gpu` configuration closer on every changed check but Qwen3.5's
prefill `logit_dev_max` (0.01306 to 0.0139, bound 0.027); gemma-3-1b-it Q4_K_M
fails its `gpu` and `gpu-ub32` rows, "gpu prompt 1 prefill: KL 1.1933e0 at
position 13 over 5.2000e-1", mean KL 0.1081 over 0.027 and top-k cosine 0.604233
under 0.710600, against the default's 0.3724, 0.02006 and 0.8679, which pass.
Its float configurations pass with both on. That is the int8 mix of
[`kq-fma-gemm-default`](kq-fma-gemm-default.md), now seen on the MX550 too, so
no row takes `gemm.kq_fma` there. `gemv.kq_fma` alone (decode only, prefill left
on int8) is on there since 2026-11-30 by the device row
`nvidia-mx550-gemv-kq-fma`: the tg64 figures are in `perf/devices/mx550.md`,
every row passing, the moved checks in its evidence and the CHANGELOG. gemma-3's
decode moves away with it whether or not its other formats stay on int8: with
every decode format off int8 its `gpu-ub32` `topk_cos_min` read 0.953 against
0.946 with the row alone, and tg64 fell against the default in the same run, so
that drift is the f32 GEMV's, not a mix; the tuning table has no scope finer
than a device, so the row cannot leave gemma out.

- **The greedy check compares no chain on this device's float runs.** Where the
  splitter arms during a generation, `chain_verdict` names the run under
  not-exercised instead of comparing a chain, so the chained decode goes
  unchecked on the MX550's float configurations
  (`docs/testing/gpu-tolerance.md`, "The greedy check"). Two ways to close it: a
  forward fast enough not to arm the splitter (above), or a chain that splits
  across submits.
