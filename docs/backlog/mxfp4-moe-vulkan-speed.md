# gpt-oss-20b `MXFP4` MoE prefill and decode trail llama.cpp on Vulkan

2026-12-29.

**Tag:** vulkan · perf · **Blocked on:** nothing

In Run 19 of [`rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md)
(`7c53196e`, Mesa RADV 26.3.3, `llama.cpp` `7b923e60af` build 13368,
`--standard --ctx 16384`), `gpt-oss-20b` (`MXFP4`) lags across all 18 measured
cells, including shallow prefill and decode:

- `pp512@d0`: `2,599` vs `5,677` t/s (`0.458×`)
- `pp8k@d0`: `2,486` vs `5,220` t/s (`0.476×`)
- `pp16k@d0`: `1,774` vs `4,691` t/s (`0.378×`)
- `tg128@d0`: `167` vs `243` t/s (`0.687×`)
- `tg256@d16k`: `95.9` vs `211` t/s (`0.454×`)

**Profiles:**

- **Prefill (`pp512@d0`):** `expert_gateup` takes `52.7%` and `expert_down`
  takes `27.3%` (`80.0%` of GPU time combined, `2.2ms/ea`).
- **Decode (`tg128@d0`):** `native_idm_mxfp4` takes `50.4%` of GPU time
  (`37.9us/ea`); there is no multi-SG `MXFP4` id-GEMV yet.

**Next:** coordinate with [`moe-gap-rx7900xtx.md`](moe-gap-rx7900xtx.md) and
[Plan 62](../plan/62-hardware-shader-gaps.md) S6–S7 (`small_m_int8_dtype_ok` /
multi-SG `MXFP4` id-GEMV for decode and `mmq_wide` / expert GEMM speedup for
`MXFP4` prefill), then re-verify `seam_op_parity`, `gpu_tolerance`,
`INFR_PROF_OPS=1`, and ABBA `infr compare`.
