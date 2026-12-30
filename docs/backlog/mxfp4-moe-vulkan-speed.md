# gpt-oss-20b `MXFP4` MoE prefill and decode trail llama.cpp on Vulkan

2026-12-30.

**Tag:** vulkan · perf · **Blocked on:** nothing

After optimizing `native_gemm_mmq_mxfp4.comp` (`BK_BLKS=2`, 128-thread
`TM=8`/`TM=4` register-blocked tile, `uvec4` activation loads, 5-word fused
`arena_word4`+`arena_word` MXFP4 block loads, and a 256-entry `KV_MXFP4_PAIR`
byte-pair LUT), adding `native_idm_mxfp4_sg{2,4,8}` (plus `_sg16` twins) to
`native_gemv_id_multi_sg.comp` and `native_id_sg_choice`, and adding
`-DNARROW_N64` (`BN=64`) `native_gemm_warp_q8_0_n64*` for `out_f % 128 != 0`
dense `Q8_0` (`174c72a0b`), RX 7900 XTX (RADV NAVI31) throughput on
`ggml-org/gpt-oss-20b-GGUF:MXFP4` (`275d32cfe`, `-r 3`) is:

- `pp512@d0`: `2,757` -> `4,811` -> `5,223.6` t/s (+89.5%; `o_proj` `4096x2880`
  now runs `native_gemm_warp_q8_0_n64_ag` at `218.1us/ea`, `5.3%` of GPU time,
  `55.4 TFLOPS` vs `n128_ag`'s `54.7 TFLOPS`, down from `748us/ea` / `16.6%`) vs
  llama.cpp `5,677` t/s
- `pp4096@d16384`: `2,373` -> `3,230` -> `3,385.1` t/s (+42.7%)
- `tg64@d0`: `171.1` -> `219.5` -> `237.9` t/s (+39.0%; `native_idm_mxfp4_sg2`
  `21.5us/ea`, ~820 GB/s DRAM bandwidth) vs llama.cpp `243` t/s

**Remaining gap:**

- **Prefill (`pp512@d0`):** `expert_gateup` (`48.8%`, `1.01ms/ea`) and
  `expert_down` (`25.1%`, `1.04ms/ea`) together account for `73.9%` of GPU time
  on scalar `dp4a` (`native_gemm_mmq_mxfp4_xp`). Cooperative-matrix
  `EXPERT_GRID` for `MXFP4` landed opt-in behind `moe.coopmat_experts`
  (`174c72a0b`, default `false`).
- **Decode (`tg64@d0`):** within ~2% of llama.cpp (`237.9` vs `243` t/s);
  `native_idm_mxfp4_sg2` is at the DRAM bandwidth floor, with remaining time in
  `lin_vocab_out`, dense `gemv_streamed`, and per-token launch/sync overhead.

**Next:** benchmark opt-in `moe.coopmat_experts=true` (`EXPERT_GRID` for
`MXFP4`) on RX 7900 XTX via ABBA `infr compare` across `--standard --ctx 16384`
and enable it in device tuning if it closes the remaining `pp512` gap.
