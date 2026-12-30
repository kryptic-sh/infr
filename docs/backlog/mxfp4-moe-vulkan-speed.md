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
  `EXPERT_GRID` (`moe.coopmat_experts`, `174c72a0b`, default `false`) covers
  `Q4_K`, `Q6_K`, and `MXFP4` (`_xp`/`_xp32` + `_gfx12` twins) and passes all 6
  cases of `coopmat_expert_grid_matches_cpu_for_q4k_q6k_mxfp4` on `Vulkan0`.
- **ABBA measurement on RX 7900 XTX (`Vulkan0`, Mesa RADV `0x6803003`,
  `--config /dev/null`, `ubatch=1024`, `kv f16/f16`, `experts_paged=0`, `-r 3`,
  `gatr perf`, 1-min load `8.32 -> 8.05`,
  `moe.coopmat_experts=false -> true`):**
  - `gpt-oss-20b-MXFP4.gguf` (`MXFP4`, `2880x2880`):
    - `pp512@d0`: `5,217.84 / 5,217.24` (`5,217.54`) -> `4,695.33 / 4,687.94`
      (`4,691.64` t/s, `-10.08%`, `0.899x`)
    - `pp4096@d16384 --ctx 24576`: `3,382.09 / 3,373.36` (`3,377.73`) ->
      `3,236.00 / 3,237.03` (`3,236.52` t/s, `-4.18%`, `0.958x`)
    - `tg64@d0`: `238.97 / 239.34` (`239.16`) -> `239.14 / 238.84` (`238.99`
      t/s, `-0.07%`, flat since `m=1 <= moe.small_m`)
  - `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (`Q4_K` gate/up `2048x512`, `37x Q5_K` +
    `3x Q6_K` down `512x2048`):
    - `pp512@d0`: `4,414.96 / 4,393.04` (`4,404.00`) -> `4,685.84 / 4,716.67`
      (`4,701.26` t/s, `+6.75%`, `1.068x`)
    - `pp2048@d0`: `4,967.53 / 4,969.07` (`4,968.30`) -> `5,210.36 / 5,210.90`
      (`5,210.63` t/s, `+4.88%`, `1.049x`)
  - Greedy parity (`infr run --temp 0 --seed 1 --max-new 64`): `64/64` tokens
    identical (`false` vs `true`) on `gpt-oss-20b` (both `BM=32`- and
    `BM=64`-length prompts) and `Qwen3.6-35B-A3B --no-think`.
- **`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1` (`-r 1`) breakdown:**
  - `gpt-oss-20b` `pp512@d0`: `expert_gateup` `native_gemm_mmq_mxfp4_xp`
    `49.88ms` (`48` dispatches, `1,039.2 us/ea`) -> `native_gemm_i8cm_mxfp4_xp`
    `57.27ms` (`1,193.2 us/ea`, `+14.8%`); `expert_down`
    `native_gemm_mmq_mxfp4_xp` `25.58ms` (`24` dispatches, `1,065.9 us/ea`) ->
    `native_gemm_i8cm_mxfp4_xp` `29.50ms` (`1,229.1 us/ea`, `+15.3%`).
  - `Qwen3.6-35B-A3B` `pp512@d0`: `expert_gateup` `native_gemm_mmq_q4k_xp32w_hi`
    `36.38ms` (`80` dispatches, `454.8 us/ea`) -> `native_gemm_i8cm_q4k_xp32`
    `29.55ms` (`369.3 us/ea`, `-18.8%`); `3` `Q6_K` `expert_down` layers
    `native_gemm_mmq_q6k_xp32w_hi` `1.61ms` (`535.7 us/ea`) ->
    `native_gemm_i8cm_q6k_xp32` `1.43ms` (`476.6 us/ea`, `-11.0%`); `37` `Q5_K`
    down layers (`native_gemm_mmq_q5k_xp32`, `20.07 -> 19.93ms`) unaffected;
    `quant_q8_gather_hi` -> `quant_q8_gather` (`5.5 -> 5.0ms`).
  - `Qwen3.6-35B-A3B` `pp2048@d0`: `expert_gateup` `native_gemm_mmq_q4k_xp_hi`
    `130.8ms` (`160` dispatches, `817.4 us/ea`) -> `native_gemm_i8cm_q4k_xp`
    `118.1ms` (`738.4 us/ea`, `-9.7%`); `3` `Q6_K` `expert_down` layers
    `native_gemm_mmq_q6k_xp128_hi` `5.2ms` (`867.4 us/ea`) ->
    `native_gemm_i8cm_q6k_xp` `4.7ms` (`791.3 us/ea`, `-8.8%`).
- **Decode (`tg64@d0`):** within ~2% of llama.cpp (`237.9` vs `243` t/s);
  `native_idm_mxfp4_sg2` is at the DRAM bandwidth floor, with remaining time in
  `lin_vocab_out`, dense `gemv_streamed`, and per-token launch/sync overhead.

**Next:**

- Keep `moe.coopmat_experts=false` globally on RDNA3 RADV while it covers
  `MXFP4` (enabling globally regresses `gpt-oss-20b` `pp512@d0` by `10.1%`).
- Either split `moe.coopmat_experts` per format (enabling `Q4_K`/`Q6_K` on RDNA3
  RADV after `Qwen3-30B-A3B` ABBA + `Q4_K`/`Q6_K` MoE tolerance pass, while
  leaving `MXFP4` on `native_gemm_mmq_mxfp4_xp`), or optimize
  `native_gemm_i8cm_mxfp4_xp` (`kq_stage.glsl` `FMT_MXFP4` unpacking/loads)
  before revisiting a global RDNA3 RADV tuning row.
