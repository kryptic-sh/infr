# Qwen3.6-35B prefill trails llama.cpp on the RX 7900 XTX

2026-12-26.

**Tag:** vulkan · perf · **Blocked on:** nothing

`Qwen3.6-35B-A3B` `UD-Q4_K_M` under RADV, Run 14 of
[`rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md) (infr `25f3a9b5`,
llama.cpp `7b923e60af`, t/s):

| Shape           |  infr | llama.cpp | infr/llama |
| --------------- | ----: | --------: | ---------: |
| pp2@d0          |   142 |       224 |      0.633 |
| pp4@d0          |   228 |       387 |      0.589 |
| pp8@d0          |   340 |       560 |      0.607 |
| pp16@d0         |   392 |       505 |      0.775 |
| pp8k@d0         | 2,950 |     3,636 |      0.811 |
| pp16k@d0        | 1,913 |     3,251 |      0.588 |
| pp32k@d0        | 1,117 |     2,700 |      0.414 |
| pp512@d16k      | 1,808 |     2,377 |      0.761 |
| pp4k@d16k       | 1,797 |     2,527 |      0.711 |
| pg2048,256@d16k |   804 |       960 |      0.838 |
| pp512@d32k      |   564 |     1,756 |      0.321 |
| pp4k@d32k       | 1,027 |     1,891 |      0.543 |
| pg2048,256@d32k |   407 |       822 |      0.495 |

Short turns at 32k and `tg256@d32k` lag too (the page's lagging table), while
`pp512@d0` is ahead (1.054).

**Diagnosis (2026-12-29):** profiled `pp512@d32768` on RX 7900 XTX (`Vulkan0`)
with `INFR_PROF_OPS=1 INFR_PROF_VRAM=1`:

- **MoE expert paging is the primary bottleneck (~74% of wall time):** at
  `ctx=33536`, all 40/40 MoE expert layers are paged (22,935 expert blocks
  cached in 14.63 GB VRAM, peak driver usage 19,127 MiB of 24,560 MiB), giving
  `401.3 t/s` (~1,275 ms wall time) while total GPU device time is only
  `328.5 ms` (~950 ms spent in host-to-GPU expert paging/stalls).
- **Attention (`hd == 256`) is the #1 GPU op:** `attn_flash_own_bm16_hd256`
  accounts for `115.8 ms` (`35.25%` of GPU time, `11.6 ms` × 10 attention
  layers). On RX 7900 XTX, `attn_flash_own_bm16_hd256` already beats wider
  `BM=32`/`BM=64` tiles and `attn_flash_sg` at `HD_TILE=256` (`oacc[16]` VGPR
  pressure + per-block Q reload).
- **Small-M deep turns (`pp4`/`pp8`/`pp16`) fixed:** lifting `flash_fold` to
  `hd == 256` (`attn_flash_own_fold{,_bm32,_bm16}_hd256`) cut attention time
  2.7×–4.2× on resident `hd == 256` (`Qwen3.5-4B` `pp4@d16k` `138.5 -> 329.8`,
  `pp8@d16k` `336.6 -> 518.9`, `pp16@d16k` `577.6 -> 765.5 t/s`).

- **40/40 MoE paging fit fixed (2026-12-30):** `dense_act_reserve_for_kv` had
  charged a `nonfa_s` score tile even with `attn_flash.hd256` active
  (`Tier::Flash`) and stacked `30x` DeltaNet + `40x` MoE op-local arena scratch
  (`~2.74 GiB` over-reserve at `ubatch 1024`, `ctx 33536`), forcing `ubatch`
  shrinkage or 40/40 paging on 24 GiB cards. Exempting `flash_hd256` no-window
  models from `nonfa_s` and keeping 1-layer op-local `act_arena` scratch keeps
  all 40/40 layers resident at `ubatch 1024` (`0/40` paged) on `Vulkan0`:
  `pp512@d16384` `3454.4 t/s`, `pp512@d32768` `2895.8 t/s`, `pp32768@d0`
  `3865.9 t/s` (`230.9 MiB` reserved vs `201.0 MiB` peak).

**Post-`9ea33e5f5` re-measurement (`59a3a947a`, 2026-12-30):** `infr bench` on
`Vulkan0` (`--config /dev/null`, `-r 3`, `ubatch 1024`, `kv f16`,
`experts paged 0/40`) under `gatr perf`, vs Run 14 `llama.cpp` `7b923e60af`:

| Shape        | Run 14 infr | `59a3a947a` infr | llama.cpp | infr/llama |
| ------------ | ----------: | ---------------: | --------: | ---------: |
| pp2@d0       |         142 |            246.3 |       224 |      1.100 |
| pp4@d0       |         228 |            321.5 |       387 |      0.831 |
| pp8@d0       |         340 |            416.1 |       560 |      0.743 |
| pp16@d0      |         392 |            460.9 |       505 |      0.913 |
| pp512@d0     |       4,210 |          4,305.9 |     3,994 |      1.078 |
| tg128@d0     |         176 |            180.1 |       180 |      1.001 |
| tg256@d32768 |        70.1 |            146.3 |       151 |      0.969 |

- **`pp4@d0` `INFR_PROF_OPS=1` breakdown (`39.8 ms` GPU device time over 3 reps,
  `3,453` dispatches):**
  - #1 `native_idm_q5k_sg2`: `8.0 ms` (`20.07%`, 111 dispatches, `72.0 us/ea`)
  - #2 `native_mmv_mrow_q8_0_m4`: `6.0 ms` (`15.05%`, 390 dispatches,
    `15.4 us/ea`); with `native_mmv_mrow_q8_0_m4_res` (`2.4 ms`, `6.05%`) and
    `native_mmv_mrow_q8_0_o4_m4` (`583.3 us`, `1.47%`), `q8_0` dense/shared
    linear projections total `9.0 ms` (`22.57%`)
  - #3 `native_mmv_idm_q4k`: `5.5 ms` (`13.88%`, 240 dispatches, `23.0 us/ea`);
    combined routed MoE `idm` (`q5k_sg2` + `q4k` + `q6k` `577.1 us`) is
    `14.1 ms` (`35.40%`), with `native_idm_q5k_sg2` ~3.1x slower per dispatch
    than `native_mmv_idm_q4k`
  - Next: `native_gemv_f32_mrow4_v4` (`4.2 ms`, `10.43%`), `deltanet_seq`
    (`2.9 ms`, `7.36%`), `rmsnorm_q8` (`2.1 ms`, `5.30%`), `moe_topk` (`1.9 ms`,
    `4.65%`)
- **`tg256@d32768` `INFR_PROF_OPS=1` breakdown (`INFR_SEAM_REPLAY=0`, 1 rep,
  `1.81 s` GPU device time over `254,976` dispatches, `115.1 t/s` un-replayed vs
  `146.3 t/s` replayed):**
  - #1 `native_q8_0`: `388.5 ms` (`21.50%`, 43,520 dispatches, `8.9 us/ea`);
    with `native_q8_0_res` (`136.5 ms`, `7.56%`, 10,240 dispatches,
    `13.3 us/ea`), `q8_0` dense/shared linear GEMV totals `525.0 ms` (`29.06%`)
  - #2 `attn_decode_hd256_dynac`: `334.4 ms` (`18.51%`, 2,560 dispatches,
    `130.6 us/ea`)
  - Next: `native_idm_q4k` (`166.0 ms`, `9.19%`), `native_gemv_f32_v4`
    (`133.0 ms`, `7.36%`), `lin_vocab_out` (`129.5 ms`, `7.17%`),
    `native_idm_q5k_sg2` (`114.8 ms`, `6.35%`), `deltanet_decode` (`111.9 ms`,
    `6.19%`), `moe_topk` (`80.4 ms`, `4.45%`)

- **Small-M `Q5_K` int8 id-GEMV enabled (2026-12-30):** adding `Q5_K` to
  `small_m_int8_dtype_ok` switches `rows > 1` small-M `Q5_K` expert banks from
  `native_idm_q5k_sg2` (`72.0 us/ea`) to `native_mmv_idm_q5k` (`33.8 us/ea`,
  2.13x faster per dispatch; `3.7 ms` / `13.20%` of `28.4 ms` total GPU device
  time over 3 `pp4@d0` reps). Clean ABBA on `Vulkan0` (`--config /dev/null`,
  `-r 3`, `ubatch 1024`, `kv f16`, `0/40` paged) vs `26cd61f7a` under
  `gatr perf`:
  - `pp2@d0`: `195.23 -> 199.70 t/s` (`+2.29%`)
  - `pp4@d0`: `316.84 -> 326.36 t/s` (`+3.00%`)
  - `pp8@d0`: `460.77 -> 482.50 t/s` (`+4.72%`, `0.862x` of llama.cpp `560`)
  - `pp16@d0`: `527.53 -> 520.89 t/s` (batched MMQ, unchanged path; `1.031x` of
    llama.cpp `505`)
  - `tg128@d0`: `180.26 -> 180.01 t/s` (decode `rows == 1`, unchanged path)

**Remaining open work:** `pp2@d0`, `pp16@d0`, `pp512@d0`, and `tg128@d0` are at
or near llama.cpp, and `tg256@d32768` is within ~3% (0.969x). Close the
remaining short-turn gap (`pp4@d0` 0.843x, `pp8@d0` 0.862x — led by
`native_mmv_mrow_q8_0_m4`, `native_mmv_idm_q4k`/`q5k`, and host dispatch
overhead), finish closing `tg256@d32768` (`native_q8_0` and
`attn_decode_hd256_dynac`), and re-sweep the remaining Run 14 `pp8k..pp32k@d0`,
`@d16k`, and `@d32k` cells in `rx7900xtx-radv.md`.

Reading less of a conversation again after each message is planned in
[conversation-checkpoints](../plan/conversation-checkpoints.md).
