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

**Remaining open work:** re-sweep `pp32k@d0`, `d16k`, `d32k`, short turns
(`pp2..pp16@d0`), and `tg256@d32k` on a quiet box, and close any remaining gap
on short turns and `tg256@d32k`.
