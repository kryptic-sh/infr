# Qwen3.6-35B prefill trails llama.cpp on the RX 7900 XTX

2026-12-26, updated 2027-01-02.

**Tag:** vulkan · perf · **Blocked on:** nothing

`Qwen3.6-35B-A3B` `UD-Q4_K_M` under RADV. Most of the gap of Run 14 of
[`rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md) is closed: the experts
no longer page at depth, and turns of 4 to 16 rows take a folded flash build.
What was wrong, the profiles and the figures since are in
[the depth doc](../perf/vulkan-long-context.md#qwen36-35b-a3b-at-depth-on-the-rx-7900-xtx-2026-12-29-and-30).

Open:

- **Short turns:** `pp4@d0` 0.843 and `pp8@d0` 0.862 of llama.cpp. The profile
  is led by `native_mmv_mrow_q8_0_m4` and the routed experts
  (`native_mmv_idm_q4k`, `native_mmv_idm_q5k`), and the host's cost per dispatch
  counts at that length.
- **Decode at depth:** `tg256@d32768` 0.969, led by `native_q8_0` and
  `attn_decode_hd256_dynac`.
- **Sweep the other Run 14 cells again:** `pp8k` to `pp32k` at depth 0, and all
  of `@d16k` and `@d32k`. The device page still shows the figures from before
  the fixes.

Reading less of a conversation again after each message is planned in
[conversation-checkpoints](../plan/conversation-checkpoints.md).
