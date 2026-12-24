# The fp32 decode of a streamed model is unmeasured past 4k

2026-12-23.

A streamed `Q4_K`/`Q6_K` model now decodes on `gemv.kq_warp`, not the int8 GEMV
("give streamed weights the fp32 GEMVs", 2026-12-23). On the MX550 Qwen3-1.7B
Q4_K_M with every block held (`INFR_CACHE=1g`) went from 66.2 to 64.7 t/s at
`tg128@d0`, accepted for the accuracy, and did not lose at `tg64@d4096`
(`docs/perf/devices/mx550.md`). Open, for the speed round: the same A/B at depth
16384 and 32768, where the card has room, and where the 2% comes from.
