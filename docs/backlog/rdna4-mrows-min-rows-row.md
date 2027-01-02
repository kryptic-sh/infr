# An RDNA4 RADV row for `attn_mrows.min_rows = 3`, to judge by the gates

2026-12-14.

On the RX 9060 XT (RADV), 2- to 4-token turns at 16k and 32k ran at 0.40x to
0.70x of llama.cpp. The rows-batched split-K tier serves them once
`attn_mrows.min_rows` admits them. The orchestrator chose 3 (2026-12-14): 2
costs Qwen3-8B 6 to 9% on 2-token turns at depth. Speeds:
`docs/perf/devices/rx9060xt-radv.md` at `14056113a`, "2026-12-14:
`attn_mrows.min_rows`". At d0 and d4096, where `min_kv` gates the tier, the
arms' means differ by -1.4% to +3.8%. A profile of 4-row turns at d8192 on
Qwen3-0.6B (2026-12-14,
`INFR_UBATCH=4 INFR_PROF_OPS=1 infr bench <model> -p 64 -n 0 -d 8192 -r 1`)
reads 171.1 us a dispatch for `attn_partial_mrows_c256_bda` with the row and
277.7 us for `attn_partial_bda` without.

**Not landed:** the row `radv-rdna4-mrows-min-rows` (`attn_mrows.min_rows = 3`,
AMD RDNA4 under Mesa RADV), to be written again with its tuning tests and
snapshot.

**Judged anew.** The rule of 2026-12-14 held it: at 16k, height 4, its
`gpu-float` decode KL was 2.06e-4 against the default's worst of 1.00e-4
(`docs/testing/gpu-tolerance/yarn-and-depth.md`, "The RDNA4 RADV mrows row, ub3
to ub7"). The three accuracy gates have replaced that rule
([engineering rules](../contributing/engineering-rules.md#what-to-work-on)).
First see whether the flash route
([`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md)) makes this row
needless, as it may on AMD Windows
([`amdwin-mrows-row-depth4096`](amdwin-mrows-row-depth4096.md)); if not, take it
through the gates.

**Separate, the Raphael iGPU (RADV):** a partial A/B on Qwen3-0.6B points at 3
there too (`docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`, "2026-12-20").
Owed before a row: `pp4@d32768`, a `pp6` or `pp8` cell, Qwen3-1.7B (and 8B if it
runs), and the same spread. It would be a row for that device, not a default:
the RX 7900 XTX loses on this path (`docs/perf/devices/rx7900xtx-radv.md` at
`f65ba697`, "2026-12-20").

**Next diagnosis on the 9060 XT:** 2-token turns, which 3 does not help
(Qwen3-1.7B pp2 at 16k: 105 against 161 t/s).
