# An RDNA4 RADV row for `attn_mrows.min_rows = 3` waits on its tolerance spread

2026-12-14.

On the RX 9060 XT (RADV), 2- to 4-token turns at 16k and 32k ran at 0.40x to
0.70x of llama.cpp. The rows-batched split-K tier serves them once
`attn_mrows.min_rows` admits them. The orchestrator chose 3 (2026-12-14): 2
costs Qwen3-8B 6 to 9% on 2-token turns at depth. Speeds:
`docs/perf/devices/rx9060xt-radv.md`, "2026-12-14: `attn_mrows.min_rows`".

**Parked:** `radv-rdna4-mrows-min-rows` with its snapshot, test and docs on
`rdna4-linux/mrows-min-rows-3-wip` (`23faec42`), not built since its rebase; the
snapshot hash needs `INFR_TUNING_SNAPSHOT_UPDATE`.

**Blocked on** the owner's rule (c) (`docs/testing/gpu-tolerance.md`, "Gating a
route change at depth"). Measured at 16k, `gpu-float` only, heights 3 to 7: the
row's decode KL at height 4 is 2.06e-4, over the 2.0e-4 bound, and the default's
worst over those heights is 1.00e-4 (same doc, "The RDNA4 RADV mrows row, ub3 to
ub7"). Owed before it can be judged, both arms on one build: heights 2 and the
default, the Int8 and q8-KV runs, and depth 32768. If the default does not reach
2.06e-4 at height 2 or the default height, the row fails.

**Separate, the Raphael iGPU (RADV):** a partial A/B on Qwen3-0.6B points at 3
there too (`docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`, "2026-12-20").
Owed before a row: `pp4@d32768`, a `pp6` or `pp8` cell, Qwen3-1.7B (and 8B if it
runs), and the same spread. It would be a row for that device, not a default:
the RX 7900 XTX loses on this path (`docs/perf/devices/rx7900xtx-radv.md` at
`f65ba697`, "2026-12-20").

**Next diagnosis on the 9060 XT:** 2-token turns, which 3 does not help
(Qwen3-1.7B pp2 at 16k: 105 against 161 t/s).
