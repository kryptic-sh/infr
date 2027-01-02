# The 2–4-row turns at 32k depth are still behind llama.cpp

2026-12-03.

**Kind:** the rows below the flash tier's floor and the remaining MoE gap are
open.

**What is open**, from `docs/perf/devices/rx7900xtx-radv.md` (infr/llama.cpp;
runs 12 to 15 of 2026-12-26, runs 22 to 24 of 2027-01-02):

- `pp2@d32k`: Qwen3-0.6B 0.765, 1.7B 0.742, 8B Q4_K_M 0.571, Q6_K 0.804,
  Qwen3-30B-A3B 0.661, Qwen3.6-35B-A3B 0.512, ERNIE-4.5-0.3B F16 0.670.
- `pp4@d32k`: 0.6B 0.704, 1.7B 0.802, 8B Q4_K_M 0.826, 35B 0.496, ERNIE 0.665;
  8B Q6_K and 30B are ahead. The three `Q4_K_M` models trail at 8 rows too
  (0.832, 0.837, 0.908). Their runs pause infr between reps; the older ones that
  showed them ahead, and those of the other models here, timed a warm infr
  ([`compare-depth-state`](compare-depth-state.md)).
- At 16k, too (cells and figures in the lagging table of
  [the XTX page](../perf/devices/rx7900xtx-radv.md)): `pp2@d16k` on 0.6B, 1.7B,
  ERNIE, 30B, 35B and 8B (both quants), `pp4@d16k` on 0.6B, 1.7B, 8B Q4_K_M,
  ERNIE and 35B, and `pp8@d16k` on 0.6B, 1.7B and 8B Q4_K_M.
- The long replies are behind too: `tg256@d32k` and `pg2048,256@d32k` on 8B,
  30B, 35B and `tg256@d32k` on ERNIE; `tg256@d16k` and `pg2048,256@d16k` on 30B,
  35B and ERNIE, and `tg256@d16k` on 8B Q6_K. The MoE side is
  [`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md)'s under RADV, where the experts'
  int8 prefill tier stays off.
- The RX 9060 XT under AMD Windows (`docs/perf/devices/rx9060xt-amdwin.md`, runs
  2, 3, 5 and 6): `pp2@d32k` 0.49 to 0.67 (0.6B 0.49 and 8B Q4_K_M 0.55 on
  2027-01-02; 1.7B 0.57 on 2026-12-14; 8B Q6_K 0.67 on 2026-12-08), `pp4@d32k`
  0.30 to 0.43.

**Evidence.** Why 2-row turns stay on the split-K partial (`attn_partial_bda`),
and its cost per dispatch at 32k, are in
[`perf/vulkan-long-context.md`](../perf/vulkan-long-context.md), "The split-K
partial's cost per dispatch at 32k". The remaining cost is the partial kernel's
per-chunk time.

**What it would take:** a kernel slice, `attn_partial.comp`'s score and P·V
loops without cooperative matrices, and K/V re-read per chunk on a span far past
the 96 MiB LLC. Profile (b) in [`amdwin-sweep-owed`](amdwin-sweep-owed.md)
(Qwen3-0.6B pp4 at depth 32768, attention against the rest) is owed and says
whether `attn_partial_bda` is the whole gap on the RX 9060 XT too.

**Also untried:** a flash tile with 128 KV positions at BM 16 or 32 for 2 to 7
rows. Metal's C128 tile gained 12% at 4 rows (pull request 89); `BN=128` was
declined only at BM=64, for shared memory (`docs/perf/vulkan-long-context.md`).
