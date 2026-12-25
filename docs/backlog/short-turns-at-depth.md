# The 2–4-row turns at 32k depth are still behind llama.cpp

2026-12-03.

**Kind:** the rows below the flash tier's floor and the remaining MoE gap are
open.

**What is open**, as recorded in `docs/perf/devices/rx7900xtx-radv.md` at
`7df8e808b` (runs 2, 5 and 9):

- `pp4@d32k` is behind on Qwen3-0.6B (0.857), Qwen3-1.7B (0.905) and 8B `Q6_K`
  (0.61); 8B `Q4_K_M` (1.123) and Qwen3-30B-A3B (1.047) beat llama.cpp at
  `7df8e808b` (run 9).
- `pp2@d32k` is behind on 8B (Q4_K_M 0.786, Q6_K 0.79) and the MoE (0.657); 0.6B
  and 1.7B are ahead (1.405, 1.356).
- At 16k and 32k, both `Qwen3-30B-A3B Q4_K_M` and `Qwen3-8B Q4_K_M` beat
  `llama.cpp` at `7df8e808b` on `pp4`/`pp8`/`pp16` at 1.041–1.963x, leaving
  `pp2` (MoE 0.772/0.657, 8B 0.950/0.786), `tg256@d16k`/`@d32k` (MoE
  0.706/0.648, 8B 1.007/0.828) and `pg2048,256@d16k`/`@d32k` (MoE 0.865/0.776,
  8B 1.057/0.812) as the open gaps at depth; the remaining MoE gap is
  [`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md)'s under RADV where the experts'
  int8 prefill tier stays off.
- The RX 9060 XT under AMD Windows (`docs/perf/devices/rx9060xt-amdwin.md`, runs
  2 and 3): `pp2@d32k` 0.53–0.67× (0.6B 0.53, 1.7B 0.57, 8B Q4_K_M 0.57 on
  2026-12-14; 8B Q6_K 0.67 on 2026-12-08), against the XTX's 0.657–1.405×;
  `pp4@d32k` 0.31–0.43×, against the XTX's 0.61–1.123×.

**Evidence.** The 2- and 4-row cells stay on the split-K partial
(`attn_partial_bda`) because the other routes lose there: the 2026-12-20
`attn_mrows.min_rows` A/B (`docs/perf/devices/rx7900xtx-radv.md` at `f65ba697`,
`12` default against `4`/`3`/`2`) has the batched route at 0.847–0.869 of the
default on `pp4@d32768` for 0.6B and 1.7B (0.956–0.963 for 8B) and `min_rows=2`
at 0.514–0.612 on `pp2@d32768`. The remaining cost is the partial kernel's
per-chunk time. Indirect evidence for it is `a1381780`'s profile (2026-12-03,
Qwen3-1.7B at 8 rows and 32k, before 8 rows moved to flash): 1.5 ms per dispatch
against llama.cpp's 11.7 ms for the same prefill (0.42 ms a layer), in
`docs/perf/vulkan-long-context.md`, "The split-K partial's cost per dispatch at
32k".

**What it would take:** a kernel slice, `attn_partial.comp`'s score and P·V
loops without cooperative matrices, and K/V re-read per chunk on a span far past
the 96 MiB LLC. Profile (b) in [`amdwin-sweep-owed`](amdwin-sweep-owed.md)
(Qwen3-0.6B pp4 at depth 32768, attention against the rest) is owed and says
whether `attn_partial_bda` is the whole gap on the RX 9060 XT too.
