# Intel Xe1: register spills not yet audited

2026-12-26.

At 32 lanes ANV gives an Xe1 thread 128 registers, and `INTEL_DEBUG=cs` showed
spills in two places. Removing or reducing them gained 6% to 35% in decode
attention (pull request 194, `attn_decode.short_pipeline`, discrete Xe1 on an
Arc A750) and 59% to 82% in deep `pp4` (`attn_mrows.subgroup` = 16, integrated
Xe1).

Open:

- **Discrete Xe1 cards other than the A750 (`0x56a1`) are untimed.** The row
  `intel-xe1-discrete-decode-short-pipeline` covers the class by the owner's
  decision. On each such card: run `attn_decode_builds_match_their_emulation`,
  then `infr bench -p 0 -n 64` on Qwen3-0.6B and Qwen3-1.7B Q4_K_M at depths 0,
  4096, 16384 and 32768, `attn_decode.short_pipeline` `off` against `hd128`
  alternated under `gatr perf`, with `llama-bench` beside.
- The integrated Xe1 (Core i7-1355U) was slower with `hd128` at depth
  (`attn_decode.short_pipeline`, [figures](../kernel-tuning/attention.md)), so
  the row is discrete only; the head-256 short builds were not timed there. Why
  it loses is not known: with `INFR_SEAM_REPLAY=0` at 11,870 tokens the short
  build's profile was level (550 ms against 556 ms over 8 tokens, one run each,
  commit `8de72ce62`, Mesa 26.3.1; the model was not noted), while timed
  replayed decode loses from 16k.
- The single-subgroup four-head decode build (`attn_decode_g4{,_dynac}`) still
  spills; holding half the keys was not enough. The default on discrete Intel
  Xe1 under Mesa ANV is now the two-phase row-split build
  (`attn_decode_g4_rowsplit{,_dynac}`), which compiles with 0:0 spills:fills.
- The 16-lane `attn_mrows` build still has 13 spills and 89 fills.
- Discrete Xe1 has no `attn_mrows` settings: `attn_mrows.subgroup` stays 32.
- No sweep of the other kernels that pin 32 lanes for spills and fills. This
  overlaps "Subgroup widths" in
  [`intel-igpu-performance`](intel-igpu-performance.md), which asks about speed
  by width.

What it would take for the spills: dump the statistics on the integrated Xe1
(Raptor Lake-U) or the A750, then A/B the spilling kernels.
