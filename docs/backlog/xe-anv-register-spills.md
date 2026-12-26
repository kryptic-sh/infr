# Intel Xe1: register spills not yet audited

2026-12-26.

At 32 lanes ANV gives an Xe1 thread 128 registers, and `INTEL_DEBUG=cs` showed
spills in two places. Removing or reducing them gained 6% to 35% in decode
attention (pull request 194, `attn_decode.short_pipeline`, discrete Xe1 on an
Arc A750) and 59% to 82% in deep `pp4` (`attn_mrows.subgroup` = 16, integrated
Xe1).

Open:

- The integrated Xe1 has the same registers, and the short decode builds were
  not timed there.
- The four-head decode build still spills; holding half the keys was not enough.
- The 16-lane `attn_mrows` build still has 13 spills and 89 fills.
- Discrete Xe1 has no `attn_mrows` settings: `attn_mrows.subgroup` stays 32.
- No sweep of the other kernels that pin 32 lanes for spills and fills. This
  overlaps "Subgroup widths" in
  [`intel-igpu-performance`](intel-igpu-performance.md), which asks about speed
  by width.

What it would take: dump the statistics on the integrated Xe1 (Raptor Lake-U) or
the A750, then A/B the spilling kernels.
