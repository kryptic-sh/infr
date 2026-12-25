# Update the kryptic.sh infr project page

2026-12-26.

**Tag:** models · **Blocked on:** nothing

Update `kryptic-sh.github.io/content/infr.html` (published at
`kryptic.sh/projects/infr`) to reflect infr's current capabilities:

- Models and formats: EXL3, Bonsai 1-bit/ternary, ERNIE-4.5, LFM3, DeepSeek V3.2
  / V4, TurboQuant KV and paged MoE.
- Performance: the final end-of-wave benchmark numbers from the last
  `infr compare --standard` sweep on each local device, with the device, driver
  and both tools' `t/s` (`docs/perf/devices/`).

The site lives in its own repository, so the edit goes there, not in infr.
