# Spill/rung-pin follow-ups and AMD Windows Raphael rows after `INFR_VRAM_LIMIT` streaming

2026-12-02.

**Kind:** MoE and dense streaming at the default context are fixed
(`docs/config.md`, `kernels.vulkan.max_vram`;
`docs/internals/disk-streaming.md`, "3.8 Placement"); the tests that cite this
id are in `crates/infr-llama/src/seam/model/max_vram_tests/`. Open: the two
minor follow-ups below and the AMD Windows driver's Raphael rows (the streaming
fix is measured under RADV only).

- **A `StreamedLayers` retake that reaches `Spill` is priced optimistically.**
  It prices the streamed footprint, but dense placement tries its resident-spill
  rung first and its residency predicate is weaker than the fit's (it omits the
  staging, the reserve and the arena rounding), so placement can still keep the
  weights resident. The post-load re-clamp re-checks against the measured room
  and refuses before any KV buffer is allocated, so the cost is a wasted weight
  load, never a wrong session.
- **The fit's rung pin pre-empts the residency sweeps' chunk.** A session that
  placement could otherwise keep resident at a taller chunk now runs at the
  fit's rung; a shorter rung is always admissible, so this is throughput, not
  correctness. Related: a context admitted by the _resident_ fit can still end
  paged when the arena-floor rounding is the deciding byte — narrow and safe in
  the same direction, the paged footprint being smaller.
