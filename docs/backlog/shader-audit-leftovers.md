# The codebase audit's deferred findings

2026-07-21.

**Tag:** audit · **Blocked on:** each is a deliberate deferral, not a blocker

The 2026-07-21 module-by-module audit (`docs/audit.md`, deleted 2026-11-10 —
`git log -- docs/audit.md` has it) closed 153 of 157 findings. These are what is
left of the deferred ones, each because the fix risks the byte-identity goldens
or is a mass migration out of proportion to the defect:

- **A failed `device.llc_bytes` sweep is kept for the process.** `llc.rs` stores
  "unmeasured" once. A retry belongs at the start of a reply, which needs a call
  from the session: the adapter cannot see that point. It only matters on a
  device with a ladder value and no figure yet (Intel Xe1, MX550), until one
  sweep succeeds and is on disk.
- **`attn_combine.comp` recomputes `mm` / `l` over all `nch` in every lane
  (perf).** Deferred because it is dispatched without a pinned subgroup size (a
  subgroup reduce would be wrong on a 16-lane device without
  `requiredSubgroupSize = 32`) and the `l` reduce is only within-tolerance
  rather than byte-identical.
- **`qk_norm_rope` vs `_interleaved`** look duplicated but differ in
  push-constant and binding layouts (`kcap` + the SWA ring modulo). Folding them
  means reconciling those structs and the `build/shaders/` compile list, for a
  DRY gain.

Re-read 2026-11-12: none is a clear pure win; each needs GPU byte-identity runs.
The audit's `partial_cmp(..).unwrap()` theme is closed — the last production
sites (CPU MoE routing, `truncated_softmax`, `infr-cpu` `sample_token`) use
`total_cmp`, so a NaN no longer panics the sort. It still ranks first and the
output is still NaN: nothing downstream handles a NaN logit or router score.
