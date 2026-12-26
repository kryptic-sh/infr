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
- **`attn_combine.comp` recomputes `l` over all `nch` in every lane, and the
  plain builds `mm` too (perf).** The packed builds (`attn_split.combine_fast`)
  take `mm` with a `subgroupMax` over a workgroup that is one subgroup of the
  device's native width. The plain unquantized ones are dispatched without a
  pinned subgroup size, where a subgroup reduce would be wrong on a 16-lane
  device. A reduced `l` is only within tolerance, not byte-identical.
- **Nothing dispatches `qk_norm_rope_interleaved*` outside tests** (checked
  2026-12-27): the adapter reads an interleaved source through `qk_norm_rope`'s
  strides. Remove the shader, its builds, its `Recorder` methods and their
  tests?

Re-read 2026-11-12: none is a clear pure win; each needs GPU byte-identity runs.
The audit's `partial_cmp(..).unwrap()` theme is closed — the last production
sites (CPU MoE routing, `truncated_softmax`, `infr-cpu` `sample_token`) use
`total_cmp`, so a NaN no longer panics the sort. It still ranks first and the
output is still NaN: nothing downstream handles a NaN logit or router score.
