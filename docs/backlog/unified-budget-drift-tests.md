# VRAM tests on the Xe1 still read a system-wide budget as the process's own

2026-12-13.

**Tag:** vulkan · tests · flaky · Intel Xe1

On a unified-memory device the live `VK_EXT_memory_budget` figure is
system-wide: on the Xe1 (`Vulkan0`, Mesa ANV 26.3.1) it moved 1 to 12 MiB in 2 s
with nothing allocating, and 13 to 28 MiB across a weight load, in both
directions. `clamped_kv_commits_no_more_than_its_buffers_price` stopped reading
it for the KV commitment (it reads the process's heap usage now), but other
max_vram tests still depend on a budget-derived figure and flake on the Xe1 for
that reason:

- **`auto_ctx_before_the_load_is_the_ctx_after_it`.** Failed in 2 of 5 runs of
  the max_vram and vram_fill suites on the Xe1 on 2026-12-13, both straight
  after other heavy jobs; it passed alone twice and in the next 3 suite runs.
  The failure text is still not captured.
- **The clamped tests (`clamped_default_ctx_allocates_its_estimate`,
  `clamped_kv_commits_no_more_than_its_buffers_price`) under churn larger than
  `ROOM_MARGIN`.** The probe no longer re-runs its own room, and the sweep's
  other rooms start `ROOM_MARGIN` above it, but a run is still refused when the
  system-wide reading rises within it.

The runs behind these cases (the quiet-machine and churn reps, the budget moves
and the retries) are recorded in `docs/kernel-tuning.md`, after the MX550's
`a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` record.

Needs: the failure text of the `auto_ctx` case (run the suite with
`--no-capture` right after a heavy job), then either a process-own measure (heap
usage, as the clamped test now uses) or a room that leaves the run margin
against drift. Not a defect in the fit or the allocator: no case showed the
process committing more than priced.
