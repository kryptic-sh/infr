# What the paged early-submit slice found and left

2026-11-14.

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding `paging.early_submit_dispatches` (`EarlySubmit` in
`adapter/exec.rs`); the measurements are in `docs/internals/disk-streaming.md`,
"The paged MoE decode step".

- **The splitter undercounts a paged forward's dispatches.** `execute_static`
  adds to `submitted_dispatches` only the segments its own cut submits and the
  last one; segments submitted by the paged MoE path (`rotate_stream`,
  `sync_stream`) and by dense staging rotations are not counted, while their GPU
  time is in `ForwardClock`'s sum. `submit_cap_from_measurement` therefore sees
  more GPU time per dispatch than there was and, once armed, picks a smaller cap
  than it should: the safe direction, but the cap on a paged iGPU forward is
  tighter than measured. Read in code, not measured. Fix: carry a dispatch count
  on `PagedStream` and add it.
- **The early cadence costs ERNIE-4.5-21B-A3B about 1.5% on the router-readback
  path with nothing evicting** (`paging.cache=20g`, `-p 0 -d 0`: 141.6, 141.5 →
  139.8, 139.1 t/s, interleaved). Qwen3-30B-A3B gains on the same path (116.1,
  117.5 → 120.5, 120.3). That configuration needs a decode with no prefill (a
  prefill of 48 or more tokens makes every layer resident at that budget and
  takes the inline path), so it was left; a cadence that does not restart after
  a drain is the obvious variant to measure.
- **`seed_barrier` at an early cut is held only by synchronization validation.**
  Removing it left `paged_early_submit` and its bit-identity checks green on the
  RX 7900 XTX under the AMD Windows driver (three runs) and, for the resident
  cut, on the Raphael integrated GPU under RADV (once), where the validation
  layer did report `SYNC-HAZARD`s. The barrier stays (it is what the Vulkan spec
  requires); no test run by default proves it.
- **Paged decode with no prefill at `paging.cache=4g` is far below the same
  budget after a prefill** (Qwen3-30B-A3B 50-52 t/s at `-d 0` against 82 at
  `-d 365`). Not investigated. A guess, unchecked: the host tier starts empty,
  so the decode reads its misses from disk until it fills.
