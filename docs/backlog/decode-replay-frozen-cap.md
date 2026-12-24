# A recorded decode replay keeps its segmentation after the dispatch cap ratchets

2026-12-08.

**Tag:** vulkan · dispatch · **Kind:** defect · **Severity:** medium

A decode replay (`record_decode_replay`) fixes its segmentation at record time,
and replay never calls `observe_forward`. When the cap later ratchets down
(`next_submit_cap`), the already recorded replay keeps the old cut points, so a
single recorded step keeps whatever time bound it was cut to at record time,
also once [`chained-decode-unbounded`](chained-decode-unbounded.md)'s chain
collapses to that one step.

- **Evidence:** verified by reading; not run.
- **Proposed test (not written):** record a replay, feed `observe_forward` a
  slow sample, assert the next replay is re-segmented or the recording is
  dropped. Expected to fail today.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.
