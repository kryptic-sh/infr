# Stuck grammars: the runner path is untested

2026-12-07.

A constrained decode with no legal token ends as `GenStats::grammar_stuck` and a
`500` (confirmed by the owner, 2027-01-02). Open:

- No test reaches the runner's stuck path; no real model or schema is known to
  produce it. `empty_step_outcome` and the CLI plans are tested, the call
  between them only read.
- `compute_mask` errors reach the client as a generic `500`, not as `Stuck`.
