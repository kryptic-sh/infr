# Stuck grammars: status codes to confirm, runner path untested

2026-12-07.

**Waiting on the owner:** a constrained decode with no legal token ends as
`GenStats::grammar_stuck` and a `500`. `docs/server.md` calls the codes
provisional. Confirm them, or name others.

Recommendation (not an answer): keep `500`; a schema that cannot be compiled is
already refused with `400`.

**Open, no decision needed:**

- No test reaches the runner's stuck path; no real model or schema is known to
  produce it. `empty_step_outcome` and the CLI plans are tested, the call
  between them only read.
- `compute_mask` errors reach the client as a generic `500`, not as `Stuck`.
- Whether `NonCanonicalEnv` can still get stuck was not run.
