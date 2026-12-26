# Client hang-ups have no outcome of their own in logs or metrics

2026-12-09.

Waiting on the owner.

- A hung-up non-streaming request drops the `run_unary` future: no
  `request done` or `request failed` line, and neither `fold_completion` nor
  `fold_failure` runs.
- A hung-up stream counts as `ok`/`stop` after prefill, as an error during
  prefill, and as `ok`/`length` during a forced tool call.
- A request whose client leaves while it waits to prepare or for a slot, or
  while it is prepared, counts nowhere, streamed or not.

Options:

- **A `cancelled` result** in `infr_requests_total`, with one log line, on both
  paths. Changes a public metric.
- **Leave the metric** and only log the dropped non-streaming request.

Recommendation (not an answer): the `cancelled` result; today the same event
lands under three different ones.
