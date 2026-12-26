# `infr serve`: what a request leaves out of its log and gauges

2026-12-26.

- **The deadline warning of a streamed request has no `req`**
  (`arm_deadline_at`), so it cannot be joined to the request's other lines.
- **A request waiting to prepare is not in the `queued` gauge**, which only
  `acquire_slot` raises.
- **A closed preparation queue logs nothing** (`prepare_bounded`), where a
  closed slot queue warns. Nothing in the server closes either today.
- **A completion's prompt is tokenized twice**: by `count_completion_tokens` to
  count it, then by the backend, which takes text.
