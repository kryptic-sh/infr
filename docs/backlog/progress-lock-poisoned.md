# A failed terminal write poisons the progress lock

2027-01-02.

indicatif 0.17.11's `MultiProgress::suspend` unwraps its clear and redraw of the
bars while it holds the group's write lock, so a failed write to a terminal
panics and poisons that lock. Every progress display shares one group
(`infr_core::progress::Screen`), so the next bar or status line panics as well,
a model load's included. Where that happens in a `Drop` during an unwind (the
weight scopes call `progress::retire`), the process aborts and skips the GPU
teardown.

Not new: pulls already printed through `suspend`. Only `infr compare --sweep`
goes on after a failed pull. Neither a failing terminal write nor the abort has
been reproduced; this is read from indicatif's source.

Options:

- Draw through a `TermLike` of our own that drops write errors. It needs
  `console` as a direct dependency (already in `Cargo.lock` through indicatif),
  which is the owner's decision.
- Stop calling `suspend` (`progress::status_line` and the hub's calls), which
  lets a redraw land between a line and the bars.
