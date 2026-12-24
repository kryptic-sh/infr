# No fuzz targets; the tool-call parser is the first one to write

2026-08-04.

The tree has no `fuzz/` crate, so `cron.yml` has no fuzz job.
`infr_chat::tools::parse_tool_calls` parses model output, which on `infr serve`
anyone who sends a request can steer, and it has hung once on an unbounded
allocation (`{a:[}]}`, fixed in `0aa0661`). `delimiter_soup_always_terminates`
covers every 6-byte body of container punctuation; a fuzzer would also reach the
string, escape and `\u` paths.

To do: a `fuzz/` crate with that target, a job in `cron.yml`, and a choice of
minutes per target per week. Don't add a job that skips when the crate is
missing: it can never fail.
