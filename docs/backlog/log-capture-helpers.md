# Tests that capture the log each do it their own way

2026-12-28.

`tracing` caches whether a callsite is enabled for the whole process, so a test
that installs a subscriber for its own thread can miss an event that another
test's thread registered first. #201 met this and shares one subscriber for the
whole test process.

Two helpers still install one per test: `logged` in infr-cli's `test_log.rs`,
and the arrival-log test in infr-server's `stats_tests.rs`. Neither has been
seen to fail. Move both to one shared helper in `infr-testkit`.
