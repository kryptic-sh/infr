# The twin-build error path is only tested in part

2026-12-15.

**Tag:** vulkan · dispatch · **Kind:** coverage gap · **Severity:** low

The `dispatch_base_pipeline` `?` propagation and `work_cut.rs`'s
`self.fail(e); return;` error path are now covered under `TEST_TWIN_BUILD_FAIL`
(`a_failed_dispatch_base_twin_build_at_a_work_cut_fails_the_recording` and
`a_failed_dispatch_base_twin_build_fails_the_forward_and_not_the_next`).

What remains open:

- **Not traced:** the serve-loop consequence of the error.
- **Known behaviour:** after `fail`, `record_dispatch` keeps going to the end of
  the op. Nothing more is submitted (`rollover` checks `self.failed`) and the
  walks give the forward up at the next op, but the twin build is retried per
  cut until then, because failures are not cached.
