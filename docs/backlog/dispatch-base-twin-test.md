# The twin-build error path is only tested in part

2026-12-15.

**Tag:** vulkan · dispatch · **Kind:** coverage gap · **Severity:** low

`dispatch_base_pipeline` returns `Err` now instead of panicking, but the test
covers only `twin_pipeline`, the pure mapping of the build result. Neither the
`?` in `dispatch_base_pipeline` nor `work_cut.rs`'s `self.fail(e); return;` is
exercised: reverting either to a panic leaves every test green.

- **Proposed test (not written):** force the twin build to fail and assert the
  forward returns an `Err`. It needs a fault-injection seam or a GPU; no
  production hook was added for it.
- **Not traced:** the serve-loop consequence of the error.
- **Known behaviour:** after `fail`, `record_dispatch` keeps going to the end of
  the op. Nothing more is submitted (`rollover` checks `self.failed`) and the
  walks give the forward up at the next op, but the twin build is retried per
  cut until then, because failures are not cached.
