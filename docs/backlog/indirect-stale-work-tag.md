# An indirect dispatch discards a stale work tag with only a `debug_assert`

2026-12-08.

**Tag:** vulkan · dispatch · **Kind:** defect · **Severity:** low

In a release build a stale tag on an indirect dispatch is dropped by `.take()`
with only a `debug_assert` to flag it. That the dispatch is then uncounted by
the work model is inferred from the `.take()`.

- **Evidence:** the `debug_assert` and `.take()` verified by reading; the effect
  inferred.
- **Proposed test (not written):** a release-profile test that records a tagged
  indirect dispatch and asserts the tag is cleared or an error returned.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.
