# Chained decode has no time bound before the splitter arms

2026-12-08.

**Tag:** vulkan · dispatch · **Kind:** risk · **Severity:** medium

On a device with dispatch cap 0 (discrete), `max_decode_chain` returns
`usize::MAX`, and the default chain of 8 steps goes into one `replay_n` submit.
A step of about 150 ms (slow discrete card, big model, host-spilled KV) makes
that 1.2 s or more. Once the cap arms (non-zero), `RecordedCmd::max_chain` in
`recorder/recorded.rs` reads the live `submit_dispatch_cap` and gives
`(cap / dispatches).max(1)`, and `execute_chain` re-checks it, so the chain
collapses to one step. What stays unbounded is the chain while the cap is still
0, before any forward has armed it.

- **Evidence:** inferred. The main session spot-checked `max_decode_chain`
  returning `usize::MAX` at cap 0, and confirmed on the tree that `max_chain`
  reads the live cap; the 150 ms step is a hypothetical, not a measurement.
- **Proposed test (not written):** a mock cap-0 backend with a measured step
  time; `execute_chain` declines when n times the step exceeds the danger
  threshold (`SUBMIT_DANGER_NS`). Expected to fail today.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.
