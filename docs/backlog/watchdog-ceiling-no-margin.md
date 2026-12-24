# `floor_submit_ceiling_ns(false)` is `WATCHDOG_NS` with no margin

2026-12-08.

**Tag:** vulkan · dispatch · **Kind:** risk · **Severity:** low to medium

On devices not flagged reset-prone the submit ceiling equals the 2 s
`WATCHDOG_NS`. The doc of `floor_submit_ceiling_ns` makes the zero margin
deliberate, and the ceiling only feeds `max_prior_gain`. Only the 2.06 s
integrated-GPU figure is backed in `infr-core/src/backend/submit.rs`; the AMD
Windows TDR value is unverified here.

- **Evidence:** documented; the severity is a judgement.
- **Proposed test (not written):** a unit test that the ceiling for a
  non-reset-prone device is below `WATCHDOG_NS`; expected to fail today, and
  whether that margin is wanted is the owner's call.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.
