# Metal: command-buffer errors and waits are untested

2026-12-08.

Severity unknown. Needs a Mac or the macOS CI job
([metal-parity-through-ci](../plan/metal-parity-through-ci.md), S4).

`wait_checked` in `crates/infr-metal/src/exec/submit.rs` turns a failed command
buffer into an error. Open:

- **No test** forces a failing command buffer; the code that reads the error
  text has never run.
- **`integrated: false`** rests on an unverified claim that macOS has no compute
  timeout.
- **The waits have no bound**; they were not reviewed for the pattern
  [`bounded-gpu-waits-unverified`](bounded-gpu-waits-unverified.md) records on
  Vulkan.
- In `execute_graph_chain`, a failure after the recording step drops that step's
  id. Whether that is acceptable is open; who decided it, if anyone did, is not
  recorded.
