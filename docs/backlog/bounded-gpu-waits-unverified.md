# What the bounded GPU waits did not verify

2026-11-18.

**Tag:** vulkan · tests · **Kind:** coverage gaps

- **Dropped work is detected on one kind of submit only.** After a watchdog
  reset AMD's Windows driver signals the fence of work it threw away
  (`internals/dispatch.md` section 0c). The backend catches that by the
  segment's closing timestamp (`recorder::pending::account_segment`), which
  exists only on a forward segment from a non-persistent recorder
  (`Recorder::finish`, `PendingSegment::wait`) on a queue that writes timestamps
  (`segment_ts_period`). NOT checked: `RecordedCmd::replay` and `replay_n`
  (every replayed decode token and the chained decode: persistent recorders
  carry no timestamps), `one_shot` (uploads, downloads through staging, fills,
  probes), the weight staging ring, the tensor-parallel copies, and every submit
  on a queue without timestamps. After such a wait returns, the decode reads its
  logits from mapped memory, so a reset during a replay can hand back wrong
  logits; the lost device is reported only by the next submit (in every harness
  run of section 0c the next submit did report it). That error now also lists
  the last forward segments submitted, with their GPU times
  (`gpu_wait::RecentSegment`), so the forward that was cut can be told from it;
  it still cannot say that a decode replay was the one. A general detector was
  considered and not built: a completion marker the last command of every submit
  writes (the host clears a mapped word before the submit and checks it after
  the fence) would cover every path, at a transfer write and a barrier per
  submit, and on the persistent replays the value must change per replay, which
  the recorded command buffer cannot do without re-recording or a host-side
  reset per token. Worth doing with a decode A/B to show its cost; until then
  this is the gap.
- **The bounded fence wait costs decode about 7.5 µs per token on the XTX and
  about 80 to 150 µs on the integrated GPU (two A/Bs).** Why the integrated GPU
  pays ten to twenty times more per token is not known. The measurement and the
  variants tried are in `docs/internals/dispatch.md`, "What the bounded waits
  cost decode". Alternatives for later:
  - `vkQueueWaitIdle` for the decode replay only, bounded from outside: a
    watchdog thread that, past the bound, reports the stuck submit and ends the
    process (the waiting thread cannot be released).
  - One watchdog for every wait: each wait stores a deadline in an atomic before
    it blocks in `vkQueueWaitIdle` and clears it after, and one monitor thread
    wakes about once a second and ends the process with the report when a
    deadline has passed. The same failure mode as the first, cheaper and simpler
    than two wait styles.
  - Not an option: bounding only every Nth token, because the others stay
    unbounded.

- **The missing-closing-timestamp check has no automated test.** It fired on
  real hardware in the three production runs of `internals/dispatch.md` section
  0c (`infr bench` on `Vulkan1`), never in the harness runs, where the next
  submit reported the lost device first; nothing forces a fence to signal
  without its work. The queries are reset from the host at creation
  (`hostQueryReset`, enabled where offered: both GPUs here), so a dropped
  command buffer leaves them reliably unavailable; without that feature they are
  reset inside the command buffer, and a dropped buffer leaves them undefined.
  The timeout path has a forced test
  (`gpu_wait::tests::gpu_wait_timeout_poisons_the_backend_and_drops_cleanly`; on
  2026-11-18 it failed with the bound replaced by `u64::MAX`, "a 1 ms bound must
  time out", and passed with it restored); the lost-device path only the real
  reproduction.
- **`infr serve` with a poisoned backend was read, not run.** A request fails
  with the error (500, or the stream's error frame) and so does every later one
  on that model, as a lost device already did; the server keeps running, so
  other models it hosts stay usable and an operator restarts it. `/health` now
  answers 503 once a backend is poisoned (tested with a stub generator; the real
  poisoning needs a GPU, so no test poisons a device and asserts `/health` —
  `gpu_wait_timeout_poisons_the_backend_and_drops_cleanly` could be extended to
  read `infr_vulkan::any_backend_poisoned()`). That flag is never reset, so a
  GPU test that asserts it must run in its own process, or gain a `#[cfg(test)]`
  reset first. Verified by reading; not run.
- **Teardown after a timeout leaks the device** (`VulkanShared::drop` skips
  every destroy once poisoned). Process exit was checked on Windows (the
  reproduction exits and `infr devices` lists both GPUs afterwards); a
  long-lived embedder that recreates backends after a failure would keep the
  leaked one.

Known issue:
[A watchdog reset signals the fence and drops the work](../known-issues.md#a-watchdog-reset-signals-the-fence-and-drops-the-work).
