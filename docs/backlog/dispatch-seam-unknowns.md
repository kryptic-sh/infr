# Dispatch-seam questions that were never measured

2026-12-08.

**Tag:** vulkan · metal · macos · dispatch · **Kind:** open questions ·
**Evidence:** none; each is unmeasured, listed so a later session need not
rediscover them

- Whether parallel forwards on one backend corrupt `ForwardClock` (it diffs
  backend-wide atomics; contamination is inferred, unconfirmed). Settled by:
  running two forwards on one backend and comparing the clock's diff against
  each forward's own timestamps.
- The real hang limits on ANV and on other discrete GPUs (`WATCHDOG_NS` is 2 s,
  measured only on RADV, 2.06 s, and AMD Windows TDR). Settled by: the existing
  `crates/infr-vulkan/tests/dispatch_budget_probe.rs` (`INFR_PROBE_ROWS`,
  `INFR_PROBE_PIECES`) run per driver; it deliberately resets the GPU.
- macOS compute timeouts. Settled by: a Metal equivalent of that probe, which
  does not exist yet.
- Decode replay with KV overflow to host on a discrete GPU. Settled by: a replay
  run on a discrete GPU with `INFR_KV_OVERFLOW=1`. Replay records no timestamps,
  so time it with `INFR_PROF_OPS=1` plus `INFR_SEAM_REPLAY=0` (that run takes
  the static walk with the live cap, so its per-op times are a stand-in, summed
  over the segments the replay would use, not replay's frozen-cap submits
  measured directly), or by host timing.
- Whether a 70B decode on an integrated GPU stays under 2 s. A Q4 70B is about
  40 GB and the Raphael boxes have 32 or 64 GB of DDR5. Settled by: timing one
  decode submit against `WATCHDOG_NS` on the 64 GB machine
  (`raphael-radv-ddr5-6000-64gb`, the Linux box), or on the 32 GB one with
  weight streaming.
