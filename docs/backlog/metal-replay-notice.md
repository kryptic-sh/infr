# Metal's notice for untimed replays is untested and worded for Vulkan

2026-11-29.

With `INFR_PROF_OPS=1` and `prof.metal_device_time=flush`, Metal's replay paths
(`replay_tape`, `execute_graph_chain`) call
`infr_core::prof::note_untimed_replay` through `note_flush_replay`. It was
written without a Mac.

- **No test** shows that a decode logs the notice once and counts the replayed
  forwards in the exit report. CI's macOS runner can run one.
- **The wording is Vulkan's** ("carries no timestamps"). On Metal the recorded
  token is attributed and the replayed ones are not. A Metal text needs a
  variant in `infr-core`'s `prof` module and in `infr-prof-rt`, since the call
  takes only a count.
- **Not traced:** the notice says `INFR_SEAM_REPLAY=0` times the dispatches. On
  Metal that steers only the runner; whether Metal's own tape is then avoided
  depends on `replay_fp` changing for each token.
