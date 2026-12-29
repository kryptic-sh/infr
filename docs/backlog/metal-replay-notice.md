# Metal's notice for untimed replays awaits macOS CI execution

2026-12-29.

With `INFR_PROF_OPS=1` and `prof.metal_device_time=flush`, Metal's replay paths
(`replay_tape`, `execute_graph_chain`) call
`infr_core::prof::note_metal_untimed_replay` through `note_flush_replay`.
`infr-core::prof` and `infr-prof-rt` (`UntimedReplayKind::Metal`) carry
Metal-specific wording stating that the recorded token is attributed and the
replayed ones are not, and `MetalBackend::replay_blocker` honors
`INFR_SEAM_REPLAY=0` (`!cfg.kernels.vulkan.replay`) directly.

- **Remaining:** run `flush_replay_logs_metal_notice_once_and_counts_forwards`
  (`crates/infr-metal/src/exec/exec_tests.rs`) on macOS CI / Apple Silicon, then
  delete this item.
