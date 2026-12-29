# SmolLM3 record-once replay on Metal

2026-11-13 (trimmed 2026-12-29).

**Tag:** metal · seam

Vulkan now record-once replays SmolLM3's NoPE layers via `store_f16_f16_dyn` /
`store_f16_f16_dyn_bda` (`gpu_seam_smollm3_decode_replays` asserts
`recordings == 1`). What is left:

- **Metal's answer is not run on Metal.** `decode_replay_ready` there is true
  when the tape replays the plan (`replay_capable`) or the static walk takes
  every position from the bound positions buffer
  (`policy::static_walk_live_positions` in `crates/infr-metal/src/policy.rs`, an
  exhaustive `match` over `Op` that is unit-tested on every OS through
  `crates/infr-metal/tests/policy.rs`). The rest (`static_walk_live`,
  `refuse_replay_only`, the `execute_graph` / `execute_graph_chain` checks) was
  cross-linted for `aarch64-apple-darwin` only; no Metal device has executed it.
  The predicate's per-op decisions were read off the walk's arms in `exec.rs`
  (`dynpos` overriding single-row `WriteKv` / `Attention`, `Rope` loading its
  positions per execute, `QkNormRope` reading the bound buffer), not observed on
  a device.
