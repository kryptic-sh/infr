# Tensor parallel on two GPUs: test run and KV checkpoints left

2026-08-01, updated 2026-12-30.

On 2× Arc A770 (Linux 6.18 `xe`, Mesa 26.2.4 ANV, commit `b34efab`, #219),
`pipeline = [0, 1]` and `tensor_parallel = [0, 1]` both produced output
byte-identical to single-GPU on `Qwen3-1.7B-Q4_K_M`.

Still open:

- Run `tensor_parallel_matches_single_device`
  (`crates/infr-llama/tests/cpu_backend/multi_gpu.rs`) on a two-GPU machine and
  check in the output that it did not skip (the 2026-11-13 Windows pass did not
  record whether it executed or returned early).
- Exercise the multi-GPU KV checkpoints (`copy_buffer` / `copy_kv_prefix` for
  MTP when `mtp_enabled() == true` and `SpecChat` recurrent rollback): unit
  tests cover byte counts, while the multi-GPU runtime path itself has never
  run.
- Compare decode replay and GPU sampling under `multi.pipeline`,
  `multi.tensor_parallel` and `multi.expert_parallel` on two real GPUs, token
  for token, with the static path that embeds and samples on the host. Both were
  turned back on for these modes on 2026-12-30, after the run above.
