# Per-expert paging on the CPU: what is left

2026-11-16.

`infr_cpu::paged` pages a MoE bank one block per expert, and `Op::MoeFfn` pins
the experts it routes to. Design: docs/internals/disk-streaming.md and
docs/models/deepseek-v4-prefill.md; runs: docs/perf/cpu.md, "DeepSeek V4 prefill
on the CPU".

**Memory accounting**

- The expert pool needs one op's worst case to exist: every expert of all of a
  layer's banks (768 slots, 2.1 GB on V4-Flash). Below that the banks stay
  mapped. Pinning per bank would lower the floor. No budget that small was tried
  on a real file.
- Each concurrent generation on the CPU opens its own resident and arena
  (`SeamModel::with_cpu`), sized at half of what is then left, so two can hold
  three quarters of the memory. Read from the code, not run.
- `cpu_repack_reserve` prices the repack cache at its whole budget; what a paged
  Q4_K MoE model keeps was not measured.
- `cpu_kv_bytes` prices the raw KV cache without the sliding-window ring the CPU
  uses, so it over-prices it. The activation reserve is one constant for every
  model.

**Layer-major prefill order (DeepSeek V4 only)**

- `HOST_LAYER_MAJOR_MIN_ROWS` (256) lies between the two heights measured: 32
  rows (slower) and 1024 (faster). Requests that share the backend stay
  chunk-major, unmeasured. To decide both, on V4-Flash at 12 GB with
  `INFR_PAGER_STATS`: the 1443-token prompt at `--ubatch 256` and `512` in both
  orders (`INFR_LAYER_MAJOR`); then two requests under
  `infr serve --parallel 2`, one decoding while the other prefills, comparing
  the decoder's ms per token.
- Unexplained: the extra non-wait time of the 32-row layer-major runs (16.0
  against 8.8 s), and why the chunk-major run left about 8.5 GB less memory
  available. Buffered reads growing the file cache is the likelier cause of the
  second; not measured.
- The decode warm start counts the last chunk's routing only
  (`PagedWeights::done_keep_share`); counting every chunk was not tried.
- No other family was checked bit for bit in this order. gemma4's layers that
  read another layer's cache need their own argument.

**Not run:** `paging.dram` on the CPU with any real MoE file but V4-Flash
(Qwen3-30B-A3B and ERNIE-4.5-21B-A3B are the candidates).
