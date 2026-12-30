# `AllReduce` re-initializes on every TP and EP forward pass

2026-12-30.

`TensorParallelBackend` and `ExpertParallelBackend` turn `decode_replay` off in
`capabilities()`, so each token compiles a fresh `TpPlan` or `EpPlan`. Calling
`execute` runs `prepare` once per plan, which re-compiles every segment plan and
constructs a fresh `AllReduce::new` (`crates/infr-vulkan/src/tp_allreduce.rs`)
on every forward pass instead of reusing the transport across steps.

- **Evidence (#219, commit `b34efab`, 2× Arc A770, Linux 6.18 `xe`, Mesa 26.2.4
  ANV):** on `Qwen3-1.7B-Q4_K_M` (1 prefill + 97 decode = 98 forwards),
  `tp_p2p = true` logged `p2p import rank1->rank0 rejected` 98 times, and even
  with `tp_p2p = false` / `ep_p2p = false`,
  `tp all-reduce: 2-way, 8192 bytes/boundary — data path: host RAM` ran once per
  ~125 ms. Re-initializing `AllReduce` (~120 ms/tok) throttles TP/EP decode to
  ~8.2 tok/s against 87.41 tok/s on `pipeline = [0, 1]` (single-GPU: 151.54
  tok/s).
- **To do:** cache or reuse `AllReduce` (keyed by boundary byte size, dtype, and
  P2P mode), boundary buffers, and lowered segment plans across forwards on
  `TensorParallelBackend` and `ExpertParallelBackend`, or reuse a static decode
  plan across tokens.
