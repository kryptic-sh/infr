# What the deep-context tolerance check leaves

2026-12-01.

**Kind:** accuracy gaps at depth, coverage gaps. The check is
`gpu_deep_tolerance_*` (`docs/testing/gpu-tolerance/yarn-and-depth.md`, "At
depth"); its rows are `tolerance::DEEP_TABLE`.

- **Accuracy gaps at depth: what a deep row lets past the same model's short
  row** (its steady bound), measured at `f67c4ced` plus the deep case
  (`83f34846`, 2026-12-01). "Measured past" means the worst value at 16K is
  itself outside the short bound. Limits that only the rule's margin puts past
  the short ones are not listed: they go with the rows, once one computed limit
  holds at every depth ([computed-limits](../plan/computed-limits.md) step 4).
  Each that is measured past grows with the depth of the cache, where agents
  run, so it is a defect to investigate, not a cost to keep
  ([`long-context-priority`](long-context-priority.md),
  [`long-context-prefill-audit`](long-context-prefill-audit.md), whose item 1 is
  the q8 cache's dequant prepass):
  - **Qwen3-0.6B KvQ8 (`gpu-kv-q8-float`)**, the largest: KL, cosine, logit
    deviation and mean (3.19e-3, short 2.5e-3) all measured past (the figures
    are in "At depth" and the `DEEP_TABLE` comment). On the RX 7900 XTX at its
    defaults, decode, the KL is 3.25e-2. The reference runs the same q8 cache,
    so this is the GPU's q8 path (the f16 dequant prepass and f16 attention)
    drifting from the CPU's with depth. The q8 cache is what a user sets
    (`INFR_KV_TYPE_K/V=q8_0`) to fit a long context; the engine no longer turns
    it on by itself.
  - **Qwen3-0.6B Float.** KL measured past (RX 7900 XTX at its defaults,
    `gpu-float-ub32`, decode; without its cooperative matrices at most 6.4e-5).
  - **Qwen3.5-0.8B Float.** KL measured past (RX 7900 XTX at its defaults,
    `gpu-float`, prefill); since the f32 scores of `bf49abc7`,
    `gpu_deep_tolerance_qwen35` passes there at 5.123e-4 against 1.3e-3, down
    from 1.3912e-3 (`f65ba697`). Without the cooperative matrices, and on the
    iGPU, the same runs measure below 1e-6, so the distance is the
    cooperative-matrix f16 prefill path's at depth.
- **Not measured for the deep rows**: forced wave64, the tuning rows off, and
  RDNA4 at the default chunk height (the RX 9060 XT's depth-16384 runs are
  Qwen3-0.6B at forced chunk heights: Int8, Float and KvQ8 at ub4 under the AMD
  Windows driver, and Float at ub3 to ub7 (plus Int8 at ub4) under RADV, both in
  "At depth"; no gemma-3 or Qwen3.5 run). The rows were set on the Windows box's
  two AMD GPUs; the later RADV, Intel Xe1 and MX550 runs are in "At depth".
- **The Raphael iGPU under RADV (2026-12-02): KvQ8 and gemma-3 owed.**
  Qwen3-0.6B on `Vulkan1` ran Float (recorded in "At depth", "Recorded
  2026-12-01 and 2026-12-02"). The run was stopped at 50 minutes during the KvQ8
  configuration (the second of three per model), so that leg and gemma-3 are
  still owed there; the CPU reference alone takes about 6 minutes per
  configuration on this box's 32 threads, and the iGPU's 2 CUs dominate the
  rest.
- **The Intel laptop's host RAM now blocks most of the deep case (2026-12-14).**
  The runs are in "At depth", "Recorded 2026-12-14". This laptop is the only box
  with these two GPUs, so nothing else can run those cells. **Two ways to close
  it:** more RAM in the laptop, or a lower host peak for the deep gate's CPU
  reference: an f16 or streamed reference KV (the reference's numerics would
  change, so it needs its own accuracy argument), or computing the reference
  first and freeing it before the device run on the integrated GPU, so the two
  are not counted together. Not measured: the real peak against the estimate
  (`docs/testing/gpu-tolerance/yarn-and-depth.md`, "At depth").
- **Owed: the deep case with the emulated reference**, step 4 of
  [computed-limits](../plan/computed-limits.md). The S9 floor, the Kahan removal
  (`6db877cb`), the f32 scores of the non-flash attention (`bf49abc7`) and the
  chunked-prefill emulation (`1f858fd2`) landed after the distances above were
  measured.
- **Not covered by the deep case**: Qwen3-1.7B, Llama-3.2-1B, LFM3, ERNIE and
  every MoE model (no deep rows); the int8 kernels at `SMALL_UBATCH` and the
  static per-token decode (`deep_runs_for` leaves them out as running the same
  attention); the greedy check at depth (chained and replayed decode reading a
  deep cache), which the deep verdict reports as not exercised; and 8K and 32K,
  which run only when `INFR_TOL_DEPTH` asks for them.
