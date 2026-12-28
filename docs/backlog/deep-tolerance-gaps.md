# What the deep-context tolerance check leaves

2026-12-01.

**Kind:** accuracy gaps at depth, coverage gaps. The check is
`gpu_deep_tolerance_*` (`docs/testing/gpu-tolerance/yarn-and-depth.md`, "At
depth"); its rows are `tolerance::DEEP_TABLE`.

- **Accuracy gaps at depth: every limit of a deep row looser than the same
  model's short row** (its steady bound), measured at `f67c4ced` plus the deep
  case (`83f34846`, 2026-12-01). "Measured past" means the worst value at 16K is
  itself outside the short bound; "margin only" means it is inside, and only the
  rule's margin puts the deep bound past the short one. Each that is measured
  past grows with the depth of the cache, where agents run, so it is a defect to
  investigate, not a cost to keep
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
    Margin only: mean, cosine and logit deviation.
  - **Qwen3-0.6B Int8.** Margin only, the cosine.
  - **Qwen3.5-0.8B Float.** KL measured past (RX 7900 XTX at its defaults,
    `gpu-float`, prefill). Margin only: mean, logit deviation and the rank (1 at
    an exact tie). Without the cooperative matrices, and on the iGPU, the same
    runs measure below 1e-6, so the distance is the cooperative-matrix f16
    prefill path's at depth.
  - Every other limit of every deep row is at or inside the short row's.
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
- **Owed: the deep case at 16384 with `INFR_TOL_DEEP_EMULATE=1`.** The S9 floor,
  the Kahan removal (`6db877cb`), keeping the non-flash attention scores in f32
  (`bf49abc7`, 2026-12-17) and the chunked-prefill emulation (`1f858fd2`,
  2026-12-20) have landed since the distances above were measured. Run since:
  `gpu_deep_tolerance_qwen3` with it at `INFR_TOL_DEPTH=4096` on Intel Xe1
  (`docs/kernel-tuning.md`); and, without it, on the RX 7900 XTX
  (`docs/perf/devices/rx7900xtx-radv.md` at `f65ba697`)
  `gpu_deep_tolerance_qwen35` passing at `5.123e-4` against `1.3e-3`, down from
  `1.3912e-3` on `main`, in "2026-12-17: nonfa f32 scores A/B (Qwen3.5-0.8B)",
  and `gpu_deep_tolerance_*` passing in "2026-12-17: `attn_flash.gqa_fold` A/B"
  (tree `d05d32ad`).
- **Not covered by the deep case**: Qwen3-1.7B, Llama-3.2-1B, LFM3, ERNIE and
  every MoE model (no deep rows); the int8 kernels at `SMALL_UBATCH` and the
  static per-token decode (`deep_runs_for` leaves them out as running the same
  attention); the greedy check at depth (chained and replayed decode reading a
  deep cache), which the deep verdict reports as not exercised; 8K and 32K,
  which `INFR_TOL_DEPTH` measures and no row holds (Qwen3-0.6B at 32K on the RX
  7900 XTX is over them:
  [`qwen3-deep-int8-kl-mean`](qwen3-deep-int8-kl-mean.md)).
