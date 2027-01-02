# DiffusionGemma's real-file tolerance case fails on RADV

2026-12-23, last updated 2026-12-31.

**Tag:** tests · vulkan · DiffusionGemma

Slices 1–3 of the DiffusionGemma tolerance-gate setup landed (`69728a5ae`:
`Phase::Denoise`, `RouteTap` `DenoiseReq`, `ScLogits::Supplied`,
`GraphShape::canvas_in_graph`, `DenoiseStep` through `forced_run` / `Query` /
`RefCache`, `GateMode::Emulated` without table rows,
`Planted::CanvasMaskShifted`, and `scripts/score-gate-log.py` support), passing
on the synthetic model on the RX 7900 XTX. Remaining:

- **Real 26B `Q4_K_M` GGUF run on the RX 7900 XTX fails on RADV:** run
  2026-12-31 on the RX 7900 XTX (RADV 26.3.3, `INFR_DEV=Vulkan0`,
  `INFR_TOL_REFCACHE=on`) on `eeb294dba`, the computed-bounds case
  (`GateMode::Emulated`, no table row) failed its checks in both configurations:
  `mixed Linear data types` in every prefill and denoise (`gpu` Int8:
  F16-operand dense warp kernels beside Int8/b32 MoE kernels; `gpu-float`: F32
  `native_gemm_fma_wide_f16_t64`/`native_idm_*` beside F16-operand kernels),
  `gpu` prompt 1 denoise `kl_max 3.7485e-1` over `2.1106e-1`, prompt 2 prefill a
  top-1 disagreement at position 172 (1.602 nats over the 1.50-nat margin) and
  routing misses over the `3.906e-3` near tie, `gpu-float` prompt 1 denoise
  `kl_mean 2.6030e-4` over `2.4478e-4` and a routing miss at `2.422e-3` over the
  `1.953e-3` near tie. The gate's watchdog (`GATE_TIMEOUT`, 20 minutes) then
  stopped the test at 3524 s of wall time (2324 s of CPU-reference compute
  excused) while it computed `gpu-float` prompt 2's emulated references. The
  emulated reference is slow and large: the stored entries took 65–155 s and
  1.1–1.3 GB each. The synthetic case
  (`gpu_seam_tolerance_synthetic_diffusion_gemma`) and
  `synthetic_diffusion_gemma_emulated_gate_and_refcache_query` pass on the card;
  the model ran with its expert banks resident on the 24 GB card. What is left:
  the failures above (mixed phases, the KL and top-1 bounds, routing), the
  planted-fault (`Planted::CanvasMaskShifted`) run, and the reference's time and
  memory record in `docs/testing/gpu-tolerance.md`. Found and recorded by
  [diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md) S3.
- **What the card test of the emulated canvas step leaves open**
  (`an_emulated_canvas_step_writes_what_the_card_wrote_op_by_op`, run on the
  Raphael and the RX 7900 XTX): F16-operand and float sum orders, which neither
  card uses there; what fused kernels write between their ops; int8 kernels with
  no declared order, none of which the run has; and most of a declared int8
  order, since no Linear of the model is wider than three blocks: only a lane
  count under four, or another tree over the lanes (a halving one in place of
  the adjacent one), changes a bit. Nor is the emulation's own f16 rounding of
  Q, K and V covered: the test allows half an f16 step and then feeds the card's
  rounded value, so an emulation that never rounds them passes.

The existing `gpu_seam_matches_cpu_diffusion_gemma*` tests compare by cosine and
top-5 meanwhile.
