# DiffusionGemma has no tolerance case

2026-12-23, last updated 2026-12-30.

**Tag:** tests · vulkan · DiffusionGemma

Slices 1–3 of the DiffusionGemma tolerance-gate setup landed (`69728a5ae`:
`Phase::Denoise`, `RouteTap` `DenoiseReq`, `ScLogits::Supplied`,
`GraphShape::canvas_in_graph`, `DenoiseStep` through `forced_run` / `Query` /
`RefCache` `INFRTRE5`, `GateMode::Emulated` without table rows,
`Planted::CanvasMaskShifted`, and `scripts/score-gate-log.py` support), passing
on the synthetic model on the RX 7900 XTX. Remaining:

- **Real 26B `Q4_K_M` GGUF run on the RX 7900 XTX:** run the computed-bounds
  case (`GateMode::Emulated`, no table row) on the 16,806,810,208-byte GGUF with
  the planted fault (`Planted::CanvasMaskShifted`) failing it, and record what
  the reference of the real model costs in time and memory in
  `docs/testing/gpu-tolerance.md`. Forced steps refuse paged MoE, so verify that
  every expert bank stays resident beside the KV cache and activations on the 24
  GB card.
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
