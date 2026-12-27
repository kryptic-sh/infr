# DiffusionGemma has no tolerance case

2026-12-23, last updated 2026-12-27.

**Tag:** tests · vulkan · DiffusionGemma

`gpu_tolerance.rs` has no DiffusionGemma model. What stands in the way, read in
the code and not run:

- **No row.** `TABLE` has none for the model, and a row is measured. The
  emulated reference's computed bounds (`GateMode::Emulated`) need none for
  their verdict, but the harness still takes each run's near ties from a row,
  and that mode is otherwise used only under YaRN.
- `forced_run` and the reference cache's `Query` know no denoise step.
- **What the card test of the emulated canvas step leaves open**
  (`an_emulated_canvas_step_writes_what_the_card_wrote_op_by_op`, run on the
  Raphael and the RX 7900 XTX): F16-operand and float sum orders, which neither
  card uses there; what fused kernels write between their ops; int8 kernels with
  no declared order, none of which the run has; and most of a declared int8
  order, since no Linear of the model is wider than three blocks: only a lane
  count under four, or another tree over the lanes (a halving one in place of
  the adjacent one), changes a bit. Nor is the emulation's own f16 rounding of
  Q, K and V covered, which slice 3 of the plan relies on: the test allows half
  an f16 step and then feeds the card's rounded value, so an emulation that
  never rounds them passes.

**To do:** the [plan](../plan/diffusion-gemma-tolerance.md), on the computed
bounds and with a planted canvas-mask fault. The existing
`gpu_seam_matches_cpu_diffusion_gemma*` tests compare by cosine and top-5
meanwhile.
