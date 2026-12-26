# DiffusionGemma has no tolerance case

2026-12-23, last updated 2026-12-27.

**Tag:** tests · vulkan · DiffusionGemma

`gpu_tolerance.rs` has no DiffusionGemma model. What stands in the way, read in
the code and not run:

- **No row.** `TABLE` has none for the model, and a row is measured. The
  emulated reference's computed bounds (`GateMode::Emulated`) need none for
  their verdict, but the harness still takes each run's near ties from a row,
  and that mode is otherwise used only under YaRN.
- **No emulated reference of a canvas step.** The Vulkan and Metal graph holds
  the canvas norm and, from step 1, the self-conditioning block
  (`emit_canvas_embed`); the CPU computes both on the host (`ScMode::Host`), so
  `graph_id` differs and `Emulation::check_graph` refuses the run.
- **No forced routing on the canvas.** The runner refuses a `RouteTap` with a
  `DenoiseReq`, so a near-tie expert choice would make the two sides run
  different experts.
- **No phase of its own.** `denoise_forward` sets no `op_phase`, so its
  dispatches file under the frontier step's decode phase, where batched and
  per-token kernels of other data types would read as a mixed phase.
- `forced_run` and the reference cache's `Query` know no denoise step.

**To do:** the [plan](../plan/diffusion-gemma-tolerance.md), on the computed
bounds and with a planted canvas-mask fault. The existing
`gpu_seam_matches_cpu_diffusion_gemma*` tests compare by cosine and top-5
meanwhile.
