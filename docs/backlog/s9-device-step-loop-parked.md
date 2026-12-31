# S9 device-resident step loop: parked experiment on `hrdr/s9-device-step-loop`

2027-01-01.

**Tag:** vulkan · DiffusionGemma · performance

Plan slice S9 (`docs/plan/diffusion-gemma-beyond-vulkan.md`) was mid-flight when
the session was paused for a restart. The work in progress is pushed on
`hrdr/s9-device-step-loop` (`0b47b8807`, based on `46a0bd7c0`, so rebase onto
`main` first): a new `crates/infr-core/src/eb_step.rs` (+ tests) and CPU
`eb_step.rs`, a `dg_canvas_step.comp` shader with its recorder
(`crates/infr-vulkan/src/recorder/canvas_step.rs`) and an ignored bench/test
(`crates/infr-vulkan/tests/dg_canvas_step.rs`), the Backend hook and seam wiring
in `infr-llama` (`diffusion.rs`, `seam/runner/denoise.rs`, `sc.rs`), plus a
`docs/backlog/metal-device-step-loop.md` item. Nothing on that branch was built,
gated, measured or reviewed.

Open: finish S9 — the canvas-step/acceptance kernel (256 entries) reproducing
`accept_by_entropy_bound`'s f64 `total_cmp` order exactly on Vulkan (Metal has
no f64: keep acceptance on the host there or find an exact alternative),
speculative enqueue of step s+1 before reading step s's stop flag with the RNG
snapshot/restore on stop, the GPU-loop-vs-host-loop canvas equality test over
every step at a fixed seed (including the draws of the block after a speculative
stop), measurement of the wall-minus-device gap (net ~0 expected), docs and the
#224 update.
