# Metal's DiffusionGemma canvas step stays on the host

2026-12-31.

**Tag:** perf · metal · DiffusionGemma

Vulkan's DiffusionGemma entropy-bound step loop runs its acceptance, renoise
choice, canvas update and stop test in `dg_canvas_step.comp`
(`Backend::device_canvas_step` / `Backend::canvas_step`), so a step's logits
never leave the device and the next step can be enqueued before the host reads
this one's stop flag (S9 of
[diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md);
arithmetic in
[device-memory-submit](../kernel-tuning/device-memory-submit.md#diffusiongemma-canvas-step-kernel-dg_canvas_step)).

The kernel's cumulative entropy bound sums in f64 with the host's own operation
sequence, which is what reproduces `infr_core::eb_step`'s reference exactly.
Metal has no f64, so `MetalBackend` answers `Backend::device_canvas_step` false
and the session keeps the host loop: correct (the same reference), and the
canvas ids, argmax, accepted mask and state words cross the bus every step.

Open:

- **Either an exact alternative for the f64 bound** — the bound compares an
  exclusive prefix sum of at most 256 f32 entropies against one f32 bound, so a
  compensated (two-sum) accumulator, a fixed-point accumulation of the f32
  significands, or an integer key sort plus an exact rational prefix would have
  to be shown to agree with the double accumulation on every boundary case the
  reference hits (the `(cum + e) - e` form, not `cum <= bound`) — **or** an MSL
  step kernel that keeps the acceptance on the host and still overlaps the
  forward, which recovers part of what the device loop gains and none of the
  host round trip for the stop flag.
- **No test yet:** an MSL kernel cannot be exercised without a Mac
  ([metal-diffusion-gemma-unvalidated](metal-diffusion-gemma-unvalidated.md));
  the CPU emulation covers the loop's plumbing only
  (`the_device_step_loop_matches_the_host_loop_step_for_step`).
- **Multi-GPU Vulkan:** `tp`, `ep` and `pipeline` wrappers do not forward the
  hook, so those sessions run the host loop too; forwarding it would need the
  canvas and the state to be replicated per rank.
