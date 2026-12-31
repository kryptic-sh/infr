# S8 canvas attention tiles: parked experiment on `hrdr/s8-canvas-attn-tiles`

2026-12-31.

**Tag:** vulkan · DiffusionGemma · performance

Plan slice S8 (`docs/plan/diffusion-gemma-beyond-vulkan.md`) was mid-flight when
the session ended. The work in progress is pushed on `hrdr/s8-canvas-attn-tiles`
(`0968b0807`, based on `f88fbaab0`, so rebase onto `main` first): a tiled
`attn_nc_fa` canvas kernel behind a new tuning family in
`crates/infr-vulkan/src/tuning/families/attention.rs`, the shader/build/kernel
wiring, a recorder change, recorder and kernel tests, a new
`seam_op_parity/attention` canvas-mask case, and `measurements_on_request`
entries. Nothing on that branch was built, gated, measured or reviewed.

Open: build and measure at kv 264, 1024 and 4096 on the RX 7900 XTX (RADV),
decide the tile shape and the kv-length gating (Metal's S4b regressed at short
context and gates the tiled hd512 kernel on kv length), drop what does not win,
update the plan, kernel-tuning and DiffusionGemma docs, and land the slice with
its #224 update.
