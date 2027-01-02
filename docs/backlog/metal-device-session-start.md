# Metal's device DiffusionGemma session start is untimed on a real model

2026-12-31.

**Tag:** perf · metal · DiffusionGemma

Metal builds `sc_embT` with `embed_transpose` MSL kernels and gathers the canvas
in the denoise graph, as Vulkan does
([metal-diffusion-gemma-perf](../plan/metal-diffusion-gemma-perf.md), S6). The
kernels run in CI's macOS job on synthetic tables only.

Open: somebody with a Mac that holds the 26B times the session start, the
`built the SC soft-embedding weight (… MB) on device in …` line of
`INFR_PROF_STAGES=1 infr bench`
([#224](https://github.com/kryptic-sh/infr/issues/224) reported about 0.9–1.0 s
for the host build on an M3 Max). The build is one command buffer over the whole
table, so a slow GPU that hits the command buffer timeout would show here too.

Also open: `build_sc_embt` (`seam/sc.rs`) gets the weight from `alloc`, so Metal
zero-fills 1.48 GB that the kernel then overwrites; `alloc_uninit` would not.
Vulkan's `alloc` zero-fills here too. Metal's `alloc_uninit` does not advance
the weight-load progress bar while `alloc` does, so a switch has to handle that.
