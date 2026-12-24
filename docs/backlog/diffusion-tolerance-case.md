# DiffusionGemma has no tolerance case, and the emulated gate would refuse one

2026-12-23.

**Tag:** tests · vulkan · DiffusionGemma

`gpu_tolerance.rs` has no DiffusionGemma model. Adding one needs a decision in
the emulated gate first: the precision log counts the sampler's one-op graph as
a forward, and the CPU session never runs that graph, so `check_forwards_run`
would refuse the run ("GPU n, emulated 0"). **To do:** leave the sampler graph
out of the forward count, as the VRAM log does, then add the case.
