# DeepSeek V3.2's routing is checked on a real file on the CPU only

2026-11-11.

Blocked on hardware: the Q2_K file is 245 GB.

- Group-limited routing and the `exp_probs_b` bias run on the real file only in
  CPU tests. On Vulkan only the synthetic fixture covers them
  (`gpu_synthetic_deepseek2_routing_paths_execute`).
- `cpu_deepseek_v32_golden` is self-blessed: llama.cpp cannot load the model
  here. Its correctness rests on the V2-Lite oracle over the same graph.
- The `deepseek32` architecture (with the indexer) has only synthetic fixtures.
  Public files that declare it are about 404 GB.
