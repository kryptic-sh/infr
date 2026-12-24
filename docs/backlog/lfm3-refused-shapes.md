# LFM3 shapes infr refuses, and an untested qwen35 conversion

2026-11-15.

- infr refuses LFM3 files llama.cpp accepts: attention layers with different KV
  head counts, a scalar `head_count_kv`, layers that disagree on sandwich norms,
  and a `sliding_window_pattern` shorter than the layer count. No such file was
  known on 2026-11-15. Lift one when a real file needs it.
- qwen35's `ssm_conv1d` kernel is widened to f32 at load without a test of its
  own. `synthetic_lfm3_vulkan_reads_an_f16_conv_kernel` covers the shared code.
