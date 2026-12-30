# LFM3 shapes infr refuses

2026-11-15.

- infr refuses LFM3 files llama.cpp accepts: attention layers with different KV
  head counts, a scalar `head_count_kv`, layers that disagree on sandwich norms,
  and a `sliding_window_pattern` shorter than the layer count. No such file was
  known on 2026-11-15. Lift one when a real file needs it.
