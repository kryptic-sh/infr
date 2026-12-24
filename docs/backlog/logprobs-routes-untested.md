# Untested parts of the logprobs and completions routes

2026-11-26.

- **Not run:** logprobs on a GPU, with the parallel generator, and on Windows.
  The tests with a real model use the CPU.
- **Not measured:** how often `logprobs` changes a seeded reply on a backend
  that samples on the GPU.
- **Not timed again:** the tool-call parsers since their tracing became opt-in.
  With it always on, one reading was about ten times slower on a 148 KB reply.
- **A race in a test:** `completions_route_matches_the_engine_on_a_real_model`
  picks a free port, drops the listener and lets the server bind it.
  `infr_server::serve` would have to take a listener. Its `cached_qwen3_0_6b`
  also repeats `infr-llama`'s `test_hub_gguf`.
- **Small:** the normalizer's logarithm is binary32 (`infr_core::math::ln`). A
  binary64 one would remove an error of a few 1e-7.
