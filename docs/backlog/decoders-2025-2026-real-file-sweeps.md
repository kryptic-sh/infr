# 2025–2026 decoders: real-file tolerance rows and ABBA perf sweeps

2026-12-29.

All 16 modern decoder architectures (`lfm2`, `lfm2moe`, `falcon-h1`,
`granitehybrid`, `plamo2`, `cohere2`, `cohere2moe`, `bailingmoe2`,
`bailingmoe3`, `dots1`, `dots3note`, `minicpm5_moe`, `mellum`, `afmoe`,
`gemma3n`, `apertus`) pass synthetic `llama.cpp` CPU parity and synthetic
Vulkan-vs-CPU parity (`crates/infr-llama/tests/`). Metal parity stays in
[`39-metal-parity-through-ci.md`](../plan/39-metal-parity-through-ci.md).

Still open where real GGUFs are available:

- Dump real GGUFs and verify metadata keys, `tokenizer.ggml.pre` regexes, and
  EOG markers against `llama.cpp`.
- Run real-file CPU logit parity against `llama.cpp`, capture and inspect CPU
  goldens (`cpu_backend`), and run real-file Vulkan seam tests.
- Add computed-limit `gpu_tolerance` rows (`docs/plan/computed-limits.md`) and
  run `infr compare` ABBA perf sweeps under `gatr perf` across target GPU tiers.
