# The llama.cpp logit check passes a wrong ERNIE graph

2026-11-13.

`cpu_prefill_matches_llama_debug_dump` checks only the top-5 and a probability
cosine above 0.7. With ERNIE 4.5's Q and K wrongly permuted it still passed,
while the largest logit difference it prints went from 0.0057 to 4.27 (F16;
figures in `docs/testing/reference-implementations.md`). LFM3 has its own
wrapper with a bound on that difference (`LFM3_F16_MAX_ABS`). Give ERNIE 4.5 F16
one of about 0.01, and new families the same. A Q4_K_M file cannot be held to
that: llama.cpp's own CPU and Vulkan differ by 1.2 there.
