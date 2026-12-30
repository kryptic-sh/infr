# The test suite repeats expensive CPU setup in every process

2026-12-01.

On a 32-thread machine the suite is limited by total CPU work, so splitting
tests further gains little: splitting the slowest ones took
`cargo nextest run --workspace` from 109 to 103 s and added a quarter to the
summed test time. What would gain is less work:

- **`kv_reference`** (`crates/infr-llama/tests/cpu_backend/kv.rs`) is shared by
  a `OnceLock`, but nextest runs each test in its own process, so every
  `cpu_kv_<format>_coherent` loads Qwen3-0.6B and computes it again (8.2 s
  against 4.1 s for the one that needs no reference). An on-disk cache like the
  tolerance gate's would share it.
- **`build_tok_env`:** each grammar test opens the GGUF, rebuilds the tokenizer
  and constructs the `TokenTrie` again. One prepared `TokenTrie` per tokenizer
  would do.
- The DSV4 prefill tests open their synthetic models once per prompt length.

None of these was tried.

**A gap in CI:** the `cpu-goldens` job checks by name that three goldens ran,
and leaves out `cpu_golden_qwen3_quant_q4_k_m`.
