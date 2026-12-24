# CPU goldens CI does not run

2026-11-13.

CI's `cpu-goldens` job downloads Gemma 3 1B, Qwen3 0.6B and Qwen3.5 0.8B
(Q4_K_M). The other goldens run only where their files are; three stale rows
went unseen that way until 2026-11-19. Adding one means adding its file to the
job, a new cache key, and dropping its `#[ignore]`. The cost is cache space,
which is already over the limit
([`ci-cache-over-limit`](ci-cache-over-limit.md)).

| Golden                                                   | File                             | What only it covers                          |
| -------------------------------------------------------- | -------------------------------- | -------------------------------------------- |
| `cpu_golden_smollm3`                                     | SmolLM3-3B Q4_K_M, 1.9 GB        | plain `Op::Rope`                             |
| `cpu_golden_ernie4_5`, `ernie4_5_tokenizes_as_llama_cpp` | ERNIE-4.5-0.3B-PT Q4_K_M, 241 MB | the smallest file here                       |
| `cpu_golden_lfm3`                                        | LFM3-1.7B Q4_K_M, 1.1 GB         | synthetic LFM3 tests do run in CI            |
| `cpu_golden_qwen3moe`, `cpu_golden_ernie4_5_moe`         | ERNIE's is 13.3 GB               | `Op::MoeFfn`; needs a small MoE file instead |
| seven rows of `QWEN3_QUANT_GOLDEN`                       | 3.8 GB together                  | the other weight formats                     |
