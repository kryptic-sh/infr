# The DeepSeek V1 and V2-Lite tests need files from a trusted source

2026-12-24.

**Tag:** deepseek · tests · **Waits for:** the refactor landing

The real-file tests of `deepseek` (DeepSeek MoE 16B) and `deepseek2` (V2-Lite),
and `weight_dequant_parity`, take a file only from a variable, and skip without
it: no allowed model source publishes a GGUF of either model.

- `INFR_TEST_DEEPSEEK`: `cpu_deepseek_config`, `cpu_deepseek_prefill_paris`.
- `INFR_TEST_DEEPSEEK2`: the `cpu_deepseek2_*` tests,
  `gpu_seam_matches_cpu_deepseek2` and `weight_dequant_parity`.

**To do (owner, 2026-12-24: convert an official copy):** convert DeepSeek's own
safetensors with llama.cpp's converter, quantize to Q4_K_M, and write the steps
and the source revision in `docs/models/deepseek.md`. The V2-Lite file needs the
absorbed layout (`attn_k_b` and `attn_v_b`, not `attn_kv_b`). Check the free
disk space first: the unquantized files are large. Then run the tests with both
variables set. Then write `gpu_seam_matches_cpu_deepseek`
(`docs/models/deepseek.md`, Stage 1), which does not exist. Once they pass on
the converted files, delete the downloaded originals and any unquantized GGUF
made on the way (owner, 2026-12-24).

The safetensors downloads are 32.8 GB (`deepseek-moe-16b-chat`) and 31.4 GB
(`DeepSeek-V2-Lite-Chat`).
`lmstudio-community/DeepSeek-Coder-V2-Lite-Instruct-GGUF` cannot stand in: it
has the older layout (`attn_kv_b`). Whether a converted file reproduces the
`cpu_deepseek2_golden` hash is not known.
