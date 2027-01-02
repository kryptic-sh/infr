# Architectures without a synthetic fixture, and the harness work they wait on

2026-12-08.

**Tag:** testing · **Needs:** the decode-path decision (item 1) before any
fixture is built

The rules are in `docs/testing/synthetic-models.md`. Checked against
`crates/infr-llama/tests/` on 2026-12-08 (and refreshed for newly landed
synthetic harnesses), an architecture in `crates/infr-llama/src/arch.rs`'s `ALL`
has a synthetic fixture when a `synthetic_*.rs` test builds a GGUF declaring it:
`deepseek2`, `deepseek32`, `deepseek4` and `deepseek41` (`synthetic_deepseek2/`,
`synthetic_deepseek4_llama_cpp.rs`), `mistral4` (`synthetic_deepseek2/`),
`mistral3`, `mistral-large4`, `gemma3` (`synthetic_gemma3_linear_llama_cpp.rs`),
`gemma4` (`synthetic_gemma4.rs`), `qwen3` (`synthetic_qwen3_yarn_llama_cpp.rs`),
`qwen3next`, `qwen4exp`, `lfm3` (`synthetic_lfm3.rs`), `glm-dsa`, `gpt-oss`,
`hunyuan-dense`/`hunyuan-moe`, `hy_v3`, `hy_v4`, `mimo2`, `minimax-m2`,
`seed_oss`, `step35`, `llama` (`synthetic_float_stream.rs`, a float-weight
stream test, not a logit golden) and `ernie4_5-moe` (`synthetic_moe()` in
`tests/support/routed.rs`, used by `cpu_emulation.rs` and `gpu_tolerance.rs`).
Mistral Large 3 rides `deepseek2`'s harness.

**Still without one:** `qwen2` (only a safetensors directory,
`synthetic_qwen2_dir` in `hf_safetensors.rs`, not a GGUF), `qwen3moe`, `qwen35`,
`qwen35moe`, `llama4`, `diffusion-gemma`, `bitnet`, `bitnet-b1.58`, `deepseek`
(the original MoE, not `deepseek2`), `smollm3`, `ernie4_5`. Real-model coverage
when the checked-in table was written (not re-checked): the `qwen3moe`,
`qwen35moe`, `llama4` and `diffusion-gemma` tests all need a fixture file that
is absent on a bare runner, so they skip and report green; `bitnet-b1.58` has
`#[ignore]`d real-model tests and plain `bitnet` none; `qwen2` had one
`#[ignore]`d GPU test. Model-level quant coverage of the dtypes beyond the seven
`Fill::Quant` originally mapped was not re-counted; the old "13 of 24 never run
through a model load" figure is dropped.

The order the plan set:

1. **Decide the decode path:** extend the harness to the decode loop, sampling,
   tokenizer and chat template, or state that synthetic fixtures cover load and
   prefill only. Decide before building fixtures.
2. **Fill the fully dark architectures first:** `bitnet`, `llama4`, `qwen3moe`,
   `qwen35moe`, `diffusion-gemma`.
3. **Then those whose real fixtures are worth deleting:** `qwen35moe` and
   `qwen3moe`, then `deepseek2` (9.7 GB) and `deepseek-moe-16b` (11 GB).
4. **Adversarial variants last** (512 experts, a wrapping KV ring): a dims
   change once the shapes exist;
   [`qwen38-flash-next-verification`](qwen38-flash-next-verification.md) is the
   case that needs them.
