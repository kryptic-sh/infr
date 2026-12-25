# BitNet b1.58 (`bitnet`, `bitnet-b1.58`)

Two architectures share one skeleton: the llama decoder with NEOX rope (the GGUF
keeps q/k in Hugging Face order, so the loader permutes the rows), no q/k norm,
no attention bias, a tied LM head and SubLN's two extra RMSNorms,
`attn_sub_norm` before the output projection and `ffn_sub_norm` before
`ffn_down`. Their linear weights are ternary.

## What differs

| `general.architecture` | Files                               | Gated FFN                      | Weights        | llama.cpp reference                                        |
| ---------------------- | ----------------------------------- | ------------------------------ | -------------- | ---------------------------------------------------------- |
| `bitnet`               | 1bitLLM's models                    | SiLU: `silu(g) · u`            | `TQ2_0`        | `build_bitnet`, upstream at `d8c5a344f`                    |
| `bitnet-b1.58`         | `microsoft/bitnet-b1.58-2B-4T-gguf` | squared ReLU: `max(g, 0)² · u` | `i2_s` → `f16` | `build_bitnet_158`, Eddie-Wang1120/llama.cpp at `1f86f058` |

The activation is stated per architecture in `arch::ffn_activation`. infr ran
`bitnet-b1.58` with SiLU before, and answered wrongly. What settles it is the
model's `config.json` at `04c3b9ad`, which says `hidden_act: relu2`;
transformers maps that to a ReLU followed by a square. `build_bitnet_158` in
Eddie-Wang1120/llama.cpp at `1f86f058`, a llama.cpp that `microsoft/BitNet`
pinned earlier, has `LLM_FFN_RELU_SQR`. Its current pin, isHuangXin/llama.cpp at
`390c3077`, runs this architecture with `LLM_FFN_SILU`. Every other architecture
infr runs agrees with llama.cpp `d8c5a344f` on the FFN activation, except
`diffusion-gemma`, which has no file there and is not checked. Vulkan has no
routed-expert arm for squared ReLU, since neither model has experts. Metal's
expert paths compute it.

`bitnet-b1.58` is held to a reference by the `cpu_bitnet_*` tests. Plain
`bitnet` and `TQ2_0` have no real-model test.

## The reference

Hugging Face transformers' BitNet modules (torch 2.16.0+cpu, transformers
5.27.1) over `microsoft/bitnet-b1.58-2B-4T` at
`04c3b9ad9361b824064a1f25ea60a8be9599b127`, float32, at the last position of
prompts of 6, 64 and 512 tokens. `scripts/bitnet_reference.py` makes the fixture
`crates/infr-llama/tests/fixtures/bitnet_b158_transformers.txt`, and its header
says how to run it.

The published model rounds the input of every ternary linear layer to 8 bits per
token, scaled by that token's largest absolute value (`ActQuant` in
transformers' `integrations/bitnet.py`): `amax = max(max_i |x_i|, 1e-5)`,
`scale = 127.0 / amax`,
`y_i = clamp(round_ties_even(x_i * scale), -128, 127) / scale`. infr emits
`Op::ActQuant` in-place after `attn_norm`, `attn_sub_norm`, `ffn_norm` and
`ffn_sub_norm` across CPU, Vulkan (`act_quant.comp`, bit-identical to CPU via
`roundEven` and `exact_div`) and Metal (`act_quant_f32` / `act_quant_wide_f32`
with `rint`), so the test compares directly against the published reference.

## Agreement

`ggml-model-i2_s.gguf` on the CPU (AMD Ryzen 9 9950X3D), last-position logits
against the published model (`reference` in the fixture, with 8-bit per-token
input rounding), compared over the ids stored in the fixture:

| Prompt tokens | Cosine (with `ActQuant`) | Largest diff (with `ActQuant`) | Cosine (float inputs, before) | Largest diff (before) | Cosine, SiLU (before) |
| ------------- | ------------------------ | ------------------------------ | ----------------------------- | --------------------- | --------------------- |
| 6             | 0.99953                  | 0.456                          | 0.99514                       | 0.90                  | -0.478                |
| 64            | 0.99829                  | 0.460                          | 0.93350                       | 1.47                  | -0.029                |
| 512           | 0.99984                  | 0.354                          | 0.99981                       | 0.56                  | -0.638                |

The top token agrees with the published model's at all three lengths. The
residual 0.35–0.46 largest logit difference (vs 0.029–0.067 when both sides ran
without input rounding) comes from step-function amplification across 120
per-layer `round_ties_even` boundaries: any coordinate near a half-integer `.5`
perturbed by the GGUF's `f16` weight scales, `f16` KV cache or reduction order
flips by a full quantization step (`±amax/127`).

### Vulkan against the CPU

The same file on an AMD Radeon RX 7900 XTX (RADV, Mesa 26.3.3), against that
machine's CPU over the whole vocabulary. `Op::ActQuant` itself is bit-identical
between CPU and Vulkan (`act_quant_parity`); the logit spread below reflects the
same step-function amplification of upstream `RmsNorm`/`Linear`/f16-KV
differences. The top token agrees at all three lengths.

| Prompt tokens | Cosine  | Largest logit difference |
| ------------- | ------- | ------------------------ |
| 6             | 0.99979 | 0.398                    |
| 64            | 0.99836 | 0.522                    |
| 512           | 0.99981 | 0.575                    |

### Metal

`infr-metal` computes squared ReLU in its gated kernels and on its expert paths
(refusing a clamp beside it), and implements `Op::ActQuant` (`act_quant_f32` and
`act_quant_wide_f32` using `rint`). Its parity tests run both on synthetic
tensors. No real-model run on Metal was made.

## What a user of the Microsoft GGUF sees

- **Chat answers beside the question.** The file's chat template ends the prompt
  with `<|end_of_text|>`, so `infr run` and `/v1/chat/completions` reply without
  regard to it, as transformers does with the same token ids. Pass
  `--chat-template-file <PATH>` (or set `chat.template_file` /
  `INFR_CHAT_TEMPLATE_FILE`) with the template from Microsoft's original
  repository, or use `/v1/completions` with a prompt of the form
  `User: ...<|eot_id|>Assistant: `.
- **The file names no `tokenizer.ggml.pre`,** so infr warns, and splits blank
  lines and long numbers differently from the published tokenizer. The remedy is
  to put the model's `tokenizer.json` beside the GGUF: for the chat prompt infr
  then gives the same 15 ids as the published tokenizer, against 16 without it.
