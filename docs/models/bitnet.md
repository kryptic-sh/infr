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
token. **infr does not do that yet**
([`bitnet-input-rounding`](../backlog/bitnet-input-rounding.md)), so the test
compares with transformers run without the rounding, which is what infr
computes.

## Agreement

`ggml-model-i2_s.gguf` on the CPU (13th Gen Intel Core i7-1355U), last-position
logits over the whole vocabulary. With squared ReLU, against transformers
without the input rounding. Neither side rounds the inputs here, so this is
infr's own difference. What makes it up (the `f16` weights' scale, the KV
format, the order of sums) has not been separated.

| Prompt tokens | Cosine    | Largest logit difference |
| ------------- | --------- | ------------------------ |
| 6             | 0.9999973 | 0.039                    |
| 64            | 0.9999612 | 0.069                    |
| 512           | 0.9999980 | 0.058                    |

The table covers the whole vocabulary. The `cpu_bitnet_*` test compares only the
ids stored in the fixture, where the cosines are 0.9999978, 0.9999708 and
0.9999980 and the largest differences 0.029, 0.067 and 0.046 at 6, 64 and 512
tokens, the same on a Ryzen 5 7600.

Against the published model. These figures are infr's own difference above plus
the 8-bit input rounding infr does not do:

| Prompt tokens | Cosine, squared ReLU | Largest difference | Cosine, SiLU (before) |
| ------------- | -------------------- | ------------------ | --------------------- |
| 6             | 0.99514              | 0.90               | -0.478                |
| 64            | 0.93350              | 1.47               | -0.029                |
| 512           | 0.99981              | 0.56               | -0.638                |

The top token agrees with the published model's at all three lengths with
squared ReLU.

### Vulkan against the CPU

The same file on an Intel Xe1 integrated GPU (Mesa ANV), against infr's own CPU
logits over the whole vocabulary. The top token agrees at all three lengths.

| Prompt tokens | Cosine       | Largest logit difference |
| ------------- | ------------ | ------------------------ |
| 6             | 0.9999999983 | 0.0011                   |
| 64            | 0.9999999495 | 0.0032                   |
| 512           | 0.9999999955 | 0.0026                   |

On an RX 9060 XT (RADV, Mesa 26.3.1), against that machine's CPU:

| Prompt tokens | Cosine       | Largest logit difference |
| ------------- | ------------ | ------------------------ |
| 6             | 0.9999999977 | 0.0012                   |
| 64            | 0.9999999776 | 0.0023                   |
| 512           | 0.9999999934 | 0.0030                   |

### Metal

`infr-metal` computes squared ReLU in its gated kernels and on its expert paths,
and refuses a clamp beside it. Its parity tests run it on synthetic tensors. No
real-model run on Metal was made.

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
