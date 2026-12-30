# gpt-oss

OpenAI's gpt-oss-20b and gpt-oss-120b (`gpt-oss`, llama.cpp's `openai-moe.cpp`):
a routed MoE with grouped-query attention, one attention sink per head,
sliding-window layers alternating with full ones, biases on the q/k/v and output
projections and on the router and experts, `swiglu_oai`, YaRN and MXFP4 experts.
Refused paths (Metal) and remaining real-file checks are in
[`gpt-oss-refused-paths`](../backlog/gpt-oss-refused-paths.md) and
[`hot-models-real-file-checks`](../backlog/hot-models-real-file-checks.md).

## What runs

| Where                                  | State                                                                |
| -------------------------------------- | -------------------------------------------------------------------- |
| CPU                                    | runs                                                                 |
| Vulkan, experts resident on one device | runs; needs an f16 KV cache                                          |
| Vulkan, paged or streamed experts      | runs (paged); needs an f16 KV cache                                  |
| Vulkan, expert-parallel                | runs; per-expert biases band-sharded, router bias & sinks replicated |
| Vulkan, tensor-parallel / pipeline     | dense-only at load (directs MoE to EP); sinks & gated biases lowered |
| Metal                                  | refuses when a graph compiles                                        |

With sinks, Vulkan attention takes the scalar `attn_kv` builds and decode is
never replayed (S2f). Replies and history are read and written in OpenAI's
harmony format ([server.md](../server.md#harmony-format)).

What llama.cpp defaults and the file does not say: the window pattern is 2
(layers 0, 2, 4, ... slide), and the sliding layers use `rope.freq_base`. A file
whose `rope.freq_base_swa` differs from it under YaRN, or whose pattern is 0, is
refused, as is a layer without `attn_output.bias`, `attn_sinks.weight` or one of
the router and expert biases. So is a file without `output.weight` or
`attention.layer_norm_rms_epsilon`, or with an `expert_group_count` above 1.

## Compared with llama.cpp

**Synthetic files** (`crates/infr-llama/tests/synthetic_gpt_oss.rs`): CPU logits
against `llama-debug`'s, f32 on both sides, inside the sliding window and past
it. The bound and the llama.cpp build are in the test and in its fixtures. The
ignored tests of the same file hold Vulkan to the CPU reference on it, with f32
and with MXFP4 experts, and the paged route to its refusal.

**gpt-oss-20b** (`ggml-org/gpt-oss-20b-GGUF`, `gpt-oss-20b-MXFP4.gguf`,
2026-12-28): the last position's logits against llama.cpp `7b923e60af`
(`llama-debug --save-logits --cache-type-k f32 --cache-type-v f32 --flash-attn off --device none`),
infr fed the same token ids, which its own tokenizer also gives for the three
English prompts. "CPU" is the production CPU backend and "reference" is
`kernels.cpu.reference`, both with an f32 KV cache, on a Ryzen 9 9950X3D.
"Vulkan" is an RX 7900 XTX (RADV) with the default f16 KV cache, the experts
resident.

| Prompt tokens | llama.cpp logit RMS | CPU max \|diff\| | Reference max \|diff\| | Vulkan max \|diff\| |
| ------------- | ------------------- | ---------------- | ---------------------- | ------------------- |
| 11            | 4.80                | 0.383            | 0.297                  | 0.462               |
| 56            | 5.73                | 0.894            | 0.468                  | 0.448               |
| 204           | 4.43                | 0.290            | 0.207                  | 0.463               |

The most likely token was the same in every run, and the five most likely were
the same set in all but the 204-token CPU run (four of five).

### Where the differences come from

An independent rebuild of the model in f64 from the GGUF (2026-12-28) found
infr's CPU reference within 2.3e-5 relative on all 24 layers. llama.cpp's
backends round the activations of the Q8_0 attention projections to Q8_0. Layer
0's attention output, whose projections have Q8_0 weights, 55 rows, median
relative error:

| Engine             | Against exact f64 | Against f64 with Q8_0 activations |
| ------------------ | ----------------- | --------------------------------- |
| llama.cpp CPU      | 0.0115            | 0.0019                            |
| llama.cpp Vulkan   | 0.0117            | 0.0020                            |
| infr CPU reference | 0.0000            | 0.0113                            |
| infr CPU           | 0.0133            | 0.0071                            |

Logits over all positions, mean RMS difference per row (llama.cpp `7b923e60af`):

| Pair                                 | 11 tokens | 56 tokens | 204 tokens |
| ------------------------------------ | --------- | --------- | ---------- |
| llama.cpp CPU against its Vulkan     | 0.068     | 0.064     | 0.085      |
| infr reference against llama.cpp CPU | 0.073     | 0.083     | 0.089      |
| infr Vulkan against llama.cpp Vulkan | 0.032     | 0.062     | 0.099      |

Greedy, 64 tokens: after the 11-token prompt all five runs (both llama.cpp
backends, infr's CPU, reference and Vulkan) give the same tokens. After the
204-token one they part at near ties; llama.cpp's own two backends part at step
12, with margins 0.014 and 0.024.

The same review saw the KV cache overflow to the host, `infr serve` with 3 slots
and experts paged from disk on the CPU work. The tolerance row is S2g's.

## Decisions

- **The router bias stays on a teacher-forced selection.** `Op::MoeFfn`'s
  `router_b` moves the weights, not only the choice. With `expert_ids` forced,
  the op takes a softmax over every expert and renormalizes over the selection,
  which equals llama.cpp's softmax over the selected logits unless the selected
  probabilities sum below the divisor's floor (`1e-20`). That needs every forced
  expert about 46 logits below the top one, which a reference's selection from
  nearly the same logits cannot be, so there is no separate weighting for it.
