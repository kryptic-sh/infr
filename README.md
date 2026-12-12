# infr

[![CI](https://github.com/kryptic-sh/infr/actions/workflows/ci.yml/badge.svg)](https://github.com/kryptic-sh/infr/actions/workflows/ci.yml)

Pure-Rust LLM inference engine. Vulkan-first, built to run on any mainstream
GPU.

> Early WIP. The engine is Rust; GPU work goes through Vulkan (`ash`, SPIR-V
> shaders) or Metal (MSL shaders), with no CUDA and no llama.cpp underneath. A
> source build also compiles the C and C++ code some dependencies carry.

## Goal

A from-the-metal inference server that works across AMD / NVIDIA / Intel
(Vulkan) and Apple (native Metal), plus a CPU reference — three backends behind
one `Backend` trait.

## Status

Runs **Llama / Qwen2 / Qwen3** (dense), **Gemma 3** (dense, sliding-window
attention + QK-norm + GeGLU), and **Gemma 4** (per-layer heterogeneous head
dims, proportional RoPE, V-norm, per-layer output scale — including the **E2B**
variant: per-layer input embeddings, per-layer FFN widths, KV-layer sharing) on
the Vulkan backend, competitive with llama.cpp at long context (`infr compare`).
**Qwen3.5 / Qwen3.6** (`qwen35` — hybrid gated-DeltaNet + attention, a sibling
of Qwen3-Next) run on the same unified runner, CPU + Vulkan
(`docs/models/qwen35.md`). **DiffusionGemma** (the original target — block
text-diffusion MoE on a Gemma-4 backbone, entropy-bound denoise decode) runs
end-to-end on CPU + Vulkan (`docs/models/diffusion-gemma.md`).

```bash
infr pull   <model-ref>        # org/repo[:quant] (HuggingFace GGUF or safetensors repo) | path to a .gguf
infr run    <model-ref> [msg]  # terminal chat (auto-pulls); also a local HF model directory
infr serve  <model-ref>        # OpenAI-compatible HTTP API
infr bench / infr compare      # tok/s benchmarks vs llama.cpp
```

Model refs match llama.cpp's `-hf`: `org/repo[:quant]` (quant default `Q4_K_M`,
e.g. `infr run unsloth/Qwen3-14B-GGUF:Q4_K_M`). Models share the standard
**HuggingFace Hub cache** (`~/.cache/huggingface/hub`) with llama.cpp and
`huggingface_hub` — one download, used by both.

**Pre-1.0: no backward compatibility.** Until 1.0, any release may rename or
remove a config key, `INFR_*` variable, CLI flag, tuning parameter, API or file
format without keeping the old one working: there are no aliases or deprecation
periods. Each such change is listed under `Breaking` in `CHANGELOG.md`.

## Supported models

All run on the Vulkan GPU backend unless noted. The chat template (turn markers,
system prompt) is read from the GGUF's own `tokenizer.chat_template`.

| Family            | Arch (GGUF)       | Notes                                                                                                                                                                      |
| ----------------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Llama             | `llama`           | dense transformer                                                                                                                                                          |
| Llama 4           | `llama4`          | sigmoid top-1 MoE + shared expert, iRoPE, paged experts                                                                                                                    |
| SmolLM3           | `smollm3`         | llama block, rope skipped on every 4th layer (NoPE)                                                                                                                        |
| ERNIE 4.5 (dense) | `ernie4_5`        | llama block, wide heads (`attention.key_length`)                                                                                                                           |
| ERNIE 4.5 MoE     | `ernie4_5-moe`    | 21B-A3B: softmax router + selection bias, shared expert, paged experts                                                                                                     |
| Qwen2 / Qwen2.5   | `qwen2`           | dense, QKV bias, NEOX rope                                                                                                                                                 |
| Qwen3             | `qwen3`           | dense, QK-norm; YaRN rope scaling (Prism Bonsai) applied, CPU-verified, GPU checks owed                                                                                    |
| Qwen3 MoE         | `qwen3moe`        | softmax router, top-_k_ experts, paged experts                                                                                                                             |
| Gemma 3           | `gemma3`          | SWA + QK-norm + GeGLU, dual-RoPE; `linear` rope scaling (4B / 12B / 27B) applied on the global layers, CPU-verified, GPU checks owed                                       |
| Gemma 4 (dense)   | `gemma4`          | per-layer head dims, proportional RoPE, V-norm                                                                                                                             |
| Gemma 4 **E2B**   | `gemma4`          | + per-layer input embeddings / FFN, KV sharing                                                                                                                             |
| Gemma 4 **MoE**   | `gemma4`          | 26B-A4B: dual FFN (dense GeGLU ∥ 8-of-128 routed), AR                                                                                                                      |
| Qwen3.5 / Qwen3.6 | `qwen35`          | hybrid gated-DeltaNet + attention (NOT `qwen3next`)                                                                                                                        |
| Qwen3.6 MoE       | `qwen35moe`       | `qwen35` skeleton + routed experts + shared expert                                                                                                                         |
| LFM3              | `lfm3`            | gated short-convolution layers + head-gated SWA/full attention                                                                                                             |
| DiffusionGemma    | `diffusion-gemma` | block text-diffusion MoE, entropy-bound denoise decode                                                                                                                     |
| BitNet b1.58      | `bitnet`          | llama skeleton + SubLN, ternary TQ2_0 weights                                                                                                                              |
| BitNet b1.58 (MS) | `bitnet-b1.58`    | same, for the `microsoft/bitnet-b1.58-*` GGUFs (i2_s)                                                                                                                      |
| DeepSeek V1       | `deepseek`        | softmax MoE + shared expert; CPU-tested on MoE-16B only                                                                                                                    |
| DeepSeek V2 / V3  | `deepseek2`       | MLA + YaRN + group-limited MoE; validated on V2-Lite; V3.2 files run here                                                                                                  |
| DeepSeek V3.2     | `deepseek32`      | + lightning indexer; synthetic only, published files too big to test here                                                                                                  |
| DeepSeek V4       | `deepseek4`       | every tier runs on CPU; synthetic files match llama.cpp; V4-Flash Q2_K_S runs from disk on CPU (timings in [`docs/perf/cpu.md`](docs/perf/cpu.md)), unchecked by an oracle |

DeepSeek status and what each stage is verified against:
[`docs/models/deepseek.md`](docs/models/deepseek.md) (V1–V3.2) and
[`docs/models/deepseek-v4.md`](docs/models/deepseek-v4.md) (V4).

Fine-tunes on any of these backbones run unchanged. **Ornith-1.0**
(DeepReinforce.AI agentic-coding) validated 2026-07-09 — the 9B rides `qwen35`
and the 35B rides `qwen35moe` with no code changes
(`infr run deepreinforce-ai/Ornith-1.0-9B-GGUF:Q4_K_M "..."`).
**Ternary-Bonsai** (Prism ML, weights trained to {-1, 0, +1}, `qwen3`) runs from
the Prism `Q2_0_g64` files read here (the 1.7B and the 8B), which declare YaRN
rope scaling; infr applies it, as llama.cpp does. They use llama.cpp's **Q2_0**
weight dtype (2.25 bpw, GGML type 42; native in-shader dequant + dp4a mmq on the
GPU; numbers in [`docs/perf/results.md`](docs/perf/results.md)). The 4B and the
TQ2_0 repack (`superkaiii/Ternary-Bonsai-4B-GGUF`) were not read for this.
**Ternary-Bonsai 2** (`qwen35` with Prism's `prism.hadamard` folded weights)
runs from its group-64 `Q2_0` files
(`infr run prism-ml/Ternary-Bonsai-2-2B-gguf:Q2_0 "..."`), its group-128 `PQ2_0`
files (Prism's type id 142, `:PQ2_0`) and its group-128 `PTQ1_0` files (type id
143, `:PTQ1_0`). Prism ML's 1-bit `Q1_0` format (type id 41) is supported,
including its **Bonsai-1.7B** file (`qwen3`, YaRN rope scaling applied).

```bash
# Qwen3 dense
infr run unsloth/Qwen3-1.7B-GGUF:Q4_K_M "What is the capital of France?"

# Qwen3 MoE (experts page through the VRAM LRU cache when they don't fit —
# see docs/config.md)
infr run unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M "Explain MoE routing."

# Llama 4 Scout (37 GB Q2_K) — paged expert cache runs it on a 24 GB card
infr run unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF:Q2_K "What is the capital of France?"

# Gemma 3
infr run unsloth/gemma-3-1b-it-GGUF:Q4_K_M "What is bash?"

# Gemma 4 — dense and the E2B variant
infr run unsloth/gemma-4-12b-it-GGUF:Q4_K_M  "What is the capital of France?"
infr run unsloth/gemma-4-E2B-it-GGUF:Q4_K_M  "What is bash?"

# DiffusionGemma — block text-diffusion decode (entropy-bound denoise)
infr run unsloth/diffusiongemma-26B-A4B-it-GGUF:Q4_K_M  "What is the capital of France?"

# Pick a specific quant with the `:quant` suffix (default is Q4_K_M)
infr run unsloth/Qwen3-8B-GGUF:Q6_K       "Summarize the plot of Hamlet."
infr run unsloth/Qwen3-0.6B-GGUF:IQ4_XS   "Write a haiku about Rust."

# MTP speculative decoding is currently DISABLED (rationale in docs/models/mtp.md).
# INFR_MTP=1 is ignored with a warning; MTP-head models run the ordinary decode
# path (their `nextn` tensors are simply unused) and are otherwise fully supported.
infr run unsloth/Qwen3.5-4B-MTP-GGUF:Q4_K_XL "Explain how a hash map works."

# Sampling defaults to the model's own recommended values; override per run:
infr run unsloth/Qwen3-1.7B-GGUF:Q4_K_M "Tell me a story." \
  --temp 0.7 --top-k 40 --top-p 0.95
```

## Configuration

Everything the engine can be told — device, context, sampling, KV format, paging
budgets, every kernel-tier switch — is one typed value resolved once at startup
from **four layers, later wins**:

```
defaults  <  config file (TOML)  <  INFR_* environment  <  CLI flags / --set
```

The config file is the **first existing** of `--config <PATH>` (an error if that
path does not exist), `./infr.toml`, then `$XDG_CONFIG_HOME/infr/config.toml`
(else `~/.config/infr/config.toml`). First match wins — there is no merging
across files, and finding no file is a no-op.

```toml
# ./infr.toml — see infr.example.toml for a commented starting point
[device]
ctx = "32k"

[kv]
type_k = "q8_0"

[kernels.vulkan]
gemm_warp = false     # the file speaks the POSITIVE field names
```

**The `INFR_*` variables feed the same resolved value the file and the flags
do.** The Vulkan kernel numbers (split counts, thresholds, rows per workgroup,
subgroup pins) are tuning parameters, set through `INFR_TUNE` or
`[kernels.vulkan.tune]`; see [`docs/kernel-tuning.md`](docs/kernel-tuning.md).
Knobs without a dedicated flag are reachable with `--set <config.path>=<value>`,
which takes the same paths as the file:

```bash
infr bench "$M" -p 512 -n 0 --set kernels.vulkan.tune.attn_flash.splits=2
```

Where a bespoke flag and a `--set` name the same field, the flag wins and says
so (`--ctx 4096 --set device.ctx=8192` runs at 4096 and prints a warning).

Full reference — the per-section walkthrough, `--set` semantics, the unknown-key
behaviour, and the handful of `INFR_*` keys that are deliberately not
configuration — is in [`docs/config.md`](docs/config.md).

### Serving

```bash
# OpenAI-compatible HTTP API (streaming). Reuses a persistent KV cache across
# requests (common-prefix diff) for fast TTFT on shared-prefix chats.
infr serve unsloth/Qwen3-14B-GGUF:Q4_K_M          # default: 127.0.0.1:8080

curl -s localhost:8080/v1/chat/completions -d '{
  "model": "qwen3",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "stream": true
}'
```

Works as a drop-in backend for OpenAI-API clients (hrdr, opencode, etc.). Tool
calling renders the model's own `tokenizer.chat_template` (Qwen, Llama-3.x,
Gemma tool dialects supported). A reply is parsed for tool calls against the
tools the request declares: a markerless JSON object (Llama-3.x) is a call only
when its `name` is a declared tool, and a Qwen3.5/3.6 XML parameter the tool's
schema declares a `string` stays the literal text instead of being read as JSON.

`GET /metrics` serves Prometheus counters and gauges (`infr_requests_total`,
`infr_generation_tokens_total`, `infr_decode_seconds_total`,
`infr_requests_running`, `infr_slots_busy`,
`infr_device_memory_available_bytes`, …). `GET /status` returns the same picture
as JSON — each model's backend, device, context per slot, slots and device
memory (`total_bytes` and `available_bytes` for the budget in force, plus
`device_total_bytes` and `limit_bytes` for `INFR_VRAM_LIMIT`, `null` when
unset). Both sit behind the API key when one is set.

`--temp` / `--top-k` / `--top-p` set the SERVER defaults (`--temp 0` = greedy);
a per-request OpenAI `temperature`/`top_p` still overrides them. See
[Configuration](#configuration).

Per-request sampling fields: `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n`,
`logit_bias`, `stop` and `max_tokens` / `max_completion_tokens`. Penalties split
by the API that defines each: `repeat_penalty` follows llama.cpp (seeded from
the prompt and windowed to the last `repeat_last_n` tokens, default `64`, `0` to
disable), while `presence_penalty` and `frequency_penalty` follow OpenAI
(counting generated tokens only, unwindowed). `n` above 1 is not supported and
answers `400`. So does a conversation the model's chat template refuses with
`raise_exception` (roles that do not alternate, a system message it forbids): it
answers `400` naming `messages`, with the template's message. A message
`content` is a string, an array of `text` parts (an assistant turn's `refusal`
part too) or `null`; an `image_url`, `input_audio` or `file` part, any other
part type, and a `content` that is a number, a boolean or an object answer `400`
naming `messages` and saying the input is not supported yet.

A message that contains the text of a control token (`<|im_start|>`,
`<|eot_id|>`, …) is tokenized as that token, not as plain text: the rendered
chat prompt is encoded with special-token parsing on, as llama.cpp's server
does, so a user can write a turn boundary into their own message. A client that
passes untrusted text on to the model should escape or strip control-token text
before sending it.

A forced `tool_choice` (`"required"` or a named function) that runs out of
`max_tokens` or context mid-call answers `200` with `finish_reason: "length"`
and no `tool_calls`, so read `finish_reason` before trusting that a call came
back.

A constrained reply whose grammar gets stuck, allowing no token while not
accepting, is not a normal stop: a forced tool call and a `response_format`
reply both answer `500`. A schema that accepts nothing is refused when it
compiles (`400`), and a reply cut by its budget is `finish_reason: "length"`.
These status codes are provisional.

A reply that ends inside a multi-byte character, cut off by `max_tokens` after
the first bytes of one, returns those bytes as U+FFFD when it is not streamed,
as llama.cpp's server does, and drops them when it is streamed. With `logprobs`,
the tokens that made them are in the non-streamed reply's entries.

`logprobs` and `top_logprobs` work on both `/v1/chat/completions` and
`/v1/completions`. `logprobs: true` returns each returned token's log
probability and, up to `top_logprobs` (20 when absent, none at `0`), its most
likely alternatives, in the chat shape (`choices[].logprobs.content[]` with
`token`, `bytes`, `logprob`, `top_logprobs` and an `id`) on both routes: on
`/v1/completions` as well, rather than the legacy `tokens`/`token_logprobs`
arrays. `/v1/completions` also accepts that route's original spelling, an
integer `"logprobs": 5`, as the count; `"logprobs": 0` returns the entries with
no alternatives. The numbers are the log-softmax of the model's logits row after
`logit_bias` and the penalties, before temperature and the truncating samplers
(`top_k`, `top_p`, `min_p`), so they do not move with `temperature`. llama.cpp's
server reports from the raw logits instead, without bias or penalties, so the
two differ on a request that carries either. A value with no finite logarithm is
reported as the lowest finite float, as llama.cpp does, not as `null`.

The entries cover exactly the returned text. On the chat route that is
`content`: reasoning, the `<think>` markers and a parsed tool call get no
entries, while prose before, between and after calls keeps its tokens' entries.
A stop sequence's tokens get none, while a token a stop sequence cut in the
middle keeps its entry, which names the whole sampled token. A special token the
reply leaves out gets none. With `echo`, the echoed prompt has no entries: they
start at the generated text (OpenAI's legacy API also scores the prompt's
tokens; this server does not). Streamed, each chunk carries the entries of the
tokens whose text it carries.

A request that asks for them reads the full logits row back on the host every
token, which turns off GPU sampling and the MTP draft loop for that request. It
is slower; greedy output is the same, and a sampled request draws from the same
distribution, but on a backend that samples on the GPU or runs MTP it may not
reproduce the tokens a seed gives without `logprobs`. A backend that cannot
report them (the Metal backends served on macOS, and diffusion models) answers
`400` naming `logprobs`, and so does a grammar-constrained request
(`tool_choice` or `response_format`), whose constrained decode has no tap.

`POST /v1/completions` serves the same models through the legacy text-completion
shape: a raw prompt continued as text, with no chat template, which is what FIM
(`<|fim_prefix|>…`) and autocompletion clients speak. It takes `prompt` as a
string or a one-element array, plus `stream`, `stop`, `echo`,
`stream_options.include_usage` and the sampling fields above, `logit_bias`
included; `-1` for `max_tokens` or `seed` means unset, as on the chat route, and
`user` is accepted and ignored. A prompt that comes to no tokens at all (empty
text on a model that adds no BOS), or one longer than the model's context,
answers `400` naming `prompt`. `suffix`, token-array prompts, `n` above 1 and
`best_of` above 1 answer `400`; `logprobs` is served as described above. The
route is always registered: no configuration key turns it off, and it sits
behind the same API key, `Host` check and body limit as the chat route.

Set `serve.api_keys` (`INFR_API_KEYS`, comma-separated) to require
`Authorization: Bearer <key>` with any one of the listed keys on every route but
`/health`; unset or empty means no auth. `/health` has an empty body and needs
no key: it answers `200`, or `503` once a Vulkan backend has been poisoned (a
GPU wait timed out or the device was lost), which leaves every request on it
failing until the process restarts. One poisoned model fails the probe for the
whole process, since a restart is the only remedy. By default every request
shares one KV prefix cache, so a client can tell from
`usage.prompt_tokens_details.cached_tokens` or a fast first token that someone
else's prompt starts with a prefix it guessed. With mutually distrustful
clients, give each its own key and set `serve.prefix_cache_per_key`
(`INFR_SERVE_PREFIX_CACHE_PER_KEY=1`): a request then reuses only what its own
key cached, at the price of no reuse across keys. The server refuses to start
with it on and no key. See [Configuration](#configuration).

## Performance

Measured against llama.cpp on an **AMD Radeon RX 7900 XTX** (RDNA3, 24 GB) on
both **Linux (Mesa RADV)** and **Windows (AMD proprietary driver)** across
shallow (`pp512`, `tg128`, `d4096`) and long-context (`16k` / `32k` loads,
replies, short turns and whole turns) workloads, both engines on matched flags:

- **RX 7900 XTX / Mesa RADV 26.3.1** (2026-12-12 sweep at `c3367895` vs
  llama.cpp `89a6a470`; infr / llama.cpp t/s in brackets): dense models ahead on
  prefill (`pp512` +5% (8B, 3,251 / 3,092) to +58% (0.6B, 36,355 / 23,042)) and
  short-turn ingest (`pp4@d4096` +28% (0.6B, 1,163 / 911) to +29% (8B, 297 /
  230)), decode roughly level (`tg128` -9% (0.6B, 665 / 734) to +2% (8B, 121 /
  118)), and `Qwen3-30B-A3B` MoE behind on `pp512` (-6%, 3,883 / 4,149), `tg128`
  (-12%, 214 / 242) and `tg64@d4096` (-9%, 182 / 200). The 0.6B shallow cells
  (`pp512`, `tg128`, `pp4@d4096`) started at a 1-minute load of 2.52; the 0.6B
  depth rows, not cited here, ran under load and are to be re-measured.
- **RX 7900 XTX / AMD Windows driver 2.0.353** (2026-12-05 sweep vs llama.cpp
  `5676dfbe0`): **88 wins, 1 tie, 7 losses across all 96 rows** (zero clamped
  rows) — dense models ahead on prefill (`pp512` +6% to +30%), decode (`tg128`
  +3% to +13%, `tg256@16k`/`@32k` +28% to +86%), context loads
  (`load@16k`/`@32k` +33% to +60%) and whole turns (+34% to +76%);
  `Qwen3-30B-A3B` MoE wins or ties every 16k and 32k depth cell (`load@32k`
  +26%, `tg256@32k` +255%, whole turns +11% to +137%).

**The full per-device tables, raw `t/s` columns, provenance, and where infr
loses live under [`docs/perf/devices/`](docs/perf/devices/)**
([`rx7900xtx-radv.md`](docs/perf/devices/rx7900xtx-radv.md),
[`rx7900xtx-amdwin.md`](docs/perf/devices/rx7900xtx-amdwin.md);
[`docs/perf/results.md`](docs/perf/results.md) is the index). Never compare
percentages across snapshots taken against different `llama-bench` builds or
drivers — both engines move, so compare infr-vs-infr A/B on one tree.
`infr bench`'s default workload matches `llama-bench` (random token ids);
`infr bench --workload text` measures on real text instead.

To reproduce or extend the numbers — `infr bench` / `infr compare --sweep`
flag-for-flag against `llama-bench`, plus per-op GPU profiling — see
[`docs/perf/benchmarking.md`](docs/perf/benchmarking.md). The optimization
method and the recorded dead ends are in
[`docs/perf/playbook.md`](docs/perf/playbook.md); everything performance-related
is indexed at [`docs/perf/`](docs/perf/README.md).

> MTP self-speculative decode is currently **parked** — `INFR_MTP=1` is ignored
> with a warning and MTP-head GGUFs run the ordinary decode path. Rationale in
> [`docs/models/mtp.md`](docs/models/mtp.md).

## Scope

- **Format:** GGUF; and a Hugging Face model directory with unquantised
  safetensors weights (F32, F16, BF16; one `model.safetensors` or a
  `model.safetensors.index.json` shard set) for `qwen2`, `qwen3` and `lfm3`:
  `infr run <dir>` maps its `config.json`, tensor names and tokenizer onto what
  llama.cpp's converter would write, and reads the weights in place. Pickle
  weights (`pytorch_model.bin` and the like) are refused. `infr pull org/repo`
  fetches such a directory (the weights and the files the loader reads, nothing
  else) when the repo has no GGUF; `infr run org/repo` runs it. An ExLlamaV3
  (EXL3) directory of `qwen3` runs on the CPU backend, dequantized to F16 at
  load, and on a single Vulkan device, natively (a model with ExLlamaV3's padded
  widths, or one split across several Vulkan devices, is refused); Metal refuses
  it for now.
- **Models:** Llama, Llama 4 (Scout — GPU by default via the paged expert cache,
  37 GB Q2_K on a 24 GB card; pure CPU under `--dev cpu`), SmolLM3, ERNIE 4.5
  (dense + MoE), Qwen2/2.5, Qwen3 (dense + MoE), Gemma 3, Gemma 4 (dense + E2B +
  26B-A4B MoE), Qwen3.5/3.6 (dense + MoE), LFM3, DiffusionGemma (block
  text-diffusion, CPU + GPU), BitNet b1.58 (`bitnet` and Microsoft's
  `bitnet-b1.58`, ternary weights, CPU + GPU), and DeepSeek V1–V4 (see
  [`docs/models/deepseek.md`](docs/models/deepseek.md),
  [`docs/models/deepseek-v4.md`](docs/models/deepseek-v4.md)) — all through the
  unified runner with a CPU reference.
- **GPU:** AMD / NVIDIA / Intel via Vulkan (cooperative-matrix matmul; older
  wave64-only AMD GCN cards such as Polaris and Vega run the same kernels on
  64-lane waves, without coopmat — verified here only by forcing that path on
  RDNA; the fork it came from tested an earlier version on an RX 580, and this
  version is untested on GCN); Apple via a native **Metal backend**
  (`--dev metal`) covering every op the CPU reference does — dense, MoE
  (`qwen3moe`) and Qwen3.5 (`qwen35`). Dense is optimized (simdgroup-matrix
  GEMM + flash attention, raw-block quant decode; decode at parity with
  llama.cpp Metal on M3 Pro, prefill 0.80–0.92× of it — architecture and numbers
  in [`docs/backends/metal.md`](docs/backends/metal.md))
- **Store:** the shared **HuggingFace Hub cache** — located via `$HF_HUB_CACHE`,
  else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`, in HF's own
  `models--<org>--<repo>/{blobs,snapshots,refs}` layout. A model pulled by
  `infr`, `llama.cpp`, or `huggingface_hub` is shared — downloaded once.
  `infr pull` fetches from `huggingface.co` over resumable HTTP Range with a
  progress bar; gated repos authenticate with `HF_TOKEN`.
- **API:** OpenAI-compatible HTTP (streaming) — works with hrdr / opencode

## Architecture

```
server   axum + SSE  ->  OpenAI /v1
chat     ChatModel        (autoregressive dense/MoE/qwen35; DiffusionGemma's block-diffusion loop)
runtime  SeamModel        tensors, KV cache, command/descriptor management (the unified runner)
loader   WeightSource     (Gguf: a GGUF file, or a Hugging Face safetensors directory)
compute  Backend          (Vulkan via ash + SPIR-V; native Metal via MSL; CPU reference)
```

## Install

```bash
brew install kryptic-sh/tap/infr          # macOS
yay -S infr-bin                           # Arch Linux (AUR)
scoop bucket add kryptic-sh https://github.com/kryptic-sh/scoop-bucket
scoop install infr                        # Windows
cargo install infr-cli --locked           # from source; needs glslc, see below
```

Prebuilt archives for Linux (x86_64, aarch64), macOS and Windows are on the
[releases page](https://github.com/kryptic-sh/infr/releases). The crate is
`infr-cli` because `infr` on crates.io is another project; it installs the
`infr` binary.

## Building

```bash
cargo build --release -p infr-cli   # → target/release/infr
```

Needs Rust 1.98 or newer and `glslc` (shaderc), which compiles the compute
shaders at build time; at runtime only a GPU driver is required. Prerequisites
per OS (Linux, macOS, Windows), the known-good shaderc versions, and Windows
setup step by step: [`docs/setup.md`](docs/setup.md).

## Documentation

The full index is [`docs/README.md`](docs/README.md). By area:

- **Getting started:** [`docs/setup.md`](docs/setup.md) (build and run),
  [`docs/config.md`](docs/config.md) (configuration),
  [`docs/kernel-tuning.md`](docs/kernel-tuning.md) (Vulkan kernel tuning) and
  [`docs/architecture.md`](docs/architecture.md) (system design).
- **Models:** [`docs/models/`](docs/models/), including the recipe for
  [adding an architecture](docs/models/adding-an-architecture.md).
- **Backends:** [`docs/backends/`](docs/backends/) (Metal and integrated GPUs).
- **Performance:** [`docs/perf/`](docs/perf/README.md) (results, benchmarking,
  the playbook, per-device pages).
- **Testing:** [`docs/testing/`](docs/testing/) (GPU tolerance, fixtures,
  reference implementations, CI).
- **Internals:** [`docs/internals/`](docs/internals/) (disk streaming, CPU
  activations, math, the platform seam).
- **Plans and backlog:** [`docs/plan/`](docs/plan/00-index.md) and
  [`docs/backlog.md`](docs/backlog.md).

## Acknowledgments

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) — inspiration and
  reference implementation for the GGUF format, model architectures,
  quantization layouts, and the `llama-bench` performance oracle.
- **[Prism ML / Bonsai](https://github.com/PrismML-Eng/llama.cpp)** (MIT) —
  reference implementation for ternary/1-bit quantization (`Q2_0`) and the
  Bonsai model family.
- **[Hugging Face Transformers](https://github.com/huggingface/transformers)**
  (Apache-2.0) — reference for Hugging Face safetensors model directories,
  configs and tokenizers.
- **[Hugging Face Diffusers](https://github.com/huggingface/diffusers)**
  (Apache-2.0) — reference for diffusion image-generation pipelines.
- **[MLX](https://github.com/ml-explore/mlx)** and
  **[MLX LM](https://github.com/ml-explore/mlx-lm)** (MIT) — reference for MLX
  quantized model formats.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (MIT) — reference
  for the EXL3 quantization format; its logits are the oracle for EXL3 models.
- **[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)**
  (MIT) — reference for FLUX GGUF layouts.

## License

[MIT](LICENSE)
