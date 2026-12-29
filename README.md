# infr

[![CI](https://github.com/kryptic-sh/infr/actions/workflows/ci.yml/badge.svg)](https://github.com/kryptic-sh/infr/actions/workflows/ci.yml)

Pure-Rust LLM inference engine — Vulkan-first, with a native Metal backend and a
CPU reference for any mainstream GPU. Early WIP; no CUDA and no llama.cpp
underneath (a source build compiles some dependencies' C/C++ code).

[Quickstart](#quickstart) · [Models](#supported-models) ·
[Benchmarks](#performance) · [Serving](#serving--configuration) ·
[Building](#building) · [Docs](#documentation)

## Quickstart

```bash
brew install kryptic-sh/tap/infr          # macOS
yay -S infr-bin                           # Arch Linux (AUR)
scoop bucket add kryptic-sh https://github.com/kryptic-sh/scoop-bucket
scoop install infr                        # Windows (PowerShell, after the bucket add)
cargo install infr-cli --locked           # from source; needs glslc, see docs/setup.md
```

Prebuilt archives (Linux x86_64/aarch64, macOS, Windows) are on the
[releases page](https://github.com/kryptic-sh/infr/releases). The crate is
`infr-cli` because `infr` on crates.io is another project; it installs `infr`.

```bash
infr pull  unsloth/Qwen3-1.7B-GGUF:Q4_K_M   # org/repo[:quant] or a local .gguf path
infr run   unsloth/Qwen3-1.7B-GGUF:Q4_K_M "What is the capital of France?"
infr serve unsloth/Qwen3-1.7B-GGUF:Q4_K_M   # OpenAI-compatible HTTP, 127.0.0.1:8080
infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0   # tok/s; infr compare A/Bs llama.cpp
```

Model refs match llama.cpp's `-hf` (`org/repo[:quant]`, quant default `Q4_K_M`).
Models share the standard **HuggingFace Hub cache** (`~/.cache/huggingface/hub`)
with llama.cpp and `huggingface_hub` — one download, used by both.

**Pre-1.0: no backward compatibility.** Until 1.0, any release may rename or
remove a config key, `INFR_*` variable, CLI flag, tuning parameter, API or file
format without keeping the old one working: there are no aliases or deprecation
periods. Each such change is listed under `Breaking` in `CHANGELOG.md`.

## Highlights

- **Backends:** Vulkan-first (AMD, NVIDIA, Intel), native Metal, and a CPU
  reference that is also the correctness oracle — one `Backend` seam
  ([`docs/architecture.md`](docs/architecture.md),
  [`docs/backends/`](docs/backends/)).
- **Formats:** GGUF; Hugging Face safetensors directories (F32/F16/BF16;
  `qwen2`, `qwen3`, `lfm3`); EXL3 (`qwen3`, CPU/single Vulkan); Prism Bonsai
  `Q1_0`/`Q2_0`/`PQ2_0`/`PTQ1_0`
  ([`docs/internals/model-formats.md`](docs/internals/model-formats.md),
  [`docs/models/bonsai.md`](docs/models/bonsai.md)).
- **Server:** OpenAI-compatible HTTP and Anthropic's Messages API, both with
  streaming, a persistent KV prefix cache across requests, multi-slot serving,
  tool calling, `logprobs`, structured output, reasoning on or off and its
  effort per request, `/health`, `/metrics` and `/status`
  ([`docs/server.md`](docs/server.md)).
- **Paging and streaming:** MoE experts and dense layers page through VRAM, DRAM
  and disk LRU caches
  ([`docs/internals/disk-streaming.md`](docs/internals/disk-streaming.md)).
- **Configuration:** one typed value from defaults, TOML, `INFR_*` env and CLI
  flags (`--set`) ([`docs/config.md`](docs/config.md),
  [`docs/kernel-tuning.md`](docs/kernel-tuning.md)).

## Supported models

All run on the Vulkan backend and the CPU reference unless noted; Metal covers
every op the CPU reference does — dense, MoE (`qwen3moe`) and Qwen3.5 (`qwen35`)
([`docs/backends/metal.md`](docs/backends/metal.md)). The chat template is read
from the GGUF's own `tokenizer.chat_template`.

| Family                          | Arch (GGUF)                           | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Llama / SmolLM3                 | `llama`, `smollm3`                    | dense transformer; SmolLM3 skips RoPE on every 4th layer                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Ministral 3                     | `mistral3`                            | Llama-shaped with YaRN and a query temperature past the original context; CPU logits checked against llama.cpp and synthetic/real-file Vulkan seam checks pass on an RX 7900 XTX, tolerance gate and speed open. Mistral Small 3.x and Devstral Small files (not run) may be `mistral3` without those keys, or `llama`, as llama.cpp's converter writes them                                                                                                                   |
| Llama 4                         | `llama4`                              | sigmoid top-1 MoE + shared expert, iRoPE, paged experts (Scout 37 GB `Q2_K` fits a 24 GB card)                                                                                                                                                                                                                                                                                                                                                                                 |
| ERNIE 4.5                       | `ernie4_5`, `ernie4_5-moe`            | dense (wide heads) and 21B-A3B MoE (selection-bias router, shared + paged experts)                                                                                                                                                                                                                                                                                                                                                                                             |
| Qwen2 / 2.5 / Qwen3             | `qwen2`, `qwen3`, `qwen3moe`          | dense (QKV bias, QK-norm, NEOX rope; YaRN on `qwen3`) and MoE (softmax router, top-k paged experts)                                                                                                                                                                                                                                                                                                                                                                            |
| Gemma 3 / Gemma 4               | `gemma3`, `gemma4`                    | Gemma 3: SWA, QK-norm, GeGLU, dual-RoPE, `linear` rope scaling. Gemma 4: dense, E2B (per-layer embeddings/FFN, KV sharing) and 26B-A4B MoE; per-layer head dims, proportional RoPE, V-norm                                                                                                                                                                                                                                                                                     |
| Qwen3.5 / Qwen3.6 / Qwen3.8-27B | `qwen35`, `qwen35moe`                 | hybrid gated-DeltaNet + attention; dense + MoE — [`docs/models/qwen35.md`](docs/models/qwen35.md)                                                                                                                                                                                                                                                                                                                                                                              |
| Qwen3-Next                      | `qwen3next`                           | hybrid grouped-head gated-DeltaNet + Q-gated full attention with partial NEOX RoPE, softmax MoE + sigmoid-gated shared expert, and skipped NextN blocks; synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                                                                                                                   |
| LFM3                            | `lfm3`                                | gated short-conv layers + head-gated SWA/full attention                                                                                                                                                                                                                                                                                                                                                                                                                        |
| DiffusionGemma                  | `diffusion-gemma`                     | block text-diffusion MoE, entropy-bound denoise decode — [`docs/models/diffusion-gemma.md`](docs/models/diffusion-gemma.md)                                                                                                                                                                                                                                                                                                                                                    |
| BitNet b1.58                    | `bitnet`, `bitnet-b1.58`              | ternary `TQ2_0` weights; SiLU and squared-ReLU FFN variants — [`docs/models/bitnet.md`](docs/models/bitnet.md)                                                                                                                                                                                                                                                                                                                                                                 |
| DeepSeek V1–V3.2                | `deepseek`, `deepseek2`, `deepseek32` | softmax MoE + shared expert / MLA + YaRN / lightning indexer; V1 CPU-tested, V2–V3 on V2-Lite, V3.2 synthetic only — [`docs/models/deepseek.md`](docs/models/deepseek.md)                                                                                                                                                                                                                                                                                                      |
| Mistral Small 4                 | `mistral4`                            | DeepSeek2-style MLA, YaRN and group-limited MoE; synthetic files checked against llama.cpp on the CPU; not run from a real file, and GPU runs may [overflow](docs/backlog/gpu-large-activation-overflow.md)                                                                                                                                                                                                                                                                    |
| Mistral Large 4                 | `mistral-large4`                      | lite absorbed MLA with per-head position-dependent SSMax on attention and indexer queries, mixed RoPE/NoPE layers (`attention.rope_pattern`), cross-layer `attention.kv_source_map`, shared `attention.indexer.types`, `rope_freqs.weight` + YaRN, sigmoid MoE + shared expert, and `final_logit_softcapping`; synthetic uniform and mixed files checked against llama.cpp on the CPU and against the CPU on Vulkan; real-file and Metal checks open                           |
| OpenAI gpt-oss                  | `gpt-oss`                             | alternating sliding-window attention with sinks, biased routed MoE; experts resident on one device; CPU logits of gpt-oss-20b close to llama.cpp's; harmony replies split into reasoning, answer and tool calls — [`docs/models/gpt-oss.md`](docs/models/gpt-oss.md)                                                                                                                                                                                                           |
| MiniMax M2                      | `minimax-m2`                          | GQA with full-projection QK-norm, partial RoPE, and routed-only MoE (`exp_probs_b` bias); synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                                                                                                                                                                                  |
| MiniMax M3                      | `minimax-m3`                          | GQA with per-head pre-RoPE QK-norm, partial NEOX RoPE, MiniMax Sparse Attention (MSA: `attention.indexer.*` dedicated indexer K cache + block-sparse top-k selection on sparse layers vs dense GQA otherwise), and `swigluoai` leading dense + routed/shared-expert MoE; synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                   |
| ByteDance Seed-OSS              | `seed_oss`                            | dense GQA with NEOX RoPE, `post_attention_norm` pre-FFN RMSNorm, SiLU FFN, optional Q/K/V biases, and optional `output.weight` fallback; synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                                                                                                                                   |
| StepFun Step-3.5-Flash          | `step35`                              | SWA/full hybrid with per-layer head counts and partial NEOX RoPE, optional Q/K RMSNorm, head-wise sigmoid attention gate, post-SiLU SwiGLU clamps, dense lead + sigmoid MoE with `exp_probs_b` bias and ungated shared expert; synthetic files checked against llama.cpp on the CPU and against the CPU on Vulkan; Metal and real-file checks open                                                                                                                             |
| Tencent Hunyuan                 | `hunyuan-dense`, `hunyuan-moe`        | GQA with post-RoPE per-head QK-norm and NEOX RoPE; dense SwiGLU FFN (`hunyuan-dense`) and softmax-gated MoE summed with an ungated shared SwiGLU FFN (`hunyuan-moe`); synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                                                                                                      |
| Tencent Hy3 / Hy-MT3            | `hy_v3`                               | GQA with pre-RoPE per-head Q/K RMSNorm and NEOX RoPE, optional leading dense SiLU blocks, sigmoid MoE with `exp_probs_b` selection bias, fused or split expert banks, ungated shared SiLU FFN, and skipped NextN blocks; synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                                                   |
| Tencent Hy4                     | `hy_v4`                               | iHC residual streams (`HyperConnectMixIndep`/`PostIndep`), absorbed NORM-RoPE gated MLA (`attn_gate` + `attn_sinks`), optional DSA lightning indexer (`full`/`shared` layers, LayerNorm `k_norm`), leading dense blocks, and shared-expert MoE with `swiglu_clamp_exp`; synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                    |
| Tencent Hy4-Flash               | `hy_v4_flash`                         | hybrid SWA + pooled-sparse-indexer MLA (`IndexPool` packed `[value \| gate]` cache, per-channel softmax with `kpool_ape`, optional tail cells), per-layer head counts, sandwich norms (`post_attention_norm`/`post_ffw_norm`), iHC, LatentMoE (`ffn_routed_down`/`up`), optional IMROPE sections, and Engram PLE n-gram lookup tables on CPU; synthetic files checked against llama.cpp; GPU and real-file checks open                                                         |
| Xiaomi MiMo-V2                  | `mimo2`                               | alternating SWA/full GQA (dual RoPE bases, partial NEOX RoPE, optional `attn_sinks`, `attention.value_scale`, fused `attn_qkv` or split Q/K/V), dense and sigmoid-routed MoE (`exp_probs_b.bias`), inline NextN blocks skipped; synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                                            |
| Z.ai GLM-5 / GLM-5.2            | `glm-dsa`                             | absorbed MLA with mandatory `q_lora_rank`, NORM-RoPE DSA lightning indexer (`attention.indexer.types` full vs mask-sharing layers), leading dense SiLU blocks, default-sigmoid MoE + ungated shared expert, skipped trailing NextN blocks; synthetic full and shared files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                 |
| Z.ai GLM-5.3-Flash / GLM-5.4    | `glm5-next`                           | KDA recurrent layers (`kda.gate_lower_bound`, factored decay/output gates) interleaved with nope-only absorbed MLA layers carrying a `kpool` pooled-key DSA indexer (`full`/`shared` types, `indexer_compressor_gate`/`ape`, `kpool_select_tail`), Sinkhorn mHC residual streams + mean head collapse, leading dense SiLU blocks, clamped sigmoid MoE + ungated shared expert, and skipped NextN blocks on CPU; synthetic files match llama.cpp; GPU and real-file checks open |
| Moonshot Kimi-Linear            | `kimi-linear`                         | Kimi Delta Attention (KDA) recurrent layers interleaved with unroped absorbed MLA layers, leading dense SiLU blocks, and sigmoid-routed MoE + ungated shared expert on CPU; synthetic files match llama.cpp; GPU and real-file checks open                                                                                                                                                                                                                                     |
| Moonshot Kimi-K3 / Kimi-K3.1    | `kimi-k3`, `kimi-k31`                 | hybrid KDA (1-D `ssm_a`, full-rank `ssm_g`, optional `kda.gate_lower_bound`) + NoPE MLA (optional Q-LoRA and `attn_gate`), cross-layer residual attention (`attn_res.block_size`), LatentMoE + `situ` activation, and K3.1 unroped DSA lightning indexer (`attention.indexer.types` `full`/`shared`) on CPU; synthetic files match llama.cpp; GPU and real-file checks open                                                                                                    |
| NVIDIA Nemotron-H / Nemotron-3  | `nemotron_h`, `nemotron_h_moe`        | hybrid Mamba-2 selective scan + NoPE GQA + ungated ReLU² dense FFN or sigmoid MoE (optional latent bottleneck + ungated ReLU² shared expert) with skipped NextN blocks; synthetic files checked against llama.cpp on the CPU; GPU and real-file checks open                                                                                                                                                                                                                    |
| DeepSeek V4                     | `deepseek4`                           | every tier on CPU; synthetic files match llama.cpp, V4-Flash `Q2_K_S` streams from disk on CPU ([`docs/perf/cpu.md`](docs/perf/cpu.md)), no oracle — [`docs/models/deepseek-v4.md`](docs/models/deepseek-v4.md)                                                                                                                                                                                                                                                                |
| DeepSeek V4.1                   | `deepseek41`                          | single-pass mHC, shared KV/indexer source layers, optional candidate-block indexer selection, and Engram PLE n-gram heads on CPU; synthetic files match llama.cpp; GPU and real-file checks open                                                                                                                                                                                                                                                                               |

Fine-tunes on these backbones run unchanged: **Ornith-1.0** on `qwen35` (9B) and
`qwen35moe` (35B), Prism ML's **Ternary-Bonsai 2** (`qwen35`) and the
1-bit/ternary Bonsai lines ([`docs/models/bonsai.md`](docs/models/bonsai.md)).
MTP-head models run the ordinary decode path; MTP speculative decoding is parked
([`docs/models/mtp.md`](docs/models/mtp.md)).

## Serving & configuration

```bash
infr serve unsloth/Qwen3-14B-GGUF:Q4_K_M          # default: 127.0.0.1:8080
curl -s localhost:8080/v1/chat/completions \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"Hi"}],"stream":true}'
infr launch claude unsloth/Qwen3-14B-GGUF:Q4_K_M  # Claude Code on an ephemeral port, 2 slots
infr launch codex unsloth/Qwen3-14B-GGUF:Q4_K_M   # Codex on an ephemeral port, 2 slots
infr launch hrdr unsloth/Qwen3-14B-GGUF:Q4_K_M    # hrdr on an ephemeral port, 2 slots
infr launch opencode unsloth/Qwen3-14B-GGUF:Q4_K_M # opencode on an ephemeral port, 2 slots
```

`infr serve` is a drop-in backend for OpenAI-API clients (Codex, hrdr, opencode,
...): `/v1/responses`, `/v1/chat/completions` and `/v1/completions` with
streaming, a persistent KV prefix cache (common-prefix diff), tool calling,
`logprobs`, structured output, `reasoning_effort`, optional API keys, and
`/v1/models`, `/health`, `/metrics`, `/status`. Anthropic-API clients have
`/v1/messages`, streamed or not, and `/v1/messages/count_tokens`
([`docs/server.md`](docs/server.md)), Claude Code among them
([Using Claude Code](docs/server.md#using-claude-code));
`infr launch <claude|codex|hrdr|opencode> <model>` starts the server and opens
the chosen harness already pointed at it.

Everything else is one typed value resolved from four layers, later wins:
`defaults < TOML < INFR_* env < CLI flags / --set`. The config file is the first
existing of `--config <PATH>`, `./infr.toml`, then
`$XDG_CONFIG_HOME/infr/config.toml` (else `~/.config/infr/config.toml`).
`--set <config.path>=<value>` reaches any knob
([`docs/config.md`](docs/config.md),
[`docs/kernel-tuning.md`](docs/kernel-tuning.md), `infr.example.toml`).

## Performance

Headline numbers from `infr compare --standard` against llama.cpp's
`llama-bench` (raw `t/s` for both). Full tables with provenance and load
readings: [`docs/perf/devices/`](docs/perf/devices/), index
[`docs/perf/results.md`](docs/perf/results.md). Compare ratios within one sweep
only; for `infr`-vs-`infr`, run an A/B on one tree.

- **RX 7900 XTX (RDNA3, 24 GB), Linux Mesa RADV 26.3.3, 2026-12-26 at `25f3a9b5`
  / `4f919cdc` vs llama.cpp `7b923e60af`, ABBA `-r 3`** —
  [`docs/perf/devices/rx7900xtx-radv.md`](docs/perf/devices/rx7900xtx-radv.md):
  Qwen3-8B `Q4_K_M` `pp512@d0` 3,937 / 3,078 t/s (1.28×), `pp512@d16k` 2,003 /
  1,523 (1.32×), `tg128@d0` 149 / 146 (1.02×); Qwen3-30B-A3B MoE `pp512@d16k`
  1,762 / 1,534 (1.15×), shallow decode behind (`tg128@d0` 217 / 245, 0.89×);
  ERNIE-4.5-0.3B-PT `F16` `pp512@d16k` 10,222 / 7,277 (1.41×), behind shallow
  (`pp512@d0` 24,770 / 36,301, 0.68×); Prism Bonsai ahead on decode
  (`Bonsai-1.7B` `Q1_0` `tg128@d0` 690 / 628, 1.10×) and behind on prefill
  (`pp512@d0` 5,931 / 11,960, 0.50×), vs the Bonsai fork `ba8becb`.
- **Same GPU, Windows AMD driver 2.0.353, 2026-12-05 vs llama.cpp `5676dfbe0`**
  ([`docs/perf/devices/rx7900xtx-amdwin.md`](docs/perf/devices/rx7900xtx-amdwin.md)):
  88 wins, 1 tie, 7 losses across all 96 rows; dense prefill ahead (`Qwen3-8B`
  `Q6_K` `pp512` 2,755 / 2,122 t/s, 1.30×), decode ahead (`Qwen3-0.6B` `Q4_K_M`
  `tg128` 617 / 581, 1.06×), context load ahead (`Qwen3-0.6B` `Q4_K_M`
  `load@16k` 5,911 / 3,704, 1.60×).
- **Ryzen 9 9950X3D iGPU (Raphael RDNA2), Linux Mesa RADV 26.3.3, 2026-12-26 at
  `4f919cdc` vs llama.cpp `7b923e60af`, ABBA `-r 3`** —
  [`docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`](docs/perf/devices/raphael-radv-ddr5-6000-64gb.md):
  Qwen3-1.7B `Q4_K_M` level shallow (`pp512@d0` 248 / 251, 0.99×; `tg128@d0`
  30.4 / 30.0, 1.01×) and ahead on short turns (`pp2@d0` 62.7 / 46.0, 1.36×;
  `pp16@d0` 150 / 99.7, 1.51×).

Reproduce: [`docs/perf/benchmarking.md`](docs/perf/benchmarking.md); method and
dead ends: [`docs/perf/playbook.md`](docs/perf/playbook.md).

## Building

```bash
cargo build --release -p infr-cli   # → target/release/infr
```

Needs Rust 1.98+ and `glslc` (shaderc), which compiles the compute shaders at
build time; at runtime only a GPU driver is required. Per-OS prerequisites,
known-good shaderc versions and Windows setup: [`docs/setup.md`](docs/setup.md).

## Documentation

Full index: [`docs/README.md`](docs/README.md). Guides: [setup](docs/setup.md),
[config](docs/config.md), [kernel tuning](docs/kernel-tuning.md),
[server](docs/server.md) and [architecture](docs/architecture.md); model
families and [adding one](docs/models/adding-an-architecture.md) in
[`docs/models/`](docs/models/); backends in [`docs/backends/`](docs/backends/);
results and benchmarking in [`docs/perf/`](docs/perf/README.md); tests in
[`docs/testing/`](docs/testing/); internals in
[`docs/internals/`](docs/internals/); open work in
[`docs/plan/`](docs/plan/README.md) and
[`docs/backlog/`](docs/backlog/README.md); sponsoring in
[`docs/sponsoring.md`](docs/sponsoring.md).

## Sponsoring

Two things are blocked on hardware the project lacks: Metal performance work
needs a Mac, and NVIDIA kernel tuning needs a card with more than the 2 GB here.
[`docs/sponsoring.md`](docs/sponsoring.md) says what each piece unblocks; you
can help through [GitHub Sponsors](https://github.com/sponsors/mxaddict).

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
