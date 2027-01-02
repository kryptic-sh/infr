# infr — architecture

Pure-Rust LLM inference engine. Vulkan-first, designed to run on any mainstream
GPU. The only non-Rust surface is the GPU driver (called through thin Rust FFI)
and the compute shaders (SPIR-V / MSL).

This is the whole-system shape in one place: what is built, the seams, the crate
layout and the CLI. It describes the tree and is checked against it; where a
claim names a file or a type, that is the authority. Current state of anything
performance-related is [`perf/`](perf/README.md), what is planned is
[`plan/`](plan/README.md), and the doc index is [`README.md`](README.md). The
procedure for adding a family is
[`models/adding-an-architecture.md`](models/adding-an-architecture.md).

---

## Vision

A from-the-metal inference server where **the server and model code never know
which GPU API is running underneath**. Vulkan first (covers AMD/NVIDIA/Intel),
then native Metal, **without touching any layer above the backend**.

The architecture is organized around four pluggable seams so that "add a GPU",
"add a model", "add a format", or "add a decode style" each means _implementing
one trait_, never refactoring the stack.

---

## What shipped

The original MVP targeted DiffusionGemma over Vulkan. It shipped — but the
autoregressive families landed first and are now the primary path. The original
milestone table is in `git log`:
`git log -S'Historical: the original milestones' -- docs/plan.md`.

| Dimension    | Original MVP                       | As built                                                                                                                                                                                                             |
| ------------ | ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Format       | GGUF                               | GGUF, and a Hugging Face directory of unquantised safetensors for `qwen2`, `qwen3`, `lfm3`; EXL3 (`qwen3` so far; CPU, and single-device Vulkan, not Metal)                                                          |
| Model source | HF + Ollama pull, or a local path  | **HF only** — `org/repo[:quant]`, or a local path. The Ollama registry client was dropped                                                                                                                            |
| Store        | infr's own OCI-style store         | the **shared HF Hub cache** (`$HF_HUB_CACHE` > `$HUGGINGFACE_HUB_CACHE` > `$HF_HOME/hub` > `~/.cache/huggingface/hub`) — see `infr-hub`                                                                              |
| Model        | DiffusionGemma                     | every arch string listed below, DiffusionGemma among them                                                                                                                                                            |
| GPU backend  | Vulkan on AMD (RADV)               | Vulkan (AMD/NVIDIA/Intel, incl. iGPU/UMA), native **Metal**, and a **CPU reference** — one `Backend` trait                                                                                                           |
| Decode       | diffusion (block denoise)          | autoregressive, block-diffusion, **and** speculative (`SpecChat` for `--draft`, `eagle3`/`dflash`/`gemma4-assistant`, `--spec-ngram`; self-speculative MTP via `INFR_MTP=1` — [`docs/models/mtp.md`](models/mtp.md)) |
| API          | OpenAI-compatible HTTP (streaming) | same, plus Anthropic's Messages API (streamed too), a persistent KV prefix cache and multi-slot serve                                                                                                                |
| Perf         | "correct and usable"               | benchmarked against llama.cpp per model × quant — [`perf/results.md`](perf/results.md)                                                                                                                               |

**Architectures accepted today** — what actually decides acceptance is the match
in `Config::from_gguf`; `arch::ALL` in `crates/infr-llama/src/arch.rs` lists the
same set, and the doc comment on each const says what makes that family
different:

`llama`, `mistral3`, `llama4`, `qwen2`, `qwen3`, `qwen3moe`, `gemma3`, `gemma4`
(dense / E2B / 26B-A4B MoE on the one string), `qwen35`, `qwen35moe`,
`diffusion-gemma`, `bitnet`, `bitnet-b1.58`, `smollm3`, `ernie4_5`,
`ernie4_5-moe`, `lfm3`, [`gpt-oss`](models/gpt-oss.md), and the DeepSeek line —
`deepseek`, `deepseek2`, `deepseek32`, `deepseek4`, plus `mistral4` on the
`deepseek2` path (synthetic files only) (status per stage in
[`docs/models/deepseek.md`](models/deepseek.md) and, for V4,
[`docs/models/deepseek-v4.md`](models/deepseek-v4.md): `deepseek4` runs every
layer tier on the CPU and on Metal, where no test compares a whole V4 model with
the CPU, and Vulkan refuses the compressed layers; the shipped V4-Flash file
runs on the CPU from disk, timings in [`docs/perf/cpu.md`](perf/cpu.md),
unchecked by any oracle).

Fine-tunes on those backbones run with no code change (Ornith-1.0 and
Ternary-Bonsai are the validated examples — see
[`models/qwen35.md`](models/qwen35.md) and
[`models/bonsai.md`](models/bonsai.md)).

---

## Architecture

Bottom-up. Each named trait is the seam where future variants plug in.

```
┌──────────────────────────────────────────────────────────────────────┐
│ infr-cli      pull / devices / tune / run / serve / multi / bench /   │
│               compare                                                 │
├──────────────────────────────────────────────────────────────────────┤
│ infr-server   axum + SSE: OpenAI /v1/*, /health, /status, /metrics    │  knows NOTHING about the GPU
├──────────────────────────────────────────────────────────────────────┤
│ infr-chat     chat templating (the GGUF's own jinja), tool-call bridge│
├──────────────────────────────────────────────────────────────────────┤
│ infr-llama    Config + the unified seam runner: builds the Graph,     │
│               loads weights, steps KV; autoregressive AND diffusion   │
├──────────────────────────────────────────────────────────────────────┤
│ infr-gguf     GGUF + HF safetensors/EXL3 directories -> one `Gguf`    │
├──────────────────────────────────────────────────────────────────────┤
│ infr-core     Tensor, dtypes/quant, Graph, Op, trait Backend, pagers  │
├──────────────────────────────────────────────────────────────────────┤
│ backends      infr-cpu (reference) / infr-vulkan / infr-metal         │  the ONLY GPU-aware layer
├──────────────────────────────────────────────────────────────────────┤
│ infr-plat     the OS seam (leaf): locks, memory probe, signals, paths │  the ONLY OS-specific code
├──────────────────────────────────────────────────────────────────────┤
│ shaders       GLSL -> SPIR-V (Vulkan), MSL (Metal)                    │  not Rust
└──────────────────────────────────────────────────────────────────────┘
```

Dependency rule: **everything above the backends is generic over `Backend`.**
The server crate has no dependency on a backend or on `infr-llama`: `infr-cli`
builds the model and hands the server a generator, so the server only ever sees
requests, chat text and token streams.

### The backend seam

Drawn at the level of **semantic tensor ops**: the model builds an ordered
op-list (`Graph`) over typed tensor handles; each backend compiles + executes it
however it likes. The as-built trait, op set, and the dtype-awareness decision
live in `crates/infr-core/src/graph/op.rs` (`Op`) and
`crates/infr-core/src/backend.rs` (`Backend::compile` / `execute` /
`execute_chain`) — read those, not a paraphrase.

Considered around this seam and declined (2026-12-21):

- **Moving serve's request handling out of the CLI crate** (`SeamGenerator`,
  `run_prepared`, the forced-tool fallback, the constraint retry, the logprob
  resolution, in `infr-cli/src/cmd/serve/`). In `infr-server` it would make the
  server crate depend on `infr-llama` and the GPU crates, which its crate doc
  rules out; in `infr-llama` it would make that crate depend on `infr-server`,
  where `ChatGenerator` lives.
- **Removing `OpDispatch` / `run_ops`** (`infr-core/src/exec.rs`), which has one
  production implementation, Metal's. It costs little; its module doc says why
  it is there.
- **Moving `Backend`'s paging predicates into `DeviceMemory`.** It churns the
  adapter and risks the decode replay, and enforces nothing new.
- **DiffusionGemma's CPU and Metal sessions running `Op::EbSample`.** They
  download the full logits for self-conditioning anyway, so the op would load
  them into the executor again on every step. They reduce on the host with the
  op's own row loop, `infr_cpu::eb_sample_rows`.

---

## Crate layout

The workspace members, from the root `Cargo.toml`:

```
infr/
├── crates/
│   ├── infr-core       # Tensor, dtypes/quant, Graph, Op, Backend trait, config, pagers, errors
│   ├── infr-plat       # the platform seam: every OS-specific call (leaf crate — docs/internals/infr-plat.md)
│   ├── infr-cpu        # Backend impl: the reference backend (also the correctness oracle)
│   ├── infr-vulkan     # Backend impl: ash + heapr + SPIR-V dispatch, VRAM/expert pagers
│   ├── infr-metal      # Backend impl: native MSL (Apple GPUs)
│   ├── infr-gguf       # WeightSource impl: GGUF parse, plus HF safetensors/EXL3 directories (+ `examples/dump.rs`)
│   ├── infr-hub        # model resolve + download into the shared HuggingFace Hub cache
│   ├── infr-llama      # Config, arch table, the unified seam runner, tokenizer (`tknz`), sampling, diffusion
│   ├── infr-chat       # chat templating + the tool-call dialects
│   ├── infr-server     # axum HTTP + SSE: the OpenAI and Anthropic APIs
│   ├── infr-cli        # the `infr` binary (clap subcommands)
│   ├── infr-prof       # per-op profiling front-end
│   ├── infr-prof-rt    # profiling runtime hooks
│   └── infr-testkit    # dev-dependency only: shared parity/case harness for backend tests
├── docs/               # the doc index: docs/README.md
├── ref/                # gitignored reference checkouts (see testing/reference-implementations.md)
└── scripts/            # perf sweep + profiling helpers
```

### One version for every crate

Decided by the owner on 2026-12-14, to keep one shared version:

Declined: a separate version per crate. Every published `infr-*` crate takes the
workspace version (`[workspace.package] version` in `Cargo.toml`) and is
published together on each release. Separate versions would let a crate that did
not change keep its number and skip the publish, but each cut would then need a
per-crate bump decision and matching internal version pins, and a wrong pin
publishes a crate that resolves to an incompatible sibling. Before 1.0 nearly
every change is breaking (AGENTS.md, "No backward compatibility before 1.0"), so
most crates would bump every release anyway, and no outside user is known to
depend on any `infr-*` crate on its own. Revisit at 1.0, or when one crate gains
outside users: then split that crate out into its own repository, as `heapr` and
`rngr` were, rather than unlinking every crate's version.

---

## Product surface (the `infr` CLI)

```bash
infr pull    <model-ref>        # download + cache (HF GGUF or safetensors repo, or a path)
infr devices                    # list the Vulkan GPUs (Linux/Windows), marking the default
infr run     <model-ref> [msg]  # interactive terminal chat (auto-pulls)
infr serve   <model-ref>        # HTTP API: OpenAI's, and Anthropic's Messages
infr multi   <spec>…            # data-parallel: MODEL[@VulkanN] per GPU, Vulkan only
infr tune <show|list|check|audit>  # the Vulkan tuning table: what matched, every parameter,
                                #   scoring a device against the CPU reference, auditing the rows
infr bench / infr compare       # tok/s benchmarks, and A/B against llama.cpp
```

**Model refs** match llama.cpp's `-hf`: `org/repo[:quant]`, quant
case-insensitive (`Q4_K_M` by default) or an explicit `*.gguf` filename; a bare
`hf:`/`huggingface:` prefix is accepted but optional; anything path-shaped is a
path. Parsing lives in `infr_hub::model_ref::ModelRef::parse`.

**Store:** the standard HuggingFace Hub cache, in HF's own
`models--<org>--<repo>/{blobs,snapshots,refs}` layout, so a model pulled by
`infr`, `llama.cpp` or `huggingface_hub` is downloaded once and shared. Located
by `infr_hub::store` (`$HF_HUB_CACHE`, else `$HUGGINGFACE_HUB_CACHE`, else
`$HF_HOME/hub`, else `~/.cache/huggingface/hub`) — `hub/` specifically, not the
`~/.cache/huggingface` root, whose other subdirectories (`xet/`, HF's chunk
store) belong to `huggingface_hub` and are never read or written by infr.
Resumable HTTP Range with a progress bar; gated repos authenticate with
`HF_TOKEN`.

Configuration (four layers, later wins: defaults < TOML file < `INFR_*` env <
CLI flags/`--set`) is documented in [`config.md`](config.md).

### A GUI: declined for now

Decided by the owner on 2026-10-28, to focus on infr as a service:

Declined: an infr chat app. Any chat GUI that speaks the OpenAI API (Open WebUI,
Jan, Chatbox, Msty) already works against `infr serve` through
`/v1/chat/completions` and `/v1/models`, so an infr chat app mostly duplicates
them. A native desktop app (Tauri, egui) would add a new dependency tree, per-OS
installers, code signing and notarization, and its own CI, all competing with
engine and backend work.

If it is reopened, the cheap shape is a status page compiled into the binary
(`include_str!`) and served at `/` by the existing axum router in
`crates/infr-server`, like llama-server's built-in UI, reading `GET /status` and
`GET /metrics` (built 2026-10-29 for operating the service; see
[`serve-metrics-gaps`](backlog/serve-metrics-gaps.md)). Model management (pull
with progress, cache listing, a fit estimate per quant) would come after that,
and a native wrapper only if there were demand for a tray app.

---

### Native CUDA, ROCm and MLX backends: not now

Decided by the owner on 2026-12-15: not now; look at it again when the hardware
is on the project.

- **ROCm.** infr had a native ROCm backend and removed it (`a9228208`): a second
  AMD backend cost more to maintain than it returned, and Vulkan reaches the AMD
  features infr uses (cooperative matrix, int8 dot, subgroups). A reason to
  reopen it is a measured AMD gap traced to a feature Vulkan cannot reach.
- **CUDA.** It exposes more of an NVIDIA card than Vulkan does, and llama.cpp's
  CUDA backend is reported to be faster than its Vulkan one there (not measured
  here). The project's only NVIDIA card is the 2 GB MX550, so CUDA kernels would
  ship untuned, and a second backend doubles every kernel and its accuracy
  gates. Its quantized GEMM picks threads, occupancy, tile I x J and stream-K
  from a table per microarchitecture, keyed on quant type and J
  (`ggml/src/ggml-cuda/mmq-config-*.cuh`). Stream-K is on in the Ampere table
  and off in the RDNA3 one. infr has split-K but no stream-K; whether it would
  win is unknown. The Vulkan kernels for NVIDIA come first. A reason to reopen
  it is infr matching llama.cpp's Vulkan backend on NVIDIA, with a card that can
  be measured.
- **MLX.** It runs its own Metal kernels, so as a backend it would add a C++
  dependency and no access to the hardware that `infr-metal` lacks. Its kernels
  (MIT) are a reference for tuning `infr-metal`. Loading MLX-format models is a
  separate matter (the model formats plan).

## Risks / open questions

- **Quant matmul correctness** — the classic footgun. Every quant type gets
  validated against the CPU dequant reference before it is trusted; the coverage
  table is in [`perf/kernels.md`](perf/kernels.md).
- **Graph abstraction vs perf** — the compile-once/execute-many design must not
  force per-op sync. Still the live tension in every perf slice.
- **Backend drift** — three backends behind one trait means an op can be right
  on CPU and wrong (or missing) on Vulkan or Metal. The parity tests are the
  only thing standing between that and a silent wrong answer.
- **Formats beyond GGUF** — safetensors is built only for `qwen2`, `qwen3` and
  `lfm3` ([model-formats](plan/model-formats.md) S1 to S2b), EXL3 only on CPU
  and single-device Vulkan (Metal and multi-device Vulkan refuse it, as does
  Vulkan for ExLlamaV3's padded widths); FP8, MLX packs and the other
  architectures are not. A directory is mapped onto the GGUF-shaped `Gguf`
  value, so a new format is a loader change, not a graph change, but each
  architecture needs its own `config.json` and tensor-name table.
