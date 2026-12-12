# Reference implementations

Treat these checkouts as the source of truth over any summary in these docs.

- **`ref/llama.cpp`** — mainline, cloned into the gitignored `ref/` directory of
  this repository
  (`git clone https://github.com/ggml-org/llama.cpp ref/llama.cpp`).
  `src/llama-arch.cpp` (arch tables, tensor names, metadata keys) and
  `src/models/<arch>.cpp` (the per-arch forward pass) are what a port is diffed
  against. `build/bin/` holds `llama-cli` / `llama-bench`, the oracles
  `infr compare` shells out to.
- **`ref/llama.cpp-bonsai`** — Prism ML's llama.cpp fork for Bonsai models,
  cloned into the gitignored `ref/` directory
  (`git clone https://github.com/PrismML-Eng/llama.cpp ref/llama.cpp-bonsai`).
  Use this fork for Bonsai perf testing (`llama-bench` oracle) and kernel/format
  research (`Q2_0`, `PQ2_0`, `PTQ1_0`, ternary/1-bit Bonsai and Bonsai 2/2.5).
- **`ref/transformers`** — Hugging Face Transformers (Apache-2.0), cloned into
  the gitignored `ref/` directory
  (`git clone --depth 1 https://github.com/huggingface/transformers ref/transformers`).
  The reference for Hugging Face safetensors directories (`config.json`,
  tokenizers, chat templates) and the FP8 / GPTQ / AWQ encodings (plan 31).
- **`ref/diffusers`** — Hugging Face Diffusers (Apache-2.0)
  (`git clone --depth 1 https://github.com/huggingface/diffusers ref/diffusers`).
  The reference for diffusion pipelines, FLUX.2 Klein / Bonsai Image first (plan
  30).
- **`ref/mlx`** and **`ref/mlx-lm`** — Apple's MLX and its LLM package (MIT)
  (`git clone --depth 1 https://github.com/ml-explore/mlx ref/mlx`,
  `git clone --depth 1 https://github.com/ml-explore/mlx-lm ref/mlx-lm`). The
  reference for MLX quantized packs (plan 31).
- **`ref/exllamav3`** — ExLlamaV3 (MIT)
  (`git clone --depth 1 https://github.com/turboderp-org/exllamav3 ref/exllamav3`).
  The reference for the EXL3 format (plan 31), which llama.cpp does not read.
- **`ref/stable-diffusion.cpp`** — stable-diffusion.cpp (MIT)
  (`git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp ref/stable-diffusion.cpp`).
  The reference for FLUX GGUF tensor layouts and a C++ diffusion baseline (plan
  30); its Vulkan build is the same-hardware speed baseline for image
  generation, as llama.cpp's is for text.
- **`ref/.venv`** — the Python environment that runs the references above as
  oracles (outputs to compare against, never a dependency of infr), created from
  PyPI and PyTorch's own index only: `python -m venv ref/.venv`, then with
  `ref/.venv/Scripts/python` (`bin/python` off Windows):
  `-m pip install torch --index-url https://download.pytorch.org/whl/cpu` and
  `-m pip install transformers diffusers safetensors accelerate sentencepiece mlx`,
  plus `mlx-cpu` on Windows, where MLX's runtime library ships separately.
  Versions installed on 2026-12-06: torch 2.15.0+cpu, transformers 5.26.0,
  diffusers 0.43.0, safetensors 0.8.0, accelerate 1.16.0, mlx / mlx-cpu 0.32.5
  (CPU device). Run its scripts with `python -I`, and record the versions beside
  any result taken from it.
- **ExLlamaV3 as an oracle** needs a GPU build: CUDA (Turing, `sm_75`, and
  newer, Linux and Windows) or ROCm (Linux only). Upstream does not support ROCm
  on Windows, so the oracle runs on an NVIDIA card (checked on the MX550 laptop,
  2 GiB, Linux) or on Linux with ROCm (the RX 9060 XT box). It has its own
  environment, **`ref/.venv-exl3`**, apart from the CPU-only `ref/.venv` above:
  it pins torch to the CUDA build its wheel was made for. Recipe, as run on
  2026-12-08 (Python 3.14.10; installed from PyPI, PyTorch's index and
  ExLlamaV3's own GitHub release, never from `ref/exllamav3`'s source):
  `python -m venv ref/.venv-exl3`;
  `ref/.venv-exl3/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128`;
  download the release wheel
  `exllamav3-1.7.1+cu128.torch2.10.0-cp314-cp314-linux_x86_64.whl` from
  `https://github.com/turboderp-org/exllamav3/releases/download/v1.7.1/`, check
  its `sha256sum` against
  `675c3ec31657bffc8f4c7bb90cd53181c9c945d0570788844adea713de297de3`, and
  `pip install` that file. Where those came from: the wheel name and the sha256
  are the release asset's `digest` field in GitHub's API
  (`gh api repos/turboderp-org/exllamav3/releases/tags/v1.7.1`), and the
  downloaded file hashed to the same value; the tag `v1.7.1` is commit
  `0ae901ba08387d3b5d4237af0bd2d798ad75d22c` per
  `git ls-remote https://github.com/turboderp-org/exllamav3 refs/tags/v1.7.1`.
  Only torch and the wheel are pinned; the wheel's own dependencies resolved
  unpinned from PyPI. `pip freeze` of the result (NVIDIA CUDA libraries omitted,
  torch's own): annotated-types 0.8.0, anyio 4.16.0, click 8.5.1, cuda-bindings
  12.9.4, cuda-pathfinder 1.6.0, exllamav3 1.7.1+cu128.torch2.10.0, filelock
  4.2.4, fsspec 2026.9.0, h11 0.16.0, hf-xet 1.8.0, httpcore2 2.18.1, httpx2
  2.18.1, huggingface_hub 2.6.0, idna 3.21, Jinja2 3.1.6, llguidance 1.9.1,
  marisa-trie 1.4.2, markdown-it-py 4.3.0, MarkupSafe 3.0.3, mdurl 0.1.2, mpmath
  1.3.0, networkx 3.7, ninja 1.13.2, numpy 2.5.5, packaging 26.4, pillow 13.0.0,
  pydantic 2.14.4, pydantic_core 2.50.5, Pygments 2.21.0, PyYAML 6.0.4, rich
  15.0.0, safetensors 0.8.0, setuptools 78.1.0, sympy 1.14.0, tokenizers 0.23.3,
  torch 2.10.0+cu128, tqdm 4.70.1, triton 3.6.0, truststore 0.10.5,
  typing-inspection 0.4.5, typing_extensions 4.16.0. Driver 620.85.02 serves
  CUDA 12.8. Another Python version or a ROCm wheel needs the matching release
  asset (`+rocm10.0.torch2.13.0` for Linux ROCm) and a torch to match.
  `scripts/exl3_dump_logits.py` is the oracle: run it with `python -I` under
  `gatr job`, one GPU job at a time. It writes `<stem>.bin` (last-row f32
  logits), `<stem>-tokens.bin` (u32 ids) and `<stem>.json` (provenance), the
  files `llama_cpp_last_row_against_the_reference` reads. Dumps are not tracked;
  plan 31 S7a records what is needed to regenerate and check one.
  `scripts/exl3_dump_tensors.py` dumps single reconstructed tensors (layer
  linears and a few head column blocks) from the same environment, for plan 31
  S7b-2's dequant test: run it the same way, then point `INFR_EXL3_TENSOR_DUMP`
  at its output directory. It records whether ExLlamaV3's CUDA reconstruct and
  `tests/testlib/trellis.py` agree bit for bit.
- **The DiffusionGemma fork of llama.cpp** (llama.cpp PR #24423, the author's
  checkout; not under `ref/`) — which never merged upstream. Its
  `llama-diffusion-cli` is the oracle for `arch=diffusion-gemma`, resolved via
  `INFR_LLAMA_DIFFUSION_CLI` > `PATH` > the fork's build dirs — see
  `ModelBench::llama_diffusion_cli_path` and
  [`perf/benchmarking.md`](../perf/benchmarking.md).
- **`dgemma-openai-server.py`** — the original OpenAI shim prototype (channel
  split, `<|tool_call>` parsing), a scratch script on the author's machine that
  is not in this repository. Its logic now lives in `infr-chat` / `infr-server`.
- **`ref/`** in this repo — vendored reference C++ sources, read-only.

The DiffusionGemma model spec (canvas length, mask token, entropy-bound
defaults, the `<|turn>` / `<|channel>` / `<|tool_call>` wire format) is **not
duplicated here** — it is in
[`docs/models/diffusion-gemma.md`](../models/diffusion-gemma.md), alongside the
denoise-graph design. Read those values from GGUF metadata at runtime; do not
hardcode them.
