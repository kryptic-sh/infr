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
  Always use this fork's `llama-bench` as the baseline for Bonsai performance
  comparisons — never upstream `ref/llama.cpp`, because the fork carries better
  overall Bonsai support — and record the fork and commit in the run's
  provenance. Also used for Bonsai kernel and format research (`Q2_0`, `PQ2_0`,
  `PTQ1_0`, ternary/1-bit Bonsai and Bonsai 2/2.5).
- **`ref/transformers`** — Hugging Face Transformers (Apache-2.0), cloned into
  the gitignored `ref/` directory
  (`git clone --depth 1 https://github.com/huggingface/transformers ref/transformers`).
  The reference for Hugging Face safetensors directories (`config.json`,
  tokenizers, chat templates) and the FP8 / GPTQ / AWQ encodings
  ([model-formats](../plan/model-formats.md)).
- **`ref/diffusers`** — Hugging Face Diffusers (Apache-2.0)
  (`git clone --depth 1 https://github.com/huggingface/diffusers ref/diffusers`).
  The reference for diffusion pipelines, FLUX.2 Klein / Bonsai Image first
  ([image-generation](../plan/image-generation.md)).
- **`ref/mlx`** and **`ref/mlx-lm`** — Apple's MLX and its LLM package (MIT)
  (`git clone --depth 1 https://github.com/ml-explore/mlx ref/mlx`,
  `git clone --depth 1 https://github.com/ml-explore/mlx-lm ref/mlx-lm`). The
  reference for MLX quantized packs ([model-formats](../plan/model-formats.md)).
- **`ref/exllamav3`** — ExLlamaV3 (MIT)
  (`git clone --depth 1 https://github.com/turboderp-org/exllamav3 ref/exllamav3`).
  The reference for the EXL3 format ([model-formats](../plan/model-formats.md)),
  which llama.cpp does not read.
- **`ref/stable-diffusion.cpp`** — stable-diffusion.cpp (MIT)
  (`git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp ref/stable-diffusion.cpp`).
  The reference for FLUX GGUF tensor layouts and a C++ diffusion baseline
  ([image-generation](../plan/image-generation.md)); its Vulkan build is the
  same-hardware speed baseline for image generation, as llama.cpp's is for text.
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
- **The BitNet reference logits** come from `scripts/bitnet_reference.py`, which
  calls transformers' BitNet modules on the safetensors file of
  `microsoft/bitnet-b1.58-2B-4T`; its header has the command and the files to
  download. It imports torch, transformers and safetensors, so `ref/.venv`'s
  recipe above serves; the committed fixture was made with torch 2.16.0+cpu and
  transformers 5.27.1 ([`../models/bitnet.md`](../models/bitnet.md)).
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
  [model-formats](../plan/model-formats.md) S7a records what is needed to
  regenerate and check one. `scripts/exl3_dump_tensors.py` dumps single
  reconstructed tensors (layer linears and a few head column blocks) from the
  same environment, for [model-formats](../plan/model-formats.md) S7b-2's
  dequant test: run it the same way, then point `INFR_EXL3_TENSOR_DUMP` at its
  output directory. It records whether ExLlamaV3's CUDA reconstruct and
  `tests/testlib/trellis.py` agree bit for bit.
- **The DiffusionGemma fork of llama.cpp** (llama.cpp PR #24423, the author's
  checkout; not under `ref/`) — which never merged upstream. Its
  `llama-diffusion-cli` is the oracle for `arch=diffusion-gemma`, resolved via
  `INFR_LLAMA_DIFFUSION_CLI` > `PATH` > the fork's build dirs — see
  `ModelBench::llama_diffusion_cli_path` and
  [`perf/benchmarking.md`](../perf/benchmarking.md).
- **`ref/`** in this repo — vendored reference C++ sources, read-only.

The DiffusionGemma model spec (canvas length, mask token, entropy-bound
defaults, the `<|turn>` / `<|channel>` / `<|tool_call>` wire format) is **not
duplicated here** — it is in
[`docs/models/diffusion-gemma.md`](../models/diffusion-gemma.md), alongside the
denoise-graph design. Read those values from GGUF metadata at runtime; do not
hardcode them.

## transformers' in-tree LFM3 rotates every rope pair

Recorded 2026-12-06, when LFM3's rope was checked against transformers and
llama.cpp:

An upstream transformers discrepancy, not an infr defect. Already reported
upstream as huggingface/transformers PR #50853 (2026-11-17), which LiquidAI
acknowledged as a known discrepancy to be fixed by changing the Hub config's
`rope_type` to `proportional`; infr's loader accepts both. With the owner's OK
we added the numbers below there (2026-12-06,
https://github.com/huggingface/transformers/pull/50853#issuecomment-7458072883)
instead of opening a duplicate.

`LiquidAI/LFM3-1.7B`'s `config.json` sets the full-attention rope to
`rope_type: default` with `partial_rotary_factor: 0.5`. llama.cpp's converter
writes `rope_freqs` (1.0 for the first 32 of 64 pairs, then 1e30), so the rest
stay unrotated, and infr does the same for a GGUF and for a directory. The
publisher's own modeling code does the same: the repo's `auto_map` files
(`modeling_lfm3.py`, `configuration_lfm3.py`), which the model card loads with
`trust_remote_code=True`, rotate the first `int(0.5 × head_dim) // 2` pairs on
the full head-dimension progression and zero the rest. Those files are not in
the cached snapshot (`infr pull` fetches only what the loader reads); they were
fetched from the repo and read, never run.

transformers 5.26.0 (the `ref/.venv` install, not the `ref/transformers`
checkout) differs: its in-tree `Lfm3RotaryEmbedding` sends `default` to a
`compute_default_rope_parameters` that ignores `partial_rotary_factor`, so all
64 pairs rotate. Only its `proportional` type is the half rotation; `Lfm3Config`
defaults to it, but only for a config with no `rope_parameters`, and this
checkpoint has them, so the loaded config keeps `default`.

Measured 2026-12-06 on CPU: llama.cpp `5676dfbe0` `llama-debug --save-logits` on
`LFM3-1.7B-BF16.gguf` gave the token ids (378, past the 256-token window) and
its last-row logits; transformers ran `Lfm3ForCausalLM` (in-tree,
`trust_remote_code=False`, f32, eager attention) on the same ids; infr's numbers
come from `cpu_prefill_matches_llama_debug_dump_lfm3`
(`cpu_backend/llama_dump.rs`) on the same dump (where that test then fails its
F16-file bound, `LFM3_F16_MAX_ABS` (`cpu_backend/llama_dump.rs`), because of
llama.cpp's own BF16 offset below). The largest absolute logit difference over
infr's top-5 ids: 0.26 for transformers as shipped, 0.0015 for transformers with
the type forced to `proportional`. Against llama.cpp over the whole vocabulary:
as shipped, max |Δ| 0.48, KL 6.8e-3, top-5 4/5; `proportional`, max |Δ| 0.12, KL
3.0e-4, top-5 5/5; infr, max |Δ| 0.12, top-5 5/5. llama.cpp's BF16 CPU path sits
about 0.12 off both infr and transformers, which agree with each other to f32
noise. So LFM3 runs correctly in infr; transformers' in-tree class is a valid
reference for this checkpoint only with the type forced to `proportional`. The
scripts were not kept; repeat the check from this description.

## ERNIE 4.5 0.3B against llama.cpp's logits

Recorded 2026-11-13, infr's CPU against `llama-debug` dumps, llama.cpp
`5676dfbe0`; largest absolute logit difference and shared top-5:

| Prompt                            | F16         | Q4_K_M       |
| --------------------------------- | ----------- | ------------ |
| `The capital of France is`        | 0.0037, 5/5 | 1.17, 3/5    |
| `北京是中国的首都，它的历史`      | 0.0045, 5/5 | 0.91, 4/5    |
| `Once upon a time, … there lived` | 0.0057, 5/5 | not recorded |

The Q4_K_M differences are the size of llama.cpp's own CPU against Vulkan spread
on that file (1.2). With Q and K wrongly permuted, the F16 story prompt gives
4.27 and 4/5, while its probability cosine stays at 0.9992.

## The graph emitters read against llama.cpp

Recorded 2026-11-12 against llama.cpp `57291f2`: every graph emitter then in
`seam/runner/` was compared op by op with its llama.cpp builder, by reading.
DeltaNet, the DeepSeek MLA and V4 ratio-0 paths and the MoE routing of every MoE
architecture match. Left as they are:

- Two differences are numerically negligible: the form of the DeltaNet L2 norm's
  epsilon, and the clamp of the MoE renormalisation.
- A `qwen35` file whose `attention.recurrent_layers` is not the periodic layout
  is refused. No converter writes one.
- For a `llama4` file with `sliding_window == 0` llama.cpp makes the last layer
  NoPE and then asserts; infr ropes every layer. No such file is known.

Not read by that pass: the DiffusionGemma emitters, whose reference is a fork.
