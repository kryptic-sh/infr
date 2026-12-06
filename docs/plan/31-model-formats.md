# 31 — Model formats beyond GGUF

**Status:** S1 done (unquantised safetensors directories for `qwen3`); S0 and
S2–S7 not started. This widens `B-SAFETENSORS-EXL3` (owner, 2026-11-26:
safetensors first, EXL3 after, and a plan plus a dependency policy before
either) to the other formats models now ship in (owner, 2026-12-06: "we will
need to add support for other formats as well"). Backlog entry
`B-MODEL-FORMATS`.

## Why

Models infr is asked to run increasingly ship without a GGUF, or with one only
from a third party:

- **Bonsai Image** (plan 30): diffusers FP16 safetensors, MLX 1- and 2-bit
  packs, gemlite INT1 / INT2 packs.
- **Qwen3.8:** `Qwen/Qwen3.8-27B-FP8` and `Qwen3.8-Flash-Next-FP8` are FP8
  safetensors; `lmstudio-community` and `mlx-community` publish MLX 4- to 8-bit
  packs.
- **EXL3** (issue #104), which llama.cpp does not read at all.

GGUF stays the primary format. The aim is that a model published in another
common format runs without a conversion step the user has to find, and that infr
keeps the accuracy rule while doing it.

## Two layers: the container and the encoding

`infr_core::loader::WeightSource` is already the seam: metadata, a tensor list,
`tensor_bytes(name)` and the chat template. GGUF is its one implementation
(`infr-gguf`). A new format is two separate things.

**Containers** (how tensors, metadata and the tokenizer are found):

| Container                           | Where the model description is                                           | Notes                                                      |
| ----------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------- |
| GGUF                                | in the file                                                              | have                                                       |
| Hugging Face directory, safetensors | `config.json`, `tokenizer.json`, `tokenizer_config.json` (chat template) | single file or sharded with `model.safetensors.index.json` |
| diffusers directory                 | `model_index.json`, one subdirectory per component                       | plan 30; each component is itself a safetensors directory  |
| stable-diffusion.cpp GGUF           | GGUF with Black Forest Labs tensor names                                 | plan 30, for FLUX denoisers                                |
| MLX directory                       | `config.json` with a `quantization` block                                | safetensors files with packed weights, scales and biases   |
| EXL3                                | safetensors plus its own quantization config                             | ExLlamaV3's own format                                     |

The safetensors container is an 8-byte length, a JSON header and the raw tensor
data. `serde_json` and `memmap2` are already workspace dependencies, so the
reader is small enough to write here rather than add a crate; that is the
dependency policy's first case.

**Encodings** (what a tensor's bytes mean):

| Encoding                                        | Seen in                                     | How infr takes it                                                  |
| ----------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------ |
| F32 / F16 / BF16                                | every unquantised safetensors file          | existing dtypes, as is                                             |
| FP8 E4M3 with block scales (128×128)            | Qwen FP8 releases, DeepSeek                 | a new dtype with kernels, unless an existing one holds it exactly  |
| NVFP4 / MXFP4                                   | compressed-tensors and ModelOpt checkpoints | the existing `Nvfp4` / `Mxfp4` when the bytes match, else a repack |
| Affine int with group scale (and zero or bias)  | MLX packs, GPTQ, AWQ                        | new dtypes per layout, or a lossless repack where one exists       |
| Ternary or binary with a per-128 scale          | Bonsai Image (MLX and gemlite), Bonsai 2    | `PTQ1_0` / `PQ2_0` / `Q1_0`, repacked losslessly                   |
| EXL3 (trellis codes behind a Hadamard rotation) | EXL3 models                                 | new dtype and kernels; the Hadamard op exists (`Op::Hadamard`)     |
| HQQ, gemlite packs                              | CUDA runtime packs                          | declined unless a model ships in no other form                     |

**The accuracy rule decides how an encoding lands.** A repack into an existing
dtype is allowed only when it is lossless, shown by a test that decodes every
block of a real file both ways and compares bit for bit. Anything else is a new
`DType` with a host dequant, CPU, Vulkan and Metal kernels, and tolerance rows,
the same way the Bonsai formats landed. A conversion that loses precision is
never done silently at load.

## What a Hugging Face directory needs beyond tensors

- **Metadata:** `config.json` mapped onto the keys each arch's `Config` reads
  from GGUF, by a table per arch. An arch with no table is refused by name.
- **Tensor names:** HF names mapped to the GGUF names the graph builders use,
  following llama.cpp's converter (`convert_hf_to_gguf.py` and
  `conversion/*.py`), including its permutes (Q/K rope order, split or fused
  QKV, expert stacking).
- **Tokenizer and chat template:** from `tokenizer.json` and
  `tokenizer_config.json`, through the tokenizer infr already has.
- **Streaming:** the same disk-to-RAM-to-VRAM tiers as GGUF. safetensors tensors
  are contiguous and aligned, so `tensor_bytes` can stay a mapped slice.
- **Pulling:** `infr pull` fetches a whole directory (shards, config and
  tokenizer files) into the same Hugging Face cache.

## Verification

Model files come only from official or reputable sources: the model's own
publisher (`Qwen/`, `google/`, `prism-ml/`, ...), `ggml-org`, `unsloth`,
`lmstudio-community` and `mlx-community`, never an individual's re-upload or
merge (owner, 2026-12-06). Only formats that hold data, not code, are read: no
pickle (`.bin`, `.pt`, `.pth`, `.ckpt`), and no `trust_remote_code` or other
code a repo ships is ever run.

While a format is being built, it is worked on with small samples: synthetic
files the tests write, and the smallest real model that uses the format (owner,
2026-12-06). Once a format works, it is tested on bigger files too (larger
models, many shards, the streaming tiers), as a separate step after the slice
lands.

- **Containers and name mapping:** the same model loaded from its safetensors
  and from llama.cpp's conversion of those safetensors gives identical tensors
  after mapping (bit for bit for unquantised weights), and identical logits on
  the CPU.
- **Encodings:** each new encoding is checked block by block against its
  reference dequant (transformers, MLX, ExLlamaV3), then logits against the
  reference runtime within a stated bound, then GPU tolerance rows.

## Slices

1. **S0: decisions.** The dependency policy (below) and the Python references
   (transformers, MLX's dequant, ExLlamaV3) on this box.
2. **S1: the safetensors container, unquantised.** A Hugging Face directory for
   `qwen3` (and its smallest model), single and sharded files, the config and
   name tables, the tokenizer and chat template. Checked against llama.cpp's
   conversion of the same directory. **Done.** The reader lives in `infr-gguf`
   (`safetensors.rs` for the container, `hf/` for the directory, the config and
   name table and the tokenizer) and builds the same `Gguf` value a GGUF file
   does, each safetensors file mapped as one shard, so every consumer of `Gguf`
   (the graph builders, the pager's disk tier, the weight watch) reads it
   unchanged; `Gguf::open` takes the directory. Checked on `Qwen/Qwen3-0.6B`
   (single file) and `Qwen/Qwen3-1.7B` (two shards) against unsloth's BF16 GGUFs
   (`crates/infr-llama/tests/hf_safetensors.rs`): identical tensors (the norms,
   which the converter widens to F32, value for value), metadata apart from a
   listed set of provenance and unsloth-specific keys, token ids, rendered chat
   prompts, and bit-identical CPU logits. Left for later: what `B-MODEL-FORMATS`
   lists under S1.
3. **S2: more archs and `infr pull` for directories.** Each arch infr has gets a
   config and name table, in the order people run them: `qwen35`, `gemma4`,
   `llama`, `lfm3`, then the rest. A new row needs: its `config.json` keys, its
   tensor-name table (and any converter transform, which the in-place reader
   cannot apply yet: see `B-MODEL-FORMATS`), its pre-tokenizer check, and a pair
   test like the qwen3 ones.
4. **S3: FP8 block-scaled.** `Qwen/Qwen3.8-27B-FP8`, with the RDNA4 FP8 math
   from `B-RDNA4-NEW-MATH` where the hardware has it.
5. **S4: NVFP4 / MXFP4 safetensors** onto the existing dtypes.
6. **S5: MLX packs.** The affine-int layouts at their bit widths and group
   sizes, and the Bonsai ternary packs repacked into `PTQ1_0` / `PQ2_0`.
7. **S6: GPTQ / AWQ**, if wanted after S5 (both are affine int with a group
   scale and zero, so they likely share S5's kernels).
8. **S7: EXL3**, against ExLlamaV3, reviewing the contributor's fork work
   (`exl3_dot.comp`, `exl3_hadamard.comp`) rather than starting over.

The diffusers directory and the stable-diffusion.cpp layout belong to plan 30.
They build on S1's container.

## When it is done

Issue #104 asked for EXL3 support. Once the formats in this plan are supported,
EXL3 included, post a comment on #104 summarising what infr now loads and close
it as done (owner, 2026-12-06).

## Decisions owed

- **The dependency policy** that `B-MODEL-FORMATS` asked for: what earns a
  dependency (hardened parsing of untrusted formats, versus arithmetic we
  already have), whether it must be optional, limits on its transitive tree,
  `unsafe`, and licences (`deny.toml`). The plan assumes no new crate for
  safetensors, since its header is JSON and `serde_json` is already here.
- **Python references:** decided (owner, 2026-12-06): transformers and MLX run
  as oracles from `ref/.venv`. ExLlamaV3 needs CUDA or ROCm; S7 first tries its
  ROCm build natively on Windows with AMD's Windows ROCm PyTorch wheels (owner,
  2026-12-06), checked with a small official EXL3 model, then WSL or the Linux
  RX 9060 XT box, or it stays source-only (see `docs/plan.md`, "Reference
  implementations").
- **Order:** S3 (FP8) is what Qwen3.8's official FP8 releases need, and S5 is
  what the Bonsai Image packs need; both can come before S2's later archs.
