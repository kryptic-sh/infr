# 31 — Model formats beyond GGUF

**Status:** S1 done (unquantised safetensors directories for `qwen3`); S2a done
(`qwen2`, and `infr pull` for directories); S2b done (tensor transforms,
`lfm3`); S7a done (the EXL3 oracle); S7b done (EXL3 directories are read and
validated, and a matrix dequantizes on the CPU against ExLlamaV3); S7c done (an
EXL3 model runs on the CPU, scored against ExLlamaV3); S7d-1 done (the tolerance
harness takes a model directory, and an EXL3 model runs on Vulkan on the dense
weights); S7d-2 done (the two EXL3 Vulkan kernels, checked against the host);
S7d-3 done (an EXL3 model runs on Vulkan on its packed trellis); S0, S2c–S2g,
S3–S6, S7d-4 and S7e not started. S7 (EXL3) is lifted ahead of the rest: the
owner's order of 2026-12-06 and 2026-12-07 (after the rope and correctness items
and `B108`); it needs only S1's container. This widens `B-SAFETENSORS-EXL3`
(owner, 2026-11-26: safetensors first, EXL3 after, and a plan plus a dependency
policy before either) to the other formats models now ship in (owner,
2026-12-06: "we will need to add support for other formats as well"). Backlog
entry `B-MODEL-FORMATS`.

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

Recorded on the S2b tree (2026-12-06):

- **Deliberately stricter than the converter:** a `chat_template` that is
  neither a string nor a list is refused at load; the converter warns and drops
  it.
- **Not carried:** `general.name` (the converter takes it from the directory or
  README; infr reads it only for the phi-3 and modern-bert special-token strip
  rules); the `general.sampling.*` keys (the CLI reads `generation_config.json`
  itself, and `infr pull` fetches it beside a directory).
- **Behaviour that surprised us:** unsloth's Qwen3 GGUFs differ from the
  publisher's files in `tokenizer.ggml.padding_token_id` (151654
  `<|vision_pad|>`, not 151643) and in `tokenizer.chat_template` (rewritten
  without `messages[::-1]` and `str.startswith`; it renders the same prompts in
  the cases tested), and lack the keys a current converter adds (`bos_token_id`,
  `add_eos_token`, `clean_spaces`, `normalizer.nfc`). `hf_safetensors.rs` lists
  each by name. The checkouts' `lm_head.weight` (tied) is not compared with
  `model.embed_tokens.weight`: transformers ignores it.
- **`infr compare <dir>`** hands the directory to llama-bench, which cannot read
  it; the CLI's oracle path is GGUF only.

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
   config and name table and a pair test like the qwen3 ones, in the sub-slices
   below. Each arch's twin is an unsloth, ggml-org or publisher BF16 GGUF where
   one exists; where only an F16 one does, the twin is made here with
   `ref/llama.cpp/convert_hf_to_gguf.py --outtype bf16` run by `ref/.venv`
   (`python -I` through a launcher that puts the converter's directory on
   `sys.path`), and kept in infr's cache directory under `twins/`
   (`~/.cache/infr/twins`); the llama.cpp commit and command are recorded beside
   the pair in `hf_safetensors.rs`. An F16 value comparison is only the fallback
   where conversion fails, and says so. Decisions (owner, 2026-12-06): no new
   protobuf crate (S2f hand-rolls the reader); q/k permuted at load rather than
   NEOX rope on this path, so the pair tests stay bit for bit; a float transform
   (`-exp`, `powf`) that differs from the converter's output is reported with
   the size of the difference before anything is done about it. Unverified items
   (gemma3's sliding-window rope base, qwen35's pre-tokenizer name, lfm3's and
   gemma4's base keys) are checked in their slices.
   - **S2a: `qwen2` and `infr pull` for directories. Done.** The qwen3 table
     with q/k/v biases and without q/k norms; the converter only renames
     (`Qwen2Model`), and infr's own load-time q/k permute applies as it does to
     a GGUF. The checkout's 1-D tensors stay BF16 where the converter writes
     F32, so `wload` widens a non-f32 `.bias` to f32 before the permute (every
     GPU `add_bias` reads f32). `infr pull org/repo` on a repo with no GGUF
     fetches a model directory: the side files the loader reads
     (`infr_gguf::hf_layout::SIDE_FILES`, the index, named chat templates), then
     the weight files the index names (or `model.safetensors`), then
     `generation_config.json`, then `refs/main`; a side file outside LFS is
     capped at the loader's JSON limit. A cached directory resolves to its
     snapshot. Checked on `Qwen/Qwen2.5-0.5B-Instruct` (0.98 GB) against a BF16
     twin made with llama.cpp `5676dfbe`: identical tensors (biases and norms
     value for value after the F32 widening), metadata apart from provenance and
     `general.sampling.*`, tokens, prompts, and bit-identical CPU logits.
   - **S2b: tensor transforms, with `lfm3`. Done.** A shape-only change adjusts
     `TensorInfo` with no copy (`Arch::gguf_shape`: LFM3's `conv.conv` loses its
     size-1 middle dimension, one that is not size 1 is refused). A tensor the
     converter computes is built at open and held by the `Gguf` beside the
     mapped files (`Gguf::with_built`, which refuses a name already taken and a
     byte count its dtype and shape do not take); it has no file range, so
     `TensorBytes::file_range` became an `Option` and `tensor_file_range`
     refuses it by name. `lfm3` (`infr-gguf`'s `hf::lfm3`): `rope_freqs.weight`
     (1.0 for `int(partial_rotary_factor × head_dim) // 2` pairs, then 1e30),
     `head_count_kv` per layer (0 on conv layers, INT32 as the converter writes
     it), `rope.dimension_count` = `head_dim`, `sliding_window_pattern` from
     `layer_types`, `sliding_window`, `shortconv.l_cache` = `conv_L_cache`,
     `rope.freq_base` / `freq_base_swa` from `rope_parameters`' two attention
     types (a full-attention type other than `default` / `proportional`, or a
     partial or non-default sliding rope, is refused: the converter has no keys
     for them). `model.embedding_norm` is the final norm (`output_norm`). Biases
     are refused (`LiquidAI/LFM3-1.7B` has none). Tokenizer: BPE, pre-tokenizer
     `lfm2` (llama.cpp's `LLAMA3` split), held to `ignore_merges = true` as that
     pre-type tokenizes; the qwen rows are now held to `false`. Not done: the
     converter's `lfm.` strip and media-prefix skip, which only the VL / audio /
     omni checkpoints need (their architectures are refused). Pair:
     `LiquidAI/LFM3-1.7B` and LiquidAI's own `LFM3-1.7B-BF16.gguf`: 155 tensors
     byte-identical (`rope_freqs` among them), 132 identical after the F32
     widening (norms and conv weights), metadata apart from provenance and
     `general.sampling.*`, tokens, prompts, the sampler, and bit-identical CPU
     logits.
   - **S2c: `llama`.** `LlamaModel.permute` on q and k (weights and biases) at
     load; `rope_type: llama3` writes no keys but a `rope_freqs.weight` computed
     as the converter does (f32 `base ** (arange / dim)`, then Python floats),
     compared value for value with the twin's; `vocab_size`,
     `rope.dimension_count`; `add_space_prefix` from `tokenizer_config`.
     Tokenizer: BPE, pre-tokenizer `llama-bpe`, BOS added: S1's "ByteLevel
     post-processor, so no BOS" rule becomes `SpecialVocab`'s reading of a
     `TemplateProcessing` post-processor. Pair: `unsloth/Llama-3.2-1B-Instruct`
     (Meta's is gated; 2.47 GB) and `unsloth/Llama-3.2-1B-Instruct-GGUF`
     `-BF16.gguf` (2.47 GB). `smollm3` (a llama subclass) rides along later:
     `HuggingFaceTB/SmolLM3-3B` and its twin are 6.1 GB each.
   - **S2d: `gemma4`.** `text_config` merged into the config; keys
     `shared_kv_layers`, `embedding_length_per_layer_input`,
     `sliding_window_pattern`, `key_length` / `value_length` = `global_head_dim`
     and the `_swa` pair = `head_dim`, per-layer `head_count_kv`,
     `rope.dimension_count` / `_swa`, `expert_feed_forward_length`, a per-layer
     `feed_forward_length` under `use_double_wide_mlp`. Tensors: no norm shift;
     `.weight` added to `per_dim_scale` / `layer_scalar`; `router.scale` and
     `per_expert_scale` renamed; `rope_freqs` synthesized for `proportional`
     rope; vision and audio dropped. Tokenizer `gemma4` from `tokenizer.json`
     (`LlamaHfVocab`), seven channel / tool tokens USER_DEFINED, BOS added.
     Pair: `google/gemma-4-E2B-it` (10.2 GB) and `unsloth/gemma-4-E2B-it-GGUF`
     `-BF16.gguf` (9.3 GB).
   - **S2e: `qwen35`.** `text_config`; keys `ssm.conv_kernel`, `ssm.state_size`,
     `ssm.group_count`, `ssm.time_step_rank`, `ssm.inner_size`, recurrent layers
     from `layer_types`, `full_attention_interval`, `rope.dimension_count` =
     `head_dim × partial_rotary_factor`, `rope.dimension_sections` (default
     `[11, 11, 10, 0]`). Tensors: `A_log` → `-exp(A_log)`, `dt_bias` →
     `dt_proj.bias`, `conv1d` squeezed, `+1` on every norm but
     `linear_attn.norm`, the V heads reordered from grouped to tiled (the V rows
     of `in_proj_qkv`; `in_proj_z`, `in_proj_a`, `in_proj_b`; `A_log`,
     `dt_bias`; the V channels of `conv1d`; the columns of `out_proj`), `mtp.*`
     and the visual tensors dropped. The twin keeps `attn_qkv` / `attn_gate` and
     `ssm_alpha` / `ssm_beta` separate (the converter's newer merge is not
     followed). Pair: `Qwen/Qwen3.5-0.8B` (1.74 GB) and
     `unsloth/Qwen3.5-0.8B-GGUF` `-BF16.gguf` (1.51 GB).
   - **S2f: SentencePiece `tokenizer.model`, `gemma3`, `ernie4_5`.** A minimal
     protobuf reader for the pieces, scores and types, every length and varint
     bounded, tested on a real file and on malformed input. `gemma3`: `+1` on
     every norm (in f32, rounded to BF16 as torch does, then widened),
     `embed_tokens` cut to the real vocabulary (a row prefix), key defaults from
     `Gemma3Model`. Pairs: `unsloth/gemma-3-270m-it` (Google's is gated; 0.53
     GB) and `baidu/ERNIE-4.5-0.3B-PT` (0.72 GB), both against twins made here
     (only F16 GGUFs are published).
   - **S2g: MoE expert stacking** (`qwen3moe`, `qwen35moe`, gemma4 26B-A4B,
     `ernie4_5-moe`, mixtral): per-expert tensors stacked into one, and a fused
     `gate_up_proj` split at the halfway row. Stacking touches almost every
     weight, so it is a list of per-expert segments in `TensorInfo` read by the
     pager, not a copy. No small official sample exists (`Qwen3-30B-A3B` is 61
     GB in BF16), so synthetic tests first.
4. **S3: FP8 block-scaled.** `Qwen/Qwen3.8-27B-FP8`, with the RDNA4 FP8 math
   from `B-RDNA4-NEW-MATH` where the hardware has it.
5. **S4: NVFP4 / MXFP4 safetensors** onto the existing dtypes.
6. **S5: MLX packs.** The affine-int layouts at their bit widths and group
   sizes, and the Bonsai ternary packs repacked into `PTQ1_0` / `PQ2_0`.
7. **S6: GPTQ / AWQ**, if wanted after S5 (both are affine int with a group
   scale and zero, so they likely share S5's kernels).
8. **S7: EXL3** (built ahead of S2c–S6; see the status), against ExLlamaV3,
   written from ExLlamaV3's own sources (S7d) rather than from the issue #104
   contributor's fork. In sub-slices, each landing on its own:
   - **S7a, the oracle. Done 2026-12-08.** `ref/exllamav3` is cloned (MIT,
     checked 2026-12-07; in the README's Acknowledgments), and ExLlamaV3 1.7.1
     runs as the reference from `ref/.venv-exl3` on CUDA, on the MX550 laptop
     (Turing, 2 GiB). The recipe and pinned versions are in
     `docs/testing/reference-implementations.md`. `scripts/exl3_dump_logits.py`
     dumps an EXL3 model's last-row logits for a prompt, as llama.cpp's
     `llama-debug --save-logits` does for GGUF, with a provenance JSON. The dump
     is not tracked: regenerate it and check it against what is recorded here.
     - Model: `turboderp/Qwen3-0.6B-exl3`, branch `3.0bpw`, hub commit
       `d46a12a64d5a0a9a546d862855c8f390b16b7436`; `model.safetensors` sha256
       `9c0159c61063a9a2fa632f7e028eb0f1ce6fa75606859fe5d7f6bb773a56a730` (about
       595 MB; a `qwen3`, which the S1 container already reads).
     - Runtime: ExLlamaV3 wheel sha256
       `675c3ec31657bffc8f4c7bb90cd53181c9c945d0570788844adea713de297de3`, torch
       2.10.0+cu128, no KV cache (`attn_mode` `flash_attn_nc`).
     - Prompt: `The capital of France is`, no BOS, token ids
       `[785, 6722, 315, 9625, 374]`.
     - Dump: 151936 f32 logits (the config's `vocab_size`), all finite, top-5
       ` Paris` (16.19), ` the`, ` `, ` in`, ` located`. `.bin` sha256
       `3e5846a4c3c50167c97b5eb8b6afc66e5b747dbc925c7466ba51d250ff0f66e7`;
       `-tokens.bin` sha256
       `5d2eb20a2c858ea86a32b984887767141c5b02b7530bdcc42b0fa31d31cee0d0`.
     - Determinism: those hashes are from the MX550 (compute capability 7.5,
       driver 620.85.02, CUDA 12.8). Two runs there were bit-identical, and a
       rebuilt environment reproduced the same hash. ExLlamaV3's
       `doc/env_vars.md` (section `EXL3_MOE_FUSED_DET`, which defaults to the
       deterministic path) names MoE prefill (float atomics) as the only source
       of run-to-run nondeterminism on the GPU prefill path, and this model is
       dense. The same file names specific kernels as bit-identical across GPU
       architectures (the Qwen3.8 gated-residual mix, section
       `EXL3_GR_MIX_TILED`), but says nothing for this model as a whole, so a
       dump from another GPU may differ in the last bits and is compared within
       the tolerance, never by hash.
   - **S7b, reading the format**, in two slices. **Done 2026-12-08.**
     - **S7b-1, read and refuse. Done 2026-12-08.** An EXL3 directory opens and
       is validated, strictly, on the S1 container (`infr-gguf`'s `hf/exl3.rs`).
       `config.json`'s `quantization_config` must have `quant_method` `exl3`,
       version `0.0.1` and no key beyond the converter's; each linear's
       `.trellis` (int16, `[in/16, out/16, 16*K]`), `.suh` (F16, `in`) and
       `.svh` (F16, `out`) become one `DType::Exl3` weight over the trellis
       bytes (zero-copy, no block geometry: `block_layout` is `(0, 0)` and every
       per-row path refuses it), with the scale vectors as F16 tensors
       `<weight>.exl3_suh` / `.exl3_svh` and an `Exl3Weight` in
       `Gguf::exl3_weights()`. The stored `lm_head` is the output head whatever
       `tie_word_embeddings` says (ExLlamaV3's rule; plain safetensors keep
       transformers' tie). `quantization_config.json`'s `tensor_storage` is
       checked against the header, both ways. Refused by name: half-integer and
       out-of-range `K`, the `mcg` and `mul1` codebooks (their markers are
       validated first; only the default 3inst, no marker, is read), a linear's
       `.bias`, `.scale` and legacy `.su` / `.sv`, an incomplete linear, a width
       that is not a multiple of 128, and any other `quantization_config` key or
       version. The container reads `I16` only for a `.trellis` and `I32` only
       for a marker. `SeamModel::load_with` refused an EXL3 model for a run
       until S7c. Tests: synthetic directories for every refusal, and the S7a
       model's header (`INFR_EXL3_DUMP_MODEL`, 197 linears at `K` 3 and 6, no
       markers). Not done: any decode.
     - **S7b-2, the dequant and its oracle. Done 2026-12-08.** `infr_gguf::exl3`
       (`crates/infr-gguf/src/exl3.rs`) decodes a whole EXL3 matrix on the CPU,
       transcribed from ExLlamaV3's `tests/testlib/trellis.py` (MIT notice in
       the file header): `codebook_3inst` (`decode`), `TILE_PERM` (`tile_perm`),
       `dequant_exl3_rotated` (`dequant_rotated`, fp16 `W_hat`; the private
       `unpack_tile`, the ring bitstream, is its `unpack` step) and
       `dequant_exl3` (`dequant`, the full f32 `W` in `[in, out]` order, `suh`
       on the rows). Integer `K` 1 to 8 and 3inst only. The Hadamard is
       `infr_core::graph::hadamard_block`, the butterfly `Op::Hadamard` fixes,
       moved there from `infr-cpu` so both share it; the two `1/sqrt(128)`
       factors are one exact `1/128`. `dequant_block` and `dequant_factored`
       still refuse `Exl3` (a row has no meaning), and S7c later ran an EXL3
       model on the CPU. Verified: synthetic tests in CI (an independent
       bit-by-bit pack and unpack round trip for every `K`, hand-built `K=1` and
       `K=3` tiles with the tail-biting wrap, the codebook against `decode`'s
       values, the butterfly against the Sylvester definition, the placement and
       the full weight against a dense f64 `dequant`); and, with
       `INFR_EXL3_TENSOR_DUMP` set, tensors dumped from ExLlamaV3 by
       `scripts/exl3_dump_tensors.py` on the MX550 (layer-0 `q_proj` and
       `down_proj` at `K=3`, three 128-column blocks of the `K=6` head): the
       rotated weight is bit-exact with both ExLlamaV3's CUDA `reconstruct` and
       `dequant_rotated` (which agree with each other), and the full weight is
       within a bound derived from the operations (the reference rounds to fp16
       after each of its four steps, ours does not), stated in
       `full_weight_bound`'s doc comment.
   - **S7c, CPU end to end. Done 2026-12-08.** An EXL3 model runs on the CPU
     backend, and the S7a model's logits are scored against the oracle's dump.
     The first path is the simple one: `wload` (`seam/runner/weight_order.rs`)
     dequantizes each `Exl3` weight once at load, as it does `I2S`, with
     `infr_gguf::exl3::dequant_exl3`, into a dense F16 weight in the graph's
     layout (`seam/exl3.rs`: GGUF order, so the transpose of ExLlamaV3's
     `[in, out]` `W`). F16 is the precision ExLlamaV3's own reconstructed weight
     has, and what `I2S` is widened to; the CPU runs it natively, with no
     activation quantizer. ExLlamaV3 zero-pads a linear's widths up to a
     multiple of 128 (`linear.py`, `pad_out`), so each weight's stored widths
     are compared with the config's hidden, head, intermediate and vocabulary
     sizes (`wshape::expected_weight_shape`): equal to the real one padded to
     128 is sliced back, anything else is refused naming both. The q/k rows need
     no permute for qwen3. `SeamModel::load_with` no longer refuses an EXL3
     model; the refusal moved to `wload`'s funnel, which refuses it on every
     backend but the CPU before the first upload ("EXL3 on the vulkan backend is
     not implemented yet (plan 31 S7d, S7e)"; S7d-1 lifted it for Vulkan). The
     weight footprint (`weights::tensor_resident_bytes`) prices an `Exl3` tensor
     at its dense F16 size, from the stored (padded) shape.
     - **Memory, the known limit.** The dense weight replaces the packed trellis
       in RAM: `16 / K` times the packed bytes (`K` is 3 for the linears of the
       S7a model and 6 for its head, and its embedding is F16 already); the
       dense F16 copy made at load is S7c's known limit. Measured: peak RSS was
       2,153,216 KiB (about 2.05 GiB), about 3.7 times the 594,777,400-byte
       `model.safetensors`, against 471,608 KiB, about 1.2 times the
       396,705,472-byte file, for the same model as a Q4_K_M GGUF (unsloth). One
       run each, on an i7-1355U laptop under Linux, a release build, peak RSS
       from the kernel's maxrss for the child, command
       `infr run <model> "The capital of France is" --dev cpu --ctx 512 --max-new 4 --temp 0 --no-think`.
       The packed bytes stay mapped. Removing it takes the native route, a CPU
       trellis dot over activations rotated with `Op::Hadamard`; it is in the
       backlog (`B-EXL3-CPU-NATIVE`).
     - **Tests.** Synthetic, no model, in CI (`tests/hf_safetensors.rs`): a
       one-layer qwen3 directory of EXL3 linears (pseudo-random trellis bytes)
       runs on the CPU and gives the logits of the same weights stored densely
       as F16, bit for bit, plain and with padded widths (vocabulary 100 and
       intermediate size 192, stored at 128 and 256); a mis-sized width is
       refused; and a unit test holds the GPU backends' refusal
       (`seam/exl3.rs`), and the refusal was also seen end to end:
       `infr run --dev Vulkan1` on the EXL3 directory (MX550) fails with "the
       model is EXL3 (e.g. 'blk.0.attn_k.weight'), and EXL3 on the vulkan
       backend is not implemented yet (plan 31 S7d, S7e); run it on the CPU
       backend". Broken once to see them fail: reading the dequantized matrix
       without the transpose makes the twin comparison fail and the model-level
       test miss (top-1 and the bound).
     - **The model-level oracle**, `exl3_last_row_matches_exllamav3` in
       `tests/cpu_act_quant.rs` (the machinery of
       `llama_cpp_last_row_against_the_reference`: `score_row` on the last row
       of a prefill of the dump's token ids). It reads the dump from the path in
       `INFR_EXL3_DUMP` (`<stem>.bin`, with `<stem>-tokens.bin` beside it, as
       `INFR_LLAMA_DUMP` does) and the model directory from
       `INFR_EXL3_DUMP_MODEL`, skips with a message naming the files when either
       is absent (another machine regenerates the dump on a CUDA or Linux-ROCm
       host with `scripts/exl3_dump_logits.py`), and fails when
       `INFR_TEST_REQUIRE_MODELS` is set and one is. It asserts the top-1 token
       (` Paris`, as ExLlamaV3's) and holds KL, the top-k cosine, the logit
       deviation and the reference's top-1 rank to the steady limits of the
       tolerance table's `Float` row for `ERNIE-4.5-0.3B-PT-F16.gguf`, read from
       `infr_llama::tolerance::table` rather than copied. **Route 2, the known
       class: the limits are BORROWED from that row, not derived for this
       model.** The row is the F16 float class (a dense f16-weight model on a
       float path), and this is an f16-dequant float model scored against an
       external engine's float run. Passing it is a class check, not a bound
       derived through the norms, the residual stream and the head. (A first
       attempt, a sum of f16 roundings applied to `logit_dev`, was dropped: it
       ignored how errors propagate and sat only 1.8 times under the broken
       transpose.) No limit was taken from the measurement.
     - **Measured** (2026-12-08, `exl3-qwen3-0.6b-3.0bpw`, five tokens
       `[785, 6722, 315, 9625, 374]`, CPU production, release), against the
       asserted limits: KL 1.222e-5 (limit 1.2e-4), top-k cosine 0.999997 (limit
       0.9999), `logit_dev` 0.0008 (limit 1.4e-3), reference top-1 rank 0 (limit
       1), top-1 ` Paris` agreeing (margin 1.336, past the 0.25 near tie). With
       the transpose removed: KL 15.86, cosine 0.0606, `logit_dev` 0.8532, rank
       20423, top-1 token 15837: red on every one. With the padding slice
       reading shifted rows, and with the width check disabled, the synthetic
       twin and refusal tests go red respectively. The S7a model has no padded
       width, so the slice is checked only by the synthetic twin.
     - **Not done:** other models and prompts (one row of one 3 bpw model), and
       any GPU run. S7d holds the Vulkan path to this CPU reference.
   - **S7d, Vulkan**, in four slices. The shaders are written from ExLlamaV3's
     own sources (MIT: `tests/testlib/trellis.py` and the CUDA kernels
     `reconstruct.cu`, `exl3_dq.cuh`, `codebook.cuh` and the GEMM and GEMV
     kernels), not from the issue #104 contributor's fork, which is not read.
     The orchestrator's decisions (2026-12-08), for S7d-2 onwards:
   - **Execution.** The first Vulkan cut runs the dense weights (S7d-1); the
     real deliverable is the native path, a hybrid: a trellis GEMV (`exl3_mmv`)
     for decode, and for prefill `exl3_dequant` writing the exact f16 `W_hat`
     into a scratch for the existing tuned f16 GEMM. The reason is VRAM: the
     dense weights are 16 / K times the packed trellis, so the S7a model's dense
     weights (about 1.5 GB) leave the MX550's 2 GiB little for a context,
     against about 0.6 GB packed.
   - **Graph shape.** Explicit ops through the seam, `Op::Hadamard` (forward,
     `suh`) then `Op::Linear` on the trellis weight (in the rotated basis) then
     `Op::Hadamard` (inverse, `svh / 128`), the one graph the CPU native path
     (`B-EXL3-CPU-NATIVE`) shares. A linear's gate and up (and q, k and v) stay
     unfused, since each has its own `suh` and `svh`; the decode dispatch cost
     of that is measured and recorded in the backlog.
   - **LM head.** Chunked by output columns if the GEMM can write a column slice
     with no new kernel variant, else kept dense F16; measured either way.
   - **Padded widths** (a width ExLlamaV3 padded to 128) are refused on the GPU
     backends with a message naming the weight and both shapes; the CPU runs
     them. S7d-1 already does this on the dense path, so GPU behaviour matches
     the native plan. The dense path could carry the padding (the slice at load
     is the same as the CPU's), so the refusal costs a model that would run
     today; it is the owner's call to keep it, and it lifts with the native
     path's pad and slice ops (`docs/backlog.md`).
   - **Precision and tuning.** Each new kernel declares its precision in the
     report (`Recorder::math`; the GEMV's `Linear` is f32 activations, an f16
     weight widened exactly, f32 accumulation), marks `precise` only where a
     bit-level match with the host needs it, and exposes every tile, workgroup
     and threshold through `crates/infr-vulkan/src/tuning/`.
     - **S7d-1, the harness and the dense weights. Done 2026-12-08.** No
       kernels.
       - The tolerance harness takes a model directory. `forced::DIR_MODELS`
         lists one, `exl3-qwen3-0.6b-3.0bpw`, found through
         `INFR_EXL3_DUMP_MODEL` (the variable the EXL3 oracle tests already
         read) and held to the S7a `model.safetensors` sha256, so another
         checkpoint is refused rather than scored against these rows; its
         tolerance table name is that key, stable across machines.
         `forced::reference_case` reloads a directory from the directory
         (`Gguf::hf_dir`), not from a shard's file.
       - **A defect fixed.** The reference cache's key hashed the weights shards
         alone, so for a directory model two `config.json`s (or tokenizers, or
         EXL3 descriptions) over the same shards shared one cached reference. It
         now also covers every file beside the weights that the loader reads
         (`hf_layout::IDENTITY_FILES` and the named chat templates), by name,
         length and SHA-256, `absent` included. A GGUF's key is unchanged.
       - **The reference takes the f32 weight.** `Capabilities::exl3` names how
         a backend takes an EXL3 weight. The CPU in reference mode
         (`kernels.cpu.reference`, not an emulated reference) gets the f32 `W`
         of `dequant_exl3`, unrounded, so the reference carries none of the f16
         weight's rounding; production CPU and Vulkan keep the dense F16 weight.
         The f32 weights cost twice the F16 ones in host memory; the fit code
         does not price the CPU, and the progress total does.
       - **Vulkan runs EXL3.** `refuse_off_cpu` is gone: a backend whose
         capabilities name no EXL3 mode (Metal) is refused naming S7e, and a
         padded width is refused on Vulkan as above. The weights are the S7c
         dense F16, uploaded like any f16 weight; `weight_footprint` prices them
         dense, from the stored shape, so the existing fit refuses or pages a
         model that does not fit.
       - **Tolerance rows**, one `Float` row for the S7a model, measured on Xe1
         (`Vulkan0`) alone: worst legitimate values from position 2 on were KL
         2.6057e-5 and mean 2.6603e-6, cosine 0.999988, logit deviation
         1.0089e-3, at most one token ranked above the reference's choice, and
         top-1 misses only at a 0.001-nat margin, at the rule's factors
         (`TABLE`'s doc comment) to the row's 5.3e-5, 5.4e-6, 0.99997, 1.6e-3,
         near tie 0.25 and rank 3 (first rows 5.3e-5, which is the steady bound
         as no row holds the first rows tighter, 1.1e-5, cosine 0.99997 (the
         steady bound: it printed 1.000000, a distance under the log's
         resolution), 1.8e-3). The eight configurations of `GPU_CONFIGS` that
         keep the f16 KV cache measure the same worst values on this device, so
         the `FloatNoCoopmat` row is not needed. **The MX550 (`Vulkan1`) has no
         rows:** the dense weights are about 1.4 GiB against its 2 GiB, and the
         load is refused there ("VRAM budget exceeded ... > 1.99 GiB budget",
         the Vulkan allocation guard in `infr-vulkan`'s `alloc`, not the fit's
         pre-load pricing, which prices the weights dense and, since an `Exl3`
         weight is not a streamable format, has nothing to stream); its rows
         wait for the native path (S7d-3).
     - **S7d-2, the kernels, host-checked. Done 2026-12-08.** Nothing is wired
       into model execution.
       - **`exl3_dequant.comp`** (`Recorder::exl3_dequant`) writes the exact
         fp16 `W_hat` in GGUF order, `[out][in]`, two values to a u32 (the
         layout an f16 weight has), one 32-lane fragment per tile and four
         whole-word stores per lane. The codebook add is formed in f32, which is
         exact, and rounded to f16 by an integer round-to-nearest-even of its
         own (`exl3.glsl`), not `packHalf2x16`. u32 and f32 only; the bit width
         is a push constant, not a specialization constant (the pipeline path
         has only the wave64 one), so one build serves every width.
       - **`exl3_mmv.comp`** (`Recorder::exl3_mmv`) is one warp per 16-column
         strip: lane `t` decodes its 8 ring positions of each tile in registers
         (rows `(t % 4) * 2 + {0, 1, 8, 9}`, columns `t / 4` and `t / 4 + 8`),
         accumulates in f32 fma, and the four lanes of a column are summed in
         shared memory in a fixed order. The k tiles are cut into `splits`
         ranges, each its own workgroups, summed by `splitk_reduce`; one range
         writes the output directly. It declares
         `Linear { act: F32, weight: Widened, acc: F32 }` (`F32_LINEAR`), the
         existing descriptor; it claims no bit match with the host's summation
         order. `exl3_dequant` is declared neutral: its f16 is the format's own
         definition, bit-exact with the host, not a rounding the dispatch adds.
         Its store is visible to the narrow-store scan (`Narrow::Exact` in
         `precision_tests.rs`'s `NARROW`, which now also reads the `recorder/`
         submodule files).
       - **Tuning** (`exl3_dequant.tiles` 2, 4 or 8, default 4; `exl3_mmv.warps`
         1, 2 or 4, default 2; `exl3_mmv.split_k` 1..=16, default 4;
         `exl3_mmv.fuse_had`, default false, enabled on discrete RDNA3 under
         RADV by `radv-rdna3-exl3-fuse-had`). `Recorder::exl3_mmv_splits` clamps
         the split count to the input's tiles; it is what S7d-3 sizes the
         partials with.
       - **Checks** (`recorder/exl3_tests.rs`, `#[ignore]`d GPU tests, run on
         `Vulkan0` (Intel RPL-U) and `Vulkan1` (NVIDIA MX550)): every one of the
         65536 codewords through the shader, bit for bit against the host (tiles
         cut from a de Bruijn sequence at 8 bits, with an assertion that they
         reach every index); `exl3_dequant` against `dequant_exl3_rotated` at
         every width 1 to 8 and every workgroup width, on a 3 x 5 tile weight;
         `exl3_mmv` against an f64 dot over the host's `W_hat` within
         `(gamma_n(2^-24) + gamma_n(2^-53)) * sum |w x|` (`n = in_f`: the float
         sum's bound plus the f64 reference's, each the bound any order of
         summation meets), for ten shapes covering split-K, an empty last k
         range and outputs the workgroup width does not divide; both kernels on
         a 2-D split grid (the split point lowered, the split asserted taken);
         and the tuning-reading wrappers, shown to pick the build their own
         parameter names; buffers too small for what a kernel reads or writes
         are refused. Red (each shown once on Vulkan0): with the dequant's tile
         column taken from the wrong bit (a TILE_PERM column swap), the codebook
         and dequant tests fail at the first element; with `exl3_mmv`'s second
         accumulator reading the wrong activation row, the mmv test fails with
         an error of 1.2 against a bound of 7e-6; with the rounding's tie
         handling replaced by round-half-up, the codebook test fails at an fp16
         ulp; with the flat workgroup index taken from `gl_WorkGroupID.x` alone,
         the split-grid test fails; with the `exl3_dequant` NARROW entry
         removed, the narrow-store scan fails; with `exl3_dequant` reading
         `exl3_mmv.warps`, the wrapper test fails; with the size check disabled,
         the refusal test fails.
       - **Not done:** any timing (no tuning row, no bench; the parameters'
         defaults are guesses); the trellis is a plain storage buffer, not read
         by device address as a weight arena is, and a weight past the
         storage-buffer range is not chunked (S7d-3 decides both with the
         weight's residency); the hadamard op against `hadamard_block` with
         `suh` signs (S7d-3's graph op test); a window load that reads two words
         per position rather than one span per lane.
     - **S7d-3, the native path. Done 2026-12-08.** `Exl3Weights::Native`
       (Vulkan's mode; `exl3.native` off falls back to the S7d-1 dense F16
       weights), chosen by capability in `wload`, not by name.
       - **Graph.** Per projection (`seam::exl3::Rotations::linear`): `Hadamard`
         (forward, `suh`), `Linear` on the trellis, `Hadamard` (inverse,
         `svh / 128`). `W = diag(suh) H W_hat H diag(svh)` and `y = x W` give
         `y = svh * H±(H±(suh * x) W_hat) / 128`, the two `1 / sqrt(128)` folded
         into the second sign vector (an exact power of two).
         `the_rotated_linear_is_the_products_of_the_dense_weight` runs the
         production graph on the CPU backend against `dequant_exl3`'s `x W`;
         gate and up (and q, k, v) are separate linears. `suh` and `svh / 128`
         are f32 vectors uploaded after every other weight. `check_rotated` (in
         the Vulkan adapter's `compile`, which every graph of the backend
         passes, so no architecture or path escapes it) refuses a graph that
         reads a trellis outside its rotations, and a weight that is not a dense
         transformer projection is refused at load by name.
       - **Execution** (`adapter/exl3_linear.rs`): one row takes `exl3_mmv_had`
         and `exl3_reduce_had` when `exl3_mmv.fuse_had` is enabled and no other
         op reads the rotated tensors (the rotations folded in); otherwise it
         runs the four-dispatch `Hadamard`, `exl3_mmv`, `splitk_reduce` (while
         `split_k > 1`), `Hadamard` sequence; more rows `exl3_dequant` into a
         device-address scratch the size of the graph's largest `W_hat`, owned
         by the backend (freed with it, so with the model), provisioned by
         `compile` (`VulkanBackend::provision_exl3_scratch`, so a failed
         allocation surfaces before any recording) and only looked up by
         `execute` (`VulkanBackend::exl3_scratch`); the one backend is never
         driven from two threads at once (command pool, and the `StepGate` baton
         under `-np N`), which is what keeps the scratch's use exclusive; then
         the f16 GEMM (`float_linear`, which declares the weight
         `Weight::F16 { exact: true }`).
         `the_native_route_runs_the_kernels_its_row_count_names` asserts the
         kernels built. The Xe1 and the MX550 both took `native_gemm_fma_f16`
         for the prefill GEMM (no f16 cooperative matrices).
       - **LM head: kept dense F16.** Chunking it by output columns takes a
         tile-range parameter in `exl3_dequant` (a trellis tile index is
         `kt * tn + nt`) and no GEMM writes a dst column slice; no new kernel
         was built. Fit (`weight_footprint_for` and the pre-load upload units,
         both from `weights::upload_units`): trellis plus the f32 signs plus one
         scratch of the largest `W_hat`; the MX550 loads and runs the model
         (0.92 GiB at a context of 1024).
       - **S7d-2 open items closed:** the plain-buffer trellis read stays (a
         resident weight's sub-range; a trellis past `maxStorageBufferRange` is
         refused with a message, none of this model's comes near it); nothing is
         chunked. Still open: the two-word window read, the unmeasured tuning
         defaults (`docs/backlog.md`, `B-EXL3-VULKAN-NATIVE`).
       - **Tolerance.** The model's one Float row holds both routes (native on
         the Xe1 and the MX550, dense on the Xe1), set by the dense route's
         worst values, which equal the S7d-1 row's; the row's comment gives
         every figure. Red: the right-rotation's `svh` sign dropped fails the
         GPU test, the CPU math test and the gate. Performance and the measured
         dispatch cost are the next bullet; the native path's open speed work is
         `docs/backlog.md`, `B-EXL3-NATIVE-SPEED`.
       - **Measurements and gaps (2026-12-08, moved from the backlog).**
         - _Decode dispatch cost._ Every projection is `Hadamard`, `Linear`
           (`exl3_mmv`, plus a `splitk_reduce` while `exl3_mmv.split_k` is above
           1), `Hadamard`: up to four dispatches where the dense path's one GEMV
           was one (gate and up, q, k and v also lose their fusion), so a
           layer's seven projections are up to 28 dispatches against 5 to 7.
           Decode on the Xe1, Qwen3-0.6B EXL3 3.0 bpw,
           `infr bench -p 0 -n 128 -r 3`, alternated, under `gatr perf` (load
           1.06 at the start, Linux, Mesa ANV), native against dense `t/s`:
           17.19 and 17.05 against 16.32 and 16.53 (d0), 12.68 and 12.67 against
           12.11 and 12.12 (d4096), so the native path decodes 3 to 5 percent
           faster on this bandwidth-bound device in spite of the extra
           dispatches. Prefill is slower: the dequantization of every
           projection's `W_hat` into the scratch runs before the fma GEMM
           (`docs/kernel-tuning.md`, `exl3.native`, has the figures). MX550
           (native alone, the dense weights do not fit): pp512 780.24 and
           775.17, tg128 49.29 and 49.29, tg128 at d1024 46.04 and at d2048
           43.42 (`-u 128`). These figures predate the rotations being folded
           into the GEMV and its reduce. An estimate from the graph shape, not a
           measurement: with `exl3_mmv.fuse_had` on, each projection is
           `exl3_mmv_had` and `exl3_reduce_had`, two dispatches (four when off
           at the default `exl3_mmv.split_k` of 4). A dense layer has seven
           projections; counted as the runner emits them, 5 to 7 GEMVs (gate and
           up fuse into one with `combined_gu`, q, k and v into one or stay
           three), so up to 7 x 2 = 14 native dispatches when fused (up to 28
           when unfused) against 5 to 7 dense per layer, before the norms, RoPE,
           attention and the activation that both paths share.
         - _Fit._ The Qwen3-0.6B EXL3 model prices at the trellis 165,150,720
           bytes, the sign vectors 2,523,136 bytes (f32), the largest `W_hat`
           scratch 6,291,456 bytes, the dense head 311,164,928 bytes and the F16
           embedding table; the MX550 holds 0.92 GiB of it at a context of 1024
           (`INFR_PROF_VRAM=1`, after the session init). Against the dense route
           (the dense projections are the trellis times 16 / 3 bits, derived,
           not measured): dense 880,803,840 + 311,164,928 (head) + 311,164,928
           (embedding) = 1,503,133,696 bytes; native 165,150,720 + 2,523,136 +
           6,291,456 + 311,164,928 + 311,164,928 = 796,295,168 bytes, about 1.9
           times smaller (1.89), the projections alone about 5 times
           (880,803,840 against 173,965,312). The head and embedding stay F16 on
           both routes. The dense head costs about 194 MB more than the packed
           one (its trellis is 117 MB).
         - _The dense fallback is not gated._ The model's one Float row holds
           the native path on the Xe1 and the MX550 and the dense fallback on
           the Xe1 (the MX550 cannot hold the dense weights); the gate runs the
           native path only, with no per-model configuration, and a dense run
           would have to skip on a device without the room. The fallback's last
           measurement (2026-12-08, the same tree) reproduced the S7d-1 values
           to every digit. The dense route needs about twice the native path's
           KL bound (2.6057e-5 against 1.2979e-5, the dense weight's f16
           rounding of `W` after the rotations), so the row is about twice as
           loose as the native path needs: an accuracy gap of the fallback, not
           hidden.
         - _The native prefill GEMM on an f16-coopmat GPU (fixed by default,
           2026-12-09)._ The coopmat GEMM (`native_gemm_f16`,
           `native_gemm_warp_f16_sk`) rounds the activations to f16, which fails
           the row at prefill position 0 on the RX 7900 XTX (Vulkan0, RADV:
           Qwen3's first token carries a massive activation that the `suh`
           rotation spreads over every lane; prompt 2's first-row KL is
           1.9458e-4 at position 0 with the coopmat GEMM and 3.9369e-7 at worst,
           at position 1, with the fma one, both from
           `gpu_seam_tolerance_exl3_qwen3` runs on Vulkan0 on 2026-12-09).
           `exl3.prefill_coopmat` (default off) sends the native linear to
           `native_gemm_fma_f16`, which is what the Xe1 and the MX550 always
           ran. The RX 9060 XT under AMD Windows 26.11.2 failed one cell
           (`gpu-ub32` prompt 2 prefill, top-k cosine 0.999958 at position 40
           against 0.99997) on the same kernel and takes the same route.
         - _Weight-side precision mark._ `exl3_dequant` is neutral and the GEMM
           reading its scratch declares `Weight::F16 { exact: true }`. If plan
           23's emulation needs the dequant's f16 store held to its reader, that
           needs a `WeightF16`-style `Rounds` variant in `infr-core`; decide
           then.
         - _`-d 4096` on the MX550_ is refused by the VRAM guard in `infr bench`
           while `infr run` holds 0.92 GiB at a context of 1024; the gap is not
           investigated (`docs/backlog.md`, `B-EXL3-VULKAN-NATIVE`).
     - **S7d-4, follow-ups.** Padded widths on the GPU, a column-chunked LM
       head, a row-batched GEMV, and a dedicated prefill GEMM (the hybrid's
       prefill is 0.784 of the dense path's at pp512 on the Xe1, 0.953 at
       d16384; the figures are in `docs/kernel-tuning.md`, `exl3.native`).

   - **S7e, Metal**, held to the same CPU reference. The diffusers directory and
     the stable-diffusion.cpp layout belong to plan 30. They build on S1's
     container.

## When it is done

Issue #104 (EXL3 and safetensors) was closed as done on 2026-12-09, by the
owner's call: a working CPU reference and a native Vulkan path count as done.
EXL3 work continues from here as ordinary slices: S7d-4's speed items, Metal
(S7e), and the plan's other formats.

## Decisions owed

- **The dependency policy** that `B-MODEL-FORMATS` asked for: what earns a
  dependency (hardened parsing of untrusted formats, versus arithmetic we
  already have), whether it must be optional, limits on its transitive tree,
  `unsafe`, and licences (`deny.toml`). The plan assumes no new crate for
  safetensors, since its header is JSON and `serde_json` is already here.
- **Python references:** decided (owner, 2026-12-06): transformers and MLX run
  as oracles from `ref/.venv`; ExLlamaV3 has `ref/.venv-exl3`. It needs CUDA or
  ROCm, and upstream does not support ROCm on Windows, so the Windows ROCm route
  is closed. The oracle runs on CUDA (the MX550 laptop, done in S7a) or on Linux
  ROCm (the RX 9060 XT box) if a second device is wanted (see
  `docs/testing/reference-implementations.md`).
- **Order:** S3 (FP8) is what Qwen3.8's official FP8 releases need, and S5 is
  what the Bonsai Image packs need; both can come before S2's later archs.
