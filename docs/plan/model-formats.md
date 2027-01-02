# Model formats beyond GGUF

**Status:** built: unquantised safetensors directories for `qwen2`, `qwen3` and
`lfm3` (S1, S2a, S2b), and EXL3 on the CPU and Vulkan (S7a to S7d-3):
`docs/internals/model-formats.md`. Left: S0, S2c to S6, the rest of S7d-4, and a
native EXL3 path on Metal (S7e), which loads EXL3 dequantized to F16 since
2026-12-30. S7 (EXL3) was lifted ahead of the rest (owner, 2026-12-06 and
2026-12-07). The owner asked for other formats too (2026-12-06), beside
safetensors and EXL3 (2026-11-26).

## Why

Models infr is asked to run increasingly ship without a GGUF, or with one only
from a third party:

- **Bonsai Image** ([image-generation](image-generation.md)): diffusers FP16
  safetensors, MLX 1- and 2-bit packs, gemlite INT1 / INT2 packs.
- **Qwen3.8:** `Qwen/Qwen3.8-27B-FP8` and `Qwen3.8-Flash-Next-FP8` are FP8
  safetensors; `lmstudio-community` and `mlx-community` publish MLX 4- to 8-bit
  packs.
- **EXL3** (issue #104), which llama.cpp does not read at all.

GGUF stays the primary format. The aim is that a model published in another
common format runs without a conversion step the user has to find, and that infr
keeps the accuracy rule while doing it.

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
2. **S1: the safetensors container, unquantised.** Done: see
   `docs/internals/model-formats.md`.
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
   - **S2a and S2b** (`qwen2`, `infr pull` for directories, `lfm3`): done, see
     `docs/internals/model-formats.md`.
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
   from [`rdna4-matrix-units`](../backlog/rdna4-matrix-units.md) where the
   hardware has it.
5. **S4: NVFP4 / MXFP4 safetensors** onto the existing dtypes.
6. **S5: MLX packs.** The affine-int layouts at their bit widths and group
   sizes, and the Bonsai ternary packs repacked into `PTQ1_0` / `PQ2_0`.
7. **S6: GPTQ / AWQ**, if wanted after S5 (both are affine int with a group
   scale and zero, so they likely share S5's kernels).
8. **S7: EXL3** (built ahead of S2c–S6; see the status), against ExLlamaV3,
   written from ExLlamaV3's own sources (S7d) rather than from the issue #104
   contributor's fork. In sub-slices, each landing on its own:
   - **S7a to S7c, and S7d-1 to S7d-3** (the oracle, the reader, CPU, Vulkan):
     done, see `docs/internals/model-formats.md`.
   - **S7d, Vulkan**, what is left:
     - **S7d-4, follow-ups** (the multi-row GEMV landed, `6436e4752`): padded
       widths on the GPU (refused today; **the owner decided on 2027-01-02 to
       build them**). The native path needs a zero pad of the activations before
       the left rotation and a slice after the right one; the dense path slices
       the weight. To test it: a synthetic padded tensor against the host's
       dequantizer, then a whole model whose widths are no multiple of 128
       against the CPU reference, either a published file or one we convert with
       ExLlamaV3. No such model has been run on any backend, the CPU included.
       Also left: a column-chunked LM head (a tile-range parameter for
       `exl3_dequant` and a matching `exl3_mmv` window would put the trellis
       head back; the head is dense today), and the speed items below.
     - **S7d-4, speed.** Native stays the default on every Vulkan device even
       where it is slower, so a measured regression is work here, not a tuning
       row. The Xe1 and RX 7900 XTX figures and the profile shares are in
       `docs/kernel-tuning.md`, `exl3.native` (the hybrid's prefill is 0.784 of
       the dense path's at pp512 on the Xe1, 0.953 at d16384). Rough cross-run
       figures, not a controlled A/B: EXL3 runs at about 0.2 to 0.4 times GGUF
       Q4_K_M on Qwen3-0.6B. In the order the evidence points:
       1. **Fold the rotations into their neighbours:** the forward one into the
          preceding norm's output or the dequant-GEMM's activation load, the
          inverse into the GEMM's epilogue, two dispatches and two activation
          round trips less per linear. This touches the GEMM, which on an
          f16-coopmat device must stay on f32 activations
          (`exl3.prefill_coopmat`, `18d0cdb9`): the coopmat GEMM failed the
          tolerance row on the RX 7900 XTX at position 0.
       2. **Dequantize less:** reuse a weight's `W_hat` across a prompt's chunks
          instead of once per linear and chunk. At most the 7.6%
          `exl3_dequant_t4` share; a scratch per weight costs the dense weights
          back, so a cache keyed to the room left, or a larger default chunk for
          a native model, trades the two.
       3. **Fuse the gate/up and q/k/v linears.** They are separate because each
          has its own `suh` and `svh`; their forward rotations read the same
          input, so one input rotation per distinct `suh` is still needed, but
          the trellis GEMVs of a group can be one dispatch over a concatenated
          output.
       4. **S11c, a fused trellis GEMM for prefill.** S11a (`51f3aadfc`: `saddr`
          BDA, `wave64.glsl`, `-DUSE_RES`) and S11b (`-DMROW`
          `exl3_mmv_mrow_w{1,2,4}` for `m = 2..=8`) landed; for larger `m`
          prefill still runs `exl3_dequant` into the `W_hat` scratch and then a
          separate F16 GEMM. Fusing them saves the dispatch and the round trip.
       5. **The one-row rotation fold** (`exl3_mmv.fuse_had`, measured in
          `docs/kernel-tuning.md`): `EXL3_HAD_CHUNK` is a fixed constant, and
          `exl3_mmv.split_k` / `warps` are not tuned per device. Where the fold
          loses, one alternative keeps a separate forward rotation when
          `split_k > 1` and folds only the inverse (`exl3_reduce_had`). **The
          MX550's EXL3 tg128 at d2048 failed in every arm; the cause is not
          diagnosed.** Unmeasured: RX 9060 XT (RDNA4), Windows drivers, Intel
          Arc, newer NVIDIA.

   - **S7e, Metal**, held to the same CPU reference. The dense route is in
     (`policy::EXL3_WEIGHTS` is `DenseF16Unpadded`; `b29cc8c27`), checked by
     policy tests only: no EXL3 model has run on Metal. Left: that run, in
     [metal-parity-through-ci](metal-parity-through-ci.md) S2, and the trellis
     kernels. The diffusers directory and the stable-diffusion.cpp layout belong
     to [image-generation](image-generation.md). They build on S1's container.

## When it is done

Issue #104 (EXL3 and safetensors) was closed as done on 2026-12-09, by the
owner's call: a working CPU reference and a native Vulkan path count as done.
EXL3 work continues from here as ordinary slices: S7d-4's speed items, Metal
(S7e), and the plan's other formats.

## Decisions owed

- **S1–S2b safetensors notes (verified on `qwen2`, `qwen3`, `lfm3`):**
  - **GGUF preference in `pick`:** a repo with both a GGUF and safetensors is
    always pulled as its GGUF, and there is no ref syntax that asks for the
    directory instead; a local path to the directory works.
  - **`infr pull` skips `tokenizer.model`:** no arch on the safetensors path
    reads it until S2f adds it to `infr_gguf::hf_layout::SIDE_FILES`.
  - **Transform limits:** only shape-only changes (`Arch::gguf_shape`) and
    tensors built at load (`Gguf::with_built`, held in memory without a file
    range, so the disk tier never pages them) exist today; nothing rewrites
    mapped tensor bytes (row permutes in S2c, splits/fuses, or expert stacking
    in S2g). LFM3 VL / audio / omni checkpoints are refused.
  - **Widened biases, convs, and norms:** `wload` widens bf16/f16 `.bias`, bf16
    `shortconv.conv.weight`, and norm weights (`NORM_WEIGHT_STEMS`) to f32; only
    F16/BF16 norms have run on Vulkan
    (`f16_and_bf16_norms_in_a_directory_run_on_vulkan_as_on_the_cpu`), while
    widened biases, LFM3's widened conv / bf16 attention gate, built
    `rope_freqs`, Metal directory loads, and disk-tiered shard paging remain
    CPU-only / unrun.
  - **`repetition_penalty` warning:** a directory carries no
    `general.sampling.*` keys, so its `generation_config.json`
    `repetition_penalty` is ignored without `SamplingHeader::unapplied`'s CLI
    warning (though the applied sampler matches its converted GGUF twin).
  - **Tokenizer & rope scaling gaps:** non-`ByteLevel` post-processors
    (`TemplateProcessing`, `RobertaProcessing`), non-printable-ASCII or
    space-containing added tokens, named chat-template lists /
    `additional_chat_templates/*.jinja`, and SentencePiece vocabularies are
    still refused; `qwen3` `linear` `rope_scaling` is refused alongside GGUFs
    ([`rope-scaling-left`](../backlog/rope-scaling-left.md)) while YaRN applies.

- **The dependency policy:** what earns a dependency (hardened parsing of
  untrusted formats, versus arithmetic we already have), whether it must be
  optional, limits on its transitive tree, `unsafe`, and licences (`deny.toml`).
  The plan assumes no new crate for safetensors, since its header is JSON and
  `serde_json` is already here.
- **Python references:** decided (owner, 2026-12-06): transformers and MLX run
  as oracles from `ref/.venv`; ExLlamaV3 has `ref/.venv-exl3`. It needs CUDA or
  ROCm, and upstream does not support ROCm on Windows, so the Windows ROCm route
  is closed. The oracle runs on CUDA (the MX550 laptop, done in S7a) or on Linux
  ROCm (the RX 9060 XT box) if a second device is wanted (see
  `docs/testing/reference-implementations.md`).
- **Order:** S3 (FP8) is what Qwen3.8's official FP8 releases need, and S5 is
  what the Bonsai Image packs need; both can come before S2's later archs.
