# Formats beyond GGUF: safetensors, FP8, MLX, EXL3 and more

2026-11-26.

**The plan is `docs/plan/model-formats.md`** (owner, 2026-12-06: "we will need
to add support for other formats as well"). It covers containers (Hugging Face
and diffusers directories, MLX, EXL3) and encodings (FP8, NVFP4 / MXFP4, affine
int, the Bonsai ternary packs). The 2026-11-26 decisions below still bind it.

**Kind:** owner's decision of 2026-11-26;
[model-formats](../plan/model-formats.md) S1 done 2026-12-06 (unquantised
`qwen3` safetensors directories, in `infr-gguf`'s `hf` module), S2a done
2026-12-06 (`qwen2`, and `infr pull` for a repo with no GGUF, in `infr-hub`'s
`hf_dir` module), S2b done 2026-12-06 (shape-only transforms, tensors built at
load, `lfm3`).

**Left after S1, S2a and S2b** (each verified absent on the S2b tree, not
guessed):

- **A repo with both a GGUF and safetensors is always pulled as its GGUF**:
  `pick` takes a matching GGUF first, and there is no ref syntax that asks for
  the directory instead. A local path to the directory works.
- **`infr pull` does not fetch `tokenizer.model`**: no arch on the safetensors
  path reads it until S2f, which adds it to `infr_gguf::hf_layout::SIDE_FILES`.
- **Only two kinds of tensor transform exist**: a shape-only change
  (`Arch::gguf_shape`) and a tensor built at load (`Gguf::with_built`). Nothing
  rewrites a mapped tensor's bytes yet: no row permute (llama's q/k rope
  permute, S2c), no split or fuse (QKV, gate/up), no expert stacking (S2g, as
  per-expert segments the pager reads). A built tensor is held whole in memory
  and has no file range, so the disk tier never pages it; that suits the small
  ones (`rope_freqs`) and would not suit a permuted weight.
- **LFM3 VL / audio / omni checkpoints are refused**: their architectures have
  no row, and the converter's `lfm.` strip and media-prefix skip are not done.
- **For a directory, the engine widens `.bias`, the short-convolution weight and
  every norm weight**: of what a directory can load today (qwen2, qwen3, lfm3),
  `wload` widens a bf16/f16 bias, a bf16 `shortconv.conv.weight` and every norm
  weight (`NORM_WEIGHT_STEMS` in `seam/runner/weight_order/bytes.rs`) to f32, as
  the converter writes them. (`wload` widens more for other files: any non-F32
  `ssm_conv1d` or `shortconv.conv` weight, and deepseek2's `attn_k_b` /
  `attn_v_b`, which it dequantizes.) The widened biases are checked on CPU only:
  the qwen2, qwen3 and lfm3 pair tests are bit-identical, and
  `bf16_biases_in_a_directory_run_as_their_f32_values` (`hf_safetensors.rs`) and
  `f16_qkv_biases_under_the_qwen2_permute_run_as_their_f32_values`
  (`seam/runner/runner_tests/weights.rs`) hold the widened biases to their f32
  values. `f16_and_bf16_norms_in_a_directory_run_on_vulkan_as_on_the_cpu` runs
  F16 and BF16 norms on Vulkan against the CPU. No GPU backend has run a
  directory otherwise: not a widened bias, LFM3's widened conv weight or bf16
  attention gate, nor the upload of a built `rope_freqs`.
- **A directory warns about less than its GGUF twin.** The CLI warns about
  `general.sampling.*` keys it does not apply (`SamplingHeader::unapplied`); a
  directory carries none, and its `generation_config.json`'s
  `repetition_penalty` (the twin's `general.sampling.penalty_repeat`) is ignored
  without that warning. The applied sampler is the same
  (`a_model_directory_samples_as_its_converted_gguf_declares`).
- **Tokenizer gaps, refused today:** a post-processor other than `ByteLevel`
  (`TemplateProcessing`, `RobertaProcessing`, which the converter parses
  heuristically); an added token whose text is not printable ASCII without a
  space (the converter names it by `decode(encode(token))`, which needs the real
  tokenizer); a list of named chat templates, or `.jinja` files in
  `additional_chat_templates/`; SentencePiece vocabularies. Each arch row also
  pins one pre-tokenizer by its exact `tokenizer.json` shape, since the
  converter's hash detection needs transformers.
- **Rope scaling on `qwen3`:** a YaRN or linear `rope_scaling` is mapped onto
  the `rope.scaling.*` keys as the converter writes them. YaRN is applied, as
  for a GGUF declaring it; `linear` is refused, as it is for a GGUF
  ([`rope-scaling-left`](rope-scaling-left.md);
  `a_directory_declaring_yarn_is_applied_and_one_declaring_linear_is_refused`
  holds the directory to that).
- **Not run:** GPU (Vulkan, Metal) loads of a directory; a model large enough
  for the streaming tiers to page from safetensors shards.

- **`infr compare <dir>` has no directory oracle path:** llama-bench cannot read
  a directory, so the CLI's oracle path is GGUF only
  (`docs/internals/model-formats.md`, "Hugging Face directories").
- **A dependency policy is owed** ([model-formats](../plan/model-formats.md),
  "Decisions owed", has the questions). The rules so far are case by case: a new
  dependency is the owner's call and lands as an optional feature;
  `gemm`/`image` were refused for PR #110 in favour of the seam and our own
  `crcbl-image`; `redb`/`redis` were refused for the KV store.
