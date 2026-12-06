# 29 — Image input: one pipeline, a family per projector

**Status:** not started. Owner's queue item `B-IMAGE-INPUT` (see
`../backlog.md`), which holds the history (PR #110, PR #96), the owner's review
requirements and the Gemma 4 preprocessing details; this plan does not repeat
them.

The reference is llama.cpp's `tools/mtmd/` at `ref/llama.cpp` (`5676dfbe0`),
surveyed on 2026-12-06 by reading, not running: nothing below has been checked
against a real projector file yet. Paths are relative to `ref/llama.cpp`.

## The goal

Image input that every model family plugs into, rather than one model's path
that the next family copies. llama.cpp has about sixty projector types, and they
differ in a small number of places. So the engine owns the pipeline once, and a
family supplies a table row and a few hooks. Audio uses the same pipeline from
the chunk stage on (`whisper-enc`, `gemma4a`, `lfm3a`, ...). It is not designed
here, but nothing below may assume a chunk is an image.

## The pipeline, and who owns each stage

| Stage                  | Engine (once)                                                                                                                                                                                              | Family (per projector type)                                                                   |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| 1. Projector file      | Load the `mmproj` GGUF (`general.architecture = clip`), read the `clip.*` keys, dispatch on `clip.projector_type` (or `clip.vision.projector_type`). Refuse an unknown type and any unused tensor by name. | The tensor names it needs and their shape checks.                                             |
| 2. Decode              | `crcbl-image` behind the `vision` cargo feature: `format::sniff`, header-only `dimensions`, the stb-exact JPEG decode, `decode_stored`, `tensor::opaque`.                                                  | —                                                                                             |
| 3. Preprocess          | The three resize policies (below), `resize_pillow` filters, padding, `normalised_rgb` with mean and std from the file, the planar transpose.                                                               | Its row of the preprocessing table.                                                           |
| 4. Count               | `n_tokens`, and the `nx × ny` grid for sectioned rope, from the policy's output.                                                                                                                           | The count rule (merge factor, separator rows the graph emits).                                |
| 5. Encoder + projector | A ViT block builder on the seam with `build_vit`'s knobs, and the ops it needs on CPU, Vulkan and Metal.                                                                                                   | `build()`: the ViT settings, extras beyond it, the projector head, host-side position inputs. |
| 6. Splice              | Prompt chunks (text, image), marker and separator text, placeholder ids above every vocabulary, the encoded rows written at the image positions only.                                                      | Its marker, slice and row-end tokens.                                                         |
| 7. Positions           | 1-D positions; the sectioned rope (M-RoPE and IMROPE) with the image rule below.                                                                                                                           | Which position type the text model takes.                                                     |
| 8. Attention           | A per-layer non-causal policy for image spans, with each span inside one prefill chunk.                                                                                                                    | Its policy: none, all layers, sliding-window only, and so on.                                 |
| 9. Serve               | `image_url` parts (`data:` URIs only), validation before the response headers, request limits, cancellation, an encode cache keyed by content, KV reuse past a matching image.                             | —                                                                                             |

### Preprocessing (stage 3)

Three policies cover the families llama.cpp has (`mtmd-image.h`):

- **Fixed square** (`fixed_size`): Gemma 3, the llava MLP types.
- **Aspect-preserving with a token budget** (`dyn_size`,
  `img_tool::calc_size_preserved_ratio`, the transformers `smart_resize`): each
  edge snapped to a multiple of `patch_size × merge`, between a minimum and a
  maximum token count, optionally with Python's round-half-even. Gemma 4, the
  Qwen-VL line (Qwen3.5 included), GLM-4V, Pixtral, Kimi.
- **Overview plus tiles** (`llava_uhd` and its subclasses): Llama 4, InternVL,
  MiniCPM-V, idefics3. Each tile is its own chunk.

The filter (bilinear, bicubic with a = −0.5, Lanczos, and the torchvision int16
variant), the padding (none or letterbox with a colour), the merge factor and
the token limits are hardcoded per type in llama.cpp (the `mtmd-model.cpp`
hparams switch and the `mtmd.cpp` context switch), not read from the file. infr
keeps the same facts as one table, one row per projector type, with a test per
row against a pixel dump from llama.cpp.

### Encoder (stage 5)

`mtmd_graph::build_vit` (`mtmd-graph.cpp`) is the shared block: LayerNorm or
RMSNorm, plain or gated FFN with a GELU / GELU-erf / quick-GELU / SiLU
activation, a learned position table (resized bilinear or bicubic when the grid
differs) and/or a rope on Q and K, fused or separate QKV with optional biases,
optional Q/K norms, layer scales, Gemma 4's post-norms, `out_scale` and V-norm.
infr's version is a graph builder taking the same settings as data, so most
families are a settings value plus a projector head.

Ops the seam needs that it does not have today, each with a CPU reference and
Vulkan and Metal kernels:

- **Attention without a KV cache, non-causal over its own rows.** The encoder
  attends over one image's patches in both directions. `AttnMask::Canvas`
  (DiffusionGemma) is the nearest existing mask.
- **2-D rope:** NEOX with x and y positions per half (Gemma 4), the interleaved
  form (Pixtral, Llama 4, Kimi), and the vision sectioned rope (Qwen-VL).
- **2-D average pooling** (Gemma 3 and 4) and the **2×2 merge / pixel shuffle**
  (Qwen-VL, InternVL, Llama 4, idefics3): a strided copy may cover the merge.
- **The patch embedding** as a Linear over patches unfolded on the host, so no
  convolution op is needed until a family has a conv stem (LFM3-VL, MobileNet).
- **GELU-erf and quick-GELU** if the GELU there is only the tanh form.
- Linear clamping per tensor (Gemma 4's `clamp_info_map`).

Families that need more than a ViT come later, as their own slices: Qwen2.5-VL's
window attention, Qwen3-VL's deepstack taps (Qwen3.5 files appear to carry none:
the `qwen35` text graph never reads `n_deepstack_layers`; check on a real file),
LFM3-VL's conv blocks, cross-attention resamplers (MiniCPM-V).

### Positions (stage 7)

- **1-D** for models with a NORM or NEOX rope (Gemma 4, LFM3, Llama 4): an image
  advances the position by its token count.
- **Sectioned rope** for Qwen3.5 / Qwen3.6 / Qwen3.8-27B and Bonsai 2, which use
  IMROPE (`src/llama-model.cpp`): image token `i` of a chunk starting at `p0`
  gets `t = p0`, `y = p0 + i / nx`, `x = p0 + i % nx`, and the chunk advances
  the position by `max(nx, ny)`, not by its token count
  (`mtmd_image_tokens_get_decoder_pos`, `mtmd_image_tokens_get_n_pos`). **infr
  has no such op:** `Config::rope_sections` documents that qwen35's sectioned
  rope collapses to plain NEOX when every section shares one position, which is
  true for text only. The new op must leave text-only output bit-identical, and
  a test shows it.

### Attention over image spans (stage 8)

`mtmd_decode_use_non_causal` (`mtmd.cpp`) says which projector types decode
their span non-causally, and the text model's `non_causal_type`
(`src/llama-hparams.h`) says on which layers: all (Gemma 3), sliding-window only
(Gemma 4, except E2B and E4B, which stay causal), sliding plus full (DeepSeek
4), dense only (LFM3). infr takes this as one policy value per family. The span
must sit inside one prefill chunk; llama.cpp leaves that as a TODO, infr
enforces it.

### The text model's input (stage 6)

The embedding gather stays on the GPU. Only image rows are written over the
gathered rows, at their positions; the token-embedding table is never copied to
the host. Token-only scaling (Gemma's √n_embd) applies to token rows only, and
Gemma 4's per-layer embeddings read the pad token for image rows
(`src/models/gemma4.cpp`). An input row wider than `n_embd` (deepstack) is left
for the family that needs it.

## Slices

Each slice goes through the coder–reviewer loop and lands only with its checks.
Every comparison with llama.cpp states the tool, the input and the tolerance.

- **S0 — reference tooling and files.** Build `llama-mtmd-cli` from
  `ref/llama.cpp`, and a way to dump its preprocessed tensor and its encoder
  output for a given image (check `tools/mtmd/debug` first). Pull the Gemma 4
  E2B `mmproj`, and the smallest Qwen3.5 `mmproj`, through infr's store. Record
  which test images are used (PNG, so no JPEG decoder difference can enter).
- **S1 — projector loader and preprocessing.** The `vision` feature, the
  `mmproj` loader with refusals, the preprocessing table with the `gemma4v` and
  `qwen3vl_merger` rows and both resize policies they use. Test: infr's
  preprocessed tensor equals llama.cpp's dump on the test images, value for
  value.
- **S2 — the encoder on the CPU.** The ViT builder, the new ops on the CPU, the
  `gemma4v` encoder and projector. Test: embeddings against llama.cpp's
  `mtmd_encode` on the same pixels within a stated bound, with a red check that
  removing `out_scale` fails it.
- **S3 — the encoder on Vulkan and Metal.** The new ops' kernels and an encoder
  tolerance row (GPU against infr's CPU) on both local GPUs. Metal is
  compile-checked and parity-tested in CI only.
- **S4 — splicing, Gemma 4 E2B and E4B.** Chunks, markers, placeholder ids, row
  writes, 1-D positions, causal spans; `infr run --image`. Test: logits on an
  image prompt against llama.cpp within the tolerance row's bounds; a text-only
  prompt is bit-identical to before.
- **S5 — serving.** `image_url` parts in `infr serve`, validation before
  headers, limits that count only the images new in a request (by content hash),
  cancellation between images and between encoder layers, the encode cache
  (budgeted by the rows it holds), KV reuse past an image whose content hash
  matches. Carries over the parts of PR #110 the owner named, with credit. Docs:
  CHANGELOG (Breaking for the new request field and the new 400s),
  `docs/config.md`, `infr.example.toml`, the README's server section.
- **S6 — non-causal spans** (after S7, owner 2026-12-06). The policy value, the
  span-in-one-chunk rule, the larger Gemma 4 models on sliding-window layers.
- **S7 — the Qwen line.** The `qwen3vl_merger` encoder (vision rope, the 2×2
  merge, the interpolated position table) and IMROPE in the text model: Qwen3.5
  / 3.6, Qwen3.8-27B, and Bonsai 2 if its `mmproj` is the same type.
- **Later, each its own slice when wanted:** Gemma 3, Llama 4 (tiles), LFM3-VL
  (conv blocks), DeepSeek 4 vision, Kimi on `deepseek2`, and audio.

## Decisions owed

- **Where the code lives:** a module in `infr-llama` (the graph builder and seam
  are there) with only decoding behind the `vision` feature, or a new crate. The
  plan assumes the module; S1 settles it.
- **Order after Gemma 4:** decided (owner, 2026-12-06): S7 (the Qwen line) comes
  before S6, since it serves Qwen3.5 / 3.6, Qwen3.8-27B and Bonsai 2 at once.
- **Request limits:** decided (owner, 2026-12-06): the per-request image limits
  count only the images new in a request, keyed by content hash; an image a
  client resends from an earlier turn does not count again.
- **EXIF orientation:** decided (owner, 2026-12-06): honoured in normal use, so
  a phone photo arrives the right way up. llama.cpp ignores it, so this is a
  known divergence: documented as one in the user-facing image docs (the
  README's server section and `infr run --image`'s help) in the slice that adds
  decoding, with the reference comparison keeping the stored pixels.
