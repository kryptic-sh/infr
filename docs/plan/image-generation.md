# Image generation: diffusion pipelines and models that emit images

**Status:** not started. The owner's request (2026-12-06): models that can
generate images should be able to do it in infr. Its sibling is
[image-input](image-input.md), and the two share the image-side ops.

Surveyed on 2026-12-06, by reading `ref/llama.cpp` (`5676dfbe0`) and
`ref/llama.cpp-bonsai` and the Hugging Face repos named below. Nothing has been
run yet.

## What exists to port from

- **llama.cpp generates no images**, and neither does the Bonsai fork. Every
  `*-gen` graph in `tools/mtmd/models` makes audio: `pockettts-gen`,
  `lfm3a-gen`, `drama3-gen`, `qwen3tts-gen` and `chatterbox-gen`. `mtmd.h`'s
  generation API is audio-only, and the server has no `/v1/images` route.
- **The models that can emit images are converted without that part.**
  `conversion/chameleon.py` drops `model.vqmodel`, and `chameleon.cpp` masks the
  image-token logits. `conversion/januspro.py` drops the VQ model and the
  `generation_*` heads. `conversion/sensenova_u1.py` drops the `*_mot_gen*`
  branch. Gemma4-Unified writes `suppress_tokens`, which may be image-output
  tokens: unconfirmed.
- **So the reference for every family below is its own upstream implementation**
  (diffusers, or the model's repo), run in Python on this box, or
  stable-diffusion.cpp for FLUX. What llama.cpp does give is a pattern worth
  copying from its audio generation: a separate generation stage driven by the
  backbone, split in two steps (hidden state → codes or latents, then codes →
  output), with flow matching plus CFG as one graph (`chatterbox-gen.cpp`) and
  MaskGIT unmasking (`lfm3a-gen.cpp`).

## The two kinds of model

### A. Diffusion pipelines: a text encoder, a denoiser and a VAE

The first target is **Bonsai Image**: Prism's ternary-trained **FLUX.2 Klein
4B**. Its `model_index.json` names the parts:

- `Flux2KleinPipeline`, distilled (`is_distilled: true`); its step count and CFG
  scale are to be read from the official model card in S0;
- text encoder `Qwen3ForCausalLM`, a Qwen3-4B, which is an arch infr already
  runs;
- denoiser `Flux2Transformer2DModel`, an MMDiT with double and single blocks;
- VAE `AutoencoderKLFlux2`;
- scheduler `FlowMatchEulerDiscreteScheduler`.

**Formats.** Prism ships no GGUF:

- `*-unpacked`: FP16 safetensors in diffusers layout, 16 GB with the text
  encoder;
- MLX 2-bit / 1-bit packs for Apple;
- gemlite INT2 / INT1 packs with an HQQ 4-bit text encoder, for CUDA.

GGUFs exist only for the base FLUX.2 Klein (`unsloth/FLUX.2-klein-4B-GGUF`, in
stable-diffusion.cpp's layout with Black Forest Labs' tensor names). A Bonsai
Image GGUF from an individual uploader exists and is not used: files come only
from official or reputable sources (owner, 2026-12-06). Its author notes that
ggml's `TQ1_0` / `TQ2_0` lose quality on Bonsai: their scale covers 256 weights
and Bonsai's were trained per 128 (`manifest.json` says "ternary g128").

**The plan for formats:**

- **infr's own converter**, from the unpacked safetensors to GGUF, storing the
  ternary weights in `PTQ1_0` or `PQ2_0`. Both have 128-element blocks with one
  scale, so the conversion should be lossless. That is an inference from the
  layouts. S1 checks it: every weight in a block must be `−d`, `0` or `+d`, and
  the converter refuses a block that is not.
- **Loading stable-diffusion.cpp's GGUF layout** for the denoiser, so the base
  model's files from unsloth run too.
- Reading the MLX and gemlite packs directly is declined: a third format family
  for no gain over the converter.

**Ops the seam needs beyond [image-input](image-input.md)'s:**

- for the VAE decoder: conv2d (3×3 and 1×1), GroupNorm, nearest-neighbour
  upsampling and SiLU;
- for the MMDiT: modulation (`shift`/`scale`/`gate` from the timestep and
  guidance embedding), joint attention over text and image tokens with a 2-D
  rope on the image side, bidirectional throughout, and the sinusoidal timestep
  embedding.

The denoiser's attention is bidirectional over a fixed set, which is what
`AttnMask::Canvas` provides.

**The loop:** encode the prompt once; then for each step compute the sigma, run
the denoiser and take an Euler step. CFG is a paired batch where a model uses
it. At the end, decode the latents through the VAE and encode a PNG. infr's
DiffusionGemma loop (`diffusion.rs`) is the nearest existing driver to shape it
on.

### B. Language models that emit image tokens

| Family             | Mechanism                                                                                                                                                                 | Text arch in infr  |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ |
| **Janus-Pro**      | Autoregressive VQ codes from a separate `generation_head`, fed back through `generation_embeddings` and `generation_aligner`, with CFG as a dual batch, then a VQ decoder | `llama`: yes       |
| **Chameleon**      | VQ codes inside the LLM's own vocabulary, with CFG, then a VQGAN decoder; the VQ encoder half is also its image input                                                     | `chameleon`: no    |
| **SenseNova-U1**   | A separate generation branch (mixture of transformers), probably continuous latents with a flow head                                                                      | `sensenova_u1`: no |
| **Gemma4-Unified** | Unknown: whether it emits images at all is the first thing to find out                                                                                                    | `gemma4`: yes      |

The mechanisms come from the converters' skip lists and the models' published
designs, not from code read here. Each family's first slice reads its upstream
implementation and confirms them.

## The common core and the per-family hooks

**Built once:**

- a generation-model loader (a separate file, or a section of one, with its own
  type key);
- the two-step generation API (hidden state or prompt → codes or latents, then →
  pixels);
- an iterative driver for flow, diffusion and MaskGIT steps, with schedulers as
  data;
- CFG as a paired batch;
- an autoregressive image-span loop (begin and end tokens, the grid, forced row
  and end tokens);
- the decoder op set;
- pixel post-processing (denormalise, clamp, PNG);
- `infr run` and server routes;
- memory placement for a pipeline of several models.

**Per family:**

- where the image comes from: diffusion latents, codes in the vocabulary, or a
  separate head;
- the codebook or latent shape, and the grid and its separator tokens;
- the scheduler, the step count and the CFG form;
- the decoder network.

**Shared with [image-input](image-input.md):** 2-D rope, bidirectional spans,
the image-span token layout and normalisation (inverted here). For Chameleon,
the VQ encoder that tokenises input images too.

## Slices

1. **S0: reference and files.** A Python reference on this box for Bonsai Image
   (diffusers, from the unpacked repo) and stable-diffusion.cpp. Pull the
   unpacked repo, check free space first (16 GB). Fix a seed, a prompt and a
   step count whose intermediate tensors can be dumped: text-encoder output, the
   denoiser output at step 0, the final latents and the image.
2. **S1: the converter.** Safetensors to GGUF for the denoiser and the VAE, with
   ternary blocks in `PTQ1_0` / `PQ2_0`, refusing any block that is not ternary.
   A test that every converted block decodes back to the FP16 source bit for
   bit. The stable-diffusion.cpp layout loads too.
3. **S2: the text encoder as a pipeline stage.** The Qwen3-4B's hidden states at
   the layer FLUX.2 reads, compared with the reference.
4. **S3: the VAE decoder on the CPU.** conv2d, GroupNorm and upsample on the
   seam; the reference latents decoded to pixels within a stated bound.
5. **S4: the MMDiT on the CPU.** One denoiser step from the same inputs as the
   reference, within a stated bound; then the full 4-step loop, with the final
   latents compared.
6. **S5: Vulkan and Metal.** The new ops' kernels, tolerance rows for the
   denoiser step and the VAE, and a measured time per image on both local GPUs.
7. **S6: serving.** `infr run --image-out`, and an OpenAI-style
   `/v1/images/generations` route on `infr serve`. Docs: CHANGELOG,
   `docs/config.md`, `infr.example.toml`, the README.
8. **Later, one slice per family when wanted:** Janus-Pro (on `llama`),
   Gemma4-Unified once it is known to generate, other FLUX / DiT pipelines, and
   image editing (FLUX.2 Klein takes reference images).

## Speed baseline

stable-diffusion.cpp (`ref/stable-diffusion.cpp`) built with its Vulkan backend
is the same-hardware baseline for S5's timings, as llama.cpp is for text.

## Decisions owed

- **Python reference:** decided (owner, 2026-12-06): diffusers and transformers
  run as oracles from `ref/.venv` (see
  `docs/testing/reference-implementations.md`).
- **PNG encoding:** checked 2026-12-06: `crcbl-image` encodes RGBA8 PNG through
  the `png` crate, which it is replacing with its own encoder (crcbl topic 61).
  What S6 still needs is requested in crcbl's backlog ("Requested by infr:
  `crcbl-image` features for image generation"): floats to pixels by diffusers'
  recipe, an RGB encode, a public base64 encoder, and an encoder whose size and
  speed suit per-request output; lossy formats and text chunks later. The PNG
  pieces come after crcbl's in-house PNG.
- **Order with [image-input](image-input.md):** they share ops (2-D rope,
  bidirectional attention). Building [image-input](image-input.md)'s S2/S3 first
  gives this plan those ops for free.
- **Licence:** Bonsai Image and FLUX.2 Klein 4B are Apache-2.0, which allows
  testing and redistributing a conversion. Other FLUX.2 variants have their own
  licences, to be checked per model.

## Later: video

Decided by the owner on 2026-11-30:

Deferred until this plan's image generation is solid: a few seconds of video is
hundreds of thousands of non-causal tokens across space and time, practical only
once the streaming and long-attention work matures.
