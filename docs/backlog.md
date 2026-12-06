# Backlog

Known work that is deliberately not done, with enough context to pick it up
cold.

Everything here has been triaged: it is either blocked on something, scoped out
of the slice that surfaced it, or waiting on hardware. Items that were merely
_unfinished_ do not belong here — they get done. An item leaves this file when
it lands or when it is withdrawn (with the reason recorded, so it is not
rediscovered).

Provenance tags point at the finding that opened the item:

- `CR-*` — the whole-tree correctness reviews. Their report lived at
  `docs/code-review.md` and was **deleted on 2026-08-03, folded into this
  file**: the eight findings of the 2026-08-03 pass were re-verified against the
  code and became B19–B26, all eight of which have since been fixed and deleted
  from here (`git log -S'### B19' -- docs/backlog.md` finds them). That pass's
  cleared / hardening / coverage lists survive as B27–B29. The tags on B1–B5
  come from the earlier 2026-08-01 pass, whose text the file had already stopped
  carrying (`6ab8b1c` overwrote it with the later review). A `CR-*` tag is
  therefore a historical marker for where an item came from, not a link to
  anything.

---

## Open

### Owner decisions pending

The owner's rule (2026-12-06): a question that would block the session is
recorded here instead, with the options and a recommendation, and work carries
on with everything else. When the owner decides, the decision moves into the
entry it concerns and the line here is deleted.

### Priority queue (owner, 2026-12-06)

The highest-priority work, in this order; everything else below comes after it:

1. `B-TUNABLE-KERNEL-SHAPES` — the deferred knobs (see the entry). Slices 1 to
   3d shipped; `attn_flash_reg.force_br64` waits for a production caller and
   `gemm.cm8` for the coopmat shape pick to move after the tuning resolve.
2. Plan 23, tolerance by data type — per-op precision descriptors, an emulated
   CPU reference and per-data-type offsets. The owner's order (2026-12-06): it
   lands before any work that measures against tolerance.
3. `B-ROPE-SCALING` YaRN — one shared YaRN path for every arch: Prism's qwen3
   Bonsai-1.7B / 8B / Ternary-Bonsai-8B declare it (refused at load until then);
   DeepSeek's folded in.
4. `B-ROPE-SCALING` linear — `linear` factor 8 on gemma3 4B / 12B / 27B's global
   layers (refused at load until then).
5. `B-ROPE-SCALING` opt-in YaRN — run-time YaRN for the extended context
   Qwen2.5, Qwen3 and SmolLM3 document.
6. `B-BONSAI-FULL-SUPPORT` — every Bonsai format and feature the Prism fork
   supports.
7. `B-QWEN38` — Qwen3.8: the 27B on the `qwen35` path, then Flash-Next's new
   `qwen4_exp` architecture.
8. `B-BONSAI-CPU-OPT` with `B108` — the CPU path for every Bonsai / ternary
   format, and CPU decode attention at depth, which costs every model.
9. `B-BONSAI-GPU-OPT` — the Vulkan and Metal kernels for every Bonsai format.
10. `B-SHORT-TURN-DEPTH` — `attn_partial.comp`'s 2- and 4-row turns at depth (RX
    7900 XTX).
11. `B-AMDWIN-Q4K-GEMV` — the Q4_K decode GEMV's bandwidth under the AMD Windows
    driver (RX 7900 XTX, Raphael).
12. `B-IMAGE-INPUT` — image input, starting with Gemma 4 E2B / E4B.
13. `B-IMAGE-GENERATION` — image generation, Bonsai Image first.
14. `B-MODEL-FORMATS` — formats beyond GGUF (safetensors, FP8, MLX, EXL3).

After the queue, one writer at a time (owner, 2026-12-06): the opt-in kernels
for every math feature the capability probes detect (`B-NEXTGEN-VULKAN-CAPS`
remaining ports, and `B-RDNA4-NEW-MATH`'s FP8 kernels). The owner's call
(2026-12-06): build them all here, compile-checked and `spirv-val`-validated
with gating and parity tests, off by default, and test and tune them on the real
hardware later. Also a measurement of `gemv.bf16_dot` / `gemv.subgroup_rotate`
on the RX 7900 XTX, which reports both.

### B-IMAGE-GENERATION — image generation, diffusion pipelines first (owner, 2026-12-06)

**The plan is `docs/plan/30-image-generation.md`.** llama.cpp generates no
images (its generation stage is audio only, and the converters drop the image
heads of Chameleon, Janus-Pro and SenseNova-U1), so each family's reference is
its upstream implementation. The first target is Bonsai Image (Prism's ternary
FLUX.2 Klein 4B: a Qwen3-4B text encoder, an MMDiT and a VAE, shipped as
diffusers safetensors and MLX / gemlite packs, with no GGUF from Prism). Its
ternary weights are per-128, which `PTQ1_0` / `PQ2_0` should hold losslessly
(inferred from the layouts; the plan's S1 checks it). Formats come through plan
31 (`B-MODEL-FORMATS`). Then the language models that emit images, Janus-Pro
first, which runs on `llama`.

### B-QWEN38 — Qwen3.8 support (owner, 2026-12-06)

**Kind:** new model support; the owner put it third in the queue. Official
repos, read on Hugging Face 2026-12-06: `Qwen/Qwen3.8-27B`,
`Qwen/Qwen3.8-Flash-Next` (each with an FP8 twin) and `Qwen/Qwen3.8-2.4T-A95B`
(out of reach here, out of scope).

**Qwen3.8-27B is `qwen35`.** Its `config.json` names
`Qwen3_5ForConditionalGeneration` / `qwen3_5`, and the header of
`ggml-org/Qwen3.8-27B-GGUF` reads `general.architecture = qwen35` with the
`qwen35.*` keys infr already loads (64 layers, `n_embd` 5120, full attention
every 4th layer, DeltaNet between). So it probably runs today; not yet tried.
Slice 1: pull the Q4_K_M (18.07 GiB, fits the RX 7900 XTX), compare logits with
llama.cpp on CPU and Vulkan, add tolerance rows, measure against llama.cpp at
the usual depths, and fix what does not match. The repo also ships `mtp-*`,
`dflash-*` and `mmproj-*` files: those follow `B-MTP-UNPARK`, the DFlash entry
and `B-IMAGE-INPUT`.

**Qwen3.8-Flash-Next is a new architecture, `qwen4_exp`.** Its config names
`Qwen4ExpForConditionalGeneration`: 48 layers, `n_embd` 2560, DeltaNet layers
with full attention every 4th, 512 routed experts with 10 active, and an
attention indexer (`indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`,
`indexer_compress_ratio`, `indexer_budget`) that looks like a sparse selection
in the style of DeepSeek V3.2's lightning indexer, from the key names only, not
yet compared. The reference is `src/models/qwen4exp.cpp` in `ref/llama.cpp`
(1,505 lines at `5676dfbe0`). The files are large
(`unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q2_K_XL 74.12 GiB, UD-Q4_K_XL 103.69 GiB),
so here it runs through the streaming tiers. That repo also has an `engram`
directory (BF16, IQ4_NL, Q5_1 and Q8_0 files named `*.gguf_file`, 208.62 GiB
together) whose role is unknown: find out whether the model needs it before
planning. Slice 2 is the port, from a plan under `docs/plan/`: the CPU reference
against llama.cpp first, then Vulkan and Metal through the seam, a tolerance
row, and `Op::LightningIndexer` reused where the math is the same.

### B-IMAGE-INPUT — image input on the seam, starting with Gemma 4 (owner, 2026-12-06)

**The plan is `docs/plan/29-image-input.md`**, generic across projector
families; what follows is the history and the Gemma 4 specifics it builds on.

**Kind:** new feature. infr has no image input for any model: no `mmproj`
loading, no vision encoder, no image parts in `infr serve`. The owner put it in
the queue on 2026-12-06.

**History and credit.** PR #110 (korewaChino, "feat(gemma4): image input for
infr serve (gemma4v mmproj)", opened 2026-11-25, last updated 2026-11-28) built
Gemma 4 image input from Noxyntious's encoder in the closed PR #96. The owner's
review declined it in that shape: the encoder was a separate CPU forward pass
using `gemm`, not a graph on the seam. The review then gave a design and asked
whether the author would rework it, saying that without an answer the work would
continue here, crediting both authors for the parts it reuses. There has been no
answer, so the work is ours. The review comments on #110 are the detailed
record; what binds this work is below.

**Design (from the #110 review, as corrected on 2026-11-28 against
`ggml-org/llama.cpp` `5676dfbe0`):**

- **The vision encoder is a graph on the seam**, built from ops the backends
  already have, so it runs on CPU, Vulkan and Metal, has a CPU reference, and
  has a place in the memory budget. No `gemm` dependency and no new crate for
  the model math. #110's `vision.rs` header (the op-by-op description) and
  `Gemma4Vision::open`'s tensor checks map almost one to one onto a graph
  builder and loader; its CPU encoder, with the out-scale added, can serve as a
  test reference while the graph is brought up.
- **The per-layer output scale:** `v.blk.N.out_scale.weight` (`ls_out_w`) is
  applied after the second residual in llama.cpp's `build_vit`. #110 missed it,
  and its loader did not reject unused tensors, so nothing pointed at the
  omission. The loader here refuses a projector tensor it does not use.
- **Splice only the image rows:** placeholder ids above every vocabulary, with
  the embedding rows written at the image positions only, rather than switching
  the chunk to the host-embed path. KV prefix reuse then continues past an image
  whose content hash matches. Never dequantise the whole token-embedding table
  for this.
- **Causality depends on the model.** For gemma4v, `mtmd_decode_use_non_causal`
  is true only when `n_embd` is neither 1536 nor 2560: E2B and E4B decode image
  spans causally. The larger Gemma 4 models attend bidirectionally on
  sliding-window layers only, dense layers staying causal
  (`LLAMA_NON_CAUSAL_TYPE_SWA_ONLY` in `src/models/gemma4.cpp`), and a
  non-causal span must fit in one ubatch.
- **Preprocessing as llama.cpp does it:** image tokens limited to 70..=1120
  (`set_limit_image_tokens`, default ceiling 1120), resized directly to the
  target size without letterboxing.
- **Decoding through `crcbl-image`** (our crate; 0.21.0 has what this needs)
  behind an optional `vision` cargo feature, so `image`, `gemm` and `base64` are
  not needed. For parity with llama.cpp, in order: `jpeg::decode_as_stb_image`
  (bit-exact with stb_image v2.30) or `png`/`webp::decode_stored`, then
  `tensor::opaque`, then `resize::resize_pillow(.., PillowFilter::Bicubic, ..)`,
  then `tensor::normalised_rgb` (Gemma 4: mean 0, std 1). `format::sniff` and
  the header-only `dimensions` refuse or size an upload before it is decoded;
  `ImageError::TooMuchWork` is a rejected input. The aspect-preserving size
  calculation stays here, and llama.cpp's input tensor is planar, so transpose
  at upload.
- **Keep from #110:** the validation-before-headers hook and its tests, the
  request limits and the preflight structure, the cancellation checks between
  images and between encoder layers, base64 `data:` URIs only (remote URLs never
  fetched), and the compact media tag never serving as an image's identity.
- **Open points from the review:** the image and token limits counted the whole
  conversation, which clients resend every turn; the encoder cache counted input
  bytes but not the rows it holds.

**Gemma 4 preprocessing details**, from the crcbl session's reading of llama.cpp
(not yet checked here; the steps are infr's, not the crate's):

- Target size: `mtmd_image_preprocessor_dyn_size` with
  `calc_size_preserved_ratio`, aligned to patch size times merge factor (48),
  within the token limits above, in f32 arithmetic with `round`, `floor`, `ceil`
  and a square root. Reproduce it in f32, not f64. A source already at the
  target size is used as it is.
- The `2x - 1` scale is inside the vision graph (`ggml_scale_bias` in
  `models/gemma4v.cpp`), which is why mean and std are 0 and 1: do not normalise
  twice.
- EXIF: stb_image ignores it, so the reference comparison uses the stored pixels
  (`decode_stored`, or the stb JPEG mode). Normal use honours orientation
  (owner, 2026-12-06), so phone photos arrive the right way up; that is a known
  divergence from llama.cpp, documented as one in the user-facing image docs.
- llama.cpp's arm64 builds use fast float flags and can differ by about one ulp
  in normalisation; default x86 builds are exact.

**Verification:** the projector's image embeddings against llama.cpp's
`mtmd_encode` on the same pixels, then logits on image prompts, each within a
stated tolerance; a GPU tolerance row for the encoder. Coherent output is not
evidence.

**Scope order:** Gemma 4 E2B and E4B (causal) first; then the larger Gemma 4
models with the sliding-window non-causal rule; then other families with
projectors people run (Qwen3.5 vision, and the `mmproj` files Prism ships beside
every Bonsai 2 model), each its own slice.

**Docs it owes:** CHANGELOG (Breaking for the new `GenParams` field and the new
`400` responses), `docs/config.md` and `infr.example.toml` for the
projector-path and image-token settings, the README's server section for
`image_url` parts, and a plan under `docs/plan/` before the first slice.

#110 was closed with thanks on 2026-12-06 (owner's go), crediting korewaChino
and Noxyntious and pointing at plan 29; their work is credited where it is used.

### B-ROPE-SCALING — refuse, then apply, every rope scaling our architectures' models declare (owner, 2026-12-06)

**The owner's rules (2026-12-06):** flat out refuse at load any rope format a
model declares that infr does not apply, never running it on plain RoPE; and
support every rope format that real models of the architectures infr lists
actually use. The gap is big, so it sits third in the queue, after plan 23 and
ahead of Bonsai.

**How llama.cpp applies it:** one generic path for every arch
(`llama_model::load_hparams` → `cparams` → `ggml_rope_ext`). `yarn` stretches
the low-frequency pairs by the factor and scales q·k by `1 + 0.1·ln(factor)`;
`linear` divides every angle by the factor. Both apply at every position, short
prompts included. Per layer, `llama_model::get_rope_freq_scale` uses
`rope_freq_scale_train_swa` (default 1) on sliding-window layers, so gemma3's
local layers stay unscaled.

**Survey, 2026-12-06** (official `config.json` files, gated ones through the
unsloth mirrors, llama.cpp's converter and loaders, cached and range-read GGUF
headers; not every size of every family):

| Arch                                                       | Declares                                                  | infr            |
| ---------------------------------------------------------- | --------------------------------------------------------- | --------------- |
| qwen3 (Prism Bonsai)                                       | `yarn` factor 4, original ctx 8192 / 16384                | **not applied** |
| gemma3 4B / 12B / 27B                                      | `linear` factor 8 (global layers)                         | **not applied** |
| llama, llama4                                              | `llama3` scaling, converted to `rope_freqs.weight`        | applied         |
| gemma4, lfm3                                               | partial rope as `rope_freqs.weight`, sliding-window theta | applied         |
| qwen35 / qwen35moe                                         | interleaved sections, no scaling                          | text correct    |
| deepseek2 / 32 / 4                                         | `yarn` (V4 on compressed layers only)                     | applied         |
| smollm3, ernie4_5, qwen2, official qwen3, bitnet, deepseek | none (bitnet: `linear` factor 1)                          | nothing to do   |

**Refused at load** (`refuse_unapplied_rope` in
`crates/infr-llama/src/config.rs`, with a test per rule), each error naming the
arch and the key, type or factor, until a slice below applies it:

- a declared scaling that changes an angle on an arch that does not apply it: an
  absent `rope.scaling.type` reads as `linear`, as in llama.cpp, and `none` or
  an absent, zero or unit factor (`rope.scaling.factor`, else
  `rope.scale_linear`) scales nothing, so bitnet's `linear` 1 loads. deepseek2 /
  deepseek32 apply `yarn` only, so a `linear` factor there is refused too; it
  would need the angle divisor and `deepseek2.cpp`'s score scale:
  `attn_factor_org = attn_factor·(1 + 0.1·ln f)`,
  `mscale = attn_factor_org·(1 + 0.1·log_mul·ln f)` and
  `kq_scale = mscale² / √d`, where infr's non-YaRN `mla_scale` is
  `rope_attn_factor² / √d`. deepseek4 keeps its own check (none, linear and yarn
  on its compressed tiers);
- `longrope`, a type llama.cpp does not know, and the `rope_factors_long` /
  `rope_factors_short` tensors, on any arch;
- `rope.scaling.attn_factor` other than 1 outside deepseek2 / 32 / 4 (llama.cpp
  multiplies every rope's cos and sin by it);
- `rope.dimension_count_swa` other than the rope dimension outside gemma4 (the
  only arch infr reads it for; `get_rope_params` ropes sliding-window layers
  over it).
- `rope.freq_base_swa` other than `rope.freq_base` where llama.cpp reads it and
  infr does not: llama4's chunked layers, and gemma files without a sliding
  window (infr reads it for gemma's sliding-window files and lfm3);
- qwen35 / qwen35moe `rope.dimension_sections` that is missing, holds a
  non-integer or a length other than four (llama.cpp's required
  `get_key_or_arr`), or leaves a rotary pair to the fourth interleaved M-RoPE
  stream, which llama.cpp never rotates for text (`imrope_unrotated_pair`; the
  real `[11, 11, 10, 0]` over 32 pairs loads);
- a `rope.scaling.type` that is not a string (llama.cpp's typed read throws).

deepseek2 / deepseek32 now take their factor where llama.cpp does
(`rope.scaling.factor`, else `rope.scale_linear`, zero as none), so the refusal
and the parse read the same value.

Files this refuses that loaded before: Prism's qwen3 Bonsai-1.7B (`Q1_0`) and
Ternary-Bonsai-1.7B / 8B (`Q2_0_g64`), YaRN factor 4 (read from the cached
headers), and gemma3 4B / 12B / 27B (`linear` 8, from the survey; not cached
here). Bonsai-1.7B's tolerance row stays, measured with YaRN unapplied on both
sides; `gpu_seam_tolerance_bonsai_q1_0` asserts the refusal until slice 1 turns
it back into the gate against a re-measured row.

**Evidence for slices 1 and 2:**

- Bonsai-1.7B (`yarn`, factor 4, original context 8192) on a 13-token prompt,
  run without its YaRN before the refusal: probability cosine 0.99827 and max
  |Δlogit| 0.689 on the CPU against the fork's CPU, 0.99779 and 0.645 on Vulkan
  (RX 7900 XTX) against the fork's Vulkan; against the fork run with
  `--rope-scaling none`, 0.99989 and 0.180 on the CPU, 0.99987 and 0.112 on
  Vulkan. So the gap was the YaRN, not the format.
- gemma3 (from the code, not measured): llama.cpp's
  `llama_model::get_rope_freq_scale` gives non-sliding-window layers
  `cparams.rope_freq_scale` (`1 / rope.scaling.factor`) and sliding-window
  layers `rope_freq_scale_train_swa = 1`, while infr's gemma3 path changes only
  the base between the two kinds of layer (`Config::swa_rope_theta`) and has no
  frequency divisor (`rope_freqs` comes only from a `rope_freqs.weight` tensor).

**Slices, in queue order:**

1. **YaRN on every arch**, one shared implementation on CPU, Vulkan and Metal
   with DeepSeek's kept bit-identical (or what moved, and why, stated). It reads
   the factor, `original_context_length`, `attn_factor`, `beta_fast`,
   `beta_slow` and `ext_factor` exactly as llama.cpp derives them, its per-arch
   defaults included. Verified on Bonsai-1.7B against the fork (the evidence
   above) and on one more YaRN model of another arch if one exists (check free
   disk first), with synthetic tests that go red with YaRN off. Every tolerance
   row whose model declares YaRN is re-measured on Vulkan0 and Vulkan1 with it
   applied, and those models' reference-cache entries refreshed. Not checked
   yet: how the gap grows with depth (the ramp touches the low-frequency pairs,
   which matter more as positions grow).
2. **`linear` on gemma3's global layers only**, against llama.cpp on gemma3 4B;
   tolerance rows for it.
3. **Run-time opt-in YaRN** (llama.cpp's
   `--rope-scaling yarn --rope-scale N --yarn-orig-ctx`), a config key and CLI
   flag, for the extended context Qwen2.5, Qwen3 and SmolLM3 document. Not a
   correctness defect today: both engines run these unscaled by default.

### B-BONSAI-S6-PARKED — the pq2_0m KV cache, parked on a Vulkan two-width bug (2026-12-06)

**Kind:** work in progress, parked to keep to one writer; resumes under queue
item `B-BONSAI-FULL-SUPPORT`.

Plan 28 S6 (the `pq2_0m` KV cache with its attention rotation) is on the remote
branch `xtx-win/s6-pq2_0m-kv-parked`: `5f00a01c` (the slice), `15671b8f` (review
round 2 WIP, with the backlog entries `B-PQ2_0M-VULKAN-TWO-WIDTHS` and
`B-COOPMAT-NEG-ZERO-PRODUCT`) and `cbba26b7` (temporary `INFR_DIAG_*`
diagnostics, dropped before the squash). The open defect: on gemma-4-E2B (head
widths 256 and 512) Vulkan is wrong when the Q/K rotation runs on some layers
and not others, KL(CPU‖Vulkan) 0.29 with both layer kinds rotated and 1.37 with
Q/K rotated and V not, on the RX 7900 XTX (smaller, 2e-2, on the iGPU); V alone
is clean (7.5e-4) and perturbing the CPU reference never passes 3e-2, so it is
not rounding sensitivity. Suspect: the rotated `QkNorm` → `Rope` → `Hadamard` →
`Copy`-to-f16 path sharing scratch (`q`, `q16`, `k`, `k16`) with the unrotated
`QkNormRope` layers in one graph. Next: a one-op red test of that sequence
against the CPU, the run with `INFR_NO_COOPMAT=1`, K-only and Q-only rotation,
and `quant_kv_pq2_0m` from f32 against the f16-source build. Then fix, rerun
both GPUs, drop `cbba26b7`, squash `15671b8f` into `5f00a01c`.

The coopmat finding is parked beside it on `xtx-win/coopmat-neg-zero-parked`
(`9ca40627`, a WMMA probe): f16 operands round to nearest, but a negative
activation times a zero weight biases the f32 result one ulp toward −∞, the
candidate for the Bonsai first-row gap. Not yet confirmed, emulated or measured
per model.

### B-BONSAI-FULL-SUPPORT — support everything the Prism llama.cpp fork supports for Bonsai (owner, 2026-12-06)

**Kind:** new formats and model support; queued after `B-TUNABLE-KERNEL-SHAPES`
slice 3. Reference: the fork at `ref/llama.cpp-bonsai` (branch `prism`,
`ba8becb` on 2026-12-06), built for CPU (`build/`) and Vulkan (outside the tree;
see the plan). **The plan is `docs/plan/28-bonsai-support.md`**, which lists
what the fork has and infr does not, in slices.

- **Formats infr does not recognise at all** (no `DType` in `infr_core::tensor`,
  no mapping in `infr-gguf`'s type table, read 2026-12-06): the KV-only `PQ2_0M`
  (145). A file in it is refused on load.
- **`prism.hadamard` beyond plan 28 S2b** (S2a and S2b run it on `qwen35`, with
  tolerance rows for Ternary-Bonsai-2-2B and the `Op::Hadamard` butterfly):
  - **Metal never ran it.** `hadamard_f32` (`elementwise_norms.metal`) was
    written beside the Vulkan kernel and not compiled or run on this Windows
    box; macOS CI compiles the library. No Metal run of a Bonsai 2 model, or of
    `Op::Hadamard` against the CPU, exists.
  - **Decode still loses 6-8% to the transform** on the RX 7900 XTX: tg128 385.7
    t/s with `Op::Hadamard` against 418.7 with the transform removed (wrong
    output), and 295.6 against 314.1 at depth 16384; prefill is within 1-4%
    (plan 28 S2b has the table). Each folded input is one more dispatch (up to
    one per `Site` per layer, plus the head's and the embedding's inverse).
    Fusing the signs and butterfly into the op that writes the activation (the
    RMSNorm before `attn_*`/`ffn_*`, the gated activation before `ffn_down`)
    would remove them; not tried.
  - **`Op::Hadamard`'s kernels reserve the widest block's shared memory at every
    block.** `hadamard.comp` and `hadamard_f32` each declare a
    `HADAMARD_MAX_BLOCK` f32 array (16 KiB), where the Bonsai 2 files' block of
    512 needs 2 KiB. Sizing the array per block (a specialization constant on
    Vulkan, a function constant on Metal) would let more workgroups share a
    compute unit, which may recover part of the decode loss above. Unmeasured.
  - **`gdn_v_grouped` regrouping is one `Op::CopyStrided` per key head per value
    head of a group** (`HadamardOps::forward_grouped`), so `nk·rep` ops per
    DeltaNet layer (48 on a 48-value-head, 16-key-head model). Not measured; a
    single permute op (or folding it into `Op::Hadamard` as an input
    permutation) is the fix if it shows.
  - **Refused, not wired:** every arch but `qwen35` (the fork also allows
    `llama`, `qwen3`, `qwen3moe`, `qwen35moe`, `qwen3next`, `gemma4`), folded
    expert weights (`*_exps`, `*_shexp`: `ffn_down_exps` reads an activation
    inside `Op::MoeFfn`), the MTP draft head, and the MTP head of a folded model
    (`load_mtp_head`).
  - **`gdn_v_grouped` with more than one value head per key head** is tested
    only on a synthetic model; no real file with it was run.
  - **DeltaNet q/k normalization: needs a decision.** The fork keeps
    `x / max(‖x‖, eps)` (`ggml_l2_norm`, `src/models/qwen35.cpp`); infr and
    upstream compute `x / sqrt(‖x‖² + eps)`. On Ternary-Bonsai-2-2B (CPU, the
    13-token fork dump) swapping infr's CPU to the fork's form moved the top
    logit by 0.013 and left the fork gap where it was (max |Δlogit| 0.124 →
    0.131, probability cosine 0.9999959 → 0.9999960). Matching it means a gated
    flag through `Op::DeltaNet` on all three backends for no measured gain; not
    done.
- **Each format needs:** the `DType` and GGUF mapping, `dequant_block`, its
  `decode_spec`, a CPU kernel (AVX-512 VNNI, AVX2, NEON, scalar oracle), Vulkan
  and Metal kernels, and a tolerance row on a real model compared with the
  fork's logits. Follow how `Q2_0` was wired in.
- **Beyond formats:** inventory every Bonsai-specific change the fork makes over
  upstream (architectures, GGUF metadata keys, tokenizer or chat-template
  handling, sampling) and support each one, or record here why not.

### B-BITNET-TL2-ID-CLASH — BitNet's `TL2` shares type id 42 with `Q2_0` (2026-12-06)

**Kind:** considered, not fixed. BitNet's ggml (the llama.cpp microsoft/BitNet
pins as `3rdparty/llama.cpp`, isHuangXin/llama.cpp `390c3077`,
`ggml/include/ggml.h`) defines `GGML_TYPE_TL2 = 42`, the id infr's
`ggml_type_to_dtype` maps to `DType::Q2_0` (and `TL1 = 38`, which infr does not
map, so a `TL1` file is refused as an unsupported type).

- **What happens:** a BitNet `TL2` file parses as `Q2_0`. Since plan 28 S1,
  `check_tensor_layout` sizes it as `Q2_0`, and `TL2`'s size (BitNet's
  `ggml_nbytes` special case) differs, so in practice the file is refused on a
  tensor offset or on running past the end of the file instead of decoding
  garbage. Not guaranteed: a file whose `TL2` tensors happened to size the same
  as `Q2_0` would still load. No `TL2` file was tried.
- **Why not fixed:** nothing in a tensor's type id tells the two apart, and
  supporting `TL2` (a lookup-table kernel format) is not planned.
- **What a fix needs:** a signal to tell them apart before mapping id 42 — a
  metadata key or value the BitNet converter writes (to be found in its
  converter, not assumed), or the tensor sizes themselves — then a clear "BitNet
  `TL2` is not supported" error, with a test on a synthetic file.

### B-GGUF-ROW-BLOCK-CHECK — the loader checks a quantised tensor's element count, not its row width, against the block size (2026-12-06)

**Kind:** finding, not fixed (raised in plan 28 S3's review). **Evidence: code
reading only; no file with such a tensor was built or loaded.**

- **What it does:** `Gguf::map_and_parse` in `crates/infr-gguf/src/lib.rs`
  refuses a block-quantised tensor whose total `numel` is not a whole number of
  blocks (`block_layout(dtype).0`). The fork's `ggml/src/gguf.cpp` (and upstream
  llama.cpp's) refuses one whose `ne[0]`, the row width, is not; the comment
  above infr's check even cites that `ne[0]` check while the code tests `numel`.
- **What slips through:** a tensor whose rows are not whole blocks but whose
  total is (say 192-wide `PQ2_0` rows, 2 of them, 384 elements). Its rows then
  start mid-block. On the CPU, `Op::Linear` takes no int8 kernel for it
  (`blk32_batch` requires `in_f` of whole blocks), so it falls to the dequant
  route, which decodes it wrong rather than refusing. The GPU backends were not
  checked for this case.
- **Fix:** in `map_and_parse`, refuse every block format (not `I2S`, whose
  groups are checked separately) when `shape[0] % block_elems != 0`, with the
  tensor's name and shape in the error, and keep or drop the `numel` check
  (implied by the row check). It touches the loader only, plus a test with a
  ragged-row tensor in the same file's test module. The legacy group-128 `Q2_0`
  detection reads `ne0` too (`legacy_padded`); check that its tests still build
  their files with whole-block rows.

### B-BONSAI-CPU-OPT — optimize the CPU path for every Bonsai / ternary format (owner, 2026-12-06)

**Kind:** CPU performance; queued after `B-BONSAI-FULL-SUPPORT`. Covers `Q2_0`,
`TQ2_0`, `TQ1_0` and the new `Q1_0` / `PQ2_0` / `PTQ1_0` as they land.

- **Baseline, 2026-12-06** (Ryzen 9 9950X3D, 16 threads, `agent-lock perf`,
  `Ternary-Bonsai-1.7B` `Q2_0_g64`, infr `b8b45814` `--ngl 0`, against
  `llama-bench -ngl 0` from `ref/llama.cpp` `5676dfbe0` ("up") and the fork
  `ba8becb` ("fork"); two rounds, tools alternated):

  | Shape       |          infr |            up |          fork |
  | ----------- | ------------: | ------------: | ------------: |
  | pp512       | 244.8 / 240.9 | 379.4 / 379.9 | 374.7 / 364.1 |
  | pp8         | 191.5 / 188.7 | 306.1 / 317.7 | 310.0 / 296.2 |
  | tg128       |   45.5 / 45.3 | 129.5 / 122.4 | 126.5 / 124.6 |
  | tg64@d4096  |   13.1 / 13.0 |   56.4 / 59.1 |   58.5 / 60.2 |
  | tg64@d16384 |   3.72 / 3.65 |   23.8 / 23.7 |   24.8 / 24.1 |

  infr's prefill at depth was **not** measured: `infr bench --ngl 0` ignores
  `-d` for prefill (`B-BENCH-CPU-DEPTH`), so its `pp@dN` figures are depth-0
  runs and were discarded (llama.cpp's were up 280.2 / 311.1 and fork 309.6 /
  294.9 at pp512@d4096, up 201.1 / 197.4 and fork 202.2 / 195.4 at pp512@d16384,
  up 100.0 / 100.8 and fork 119.8 / 126.8 at pp4@d4096, up 32.4 / 33.3 and fork
  43.8 / 42.7 at pp4@d16384). **Fix `B-BENCH-CPU-DEPTH` first**, then take the
  prefill-at-depth and 32768 cells. The `tg64@d32768` run was stopped after 44
  minutes in infr's first rep (the tg arm prefills the depth as its prompt, and
  CPU prefill at depth is unmeasured).

- **`PTQ1_0` (plan 28 S4, 2026-12-06) has a scalar kernel only:**
  `vec_dot_ptq1_0_batch` (the `Q8x32` activation, as the fork pairs it with
  `Q8_0`) expands each row through `tq1_0_expand_row::<128>` into a fresh `Vec`
  per row and runs plain `i32` dots, at one row and at several; it has no SIMD
  tier, as `TQ1_0`'s kernels have none. Not measured: no `PTQ1_0` CPU throughput
  against the fork yet.
- **`Q1_0` and `PQ1_0` (plan 28 S5, 2026-12-06) share that scalar path:**
  `vec_dot_q1_0_batch::<QK>` expands the signs to `±1` bytes per row
  (`q1_0_expand_row`) and runs `vec_dot_i8_blocks_q8x32`, the dot `PTQ1_0` uses.
  No SIMD tier. Not measured against the fork.
- **Read in the code, not measured (2026-12-06):** `vec_dot_q2_0_batch` serves
  decode and prefill; its AVX2 and VNNI arms call `q2_0_expand_codes`, which
  allocates two `Vec`s and writes every 2-bit code out as a byte for every row
  on every call, so a decode token pays a heap allocation and 4× the row's bytes
  per weight row. Each 32-element sub-block ends in a horizontal add and a
  scalar float multiply-add. There is no NEON arm (aarch64 runs the scalar
  oracle). `TQ2_0`'s `vec_dot_tq2_0` also expands the row (`tq2_0_expand_row`)
  per call.
- **Fix directions:** unpack in registers (shift / mask / `pshufb`) with no
  allocation; keep vector accumulators across blocks (changes the float
  summation order, so held to the tolerance rows instead of bit identity); a
  NEON arm; a repacked or decode-once layout if the measurement says decode is
  not bandwidth-bound.

### B-BONSAI-GPU-OPT — optimize the Vulkan and Metal kernels for every Bonsai format (owner, 2026-12-06)

**Kind:** GPU performance; queued after `B-BONSAI-FULL-SUPPORT`. Covers the same
formats as `B-BONSAI-CPU-OPT`, on every device we have: the RX 7900 XTX and the
Raphael iGPU here (AMD Windows driver), plus Xe1 / MX550 / RDNA4 through the
other sessions.

- **Already open for `Q2_0`:** `B-TERNARY-Q2_0-GAP` (Raphael `Bonsai-1.7B`
  `pp2@8k` / `pp8@8k` / `tg`, and testing the 1-warp `Q2_0` GEMV `706a435c` on
  Raphael) and `B-XE1-MX550-BEAT-LLAMA` Slice 17 (Bonsai short turns on Xe1,
  MX550 `tg128`). Fold those in rather than duplicating them.
- **New formats:** each new format's first Vulkan / Metal kernel lands correct
  first (tolerance rows), then is tuned against the fork's Vulkan build, with
  any new shape or threshold exposed through `crates/infr-vulkan/src/tuning/`.
- **`PQ2_0` (plan 28 S3, 2026-12-06) has only the float-activation Vulkan
  kernels:** the dense GEMV (`native_pq2_0`), multi-row GEMV, coopmat GEMM,
  expert GEMVs and embedding gather, all `native_decode.glsl`'s `Q2_0` decode at
  `Q2_0_QK = 128`. Every int8 tier `Q2_0` takes keys on `DType::Q2_0` and so
  declines it: the dp4a decode GEMVs (`mmv_mw.decode_int8`, `mmv_mw.q2_warp`),
  the dense and MoE `mmq` (`MOE_MMQ_DTYPES`), `i8cm` and the wide mmq. Each has
  a 64-element block baked in (`kq_stage.glsl`, `native_gemm_mmq_q2_0.comp`,
  `native_mmv_q2_warp.comp`, the mrow mmv's `FMT_Q2_0` arm) and would take the
  same block-size parameter. Not measured: no `PQ2_0` throughput on either GPU
  yet, against the fork or against the `Q2_0` file. On a non-coopmat device (the
  Raphael iGPU) its prefill takes no tiled GEMM: `nc_gemm_choice` offers none,
  so it runs `Recorder::linear_native_at`'s GEMVs.
- **`PTQ1_0` (plan 28 S4, 2026-12-06) has the kernels `TQ1_0` has and no more:**
  the dense GEMV (`native_ptq1_0`), coopmat GEMM, the expert GEMVs and the
  embedding gather, all `native_decode.glsl`'s `TQ1_0` decode at
  `TQ1_0_QK = 128`, and on Metal `DEC16_TQ1_0_CODEC` at 128. No multi-row GEMV
  and no int8 tier exists for either format. Not measured: no `PTQ1_0`
  throughput on either GPU yet.
- **`Q1_0` and `PQ1_0` (plan 28 S5, 2026-12-06) have only the float decode:**
  the dense GEMV, coopmat GEMM, the expert GEMVs and the embedding gather from
  `native_decode.glsl`'s `FMT_Q1_0` at `Q1_0_QK` 128 and 64, and Metal's
  `DEC16_Q1_0_CODEC`; no multi-row GEMV and no int8 tier (a sign-bit dp4a decode
  would be cheap). Not measured: no throughput on either GPU yet.
- Measure shallow and deep cells (16k and 32k) on both GPUs here, raw `t/s`
  beside every ratio.

### B-XE1-MX550-BEAT-LLAMA — Beat llama.cpp across remaining Xe1 & MX550 shapes (2026-12-06)

**Kind:** Vulkan kernel + tuning optimization campaign for Intel Xe1 iGPU
(`Vulkan0`, Mesa ANV 26.3.1) and NVIDIA GeForce MX550 (`Vulkan1`, driver
620.73.04), closing every remaining loss cell vs `llama.cpp` (`d8c5a344f`)
documented in `docs/perf/devices/{xe1-anv,mx550}.md`.

#### Parked WIP branch: `park/xe1-mx550-nc-fa-min-head-rows` (`6e2db2d9`)

- **What is implemented (Slice 14A):** Extracted `nc_fa_admits(...)` in
  `crates/infr-vulkan/src/adapter.rs` calling
  `flash_prefill_covers(rows, nkv, kv_len, be_.tuning())` so non-coopmat
  `attn_nc_fa` honors `attn_flash.min_head_rows` (default `64`) identically to
  coopmat `attn_flash` (`flash_geom`), plus unit test
  `adapter::tests::nc_fa_admits_honors_flash_min_head_rows` and doc updates in
  `crates/infr-vulkan/src/tuning/families.rs` and `docs/config.md`. Light gate
  passed (`340/340` lib tests, 0 clippy warnings).
- **Measured 3-round ABBAAB wins so far** (`gemma-3-1b-it`, `nkv = 1`, where
  `attn_nc_fa_hd256_g2` previously launched only 2 workgroups across the entire
  GPU at `pp8`/`pp16` depth):
  - **MX550 (`min_head_rows = 1 -> 64`):** `pp8@8k` 193.4/187.0/191.8 (190.7) →
    349.3/345.8/347.5 (347.5 t/s, +82.2%, +34.2% ahead of `llama.cpp` 259);
    `pp16@8k` 285.4/285.1/284.0 (284.8) → 358.1/355.5/353.7 (355.8 t/s, +24.9%,
    +13.3% ahead of 314); `pp8@16k` 136.1/136.0/135.9 (136.0) →
    282.1/282.0/275.8 (280.0 t/s, +105.9%, +11.1% ahead of 252); `pp16@16k`
    217.7/217.2/220.3 (218.4) → 284.2/282.4/282.4 (283.0 t/s, +29.6%).
  - **Intel Xe1:** `pp8@8k` (`1 -> 16`) 69.5/69.9/69.6 (69.7) → 95.1/94.8/94.7
    (94.9 t/s, +36.2%, +3.2% ahead of 92); `pp16@8k` (`1/16/64` single probe)
    136.3 / 135.9 / 142.1 t/s (`64` default also wins at 8k!); `pp8@16k` r1 50.6
    → 70.6 t/s (+39.5%).
  - **Zero regression on `nkv = 8` models** (`Qwen3-0.6B`/`1.7B`, `Bonsai-1.7B`:
    `8 * 8 = 64 >= 64` stays on `attn_nc_fa`).
- **What is left to land Slice 14A:** Finish the remaining 2 Xe1 `pp8@16k` +
  `pp16@16k` ABBAAB rounds (confirm whether default `64` needs no `table.toml`
  row or whether Xe1 prefers `16` at `pp16@16k`), add `CHANGELOG.md` entry, run
  independent review (`0 blockers, 0 nits`), run full workspace gate,
  merge/cherry-pick onto `main`, and delete
  `park/xe1-mx550-nc-fa-min-head-rows`.

#### Profiled Next Optimization Slices (Ready to Pick Up Cold)

1. **Slice 14B — Optimize `attn_nc_fa.comp` (`MX550 Q06 load@4k` -59%,
   `G3 load@8k` -53%, `Xe1 G3 load@16k` -7%):**
   - `INFR_PROF_OPS=1` on `MX550 Q06 load@4k` proved `attn_nc_fa_hd128_g2` takes
     **62.1% of total GPU time (4.29 s, 4.8 ms/dispatch)** — not submit-cap
     throttling.
   - Root cause: `attn_nc_fa.comp` re-loads `Qs` from global memory on every
     `b0` KV block × `hd/32` chunks, stages `Qs`/`KVs` in `f32` `vec4` (> 24 KB
     shared → 1 WG/SM on MX550), burns 15 barriers (`hd=128`) / 27 barriers
     (`hd=256`) per 64 keys, and has low register blocking (`4×2` QK, `2×4` PV).
   - Fix: stage `Qs` ONCE before the `b0` loop in `f16vec4` + stage `K`/`V` in
     `f16vec4` (`BN = 32`, ~22.4 KB shared → 2 WGs/SM on MX550, 0 `k0`/`VC`
     chunk loops for `hd=128`, 4–5 barriers/block instead of 15, higher
     `4×4`/`4×8` register blocking).
2. **Slice 15 — Fix `FMT_Q6K` `lm_head` bandwidth in `native_gemv_kq_warp.comp`
   (`MX550 Q06 tg128` 132 vs 155 t/s -15%, `tg64@4k` -6%, `tg256@4k` -7%):**
   - `INFR_SEAM_NO_REPLAY=1 INFR_PROF_OPS=1` on `MX550 Q06 tg32` proved
     `lm_head` (`lin_vocab_out`, `Q6_K`, `1024 → 151936`, 127.6 MB) takes **2.3
     ms/token (31.8% of total GPU time = ~55.5 GB/s vs 112 GB/s peak)**.
   - Root cause: `native_gemv_kq_warp.comp` `FMT_Q6K` issues overlapping `NW2`
     loads per lane (~3× read amplification across the 210-byte superblock).
     Eliminating the load amplification (or comparing against `dp4a` `mmv_mw` /
     `nr=4`) should recover ~100 GB/s (~1.1 ms saved/token → `Q06 tg128`
     ~155–160 t/s).
3. **Slice 16 — Optimize `attn_partial_mrows.comp` (`Xe1` & `MX550`
   `pp2`/`pp4`/`pp8@depth`, -11% to -49%):**
   - `INFR_PROF_OPS=1` on `Xe1 Q17 pp4@8k` proved `attn_partial_mrows_c256_bda`
     takes **67.6% of total GPU time (4.4 ms/layer)**.
   - Root cause: `attn_partial_mrows.comp` has `g = 1` head/workgroup
     (re-streaming K/V 2×–4× across GQA heads) and pins
     `requiredSubgroupSize = 32` (forcing SIMD32 register spilling on Intel
     Xe1). Add `-DGQA_G=2|4` head sharing and native SIMD16 reduction.
4. **Slice 17 — Bonsai short turns & MX550 `B17` decode
   (`Xe1 B17 pp2/pp4/pp8@d0` -11% to -33%, `MX550 B17 tg128` -2.0%):**
   - `INFR_PROF_OPS=1` on `Xe1 B17 pp4@d0` and `pp8@d0` proved **93.7%–94.0%**
     of GPU time is in `native_mmv_mrow_q2_0_o4`. Allow
     `native_mmv_q2_warp_mrow.comp` (already built and verified bit-exact) to
     serve ordinary `m = 2..8` `Q2_0` prefills under a tuning gate, and squeeze
     +3% out of `native_mmv_q2_warp_k16_nr1` on MX550 to flip `B17 tg128`
     (`124.4` vs `127`), `tg64@2k` (`93.9` vs `94.36`), and `tg256@2k` (`92.8`
     vs `95`) into wins.
5. **Slice 18 — Intel Xe1 `pp512` (`-10.5%` to `-33%`) & full fresh re-sweep:**
   - Profile `native_gemm_mmq_wide.comp` `-DACT_LO` (`B-DP4A-GEMMA3-INT8`) on
     Intel Xe1 vs `llama.cpp` to close remaining `pp512` gaps without
     compromising `gemma-3` accuracy; re-sweep all cells (including stale `‡`
     Bonsai rows) and update `docs/perf/devices/{xe1-anv,mx550}.md` and
     `docs/perf/results.md`.

### B-NEXTGEN-VULKAN-CAPS — audit existing capability usage and add next-gen NVIDIA/AMD probes & opt-in kernels (2026-12-05)

**Kind:** Vulkan capability detection + opt-in next-gen math kernels (off by
default behind tuning parameters where unmeasured, per `AGENTS.md`).

From the 2026-12-05 `infr-vulkan` capability audit:

1. **Structural cleanups on existing capabilities**:
   - **Done (2026-12-05):** Decoupled `VK_KHR_shader_bfloat16` and
     `VK_EXT_shader_float8` `VkDevice` extension + feature enablement
     (`crates/infr-vulkan/src/lib.rs`) from `coopmat_bf16.is_some()` /
     `coopmat_f8.is_some()` so scalar/dot `bf16` and `f8` kernels can safely key
     off `caps.bf16` / `caps.bf16_dot` / `caps.f8`.
   - **Done (2026-12-05):** Fixed `coopmat_f8`
     (`crates/infr-vulkan/src/caps.rs::select_coopmat_f8_shape`) to require
     `CT_E4M3` (matching `native_gemm_f8cm_q8_0.comp`'s `floate4m3_t`) instead
     of accepting `CT_E5M2`.
   - **Done (2026-12-05):** Migrated `bf16_coopmat` and `f8_coopmat` from legacy
     `kernels.vulkan.*` (`INFR_BF16_COOPMAT` / `INFR_F8_COOPMAT`) into
     `crates/infr-vulkan/src/tuning/families.rs` as `gemm_bf16cm.enabled` and
     `gemm_f8cm.enabled` (default `false`).
2. **Next-gen NVIDIA (Ada/Hopper/Blackwell) & AMD (RDNA4+) capability probes +
   opt-in kernels**:
   - **Probes done (2026-12-05):** Exposed `Capabilities::bf16_dot`,
     `Capabilities::coopmat2`, `Capabilities::coopvec`, and
     `Capabilities::subgroup_rotate` in `infr-core` + `infr-vulkan` (`vkext.rs`,
     `lib.rs`), enabled each extension + feature struct on `VkDevice` when
     supported, surfaced `bf16dot:y/n`, `cm2:y/n`, `cvec:y/n`, `sgrot:y/n` in
     the Vulkan startup banner, and added ABI layout + `enable()` unit tests.
   - **Done (2026-12-05) — P2 `shaderBFloat16DotProduct` & P4
     `VK_KHR_shader_subgroup_rotate`:** Added opt-in `gemv.bf16_dot`
     (`native_bf16_dot{,_res}`, `native_mrow_bf16_dot` via `GL_EXT_bfloat16`)
     and `gemv.subgroup_rotate` (`native_bf16_sgrot{,_res}`,
     `native_mrow_bf16_sgrot` via `GL_KHR_shader_subgroup_rotate`), both default
     `false`, with GPU parity tests in `float_gemv_bw.rs`.
   - **Done (2026-12-05) — P5 Native FP4 (`E2M1`) coopmat probe & P6 NVIDIA
     post-Turing `DeviceArch` bucketing:** Added `ShaderOcpMicroscalingFeatures`
     (`VK_EXT_shader_ocp_microscaling_types` / `shaderFloat4`),
     `select_coopmat_f4_shape` (`VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT`),
     `Capabilities::f4_coopmat` + `f4cm:y/n` startup banner, and separated
     NVIDIA post-Turing GPUs into `NvidiaAmpere` / `NvidiaAda` /
     `NvidiaBlackwell` in `caps.rs` + `tuning/mod.rs` (keeping MX550 as
     `NvidiaPreTuring` and RTX 2080 Ti as `NvidiaTuring`).
   - **Done (2026-12-05) — P1 `VK_NV_cooperative_matrix2` (`gemm_f8cm.coopmat2`)
     & P3 `VK_NV_cooperative_vector` (`gemv.coopvec`) opt-in kernels (compile-
     checked & `spirv-val`-validated, ready for NVIDIA Ada/Blackwell testing):**
     Added `-DUSE_CM2` builds (`native_gemm_f8cm_cm2_q8_0{,_n128}`) using
     `coopMatPerElementNV` in-fragment descale + direct `coopMatStore` on full
     interior tiles gated behind `gemm_f8cm.coopmat2` (default `false`,
     requiring `caps.f8_coopmat() && caps.coopmat2 && gemm_f8cm.enabled`), and
     added `native_gemv_f16_coopvec.comp` (`native_f16_coopvec{,_res}`) using
     `coopVecMatMulNV` (`M = 16, K = 32`) for `m = 1` F16 decode GEMV gated
     behind `gemv.coopvec` (default `false`, requiring
     `caps.f16 && caps.coopvec`, `in_f % 32 == 0 && out_f % 16 == 0`, and
     64-byte BDA alignment).
   - **Remaining opt-in kernel ports**:
     - **P1 `VK_NV_cooperative_matrix2` follow-ons**: hardware validation of
       `gemm_f8cm.coopmat2` and of `attn_flash.coopmat2` on NVIDIA
       Ada/Blackwell. `attn_flash.coopmat2` (2026-12-06, `attn_flash_cm2.comp`:
       workgroup-scope S/P/O, in-fragment softmax, clamped tensor-layout Q/K/V
       loads, the usual split partials) is compile-checked and `spirv-val`'d
       only; run the ignored `attention_prefill_flash_coopmat2_matches_cpu` on a
       `cm2:y` device, then measure it against `attn_flash_warp` /
       `attn_flash_sg` at pp512 and at depth 16k/32k. Not covered by the build:
       other head dims, the BDA / staged / dequant-in-flash paths, and the GQA
       fold (which it overrides). Coverage gap: the `cm2` routing in
       `Recorder::attention_prefill_flash` (its precedence over the fold,
       `sg_rows` and `row_own`, and the 64-row tile pick) is exercised only by
       that ignored GPU test, which skips on every device here; the unit test
       covers the gate function `flash_coopmat2_ok`, not the routing.
     - **Naming nit, not fixed:** `native_gemm_f8cm_q8_0.comp`'s `-DUSE_CM2`
       per-element callback `descaleElem` lacks the domain prefix `AGENTS.md`
       asks of GLSL helpers (it would be `gemm_f8cm_descale`); left for a change
       that touches that shader anyway.
     - **P3 `VK_NV_cooperative_vector` follow-ons**: hardware validation of
       `gemv.coopvec` and `moe.coopvec` on NVIDIA Ada/Blackwell. `moe.coopvec`
       (2026-12-06, `native_gemv_id_f16_coopvec.comp`: the F16 expert-bank id
       GEMV for decode and small-batch MoE, swapped in by
       `Recorder::linear_native_id_multi_at`) is compile-checked and
       `spirv-val`'d only; run the ignored `moe_f16_coopvec_gemv_matches_host`
       on a device with the extension, then measure against `native_idm_f16`.
       Not covered: quantized expert banks (coopvec takes f16 / fp8 / int8
       matrices, so a Q8_0 or K-quant bank would need a repack or an int8
       coopvec path), the paged pager arena, and the single-slot
       `linear_native_id`. Known gaps in both coopvec kernels (`gemv.coopvec`,
       `moe.coopvec`), to settle on hardware:
       - **The mapping, not the primitive, is the likely cost.** Each invocation
         points `coopVecMatMulNV` at its own 16-row matrix tile with `RowMajor`
         layout, not one shared matrix in `InferencingOptimal` layout (which
         needs a `vkConvertCooperativeVectorMatrixNV` repack at load). A slow
         result should be read as "this mapping is slow" and measured against a
         shared-matrix, `InferencingOptimal` layout before concluding coopvec
         does not pay.
       - **f16 activation range.** `x` is rounded to f16 on the way in, so an
         activation past 65504 becomes inf; the down projection's input is not
         normalised, so a large-activation model can hit it where the float path
         does not. A scaled input (or an F32-input entry, where a device lists
         one) would close it.
       - **Unprobed on hardware:** `probe_coopvec_combos`
         (`vkGetPhysicalDeviceCooperativeVectorPropertiesNV`) and the
         `caps.coopvec_f16_f32` gate (the F16-input / F32-result entry and
         `vulkanMemoryModel`) have only run their extension-absent path here.
     - **P5 Native FP4 (`E2M1`) coopmat kernels — blocked on the shader
       toolchain (checked 2026-12-06):** an opt-in FP4 coopmat GEMM for MXFP4 /
       NVFP4 weights (whose nibbles are already E2M1 codes) cannot be written in
       GLSL yet. `GL_EXT_float_e2m1` (`GL_EXT_ocp_microscaling_types`) adds
       `floate2m1_t`, but forbids it in buffer and shared memory, has no
       conversion from wider floats (only constants and the `unpackFloat*xfe2m1`
       intrinsics), and says nothing about cooperative matrices; glslang
       (shaderc v2026.3 in Vulkan SDK 1.4.357.0, and upstream `ParseHelper.cpp`
       on 2026-12-06) rejects `coopmat<floate2m1_t, ...>` with "coopmat invalid
       basic type" (the coopmat component whitelist stops at `floate4m3_t` /
       `floate5m2_t`). Only a hand-built SPIR-V type through
       `GL_EXT_spirv_intrinsics` would get past it, which was declined as
       unverifiable without hardware. Resume when glslang accepts E2M1 coopmat
       components. Design notes for then: both operands must be E2M1 (the probe
       requires it), so activations need per-block (block = 32 for MXFP4, 16 for
       NVFP4) scales and every K-block's sub-product needs the outer-product
       rescale `s_act[row] * s_w[col]`, which a plain coopmat cannot apply
       in-fragment without a known accumulator layout (store to shared and read
       back per block, or use `coopMatPerElementNV` where coopmat2 exists). The
       probe also only records `f4_coopmat: bool`, not the tile shape, and FP4
       hardware tiles likely have K = 32 or 64 (wider than one NVFP4 scale
       block), so the capability needs to carry the shape before a kernel can be
       gated on it.

### B-CROSS-TIER-DEFAULTS — cross-tier Vulkan tuning wins to test on Intel Xe1 and MX550 (2026-12-05)

**Kind:** cross-machine tuning handoff (`office-infr`: Intel Xe1 ANV + NVIDIA
MX550) under the new `AGENTS.md` rule ("Promote cross-tier tuning wins to
defaults") and `infr tune audit`.

Tuning parameters proven on the RX 7900 XTX (`Vulkan0`) and/or Ryzen 9 9950X3D
Raphael iGPU (`Vulkan1`) that need A/B verification on **Intel Xe1 (ANV)** and
**NVIDIA MX550** so cross-tier wins can have their defaults flipped in
`crates/infr-vulkan/src/tuning/families.rs` and redundant per-device rows
removed from `crates/infr-vulkan/src/tuning/table.toml`:

- **Promoted to defaults (done 2026-12-05):**
  - `mmv_mw.decode_int8@q8_0 = true` (won across all 4 hardware classes: RX 7900
    XTX +10.0%, Raphael iGPU +161.5%, Intel Xe1 +12.3% to +14.4%, NVIDIA MX550
    +121.2% to +127.1%; redundant Xe1/MX550 rows removed), plus `q5_k` (+19.0%),
    `q4_1` (+47.3%), and `q3_k` (+14.9%) on RX 7900 XTX.
  - `mmv_mrow.q4k_packed_meta = true` (bit-identical:
    `packed_metadata_matches_scalar_exact` passes on RX 7900 XTX, Raphael iGPU,
    and NVIDIA MX550; on Intel Xe1 `got == want` is 100% bit-identical between
    packed and scalar; wins on Raphael iGPU (+5.7% to +20.7% AMD Windows, +14.4%
    to +24.8% RADV) and 3-round ABBAAB wins on Intel Xe1 (`Qwen3-0.6B` `pp2`
    90.04 → 93.99 t/s +4.39%, `pp4` 156.57 → 168.10 +7.36%, `pp8` 193.55 →
    200.65 +3.67%, `pp4@4k` 45.47 → 46.27 +1.76%, `Qwen3-1.7B` `pp4` 66.71 →
    71.13 +6.63%, `0.6B` `tg128` `kq_warp=false` 35.14 → 35.36 +0.63%) and
    NVIDIA MX550 (`Qwen3-0.6B` `pp2` 298.87 → 314.75 +5.31%, `pp8` 736.55 →
    774.74 +5.18%, flat on `pp4` 521.93 → 521.62 -0.06%, `pp4@4k` 240.50 →
    240.61 +0.05%, `tg128` `kq_warp=false` 106.66 → 106.57 -0.08%), and flat on
    RX 7900 XTX; redundant rows
    `amd-proprietary-rdna2-integrated-q4k-packed-meta` and
    `radv-rdna2-integrated-q4k-packed-meta` removed from `table.toml`).
  - `attn_nc_fa.gqa_heads = 2` (bit-identical via
    `attention_prefill_nc_fa_gqa_is_bit_identical`, proven across all 3
    non-coopmat hardware classes tested: Intel Xe1 ANV, AMD Raphael iGPU AMD
    Windows, and NVIDIA MX550; `attn_nc_fa` is non-coopmat-only; redundant
    `"attn_nc_fa.gqa_heads" = 2` removed from
    `intel-xe-lp-anv-integrated-attn-depth-short`,
    `amd-proprietary-rdna2-integrated-attn-depth-short`, and
    `nvidia-mx550-attn-depth-short` in `table.toml`).
  - `mmv_mrow.wide_out_f_max = 65536` and `mmv_mrow.m16_wide_out_f_max = 65536`
    (promoted from `8192` after proving wins across RX 7900 XTX (`pp8` +19.5%,
    `pp16` +20.0%), Raphael iGPU (`pp8` +195.3% / +244.8%, `pp16` +59.5%), Intel
    Xe1 ANV (+21.7% to +101.1%), and MX550 (`pp8` +53.4% to +80.1%); redundant
    `intel-xe-lp-anv-integrated-mrow-wide-out-f` removed from `table.toml`, and
    `nvidia-mx550-mrow-wide-out-f` updated to explicitly opt out
    `mmv_mrow.m16_wide_out_f_max = 8192` for the `gemma-3` `pp16` -16.8% / -7.8%
    regression). Also added `amd-proprietary-rdna2-integrated-mmq-wide`
    (`gemm.mmq_wide = "128x64"`: `Ternary-Bonsai-1.7B Q2_0_g64` `pp512` 154.7 →
    226.0 t/s +46.1%, `Qwen3-1.7B Q4_K_M` `pp512` 211.5 → 211.3 t/s flat).
- **Verified on Intel Xe1 and MX550 (done 2026-12-05):**
  - `mmv_mw.decode_int8@q2_0 = true` (landed as default `true` in `bfa5c8f8`,
    +58% to +150% on RX 7900 XTX): verified on `Ternary-Bonsai-1.7B Q2_0_g64` —
    Intel Xe1 `tg128` 11.52 → 27.05 t/s (+134.7%), `tg64@4k` 9.28 → 17.24 t/s
    (+85.9%); NVIDIA MX550 `tg128` 7.81 → 103.66 t/s (+1227.9%);
    `mmv_mrow_q2_0_matches_host_reference` passes on both (worst rel err
    `4.79e-7` Xe1 / `4.07e-7` MX550).
  - `split_k.scale_by_cu = true` (code-verified N/A on non-coopmat / low-CU
    GPUs): `split_k_plan` is only called in coopmat `native_warp_gemm` (and
    coopmat `diffusion_gemma_sc_soft_embed`), and
    `max(split_k.fixed_grid=128, split_k.fill_per_cu=4 * cu)` is a no-op for
    `cu <= 32`, so it is N/A on Intel Xe1 (`cu=0`, non-coopmat), NVIDIA MX550
    (`cu=16`, non-coopmat), and Raphael iGPU (`cu=2`, `4*2=8 < 128`).
  - **Intel Xe1 `packed_metadata_matches_scalar_exact` finding
    (`mmv_q4k_meta.rs` line 271):** `q4k_packed_meta` `true` vs `false` is 100%
    bit-identical on both Intel Xe1 and NVIDIA MX550, while on Intel ANV `OUTS4`
    `m4` (`MR=4`, SIMD16 `subgroupClusteredAdd(acc, 16)`) vs `m8` (`MR=8`,
    spills to SIMD8 `subgroupAdd` + shared-mem add) differs by 1 ULP in
    reduction tree order (and likely contributes to the `pp8` perf dip on Intel
    Xe1).
- **Remaining per-device / pending A/Bs on RX 7900 XTX:**
  - `attn_mrows.min_rows = 4`, `attn_mrows.min_kv = 2048`,
    `attn_flash.min_kv_deep = 1024`: proven +35% to +243% on Intel Xe1
    (`intel-xe-lp-anv-integrated-attn-depth-short`) and +48.4% (`pp4@d4096`
    31.80 → 47.20 t/s) on Raphael iGPU AMD Windows
    (`amd-proprietary-rdna2-integrated-attn-depth-short`). MX550 keeps
    `nvidia-mx550-attn-depth-short` (`min_rows = 2`, `min_kv = 1024`, keeping
    `min_kv_deep = 8192`).
  - `mmv_mrow.min_elems = 0`, `mmv_mrow.min_m = 2`: added for Raphael iGPU AMD
    Windows (`amd-proprietary-rdna2-integrated-mrow-int8-small`: `pp2@d0` 11.59
    → 73.14 t/s +531%, `pp4@d0` 35.70 → 103.21 t/s +189%, `pp8@d0` 23.86 → 42.77
    t/s +79%) alongside Intel Xe1 and MX550; pending RX 7900 XTX.
  - `mmv_mw.min_elems = 0` (proven on Intel Xe1 and MX550; pending RX 7900 XTX &
    Raphael iGPU).
- **Coopmat-only (`f16cm`, N/A on Intel Xe1 & MX550):** `attn_flash.row_own`,
  `attn_flash.sg_rows`, `attn_flash.gqa_fold` (proven bit-identical wins across
  RDNA3 RADV/AMD Windows and RDNA4 RADV).

### B-LLC-SWEEP-LEFT — what `device.llc_bytes` (plan 26 S1) leaves (2026-12-02)

**Kind:** measurements owed by other machines, and coverage gaps of S1
(`crates/infr-vulkan/src/llc.rs`; results in
`plan/26-cache-aware-gpu-sizing.md`, "S1, as built").

- **Sweep runs owed, with the rows bypassed.** Run `llc::tests::llc_sweep`
  (`INFR_DEV=VulkanN cargo test -p infr-vulkan --release --lib llc::tests::llc_sweep -- --ignored --nocapture`),
  which bypasses every row giving the figure and turns the store off, so it
  always measures:
  - RX 9060 XT under RADV (the Linux 9060 XT box) and under the AMD Windows
    driver (the Windows 9060 XT box): the knee against the published 32 MiB. Its
    rows are the published figure only.
  - **RX 7900 XTX under RADV was swept on 2026-12-02** with the rows bypassed:
    knee at 100.26 MiB, 3399 GB/s in cache against 846 GB/s from memory, 57
    sizes from 0.06 to 1024 MiB in 0.07 s. Its row is the published 96 MiB, and
    the AMD Windows driver's sweep read 98.7 to 100.5 MiB, so the three agree
    within the step the sweep takes.
  - **The Raphael iGPU under RADV was measured on 2026-12-02.** Moved to
    `perf/devices/raphael-radv.md` — the sweep `infr tune show` runs when no
    row, setting or kept figure gives one (it kept the result in
    `vk-llc-00001002-000013c0-23bbfa96a79da0b7.bin`). The knee rule takes the
    shallow step of its two-step curve.
  - Intel Xe1 under ANV and the NVIDIA MX550 (office): no rows, so they take the
    sweep. What it finds there is unchecked, and so is whether either shows a
    drop the knee rule (1.5 times the memory rate) sees, and whether the Xe1's
    figure is its own L3 or the CPU's last-level cache it shares.
- **The Raphael iGPU's curve has two steps.** Moved to
  `perf/devices/raphael-radv.md`. The knee rule takes the first drop, since the
  middle level is under 1.5 times memory. Which of the two S2's grouped decode
  should compare against is for S2's A/B to settle; a row or setting overrides
  the sweep either way.
- **Few runs per device.** The run-to-run spread is from five XTX runs (98.67 to
  100.50 MiB) and six Raphael runs, no more (the Raphael figures are in
  `perf/devices/raphael-radv.md`). The XTX knee sits between two steps of the
  sweep (90.5 and 107.6 MiB), so a step finer than four to a doubling would
  place it closer.
- **No forcing switch.** Measuring again means deleting the kept file
  (`vk-llc-<vendor>-<device>-<name-hash>.bin` in the infr cache directory);
  there is no `INFR_TUNE`-style switch to force a sweep. A new driver version
  measures again on its own.
- **With the store off, every reading process sweeps.** With
  `kernels.vulkan.pipeline_cache_disk = false` nothing is kept, so each process
  that reads the figure sweeps (about 1 s on the Raphael iGPU, 0.1 s on the XTX
  with its row bypassed). Since S2 the first decode forward reads it (settled
  before recording), so a run with the store off pays this at its first decode;
  before S2 only `infr tune show` read it. Reading the kept figure while writing
  nothing was considered and not done, to keep the switch's meaning (no cache
  file touched) whole.
- **Sweeps that keep nothing.** A sweep refused for memory that is not
  device-local, one the free memory cut short of its fixed limits, and one that
  found no knee each give a figure for that process only (`Sweep::to_keep`), so
  every later process that reads the figure sweeps again. Not seen on either
  device here; a device that never shows a knee (possibly the Intel or NVIDIA
  ones above) would pay the sweep in every such process.
- **`infr tune check` and `infr multi` repeat the file-level warning.** The
  listing warns once for the whole listing, but `infr tune check` opens a
  backend (which warns) and then lists devices (which warns again), so a
  conflicting tuning-file row prints twice; `infr multi` prints it once plus
  once per hosted model. Both counts are below what they were before the listing
  change (2 and 2N). Process-wide once needs `check_file` lifted to the listing
  command and dropped from `enumerate_devices`; not done, as the listing itself
  is now exactly once.
- **The warning-count fix has no test.** Nothing in the suite observes it: the
  workspace has no tracing capture (`tracing_subscriber` is only installed in
  the CLI), so a later change could reintroduce a per-device warning with every
  test still green. Stated as unverified rather than covered.
- **Quiet-point constraint (still applies to any new `VulkanBackend::llc`
  caller).** `VulkanBackend::llc` may sweep, and the sweep submits its own
  command buffers without waiting for a forward's pipelined segments, so it
  would time them too; while it runs (up to about 1 s on the Raphael iGPU) its
  `OnceLock` blocks every other reader. S2 already landed via
  `adapter::settle_llc_for_decode`, which settles the figure before recording;
  any new caller reading `VulkanBackend::llc` must likewise read it after open
  or before or between forwards, never with segments in flight, and settle it
  before recording.
- **`infr devices` resolves from partial facts.** It reads the facts a row can
  match on from the physical device without opening it (`listing_facts`), but
  the subgroup range as the properties report it, where an open takes it only
  with the subgroup-size-control feature enabled; it leaves `matrix_units` false
  and `wave64` at the forced setting, which no row can match on. No built-in row
  that sets the figure matches on the subgroup range
  (`llc::tests::rows_giving_the_figure_match_only_on_listed_facts`), so the
  listed figure is exact for them; a user tuning file's row that does could list
  another figure than an open settles.
- **A shared card.** The sweep measures the whole cache with nothing else
  running; the share a model can count on with other models or processes on the
  card is the design's concern (plan 26, "A shared card"), not S1's.

### B-LLC-DECODE-GQA-CELLS — the cache-aware decode ladder's cells owed (2026-12-02)

**Kind:** measurements owed by other machines and a slow local cell; plan 26 S2
(`plan/26-cache-aware-gpu-sizing.md`, "S2, as built";
`docs/perf/vulkan-decode.md`, "Cache-aware decode grouping").

`attn_split.decode_gqa_heads` now defaults to `2` across all devices (promoted
from `auto` on 2026-12-05 after proving a bit-identical cross-tier win, with the
four fixed-2 rows removed from `table.toml`); `auto` selects the built-in ladder
`1@0;2@1;4@4` over a layer's K and V bytes against `device.llc_bytes`, with the
G=4 step at four caches (`DECODE_GQA_G4_AT_LLC`). Because the default is now
`2`, testing `auto` on any device requires
`INFR_TUNE=attn_split.decode_gqa_heads=auto`. The RX 7900 XTX and the Raphael
iGPU at depth 0 are measured; these are not:

- **RX 9060 XT under RADV (32 MiB).** Its earlier fixed-value cells were +25.5%
  at G=2 and +28.8% at G=4 at d32768, so its best top step may not be the
  built-in 4 caches. Run `auto` against 1, 2 and 4 at d0, d8192 and d32768 on
  Qwen3-8B and Qwen3-1.7B (Qwen3-1.7B's 2:1 head ratio clamps G=4 to 2). If a
  different threshold wins, a device row
  (`params = { "attn_split.decode_gqa_heads" = "1@0;2@…;4@…" }`) is how to set
  it, with the evidence in its source.
- **Intel Xe1 under ANV and the NVIDIA MX550.** Their former fixed-2 rows were
  removed when `2` became the default; run `auto` against 1 and 2 via
  `INFR_TUNE=attn_split.decode_gqa_heads=auto`, at d0 and the deepest context
  the card holds, on both a 4:1 and a 2:1 model.
- **Raphael iGPU at d32768.** Not measured: one `-r 1` `auto` run did not finish
  inside 30 minutes on the Windows box. The depth-0 cells are level between 1
  and 2 (19.5 t/s for Qwen3-1.7B, 3.2–3.4 for Qwen3-8B across the run's spread),
  so the staircase's first step is right there; the deep cells are still
  unknown. A smaller model or a shorter `-n` would make it finish.
- **Ignored probe/bench tests record a decode attention without settling the
  figure.** `attn_decode_parity.rs` (both recorders), `attn_ktile_probe.rs`,
  `gemm_bench.rs` and `kv_q8_roundtrip.rs` call `attn_kv_split*` /
  `attn_live_prologue` without `let _ = be.llc();` first. Because `82100dd7`
  made `"2"` (`Schedule::Fixed(2)`) the default, `attn_ktile_probe.rs` and
  `kv_q8_roundtrip.rs` do not trigger a sweep under default settings on `main` —
  they only sweep inside an open recording when invoked with a ladder-valued
  setting (e.g. `INFR_TUNE=attn_split.decode_gqa_heads=auto`) and no kept figure
  or row — whereas `attn_decode_parity.rs` and `gemm_bench.rs` pin fixed integer
  values so they bypass `be.llc()` regardless. All four omit settling before
  recording, so any ladder-valued `decode_gqa_heads` settles (and, with no kept
  figure or row, sweeps) inside the open recording, charging the sweep to it and
  skewing a timing probe. The production path settles in
  `execute`/`execute_chain` (`adapter::settle_llc_for_decode`); the fix is to
  settle before recording, as `attn_split_host`, `kv_addr_parity` and
  `attn_dsplit_probe.rs` already do.
- **`execute_chain`'s ladder-band decline is untested.** The ignored GPU test
  `a_grouped_decode_tape_records_one_decision_per_op_and_re_records_across_a_band`
  covers the per-token `execute` re-record; the chain branch (`execute_chain`'s
  `stale_gqa` → `Ok(None)`) has no test, and the new test ran on the RX 7900 XTX
  only, not the Raphael.
- **The ladder as a shared mechanism.** `attn_nc_fa.gqa_heads` is the named next
  adopter (prefill; the prefix length and layer dims are known before recording,
  and a prefill forward has no replay tape to re-record). Wiring it is the proof
  that the mechanism is generic, and then the decode chunk and the GEMM split-K
  picks can follow (plan 10 §3.7).

### B-LLC-S3-S5-LEFT — plan 26 S3 needs a profile; S5 is measurable with the rows off (2026-12-02)

**Kind:** plan 26 slices using `device.llc_bytes`; not started. S3 needs a depth
profile this box has not produced; S5's default is measurable here (below).

- **S3, the decode attention chunk sized from `llc_bytes`.** Its premise is that
  the chunk matters at depth, but the one depth finding we have says it does
  not: on the Intel Xe1 both builds run one chunk plan and the replay gap is
  elsewhere (`B-DECODE-ATTN-REPLAY-DEPTH`). No device here has shown a depth
  profile where the decode chunk is the lever, so there is nothing to size
  against and no way to measure a win on the XTX or Raphael. Revisit if a depth
  profile (an ignored probe or `INFR_PROF_OPS`) shows the chunk moving the rate
  at depth on a device we have, or if the Xe1 finding is fixed and re-probed.
- **S5, GEMM split-K and tile defaults for an unknown card from `llc_bytes`.**
  Tested 2026-12-02 with `INFR_TUNE_NO_ROWS=1` (rows off → the generic defaults
  an untuned card gets), Qwen3-0.6B Q4_K_M pp512, under `agent-lock perf`, on
  the XTX (`llc` 102,112,680 B = 97.4 MiB) and the Raphael (`llc` 410,528 B =
  0.4 MiB). **The llc-derived premise is not supported — the same values win at
  both cache sizes:**
  - `split_k.scale_by_cu`: the generic `false` beats `true` on the XTX (the
    figures are in `perf/devices/rx7900xtx-radv.md`); the Raphael is flat (559.3
    vs 559.3). No cache size wants it on, so an llc rule that turned it on would
    lose on the big card.
  - `split_k.fixed_grid` (Qwen3-0.6B pp512, interleaved in one window): the XTX
    figures are in `perf/devices/rx7900xtx-radv.md`; Raphael 128 = 558.5, 256 =
    559.3, 512 = 559.4. So 256 and 512 are best-or-tied on the Raphael, and 256
    against 512 is flat there; 64 (an earlier run) was 11,780, far worse. So at
    this measurement a generic default of 256 (or 512) would beat 128 on both
    cards — but it is a revisit (below), not a change now, and it is not an
    llc-derived rule.
  - No separate GEMM tile parameter exists (the tile is chosen by the kernel and
    the shape), so the "tile defaults" half has nothing tunable to derive from
    `llc`.

  One model, pp512, no accuracy check yet. **Revisit later (owner,
  2026-12-02):** the 128/256/512 choice may get better or worse as other
  optimizations land, so do not move the default now — re-measure it once the
  current kernel work is in, then decide. Any move needs the tolerance gate:
  split-K reorders the reduction, so the output bits move.

### B-HUB-POOL-FLAKE — the spare-connection takeover test fails intermittently on Windows (2026-12-02)

**Kind:** intermittent on Windows, in CI and locally.

**Reproduced locally (2026-12-06):** failed once on the Windows box (Ryzen 9
9950X3D) after 48.7 s in a full `cargo nextest run --workspace --locked` on
`6b8ecfbb` plus uncommitted infr-vulkan changes (nothing in `infr-hub`), with
other builds and a CPU measurement on the machine; the same suite passed
2116/2116 on the immediate rerun. So it is load-sensitive, not CI-specific.

`infr_hub::pull::tests::files_starting_together_share_the_spare_connections`
(`crates/infr-hub/src/pull.rs`) has panicked twice on `windows-2025` CI on
docs-only commits (nothing in `infr-hub` changed in either commit):

- **2026-11-30 (`5ac0d13f`):** failed after 24.5 s on the `one_left` assert at
  `crates/infr-hub/src/pull.rs:2340` ("the last file never took every
  connection"); passed on rerun.
- **2026-12-02 (`1f6bfec0`, CI run 46895801780):** failed after 25.1 s on the
  `two_left` assert directly inside
  `files_starting_together_share_the_spare_connections` at
  `crates/infr-hub/src/pull.rs:2336:9` ("the two survivors never took the
  finished file's connections"); the same test passed on the four earlier
  Windows runs of the day (`a38dcb82`, `78dd7608`, `bb051f48`, `d4653849`).

The test waits for each file to link and then for the survivors to be regranted
connections within `testhttp::GATE_DEADLINE`, so both failures look like either
a slow-runner timing bound or a race in the connection-reuse bookkeeping rather
than a deterministic break.

To chase: run the test in a loop on a Windows box
(`cargo nextest run -p infr-hub files_starting_together --run-ignored all -E 'test(files_starting_together)' --no-capture`),
check whether `regrant` timed out on `testhttp::GATE_DEADLINE` or saw the wrong
count, and instrument what the finished file's pool holds when the survivors ask
for a connection.

### B-PERF-DEEP-CELLS — every sweep carries the 16k and 32k context cells (2026-12-02)

**Kind:** measurement owed; the perf columns now require it.

The perf sweep records the shallow cells (`pp512`, `tg128`) and the 4096 depth
(`tg64@d4096`, `pp4@d4096`). The project competes on coding-agent workloads —
long context, replies at depth — so a sweep also carries **16384 and 32768**,
both decode and short-turn prefill (AGENTS.md, "Performance claims", "Record
both ends of the context range").

- **All four models taken (2026-12-03)**, with their 16k and 32k cells in
  `docs/perf/devices/rx7900xtx-radv.md`; the three dense ones exposed
  `B-SHORT-TURN-DEPTH`, and the 30B MoE turned out behind at every depth and
  shape (0.49–0.85×). **One gap in the 30B's row:** its placement was not
  captured — the log was filtered to the comparison rows — so whether it paged
  at 32k is unrecorded. Re-run it keeping `experts paged N/M`, as the rule asks.
  `infr compare` on one model runs the coding-agent scenarios (context loads and
  replies at 8k / 16k / 32k); `infr bench -d 16384` / `-d 32768` fills a single
  cell. The XTX is the device with the oracle built
  (`ref/llama.cpp/build-vulkan/bin/llama-bench`), so this is the box to take
  them on.
- **Watch the auto-Q8 cache at 32k.** At that depth a context may not fit in
  f16, so `kv_auto_q8` turns the cache quantized and the row is then measuring a
  different cache from the 4k one — record the KV dtype with the cell (the bench
  line prints it) rather than letting two depths look comparable when they are
  not.
- **The 30B MoE's 32k cell will page** on a 24 GiB card at 17 GiB of weights:
  record `experts paged N/M` from the bench line alongside the number, and do
  not compare a paged deep cell with a resident shallow one.

### B-SHORT-TURN-DEPTH — a 2–4-row turn at 32k depth is still 0.47–0.62× of llama.cpp (2026-12-03)

**Kind:** the policy fixes and flash-tier kernel upgrades are in; the rows below
the flash tier's floor and the remaining MoE gap are open.

The 2026-12-02/03 deep sweep found a 4/8/16-row suffix prefill at 32k running at
0.27–0.58× of llama.cpp on every dense model, with 92% of the device time in
`attn_partial_bda`. Changes since, recorded with their raw t/s in
`docs/perf/devices/rx7900xtx-radv.md` and
`docs/perf/devices/rx7900xtx-amdwin.md`:

- the split-K chunk ceiling is the kernel's stage bound instead of 512 keys;
- 8–23 rows take the coopmat flash prefill (Vulkan KV rows now align to the
  attention tile, and `attn_flash.min_rows` is 8 with a `rows × KV heads ≥ 64`
  term), which took pp16@32k from 288 to 594 t/s on Qwen3-1.7B;
- `14430f2a` admitted `attn_partial_mrows` at 8 rows for `rows * nkv < 64`
  (lifting Qwen3-30B-A3B `pp8@d32000` on RADV from `0.49×` to `0.60×`, 113.8 →
  140.0/138.9 t/s);
- `attn_flash_own`, `attn_flash_sg`, and `attn_flash.gqa_fold` have since landed
  for flash-admitted shapes (`B-PLAN27-S5-GQA-FOLD`, `B-FLASH-SG-ROWS`).

**What is left, and it is not a policy lever any more:**

- **2- and 4-row suffixes at depth** — 1.7B 1.33× / 0.91×, 8B 0.78× / 0.62× at
  32k. They are below the flash floor because flash loses there (2 rows 85.3
  against 253.4 t/s; 4 rows 167.4 against 301.5), so the split-K partial is
  right and its per-chunk cost is the remaining gap: 1.5 ms for a 32k span
  against llama.cpp's 0.42 ms a layer. That is a kernel slice —
  `attn_partial.comp`'s score and P·V loops without cooperative matrices, and
  K/V re-read per chunk on a span far past the 96 MiB LLC.
- **The rows-batched tier is already the right one** at 16 rows (289.4 t/s
  shipped against 241.8 per-row and 228.0 with a 512-key chunk), so nothing is
  gained by moving 16–31 rows off it.
- **Qwen3-8B Q6_K's context load** is now 0.93–0.94× and its 2/4-row suffixes
  0.78× / 0.62×.
- **The MoE (Qwen3-30B-A3B) across remaining depths and shapes** — `14430f2a`
  lifted `pp8@d32000` on RADV from `0.49×` to `0.60×` (113.8 → 140.0/138.9 t/s)
  via 8-row `attn_partial_mrows` admission for `rows * nkv < 64`, while the rest
  of the MoE gap (0.60–0.85×, `B184`'s gap under RADV where the experts' int8
  prefill tier stays off) remains open. Its first run's placement was not
  captured, so whether it paged at 32k is unrecorded.

### B-TOLERANCE-SHORT-SUFFIX-DEPTH — no tolerance row exercises an 8–23-row prefill at depth (2026-12-03)

**Kind:** coverage gap, not a defect; opened while landing the flash-tier row
floor.

`infr tune check` and the deep gate both feed prompts whose prefill is one wide
batch, so the shape the flash-tier change moves (8–23 query rows over a cache
already thousands of tokens deep) — and `14430f2a`'s 8-row `attn_partial_mrows`
admission below the flash floor — are scored by neither. `infr tune check` on
Qwen3-0.6B and -1.7B is byte-identical with `attn_flash.min_rows` at 8 and at 24
— evidence the change does not move what the rows cover, and equally evidence
that they do not cover it. Qwen3-8B Q6_K has no row at all (`infr tune check`
refuses it), so its depth cells rest on the deep gate only, which is where the
pre-existing deep decode divergence below shows up.

**To close:** a tolerance row measured on a suffix prefill at depth (or a
`tune check` case with one), then the row's own planted-bug run. Until then a
change to this tier is held only by its perf numbers and a unit test of the
predicate.

### B-DEEP-DECODE-DIVERGES — the deep gate's decode phase diverges on every RADV model here (2026-12-03)

**Kind:** correctness defect, pre-existing at `7a706517`; not caused by the
flash-tier work (identical KL with and without it, and identical at `HEAD~`).

`gpu_deep_tolerance_{gemma3,qwen35,qwen3}` each pass their prompt phase (worst
KL 7.8e-5 to 1.9e-4 at 16k) and then fail the decode phase from position ~16450
on this box (`INFR_DEV=Vulkan0`, RADV 26.3.1):

| model  | worst decode KL | at pos | mean KL | bound  |
| ------ | --------------: | -----: | ------: | ------ |
| qwen3  |        **30.2** |  16464 |    16.3 | 4.1e-5 |
| gemma3 |        **11.0** |  16465 |    2.01 | 1.7e-6 |

The first failing position is always just past the 16k prompt, and the failing
row's own top-1 agrees on 1 of 28 tokens, so this is not the last-bit noise the
phase rows allow. Not yet narrowed: whether it is the decode attention's split-K
window, the KV ring/position mapping at a 16k+ depth, or the reference side
drifting. The opt-in deep gate is outside CI's filter, which is why it can sit
red.

### B-PLAN27-S5-GQA-FOLD — GQA-folded flash tile landed on `main` (2026-12-04)

**Kind:** landed on `main` (enabled on discrete AMD RDNA3 Windows via
`amd-proprietary-rdna3-flash-gqa-fold`); Linux RADV A/B and follow-up queue
still open.

**What was done & verified (landed on `main`):**

- Ported `origin/wip/plan27-s5-gqa-fold` (`a89f1df7`) onto `main`'s
  `attn_flash_softmax.glsl` (`precise float fs_s`), removed all empty
  `#ifdef`/`#else` arms, wired `bm16` selection in `flash_bm`, raised split-K up
  to 32 splits via `AttnSplit::fold_count` (`FLASH_FOLD_MAX_SPLITS = 32`,
  `FLASH_FOLD_MIN_KV_PER_SPLIT = 256`), and routed folded small-m calls to
  `attn_flash_own_fold` while keeping unfolded prefill on `attn_flash_sg`.
- Kept `flash_geom` strictly gated on `flash_row_gate` (`rows * nkv >= 64`) so
  `rows * nkv < 64` stays on `attn_partial` (avoiding -23% on `8B pp2@32k` and
  -15% on `30B pp8@16k`).
- Added built-in device row `amd-proprietary-rdna3-flash-gqa-fold` enabling
  `attn_flash.gqa_fold = true` on discrete AMD RDNA3 Windows, regenerated all 12
  tuning snapshots, updated `docs/config.md`, `infr.example.toml`,
  `docs/perf/vulkan-long-context.md`, `CHANGELOG.md`, and temporarily recorded
  post-sweep point measurements (`attn_flash_sg`, Step 5 unclamped 32k
  `Qwen3-30B-A3B` paging, and `gqa_fold`) in
  `docs/perf/devices/rx7900xtx-amdwin.md`.
- A/B'd `mmv_mw.moe_float` (`true` vs `false`) on `Qwen3-30B-A3B Q4_K_M`
  (3-round ABBAAB on RX 7900 XTX `Vulkan0`, AMD Windows `2.0.353`): `tg128@d0`
  `163.4` → `171.8 t/s` (`+5.1%`), `tg64@d16384` `105.5` → `109.9 t/s`
  (`+4.2%`), `pp512@d0` `3217.2` → `3213.8 t/s` (`-0.1%`, flat). Kept
  `mmv_mw.moe_float = true` by default under the accuracy-first rule:
  `docs/gpu-tolerance.md` shows float MoE dense projections cut forced mean KL
  in half on `Qwen3-30B-A3B` (`1.5e-4` → `7.8e-5`) and worst unforced KL in half
  on `ERNIE-4.5-21B-A3B` (`1.8e-2` → `8.7e-3`).
- A/B'd `attn_split.decode_gqa_heads` (`2` vs `auto`) across `0.6B`/`1.7B`/`8B`
  at `16k`/`32k` on RX 7900 XTX AMD Windows (3-round ABBAAB): fixed `2`
  (`amd-proprietary-rdna3-decode-gqa2`) won or tied every cell (`0.6B@16k`
  `272.0` vs `268.0 t/s`, `1.7B@16k` `223.3` vs `221.6 t/s`, `1.7B@32k` `152.7`
  vs `151.7 t/s`, `8B@16k` `85.7` vs `85.5 t/s`, `0.6B@32k` & `8B@32k` tied), so
  `amd-proprietary-rdna3-decode-gqa2` stayed at the time (subsequently removed
  in `82100dd7` when `attn_split.decode_gqa_heads = 2` became the global
  default).
- Landed `317f208c` (`Ps` reuse in `attn_flash_own` and CU-aligned
  `fold_count`), the Bonsai `Q2_0` kernel suite (`bfa5c8f8`, `8d5a72e7`,
  `59698205`, `706a435c`, plus sweeps in `ca05bd61`/`d50dfd29`/`c9cf29f3`), and
  Raphael `mmv_mrow` short-turn tuning (`dcf4d07a`).
- **Verification passed:**
  - Independent read-only review: zero blockers, zero nits.
  - 10/10 ignored GPU flash tests (including
    `attention_prefill_flash_gqa_fold_matches_cpu` with multi-tile partial-last-
    tile cases) passed on `Vulkan0` (RX 7900 XTX, AMD Windows `2.0.353`) under
    `VK_LAYER_KHRONOS_validation` with 0 VUIDs.
  - `infr tune check --dev Vulkan0` with `attn_flash.gqa_fold=true` passed on
    `Qwen3-0.6B-Q4_K_M` and `Qwen3-1.7B-Q4_K_M` (0 top-1 misses, 0 greedy token
    misses).
  - 3-round ABBAAB A/B on `Vulkan0`: +38% to +262% across all 10 flash-admitted
    short-turn cells at 16k/32k (`0.6B` / `1.7B` `pp8`/`pp16` @ `16k`/`32k`,
    `8B` `pp8`/`pp16` @ `32k`, `30B-A3B` `pp16@16k`) with `8B pp32000` flat
    (`910.9` → `912.0 t/s`, +0.1%).
  - Full workspace CI gate green: `cargo fmt --all -- --check`,
    `cargo clippy --workspace --all-targets --locked -- -D warnings`,
    `cargo nextest run --workspace --locked` (2,080 passed, 0 failed), and
    `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`.

**What is pending:**

1. A/B `attn_flash.gqa_fold` (and `attn_flash.sg_rows`, see `B-FLASH-SG-ROWS`)
   on Linux Mesa RADV.
2. Consider a GQA-grouped non-coopmat split-K kernel for `rows * nkv < 64` (e.g.
   `8B pp2@32k`; also tracked in `B-XE1-MX550-BEAT-LLAMA` Slice 16).

**Read next:** `docs/plan/27-attention-at-depth.md` S4/S5, and
`docs/perf/devices/rx7900xtx-amdwin.md`.

### B-TUNABLE-KERNEL-SHAPES — expose remaining hardcoded GPU kernel shapes and dispatch thresholds to the tuning table (2026-12-05)

**Session handoff (2026-12-06, Windows → Linux):**

1. Run a fresh **RX 7900 XTX** sweep (3 stacked XTX perf changes since
   `e22018c0`: `9c47268e` `wide_out_f_max=65536`, `317f208c` `attn_flash_own`
   `Ps` reuse + CU-aligned `fold_count`, `8bf7adb8` `IQ4_XS`/`IQ4_NL` LDS LUT)
   and record results (plain signed `%` + raw `t/s`).
2. Continue `/goal`: close all remaining dense + MoE (`Qwen3-30B-A3B`) gaps on
   RX 7900 XTX and Raphael iGPU **biggest-gap-first** (e.g. Raphael
   `Qwen3-30B-A3B` `-41%` to `-23%`, Raphael `Bonsai-1.7B Q2_0`
   `pp2@8k`/`pp8@8k`/`tg` + test `706a435c` 1-warp `Q2_0` GEMV, XTX
   `Qwen3-30B-A3B` cold `pp4`/`pp8` `-28%`/`-31%`, XTX `Qwen3-8B` cold
   `pp2`/`pp8`), running a full sweep and updating `docs/perf/` after every 3
   perf changes.

**Kind:** tuning-table coverage audit across `crates/infr-vulkan/` (`build.rs`,
`src/adapter.rs`, `src/recorder.rs`, `src/lib.rs`, `src/caps.rs`, `shaders/`),
cross-checked against `src/tuning/families.rs` (99 `Param` entries / 111
qualified keys as of `7e755dd1`). Per `AGENTS.md`, kernel shapes, tile
geometries, split-K/chunking policies, and dispatch thresholds should be tunable
per hardware rather than hardcoded to one device class.

**Medium priority:**

- **`attn_decode.{dsw, wg}` are `fixed`, not settable** (2026-12-06): every
  `attn_decode.comp` build reduces a key's dot over the whole 32-lane subgroup
  with a plain `subgroupAdd` in a 64-thread workgroup, and that is what keeps it
  bit-identical to `attn_partial`. The `attn_partial_dsplit` probe that covered
  `DSW` 1..32 × `DWG` 64/128 is a separate, probe-only kernel. Making them
  settable means porting `-DDSW`/`-DDWG` into `attn_decode.comp` for every build
  (hd 128/256/512, SWA, GQA, dynac), giving up bit identity for `DSW < 32` (a
  clustered reduction, so tolerance rows instead) and choosing the width from
  the workgroup count (the B7 "(b)" lever); the probe found narrow widths win
  only at 512–1024 workgroups and lose at 2048.
- **`gemm.cm8`** — not exposed (2026-12-06): `kernels.vulkan.coopmat_8x8`
  (`INFR_CM_8X8`) feeds `caps::select_coopmat_shape` in the device probe, which
  builds the `Capabilities` the tuning set is resolved from, so a tuning
  parameter cannot reach it without a second resolve. Exposing it means moving
  the shape pick after `tuning::resolve`, or resolving the f16 coopmat shape
  from a tuning fact; the hardcoded arch trust (`caps::select_coopmat_shape`'s
  `trusted` filter) is unchanged either way.
- **`deltanet_seq.ncol` is `fixed` at 2** (2026-12-06; considered for slice 3b
  and declined there: it needs a new kernel, not a shape exposure, so it is its
  own item, not part of slice 3): only the `NCOL = 2` build exists. Making it
  settable means `deltanet_seq` builds at other `NCOL` values (the `DN_SEQ_NCOL`
  doc records 1, 4 and 8 measured slower on Ornith-35B pp512 on the RX 7900
  XTX), a host gate on `head_v % ncol`, and a bit-identity test against the
  `NCOL = 2` build (each column's math is independent of `NCOL`, so they should
  match bit for bit — not yet shown).

**Low priority & doc drift:**

- **`attn_flash_reg.force_br64`** — not exposed (2026-12-06): the register-O
  flash prefill (`Recorder::attention_prefill_flash_reg`, tile picked by
  `flash_reg_br`) has no production caller; only the recorder's GPU tests run
  it. A tuning parameter there would change nothing a user runs. Expose it in
  the same change that routes a production prefill to `attn_flash_reg`.
- **`rmsnorm_add.wide`** — not exposed (2026-12-06): `rmsnorm.comp` builds
  `-DADD` and `-DWIDE` as mutually exclusive variants, so there is no wide
  `rmsnorm_add` build to choose; the plain decode norm's wide build is already
  `rmsnorm.wide` / `rmsnorm.wide_min_dim`. Exposing it means a new `ADD + WIDE`
  build with a parity test against `rmsnorm_add`, and a measurement on the E2B
  per-layer projection tail it serves.

### B-DN-CHUNKED-SPLIT-TOL — `deltanet.prefill_mode = chunked_split` misses the Qwen3.5-0.8B tolerance row on the RX 7900 XTX (2026-12-06)

**Kind:** accuracy defect on a non-default DeltaNet prefill route; no shipped
configuration is affected.

**What was measured:** RX 7900 XTX (`Vulkan0`, AMD Windows),
`INFR_DEV=Vulkan0 INFR_TUNE=deltanet.prefill_mode=chunked_split cargo nextest run --release --locked -p infr-llama --test gpu_tolerance --run-ignored ignored-only -E "test(=gpu_seam_tolerance_qwen35)"`,
reference cache on (the default), two runs with identical figures. The
`gpu-float` and `gpu-float-static` configurations fail prompt 2 (180 tokens)
prefill: KL worst 2.358887e-5 at position 155 (mean 1.824208e-6) against the
1.8e-5 bound. The default `seq`, and the other non-default modes `chunked` and
`serial`, pass on the same device and tree.

**Pre-existing, newly reachable:** the old switch for this route
(`INFR_DN_CHUNK_SCAN`, `kernels.vulkan.dn_chunk_scan`) never reached the
tolerance harness. `infr_testkit::env_device_config` carries only the device,
the GPU masks, the tuning-resolution settings and `INFR_TUNE`, so a gate run
with the old variable set measured `seq`, and the route was never gated. Slice
3b of `B-TUNABLE-KERNEL-SHAPES` made it a tuning parameter, which `INFR_TUNE`
does carry. The route itself (`deltanet_chunked_split`: `deltanet_prep.comp`'s
coopmat D/Dq contractions, the gates pass and the chunked scan) is unchanged by
that slice.

**Next:** find the accumulation the split path does differently from the CPU
reference (the coopmat prep contractions and the chunked scan's triangular solve
are the candidates; the monolithic `chunked` kernel passes), and close it. The
bound is not widened.

### B-FLASH-SG-ROWS — A/B `attn_flash.sg_rows` against `row_own` on RADV RDNA3 (2026-12-04)

**Kind:** tuning follow-up on Linux RADV RDNA3; the kernel and Windows RDNA3 /
Linux RDNA4 rows are landed on `main`.

**Status on `main`:** `attn_flash_sg.comp` (`attn_flash.sg_rows`, ported from
`rdna4-linux/flash-sg-rows` `63e6006b`) and `attn_flash_softmax.glsl` (with
`precise float fs_s` so LLPC does not contract `raw * scale - fs_rmax`
differently between register-held and shared-memory scores) are landed on `main`
and bit-identical to `attn_flash_warp`, `attn_flash_warp_bm32` and
`attn_flash_own` (`attn_flash_sg_matches_warp_bitwise`, all 13 ignored flash
tests passing with 0 validation errors on RX 7900 XTX AMD Windows). Two built-in
rows enable it:

- `radv-rdna4-flash-sg-rows`: AMD RDNA4 under RADV (RX 9060 XT Mesa 25.3.5,
  +44.5% on 1.7B and +46.0% on 8B `pp512@d32768` over `attn_flash_warp_bm32`).
- `amd-proprietary-rdna3-flash-sg-rows`: discrete AMD RDNA3 under AMD Windows
  driver 2.0.353 (RX 7900 XTX, 3-round ABBAAB vs `attn_flash_own_bm32`: +16.5% /
  +18.1% on 1.7B pp512@d16384/d32768, +10.0% / +8.3% on 8B pp512@d16384/d32768,
  +26.7% / +25.3% on 8B pp8/pp16@d32768, +2.8% on 8B pp32000, -4.4% shallow
  trade-off on 1.7B pp512@d0; `docs/perf/vulkan-long-context.md`).

**What is still owed:** A/B `INFR_TUNE=attn_flash.sg_rows=false|true` against
`attn_flash.row_own=true` (`attn_flash_own` 64-row tile) on the RX 7900 XTX
under Mesa RADV (Linux) at d0, d16384 and d32768 (including `pp8`/`pp16` at
depth and `pp32000`), and add `radv-rdna3-flash-sg-rows` if it wins (or record
the loss here and close).

### B-SHADER-NAMING-CLEANUP — normalize legacy Vulkan shader filenames (2026-12-04)

**Kind:** low-priority naming cleanup in `crates/infr-vulkan/shaders/` (and
their `build.rs` / `gemm.rs` / `shader_builtin_lint.rs` / doc references).

The `attention*` → `attn_*`, K-quant underscore (`q4_k`/`q5_k`/`q6_k`), and
flash include (`attn_flash_*.glsl`) renames are done. One legacy filename
pattern still drifts from the current conventions (`AGENTS.md`, "Naming"):

- **Float GEMV/GEMM prefixes:** older float kernels use `linear_*.comp`,
  `matmul_f32.comp`, and `gemm_*.comp` alongside the newer `native_gemv*.comp` /
  `native_mmv*.comp` / `native_gemm*.comp` families.

### B-PERF-MODEL-SET — the perf A/B set must cover gemma and ternary models (owner, 2026-12-02)

**Kind:** coverage gap in the perf testing; not started. The tuning decisions
are shape-driven, so a Qwen3-only set covers one corner. Recorded in
`docs/perf/benchmarking.md`, "The model set".

- **Gemma-3, a second family shape.** `gemma-3-1b-it Q4_K_M` (cached) has a
  different head ratio, head dim and GEMM dims, so it lands in different
  decode-ladder and split-K cells; `gemma-3-4b-it` (pull it) for the
  deep-context cell `docs/igpu.md` used. It also puts perf on the model the
  accuracy harness uses.
- **Bonsai (ternary), which must run fast.** The small ternary models are a real
  performance target, not only a correctness one. `Ternary-Bonsai-1.7B/4B/8B` in
  the `Q2_0_g64` layout (`docs/igpu.md`) — the `TQ1_0`/`TQ2_0` and `Q2_0_g64`
  kernels exist in `native_gemv`/`_id`/`_idm` and their paged builds. The 1.7B
  `Q2_0_g64` is now pulled and benched (B-TERNARY-Q2_0-GAP); pull the 4B/8B too
  and bench them. `bitnet-b1.58` is untested (`docs/synthetic-models.md`).
- **Do not read one model as the answer.** The `fixed_grid` 128/256/512 result
  (B-LLC-S3-S5-LEFT) is one model at pp512; a change is measured on the shape it
  branches on, across the set and every device.

### B-TERNARY-Q2_0-GAP — remaining Bonsai Q2_0 gaps on Raphael iGPU and Intel Xe1 / MX550 (2026-12-02)

**Kind:** performance gap against llama.cpp on the ternary path; major kernels
landed on `main`, targeted iGPU / short-turn follow-ups remain open. `Q2_0` int8
`dp4a` decode (`bfa5c8f8`), `Q2_0` int8 coopmat prefill (`8d5a72e7`), `Q2_0`
wide non-coopmat MMQ (`59698205`), promotion of both `mmv_mrow.wide_out_f_max`
and `mmv_mrow.m16_wide_out_f_max` from `8192` to `65536` (`9c47268e`, removing
`intel-xe-lp-anv-integrated-mrow-wide-out-f` while keeping
`nvidia-mx550-mrow-wide-out-f` solely as an explicit opt-out at
`mmv_mrow.m16_wide_out_f_max = 8192`), and 1-warp `Q2_0` `dp4a` decode GEMV
(`706a435c`, surpassing `llama.cpp` on every Intel Xe1 decode cell and lifting
MX550 `1.7B tg128` 106.7 → 122.4 t/s) have all landed on `main`. The original
2026-12-02 Bonsai-1.7B `Q2_0_g64` (`prism-ml/Ternary-Bonsai-1.7B-gguf`, 462 MiB)
baseline rows against llama.cpp `5676dfbe0`'s `llama-bench -ngl 99 -fa auto` are
in `perf/devices/rx7900xtx-amdwin.md` (RX 7900 XTX) and
`perf/devices/raphael-amdwin.md` (Raphael iGPU).

**2026-12-05 Intel Xe1 (Mesa ANV 26.3.1, `dcf4d07a`) and NVIDIA MX550 (driver
620.73.04, `dcf4d07a`) Bonsai `Q2_0_g64` baseline & `INFR_PROF_OPS=1` findings**
(full tables in `perf/devices/xe1-anv.md` and `perf/devices/mx550.md`, against
`llama-bench` `d8c5a344f`, with `mmv_mw.decode_int8@q2_0 = true` active):

- **Prefill (`pp512`) is the main gap across all non-coopmat models:** Intel Xe1
  trails `-44%` to `-54%` across all four resident models (`1.7B` 227 vs 488
  t/s, `0.46×`, -54%; `4B` 89 vs 182 t/s, `0.49×`, -51%; `8B` 50 vs 109 t/s,
  `0.46×`, -54%; `2.5-27B` 14.43 vs 25.92 t/s, `0.56×`, -44%, `pp128` 14.46 vs
  28.38 t/s, `0.51×`, -49%) because `gemm.mmq_lo = true` dispatches the old
  `64x64 BK=32` `native_gemm_mmq_q2_0` twice per linear plus `add_scaled` (89.3%
  of GPU time). NVIDIA MX550 `1.7B` `pp512` is 907 vs 1,037 t/s (`0.87×`, -13%,
  81.7% in `native_gemm_mmq_q2_0`) because `native_gemm_mmq_wide.comp` has no
  `FMT_Q2_0` build yet.
- **Short-turn `pp8` collapses below `pp4` on both GPUs:** Intel Xe1 `1.7B`
  `pp8` drops to 47 vs 148 t/s (`0.32×`, -68%) below `pp4` (72 vs 113 t/s,
  `0.64×`, -36%); NVIDIA MX550 `1.7B` `pp8` drops to 204 vs 309 t/s (`0.66×`,
  -34%) below `pp4` (320 vs 296 t/s, `1.08×`, +8%), and `pp8@2048` drops to 160
  vs 270 t/s (`0.59×`, -41%).
- **Decode (`tg128`/`tg32`):** `1.7B` trails `-23%` on Intel Xe1 (`tg128` 27 vs
  35 t/s, `0.77×`; `tg64@d4096` 17 vs 20 t/s, `0.85×`, -15%; `4B` narrows to
  `tg128` 14 vs 15 t/s, `0.91×`, -9% and `tg64@d4096` 9 vs 10 t/s, `0.93×`, -7%)
  and `-18%` on NVIDIA MX550 (`tg128` 105 vs 127 t/s, `0.82×`; `tg64@d2048` 83
  vs 94 t/s, `0.88×`, -12%, where `in_f >= 2048` falls back to 5-barrier `o2`
  `native_mmv_mrow_q2_0_m4`), while Intel Xe1 already leads `llama.cpp` on `8B`
  (`tg128` 8 vs 8 t/s, `1.10×`, +10%; `tg64@d4096` 6 vs 6 t/s, `1.04×`, +4%) and
  `2.5-27B` (`tg32` 2.17 vs 1.84 t/s, `1.18×`, +18%).
- **2026-12-05 Slice 11 update (`FMT_Q2_0` in `native_gemm_mmq_wide.comp`):**
  added all 4 `native_gemm_mmq_wide_q2_0_*` (`128x64` / `128x128` × plain /
  `-DACT_LO`) builds, eliminating Intel Xe1's two-pass `native_gemm_mmq_q2_0` +
  `add_scaled` path and accelerating NVIDIA MX550 `Q2_0` prefill (3-round ABBAAB
  `gemm.mmq_wide=off` → `128x64`, full tables in `perf/devices/xe1-anv.md` and
  `perf/devices/mx550.md`): Intel Xe1 closed most of the Bonsai prefill gap
  (`1.7B` `pp512` 226.66 → 407.12 t/s +79.6%, `load@8k` 143.34 → 199.21 t/s
  +39.0%; `4B` `pp512` 89.03 → 162.79 t/s +82.9%; `8B` `pp512` 49.77 → 91.38 t/s
  +83.6%; `2.5-27B` `pp128` 14.43 → 26.79 t/s +85.7%, `pp512` 14.42 → 26.28 t/s
  +82.3%), and NVIDIA MX550 pushed `1.7B` prefill ahead of `llama.cpp` (`pp512`
  911.11 → 1,318.80 t/s +44.7% vs `llama.cpp`'s 1,037; `load@2k` 757.34 →
  1,032.94 t/s +36.4% vs 914).
- **2026-12-05 Slice 12 & follow-ups
  (`mmv_mrow.{wide_out_f_max, m16_wide_out_f_max}`, `9c47268e`, `706a435c`):**
  closed the `pp8` cliff on both Intel Xe1 and NVIDIA MX550 (and `pp16` on Intel
  Xe1) by exposing the `MROW_BAND` (`m=5..=8`) and `MROW16_BAND` (`m=9..=16`)
  wide-output ceilings (with both `mmv_mrow.wide_out_f_max` and
  `mmv_mrow.m16_wide_out_f_max` subsequently promoted from `8192` to default
  `65536` in `9c47268e`, removing `intel-xe-lp-anv-integrated-mrow-wide-out-f`
  while keeping `nvidia-mx550-mrow-wide-out-f` solely as an explicit opt-out at
  `mmv_mrow.m16_wide_out_f_max = 8192`; `Bonsai-1.7B` Intel Xe1 `pp8` 47.33 →
  95.20 t/s +101.1%, `pp16` 92.86 → 169.90 t/s +83.0%, `pp8@8k` 25.37 → 34.79
  t/s +37.1%, `pp16@8k` 49.91 → 66.49 t/s +33.2%; `Bonsai-4B` `pp8` 18.99 →
  37.31 t/s +96.5%, `pp16` 37.26 → 69.99 t/s +87.9%; NVIDIA MX550 `Bonsai-1.7B`
  `pp8` 203.26 → 366.06 t/s +80.1%, ahead of `llama.cpp`'s 309 t/s; `pp8@2k`
  162.85 → 258.76 t/s +58.9%; full tables in `perf/devices/xe1-anv.md` and
  `perf/devices/mx550.md`). `706a435c` (1-warp `Q2_0` `dp4a` decode GEMV) then
  closed the `1.7B` decode `o2` fallback gap on Intel Xe1 (surpassing
  `llama.cpp` on every Intel Xe1 decode cell) and most of NVIDIA MX550
  (`1.7B tg128` 106.7 → 122.4 t/s).
- **What remains open:** Raphael iGPU `Bonsai-1.7B` `pp2@8k`/`pp8@8k`/`tg` (plus
  testing `706a435c` on Raphael; see `B-TUNABLE-KERNEL-SHAPES` handoff item 3),
  and Intel Xe1 short turns / MX550 `B17 tg128` remaining ~2%
  (`B-XE1-MX550-BEAT-LLAMA` Slice 17).

### B-UMA-PROBE-LEFT — what the placement probe decides and leaves (2026-12-01)

**Kind:** decision input for plan 25 (S3, S4, S5) and coverage gaps of its S0
probe (`uma_probe.rs`; results in `perf/vulkan-uma-memory.md`).

- **Decision it supports: add both parameters with every path kept; rows from
  this probe.** Placement (`device_local` / `system`, integrated GPUs) and
  upload mode (`direct` / `staged`, any device-local placement), each `auto` by
  detection plus tuning-table rows, each forceable. Measured under the AMD
  Windows driver and, since 2026-12-02, RADV:
  - Raphael iGPU: `device_local` stays the default. The int8 decode GEMV is 2.0
    to 3.4 times slower from allocated or imported anonymous system memory and
    1.6 to 2.1 times slower from an imported file mapping; no `system` arm
    matches device-local within the spread on any shape. `direct` into the 256
    MiB window fills 2.4 times faster than `staged` but fits only small buffers;
    a production `direct` checks the heap's size and budget before allocating
    (allocating past a heap is out of spec) and falls back to `staged`.
  - RX 7900 XTX (Resizable BAR on): `direct` fills 24% to 30% faster than either
    staged ring and reads at device speed afterwards (int8 GEMV within 8%,
    inside the spread). A row for `direct` where Resizable BAR is detected
    follows.
  - Raphael iGPU under RADV: system memory reads as fast as device-local and
    every allocated-`system` GEMV is within about 1%, so `system` costs no speed
    there. It is capped by the 5.24 GiB system heap (half the device-local one),
    and file-mapping imports are refused, so there is no zero copy.
  - RX 9060 XT under RADV (Resizable BAR on): system memory over PCIe is 3.0 to
    4.9 times slower; `direct` fills fastest.
- **What the zero-copy refactor needs:** `VK_EXT_external_memory_host` (offered
  on every device measured, alignment 4096; types 1 and 3 importable under the
  AMD Windows driver, type 5 only under RADV). The loader's read-only
  `Mmap::map` is refused (`ERROR_INVALID_EXTERNAL_HANDLE`, both host handle
  types); a copy-on-write mapping imports at about 0.5 s per GiB under the AMD
  Windows driver, and is refused under RADV. Whether that pins private copies of
  the pages (doubling memory) is not measured. Fallback per allocation:
  allocated `system` plus a memcpy.
- **Today's UMA spill pays the system rate under the AMD Windows driver.**
  `probe_uma_overflow_type` picks type 1 on the Raphael iGPU, the
  `system/uncached` arm. Only a model past the 31.56 GiB device-local heap
  spills there on this box; S4 folds the spill into the placement.
- **Unexplained: the XTX's f32 GEMV is 1.2 to 2.1 times faster on the
  `device_local/staged` arm's buffer** than on the `staged_today` and `direct`
  arms' (same kernel, bit-identical output, every round). Allocating an extra 1
  GiB of weights first changed nothing, so it is not arena-block order. The int8
  path decode takes on that card is not affected. Not investigated further.
- **Owed:** Intel and NVIDIA integrated GPUs, other RADV integrated GPUs (one
  Raphael measured), and a discrete card without Resizable BAR (not measurable
  here except as the forced `staged` arm; turning Resizable BAR off is the
  owner's call). The XTX drives the desktop, so its read spreads reached 49%.

### B-MULTI-GPU-GAPS — multi-GPU modes infr does not have yet (2026-12-02)

**Kind:** features to support later (owner, 2026-12-02: "we will need to support
those later as well"). **Blocked on:** the owner's order: multi-GPU work starts
after the single-GPU performance and correctness work is closed (owner,
2026-12-02). Each item is then its own plan.

What infr has (Vulkan only): pipeline layer split (`multi.pipeline`), tensor
parallel (`multi.tensor_parallel`), expert parallel with a replicated router and
one all-reduce per MoE layer (`multi.expert_parallel`), and `infr multi`, which
hosts several models, each on its own device, routed by model id. Transport is
dma-buf P2P with a host-RAM fallback. What the common serving stacks (vLLM,
SGLang, TensorRT-LLM; llama.cpp locally) do that infr does not, from general
knowledge as of 2026-12, not re-checked against their current releases:

- **Tensor parallel has never run end to end in a test** (B4): a two-GPU smoke
  run is owed; this box has the RX 7900 XTX and the Raphael iGPU, on one driver.
- **Data-parallel replicas of one model behind one endpoint.** `infr multi`
  routes a request by its `model` field to one entry (`AppState::multi`); no
  load balancing across several copies of the same model was found (read in
  code, not run). Wanted: N replicas on N devices, a router spreading requests
  by load, and later by KV-prefix locality (send a request where its prefix is
  already cached).
- **Prefill/decode disaggregation:** prefill on one device or pool, decode on
  another, with the KV cache moved between them over P2P.
- **All-to-all MoE dispatch:** expert parallel that sends each token only to the
  ranks owning its experts, instead of replicating attention and routing on
  every rank; scales further at the cost of dispatch traffic.
- **Context / sequence parallel:** one very long sequence's attention split
  across devices.
- **Host stalls in the all-reduce:** where a device pair lacks the external
  semaphore path, tensor parallel host-waits twice a layer
  (`AllReduceMode::P2pHostFence`, `tp_allreduce.rs`).
- **Mixed devices:** plans 25 and 26 resolve memory paths and cache sizing per
  device; each mode above must keep doing so (no figure of one card applied to
  another), and a multi-model or multi-device run is part of their gates.

### B-IGPU-STAGED-UPLOAD-CORRUPT — large staged uploads land wrong on the Raphael iGPU (2026-12-01)

**Kind:** data corruption, pre-existing, cause not proven. **Blocked on:** the
owner's choice of fix and the memory-placement probe (`umaprobe`).

On the Raphael iGPU under the AMD Windows driver, a 40 MiB `Backend::upload`
(above `DEDICATED_MIN`) comes back wrong in 19 to 20 of 40 upload-then-download
iterations, with one backend and no compute: a 2 MiB block of the source lands
64 KiB (or 1.6 MiB) further into the buffer. A second download and a GPU copy
into a readback buffer return the same bad bytes, so the stored data is wrong:
the upload, not the readback. Never seen on the RX 7900 XTX.

- **What decides it:** gpu-allocator puts `upload`'s `CpuToGpu` staging in its
  preferred type, device-local + host-visible + coherent, which on this iGPU is
  memory type 2 on a 256 MiB heap. Taking the staging from host RAM (`GpuToCpu`,
  type 3) instead took it to 0 of 40, alone and with two backends.
- **Ruled out:** non-coherent memory (every host-visible type here is coherent),
  a missing host barrier (adding one at the end of `one_shot` changed nothing;
  plan 25 S1 now ends every waited command buffer with one, which does not touch
  the upload side this corrupts), timing between allocation and upload, the
  pipeline cache, and any kernel. Some allocation and free orders pass 30 of 30;
  the sequence that triggers it was not pinned down.
- **Exposure:** the decode-attention parity binary holds two GPU tests since the
  grouped decode landed, and fails on Raphael when they run in parallel. Weight
  loads use the staging ring, also `CpuToGpu`; no corruption was shown there,
  and the tolerance gate passes on Raphael, but that is unproven.
- **Not under RADV (2026-12-02):** on the same Raphael iGPU under RADV (Mesa
  25.3.5) the parity binary passes in parallel, 6 of 6, and the placement
  probe's 40 MiB round trip came back right 20 of 20; there RADV's device-local
  host-visible type covers the whole device-local heap rather than a 256 MiB
  window. So the corruption is tied to the AMD Windows driver's small heap,
  which supports the driver reading.
- **Options:** (a) on integrated devices take staging from system RAM (the same
  DRAM), with the 40 MiB round-trip as a test that is red today; (b) find the
  cause first: RADV on the Raphael (above) points at the driver, so a minimal
  reproduction would go to AMD. The iGPU zero-copy placement work (plan 25) may
  remove staging on integrated devices under the AMD Windows driver, where file
  mappings import; under RADV they are refused, so staging stays there.
- **The placement probe did not reproduce it:** in `uma_probe.rs` the staging
  ring in type 2 (6 fills of 512 MiB, every read checked) and the 40 MiB
  one-shot round trip (20 of 20 right) were clean on Raphael, so the trigger
  depends on state the probe does not set up.

### B-VRAM-LIMIT-REFUSES-STREAM — minor spill/rung-pin follow-ups and AMD Windows Raphael rows after fixing `INFR_VRAM_LIMIT` streaming (2026-12-02)

**Kind:** both MoE and dense streaming at default context are fixed; only the
two minor spill/rung-pin follow-ups below and the AMD Windows Raphael
verification rows remain open.

Streaming any model on any hardware is a standing goal, so a model that does not
fit should stream with the default settings.

- **What happens:** under `INFR_VRAM_LIMIT`, at the model's default context and
  with no `INFR_CACHE`, a model larger than the limit is refused at load with
  "this model cannot be served on this device: no usable KV cache fits" (free
  after weights 0.00 GiB). It neither pages nor streams. Seen alike on `main`
  (`96e01131`) and with plan 25 S1, under the AMD Windows driver, greedy
  `infr run --max-new 48`:
  - RX 7900 XTX: Qwen3-30B-A3B Q4_K_M (17.31 GiB as loaded) at 10g, Qwen3-8B
    Q6_K (6.28 GiB) at 3g;
  - Raphael iGPU: Qwen3-30B-A3B Q4_K_M at 8g, Qwen3-8B Q6_K at 3g.

  The runs that loaded changed two settings at once: `INFR_CACHE` (4g for the
  MoE, 1g for the dense) and `--ctx 4096`. With both, the models paged and
  streamed at XTX 10g (MoE) and 4g (dense) and Raphael 10g (MoE) and 6g (dense),
  but only the XTX MoE at 10g was also run, and refused, without them. The other
  refused configurations (the XTX dense at 3g, the Raphael MoE at 8g, the
  Raphael dense at 3g and 4g) were refused with both set too, by the context fit
  or the allocation guard (plan 25, "S1, as built"). So these runs do not show
  which setting let a model load.

- **Cause (traced on the XTX, 2026-12-02):** the default-context fit ran before
  placement pinned the automatic MoE host tier. `SeamModel::clamp_default_ctx`
  prices the whole footprint through `preload_held` → `resident_load_held` →
  `weight_upload_units`, so every expert bank counted as resident VRAM; the
  16.35 GiB of Qwen3-30B-A3B's experts left no room for a cache and the fit's
  refuse rung fired. An explicit `--ctx` bypasses the fit, so placement then
  sized the host tier and paged the experts.
- **Fixed (MoE half):** on the refuse rung, `clamp_default_ctx` now retakes the
  fit with `paged_load_held` — only the always-resident weights at their arena
  floor, the pager's arena floor (`moe_page_floor`: one full bank of every
  expert pool) and upload ring, and the upload staging and re-clamp reserve held
  back — and serves the context placement pages at, instead of refusing, when
  that fit is usable. Placement's pager budget holds back the same bytes the fit
  does, so the arena cannot spend the staging and reserve the re-clamp needs.
  The refusal also names why the q8_0 fit was not priced
  (`seam::auto_q8_unavailable`) instead of always blaming an explicit
  `INFR_KV_TYPE_K/V`. Measured on the RX 7900 XTX (AMD Windows driver),
  `INFR_VRAM_LIMIT=10g`, Qwen3-30B-A3B Q4_K_M, `--max-new 8`: before, the
  refusal above at the default 40960-token context; after, a paged fit of 73216
  tokens, then
  `MoE pager: 48/48 expert layers PAGED … 2.80 GB budget; ctx=40960` — the
  `ctx=40960` there is the placement's want, and the re-clamp kept it, so the
  served window is 40960 too (the budget was 3.18 GB before the alignment held
  back the staging and reserve) — then the reply (prefill 11 tok, decode 8 tok).
- **Fixed (dense half, 2026-12-02):** a dense model larger than the limit is now
  streamed at its default context instead of refused. `streamed_preload_fit`
  prices what a streamed dense load holds (`dense_stream_load_held`: the tensors
  no streamable group covers at their arena floor, the streaming arenas' slot
  floor and their upload ring, the staging and the reserve) and the fit adds the
  layer-major prefill's residual stream (`dense_stream_fit_ctx`); placement's
  dense streaming budget was aligned to the same terms. Under Mesa RADV 26.3.1
  with Qwen3-8B Q6_K at `INFR_VRAM_LIMIT=3g` and no `--ctx`, the RX 7900 XTX
  opened 4144 tokens and the Raphael iGPU 3592, both streaming and decoding. The
  AMD Windows driver's Raphael rows are still owed.
- **Pager/fit follow-ups: fixed 2026-12-02.** Both were priced wrong and are now
  priced from one source; what they leave is below.
  - _Fixed: the fit admitted a context at a shorter prefill rung than placement
    then priced._ The paged fit now prices exactly the chunk the paged placement
    runs (`paged_fit_ctx` over `paged_fit_candidates`), and the streamed fit
    shares one predicate (`dense_stream_fits_at`) with a "tallest rung the
    admitted window fits at" (`dense_stream_fit_rung`) that
    `streamed_preload_fit` pins. Because a fit pin pre-empts the streaming
    sweep's taller choice, the sweep's `pin_ubatch` became `repin_ubatch_lower`
    (it may lower, never raise).
  - _Fixed: the `Spill` rung was priced with the resident footprint._ The
    `Spill` arm hands `preload_spill_split` the `PreloadHeld` the retake
    computed and whether that retake streams, so a paged or streamed model under
    `INFR_KV_OVERFLOW` is priced from its own footprint, and its reserve carries
    the layer-major prefill exactly when the dense pager runs
    (`spill_split_held`). `refuse_explicit_ctx` keeps the resident pricing, and
    the `Resident` retake is byte-identical to before.
  - **Left: a `StreamedLayers` retake that reaches `Spill` is priced
    optimistically.** It prices the streamed footprint, but dense placement
    tries its resident-spill rung first and its residency predicate is weaker
    than the fit's (it omits the staging, the reserve and the arena rounding),
    so placement can still keep the weights resident. The post-load re-clamp
    re-checks against the measured room and refuses before any KV buffer is
    allocated, so the cost is a wasted weight load, never a wrong session.
  - **Left: the fit's rung pin pre-empts the residency sweeps' chunk.** A
    session that placement could otherwise keep resident at a taller chunk now
    runs at the fit's rung; a shorter rung is always admissible, so this is
    throughput, not correctness. Related: a context admitted by the _resident_
    fit can still end paged when the arena-floor rounding is the deciding byte —
    narrow and safe in the same direction, the paged footprint being smaller.

### B-MEMPATH-S1-LEFT — what plan 25 S1 leaves (2026-12-01)

**Kind:** coverage gaps and follow-ups of the host-barrier, staging-ring,
coherence and `Readback` changes (plan 25, "S1, as built").

- **The host-read dependency is not observable here.** The AMD Windows driver
  gives the right bytes without it on both GPUs here, so no test can go red on a
  missing `end_for_host`; the unit test
  `submitted_command_buffers_end_with_the_host_read_dependency` holds the rule
  in the source instead (a raw `end_command_buffer` only in the functions it
  lists). Drivers that need it are untested; RADV, NVIDIA and Intel were not
  run.
- **The tensor-parallel peer copies (`tp_sem.rs`, `tp_record_copies`) end
  without it**, allow-listed because the host reads nothing they write. If a
  peer path ever lands in a host-read buffer, move it to `end_for_host`.
- **The non-coherent paths never ran on hardware.** Every host-visible type on
  the RX 7900 XTX and the Raphael iGPU is coherent, so the refusal
  (`check_host_mappable`) and the staging fallback for a mapped device-local
  buffer (`VkBuffer::mapped_ptr`) are covered by unit tests on the flag rule
  only. Flush and invalidate were not built: refusing is the rule until a device
  that needs them is reported.
- **The CPU/Metal denoise `logits_buf` move to `Readback` (`runner.rs`,
  `DenoiseCache`) has no test.** `buffers_only_the_host_reads_are_readback`
  covers the verify, decode-tap and prefill moves, not the diffusion denoise
  path.
- **Kept `Staging` on purpose:** the paged MoE router ids (`moe_paged_ids` in
  `execute_paged_moe`: the layer's bucket and expert-GEMV kernels read them on
  the GPU, the host only on the small-m split path); Vulkan's diffusion
  `sc_ping` pair (the next step's kernels read it, the host only on the
  fallback); and every buffer the host writes for the GPU (decode feeds, ids,
  positions, the replay `params`, the expert pager's ring, tape and LUT, the
  forced routes). They stay in the small device-local host-visible heap on the
  Raphael iGPU until S2 budgets it. Moving the router ids would put GPU reads on
  the pager's hot path into host memory; that needs a measurement first.
- **Every recorder opened while ring copies are in flight waits for them.** A
  load that records compute between staged uploads pays a fence wait at each
  such recorder, not once per load. How often that happens, and what it costs
  the load, was not measured.
- **Unmeasured:** RADV on either card, NVIDIA and Intel; decode on the
  host-tier, KV-overflow and dense-streaming paths was covered by the paging
  gate's tests, not by a timed run.

### B-ERNIE-MOE-FLOAT-BITS — ERNIE-21B's shipped decode differs from its forced-float run on the XTX (2026-12-02)

**Kind:** failing GPU test, pre-existing, not investigated.
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` fails on the RX
7900 XTX (AMD Windows driver, `INFR_TOL_REFCACHE=on`) with "ernie-21b-moe:
mmv_mw.moe_float (shipped on) changed the logits bits": the two runs build the
same kernels, and their logits differ. On `main` at `93f4ce23` it failed 6 of 6
runs; with plan 25 S1 applied it failed 2 of 3 and passed 1. Qwen3-0.6B passes
its half of the test.

- **Hypothesis, not shown:** run-to-run nondeterminism in that model's MoE
  decode (the one S1 pass says the two runs can match).
- **Alternatives:** a deterministic difference between the shipped and forced
  configurations that the kernel-name comparison cannot see (a tuning parameter
  or dispatch shape that changes no kernel name), which 6 of 6 failures on
  `main` fit better; or state one run leaves for the next in the same process (a
  cache, a pooled buffer's contents).
- **Next step:** run the ERNIE decode twice with the same configuration and diff
  the logits. Identical runs point at the configuration; differing ones at the
  op that is not deterministic.

### B-DECODE-GQA-LEFT — what the grouped decode attention leaves (2026-12-01)

**Kind:** follow-ups and coverage gaps of `attn_split.decode_gqa_heads` (the
`-DGQA_G` builds of `attn_decode.comp`; `docs/perf/vulkan-decode.md`, "Decode
attention with GQA groups").

- **Default promoted to `2`; `auto` ladder evaluations tracked separately.**
  Plan 26 S2 (`06e97d9b`) built the `auto` LLC ladder, and `82100dd7` promoted
  `attn_split.decode_gqa_heads` to default `2` across all devices (removing the
  four fixed-2 rows for the RX 7900 XTX, Raphael iGPU, Intel Xe1 under ANV, and
  NVIDIA MX550; `B-LLC-DECODE-GQA-CELLS` tracks remaining `auto` ladder
  evaluations). Measured before promotion: the RX 7900 XTX and the Raphael iGPU
  under the AMD Windows driver, the RX 9060 XT under RADV (2026-12-02;
  `perf/vulkan-long-context.md`, "RX 9060 XT under RADV": Qwen3-8B tg64 gains
  25.5% at G=2 and 28.8% at G=4 at d32768, loses 2.3% and 4.2% at d8192, and
  Qwen3-1.7B loses 1.8% at d32768, 447.8 to 460.1 µs a layer), and the Intel Xe1
  iGPU under ANV and the NVIDIA MX550 (2026-12-02;
  `perf/vulkan-long-context.md`, "Intel Xe1 iGPU and NVIDIA MX550": Xe1 −2.7% at
  d0 and −1.7% at d4096 on Qwen3-0.6B, −1.9% at d0 on Qwen3-1.7B, +11% / +43% at
  d16384 / d32768, +7.0% for Qwen3-1.7B at d16384; MX550 −1.1% at d0, +3.5% at
  d4096). G=4 is unmeasured on both Xe1 and MX550: the models that ran have two
  query heads per KV head, and Qwen3-4B did not run cleanly in the 15 GiB host's
  shared memory; the MX550 holds Qwen3-0.6B only to d4096. Unmeasured devices:
  the RX 9060 XT under the AMD Windows driver, RADV on the Raphael (not timed),
  other NVIDIA and Intel parts, and Apple.
- **Raphael at d32768 was not run**: one Qwen3-8B run at d8192 takes 14 minutes
  there. Its d8192 profile already shows the gain (4.1 to 2.7 ms a layer).
- **Shallow cost on the RX 7900 XTX and RX 9060 XT `auto` ladder tuning:** fixed
  G=2 takes a shallow cost of 0.8% (Qwen3-8B) and 1.1% (Qwen3-1.7B) at d0 on the
  RX 7900 XTX, and Qwen3-1.7B gains nothing at any depth there (its one-head
  pass already reads near memory bandwidth); taken under the depth rule. Plan 26
  S2 (`06e97d9b`) built the `auto` LLC ladder over `kv_len · nkv · hd` against
  `device.llc_bytes`, while `82100dd7` promoted fixed `2` as the cross-tier
  default. On the RX 9060 XT, Qwen3-1.7B at d32768 (a 134 MB layer) loses with
  grouping while Qwen3-8B at d32768 (the same per-layer size, twice the query
  heads per KV head) gains 25 to 29%, and d8192 runs the other way (both have a
  33.5 MB layer, Qwen3-1.7B gains 0.9% while Qwen3-8B loses 2.3 to 4.2%);
  `B-LLC-DECODE-GQA-CELLS` tracks testing `auto` there and deciding whether a
  device-specific ladder or group-ratio term is warranted.
- **G=4 is behind G=2 on the XTX and Raphael** (234 against 240 µs a layer on
  the XTX, 2.7 against 2.8 ms on Raphael), but ahead on the RX 9060 XT under
  RADV at d32768 (+28.8% against +25.5% over G=1, Qwen3-8B). Not measured on the
  Xe1 or the MX550. Kept under keep-kernels: a device with more registers per
  lane or a larger group ratio may differ.
- **Not covered by the grouped builds:** head dims 256 and 512 and
  sliding-window layers (gemma's global layers are hd 256 with GQA), the planar
  Q8 and mainline-quant KV caches, and the bound-SSBO dispatch. Each takes 1.
- **Bit identity on Raphael holds only run serially under the AMD Windows
  driver.** The parity tests (`attn_decode_parity`, `attn_split_host`) pass on
  the RX 7900 XTX in parallel and on the Raphael iGPU with `--test-threads 1`
  (18 of 18). Under RADV they pass in parallel on the Raphael (6 of 6 logged
  runs) and on the RX 9060 XT. In parallel on Raphael under the AMD Windows
  driver they fail on random shapes, one-head legs included, because the parity
  binary now holds two GPU tests: see B-IGPU-STAGED-UPLOAD-CORRUPT, which is not
  a decode-attention defect.
- **No hd-128 model without GQA is cached here**, so "a model without GQA is not
  slower" rests on the narrowing (such a layer takes the unchanged one-head
  build) and on G=1 matching the base build within the spread on the XTX.

### B-GPU-MATH-LEFT — what plan 24 S2 left outside its slices (2026-12-01)

**Kind:** scoped out of plan 24 S2 (`math.glsl`'s exact core, the
`math_glsl_matches_cpu` harness and
`no_shader_calls_a_loose_builtin_outside_math_glsl`); an item a later slice of
the plan covers names it.

- **Division is not linted.** `/` is held only to 2.5 ulp by Vulkan, like the
  linted built-ins, but it is in too many shaders to list call by call; the
  lint's doc says so. A lint for it needs a way to tell a divide by a power of
  two or an integer divide (exact) from a float one.
- **Metal is not linted.** The lint reads `crates/infr-vulkan/shaders/` only;
  Metal's shaders are plan 24 S10 (B-METAL-ROPE-BUILTINS).
- **Not measured:** the cost of `math_div`, `math_sqrt` and `math_rsqrt` against
  the built-ins, and the rotary kernels' cost since their divide moved from
  `rope_angle.glsl`'s restoring long division (a 25-step loop) to `math_div`
  (the same bits on RoPE's domain). The rotary shaders call `math_div` in
  production, and since S4 so do the quantizers' divisions, while the NVFP4
  scale decode's `/ 8` became the exact multiply `* 0.125`; none of those call
  sites has been measured against the built-in (S4 landed on correctness), and
  S6 measures the ones it moves.
- **Loose operations the lint does not cover.** `dot` and `mix` (Vulkan lets a
  driver order and contract their multiplies and adds), and the f16 conversions
  (`packHalf2x16`, `unpackHalf2x16`, `float16_t` casts: the rounding direction
  is the driver's unless the module declares it; `spirv::with_rte_f16` declares
  round to nearest even only on devices seen to truncate). `round` and `exp2`
  are linted: their results are the driver's beyond the loose bounds, and S4
  moved every call (the int8 quantizers onto `math_round_even`, changed from
  `math_round` in `5e1f0286`; the NVFP4 scale decode onto `math_exp2`), so the
  allowlist has no entry for either. Banning `dot`, `mix` and the f16
  conversions needs an allowlist each, or a decision that they stay: S9's
  contraction and float-controls work is where that is settled.
- **Rounding direction is assumed, not declared.** Vulkan's correctly rounded
  operations round in an implementation-defined direction without
  `RoundingModeRTE` (specification appendix "Vulkan Environment for SPIR-V",
  "Precision and Operation of SPIR-V Instructions"). `math_div`, `math_sqrt` and
  `math_rsqrt` do not depend on it; `math_two_prod`, `math_two_sum` and
  `rope_angle.glsl`'s reduction need round to nearest, which both devices tested
  have (`math_glsl_matches_cpu` fails on one that does not). Declaring
  `RoundingModeRTE` for 32-bit floats on the shaders that include `math.glsl`,
  where the device reports `shaderRoundingModeRTEFloat32`, belongs to plan 24
  S9.
- **Two drivers tested, both AMD.** Every S2 test (`math_glsl_matches_cpu`,
  `math_corrections_stay_below_their_bound`,
  `math_glsl_matches_cpu_on_every_input`, and the rope and mla parity tests)
  passes on the AMD Windows driver (RX 7900 XTX, Raphael iGPU) and under RADV,
  Mesa 25.3.5 (RX 9060 XT, Raphael iGPU). Intel, NVIDIA and Apple are not run.
- **No timing.** S2 showed the rotary shaders' bits unchanged but measured no
  speed, and no benchmark times a `math.glsl` function. Wanted before S3 swaps
  `exp` and `tanh` (S8 puts `math_exp` in attention's softmax): an ignored
  `math_bench` in `crates/infr-vulkan/tests`, on `bench_support`'s timing,
  setting each library function against the built-in or the code it replaces
  (`math_div` and `/`, `math_sqrt` and `sqrt`, `math_rsqrt` and `inversesqrt`,
  the RoPE angle against the old `rope_div`), in a throughput form (independent
  values) and a latency form (a dependent chain), over inputs from the real
  ranges, since the correction steps depend on the input. S3 adds its functions
  to it.
- **The lint's scanner limits**, none reached by a shader today (its doc lists
  them): a macro naming a built-in without calling it; a call in a macro body
  counted once per definition, not per use, and a call in a macro argument
  counted where it is written; a `//` comment ending in a backslash, which the
  preprocessor continues onto the next line, ending at its own line; and
  `#if`/`#else` branches both scanned, so a function header or brace that
  differs between them can put a call under the wrong function.

### B-METAL-OP-MATH — Metal records no op math (2026-12-06)

**Kind:** deferred work (plan 23 S2; the owner deferred it on 2026-12-06).
**Blocked on:** a Mac to run it on.

The Vulkan backend files every dispatch's precision in the op-math report
(`docs/gpu-tolerance.md`, "The op-math report"); `infr-metal` records nothing,
and a Metal run's `ForcedLogits::op_math` is `None`. Plan 23's S3 (the emulated
reference) and S7 (the shadow gate) treat a run with no report as one with no
emulation and keep today's `TABLE` / `DEEP_TABLE` rows for it.

Porting it takes `Backend::op_phase` on the Metal backend, an op opened per
graph op with its index where `infr-metal/src/exec.rs` walks the graph, and a
`Precision` or `Rounds` mark where `exec.rs` picks each kernel, with the same
buffer check. What the Metal kernels compute in, read from the shaders on
2026-12-06 and not run: the quantized `linear_*` GEMVs in f32 over exactly
decoded weights; the half-fragment GEMM (`HGEMM_KERNEL` in `linear.metal`, fed
by `cast_f32_f16`) with f16 activations, f16-staged weights and f32
accumulation; `attnflash_f16kv` over an f16 Q, K and V with f32 accumulation. No
int8-activation kernel was found.

### B-OPMATH-S2-GAPS — what plan 23 S2's checks leave unchecked (2026-12-06)

**Kind:** coverage gaps, recorded so plan 23 S5 picks them up.

- **The buffer check sees only the roundings a reader must name**
  (`Precision::accepts`, `Precision::needs`): int8 codes and their quantizer,
  FP8 activations and weights, f16-cast activations, f16 probabilities, a
  dequantized KV scratch. Nothing checks a kernel's declared Q rounding (an
  attention dispatch binds Q, K and V, and the log cannot tell which binding is
  Q), its `Weight` staging, its accumulator, or what it rounds inside itself (S
  and P in a flash kernel). S5's kernel → descriptor table and per-kernel
  near-ulp tests are what can.
- **Buffers match by handle and bound offset.** A reader that binds a writer's
  buffer at another offset would read as having no producer; none did on the
  runs below. An entry is dropped when its buffer is freed, the host uploads or
  fills it, or a buffer copy (`copy_buffer`, `copy_kv_prefix`) writes it; a copy
  drops the entry rather than carrying the source's rounding over, so a reader
  of a copied buffer reads as having no producer. `upload_staged_ring` forgets
  nothing itself: `upload` forgets before calling it, and its only other caller
  is the `uma_probe` test.
- **An f16 rounding inside an attention kernel is checked from source, not at
  run time.** `every_f16_rounding_kv_read_is_declared` (`infr-vulkan` `op_math`
  tests) finds the shaders that round a decoded KV cache to f16 (`mlround(`, or
  `-DDEQUANT` with an f16 store) and requires every `self.math(..)` mark in the
  recorder methods building them to take K and V from `kv_inline` (a call, or a
  name whose only appearance besides the marks is one line binding it to a
  `kv_inline` call outright, `let <name> = om::kv_inline(..`: any other line
  naming it, a read included, refuses it) or `KvRead::F16Inline`; a mark rustfmt
  splits over lines is refused. It is a text scan: it catches an honest mistake
  in idiomatic code (a wrong constant, a wrong `KvRead`, a rebinding), not code
  written to get past it; a method that calls `kv_inline` with `None` for a
  dequant build, for one, passes it. Cross-checking each dispatch's declared KV
  read against the kernel actually bound, at run time, is plan 23 S5's job.
- **A chunked prefill conflicts.** Under `gpu-ub32` and `gpu-float-ub32`
  (Qwen3-0.6B, RX 7900 XTX, `measure_op_math`, 2026-12-06), the prompt's last
  32-row chunk is shorter than the others and takes another kernel for the same
  op, so dozens of Linear and attention ops report two precisions in one run: S3
  cannot emulate those runs op by op. Ops are keyed by graph
  (`op_math::graph_id`, which hashes `Graph::mtp_verify` with the op kinds) and
  index, so an MTP verify forward's ops stay apart from the decode graph's, but
  the chunks of one prefill share a graph id on purpose (same ops, other
  shapes), so this conflict stays. S3 refuses those runs whole (decided
  2026-12-06). **S2 follow-up, not scheduled:** key the report per forward as
  well (a forward counter on each tag, kept only for the ops that conflict), so
  a ub32 run's chunks can be emulated each with its own kernels; worth doing
  when the ub32 configurations need an emulated reference.
- **Where an attention kernel applies the softmax scale relative to its f16
  score store is not in the descriptor.** `Precision::Attention { s: F16 }` says
  the scores are stored in f16, not whether they are scaled before that store or
  after it, and the emulation rounds a different value in each case. S2
  follow-up, unless S3c needs it for the kernels it emulates; read each kernel
  that stores f16 scores (`attn_qk`, `attn_qk_warp`) to settle it.
- **What ran with the checks**, all on the RX 7900 XTX (AMD Windows driver): the
  three op-math gate tests (Qwen3-0.6B shipped and Float, gemma-3-1b Float,
  FloatNoCoopmat and `gemv.kq_fma`), `measure_op_math` over every configuration
  the gate runs on Qwen3-0.6B and gemma-3-1b (KvQ8 included), and the synthetic
  routed-expert FFN on the batched int8 path (outlier quantizer on and off) and
  the small-m path; no dispatch was inconsistent. After the review fixes: the
  dequant-in-flash prefill with a Q4_0 K and V (`attn_flash.dequant` on, a probe
  over the op-math runs on Qwen3-0.6B) built `attn_flash_warp_deq_q4_0_bm32` and
  declared it `F16Inline`, with no dispatch inconsistent;
  `infr tune check --json` with that KV and tuning showed no inconsistent
  dispatch in any configuration. **Not run:** the Raphael iGPU, the paged expert
  path (`execute_paged_moe`, whose parts are set but never exercised with the
  log on), the FP8 and bf16 cooperative-matrix GEMMs, the attention paths over
  the mainline and turbo KV formats, MLA, and a real routed-expert model (none
  is in the gate's model list).

### B-OPMATH-MIXED — gate configurations whose phases mix data types (2026-12-01)

Plan 23 S1's op-math report (`docs/gpu-tolerance.md`, "The op-math report") over
every configuration the gate runs (`gate::runs_for`), from `measure_op_math` on
all three gate prompts with four decode steps, short prompts only (no deep case
was inventoried). Per plan 23 a phase whose Linears mix data types is a known
defect: S5 lists these, S6 fails them. Report only: nothing here changed a bound
or a verdict.

Measured on the Windows box, 2026-12-01: Vulkan0 RX 7900 XTX and Vulkan1 Raphael
iGPU, both on the AMD Windows driver.

| Model, configuration (class)                       | RX 7900 XTX prefill   | RX 7900 XTX decode | Raphael prefill | Raphael decode |
| -------------------------------------------------- | --------------------- | ------------------ | --------------- | -------------- |
| Qwen3-0.6B `gpu` (Int8)                            | Int8                  | Int8 **mixed**     | Int8            | Int8 **mixed** |
| Qwen3-0.6B `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8 **mixed**  | Int8 **mixed** |
| Qwen3-0.6B `gpu-float` (Float)                     | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-ub32` (Float)                | F16-operand **mixed** | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-static` (Float)              | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-kv-q8-float` (KvQ8)                | F16-operand, KV q8_0  | F32, KV q8_0       | F32, KV q8_0    | F32, KV q8_0   |
| gemma-3-1b `gpu` (Int8)                            | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-float`, `-ub32`, `-static`         | F16-operand           | F32                | F32             | F32            |
| gemma-3-1b `gpu-float-nocoopmat*` (FloatNoCoopmat) | F32                   | F32                | F32             | F32            |

Attention computed in F32 in every phase of every run here (short prompts: no
cooperative-matrix attention tile ran), and the KV format was f16 except in
`gpu-kv-q8-float`. No dispatch went untagged under the per-dispatch check (a
dispatch carrying neither a data type nor a neutral mark): the table is from the
runs re-taken under it, which reproduced the first runs' report line for line.

The mixed phases, with the Linear kernels of each data type the report named:

- **Shipped int8 decode, both models, both devices**: f32 dequant GEMVs
  (`native_q4k_rm2_reg`, `native_q6k`; on gemma-3 also `native_q5_0`,
  `native_q8_0`) beside the int8 GEMVs (`native_mmv_mrow_*`). For the same
  weight formats both classes run, so some decode Linears of a format miss the
  int8 tier. Not established which: by code reading, the int8 decode tier's
  gates in `mmv_mw_choice` (`infr-vulkan/src/adapter.rs`) are the candidates:
  its size floor (a weight under 2 Mi elements, such as Qwen3-0.6B's 1024 by
  1024 K and V projections, keeps the f32 GEMV) and the per-format
  `mmv_mw.decode_int8` (off for Q8_0 by default). Next: record the shapes per
  tag, or read them off `INFR_PROF_OP_SHAPES`.
- **Qwen3-0.6B `gpu-ub32` prefill, both devices, and `gpu-float-ub32` prefill on
  the RX 7900 XTX**: the same f32 GEMVs (`native_q4k_rm2_reg`, `native_q6k`, and
  their `_res`/`_rm2` builds in the float run) beside the int8 or
  cooperative-matrix GEMMs. Likely a prefill chunk of one or a few rows at the
  32-row chunk height taking the GEMV route; not confirmed.
- **gemma-3-1b `gpu` and `gpu-ub32` prefill on the RX 7900 XTX**: the
  cooperative-matrix GEMMs for the Q5_0 and Q8_0 Linears
  (`native_gemm_warp_q5_0*`, `native_gemm_warp_q8_0*`, F16 operands) beside the
  int8 cooperative-matrix GEMMs for Q4_K and Q6_K (`native_gemm_i8cm_q4k_m`,
  `native_gemm_i8cm_q6k_m`). The Int8 row is held to a prefill whose q/k/v,
  gate/up and head Linears do not run int8 there.
- **Forced `gemv.kq_fma` on gemma-3-1b** (the test
  `gpu_seam_tolerance_op_math_reports_a_mixed_decode`): decode
  `native_gemv_kq_fma_q4k*`/`_q6k*` and `native_q5_0`/`native_q8_0` (F32) beside
  `native_mmv_mrow_q5_0_o4_m4` (Int8) on both devices; on the RX 7900 XTX its
  prefill is the mixed one above.

By code reading only, to confirm on that device (plan 23's expected list):
`gemv.kq_fma` decode on devices whose int8 dot is not accelerated (it is on by
default there: K-quant decode Linears on f32, the rest int8; the RX 580 class
and any device the tuning table marks so), the RX 9060 XT RADV Q4_K float-decode
row, and possibly the RDNA4 Windows int8 cooperative-matrix row. Not
inventoried: the deep (16K) cases, whose attention may take other kernels; the
Xe1 and the MX550; routed-expert models (whose f32 router reads as mixed beside
int8 experts by construction, a question for S5).

### B-TEST-SUITE-CPU-BOUND — the workspace suite's wall time is set by its CPU work, not its slowest test (2026-12-01)

**Kind:** test-suite speed, scoped out of the slice that split the slowest
tests; plus one pre-existing CI coverage gap.

- **What the split bought.** The slowest looping tests were split into one test
  per case (MoE bank formats, CPU KV formats, the Qwen3 quant goldens, the DSV4
  prefill layouts by prompt length, the grammar replies and checks, the top-p
  rows). Measured under `agent-lock perf` on the 32-thread Windows box (Ryzen 9
  9950X3D), nextest archives of both builds alternated, two runs each:
  `cargo nextest run --workspace` took 108.7 and 109.0 s before, 102.9 and 103.2
  s after. The summed per-test time went from about 2400 to 3000 test-seconds:
  the box is saturated, so wall time follows total CPU work and further
  splitting mostly adds duplicated setup.
- **Duplicated setup the split added.** Under nextest each test is its own
  process, so each of the `cpu_kv_<format>_coherent` tests in
  `crates/infr-llama/tests/cpu_backend.rs` loads Qwen3-0.6B and recomputes
  `kv_reference` (the f32 and f16 caches' rows) that three tests used to share.
  Run one at a time (`-j 1`, not under the perf lock), `cpu_kv_f32_coherent` (no
  reference) took 4.1 s and `cpu_kv_bf16_coherent` 8.2 s. The grammar tests
  re-open the GGUF and rebuild the tokenizer per test, and every `build_tok_env`
  call re-serializes it; the DSV4 prefill tests re-open their synthetic models
  per prompt length.
- **The next gain is less work, not more tests.** Share the expensive references
  across tests: an on-disk cache of `kv_reference` like the GPU tolerance gate's
  reference cache (`INFR_TOL_REFCACHE`, `docs/gpu-tolerance.md`), and one built
  `TokEnv` per tokenizer for the grammar tests. Not tried.
- **CI gap (pre-existing).** The `cpu-goldens` job in `.github/workflows/ci.yml`
  runs `cpu_backend` with `INFR_TEST_REQUIRE_MODELS` and greps the output for
  `cpu_golden_qwen3`, `cpu_golden_gemma3` and `cpu_golden_qwen35` only. The
  required Q4_K_M quant golden (now `cpu_golden_qwen3_quant_q4_k_m`) fails if
  its file is missing, but nothing checks by name that it ran.

### B-DEEP-IGPU-FLOAT — Gemma-3's iGPU `tanh` NaN is fixed; Qwen3's iGPU confirmation run remains (2026-12-01)

**Kind:** found by the deep-context tolerance check; gemma-3's cause fixed,
Qwen3's earlier failure not reproduced. On the Ryzen 9950X3D's RDNA2 iGPU under
the AMD Windows driver (`driver_version=0x800161`), the deep case's int8-free
runs returned NaN or garbage logits from the first scored row.

- **gemma-3-1b: found and fixed.** An op-level finiteness probe put the first
  NaN in layer 0's fused GeGLU (`gelu_mul_fused`) at position 74 of the first
  prefill chunk, from a finite gate value of 16.8: this driver's `tanh` returns
  NaN for a large argument (correct up to a gate of 12, NaN at 16.8, 30, 100 and
  −30; the RX 7900 XTX under the same driver family and RADV on the same chip
  return ±1). The NaN reached position 74's K/V, so every later row read it and
  the first scored row (16320) was already NaN; only the deep text produces such
  a gate value; Int8 runs passed because the down projection's quantizer turns
  NaN into 0; attention (`attn_nc_fa`) is not involved. Fixed by
  `safe_tanh.glsl` (every `tanh` call clamps its argument);
  `safe_tanh_saturates_like_tanh` fails on the iGPU without the clamp, and
  `gpu_deep_tolerance_gemma3` passes there with it (float runs at worst KL
  1.8e-5).
- **Qwen3-0.6B: not reproduced.** Its 16K `gpu-float` run on the iGPU fails
  under the development version of the deep harness at `f67c4ced` and is clean
  on `main` with and without the masked-V fix (KL 1.6e-4), at both submit
  budgets. Qwen3 uses SiLU, not GELU, so the `tanh` defect does not explain it;
  the old harness's whole-prompt logits read-back on the shared-memory iGPU is a
  guess. `gpu_deep_tolerance_qwen3` has not been run on the iGPU on the current
  tree.
- **Ruled out on the way:** a 12K–16K size or index limit (every index and
  buffer checked by arithmetic), `attn_nc_fa` itself (correct at every deep
  shape in isolation, gemma's sliding-window rings included), the submit work
  cut (Qwen3 is cut the same way and clean), and the masked-V defect.

### B-DEEP-TOLERANCE-GAPS — what the deep-context tolerance check leaves (2026-12-01)

**Kind:** accuracy gaps at depth, coverage gaps. The check is
`gpu_deep_tolerance_*` (`docs/gpu-tolerance.md`, "At depth"); its rows are
`tolerance::DEEP_TABLE`.

- **Accuracy gaps at depth: every limit of a deep row looser than the same
  model's short row** (its steady bound). "Measured past" means the worst value
  at 16K is itself outside the short bound; "margin only" means it is inside,
  and only the rule's margin puts the deep bound past the short one. Each that
  is measured past grows with the depth of the cache, where agents run, so it is
  a defect to investigate, not a cost to keep (B-LONG-CONTEXT-PRIORITY,
  B-LONG-CONTEXT-AUDIT, whose item 1 is the q8 cache's dequant prepass):
  - **Qwen3-0.6B KvQ8 (`gpu-kv-q8-float`)**, the largest. KL 7.26e-2 (short
    3.9e-2, deep 1.5e-1), cosine 0.927 (short 0.9479, deep 0.8539) and logit
    deviation 5.42e-2 (short 3.1e-2, deep 8.2e-2) on the RX 7900 XTX with
    `INFR_NO_COOPMAT=1` (the KL and cosine in the decode, the deviation in the
    prefill), and mean 3.19e-3 (short 2.5e-3, deep 6.4e-3) on the card at its
    defaults, decode, where the KL is 3.25e-2: all measured past. The reference
    runs the same q8 cache, so this is the GPU's q8 path (the f16 dequant
    prepass and f16 attention) drifting from the CPU's with depth. The q8 cache
    is what `kv_auto_q8` turns on when a long context does not fit in f16.
  - **Qwen3-0.6B Float.** KL 9.66e-5, measured past (short 8.5e-5, deep 2.0e-4;
    RX 7900 XTX at its defaults, `gpu-float-ub32`, decode; without its
    cooperative matrices at most 6.4e-5). Margin only: mean 6.56e-6 (short
    7.3e-6, deep 1.4e-5), cosine 0.999917 (short 0.9999, deep 0.9998), logit
    deviation 1.61e-3 (short 1.9e-3, deep 2.5e-3).
  - **Qwen3-0.6B Int8.** Margin only, the cosine: 0.9757 (short 0.9687, deep
    0.9514; `INFR_NO_COOPMAT=1`, decode).
  - **Qwen3.5-0.8B Float.** KL 2.12e-5, measured past (short 1.8e-5, deep
    4.3e-5; RX 7900 XTX at its defaults, `gpu-float`, prefill). Margin only:
    mean 1.78e-6 (short 2.5e-6, deep 3.6e-6), logit deviation 8.08e-4 (short
    1.1e-3, deep 1.3e-3), and the rank, 1 at an exact tie (short 1, deep 3).
    Without the cooperative matrices, and on the iGPU, the same runs measure
    below 1e-6, so the distance is the cooperative-matrix f16 prefill path's at
    depth.
  - Every other limit of every deep row is at or inside the short row's.
- **Not measured for the deep rows**: forced wave64, the tuning rows off, and
  any device but the Windows box's two AMD GPUs (no Intel or RDNA4 run).
- **Run on the RADV box (2026-12-02).** `gpu_deep_tolerance_*`,
  `INFR_DEV=Vulkan0`, RX 7900 XTX under Mesa RADV 26.3.1, one test at a time:
  gemma-3-1b and Qwen3-0.6B pass; Qwen3.5-0.8B skips (not in this box's HF
  cache). Qwen3-0.6B at 16,449 prompt tokens, both configurations:
  - Float: worst KL 7.28e-5 (decode), top-k cosine 0.999929, top-1 122 of 122 in
    the prefill and 32 of 32 in the decode above a 0.25-nat margin.
  - KvQ8: worst KL 2.86e-2 prefill and 2.47e-2 decode, cosine 0.9886/0.9764,
    top-1 97 of 97 and 29 of 29 above a 1-nat margin (one miss at a 0.219-nat
    margin). So the loose KvQ8 row holds on RADV as it does on the AMD Windows
    driver.
- **The Raphael iGPU under RADV, partly (2026-12-02).** `INFR_DEV=Vulkan1`, the
  same test, Qwen3-0.6B at 16,449 prompt tokens. The Float configuration passes:
  worst KL 4.52e-5 prefill and 2.16e-5 decode, cosine 0.9999787/0.9999806, logit
  deviation 8.66e-4/1.12e-3, top-1 122 of 122 and 32 of 32. The run was stopped
  at 50 minutes during the KvQ8 configuration (the second of three per model),
  so that leg and gemma-3 are still owed there; the CPU reference alone takes
  about 6 minutes per configuration on this box's 32 threads, and the iGPU's 2
  CUs dominate the rest.
- **Run on the Intel laptop (2026-12-01).** `gpu_deep_tolerance_*` on `main` at
  `83f34846` or later, one test at a time:
  - **Intel Xe1** (`INFR_DEV=Vulkan0`, Mesa ANV 26.3.1): gemma-3-1b and
    Qwen3.5-0.8B pass.
    - gemma-3's worst KL is 1.56e-5 Float (decode) and 1.08e-3 Int8 (decode).
    - Qwen3.5's worst is 5.1e-7 Float (prefill) and 9.47e-4 Int8 (decode).
    - Qwen3-0.6B skips: "the deep case needs 13.4 GB of host memory … 11.5 GB
      available" on the 15 GiB laptop.
  - **NVIDIA MX550** (`INFR_DEV=Vulkan1`, 620.73.04): gemma-3-1b and
    Qwen3.5-0.8B pass.
    - gemma-3's worst KL is 2.72e-5 Float and 4.59e-2 Int8 (prefill).
    - Qwen3.5's worst is 8.8e-7 Float and 4.12e-3 Int8.
    - Qwen3-0.6B fails without being scored, after its 16K CPU reference had
      taken 3437.8 s: "prompt 16449 + gen 0 exceeds the session KV capacity
      5120". The card's placement clamps that model's context to 5120. It now
      skips in under a second instead (`gate::capacity_verdict`).
  - Neither device showed a "tail without a chunk boundary" line. The only line
    the deep verdict reports as not exercised is its greedy check.
  - The laptop's CPU took 883.9 s for gemma-3's 16K reference and 793.7 s for
    Qwen3.5's.
- **Not covered by the deep case**: Qwen3-1.7B, Llama-3.2-1B, LFM3, ERNIE and
  every MoE model (no deep rows); the int8 kernels at `SMALL_UBATCH` and the
  static per-token decode (`deep_runs_for` leaves them out as running the same
  attention); the greedy check at depth (chained and replayed decode reading a
  deep cache), which the deep verdict reports as not exercised; 8K and 32K,
  which `INFR_TOL_DEPTH` measures and no row holds.
- **Cost.** The CPU reference at 16K took 345 to 349 s for Qwen3-0.6B (another
  6.5 minutes for its q8-cache reference), 204 s for gemma-3-1b and 171 s for
  Qwen3.5-0.8B, on the Ryzen 9950X3D: the first figure under `agent-lock perf`,
  the others timed inside the measurement runs, under `agent-lock job`. The
  reference cache keeps them after the first run. An int8-free run of Qwen3-0.6B
  at 16K takes about 12 minutes on the iGPU.

### B-MASKED-V-NAN — remaining masked-V NaN exposures (partial-tile diagonals, Metal vector/decode, Mac occupancy) (2026-11-30)

**Kind:** an accuracy gap found by reading code during the `attn_nc_fa` GQA tile
review, not observed in a model run. **Mostly fixed**
(`rdna4-linux/masked-v-nan`, then the Metal half on 2026-12-03); what is left is
a key masked for part of a tile, below. A key the causal, window or `kv_len`
mask removes gets probability exactly 0, but the kernels added `0 · V` for it,
so a non-finite V value at such a position (`0 · inf = NaN`, `0 · NaN = NaN`)
turned the whole output row into NaN, where the reference never reads that
value. B-DEEP-IGPU-FLOAT, the iGPU's deep-prompt NaN, turned out not to be this:
it is the AMD Windows driver's `tanh`.

- **Fixed: `attn_nc_fa`, every build** (`_hd128`, `_hd256`, `_hd512`, their
  `_pvfull` twins and the `_g2`/`_g4` GQA builds). A row's P·V sum over a block
  that comes out non-finite is summed again with 0 in place of the V of its
  masked keys (`PV_TERM_MASKED`); a finite sum read no non-finite V and is kept.
  Bit-identical to the kernel before wherever V is finite, and the one-head and
  GQA builds now agree where a non-finite V sits in a block only one of them
  walks. `attention_prefill_nc_fa_masked_nonfinite_v` plants the values.
- **Fixed: the coopmat flash prefill, keys masked for a whole subgroup.** The
  direct-read arms of `attn_flash`, `attn_flash_warp`, `attn_flash_partial` and
  `attn_flash_reg` (every tile and `_bda` build) stage a 16-key V tile through
  shared memory (`attn_flash_vtile.glsl`) with zeros for keys at or past
  `kv_len` or past the causal end of all 16 rows of the subgroup, so they no
  longer read V past `kv_len`; a tile wholly past them is skipped. The `-DSTAGE`
  builds (f16 and dequant) zero the keys past the last row of the whole tile.
  `attention_prefill_flash_masked_nonfinite_v` plants the values, in f16 caches
  and in quantized ones (a non-finite block scale).
- **Fixed: the non-FA P·V, keys masked for a whole tile.** `attn_pv` and
  `attn_pv_warp` read and summed V up to `kv_len` rounded to 256. They now stage
  zeros for, and skip the 32-key blocks of, keys at or past `kv_len`, past the
  causal end of all 64 rows of the tile, or below the window base of all of them
  (`kv_len`, `pos` and `window` are new push constants).
  `attention_prefill_nonfa_masked_nonfinite_v` plants the values.
- **Left open: the coopmat prefill, a key masked for part of a tile.** P is a
  coopmat operand, so a key masked for some rows of a flash subgroup's 16 rows
  and live for others (in the flash `-DSTAGE` builds, of the whole tile; in
  `attn_pv`, of its 64-row tile, which includes a window edge inside the tile)
  still multiplies its V by P = 0 in the rows it is masked for. A non-finite V
  there makes those rows NaN although the reference computes them finite; the
  rows it is live for are non-finite in the reference too. The split-K partials
  hit the same span another way: a row with no live key in a split (its position
  before the split's start) gets p = exp(0) = 1 for every key of the split, and
  the combine's weight of 0 does not cancel a NaN. Closing it needs a per-row
  select in the P·V step, which coopmat does not give: a scalar P·V for the
  diagonal tile (not bit-identical to the coopmat sum), or a recompute of such a
  tile on a non-finite result.
- **Fixed: the Metal flash prefill** (2026-12-03; verified on the macOS CI
  runner — `cargo test (macOS / Metal)` ran
  `attention_prefill_flash_masked_nonfinite_v` green, so the shader compiled on
  a real device and all six cases passed: finite output within 5e-3 of the CPU
  backend with `inf`/`NaN` planted at the dead keys, and bit-identical output
  when finite values sit there). The f16 flash kernels (`attnflash_f16kv`,
  `attnflash2_f16kv_*` including the C=128 build) and the q8_0 one
  (`attnflash2_q8kv_*`) multiply every key of their KV block by P, and the keys
  no query row of the tile can read — past its newest key (the 16-row block, the
  8-key fragment, the clamped dequant tile) or below its window floor — now
  stage a V of zero: `flash_v_frag` in `attention.metal`, and the V staging loop
  of `attnflash2_q8kv_t` in `kv_cache.metal`. A non-finite V there no longer
  turns a row non-finite, and live keys keep their exact f16 bits through the
  staging, so live rows are unchanged. `flash_kv_rows_read` still bounds the
  rows that must exist — it is the K fragment loads (the score stage) that read
  them, before any mask applies — but they no longer need to be finite V.
  `attention_prefill_flash_masked_nonfinite_v`
  (`crates/infr-metal/tests/parity.rs`) plants an inf and a NaN V at those keys
  for every kernel (f16 caches; a non-finite block scale for q8_0), asserts the
  output is finite and matches the CPU reference, and asserts the output is
  bit-identical when the same rows hold different finite values.
- **Left open: a key the Metal flash kernels mask for PART of a tile.** The
  causal diagonal (live for the later rows of the 8-row tile) still multiplies
  its V by P = 0, exactly the coopmat case above. It is smaller than it reads: a
  key inside `[lo_min, abs_max]` is always a WRITTEN cache row
  (`abs_max <= pos + rows - 1 <= kv_len - 1`), never an unwritten or padded one,
  so it cannot re-open the exposure this entry reports — only a non-finite value
  in a row the model wrote. Closing it needs a per-row mask in the V fragment.
- **Owed to a Mac measurement: the scratch costs 512 B of threadgroup memory.**
  The hd128/256 coop prefill kernel goes from 8 KB to 8.5 KB, which may drop it
  from four threadgroups per core to three — the kernel was chosen on occupancy
  (the file's own note). Measure `infr bench` on a Mac; a 128 B per-threadgroup
  scratch is the alternative if it costs.
- **Untested instantiations of the changed body:** the hd64 and hd256 builds and
  `attnflash2_q8kv_hd64` share it and no test runs those compile-time shapes.
- **Left open, not changed: the Metal vector/decode family** (`attnvec_body` in
  `attention.metal`, `attnvec_q_body` in `kv_cache.metal`). Its 32-key block
  clamps to the newest key and masks in the softmax, so it reads the V of keys a
  window edge masks inside the block, and (for rows > 1) of keys after a row's
  own causal end: the same `0 × non-finite` exposure, on the decode path. A
  `pw == 0` skip on the V term is the shape of the fix.
- **Fixed: the rows-batched split-K pass** (`attn_partial_mrows_c256`, opt-in
  `INFR_MROWS_ATTN=1`). It sums one V stream into four rows' accumulators, so a
  key one row masks was read for it with p = 0. A row whose sum comes out
  non-finite is summed again with 0 in place of its masked keys' V, as in
  `attn_nc_fa`; bit-identical wherever V is finite.
  `attn_kv_split_mrows_masked_nonfinite_v` plants the values.
- **Not exposed:** the per-row split-K decode and small-batch kernels walk only
  each row's live keys: `attn_partial.comp` clamps the chunk to
  `[max(base, lo), qpos1)` and `attn_decode.comp` loops over `[j0, j1)` inside
  `[lo, kv_len)`. The CPU attention (`crates/infr-cpu/src/lib.rs`, `attend`)
  scores and sums only `[lo, abs]` per query row.

### B-FLASH-STAGE-32K — the staged flash builds' 32-row tile does not fit 32 KB of shared memory (2026-11-30)

**Kind:** defect, found by review, predates `B-MASKED-V-NAN`'s fix, not seen on
hardware. The opt-in `-DSTAGE` flash builds (`attn_flash_partial_stage_bm32`,
`attn_flash_partial_deq_*_bm32`, `attn_flash_warp_deq_*_bm32`, taken with
`attn_flash.stage` or `attn_flash.dequant`) hold 908 B of tile scratch per row
plus a 4096 B slab: 33152 B at `BM=32`, past the 32 KB a MoltenVK device offers.
The tile pick (`attention_prefill_flash`) sizes the tile with
`FLASH_SHARED_PER_ROW` (972, the default builds' need) and falls back to the
32-row tile without checking that it fits; the `use_flash` gate the constant's
doc used to name, and the recorder comment's "the transformer skips flash
entirely when even bm=32 won't fit", are not in the tree. So on such a device
the staged build is chosen and its pipeline would fail to create. Gate the flash
path on the tile it will take fitting, the staged builds on their own need, or
shrink the slab for the 32-row tile.

### B-MX550-SLOW-MODE — the MX550 drops into a slow mode under sustained prefill, default config included (2026-12-01)

**Kind:** device or driver behaviour, cause outside infr not pinned down; worked
around by the submit splitter, which bounds it. On the NVIDIA MX550 (TU117,
proprietary driver 620.73.04 with its GSP firmware on, 30 W power limit, runtime
D3 off, kernel 7.3.6), Qwen3-0.6B Q4_K_M, `INFR_DEV=Vulkan1`,
`infr bench -p 2048 -n 0` with
`--set kernels.vulkan.tune.gemm.kq_fma=true --set kernels.vulkan.tune.gemv.kq_fma=true`,
one forward of a process can run for 17.2 to 24.0 s of GPU busy time against 0.4
to 0.8 s, and the splitter arms. All runs were alternated under
`agent-lock perf`, on a release build of `f67c4ced` and a probe build of it:

- **Split-K, as on `main`, `-r 3`:** 10 of 15 processes.
- **The same with the partials buffer kept alive for the whole process**
  (probe): 3 of 3. So the per-forward `kq_splitk_part` allocation is not the
  trigger.
- **The same with `INFR_SUBMIT_DISPATCHES=16` from the start:** a slow rep in 3
  of 3 (the t/s are in `perf/devices/mx550.md`). So a long submit is not the
  trigger either.
- **One k slice** (`gemm.kq_fma_split_k = false`): 0 of 4 at `-r 3` but 3 of 3
  at `-r 6`. Split-K brings it on sooner; it does not cause it.
- **The default int8 path, pp2048:** 0 of 3 at `-r 3` and 0 of 3 at `-r 6`. One
  `-r 6` run stalled for 6.1 s; two short processes had opened the device during
  it, and the stall started about 5 s after the second exited.
- **The default int8 path, a deep fill:** it stalled in 7 of 7 processes:
  - The command: `infr bench -p 0 -n 512 -d 4096 -r 3` (and once `-n 16 -r 1`),
    whose fill runs in 128-row chunks.
  - Settings: the default config, or the same with `gemv.kq_fma` off as well.
    That leaves nothing fp32 in the run.
  - One chunk's forward was far slower than its neighbours (the figures are in
    `perf/devices/mx550.md`).
  - In the logged run the chunks after it took 1107, 491 and 326 ms before
    returning to normal.

  So the default config meets it on any long prompt; only the splitter keeps
  that bounded.

- **Decode at depth:** `-n 512 -d 4096 -r 3`, three processes each way, the row
  `nvidia-mx550-gemv-kq-fma` against `gemv.kq_fma` off. No slow rep, every
  spread 0.1 to 0.2%; the tg512 figures are in `perf/devices/mx550.md`, so the
  decode row is not what brings it on.

What the slow mode looks like:

- **Per dispatch** (a probe printing each dispatch's timestamps): a heavy
  dispatch takes a whole number of quanta. The attention figures are in
  `perf/devices/mx550.md`. kq_fma slices took 68.0, 135.5, 202.6 and 405.0 ms.
  On the int8 path the GEMMs took 16.4, 32.9, 49.7 and 100.5 ms, steps of about
  16.6 ms.
- **Light kernels keep their speed:** `splitk_reduce_kahan` at about 120 µs,
  `add`, `rmsnorm` and `silu_mul_fused`.
- **Timing:** in the one traced stall it started abruptly in the middle of a
  forward, held for about 6.5 s, then tailed off over a second or so.
- **`nvidia-smi` through it:**
  - The SM clock sits at 1785 to 1815 MHz with only the `reliability` clock
    event reason set (bit 0x400). Outside it, the clock is 1395 to 1500 MHz with
    `sw_power_cap`.
  - Power is about 29.5 W in both states. `hw_slowdown`, `hw_power_brake` and
    both thermal reasons stay off.
  - `dmon` memory utilisation is 72 to 73% against 26 to 27%, with SM at 100%.
  - `pmon` shows infr as the only process.
  - One stall happened at 68 to 71 °C, so it is not thermal.
  - The kernel log has no Xid or NVRM line in those windows.

So the GPU sits at its top clock with no throttle reason while heavy kernels
advance in fixed quanta and memory traffic triples. That looks like the device
time-slicing or stalling under its own power or firmware control, not like
anything infr records. infr opens one queue on one device, and no other thread
submits work to it when the model is resident.

- **Next:** each of these is a system change on the laptop, and the owner
  deferred all three (2026-12-01, no rush):
  - **GSP off, deferred:** the laptop runs the `nvidia-open` kernel modules,
    which always use the GSP firmware, so `NVreg_EnableGpuFirmware=0` needs the
    closed modules instead.
  - **NVK (B-MX550-NVK), deferred:** `vulkan-nouveau` is installed, but it runs
    only with the GPU bound to the `nouveau` kernel driver.
  - **A lower power limit, deferred:** `nvidia-smi -pl`, root.

  The same alternation then shows which of them, if any, removes the stall. The
  deep fill above is the quickest repro: it stalls within one process.

- **`gemm.kq_fma_split_k`** was first written to avoid this. One slice stalls
  too, so it does not fix the slow mode. It landed anyway, default on
  everywhere, as the one-slice variant behind its parameter for hardware where
  one slice wins (the owner's decision, 2026-12-01).
- **Risk elsewhere:** `gemm.kq_fma` was written for GCN (an RX 580 under RADV,
  PRs 105 to 107 and 112). Whether any other device shows a slow mode like this
  is not known; the RX 580 contributor's issue (#124) is the place to ask for an
  `infr bench -p 2048 -n 0 -r 6` with `gemm.kq_fma` on.

### B-MX550-NVK — run the MX550 under NVK, Mesa's NVIDIA driver (2026-11-30)

**Kind:** test run deferred by the owner ("We can visit nvk later", 2026-11-30;
deferred again on 2026-12-01, no rush, including as a test of
B-MX550-SLOW-MODE). It also needs the GPU unbound from `nvidia-open` and bound
to `nouveau`, a system change on the laptop. Worth it mainly for correctness:
NVK compiles shaders through Mesa's own compiler, not NVIDIA's, so the tolerance
harness on it is a third driver on the laptop beside ANV and the NVIDIA driver.
It also shows whether the NVIDIA driver's 21-instance limit (why `SharedVk`
exists) is NVIDIA's alone, and whether NVK lags this process's frees the way
RADV and ANV do (B-SHARED-VK-FOLLOWUPS, B-GUARD-POOLED, B-ANV-UMA-BUDGET-GUARD).
Speed figures from it say little: a 2 GB laptop card, and a gap would mostly
measure NVK. Not checked: whether NVK exposes `VK_EXT_memory_budget` and the
subgroup sizes infr's paths key on for TU117, and whether it reaches full
clocks; `infr devices` and `vulkaninfo` under it come first.

The laptop can switch without a reboot (checked 2026-11-30: `vulkan-nouveau`
26.3.1 and `linux-firmware-nvidia` installed, `nvidia_drm` with no users,
nouveau only blacklisted against autoload):
`sudo modprobe -r nvidia_drm nvidia_uvm nvidia_modeset nvidia && sudo modprobe nouveau`,
and back with
`sudo modprobe -r nouveau && sudo modprobe nvidia_drm && sudo modprobe nvidia_uvm`
(a reboot also restores the NVIDIA driver). Plan: with the MX550 idle, run
`gpu_tolerance`, `infr tune check` and a short bench beside the NVIDIA driver's
figures, then switch back.

### B-KV-PROBE-CHUNK — what the KV allocation-cost probe fix leaves open (2026-11-30)

**Kind:** follow-ups of the probe fix (`57665731`, `01061f9a`, `1483347a`,
merged on `main`); all four follow-ups remain open. On the RX 7900 XTX (AMD
Windows driver) `probe_kv_alloc_cost` previously measured
`KvAllocCost { small_step: 4, large_step: 65536, large_from: 2097152, overhead: 19136512 }`,
the same in three runs, while `kv_buffers_commit_no_more_than_their_price`
showed eight live KV buffers committing 0 to 256 KiB each past their size (the
orchestrator's runs, 2026-11-30): the 18.25 MiB is, on that evidence, memory the
driver sets up for a heap's first allocation, which each probe round paid
because it freed its allocation before the next. `dedicated_commit` now holds a
warm-up allocation for the whole measurement, counts an attempt only when its
rounds agree within `KV_COST_PROBE_SPREAD`, and takes the largest; the test now
also fails a price more than a slack past the commitment (planted: an 18 MiB
overhead added to the probe failed it on the MX550). On the Intel Xe and the
MX550 the fixed probe prices every tested size exactly.

- **The 305.94 GB refusal, confirmed:** at `323833ea` the refusal of
  `gpu_seam_lfm3_session_extends_past_the_window` on the XTX printed
  `overhead: 4133953536` (3.85 GiB per buffer) for that process's probe, against
  the steady 18.25 MiB the CLI measures there: something other than the probe's
  allocation in the process-wide usage during its rounds; another backend's
  allocations or a budget reading the driver refreshes lazily are equally
  likely. Rounds that all saw it would agree, so `dedicated_commit` now also
  refuses an attempt with a round past `KV_COST_PROBE_MAX_OVER` over the
  allocation's size (`probe_attempt_commit`, unit-tested). What landed, and why
  in every round, is not known.
- **On the XTX at `23ede5f8`:** `gpu_seam_lfm3_session_extends_past_the_window`
  and every `vram_limit` test passed (17 of 17, against 7 failing before the
  probe fix landed), every backend priced by
  `KvAllocCost { small_step: 4, large_step: 65536, large_from: 2097152, overhead: 196608 }`;
  `kv_buffers_commit_no_more_than_their_price` failed its upper bound, eight
  16-byte buffers committing 32 KiB and priced 1572992 B. The 192 KiB was that
  driver rounding the 64 KiB probe up to a 256 KiB page, read as a cost per
  allocation; `kv_alloc_cost_from` now takes the overhead as the least any probe
  committed past its size, and can split the classes just past a new probe a
  word past 32 KiB (`KV_PROBE_MID`), where it was measured and committed less
  than 64 KiB and that split prices the probes lower than the one at 2 MiB. At
  `9f7e52c4` on the XTX (2026-11-30) all three checks passed, with
  `KvAllocCost { small_step: 4, large_step: 262144, large_from: 32773, overhead: 4092 }`.
  A known small over-price there: the 4092-byte overhead is the 4-byte probe's
  rounding, so a buffer that commits exactly its size is priced that much past
  it (eight 4096-byte buffers at 65504 B against 32768 committed); it errs high
  and stays inside the test's slack.
- **A probe size that fails every attempt:** `kv_alloc_cost_from` drops just
  that probe, and a class with no measured probe takes its unmeasured guess. The
  overhead is the least over the probes that remain, so a missing probe can only
  raise it; a step from fewer probes can be finer than the device's, which
  under-prices sizes its class's lost probe would have caught. A lost
  `KV_PROBE_MID` keeps the split at 2 MiB. The retries and
  `KV_COST_PROBE_MAX_OVER` make a failed size likelier than the old median did,
  most of all on a server reload, where a dropped backend's frees can land in
  the rounds. Not measured how often.
- **The test's small-buffer slack is tight on a coarse driver:**
  `kv_buffers_commit_no_more_than_their_price` lets a small buffer be priced one
  `KV_PROBE_EXACT` past its commitment. On a driver whose small step is that
  size, a 16-byte buffer already uses nearly all of it, and the up to
  `KV_COST_PROBE_SPREAD` that taking the largest round adds to `overhead` could
  fail honest pricing. None of the Xe, the MX550 or the XTX has that step.

### B-NV-BACKEND-OPEN-COST — opening a backend takes a tenth of a 2 GB card (2026-11-30)

**Kind:** gap, measured, not attributed. Ranked above most small-card work, for
the standing goal of running any model on any hardware. On the NVIDIA MX550
(TU117, a 2 GiB card whose driver reports a 2.24 GiB device-local heap, driver
620.73.04, `INFR_DEV=Vulkan1`) opening one `VulkanBackend` raises the driver's
in-use figure from 352 MiB at idle (which matches `nvidia-smi`) to 557 MiB
before anything loads: about 205 MiB (the owner's scratch probe on 2026-11-30).
The GPU tests' settled readings with one reader backend open read 584712192
bytes (557.6 MiB) in every run of this slice. What the 205 MiB is has not been
looked at: the staging ring, scratch buffers, query pools and the pipeline cache
are the candidates. It matters twice on a small card: it comes out of every
run's room, and any test or tool that holds a second backend (a reader, a probe)
pays it again. The GPU tests now read a run's room on a backend opened for the
reading (`hostroom::opened_room`), so the cost is priced, not removed. What
would settle it: `vram()` before and after each allocation
`VulkanBackend::new_with` makes, on the MX550 and on a large card.

### B-FIRST-BLOCK-COST — the first activation and the first weight open whole blocks (2026-11-30)

**Kind:** gap, measured, not fixed; same ranking as B-NV-BACKEND-OPEN-COST. The
first 16 KiB activation opens a whole 256 MiB shared block (`pool::DEVICE_BLOCK`
in `infr-vulkan`'s `pool.rs`), and the first weight a 64 MiB BDA block
(`BDA_BLOCK_MIN`). Together that is 320 MiB, about a seventh of the MX550's 2.24
GiB heap, taken before a small model needs it; with the backend's own open cost
(B-NV-BACKEND-OPEN-COST) it is about a quarter. Measured on 2026-11-30 on the
MX550 with a scratch probe (`vram()` before and after each allocation): 557 MiB
in use after the backend opened, 621 MiB after 8 MiB of weights, 877 MiB after a
16 KiB activation. B-GUARD-POOLED declined pricing the activation reserve in
whole blocks on a 24 GB card; on a small card the question is the block size
itself, for example sizing the first block to what the session's reserve asks
for.

What it costs a real model (`infr bench --dev Vulkan1`, 2026-11-30, the same
MX550): Qwen3-1.7B Q4_K_M, a 1.1 GB file, logs "post-load vram in use: 1.59 GiB
of 2.24 GiB" and leaves 0.16 GiB allocatable, so it is refused at every context
(the smallest, 528 tokens at a 1024-row chunk, asks 0.58 GiB). Llama-3.2-1B
Q4_K_M, 0.77 GB, leaves 0.45 GiB free after its weights and clamps to 2048
tokens. Qwen3-0.6B Q4_K_M, 0.38 GB, reaches a 5120-token context. Not split into
this entry's blocks, the backend's open cost and the weights' own arena padding;
the runs only read the totals.

### B-MX550-FIT-SLACK — the pre-load fit leaves 34 MiB of a small card's room unused (2026-11-30)

**Kind:** finding, not fixed and not traced; a test fails on it, which this
slice left failing rather than skipping. On the MX550,
`seam::model::vram_limit_tests::tests::overflow_spills_the_minimum_when_nothing_fits`
fails with `1308 MiB of room: not a partial spill`. `half_minimum_room` stepped
the room up from 700 MiB to 1308 MiB before the pre-load fit
(`SeamModel::kv_fit_ctx_fmt`, q8_0) held half the minimum session context (662
tokens). At that room the session's own reading after the weights was 419495936
bytes, the whole 1024-token q8_0 cache committed 62390272 and left 357105664,
above the spill reserve of 345505792; so the cache went wholly to device memory
and nothing spilled. The fit therefore priced about 34 MiB more than the load
took (it admitted 662 tokens where the room held the cache of 1024 and the
reserve). The test assumes the fit and the load agree to within half the
minimum, which they do on the RX 7900 XTX. Not known: which term the fit
over-prices on this device (the arena floor `weight_arena_floor`, the upload
staging, or the backend's own allocations, B-NV-BACKEND-OPEN-COST). Look at
`SeamModel::preload_held` against the session's `room_after_weights` on the
MX550.

### B-MOE-RESERVE-GAPS — what the MoE expert budget still does not charge (2026-12-01)

**Kind:** coverage gaps, left by the change that made `moe_expert_budget` hold
back the model's activation reserve (`dense_act_reserve_at` at the session's
context and chunk, walking the `ubatch_candidates` ladder, `moe_resident_rung`)
instead of a fixed 2 GiB.

- **The arenas' block tails:** the paged fit and `moe_expert_budget` charge
  `POST_KV_DEVICE_RESERVE` and the upload staging kept after the load, but not
  the tails first-fit strands in the weight arena's blocks. The dense resident
  and streaming budgets do not charge them either; the runner's post-load
  re-clamp measures them, so a paged MoE session's context can still shrink a
  little after the load, and an explicit `--ctx` has only the alloc-time VRAM
  guard behind it.
- **The MoE term of `dense_act_reserve_at`** leaves out the int8 scale pools its
  own comment names, the bucket arrays (`bucket_rows`, `bucket_wts`, `inv_pos`,
  ids, weights) and the expert GEMM's row padding. A few percent of the term,
  inside `ACT_RESERVE_PAD`.
- **`moe_expert_budget`'s `None` arm** tests the resident weights, the upload
  staging, `POST_KV_DEVICE_RESERVE` and the cache without the activation
  reserve, so a session those fit and the reserve does not gets a budget of 0
  and pages at the floor slot count instead of the clear error.
- **The binder's pin path has no unit test.** `moe_resident_rung` is tested on
  its own; the pin and the re-read through it live in the Vulkan MoE binder,
  which needs a device, and the MX550 runs fit at the first rung.
- **A paged session stays at the session's chunk.** When no rung keeps the
  experts resident, a shorter chunk would still leave the pager more room, the
  trade the dense streaming sweep's pick makes. Not tried.
- **The re-clamp of a streamed session does not charge its layer-major stream.**
  Unverified, read in code. The post-load re-clamp also runs for a session that
  streams its dense layers (`be.dense_paged()`), where layer-major prefill is
  the default and the streaming budget held room for its residual stream. The
  re-clamp's walk charges that stream only when it is forced
  (`forced_layer_major_bytes`), so the cache could take its room. That is rare,
  since the re-clamp only shrinks, but it could bite with an explicit `--ctx`.
  Older than this change.
- **Not re-run on hardware:** Llama 4 Scout's pager placement on a 24 GB card,
  and ERNIE-4.5-21B-A3B Q4_K_M at a 32K context on the RX 9060 XT (16 GB), which
  paged every expert layer before the change; the Linux session was asked to
  re-check it.

### B-DECODE-ATTN-REPLAY-DEPTH — the one-head replay build of `attn_decode` is slow at depth on ANV (2026-12-02)

**Kind:** performance lead, located, not fixed. On the Intel Xe1 (Mesa 26.3.1
ANV) the replay's split-K pass 1, `attn_decode_dynac` (`attn_decode.comp` with
`-DUSE_PARAMS -DSELF_CHUNK`), is slower at depth than the static build of the
same source (`attn_decode`), at the same chunk plan and grid. The NVIDIA MX550's
two builds run level (the isolated probe below).

- **End to end.** Qwen3-0.6B Q4_K_M tg64, f16 KV, three alternated rounds under
  `agent-lock perf`: the static split at `c34d1e8c` (before the static path took
  the replay's lowering, `INFR_SEAM_NO_REPLAY=1`) against the replayed default
  at `440c828e`. The Xe1 figures are in `docs/perf/devices/xe1-anv.md` (the
  replay ahead at d4096) and the MX550's in `docs/perf/devices/mx550.md`; end to
  end the replay is ahead on that card.
- **Per op** (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`, both binaries, one run):
  the Xe1 figures are in `docs/perf/devices/xe1-anv.md`. `attn_decode.comp` did
  not change between the two trees, and the chunk is 512 rows for both
  (`attn_chunk::static_chunk` and the shader's self-chunk agree there).
- **Isolated**, one backend and one input, 28 layers' caches at Qwen3-0.6B's
  shape (16 query heads, 8 KV heads, hd 128), the two call paths alternated: the
  Xe1 figures, including the `attn_split.decode_gqa_heads` 2 case where the gap
  is gone, are in `docs/perf/devices/xe1-anv.md`. MX550 d4096 and d8192 level.

The two builds differ only in the `USE_PARAMS` and `SELF_CHUNK` arms. Under
`USE_PARAMS` a params buffer takes binding 3 and the outputs move to 4 to 6.
Under `SELF_CHUNK` the shader reads `kv_len` from that buffer and derives the
chunk and the live chunk count from it, so the divisor of the workgroup's
`(head, chunk)` split comes from a memory read instead of a push constant. The
replay's grid also comes from the prologue's indirect dispatch. Which of these
ANV compiles worse is not known: compare the two builds' ISA (`INTEL_DEBUG=cs`)
at the same shape. It still matters after `attn_split.decode_gqa_heads = 2`
became the global default in `82100dd7` (replacing the former
`intel-xe-lp-anv-integrated-decode-gqa2` row): every layer the grouped builds do
not cover still decodes through a one-head `SELF_CHUNK` build at depth. Head
dims 256 and 512, sliding-window layers and a heads-per-KV ratio no grouped
build divides (1, or an odd ratio; `gemm::attn_gqa_heads`) take `attn_decode`'s
own `_dynac` builds. Other head dims, a quantized KV cache and the bound-SSBO
dispatch take `attn_partial`'s (`attn_partial_dynac_bda`,
`attn_partial_dynac_q8_bda` and the like), not measured for the same gap
(B-DECODE-GQA-LEFT).

### B-REPLAY-ONLY-STATIC — a paged MoE model could run its one replay plan statically (2026-12-01)

**Kind:** performance lead, not built. A `Graph::replay_only` plan is refused on
a backend that will not replay it (`refuse_replay_only`), so a paged MoE model
builds a fresh graph per token. `execute_static` now lowers a graph the replay
could serve (`graph_decode_refusal` is `None`) in the replay's mode, at the
position read that execute. Such a plan would decode correctly there, without a
rebuild per token. Before lifting the refusal for those graphs, check that
nothing else in the static walk reads a baked position.

### B-E2B-GATE-BITS — `e2b_gate` claims bit identity with the unfused pair, untested (2026-12-01)

**Kind:** doc claim not verified. `Recorder::e2b_gate`'s doc says it is
bit-identical to a separate f32 `Linear` and `GatedAct`. Its shader reduces each
output over 64 threads in a shared-memory tree, while the f32 GEMV it replaces
(`linear_f32_mo`, `linear_f32r_*`) has its own reduction, so that is unlikely.
The replay and the static path's replay-mode walk now share the fusion
(`lower_e2b_gate`), so neither path depends on the claim. Test it or reword it.

### B-SMALL-CARD-COVERAGE — what the GPU tests skip on a 2 GB card (2026-11-30)

**Kind:** coverage gap. On the MX550 the tests that need Qwen3-1.7B or LFM3-1.7B
resident skip on `placement_room::resident_floor` (the weights, the upload
staging, `POST_KV_DEVICE_RESERVE` and `RESIDENT_LOAD_ALLOWANCE`, beside the
run's own backend; both models need 1.64 GB there, against an `alloc_room` of
1.36 GB read on a probe backend beside `cpu_backend`'s reader and 1.55 GB on one
opened alone; see the reconciliation below):
`gpu_seam_dense_stream_matches_resident_and_cpu`,
`gpu_seam_dense_stream_host_tier_matches_resident`,
`gpu_seam_dense_stream_prefill_matches_resident`,
`gpu_seam_dense_stream_prefill_layer_major_matches_chunk_major`, the Qwen3-1.7B
half of `gpu_seam_dense_stream_holding_every_block_replays`,
`gpu_seam_lfm3_decode_replays_from_one_recording`, `gpu_seam_tolerance_lfm3` and
`gpu_seam_resident_upload_releases_mapped_pages`. Their streamed legs are the
case a small card exists for, and they skip with the resident leg they compare
with. A streamed leg could be held to the CPU reference instead
(`gpu_seam_dense_stream_matches_resident_and_cpu` already compares with both),
priced by `paged_run_need`; not built, and whether a 200 MiB cache leg of
Qwen3-1.7B fits the MX550 was not measured. In `vram_limit_tests` every test at
`B12_ROOM` skips there (the card has under 1880 MiB free with the reader open),
as do the spilled-logits test (Qwen3-0.6B's trained window does not fit
resident) and, where their room is past what is free, the two streamed-spill
tests. The clamped-context sweeps (`clamped_sweeps`) run rooms up to 2600 and
3200 MiB, past what the card has free, and are not held to `device_holds`: a
room past it runs at the card's own room. Not changed, since they pass there.

The allowance is stated, not derived. What it was held against, on the MX550 on
2026-11-30, from two runs (not one reading): a backend opened alone read an
`alloc_room` of 1.55 GB, and a resident Qwen3-1.7B Q4_K_M run (1.107 GB file,
0.134 GB staging) read 0.16 GiB (0.17 GB) allocatable after its weights, so
about 0.14 GB of the load is neither the file's bytes nor the staging: slightly
more than `RESIDENT_LOAD_ALLOWANCE`. A model whose floor fits by less than that
can still be refused after its weights, as a failure, not a skip.

How the room figures reconcile. The driver reports a device-local heap of 2.24
GiB on the MX550 (the guard's refusal: "1.99 GiB budget (2.24 GiB device-local
minus 256 MiB headroom)"), not 2 GiB. With idle use at 352 MiB, one backend open
puts use at about 557 MiB, and `available` read on the reader was 1736 MiB (the
`device_holds` skip lines). `alloc_room` is `available` less the guard's
`GUARD_HEADROOM` (256 MiB) on the backend it is read on: on a probe opened
alone, 2.24 GiB less 352 MiB idle, about 205 MiB for the probe itself and 256
MiB is about 1481 MiB (1.55 GB, as read); on a probe beside the reader, a
further 205 MiB less, about 1276 MiB (1.34 GB against the 1.36 GB read, so the
second backend cost a little under 205 MiB there).

### B-LLAMA-BUILD-ALWAYS-DIRTY — `infr-llama` rebuilds on every cargo invocation (2026-11-30)

**Kind:** defect, found while running tests; not fixed (out of this slice).
`crates/infr-llama/build.rs` prints `cargo:rerun-if-changed` for
`<crate>/build.rs` of every crate in `REFERENCE_CRATES`, and four of the eight
(`infr-chat`, `infr-plat`, `infr-prof`, `infr-prof-rt`) have none. Cargo counts
a watched file that does not exist as changed (`cargo test -v` says: "Dirty
infr-llama ...: the file `crates/infr-chat/build.rs` is missing"), so the build
script reruns and `infr-llama` and every test binary of it recompile on every
`cargo` call, with nothing changed: 3 min 40 s to 3 min 47 s in release on the
Linux laptop each time. Fix: print the line only for a file that exists, or
watch the crate directory. Running a built test binary directly
(`target/release/build/infr-llama/<hash>/out/<test>-<hash>`, from the
`Executable` lines of `cargo test --no-run`) avoids the rebuild meanwhile.

### B-SYNTH-TMP-LEFTOVERS — a killed test leaves its synthetic GGUF in `/tmp` (2026-11-30)

**Kind:** defect, not fixed. `TempGguf` (`crates/infr-testkit/src/gguf.rs`)
removes its file on `Drop`, but a test process that is SIGKILLed (by the memory
guard, or a timeout) never drops it, and `/tmp/infr-synth-*.gguf` stays behind.
On 2026-11-30 there were 16, of 1.3 to 1.7 MiB each, mostly from the deepseek4
prefill and oracle tests (`seam/dsv4_emit/tests`), from runs killed between
00:59 and 01:02. `/tmp` is often a RAM-backed tmpfs, so they hold memory until
reboot. Options: a per-run directory under the target directory, or a sweep of
stale files at start. Meanwhile `TMPDIR` pointed at a disk directory keeps them
off the tmpfs (`std::env::temp_dir` reads it).

### B-PLE-SHAPE-CHECKS — the per-layer token table's width is not checked (2026-11-30)

**Kind:** defect, not fixed (found in review, not this change's to fix).
`build_per_layer_embd` (`crates/infr-llama/src/util.rs`) refuses a
`per_layer_token_embd.weight` with fewer rows than `token_embd.weight`, but
never checks its `ne[0]` against `n_embd_per_layer * n_layer`: a wrong width
silently gives a wrong `tok_embd_row_bytes` (`nbytes / rows`), and every gather
then reads rows at the wrong stride. A table of zero rows divides by zero at
that same `nbytes / rows`; the rows check refuses it whenever `token_embd` has
any rows, so it is reachable only with a zero `cfg.vocab`, which was not checked
for. Fix: refuse a width other than `n_embd_per_layer * n_layer`, and a zero row
count, at load, each with a synthetic-GGUF test like `per_layer_embd_tests`.

### B-BENCH-CPU-DEPTH — `infr bench --ngl 0` ignores `-d` for pp and `--pg` (2026-12-01)

**Kind:** defect, not fixed (found while measuring the bench workloads, not this
change's to fix). `cmd_bench_cpu` (`crates/infr-cli/src/main.rs`) calls
`SeamModel::bench` with `n_prompt` alone for prefill and with `p` alone for
`--pg`, so no depth is filled, while the result line still says `@ dD`: on
Qwen3-1.7B, `--ngl 0 -p 512 -d 1000000 --workload text` reported a pp512 at
d1000000 from a 52715-token text. Only the tg arm takes the depth (as its
prompt, `depth.max(1)`). Fix: warm the depth untimed and time the suffix, as
`bench_vulkan`'s `one_rep` does (the CPU resident would need a held KV across
the two calls, which `generate_dense_cpu_mode` does not keep today), with a test
that a pp at depth times only the suffix.

### B-BENCH-FED-DECODE-CHAIN — the `llama-bench` workload decodes unchained on a GPU (2026-12-01)

**Kind:** measurement gap, not fixed. `infr bench`'s default workload feeds its
decode fixed random ids (`RequestCtx::with_decode_feed`), and the chained decode
(`spec.decode_chain`, `Backend::execute_chain`) feeds each step the id the
device sampled, so `generate_dense_backend_bound` turns the chain off for a fed
decode (`can_chain`). The default tg figure therefore times one submit per step,
which `infr run` does not. On Qwen3-30B-A3B Q4_K_M on the RX 7900 XTX the chain
is worth +1.0% at tg64 d0 (`docs/perf/benchmarking.md`, "The workloads on an
MoE"), +2.6% on dense Qwen3-1.7B and +1.6% on Qwen3-8B; other devices and depth
were not measured. Fix, if the gap matters: a 64-slot fed-id ring the chained
replay reads at its position (as `Op::Sample` reads its uniform ring), written
by the host before each chain, so the embed gather takes the fed id instead of
the sampled one; it touches the graph's decode inputs and the Vulkan and Metal
replays.

### B-BENCH-ROUTING-READINGS — two readings of the old bench prompt's routing disagree (2026-11-30)

**Kind:** unexplained measurement, not investigated. On Qwen3-30B-A3B Q4_K_M
(CPU, 9950X3D, `INFR_MOE_COUNTS_DEBUG=1`, first 1024-row chunk), `infr bench`'s
old prompt (ids 0 to 99, repeating) re-measured on `97b7a379` had its hottest
expert take 668 to 1023 tokens with 44 to 93 experts in use, where the earlier
reading (`docs/perf/cpu.md`, "MoE expert GEMMs") had 1010 to 1023 in every layer
and about half the experts idle; the two readings were not reconciled. The
random ids the bench feeds now spread less than real text does (the hottest
expert above 900 of 1024 in 39 of 48 layers, against 330 to 834 on real text),
which is why `infr bench --workload text` exists. Not measured: the routing of
any other MoE model, of `llama-bench`'s own ids, and on the GPU backends (the
routing is the model's, so the same skew is expected there but was not read).

### B-NCFA-TEST-MESSAGES — `run_attn_nc_fa`'s failures do not name the shape (2026-12-01)

**Kind:** test diagnostics, not fixed. In `crates/infr-vulkan/src/recorder.rs`,
`run_attn_nc_fa`'s finiteness and nondeterminism asserts name only `q_len`,
`kv_len`, `hd` (and the ring), not `nh`, `nkv` or `window`, and its final
mismatch assert names no shape at all; the `println!` before it does. A failure
in `attention_prefill_nc_fa_matches_cpu` therefore has to be matched to its
shape through the printed lines. Fix: put the full shape and the backend's
`pv_unroll8` / `gqa_heads` in every assert message.

### B-UNNAMED-FLAKE — an unidentified flaky test (2026-11-29)

**Kind:** flaky test, not identified and not investigated. Twice on 2026-11-29,
on the Linux laptop (Intel RPL-U iGPU, NVIDIA MX550), one test failed once and
passed on every rerun, both times under heavy concurrent CPU load from an
`infr tune check` computing its CPU reference:

- once in `cargo nextest run --workspace --exclude infr-llama`, which fails fast
  and stopped at 1016 of 1325;
- once in
  `cargo nextest run -p infr-llama -E 'not test(cpu_kv_mainline_quants_coherent)'`
  (that test is now split into one `cpu_kv_<format>_coherent` test per format).

The test names were not captured: the output went to a pipe that kept only the
summary. Whether it was the same test both times is unknown; the first run's
crates include infr-server, so B-SERVER-PANIC-GAUGE-FLAKE is one candidate
there, but the second run was infr-llama's own tests. The likely class is a
timing- or watchdog-sensitive test that a loaded CPU pushes past a bound. Next
time, write the full output to a file and keep it, so the failing test's name
and message survive.

The first is probably B-SERVER-PANIC-GAUGE-FLAKE: the first failure was in the
same suite (`cargo nextest run --workspace --exclude infr-llama`), and on
2026-11-30 a run of that suite named
`infr-server tests::streaming_panic_is_reported_as_a_failure` failing once, then
passing 5 of 5 reruns alone. Not merged with that entry until a run names it.

### B-GREEDY-CHAIN-SPLITTER — the greedy check compares no chain on a device whose submit splitter arms (2026-11-30)

**Kind:** coverage gap, by design. The greedy check
(`infr_llama::tolerance::greedy::greedy`) now takes whether a run could chain
from the run's own backend: `GenStats::decode_chain_allowed`, the smallest
`Backend::max_decode_chain` the runner saw where it clamped a chain, carried to
`GreedyTail::chain_allowed`. Before, `device_chains` asked a fresh
`VulkanBackend`, which has measured nothing and so allows an unbounded chain,
while the run's backend had ratcheted its submit splitter cap
(`observe_forward`) and allowed a chain of 1; on the NVIDIA MX550 the gate then
failed with "took 0 of its 33 tokens from chained submits". Where the run allows
less than 2 the check now names the run under not-exercised, with the bound and
the splitter's cap (`chain_verdict`). The cost: on a device whose splitter
always arms during a generation, such as the MX550 on the gate's float
configurations (B-MX550-FLOAT-FORWARD), the chained decode is never compared
there. A chain that ran before the cap tightened mid-generation is reported in
that line, not judged. Closing the gap on such a device takes either a forward
fast enough not to arm the splitter (B-MX550-FLOAT-FORWARD), or a chain that
splits across submits. Also by design: the production generation now runs on
every device, since only the run can say whether it chains, so on a device that
does not chain the check makes one generation more per prompt and configuration
than before.

### B-MX550-FLOAT-FORWARD — the non-coopmat tier has no tiled K-quant GEMM without int8 dot or `gemm.kq_fma` (2026-11-30)

**Kind:** performance defect, cause found, not fixed. On the NVIDIA MX550
(TU117, no tensor cores, driver 620.73.04), one Qwen3-0.6B Q4_K_M forward on the
gate's float path (`gpu-float`, `gpu-kv-q8-float`) took seconds of GPU time and
armed the submit splitter. An `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1` profile on
2026-11-30 (release build of `485f7bce`, the float config given as a config
file): the figures are in `perf/devices/mx550.md`. Every prefill matmul was
`native_q4k` / `native_q6k`, the one-row GEMV, where the default path's
`native_gemm_dp4a_q4k` ran the tiled GEMM. So the slow forwards are prefills.

The cause is `adapter::nc_gemm_choice`, the non-coopmat tiled tier: with no f16
coopmat and `i8_dot` off, `Mmq` is out; `gemm.kq_fma` is off by default there;
`Fma` covers only float weights. So it returns `None` for Q4_K and Q6_K and the
Linear falls to the per-row GEMV. Decode has the same shape: with `mrow` and the
int8 kernels off there is no fast float decode GEMV unless `gemv.kq_fma` is on.

**Not only the MX550's float config.** That combination (no coopmat, no int8
dot, `gemm.kq_fma` off) is plan 20's reference tier: `device.i8_dot` off, and
`device.coopmat` off once its S7 flips. On every untested GPU, K-quant prefill
would then fall to the one-row GEMV, about 30 times slower in the profile above.
Plan 20's S2/S8 must rank `gemm.kq_fma` and `gemv.kq_fma` for accuracy before
those flips, and no flip lands while K-quant prefill would fall to the GEMV.

**With both on**, on the default config, three rounds alternated under
`agent-lock perf`
(`--set kernels.vulkan.tune.gemm.kq_fma=true --set kernels.vulkan.tune.gemv.kq_fma=true`
against no override): the figures are in `perf/devices/mx550.md`. In rounds 2
and 3 one pp2048 rep armed the submit splitter. **Accuracy with both on**,
`infr tune check --dev Vulkan1` on `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` (release
build of `909fa2f8`, 2026-11-30): both runs pass every row. On the `gpu`
configuration, the one users run, the fp32 tiles are far closer to the CPU
reference than the int8 path (prefill `kl_max` 0.0211 to 8.0e-06, `topk_cos_min`
0.99295 to 0.999995, decode `kl_max` 0.00359 to 8.3e-06). The float
configurations move by summation order only, both ways, at the 1e-7 level of
`kl`. `gpu-kv-q8-float` prefill moves away (`topk_cos_min` 0.989731 to 0.978804
against a 0.9479 bound, `logit_dev_max` 0.01677 to 0.02116) while its decode
moves closer (`kl_max` 0.00849 to 0.00532). With both on, the gate's float runs
chained their greedy decode (`not_exercised` empty), where the default build
named four float runs with a chain of 1. The tolerance-test suite itself was not
run with them.

**The splitter at pp2048:** the figures are in `perf/devices/mx550.md`; one of
the three pp2048 reps ran slow, past the splitter's danger threshold. That is
the device's slow mode (B-MX550-SLOW-MODE), which the default int8 path meets
too on a deep fill; the fp32 GEMM brings it on sooner, split or not.

**No row (2026-11-30).** With split-K off as well
(`gemm.kq_fma_split_k = false`, B-MX550-SLOW-MODE),
`infr tune check --dev Vulkan1` on six models, the default against both on:
Qwen3-0.6B, Llama-3.2-1B, Qwen3.5-0.8B and ERNIE-4.5-0.3B (Q4_K_M and F16) pass
every row, the `gpu` configuration closer on every changed check but Qwen3.5's
prefill `logit_dev_max` (0.01306 to 0.0139, bound 0.027); gemma-3-1b-it Q4_K_M
fails its `gpu` and `gpu-ub32` rows, "gpu prompt 1 prefill: KL 1.1933e0 at
position 13 over 5.2000e-1", mean KL 0.1081 over 0.027 and top-k cosine 0.604233
under 0.710600, against the default's 0.3724, 0.02006 and 0.8679, which pass.
Its float configurations pass with both on. That is the int8 mix of
B-KQ-FMA-GEMM-UNVERIFIED, now seen on the MX550 too, so no row takes
`gemm.kq_fma` there. `gemv.kq_fma` alone (decode only, prefill left on int8) is
on there since 2026-11-30 by the device row `nvidia-mx550-gemv-kq-fma`: the tg64
figures are in `perf/devices/mx550.md`, every row passing, the moved checks in
its evidence and the CHANGELOG. gemma-3's decode moves away with it whether or
not its other formats stay on int8: with every decode format off int8 its
`gpu-ub32` `topk_cos_min` read 0.953 against 0.946 with the row alone, and tg64
fell against the default in the same run, so that drift is the f32 GEMV's, not a
mix; the tuning table has no scope finer than a device, so the row cannot leave
gemma out.

### B-P2P-CROSS-DRIVER — dma-buf sharing across Vulkan drivers is refused; evidence for an upstream report (2026-11-30)

**Kind:** driver interop defect, worked around; not reported upstream.
`p2p_import` (`crates/infr-vulkan/src/p2p.rs`, `import_same_driver`) refuses an
export from a device on another Vulkan driver, so every multi-GPU transport
stages through host RAM on a mixed pair. Seen on the Linux laptop (Intel(R)
Graphics (RPL-U), Xe-LP, on Mesa ANV 26.3.1-arch1.3; NVIDIA GeForce MX550 on the
proprietary driver 620.73.04; kernel 7.3.6-arch1-1), with a 1 MiB dma-buf
export, a `p2p_import` on the other device (which succeeds, as does
`vkGetMemoryFdPropertiesKHR`), then a `copy_buffer` from the import, each
direction in its own process:

- **NVIDIA VRAM exported, ANV imports:** the copy loses the Intel device. ANV
  prints "intel: the execbuf ioctl keeps returning ENOMEM" and dumps the batch's
  BO list, the imported BO among them; the kernel log shows nothing.
- **ANV memory exported, NVIDIA imports:** no error, but the bytes read back
  wrong: 498265 of 1048576 differ, and the wrong ones read as zero.

The repro is `p2p_external_memory_probe`
(`crates/infr-vulkan/tests/interconnect_probe.rs`) with the refusal disabled. It
runs both directions in one process, so the second reports the Intel device
already lost; the per-direction results above came from a throwaway test that
ran one direction per process. Before the refusal,
`ep_matches_single_device_synthetic` lost the device the same way; with it, the
test passes there on the host-bounce transport, and `p2p_external_memory_probe`
asserts that every run on a mixed pair ends in the refusal at import.

What would let us lift it for a pair: both directions moving verified bytes
across repeated copies, in separate processes, on a named driver pair and
version, through `p2p_external_memory_probe`. Then an allow-list keyed on the
two driver ids (and a minimum version, if a fix lands in one) in place of
same-driver only. Same-driver pairs are still allowed to share memory, and are
verified only where the multi-GPU tests have run on them.

### B-SHARED-VK-FOLLOWUPS — loose ends of the shared `VkInstance` (2026-11-30)

**Kind:** review findings outside the shared-instance change; not fixed.

- The comment on `unsafe impl Send/Sync for VulkanShared` says the handles are
  safe "when accessed through our Mutexes"; the instance (`SharedVk`) is now
  shared with no mutex, so the comment no longer says why the impls are sound.
- With one instance for the process, whether a GPU that appears after it was
  created gets listed depends on the loader re-enumerating physical devices on
  that instance. Not checked on any driver.
- `many_backends_keep_their_device`
  (`crates/infr-vulkan/tests/many_backends.rs`) matches the device by name, not
  UUID, so two identical GPUs would pass as one.
- On RADV (Raphael iGPU, Mesa 25.3.5) the shared instance makes a small usage
  lag after a backend is dropped show up more often. RADV lagging this process's
  frees predates it (B-GUARD-POOLED; B-ANV-UMA-BUDGET-GUARD, "Back-to-back
  opens"), but linux-9060xt-infr's probe (2026-11-30) saw the dropped backend's
  52 MiB still counted at the next backend's first reading in 4 of 5 runs with
  the shared instance, gone 100 ms later, against one 4 MiB blip in 5 runs on
  `main`. That broke
  `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`, whose `fill_to`
  now settles the room it sizes on (`infr_testkit::settle::settled`). With it,
  the test passed 11 of 11 isolated runs there, and the settle saw a first
  reading 64 to 70 MiB below the settled room in 9 of them (linux-9060xt-infr,
  2026-11-30). The library does not settle: settling the budget once in
  `VulkanBackend::new_with` after a backend of the same device was dropped would
  cover every caller, where B-TOL-DROP-LAG's options cover only
  `tolerance::gate`; or leave it, since it fails toward less room.

### B-PROF-METAL-TAPE — Metal's decode tape is a profiling blind spot with no notice (2026-11-29)

**Kind:** gap, found by reading; not fixed, and not testable here (no Metal
device). Vulkan's decode replay now logs one warning and counts its replays into
the `INFR_PROF_OPS` exit report (`infr_core::prof::note_untimed_replay`, called
from `adapter::execute` and `execute_chain`). Metal's tape (`infr-metal`
`exec.rs`, `replay_tape`) says nothing: under `prof.metal_device_time=flush` a
replayed token is never walked op by op, so the device rows are a sample of the
one recorded token, as `docs/metal.md` says, but the run itself gives no sign.
Fix: call `infr_core::prof::note_untimed_replay` from both replay paths,
`replay_tape` (one replayed token) and `execute_graph_chain` (a chain of `n`,
counting `n`), when the device-time mode is `flush` (`counters` already disables
both), with wording that fits "attributed to one token" rather than "not timed",
and check it on a Mac.

### B-PROF-SWEEP-OUT — a mixed `compare --sweep` overwrites the last child's `prof.out` (2026-11-30)

**Kind:** defect, found by reading in review; not fixed, not reproduced (no
diffusion-gemma model was run). `infr compare` measures ordinary models through
`infr bench` children, which inherit `INFR_*` and the `--set` flags, so each
writes its own exit report to the same `prof.out`. `runs_a_model` in `infr-cli`
leaves `compare` unarmed for that reason, but `ModelBench::dg_infr` arms the
parent under `prof.ops` for its in-process diffusion-gemma run. In a `--sweep`
that mixes a diffusion-gemma model with ordinary ones, the parent is therefore
armed while children also write, and its `report()` at exit (`write_json` opens
the path with `File::create`) replaces the last child's profile with the
parent's. Mostly not new: before the exit-report arming, a parent with any timed
rows (the diffusion-gemma run's) already wrote the JSON over the children's.
Options: give each sweep child its own `prof.out` path (for example the
configured path with the model's short name added, passed through
`--set prof.out=…` in `bench_command`), or document that a mixed sweep's
`prof.out` holds the parent's report and profile the ordinary models in a
separate run.

### B-BARE-PRINT-CUT — the bare-print guard skips most of `infr-vulkan/src/lib.rs` (2026-11-30)

**Kind:** gap in a check, found by reading; not fixed.
`no_bare_print_outside_the_sanctioned_categories`
(`crates/infr-core/tests/no_bare_print.rs`, `scan_file`) cuts each file at its
first line starting with `#[cfg(test)]` and treats the rest as test output. In
`infr-vulkan/src/lib.rs` the first such line is the attribute on a test module
declaration among the `mod` lines at the top (`#[cfg(test)] mod kq_gemm_tests;`,
and `mod gemv_variant_tests;` beside it), so none of the file's production code
below them is scanned. Any other file that declares a test module before its
code has the same hole. Fix: cut only at a `#[cfg(test)]` followed by an inline
`mod … {` (or skip just the item an attribute covers), then count what the guard
newly reports.

### B-BRANCHES-IN-FLIGHT — branches in progress and who owns them (2026-11-29)

**Kind:** a record of work not yet on `main`, kept so none is forgotten. The
Windows orchestrator session does every final merge to `main`; the other
sessions push their own branches (owner's rule, 2026-11-29). Update this entry
when a branch lands or is dropped, and delete it when the list is empty.

On GitHub (`origin`):

- office-infr: `nvidia/greedy-chain-from-run` (the tolerance gate predicting
  decode chaining from a backend that has measured nothing, so it fails on the
  MX550 once the submit splitter turns chaining off), then `nvidia/budget` (the
  MX550's memory budget).
- linux-9060xt-infr: the RADV kernel microbenches (RX 9060 XT and Raphael).

Gaps left by branches that landed: `rdna4-linux/paged-moe-16gb` was not run on
the 24 GB RX 7900 XTX, only on the 16 GB RX 9060 XT it fixes.

### B-RDNA4-I8CM-LAYOUT — the int8 coopmat GEMMs on RDNA4: built, off by default, unverified on the AMD Windows driver (2026-11-30)

**Kind:** follow-up of a landed fix. "feat(vulkan): run the int8 coopmat GEMMs
on gfx12's layout" made the layout probe classify RDNA3's interleaved and
gfx12's blocked accumulator layouts and gave every int8 coopmat GEMM a `_gfx12`
build. Verified: op parity and the tolerance gate with the tier forced on, on
the RX 9060 XT under RADV 25.3.5; RDNA3's SPIR-V byte-identical; the RX 7900
XTX's probe still picking the RDNA3 layout under the AMD Windows driver.

Left open:

- **The AMD Windows driver on RDNA4** has not run the new probe or the `_gfx12`
  builds; no Windows RDNA4 box is running (windows-9060xt-infr stopped
  2026-11-29). The row `amd-proprietary-rdna4-i8cm-kq-off` keeps the K-quant
  tier off there until it has.

**Decided 2026-11-30: it stays off under RADV.** It is off by default on RDNA4
(the Q8_0 tier behind `INFR_I8_COOPMAT=1`, `gemm_i8cm_kq.enabled` off under
RADV), and the measurement gives no reason for a row turning it on. RX 9060 XT
(Vulkan0), Mesa RADV 25.3.5, `main` at `5ac0d13f`, Qwen3-1.7B Q4_K_M,
`INFR_DEV=Vulkan0 infr bench <model> -p 2048 -n 0 -r 10`; A the default, B
`INFR_I8_COOPMAT=1 INFR_TUNE=gemm_i8cm_kq.enabled=true` (B's log reads "int8
coopmat: accumulator fragment layout verified on this driver as gfx12 blocked");
order A B B A A B B A, each run started once the junction was below 50 °C (46–49
°C at each start), 1-min load 0.09–0.62, no other job (linux-9060xt-infr,
`~/infr-logs/i8cm-abba2`):

| Variant     | pp2048 t/s, the four runs      | Mean   |
| ----------- | ------------------------------ | ------ |
| A, i8cm off | 7896.1, 7885.1, 7880.3, 7881.4 | 7885.7 |
| B, i8cm on  | 7942.2, 7936.7, 7932.8, 7936.5 | 7937.1 |

B is +0.65% and higher in every pair. The junction read 64–68 °C after each run,
and sclk 2569–2583 MHz after the A runs against 2637–2642 MHz after the B runs,
about 2–3% higher. So the +0.65% cannot be told apart from a clock difference
between the arms, and at most about +0.7% does not earn a default-on row; it
stays off. The tolerance gate is not what holds it back: B-RDNA4-UNMEASURED's
`gpu_seam_tolerance` run with the tier forced on ("The int8 coopmat GEMMs' gfx12
builds") passed 13 of 14, the one failure a VRAM-budget refusal unrelated to the
tier. What would decide it: an A/B at pinned clocks, or many more pairs.

The earlier pp512 `-r 3` ABBA on the same build (`~/infr-logs/i8cm-abba`) is
superseded. It read sclk at only 1302–1519 MHz after each run, at a 1-min load
of 0.86–0.94, so it cannot separate clock ramping from the tier (see
`docs/perf/benchmarking.md`); in it B was slower in all four pairs, by about 7%
on average (A 6878.8, B 6380.2 t/s).

### B-AMDWIN-Q4K-GEMV — the float Q4_K decode GEMV runs far below bandwidth under the AMD Windows driver, on RDNA3 and RDNA4 alike (2026-11-29)

**Kind:** measured for one kernel; whether model decode pays it is not known,
and the fix is open.

**What the first table below measured (read 2026-11-30):** before `f895c2ed`,
`decode_gemv_bw`'s Q4_K columns all dispatched one kernel, `native_q4k_rm2_reg`,
whatever their labels said. `mode_tune` never set `gemv.variant` (default
`reg`), and `Recorder::linear_native_routed_at` tries SG, then `gemv.variant`,
then RM, while `native_sg_streamed_build_spv` builds SG for Q6_K only. So that
table's Q4_K "tree", RM and SG figures are one kernel (their spread run-to-run
noise), and its Q6_K figures are what they say. A model's Q4_K decode on a
device with an int8 dot may not run that kernel at all: `mmv_mw.decode_int8` and
`mmv_mw_choice` (`adapter.rs`) send large Q4_K layers to the int8
`linear_mmv_mrow` path, which the bench did not measure then (`kq_fma_gemv` in
`docs/perf/rdna4-amdwin/README.md` put it at 270 GB/s on the 9060 XT under that
driver, over a rotation small enough to be partly cached). Since `f895c2ed`
every column pins its route and asserts the kernel it built, and the int8 path
is its own column (item 1 below). On RDNA4 under RADV the row
`radv-rdna4-q4k-decode-float` turns Q4_K's int8 decode off, so model decode
there does run `native_q4k_rm2_reg`; the AMD Windows driver keeps int8.

For that kernel: The same `decode_gemv_bw` kernels reach a far smaller share of
each card's measured bandwidth (`bw_scan`, 2048 MiB) under the AMD Windows
driver than under RADV. SG8 figures in GB/s (means of 3 runs except the RADV
column, run 1), each as a share of that card's own `bw_scan` figure:

| Shape (Q4_K)            | RX 9060 XT, AMD Windows 2.0.416 | RX 9060 XT, RADV 25.3.5 | RX 7900 XTX, AMD Windows |
| ----------------------- | ------------------------------- | ----------------------- | ------------------------ |
| `bw_scan` peak          | 311.4 GB/s                      | about 304 GB/s          | 874.5 GB/s               |
| q in4096 out4096        | 129.3 (42%)                     | 249 (82%)               | 415.0 (47%)              |
| down-q4 in12288 out4096 | 95 (31%)                        | 271 (89%)               | 287.7 (33%)              |
| gate+up out24576        | 198.3 (64%)                     | 301 (99%)               | 495.3 (57%)              |
| Q6_K lm_head out151936  | 301 (97%)                       | 285 (94%)               | 674.0 (77%)              |

Sources: the 9060 XT AMD Windows column is `docs/perf/rdna4-amdwin/README.md`
(`main` at `d82a7611`); the RADV column is linux-9060xt-infr's run at `07f85355`
(run 1; runs 2 and 3 within 1 GB/s), whose Q4_K rows are the `reg` kernel that
the honest RADV run in item 1 puts at 249, 271 and 300 GB/s. Its "about 304
GB/s" peak was recorded with that run; the `bw_scan` of 2026-11-29 on the same
card and driver (item 1) read 304.4–313.3 GB/s, 308.6 on average, against which
its four rows are 81%, 88%, 98% and 92%. The XTX column was measured on the
Windows box on 2026-11-30 at `172803d2` under `agent-lock perf`, release,
`bw_scan` and `decode_gemv_bw` alternated three times (desktop apps open, no
other agent job). So the XTX under the AMD Windows driver lands where the 9060
XT does on that driver, not where RADV takes the 9060 XT: the gap is the Windows
driver's handling of these kernels on both architectures, not RDNA4-specific and
not the kernels' arithmetic. **The RDNA3 RADV column was measured on
2026-12-02** (this box's RX 7900 XTX, Mesa RADV 26.3.1, `decode_gemv_bw`, Q4K in
GB/s, `tree` against the best variant of that shape): q 493/528 (`v.reg`, +7%),
k/v 508/468 (`v.wg128`, −8% — `tree` wins there), qkv-fused 585/609 (`v.sg`,
+4%), o 463/502 (`v.sg`, +8%), gate+up 721/789 (`RM2`, +9%), down 595/628
(`v.reg`, +6%). Q6_K there is the int8 kernel's shape: `i8` wins `lm_head`
861/671 (+28%), o-q6 547/494 (+11%) and down-q6 701/636 (+10%), while the SG
variants fall to 342–588, and the float `v.*` variants are absent for Q6_K
except `v.sg` (530 on o-q6, 630 on down-q6). `mmv_mw.decode_int8@q4_k` is on
under RADV RDNA3, which is what the table's default rule reports.

llama.cpp (checkout `5676dfbe0`, its Vulkan backend and issues, read 2026-11-30)
has no mat-vec choice specific to this driver: its Windows-driver checks are
miscompile workarounds and driver-version gates elsewhere. Its AMD decode is
integer-dot (q8_1) for every K-quant but Q6_K at k ≥ 2048, with a workgroup of
one subgroup pinned to the driver's width (`requiredSubgroupSize`, full
subgroups) and a `subgroupAdd` reduction. Reports in its issues and discussions
put the RX 7900 XTX at roughly 73% of its spec bandwidth in tg128 under the
Windows driver, so the driver can run decode near the memory limit. Its
discussion #21043 measured `rm_kq` 2 → 1 as +12.9% decode on AMDVLK and +1% on
RADV (not merged). Our `native_q4k` kernel differs from theirs: one lane owns a
whole sub-block, two lanes fetch each qs byte, the activations are read as 32
scalar loads into a `float v[32]` array, the loops are not unrolled, and the
pipeline does not pin its subgroup width. Our guess, not tested: the Windows
compiler handles that array and those loops worse.

To do, in order:

1. **Done 2026-11-30: the bench is honest.** Every `decode_gemv_bw` column pins
   its route and asserts the kernel it built, and the int8 decode path is its
   own column. On the RX 7900 XTX under the AMD Windows driver, `172803d2` plus
   that change, 3 runs under `agent-lock perf` (owner away, no other job), the
   Q4_K means in GB/s against a `bw_scan` of 874.5:

   | Shape   | tree | RM4 | `reg` (default) | `dbuf` | int8 |
   | ------- | ---- | --- | --------------- | ------ | ---- |
   | q       | 407  | 481 | 399             | 452    | 543  |
   | k/v     | 334  | 303 | 315             | 348    | 369  |
   | qkv-fus | 443  | 517 | 442             | 540    | 586  |
   | o       | 412  | 477 | 404             | 455    | 538  |
   | gate+up | 492  | 682 | 497             | 661    | 779  |
   | down-q4 | 198  | 601 | 292             | 539    | 703  |

   A decode profile of Qwen3-1.7B Q4_K_M on the same card
   (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 infr bench -p 0 -n 64 -r 3`, 464.8
   t/s) ran every GEMV on the int8 `native_mmv_mrow_*` kernels, so on a device
   with an int8 dot model decode does not pay the float gap. The float default
   (`reg`) is at or near the bottom of the float kernels at every shape, and RM4
   (bit identical to tree) or `dbuf` beat it by up to 2x: that matters wherever
   decode has no int8 path, which includes plan 20's reference tier
   (`device.i8_dot` off). Choosing the float default per device is plan 20 S2/S8
   work (rank by accuracy first, then speed), and needs the same columns under
   RADV on both AMD cards: the RX 9060 XT's are below; the RX 7900 XTX's are
   still owed.

   **The same columns under RADV, RX 9060 XT.**
   `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --locked --test decode_gemv_bw -- --ignored --nocapture --test-threads=1`
   at `main` `5ac0d13f` (the honest bench is `f895c2ed`), device "AMD Radeon RX
   9060 XT (RADV GFX1200)", Mesa 25.3.5, 3 runs back to back with no other job,
   1-min load 0.72–0.89 and junction 48–59 °C at the runs' starts
   (linux-9060xt-infr, `~/infr-logs/gemv-honest`). Means of 3 in GB/s, with the
   range where the runs spread by more than 3 GB/s; `-` is a column with no
   build for that dtype. `bw_scan` (2048 MiB, the same card and driver, 3 runs
   on 2026-11-29 at a 1-min load of 4.68, `~/infr-logs/ubench/Vulkan0`) peaked
   at 308.2, 313.3 and 304.4 GB/s, 308.6 on average.

   | Shape   | tree          | RM2 | RM4 | SG2           | SG4 | SG8 | `reg` | `sg` | `dbuf`        | `wg128` | int8          |
   | ------- | ------------- | --- | --- | ------------- | --- | --- | ----- | ---- | ------------- | ------- | ------------- |
   | q       | 252           | 259 | 224 | -             | -   | -   | 249   | 250  | 233 (229–236) | 254     | 232           |
   | k/v     | 180           | 189 | 163 | -             | -   | -   | 188   | 189  | 170 (168–173) | 169     | 141 (138–147) |
   | qkv-fus | 268           | 271 | 254 | -             | -   | -   | 266   | 266  | 254           | 269     | 249 (246–253) |
   | o       | 253           | 259 | 223 | -             | -   | -   | 249   | 250  | 232 (229–236) | 255     | 233           |
   | gate+up | 300           | 302 | 295 | -             | -   | -   | 300   | 300  | 294           | 300     | 297           |
   | down-q4 | 251           | 281 | 250 | -             | -   | -   | 271   | 271  | 266           | 279     | 279           |
   | down-q6 | 189           | 186 | 181 | 177           | 169 | 157 | -     | 186  | -             | -       | 285           |
   | v-q6    | 154           | 151 | 139 | 141           | 124 | 98  | -     | 155  | -             | -       | 168 (163–170) |
   | v2k-q6  | 146           | 133 | 132 | 140 (138–143) | 133 | 117 | -     | 134  | -             | -       | 171 (168–173) |
   | o2k-q6  | 173           | 161 | 160 | 159           | 149 | 131 | -     | 162  | -             | -       | 195           |
   | o-q6    | 182           | 177 | 173 | 171           | 165 | 152 | -     | 177  | -             | -       | 245 (242–250) |
   | lm_head | 278           | 284 | 294 | 279           | 294 | 286 | -     | 283  | -             | -       | 303           |
   | q-iq4   | 205           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | k/v-iq4 | 163           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | qkv-iq4 | 213 (198–220) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | o-iq4   | 174 (144–192) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | g+u-iq4 | 147 (141–153) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | dn-iq4  | 137           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |

   Q4_K under RADV is near bandwidth, and its ranking is the reverse of the AMD
   Windows driver's:

   - The best float column is at 84–98% of the 308.6 GB/s peak on every Q4_K
     shape but k/v (2 MiB, 61%). RM2 (bit identical to tree) is the fastest
     float column on every Q4_K shape but k/v, where it ties `sg` (189.3 each):
     1–5% over tree, +12% on down-q4 (281 against 251), and 0.5–4% over the
     `reg` default.
   - The int8 column is slower than RM2 on every Q4_K shape, by 1% on down-q4 to
     25% on k/v (141 against 189); against tree it is slower on all but down-q4,
     by 22% on k/v. RM4 is the slowest float column on q, k/v, o and down-q4; on
     qkv-fus and gate+up `dbuf` is lower, by 0.3 and 1.7 GB/s. On the RX 7900
     XTX under the AMD Windows driver above, int8 was the fastest column on
     every shape and RM4 beat `reg` two-fold on down-q4 (601 against 292).
   - So the best decode kernel is per driver: plan 20 S2/S8's per-device
     ranking, not one default.

   A decode profile on the same card and build
   (`INFR_DEV=Vulkan0 INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 infr bench Qwen3-1.7B-Q4_K_M -p 0 -n 64 -r 1`,
   one profiled run, tg64 123.8 t/s with `INFR_PROF_OPS=1` on, load and
   temperature not recorded) runs every Q4_K and Q6_K decode GEMV on the int8
   mrow kernels. Its per-op report (400.3 ms device total) has
   `native_mmv_mrow_q4k_m4` at 32.80%, `native_mmv_mrow_q4k_m4_res` at 11.97%,
   `native_mmv_mrow_q6k_m4` at 14.47% and `native_mmv_mrow_q6k_m4_res` at 9.31%,
   and `quant_q8` at 6.48%. So on this card Q4_K decode takes the int8 path,
   which the bench puts below float RM2. The bench's int8 column accepts any
   `native_mmv_mrow_q4k*` build (the `mmv_*` knobs choose the suffix), so
   whether it ran the `_m4` build the model runs is not in its log.

   Open candidate: a device row choosing the float Q4_K decode path (RM2) for
   RDNA4 under RADV. It is not bit identical to the int8 path, so it needs the
   tolerance gate, and an end-to-end decode A/B, alternated, at a length that
   does not leave the clocks ramping (`docs/perf/benchmarking.md`; tg64 at 124
   t/s is about half a second).

   Q6_K under RADV: already the default. The int8 column wins every Q6_K shape,
   +9% (v-q6, lm_head) to +51% (down-q6) over tree, and Q6_K decode already
   takes `native_mmv_mrow_q6k_m4`. The subgroup builds (the SG2, SG4 and SG8
   columns) lose to tree on every Q6_K shape but lm_head, by up to 36% (SG8 on
   v-q6, 98 against 154); on lm_head all three beat tree (SG2 279, SG4 294, SG8
   286, against 278) but not int8 (303). The `sg` column is a different kernel,
   a `gemv.variant` build, and beats tree on v-q6 (155 against 154) and lm_head
   (283 against 278). That matters only where Q6_K decode takes the float path,
   as in plan 20's reference tier. IQ4_XS is B-IQ4XS-DECODE-GEMV.

2. **Pin the GEMV's subgroup width** (full wave64) on `AMD_PROPRIETARY`, as
   llama.cpp does everywhere; a width knob in `decode_gemv_bw` settles it.
3. **Fewer rows per workgroup on `AMD_PROPRIETARY`** (`gemv.variant` none, RM
   1), per #21043; a tuning row, measured with the honest bench.
4. **Kernel hygiene** in `dqblk`/`dqsub`: `[[unroll]]`, vec4 activation loads,
   both nibbles of a qs word in one lane. Compiler statistics (registers,
   scratch) through `VK_KHR_pipeline_executable_properties` if this driver
   exposes it, or Radeon GPU Analyzer, then the bench. Bit-identical only if the
   summation order stays.
5. **llama.cpp's lane mapping** (16 lanes a superblock, subgroup reduce):
   changes the summation order, so it goes through the tolerance harness.
6. **Tighten the bench's int8 assertion.** `decode_gemv_bw`'s int8 column
   accepts any `native_mmv_mrow_q4k*` build (`Col::runs` matches the stem), so
   it does not assert that it ran the `_m4` build model decode uses. Make it
   name the build the model's `mmv_*` choice would take.

### B-IQ4XS-DECODE-GEMV — IQ4_XS decode has one GEMV build, well below Q4_K's under RADV (2026-11-30)

**Kind:** measured, not investigated; the fix is open. In the RADV
`decode_gemv_bw` run in B-AMDWIN-Q4K-GEMV (RX 9060 XT, Mesa 25.3.5, `main` at
`5ac0d13f`, 3 runs), IQ4_XS has only its tree build (`native_iq4xs`): no RM, SG,
`gemv.variant` or int8 column. IQ4_XS is not on the int8 decode set
(`adapter::mmv_int8_decode_dtypes`, not even under `INFR_MMV_MW=1`), so a
model's IQ4_XS decode runs a float kernel. Its tree means against Q4_K's tree on
the same shapes, GB/s of weight bytes:

| Shape   | IQ4_XS tree   | Q4_K tree | IQ4_XS against Q4_K |
| ------- | ------------- | --------- | ------------------- |
| q       | 205           | 252       | −19%                |
| k/v     | 163           | 180       | −9%                 |
| qkv-fus | 213 (198–220) | 268       | −21%                |
| o       | 174 (144–192) | 253       | −31%                |
| gate+up | 147 (141–153) | 300       | −51%                |
| down    | 137           | 251       | −45%                |

The gap is largest on the large shapes: on gate+up and down Q4_K's tree is at
81–97% of the 308.6 GB/s `bw_scan` peak and IQ4_XS's under half of it. Not
measured: which kernel a model's IQ4_XS decode takes in a profile, and the same
rows under the AMD Windows driver. Candidates, each measured with the bench: an
RM2 build for IQ4_XS (bit identical to tree, as RM is for Q4_K and Q6_K); IQ4_XS
on the int8 decode set, whose `native_mmv_mrow_iq4xs*` builds exist for ordinary
prefill but have no `_res` build, and which changes the result and so needs the
tolerance gate.

### B-RADV-RDNA4-FLASH — RADV's flash prefill dispatch on the RX 9060 XT takes about 40% longer than the AMD Windows driver's on the same kernel source (2026-11-30)

**Kind:** measured gap, cause not investigated. With the row
`radv-rdna4-flash-bm32` RDNA4 under RADV runs `attn_flash_warp_bm32`, the kernel
the AMD Windows driver already ran there (it reports 32 KiB of shared memory),
and still takes about 40% longer per dispatch on the same source. The figures
are in `perf/devices/rx9060xt-radv.md` and `perf/devices/rx9060xt-amdwin.md`.
The prefill GEMM is within about 6% across the two drivers. That is the reverse
of the Q4_K decode GEMV result (B-AMDWIN-Q4K-GEMV), where RADV is the faster
driver.

First step: compare `attn_flash_warp_bm32`'s pipeline statistics (VGPRs,
scratch, occupancy) as each compiler builds it. Under RADV through
`VK_KHR_pipeline_executable_properties`, or `RADV_DEBUG=shaders` / `ACO_DEBUG`;
on the AMD side through Radeon GPU Analyzer. A register or occupancy difference
there would point at the change to try; equal statistics would send the search
to memory access and scheduling instead.

**RADV half done 2026-12-01** (`perf/vulkan-long-context.md`, "Flash prefill at
depth: what limits the kernel"; build `440c828e`, Qwen3-1.7B pp512):
`RADV_DEBUG=shaderstats` gives `attn_flash_warp_bm32` 256 VGPRs (69 before
scheduling), 128 SGPRs, no spills, 4 subgroups per SIMD and 1880 instructions
(816 VALU, 191 VMEM). Read as an inference: its 31 KiB of shared memory holds
the WGP to 4 subgroups per SIMD, and ACO then takes all 256 VGPRs. The knobs are
not the lever (the figures are in `perf/devices/rx9060xt-radv.md`). Still to do:
the same statistics from Radeon GPU Analyzer for the AMD Windows driver. The
first in-kernel change, skipping the O rescale for blocks where no row's max
moved (CHANGELOG), is measured in `perf/devices/rx9060xt-radv.md`; the read of
llama.cpp's `flash_attn_cm1_flip` in the same doc lists the larger candidates (Q
and O in registers, no workgroup barriers in the key loop).

### B-TOL-FLASH-SPLITK — no tolerance-gate run reaches the split-K flash prefill (2026-11-30)

**Kind:** coverage gap, found by reading; the one-split half is not confirmed by
a kernel list. The coopmat flash prefill splits the keys only from
`attn_flash.min_kv` (4096) keys: `AttnSplit::count`
(`crates/infr-vulkan/src/tuning/mod.rs`) returns one split when `kv < min_kv`,
or when the grid is already `full_wg` (1024) workgroups. The gate's prompts are
at most 185 tokens (`gate::PROMPTS`; 180 for the synthetic models), so every
gate run prefills at one split, and the split-K partials and their
`attn_flash_combine` merge over 2 to 8 splits, which Qwen3-1.7B takes at d8192
and beyond, are held only by op tests (the CPU check at a forced four splits,
and `attn_flash_warp_bm32_matches_bm64_bitwise` against the other tile).

Read from `adapter.rs` (`flash_geom`), a prefill chunk takes the flash tier at
64 or more rows with hd 128, a causal mask, the standard scale, f16 coopmat and
a cache that covers the 64-key padded read. ERNIE-4.5-0.3B and Qwen3-0.6B have
hd 128 (their GGUF `attention.key_length`), so their long prompt (182 to 185
tokens) on the `gpu` and `gpu-float*` configurations (one default chunk) should
take `attn_flash_warp`, or `attn_flash_warp_bm32` where a row forces it, as
`docs/gpu-tolerance.md` says. `gpu-ub32` (32-row chunks under 8192 keys) does
not. The kernel lists printed by the 2026-11-30 run on the RX 9060 XT under RADV
(`gpu_seam_tolerance_float_runs_build_no_int8_kernel`,
`..._moe_decode_float_reaches_moe_models_only`,
`..._nocoopmat_runs_build_no_coopmat_gemm`) show no `attn_flash*`, but each of
those tests runs prompt 1 (36 tokens) for 4 steps, below the 64-row floor, so
they neither show nor contradict the long prompt's path.

To do:

1. Confirm the one-split path on the card: a `gpu_seam_tolerance_qwen3` run with
   `INFR_TOL_ROWS=1 INFR_TOL_PROMPTS=2` (the long prompt only) prints each
   configuration's kernel list.
2. Give the gate a split-K flash case: a forced configuration that pins
   `attn_flash.splits` (2 and 8) on the long prompt, scored against the same
   rows, reaches the partial-and-combine path at the gate's lengths without a
   4096-token prompt. A prompt past 4096 tokens would test the policy itself, at
   the cost of a much longer CPU reference.

### B-BENCH-DEPTH-REFILL — `infr bench -d` refills the depth on every rep, the warm rep too (2026-11-30)

**Kind:** behaviour that surprised us, not a bug; a cheaper bench is an option,
not needed. `SeamModel::bench_vulkan`'s `one_rep` resets the cache and refills
`depth` rows on every rep, and the discarded warm rep at the measured shape is
one more `one_rep`, so `-r R` fills the depth R + 1 times. Each timed rep starts
from the same state, so the figures are right; only the wall time grows.
Confirmed on the Raphael iGPU under RADV (linux-9060xt-infr, `main` at
`4d1ec6f5`, Qwen3-1.7B Q4_K_M, `-p 512 -n 0 -d 8192`, two alternated pairs):
`-r 1` took 210.5 and 211.0 s, `-r 2` 315.7 and 316.3 s, one rep about 105 s.
This was the "missing half" of a 32K Raphael cell's wall time under the AMD
Windows driver (about 41 minutes against about 21 from the per-op costs). Worth
changing only if deep cells are run often: fill once, then snapshot or truncate
the cache back to `depth` between reps.

### B-ENVROWS-DEAD — `infr_core::tier::EnvRows` has no caller (2026-11-29)

**Kind:** finding, not fixed (out of S13b's scope).

`tier::EnvRows` (the default-plus-clamp table for the old `INFR_MOE_SMALL_M` and
`INFR_CANVAS_CHUNK_N` knobs) is used only by its own tests: the Vulkan backend
reads `moe.small_m` and `attn_canvas.chunks` from its resolved tuning, whose
parameter ranges replaced the clamp, and S13b removed the config fields its docs
say callers pass (`kernels.vulkan.moe_small_m`). Its module docs and
`EnvRows::clamped`'s doc still describe that caller. Verified by grep on the
S13b tree: no use outside `crates/infr-core/src/tier.rs`. Delete it with its
tests, or say why it should stay, in a slice that touches `tier.rs`.

### B-LONG-CONTEXT-PRIORITY — long-context performance is a priority: infr should serve coding agents (owner, 2026-11-29)

**Kind:** priority, agreed with the owner; the work itself is spread over the
entries named below. Coding agents send the longest contexts (tens of thousands
of tokens of code, tool output and history, growing turn by turn), so the
numbers that matter are prefill at 32K to 128K tokens, decode at that depth, and
the time to the first token of each new turn. Every figure this repo records
today is short-context (B63).

**What matters most, in the owner's words:** "low latency input processing (fast
prefill) and then good performing decode on output". So the first target is
prefill throughput at depth, the time an agent waits before any output, and the
second is decode throughput at that depth; both are measured and optimized
together, prefill first.

**Next after plan 21 (owner, 2026-11-30):** once the CPU cache blocking of plan
21 is finished, attention at depth is the next focus. B-LONG-CONTEXT-AUDIT has
what is measured and read so far; the first step is the llama.cpp comparison at
32K (step 1 below). The deep-context tolerance check is built
(`gpu_deep_tolerance_*`, `docs/gpu-tolerance.md`, "At depth"; what it leaves is
B-DEEP-TOLERANCE-GAPS), so every attention change can be held to the accuracy
rules at 16K.

In order:

1. **Measure first (B63).** Per model that fits on the RX 7900 XTX, and on the
   iGPU and CPU where it fits: pp at 8K, 32K and the model's longest practical
   context, tg at those depths, and an `INFR_PROF_OPS` per-op profile at depth,
   against llama.cpp on the same GGUF and device, under `agent-lock perf`. The
   profile, not the throughput, says which ops degrade with depth. **RX 9060 XT
   done 2026-12-01** (`perf/vulkan-long-context.md`):
   - Prefill against llama.cpp on Qwen3-1.7B, Qwen3-8B and gemma-3-4b loses at
     both depths. ERNIE-4.5-21B-A3B, re-measured like for like on `440c828e`
     (resident at d32768, random-id decode), is in the same place. The figures
     are in `perf/devices/rx9060xt-radv.md`, which points at
     `perf/vulkan-long-context.md`.
   - Decode on the dense models is level or ahead at d0 and within about 3%
     deeper, except in one place:
     - Qwen3-8B at d32768, −33.5%: `attn_decode` at the bandwidth in
       `perf/devices/rx9060xt-radv.md`, likely its 4 query heads per KV head
       each reading K/V. Grouping them (`attn_split.decode_gqa_heads`) gained at
       that cell on the RX 7900 XTX and on the 9060 XT under RADV (the figures
       are in `perf/vulkan-long-context.md`). No row was added on the 9060 XT:
       it loses elsewhere (B-DECODE-GQA-LEFT).
   - At d32768 the coopmat flash kernel (`attn_flash_warp_bm32`) is 76 to 85% of
     prefill on the two Qwen3 models, at about 12 TFLOP/s where llama.cpp's
     attention runs at least 1.9 and an estimated 2.7 to 3.6 times faster (cf.
     B-RADV-RDNA4-FLASH).
   - gemma's global layers take the non-flash path.

   **Raphael under RADV done 2026-12-01** (Qwen3-1.7B; same doc). infr prefilled
   in its 128-row iGPU chunk, `llama-bench` in 512-row chunks. The depth rows
   and the per-op shares are in `perf/vulkan-long-context.md`. The RX 7900 XTX
   and the CPU are not measured here.

2. **Attention at depth.** B15 (`attn_decode` loses on gemma above d16384), B7
   (decode at depth: the design still open), the split-K and flash prefill
   policies at long `kv_len`, and B108 on the CPU (the whole KV prefix converted
   per layer per token). **Started 2026-12-01 on the RX 9060 XT**
   (`perf/vulkan-long-context.md`, "Flash prefill at depth: what limits the
   kernel"):
   - The flash split count and tile are not the lever (the figures are in
     `perf/devices/rx9060xt-radv.md`); the time is inside
     `attn_flash_warp_bm32`, which RADV runs at 4 subgroups per SIMD with all
     256 VGPRs (B-RADV-RDNA4-FLASH).
   - On Raphael, `attn_nc_fa_hd128` at d8192 takes the same time in 128-row and
     512-row chunks, so the kernel, not the chunk height, is the gap there.
   - Done: the shared-memory flash kernels skip the O rescale and its barrier
     for a key block where no row's max moved. Same bits; the speed-up is in
     `perf/devices/rx9060xt-radv.md`.
   - Next, from the read of llama.cpp's `flash_attn_cm1_flip`: subgroups that
     own their rows with Q and O in registers, Q in registers alone, and, for
     the flash prefill, one K/V read shared by a KV group's query heads (decode
     already has it: `attn_split.decode_gqa_heads`).
3. **Turn-to-turn reuse.** An agent resends the same growing prefix, so KV
   prefix reuse across requests in `infr serve` decides the time to first token:
   check what is reused today, how far it reaches, and what breaks it.
   **Appending to a long KV cache must be fast** (owner, 2026-11-29): when a
   context is already long and more input arrives, the cost should be the new
   tokens' prefill only (their attention over the cached prefix), never a
   recompute, re-upload, re-quantization or copy of the cached prefix. Measure
   the append cost against the prefix length (e.g. 1K new tokens on 8K, 32K and
   longer prefixes) and find any step that scales with the whole cache.
4. **Memory.** The KV cache at long context (formats, the q8/q4 V variants'
   accuracy rows, plan 15's disk tier, plan 05's streaming) so the longest
   context fits the device.

Accuracy rules still apply: a long-context speedup is held to the tolerance gate
and to the deep-context tolerance tests (`-E 'test(gpu_deep_tolerance)'`).

### B-LONG-CONTEXT-AUDIT — what grows with depth on the Vulkan prefill-at-depth path (2026-11-30)

**Kind:** findings from a read-only audit of the path a prefill chunk takes onto
a long KV cache (prompt continuation and `infr bench -d`), for
B-LONG-CONTEXT-PRIORITY items 2 and 3. Nothing was run; each item says how sure
it is. Ranked by likely effect on long-context wall time. The deep-context
tolerance check measures what this costs in accuracy: B-DEEP-TOLERANCE-GAPS has
the distances that grow with depth (Qwen3 on the q8 cache above all),
B-DEEP-IGPU-FLOAT the iGPU's deep-prompt NaN (the AMD Windows driver's `tanh`,
not attention).

1. **A quantized KV cache is dequantized in full on every chunk, in every layer
   (read, certain).** In `adapter.rs` `lower_op`'s attention arm, a Q8_0 side
   takes the f16 prepass whenever `rows > 1` (`deq_k`/`deq_v`), and the scratch
   (`kvdeq_k`/`kvdeq_v`, `deq_rows`) covers the whole cached prefix up to
   `kv_len`. Other quant formats do the same unless the coopmat-only
   `flash_dequant` path takes them; the non-coopmat `nc_fa` kernel reads f16
   only, so it always pays. Appending N rows to a cache of depth D therefore
   costs work in D every chunk, so a long prompt's total grows as D²/ubatch:
   exactly the re-quantization of the cached prefix the owner ruled out for
   appends. Auto Q8 KV (`kv_auto_q8`) turns on precisely when a long context
   does not fit in f16. Fix direction: attention kernels that read the quant
   cache directly (as `flash_dequant` does for coopmat), or a persistent f16
   shadow of the prefix updated only for new rows where memory allows; either is
   held to the tolerance gate at depth. **Measured 2026-11-30, smaller than this
   item's rank implied** (same runs as item 3): with a Q8_0 cache,
   `dequant_q8_f16` is 1.2 to 1.5% of the device time of one 512-row chunk at
   d8192 and d32768 on the RX 7900 XTX (about 115 µs a dispatch at d32768, two
   per layer), and pp512 was no slower than with f16 KV. It grows with depth and
   with the number of chunks, so it matters more for long prompts cut into small
   chunks (an iGPU's 128-row ubatch, serve's parallel cap) than here; attention
   (item 3) dominates first.
2. **`attn_nc_fa` has no split over the KV length (read, certain; cost likely,
   not profiled).** The non-coopmat flash prefill (`recorder.rs`
   `attention_prefill_nc_fa`, `shaders/attn_nc_fa.comp`) launches
   `ceil(rows/32) × nh` workgroups, each walking its whole causal prefix in
   64-key blocks; every 32-row tile re-reads the whole K/V prefix, and q-heads
   sharing a KV head read it separately. It is 78.7% of prefill at d8192 and
   94.1% at d32768 on Raphael, at an estimated 109 GFLOP/s (its FLOP formula
   over the profiled time, not a measurement). Its shared memory sits just under
   a 32 KiB limit, which caps occupancy. A split-K form (partials plus the
   existing combine, as the coopmat flash path does) and GQA-shared K/V tiles
   are the candidates; measured on Raphael and the RX 580-class devices plan 20
   sends to the reference tier. **Split-K not built; GQA-shared tiles built, no
   gain (2026-11-30).** The rate above is `attn_nc_fa`'s own, falling with
   depth: one `INFR_PROF_OPS` profile per depth
   (`INFR_DEV=Vulkan1 INFR_PROF_OPS=1 infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d D -r 1`,
   `main` at 07f85355, Raphael under RADV, Mesa 25.3.5, the iGPU's 128-row
   ubatch, nh 16 / nkv 8 / hd 128, each depth profiled once) put
   `attn_nc_fa_hd128` at 80.1% of device time at d8192 (112 dispatches × 75.6
   ms); the d32768 share and rate are in `perf/vulkan-long-context.md`. That is
   about 117 GFLOP/s at d8192 by `4 · rows · kv · hd · nh`, about 21% of an
   estimated 563 GFLOP/s peak. At that ubatch the grid is 4 tiles × 16 heads =
   64 workgroups, 32 for each of Raphael's 2 CUs, many more than either holds at
   once, so there is no occupancy shortfall for a K split to fill, and split-K
   was not built. GQA-shared tiles are now the tuning parameter
   `attn_nc_fa.gqa_heads` (1, 2 or 4; default 1): a workgroup takes 2 or 4 heads
   of one KV group, 16 or 8 rows each (8 or 4 at head dim 512), so each staged
   K/V block serves that many heads (`_g2`/`_g4` builds, bit-identical to the
   one-head tiles, `attention_prefill_nc_fa_gqa_is_bit_identical`). Neither
   device gained from them at 512 rows:
   - Raphael (RADV, Mesa 25.3.5), `attention_prefill_nc_fa_bench`, 3 alternated
     runs per value: within about 1% of the one-head tiles at every cell
     (Qwen3-1.7B shape 243.6 / 245.7 / 246.2 ms at d8192 and 993 / 1002 / 1002
     ms at d32768 for 1 / 2 / 4; Qwen3-8B shape 2010 / 2006 / 2023 ms at d32768;
     about 136 GFLOP/s over live keys, 24% of the estimated peak).
   - RX 9060 XT (RDNA4, RADV, Mesa 25.3.5), where `nc_fa` would run on RDNA4
     without its coopmat path, as evidence only:
     `INFR_DEV=Vulkan0 INFR_TUNE=attn_nc_fa.gqa_heads=G cargo test -p infr-vulkan --release --lib -- --ignored --exact recorder::tests::attention_prefill_nc_fa_bench --nocapture`,
     6 rounds per value in rotating order (1 2 4, 4 1 2, 2 4 1, twice), each
     round's cell the median of 5 dispatches (3 at d32768). Medians of the six
     rounds, ms, G = 1 / 2 / 4, range over the rounds in brackets: Qwen3-1.7B
     shape d512 0.64 [0.59–0.82] / 0.66 [0.59–0.75] / 0.61 [0.58–0.67], d8192
     14.41 [13.98–18.22] / 14.27 [14.01–18.29] / 14.41 [13.99–16.35], d32768
     65.44 [63.02–75.16] / 64.09 [62.25–75.22] / 66.53 [62.83–75.32]; Qwen3-8B
     shape d512 1.13 [1.13–1.46] / 1.13 [1.10–1.34] / 1.18 [1.14–1.34], d8192
     27.73 [27.19–36.09] / 27.05 [26.82–32.28] / 28.07 [26.94–31.16], d32768
     104.39 [103.36–145.99] / 102.27 [100.76–116.19] / 104.43 [100.58–108.48];
     windowed Gemma shape (hd 256, window 1024) d512 0.95 / 0.95 / 0.92, d8192
     3.10 / 3.08 / 3.09, d32768 3.13 / 3.15 / 3.15. Every median is within about
     4% of G = 1 and inside G = 1's range; an earlier 3-run pass that showed 10
     to 17% gains was noise.

   So the kernel is not bound by its K/V reads; the lever is inside the tile
   (fewer shared-memory reads per FMA, occupancy under the 32 KiB shared limit).
   The tiles land at `gqa_heads = 1` under the keep-kernels rule (AGENTS.md).
   Four more devices were measured the same way (the bench above; ms G = 1 / 2 /
   4, the mean over rounds of each run's median; bit identity, `matches_cpu` and
   the cut test passed on each):

   - **Intel Xe1** (i7-1355U, Mesa ANV 26.3.1, the office laptop; four rounds
     rotated): Qwen3-1.7B shape d512 4.94 / 4.45 / 4.49 (G = 1's range 4.25 to
     6.26, so not trusted), d8192 93.00 / 92.08 / 92.02, d32768 378.02 / 374.61
     / 374.91; the nh 32/8 shape d32768 744.96 / 738.64 / 739.36; the windowed
     Gemma shape flat. About +1% at depth.
   - **NVIDIA MX550** (TU117, driver 620.73.04; four rounds rotated): Qwen3-1.7B
     shape d512 1.64 / 1.35 / 1.30, d8192 36.13 (one first-run outlier of 47.36
     dropped) / 35.62 / 35.60, d32768 146.60 / 144.61 / 144.75; the nh 32/8
     shape d512 2.81 / 2.91 / 2.72, d8192 69.47 / 69.58 / 70.68 (G = 4's range
     clear of G = 1's), d32768 284.03 / 286.57 / 287.50; the windowed Gemma
     shape d512 2.90 / 2.64 / 2.80, flat at depth.
   - **RX 7900 XTX and Raphael iGPU under the AMD Windows driver** (this box,
     three rounds, G order 1 2 4 / 4 2 1 / 1 2 4): every XTX cell within about
     3% of G = 1 and inside its spread (Qwen3-1.7B shape d32768 25.31 / 25.58 /
     25.78); on the iGPU G > 1 is 0.5 to 0.9% slower with ranges that do not
     overlap (Qwen3-1.7B shape d32768 976.37 / 981.71 / 981.26).

   Under the depth rule as revised (a change that matches at depth and is faster
   shallow is taken), the MX550's G = 2 (+21% at d512 on the Qwen3-1.7B shape,
   matching at depth) and Xe1's G = 2 were row candidates, so each got an
   end-to-end A/B. Neither won, so neither device gets a row; nor do the two AMD
   Windows devices or RADV. The A/B:
   `infr bench <gguf> --dev D -p 512 -n 0 -d DEPTH -r REPS` (pp512) and
   `-p 0 -n 64` (tg64), with `INFR_TUNE=attn_nc_fa.gqa_heads=G`, G = 1 and 2 in
   three rounds ordered 1 2 / 2 1 / 1 2. Each model ran under its own
   `agent-lock perf` lock, with no other agent jobs. It used a release build of
   main from 2026-11-30 carrying the tiles as they landed. The figures are t/s:
   the mean of the three rounds' results, then G = 2 against G = 1, with each
   value's range over the rounds in brackets.

   - **Intel Xe1** (Vulkan0, i7-1355U, Mesa ANV 26.3.1; 128-row prefill chunks;
     pp reps 3 / 2 / 1 at d0 / d8192 / d32768, tg reps 3 / 2):
     - Qwen3-1.7B (16/8 heads): the cells are in `perf/devices/xe1-anv.md`.
     - gemma-3-1b and Qwen3-4B: the cells are in `perf/vulkan-long-context.md`.

     So the 32/8 model loses at depth, and no model wins shallow outside the
     noise.

   - **NVIDIA MX550** (Vulkan1, TU117, driver 620.73.04). Qwen3-1.7B does not
     fit its 2.24 GiB, so Qwen3-0.6B and gemma-3-1b at depths each fits: the
     cells are in `perf/vulkan-long-context.md`.

     The microbench's shallow gain does not reach the end-to-end rate.

3. **On the AMD Windows driver the coopmat flash prefill is held to its 32-row
   tile (read, certain; cost not measured).** `attention_prefill_flash` picks
   `bm` 64 only when its shared memory fits, and that driver reports
   `max_shared_memory` 32768 on the RX 9060 XT too, so `attn_flash_warp_bm32`
   runs even at 1024-row chunks (81.8% of pp512 at d32768 there), reusing each
   K/V tile over half as many rows. A 64-row tile that fits 32 KiB, or a
   different staging split, was the candidate; compare with RADV's limit on the
   same card first. **Declined 2026-11-30:** on the RX 9060 XT under RADV, which
   allows both tiles, the 64-row tile was about 10% slower than the 32-row one
   in the flash kernel at d8192 and d32768 (Qwen3-1.7B pp512,
   `attn_flash.force_bm32` against the default, 3 alternated pairs,
   linux-9060xt-infr). So a 64-row tile in 32 KiB (output kept in the coopmat
   accumulators, about 25 KB, bit-identical by design) was not built. The row
   `radv-rdna4-flash-bm32` now makes the 32-row tile RADV's default on RDNA4
   (CHANGELOG). Not measured: the test-only `attn_flash_reg` BR64 build against
   bm32. **Measured 2026-11-30** on the RX 7900 XTX under that driver
   (Qwen3-1.7B Q4_K_M, `infr bench -p 512 -n 0 -d D -r 2`, `INFR_PROF_OPS=1`,
   f16 and Q8_0 KV alternated twice under `agent-lock perf`); its share of
   device time and pp512 at both depths are in
   `perf/devices/rx7900xtx-amdwin.md`. So on this card the 32-row flash tile is
   the long-context prefill cost, and the lever this list ranks first in effect.
   **Taken 2026-12-04 on the RX 7900 XTX:** plan 27's accumulator-O build
   (`attn_flash_own_bm32`, 18,816 B of shared against the 32-row
   `attn_flash_warp_bm32`'s 31,104) is on there through the row
   `amd-proprietary-rdna3-flash-row-own`: 18.4 → 12.9 ms a flash dispatch and
   Qwen3-1.7B pp512 at d32768 926.5 → 1288.8 t/s
   (`perf/vulkan-long-context.md`). The RX 9060 XT under this driver is
   unmeasured.
4. **The coopmat `nonfa` tier materializes the whole score matrix per chunk
   (read, certain; cost likely).** For hd ≠ 128 (gemma, qwen35) and windowed
   layers, `attention_prefill_nonfa` computes `[mpad × kv_pad]` scores including
   keys outside the causal or window range (masked only in softmax), writes and
   rereads them in f16, and allocates a larger tile (`nonfa_s`) each chunk. A
   window layer on a full-context cache therefore pays for the whole depth. A
   flash kernel for hd 256, or limiting the QK pass to the window, is the
   candidate.
5. **The submit splitter caps a reset-prone device's learned rate (read, likely;
   modest).** In `work.rs`, `max_prior_gain` bounds a learned rate to a multiple
   of the prior, so Raphael's `nc_fa` estimate stays far above its measured cost
   and a d32K chunk is cut into more submits than its budget needs; the
   attention FLOP tag also ignores the sliding window, so window layers' piece
   counts grow with depth while their work does not. Inside the timed figures
   already, and not part of the extra fill wall time that B-BENCH-DEPTH-REFILL
   explains.
6. **Fixed host work per chunk (read, certain; small).** The runner rebuilds and
   compiles the graph and re-records the forward per chunk, allocates its
   internal buffers fresh with a zero-fill submit and wait, and blocks at the
   end; milliseconds per chunk, visible on a discrete GPU at small ubatch
   (serve's parallel cap) more than on an iGPU. At `max_new == 0` the decode
   replay plan is still built after prefill.

No correctness defect was found on this path: chunk positions, RoPE offsets, the
causal end and window masks at chunk boundaries, and ring-cache clamping were
read and agree. Not read: the `attn_flash_warp*`, `attn_partial*` and combine
kernel internals, the KV store kernels, serve's prefix reuse, the pager paths,
and Metal and CPU.

### B-IMAGE-VIDEO-GEN — image and video generation: considered, deferred (owner, 2026-11-30)

**Kind:** considered and deferred, by the owner's decision. Not started.

**What it would need.** Modern image and video generators (Flux, SD3, and
Wan-style video models) are diffusion transformers, built from the same blocks
as an LLM: GEMMs, attention, norms, SiLU/GELU and RoPE-style positions, over
GGML-style quantized weights, with a text encoder that is itself a small
transformer. What differs:

- **No decode and no KV cache.** A generation runs the whole latent through the
  network for 20 to 50 denoising steps, each like one large prefill. So it is
  compute-bound GEMM and attention work, and infr's decode GEMVs, KV formats,
  paging and append path do not apply.
- **Very long non-causal attention.** A 1024x1024 image is about 4K patches, and
  a few seconds of video is hundreds of thousands of tokens across space and
  time, with full (not causal) masks.
- **New parts:** conv2d/conv3d kernels for the VAE (and older UNet models),
  schedulers and samplers, classifier-free guidance (about twice the batch), new
  model formats, image and video I/O, and a new server API.

**Why deferred.** It is a different product from infr's current priorities: LLM
serving for coding agents (B-LONG-CONTEXT-PRIORITY) and plan 20's reference
kernels. Most of what those build would not serve it, and it would take effort
from them. Its accuracy rule also needs a reference infr does not have:
llama.cpp does not generate images, so stable-diffusion.cpp (or diffusers) would
be the oracle, with a new image tolerance harness. Output that looks right is
not evidence here. Video is harder still, and practical only once the streaming
and long-attention work matures.

**What carries over:** the prefill GEMMs (int8 and coopmat), flash attention at
long sequence lengths, the quantized weight formats, and the diffusion-gemma
canvas path (`AttnMask::Canvas`, its bidirectional `[lo, kv_len)` attention and
step loop).

**When to pick it up:** after the long-context work and plan 20 have landed,
write a plan under `docs/plan/` for one recent image model people run (a Flux or
SD3.5 variant), with stable-diffusion.cpp as the reference. Its first slice
would be the VAE conv kernels and the denoising loop through the seam, so it
runs on CPU, Vulkan and Metal with a CPU reference. Video only after image
generation is solid.

### B-UNTESTED-HW-KERNELS — research kernels and math paths for hardware we do not have (asked by the owner, 2026-11-29)

**Kind:** research, then deferred work. Not started; to be picked up after plan
20's reference path is fully implemented (its S12), so every new fast path has a
reference to be ranked against.

Survey which kernels and math paths infr does not support yet for hardware no
maintainer has: what each vendor's Vulkan driver exposes and what llama.cpp
(`ref/llama.cpp`) and other engines use there. **First priority: NVIDIA and
Intel discrete GPUs** (the owner's example). Candidates to check, none read or
measured yet: NVIDIA (tensor-core coopmat shapes, `VK_NV_cooperative_matrix2`,
int8 dot on Turing and later; the `nvidia-rtx2080ti` fixture has no gate run),
Intel Arc / Xe-HPG and Xe2 (XMX through coopmat, the `intel-arc-a770-anv`
fixture), AMD RDNA4 WMMA and fp8, CDNA (B-NVSHAPE-AMD-NOT-HERE), Apple through
MoltenVK, mobile GPUs (Adreno, Mali), and data types the backend lacks on any
device (fp8, bf16 coopmat, native int4). For each: the capability check, the
kernel or tile it would take, its accuracy class, and how a user with that
hardware would test it (`infr tune check`, a tolerance row, a contributor row in
`crates/infr-vulkan/src/tuning/table.toml`).

The aim is fast kernels ready for testing by users with that hardware, or for us
once we have it: each lands behind a tuning parameter that is off by default, so
the reference stays the default on that device until a row with gate evidence
turns it on.

### B-RDNA4-NEW-MATH — use RDNA4's new math on the RX 9060 XT (2026-12-01)

**Tag:** vulkan · amd · **Assigned:** the Linux RX 9060 XT session, after its
attention-at-depth measurement (B-LONG-CONTEXT-AUDIT step 1). **Kind:** queued
work, owner decision 2026-12-01.

RDNA4 adds math RDNA3 lacks (the card reports `VK_EXT_shader_float8` with FP8
cooperative matrices, native bf16 cooperative matrices, and faster matrix units
per CU), and almost none of it is in use. In order:

1. **The int8 cooperative-matrix K-quant tier** (`gemm_i8cm_kq`, its gfx12
   build): measured on RADV at +0.65% and left off (B-RDNA4-I8CM-LAYOUT). Re-
   measure at depth (pp512 at d0, d8192 and d32768) and on the deep tolerance
   check, and decide by the depth rule. Also find why on RADV the `gpu` (Int8)
   prefill gives exactly the `gpu-float` figures in the deep check: whether any
   int8 prefill kernel runs on RDNA4 there. Under the AMD Windows driver the
   tier has never run (B-RDNA4-UNMEASURED below); that needs a Windows RDNA4
   box.
2. **The bf16 cooperative-matrix GEMM** (`INFR_BF16_COOPMAT`, the `-DBF16CM`
   build of `native_gemm_warp`): never validated on RDNA4 hardware. Correctness
   first (its parity tests), then speed against the f16-operand path on bf16
   models.
3. **FP8 kernels** (`VK_EXT_shader_float8`, FP8 cooperative matrices): build
   kernels that use them, so they can be tested on this hardware (owner,
   2026-12-01). Start with the most promising site (an FP8 cooperative-matrix
   prefill GEMM with FP8 activations, or an FP8 KV-cache format with its
   attention read), each behind its own tuning parameter and off by default,
   with correctness tests, speed at depth and shallow, and accuracy against the
   CPU reference on the short and deep checks. FP8 is a new data type: plan 23
   gives it its own class. **Scoped 2026-12-06:** the FP8-activation prefill
   GEMM already exists: `gemm_f8cm.enabled` (`native_gemm_f8cm_q8_0`, plus its
   `-DUSE_CM2` and `-DPREPACK` builds) quantizes the activations to E4M3 per row
   through `quant_f8_row` and multiplies on FP8 cooperative matrices; what it
   lacks is validation and measurement on the card. The FP8 KV cache does not
   exist, and it is a multi-slice plan, not a kernel: a new `DType` variant in
   `infr-core`, `parse_kv_dtype` (`INFR_KV_TYPE_K` / `INFR_KV_TYPE_V`) accepting
   it, the KV store path writing E4M3, the CPU reference attention over it so
   the seam and the tolerance harness have something to score against, and the
   Vulkan attention reads (dequant prepass or in-flash decode, decode and
   prefill). Write it as a plan under `docs/plan/` before any kernel.

Each lands under the keep-kernels rule: a correct kernel behind its tuning
parameter, on by default only where it wins.

### B-RDNA4-UNMEASURED — what is still unmeasured on an RDNA4 card now that it has its own bucket (2026-11-29)

**Tag:** vulkan · amd · **Blocked on:** gate runs on the RX 9060 XT

RDNA4 resolves as `DeviceArch::AmdRdna4` (`caps::device_architecture`, keyed on
`VK_EXT_shader_float8`). A driver too old to advertise that extension still
classifies an RDNA4 card as `AmdRdna3`, as upstream does. Three rows in
`crates/infr-vulkan/src/tuning/table.toml` name `AmdRdna4`:
`amd-proprietary-rdna4-i8cm-kq-off`, which keeps the int8 coopmat K-quant GEMM
off under the AMD proprietary driver; `radv-rdna4-flash-bm32`, which holds the
coopmat flash prefill to its 32-row tile under RADV (B-RADV-RDNA4-FLASH); and
`radv-rdna4-q4k-decode-float`, which takes Q4_K decode off the int8 GEMV under
RADV (measured on the RX 9060 XT, `CHANGELOG.md`). Otherwise an RDNA4 card gets
the generic defaults, except that under the AMD proprietary driver (Windows and
amdgpu-pro) the driver-wide row `amd-proprietary-split-k` still applies: it
matches on vendor and driver only, was measured on an RX 7900 XTX, and stays as
plan 20 decides until it is measured on RDNA4.

The int8 coopmat accumulator layout probe found the gfx12 layout on the RX 9060
XT under Mesa RADV 25.3.5: component `i` of lane `l` holds row `8*(l>>4) + i`,
where RDNA3 holds row `2*i + (l>>4)`. The AMD Windows driver 2.0.416 refused the
old probe, which assumed RDNA3's layout, at the same element ((1,0) read back as
129, expected 17). The int8 coopmat GEMMs now have a `_gfx12` build per kernel
that the probe's result selects (`caps::I8cmLayout`), so the probe arms the tier
on RDNA4; it stays off by default there, under RADV because a measurement put it
at +0.65% (B-RDNA4-I8CM-LAYOUT), under the AMD Windows driver because it has not
run there. An RDNA4 card whose driver predates `VK_EXT_shader_float8` classifies
as `AmdRdna3`, so under the AMD proprietary driver `amd-proprietary-i8cm-kq`
would turn the K-quant GEMM on for it, in the gfx12 build.

What is confirmed: the RX 9060 XT advertises `VK_EXT_shader_float8` with
`shaderFloat8` true under Mesa RADV 25.3.5 and under the AMD Windows driver
2.0.416. Each item below is unmeasured on it except where the item says what was
run:

- **The probe on hardware.** The bucket rule is unit-tested over synthetic
  probes (`caps::tests::float8_separates_rdna4_from_rdna3`) and the
  `rx9060xt-radv` fixture states the arch rather than probing it. A run on the
  card should show `AmdRdna4` in the startup banner and in `infr tune show`,
  under RADV and under the AMD Windows driver.
- **Cooperative-matrix trust under AMD's drivers.** The proprietary and AMDVLK
  drivers' coopmat enumeration is believed on RDNA4 as on RDNA3 (llama.cpp does
  the same); the int8 layout probe above is the only coopmat dispatch recorded
  on an RDNA4 card under them.
- **The int8 coopmat GEMMs' gfx12 builds.** Run on an RX 9060 XT (Vulkan0), Mesa
  RADV 25.3.5, Linux, on this change's builds, with `INFR_I8_COOPMAT=1` and
  `INFR_TUNE=gemm_i8cm_kq.enabled=true`:
  - Op parity:
    `cargo nextest run -p infr-vulkan --release --features parity --run-ignored only`
    on `i8cm_kq_matches_its_decomposition`,
    `i8cm_q8_0_matches_its_decomposition`, `i8cm_matches_resident`,
    `streamed_narrow_q4k_takes_the_resident_gemm_on_coopmat` and
    `streamed_breaching_weight_keeps_the_gemv` gave "5 tests run: 5 passed". The
    Q8_0 test reported the `Gfx12Blocked` build, and the streamed test built
    `native_gemm_i8cm_q4k_m_gfx12`.
  - The init log reads "int8 coopmat: accumulator fragment layout verified on
    this driver as gfx12 blocked (row = 8\*(lane>>4) + i)".
  - `gpu_seam_tolerance` (reference cache on) gave "14 tests run: 13 passed, 1
    failed". The forced runs built `native_gemm_i8cm_q4k_m_gfx12`,
    `native_gemm_i8cm_q6k_l_gfx12` and `native_gemm_i8cm_q6k_m_gfx12`. The one
    failure, `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`, was
    refused with "VRAM budget exceeded … 15.67 GiB already in use": a 16 GB
    drop-lag VRAM refusal, where a forced run opens while the previous backend's
    freed memory is still counted. It also fails intermittently on main without
    i8cm: on main f8ab22a0 the same test failed 2 of 3 back-to-back runs on this
    card.
  - Timing: the alternated pp2048 measurement in B-RDNA4-I8CM-LAYOUT put the
    tier at +0.65% under RADV, too little for a default-on row, so it stays off
    there. It replaces one unalternated pp512 run under CPU load (5849.7 t/s on,
    6317.6 off), which was not a measurement.

  Still owed: the probe's raw readback under the AMD Windows driver, and timing
  under it.

- **The tolerance gate.** Two runs on an RDNA4 card, both with the reference
  cache mode `on` (the default), and `docs/gpu-tolerance.md` records neither
  yet:
  - RADV: the `gpu_seam_tolerance` run in the item above.
  - The AMD Windows driver: `docs/perf/rdna4-amdwin/README.md` records the RX
    9060 XT's `gpu_seam_tolerance` run under AMD proprietary 26.11.2
    (driverVersion 2.0.416) at `d82a7611`:
    `Summary [ 776.251s] 14 tests run: 14 passed (5 slow), 13 skipped`.
    `gpu_seam_tolerance_moe` skipped the whole test without `ernie-21b-moe`.
    That build predates the RDNA4 bucket, so the card ran as `AmdRdna3`; no gate
    run under this driver has used the current classification.
- **The f8 and bf16 feature bits and tiers** (B-HWDET-FEATUREBITS).
- **llama.cpp's RDNA4-specific choices**, none ported: the `q_in_regs` occupancy
  pad for flash attention at `hsk > 256`, the formats it keeps off the int8
  coopmat matmul on RDNA4 (Q4_1, Q5_1, Q4_K, Q5_K), the default row count it
  keeps for Q3_K, Q5_K and IQ4_XS decode under the AMD proprietary driver, and
  the strided raw-KV flash path it turns off on RDNA4. Each would be a tuning
  row with gate evidence, measured on the card (B-UNTESTED-HW-KERNELS).

### B-HANDOFF-2026-11-28 — where the Windows session of 2026-11-28 stopped

- **`infr-hub` `pull::tests` timing flakes:** tracked under `B-HUB-POOL-FLAKE`
  (four tests — one is "three bodies never parked together" — also failed once
  with the Intel patch applied while the machine was loaded, and passed on the
  branch tip without it; unconfirmed as load flakes and not reproduced).
- **PRs:** #120's `nc_fa` unroll cap comes as its own PR, to be measured here on
  the iGPU and on the XTX with `INFR_NO_COOPMAT=1` (B-GQA-DECODE-PARKED).
- **Next in the queue:** B233 (`%Z` strftime on Windows), plan 11 G4 remainder
  (G3 is done and G4 is partly done), the `TILE_BKS` per-device tuning
  candidate, the f32 `slo` staging cost, B-GEMMA3-FLOAT-GREEDY-WIN-IGPU,
  B-MOE-FLOAT-BITS-WIN-XTX and B-WIN-VRAM-LIMIT.

### B-CI-PR-SCOPE — scope pull request CI runs to the jobs a change needs (asked by the owner, 2026-11-28)

**Kind:** planned change, not started. A pull request runs every CI job,
whatever files it touches. Run only the jobs whose inputs changed, judged from
the pull request's changed files.

- **What exists:** two workflows. `.github/workflows/ci.yml` runs on pushes to
  `main`, `v*` tags, every `pull_request` and `workflow_dispatch`, with no path
  filter on any trigger or job. Its jobs: `fmt`, `clippy` (a matrix over
  operating systems), `docs`, `audit`, `test` (a matrix), `cpu-goldens`,
  `build`, `metal-check`, `linux-arm-check`, `test-macos`, `cpu-bench-macos`,
  `windows-smoke`, then `dist` (skipped on pull requests) and the publish jobs,
  whose `publish-github-release` `needs` the build and test jobs and runs only
  on a `v*` tag push. The only `if:` conditions are on tags and on the event
  type, never on paths. `.github/workflows/cron.yml` runs `deny` and `miri`
  weekly and on dispatch.
- **How, without a new dependency:** a first job lists the pull request's
  changed files against its base (`git diff --name-only`) and maps them to the
  jobs that need them, and the other jobs read its outputs in their `if:`.
  Changes to `.github/`, `Cargo.lock`, a `Cargo.toml` or the toolchain pin
  select everything. In this workspace a changed crate under `crates/` selects
  its reverse dependencies too (`cargo metadata` gives the graph). A docs-only
  change (`docs/`, `*.md`) needs only the markdown check, if one is added. A
  path-filter action such as `dorny/paths-filter` would be a new dependency,
  which is the owner's call.
- **Keep:** pushes to `main`, tags and scheduled runs still run everything. A
  skipped job says why in the run summary rather than passing silently. A job
  skipped by `if:` reports as skipped, so required checks and the publish jobs'
  `needs` must tolerate it; one summary job to require is the usual answer. The
  publish jobs only run on tag pushes, which still run every job, so they are
  not affected as long as the selection applies to `pull_request` events only.

### B-Q4K-PACKED-META — what the packed Q4_K header load left (2026-11-28)

**Kind:** coverage gaps and scoped-out work from plan 12's S6 (PR 121).

`mmv_mrow.q4k_packed_meta` selects the packed-metadata twin of the Q4_K
four-output int8 decode GEMV (`native_mmv_mrow_q4k_o4`, `_o4_m4`, `_o4_m4_res`).
Promoted to default `true` across all Vulkan devices on 2026-12-05 (the two AMD
RDNA2 iGPU rows were removed from `table.toml`; see `B-CROSS-TIER-DEFAULTS` and
`docs/perf/vulkan-q4k-packed-meta.md`). Figures are in
`docs/perf/vulkan-q4k-packed-meta.md`.

- **Devices measured / not yet measured.** Intel Xe1 (`intel-rplu-igpu-anv`) and
  NVIDIA MX550 were measured on 2026-12-05 (bit-identical wins across both, see
  `B-CROSS-TIER-DEFAULTS` and `docs/perf/vulkan-q4k-packed-meta.md`), promoting
  `mmv_mrow.q4k_packed_meta` to default `true` across all Vulkan devices. AMD
  integrated architectures other than RDNA2 (e.g. Ryzen AI parts) remain
  unmeasured and now inherit the packed default; an opt-out row only needs an
  alternated A/B (`INFR_TUNE=mmv_mrow.q4k_packed_meta=true|false`) if a device
  regresses.
- **The RADV row now has a maintainer reproduction (2026-12-02).** On this box's
  Raphael iGPU (RADV, Mesa 26.3.1), Qwen3-1.7B Q4_K_M, `infr bench -p 0 -n 64`,
  three alternated pairs per depth: decode is 34.2–34.3 t/s with the packed
  header against 28.4 t/s without at depth 0 (+20.6%), and 24.2–24.3 against
  21.2–21.3 at depth 4096 (+14.4%) — the contributor's direction and size
  (+24.8% there) hold on a different model and machine. The row was upgraded to
  `verified = "maintainer"` with this as its source (snapshots moved to `.toml`
  in `041a6a53`, and the row was later removed when `mmv_mrow.q4k_packed_meta`
  was promoted to default `true`); the figures and the command are in
  `docs/perf/vulkan-q4k-packed-meta.md`.
- **Builds without a twin.** The FUSE_QUANT builds (`mmv_mw.fuse_quant`, off by
  default), the two-output builds and the rows-past-8 `_m16` build read the
  header as before. Q5_K shares the six-bit scale layout (`k4()` serves both)
  and has no twin either. Each would need its own bit-identity check and a
  measurement on a device it reaches.
- **Discrete GPUs.** RX 7900 XTX gained at most 0.4% and RX 580 was flat (0.0%),
  while NVIDIA MX550 gained +5.18% to +5.31% on short-turn `pp2`/`pp8` and was
  flat on `pp4`/`tg128`; all devices (including discrete GPUs) now take the
  bit-identical packed build by default.

### B-INTEL-IGPU — the first run on an Intel iGPU: what failed and why (2026-11-27)

**Kind:** findings from a run, the fixes in progress and queued.

**The device.** A laptop's Intel Raptor Lake-P UHD Graphics (`RPL-U`, PCI id
`0xa721`, Xe-LP), Mesa 26.3.1 ANV, Linux 7.2.14. `infr devices` lists it as
`Vulkan0` (integrated, 11.5 GiB device-local), with llvmpipe as `Vulkan1`.
Properties that differ from the AMD parts everything was tuned on: subgroup
range 8 to 32 (no 64), `maxComputeSharedMemorySize` 48 KiB, no cooperative
matrix, 4x8-bit packed integer dot products accelerated, 15 GiB of host memory
in all. The laptop's NVIDIA MX550 (TU117) was not run: its module did not load
(driver/library mismatch after a kernel package update, pending a reboot). No
NVIDIA result exists yet.

**The model-free GPU gate on `INFR_DEV=Vulkan0`.** This was the gate filter in
`docs/gpu-tolerance.md` "Running it", restricted to the kernel parity binaries,
`seam_op_parity` and `test(gpu_synthetic)`, release build at `2813f6e4`, run
serially: 484 run, 475 passed, 9 failed. The failures fall into four groups.

1. **RoPE misses the reference on Intel; the other failures are harness
   problems.** `ops::tests::rope_matches_host` (5.2901835 against 5.290327,
   bound 1e-4, at angles of at most 12 rad) and
   `rope_freq_factors_match_ggml_at_long_positions`: the worst error over
   tolerance is 0.31 to 0.39 at every position up to 65535, and 2.687 at
   position 131070. The CPU backend reaches 0.039 there. The CPU reference
   rounds `sin_cos` and `powf` correctly (`infr_core::math`), while every RoPE
   shader (`rope.comp`, `qk_norm_rope.comp`, `qk_norm_rope_interleaved.comp`,
   `mla.comp`) calls GLSL's built-in `sin`, `cos` and `pow`. GLSL only promises
   2^-11 absolute error for `sin`/`cos`; AMD's results sit far inside that, and
   Intel's hardware math unit apparently does not. Which of the three built-ins
   carries the error is not yet measured. Queued as the slice after the test
   margin (below).
2. **Three multi-device tests open llvmpipe and fail instead of skipping.**
   `adapter::tests::ep_matches_single_device_synthetic`,
   `multi::tests::wrappers_report_an_integrated_rank_behind_a_discrete_rank_0`
   and `pipeline::tests::kv_past_the_last_layer_is_refused_across_devices`
   enumerate every Vulkan device and `new_on(i).expect(..)` each. llvmpipe
   enumerates, but the backend refuses it (subgroup range 8 to 8), so the
   `expect` panics. A box whose only other device is the CPU rasterizer has one
   usable GPU, and these tests should skip there. A test-kit filter that left
   CPU devices out of these tests' listing was the first fix; it is gone now
   that CPU devices take no `VulkanN` index anywhere (`listed_devices`).
3. **Two slow-device tests force wave64, which Intel cannot pin.**
   `gpu_seam_first_forward_split_on_a_slow_device` and
   `gpu_seam_work_split_slow_class_forward_under_the_default_budget` set
   `INFR_FORCE_WAVE64=1` to make the device slow. On a device without 64 in its
   subgroup range the backend refuses to open, so the tests fail where they
   should take another way to slow the device down or skip.
4. **The two pool-guard tests see room the filler should have taken.**
   `pool::gpu_tests::a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`
   reports 1160773632 B of room after `fill_to` left half a request, and
   `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` reports
   989855744 B. `limited` sets the limit from the live `VK_EXT_memory_budget`
   reading, and after a large allocation `alloc_room` is still about a gigabyte
   above what the test expects. Suspected, not shown: ANV's budget on a
   unified-memory device follows host memory (which other processes and swap
   move) or does not count a buffer before its pages are touched. Not
   investigated further.

**The RoPE fix on the two AMD GPUs (2026-11-27).** `3def4aec` (all four rotary
shaders take their angle from `rope_angle.glsl`), on the Windows box: RX 7900
XTX (`Vulkan0`) and Ryzen integrated GPU (`Vulkan1`), AMD Windows driver
2.0.353, release, serially, reference cache `on`.

- `infr-vulkan` lib ignored tests matching `rope`, `qk_norm`, `mla_`: 12 of 12
  on each GPU. `rope_angle_matches_f64` printed
  `rope_sincos over 3668172 angles: worst 1.079e-7 absolute (|x| >= pi/4), 1.19 ulp (|x| < pi/4)`
  on both. `seam_op_parity` matching `rope`: 2 of 2 on each (the
  `Rope+ff vulkan pos 131070` err/tol line was not captured).
- `gpu_seam_tolerance` gate: 13 of 14 on each GPU. Each failure is one that
  fails identically on `main` before the change: `Vulkan0`
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`
  (B-MOE-FLOAT-BITS-WIN-XTX), `Vulkan1` gemma-3's float greedy check, 95 of 126
  tokens (B-GEMMA3-FLOAT-GREEDY-WIN-IGPU).
- Speed, Qwen3-1.7B Q4_K_M, `3def4aec` against `72e8d84f`, 6 rounds alternating
  the two builds, two copies of each binary rotated, `infr bench -r 3`, total
  CPU load under 15%:

  | Device               | pp512, t/s           | tg128, t/s               |
  | -------------------- | -------------------- | ------------------------ |
  | RX 7900 XTX          | 11545.13 to 11334.35 | 453.43 to 440.48 (-2.9%) |
  | Ryzen integrated GPU | 230.51 to 225.49     | 27.15 to 27.11           |

  pp512 is 1.8% slower on the RX 7900 XTX (copies of one build 0.5% apart) and
  2.2% on the integrated GPU (copies 0.08% apart). tg128 on the integrated GPU
  moved less than its copies differ (0.6%). The RX 7900 XTX decode cost is owned
  by the Intel session's follow-up (the frequency table computed once on the
  host).

Everything else in that filter passed on the iGPU, including every float and
K-quant GEMV/GEMM parity binary, decode split-K attention, the logits tail,
`seam_op_parity` apart from the RoPE test, and the Intel `caps` unit tests.

**The model gate on the iGPU (2026-11-27).** This was the gate filter's model
half,
`test(gpu_seam) | test(gpu_prefill) | test(lfm3) | test(qwen35) | test(gemma) | test(paged) | test(deepseek) | test(dsv4) | test(mtp_head_cpu_vulkan_parity) | test(vram_limit_tests)`
without the `infr-vulkan` binaries and `seam_op_parity` already run above, on
`INFR_DEV=Vulkan0`, release, serially, reference cache `on`: 277 run, 273
passed, 4 failed. The tolerance cases for Qwen3, Qwen3.5, LFM3, ERNIE 0.3B and
the synthetic f16 model passed in every run.

- **The int8 runs miss on two models; the float runs pass.**
  `gpu_seam_tolerance_gemma3` fails `gpu` and `gpu-ub32` only: mean KL 0.062
  over 0.027 on the 33-token prompt; on the 180-token prompt, top-k cosine 0.60
  at position 114 under 0.71 and KL 0.65 at position 155 over 0.52. The greedy
  check passes. `gpu_seam_tolerance_synthetic_f32` fails the same two runs:
  prefill logit deviation 3.96e-3 at position 115 over 3.9e-3. Plan 19 S2b. The
  same symptom on the AMD iGPU is B207.
- **Narrowed down (2026-11-27): the dp4a kernels behind `i8_dot`, not an
  Intel-only cause.** Each probe was `infr tune check --dev Vulkan0` on
  gemma3-1b with `kernels.vulkan.dp4a_kq=false` (now `gemm.dp4a_kq=false`)
  added. Turning off `tune.gemv.kq_fma`, `tune.device.sg_pref=32` (the subgroup
  width), `mmq`, or `mmv_mw` with `mrow` left the 33-token prompt's prefill mean
  KL at 6.1968e-2 each time; decode moved at most from 5.94e-2 to 5.59e-2. With
  `kernels.vulkan.i8_dot=false` every configuration passes (prefill mean KL
  3.27e-5, decode 2.31e-5). `dp4a_kq=false` alone clears most of the long
  prompt's prefill miss. In the non-coopmat tier `i8_dot` alone gates
  `NcGemm::Mmq`, the dense dp4a mmq GEMM fed by the `quant_q8` prepass, plus the
  dp4a decode GEMV (`kernels.vulkan.mmv`) and `mrow`. So the defect is the dp4a
  tier's, shared with the AMD iGPU (B207), and the Windows session owns the fix
  (plan 19 S2b). Not yet split: the decode GEMV from the dense GEMM
  (`dp4a_kq=false` with `mmv=false`). On this class (integrated Xe1 under ANV:
  Xe-LP and Xe-LPG, measured on Xe-LP only) they defaulted off by the table row
  `intel-xe-lp-anv-integrated-i8-dot` (`device.i8_dot` false, by
  B-ACCURACY-AUDIT's rule). That row is now `intel-xe-lp-anv-integrated-mmq-lo`:
  the dot is back on and the prefill GEMMs run two int8 codes per activation
  (`gemm.mmq_lo`), gated here on 2026-11-28 (B-DP4A-GEMMA3-INT8). Not checked:
  whether the AMD iGPU (B207, the same symptom) is owed a row of its own; that
  needs `infr tune check` on it.
- **`gemv.kq_fma` on this class: measured 2026-11-27, not taken.** With the
  `device.i8_dot` row on, the tg128 figures are in `perf/devices/xe1-anv.md`
  (`-r 3`, alternated, load under 1.6), and `infr tune check` passes with it on
  gemma-3-1b, Qwen3-0.6B and LFM3-1.7B. The distance does not move one way:
  gemma-3's decode KL improves in every run (`gpu` mean 1.975e-5 to 1.874e-5),
  Qwen3-0.6B's `gpu` run improves (mean 1.730e-6 to 1.061e-6) while its
  `gpu-ub32` decode gets further (mean 1.039e-6 to 1.517e-6, max 1.072e-5 to
  2.343e-5), and LFM3's `gpu` decode mean goes from 1.392e-7 to 1.409e-7.
  AGENTS.md takes a speed change only with no accuracy drawback. **The owner
  declined it on 2026-11-27**: the rule holds even where every run stays inside
  its bounds. Revisit now: the `device.i8_dot` row is gone (replaced by
  `intel-xe-lp-anv-integrated-mmq-lo`), which was this entry's condition; the
  figures above were taken with the dot off and are not the ones to decide on.
- **The VRAM-limit tests disagree with ANV's budget.**
  `vram_limit_tests::auto_ctx_before_the_load_is_the_ctx_after_it`: Qwen3-0.6B
  under a 1400 MiB limit opened with 1576 tokens and ran with 1125 ("27525120
  bytes promised and not held"), and under 1600 MiB opened with 3652 and ran
  with 2710. `explicit_ctx_short_of_the_room_after_the_weights_is_refused` was
  served in Q8_0/Q8_0, not f16. This is probably the same as group 4 above: what
  ANV's memory budget reports on this unified-memory device. Not investigated.

**The model tolerance gates skipped on this laptop until the margin scaled.** On
a unified-memory device the harness required free host memory of twice the model
plus a fixed `UNIFIED_HOST_MARGIN`, which a 15 GiB host never has. The margin is
now `unified_host_margin` (`tests/support/hostroom.rs`), the smaller of that cap
and a share of total host memory (`infr_plat::mem::total`), and the rule has one
copy. The small catalogue models (Qwen3 0.6B and 1.7B, Qwen2.5 0.5B, Gemma 3 1B,
Qwen3.5 0.8B, ERNIE 4.5 0.3B Q4 and F16, Llama 3.2 1B, LFM3 1.7B) are cached on
the laptop; their gate run on the iGPU is the next result to record here.

### B-INTEL-IGPU-PERF — optimizing for Intel integrated GPUs (2026-11-27)

**Kind:** performance work, in progress. Plan 19's correctness slices are done,
so nothing blocks it.

Plan 19 S5 covers the tuning rows: existing parameters set to measured values.
This entry is the work beyond that, the kernels and paths themselves, each a
candidate until measured. The baseline bullet below records what has been
measured and landed; the other bullets are unmeasured. Each one is held to the
rule in AGENTS.md: output unchanged or no further from the CPU reference.

- **The baseline (2026-11-28).** llama.cpp 9fa7a33cb (`ref/llama.cpp`, Vulkan
  backend, `-ngl 99`) against infr 53d15f19, on the Raptor Lake-U iGPU (Vulkan0,
  Mesa ANV), all three models Q4_K_M. Both tools ran with `-r 3`, alternated
  over two rounds in a quiet window at load average 0.08 to 1.19;
  `llama-bench -p 512 -n 0` and `-p 0 -n 128`, and the same flags to
  `infr bench --dev Vulkan0 --json`. "infr i8" is one more round of infr with
  `INFR_TUNE=device.i8_dot=true` (load under 1), the setting the table row
  turned off at the time because gemma-3 fails its tolerance rows with it.

  The table is in `perf/devices/xe1-anv.md`.

  What it says: the int8 dot (plan 19 S2b) is the largest lever. With it, infr's
  decode is level with llama.cpp on Qwen3 and Llama and behind on gemma-3, and
  prefill is still 2.2x to 3.5x behind. Without it, prefill is 33x to 49x behind
  and decode 1.5x to 2.2x. So after S2b lands, the prefill GEMM tier on a device
  with dp4a and no cooperative matrix is the next target; llama.cpp's banner
  reads `int dot: 1 | matrix cores: none` on this device, the same tier. Since
  then the two-code row (`intel-xe-lp-anv-integrated-mmq-lo`) is in: across its
  two windows, pp512 79.21 to 81.38 t/s on Qwen3-1.7B, 114.61 to 116.27 on
  Llama-3.2-1B and 247.13 to 251.17 on gemma-3-1b, tg128 15.2 to 16.6, 20.1 to
  21.7 and 16.5 to 17.4 (the row's source and its CHANGELOG entry). Those were
  not taken in the same window as llama.cpp, so they place infr roughly, not
  exactly: prefill about 3x to 6.5x behind, decode about level on Qwen3 and
  Llama and about 1.2x behind on gemma-3. Not checked: how close llama.cpp's
  output is to the CPU reference here, so this compares speed only. Then the
  K-quant prefill GEMMs moved off the dp4a tile
  (`intel-xe-lp-anv-integrated-no-dp4a-kq`, 2026-11-29): the rows are in
  `perf/devices/xe1-anv.md`, still on two codes, tg128 unchanged (the row's
  source). Placed against the baseline's llama.cpp figures in the same rough
  way, prefill is now about 1.7x behind on Qwen3 and Llama and about 2.1x on
  gemma-3. Where prefill time goes now is not measured: the one profile was
  taken with the dp4a tile on. Profile again with the row on next
  (`--set prof.ops=true --set prof.op_shapes=true` on `infr bench`).

- **Subgroup widths.** Xe-LP's subgroup range is 8 to 32 and `device.sg_pref`
  resolves to 16 on it. Kernels that pin 32 run SIMD32 on Intel, which can cost
  occupancy and registers there. See which kernels pin which width on this
  device, and whether SIMD16 builds of the decode GEMVs and reductions are
  faster. The wave64 kernels never run here.
- **48 KiB of shared memory.** The tile and staging sizes were chosen against
  AMD's 64 KiB. A tile that only fits in 64 KiB falls back or runs with lower
  occupancy on Intel. List which builds the 48 KiB limit turns off on this
  device and what they fall back to.
- **The int8 dot path with no matrix units.** The device reports the packed
  4x8-bit dot as accelerated (DP4A) and has no cooperative matrix. So prefill
  takes the non-coopmat GEMM tier and decode the int8 GEMVs (`gemv.kq_fma`
  resolves to false). Whether the int8 or the fp32 K-quant GEMV is faster here
  is not measured.
- **Unified memory with host-pointer import.** The device exposes
  `VK_EXT_external_memory_host` with a 4 KiB `minImportedHostPointerAlignment`.
  On a unified-memory part, importing the GGUF mmap pages could replace the
  upload copy for page-aligned tensors: no second copy of the weights in system
  RAM, and a faster load. That needs a correctness story for the file changing
  under the mapping (B30) and measuring against the copy. `docs/igpu.md` covers
  the AMD iGPU's unified-memory work; the Intel heap layout (one 11.48 GiB heap)
  differs and was not studied.
- **The watchdog rule's numbers.** The integrated-GPU default (128-row prefill
  chunks, a forward split every 128 dispatches) was set on the AMD iGPU's
  timeout. The i915/xe kernel driver has its own preemption and reset timeouts.
  Measure what the Intel part tolerates before raising the chunk height, which
  is where prefill speed on an iGPU comes from.
- **The core count.** `0xa721` reports `cores:?`, and no Vulkan property or
  llama.cpp table gives it (plan 19 S4). The fallback decides two rules here,
  the 128-row integrated prefill chunk and the 16 GFLOP/s `submit.prior_gflops`,
  which S5 tunes directly. The one source left is the kernel driver: the i915/xe
  topology query (a raw ioctl, Linux-only, outside `caps.rs`). That would be a
  new mechanism, the owner's call. The CPU model is not a source, because the
  i5-1335U and the i7-1355U share the id at 80 and 96 EU.

### B-WIN-IGPU-NAN-BUDGET — the budget probe's allocations gave NaN on an AMD iGPU (2026-11-28)

On the Windows box's AMD iGPU (Ryzen 9950X3D's RDNA2, AMD Windows driver
2.0.353, unified memory), every run gave NaN logits from 0467360f on, float
configs included. That commit added `probe_budget_ceiling` in `infr_vulkan`. The
session there bisected it with
`infr tune check unsloth/ERNIE-4.5-0.3B-PT-GGUF:Q4_K_M` on that device: 4d06dc6c
passes, 0467360f fails (`token_misses 82 <= 0 FAIL`). The RX 7900 XTX on the
same box passes, and the probe's debug line read `ceiling=None` at every backend
open on both devices. So no ceiling was held. The only runtime change on that
device was the probe itself: three 64 MiB allocations in the first device-local
memory type, never written, each freed straight away. A review compared every
path that reads the budget with 0467360f^ and found them identical when no
ceiling is set.

The probe now runs only on Mesa ANV with unified memory
(`budget_probe_applies`), the one driver it exists for. That removes the
trigger, not the cause. Allocating and freeing memory that is never written
cannot make NaN by itself. The likely mechanism (a guess, not shown) is a buffer
infr reads before writing it: fresh allocations on that driver come back zeroed,
and after the probe's frees a later allocation reuses memory that is not. If so,
other allocation churn could bring the NaN back on that iGPU: a model reload, a
second backend in one process, or eviction. What is left to do:

- Confirm on the Windows box's iGPU that main with the gate passes again.
- Find the buffer. Run the probe again (or any allocate and free of similar size
  before the load) and fill new allocations with a NaN pattern to see which one
  is read before it is written. Then fix that path to initialise it.
- The gate's call site in `VulkanBackend` construction is not covered by a test.
  `the_budget_probe_runs_on_anv_with_unified_memory_only` covers only the
  predicate.

### B-ANV-UMA-BUDGET-GUARD — what the budget ceiling left on the Intel iGPU (2026-11-27)

**Kind:** findings left by the fix, not fixed.

Mesa ANV on the RPL-U iGPU reports `heapBudget` as `heapUsage` plus about 0.9 ×
`MemAvailable`, so an unwritten allocation did not lower the free figure. The
backend now probes this when it opens (`infr_vulkan`'s `probe_budget_ceiling`
and `budget_ceiling`: three unwritten 64 MiB allocations, `BUDGET_PROBE_BYTES`).
Only the heap the probe's memory type lives in is measured. A ceiling is set
only when every round ran and the median drop in that heap's free figure is
under `BUDGET_PROBE_THRESHOLD` (half the allocation); every reading is then held
at the per-heap budget read after the probes (`VulkanShared::budget_ceiling`,
applied in `heap_free` by `vram_info` and `device_local_room`). No ceiling is
set when the allocation is refused, when the probe heap's free figure before a
round is below `BUDGET_PROBE_MIN_FREE` (too little for the drop to show), or
without `VK_EXT_memory_budget`. With a ceiling, memory freed after the backend
opened is never seen by it. Measured with a probe on the device before the fix:
a 512 MiB allocation raised budget and usage by the same 536 870 912 bytes, the
free figure dropped only once the buffer was written, and the usage dropped on
the free at once while the free figure came back about 2 s later. Left:

- **ANV with little host memory at open is left unguarded (accepted).** On ANV
  the probe heap's free figure is about 0.9 × `MemAvailable`, so with under
  about 107 MiB available at open the probe is skipped and no ceiling is set.
  Harmless at first (the room is then below the guard's 256 MiB headroom, so the
  guard refuses anything it checks), but the backend keeps no ceiling for its
  life: if the host frees memory later, unwritten allocations are admitted again
  as before the fix. Accepted rather than probing differently, because a skip is
  what keeps an honest driver on a nearly full heap from a false ceiling.
- **Back-to-back opens.** A backend opened on ANV right after another closes
  reads its ceiling before the closed one's written pages come back (about 2 s),
  and keeps the lower room for its life. `infr bench`'s MTP arm opens a fresh
  backend per repetition (`mtp::generate_mtp_spec_vulkan_timed`), so later
  repetitions can size against less room than the first. Not measured. RADV
  shows the same lag on back-to-back opens (B-GUARD-POOLED, "The driver's
  reported usage lags this process's frees"): on the RX 9060 XT on 2026-11-29 a
  paged ERNIE-4.5-21B-A3B run opened right after the resident one dropped was
  refused with, by the refusal's figures, about 11 to 14 GiB of freed memory
  still counted. The engine opens backends back to back too, `infr bench`'s MTP
  arm and a server model swap among them, and there a run sized during the lag
  places less resident or is refused.
- **False ceilings on honest drivers.** Unchecked, and each fails toward less
  room: another process freeing 32 MiB or more inside the probe's measurement
  window; RADV releasing freed buffers late (about half a second, per
  B-GUARD-POOLED), which could hide a probe's drop; and drivers whose budget
  updates lazily (NVIDIA, Windows).
- **Two backends on one device in one process.** This entry said that on ANV
  they do not see each other's unwritten allocations, since each `VkInstance`
  counts only its own. Every backend now shares the process's one `VkInstance`
  (`SharedVk` in `crates/infr-vulkan/src/lib.rs`), so that reason no longer
  applies; whether two backends on ANV now see each other's unwritten
  allocations is unverified since that change.
- **Verification gap.** No CPU test checks how `vram_info`'s `held` flag or
  `device_local_room` is wired to the ceiling; only the ignored pool GPU tests
  (`a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`,
  `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard`) cover it, and
  only on ANV.
- **The activations' first shared block is not priced after the load.** On the
  iGPU no 256 MiB device-local shared block of gpu-allocator's is open when
  `seam::reclamp_ctx_to_live_room` measures the room (only the 64 MiB host
  blocks), so the first pooled activation opens one and takes nearly all of
  `POST_KV_DEVICE_RESERVE`, leaving the activation reserve's own bytes (about 39
  MB for Qwen3-0.6B) for everything else. In
  `auto_ctx_before_the_load_is_the_ctx_after_it` the room after the KV cache was
  about 307 MB in every row, and a run whose host memory moved more than that
  slack in between was refused with "256.0 MiB requested (the new shared block a
  16.0 KiB buffer opens)" (seen at 1300, 1400, 1536 and 1600 MiB, before the fix
  as well). Either open the block before the re-clamp reads the room
  (gpu-allocator keeps a type's last block open when it empties) or price it
  there; both change the room on every device, so measure the RX 7900 XTX first.
  Not checked whether a block is open there at that point.
- **On the iGPU the device room is host memory.** The live figure follows
  `MemAvailable`, so other processes, swap and this process's own host
  allocations move it by tens to hundreds of MB during a run (this box had 15.5
  GB of swap in use during the measurements). The `vram_limit_tests` sweeps at
  their tightest rooms pass or fail on that; `retry_if_moved` runs a failed room
  once more and the second run can fail too.
- **`explicit_ctx_short_of_the_room_after_the_weights_is_refused` sits 16 MiB
  from its edge, and the iGPU moves more than that.** Its windows are measured
  on a probe backend at `SETTLE_SLACK` less room than the sessions get. With the
  test holding one model at a time (fixed with the ceiling), the remaining
  failures were runs where the memory in use rose 100 to 186 MB between the
  first reading and a session's (for example 5 383 145 472 to 5 568 743 424
  bytes, the second session's placement then seeing 1 340 080 128 bytes of room
  against the probe's 1 474 297 856; ceiling and driver figure within 7 MB of
  each other). Whether that is other processes or this process's freed host
  memory not going back to the system was not measured; the retry passed in that
  run, and failed in others.
- **The ceiling does not grow.** Memory the host frees after the backend opened
  (including pages a previous backend freed that the kernel had not handed back
  yet) is not room for that backend. Deliberate: the alternative follows the
  drifting host figure.
- **Not verified elsewhere.** RADV (RX 7900 XTX and the AMD iGPU), NVIDIA and
  Windows were not run, so whether their probe leaves the reading as it was is
  by construction, not by observation. A driver whose `heapUsage` does not move
  with allocations either would get a ceiling that does nothing; none is known.
- **The UMA spill is not counted against the guard's own tally.** Without
  `VK_EXT_memory_budget` on a unified-memory device the guard compares
  `device_used`, which leaves out spilled buffers (`Backing::Vram { spilled }`),
  against a total that counts every heap. Found while reading for this fix, not
  reproduced; no such device is known.

### B-METAL-F16-PROBE-FLAKE — `f16_native_probe` fills the macOS runner's GPU working set (2026-11-27)

**Kind:** flaky CI test, not fixed.

`crates/infr-metal/tests/gemv_bw.rs` `f16_native_probe` failed in
`cargo test (macOS / Metal)` on `91cc4df8`, on `14aa555d` (a docs-only commit)
and on `0006fdb3` (a tuning-table change), the last two on 2026-11-28. Each time
it failed with "dequant-cached f32 weight would exceed the GPU working set: 4.64
GiB allocated + 0.28 GiB for this F16 tensor > 4.67 GiB budget". None of those
commits touched Metal code. A re-run of the job on the same commit passed the
first two times. It struck again on 2026-11-30, in run 46340560445 on `60285977`
(the RDNA4 float Q4_K decode row, no Metal code), with the same 4.64 + 0.28
GiB > 4.67 GiB message; a re-run of the job on the same commit passed.

The likely cause (suspected, not shown): the CI step runs
`cargo test -p infr-metal --locked -- --include-ignored` with no
`--test-threads`, so libtest runs this file's bandwidth probes in parallel.
`f16_native_probe`'s cached-f32 arm alone holds eight 65536 × 1152 f32 weights,
about 2.25 GiB. Two or three probes at once would pass the runner's 4.67 GiB
working set, which fits the "4.64 GiB allocated" before its last tensor. Fixes,
cheapest first:

- serialise the probes in `gemv_bw.rs` behind one static `Mutex`;
- run that test binary with `--test-threads=1`;
- shrink the probe shapes.

### B-GEMMA-DECODE-ROPE-GAIN — gemma-3 decode got 19% faster from the RoPE table, and why is unknown (2026-11-28)

Plan 19 S2c made the rotary shaders read the CPU's frequency table from a
buffer. On the Intel iGPU (Mesa ANV,
`--set kernels.vulkan.tune.device.i8_dot=true`, quiet machine, builds
alternated), the gemma-3-1b-it Q4_K_M tg128 gain is in `perf/devices/xe1-anv.md`
(`infr bench -p 0 -n 128 -r 3`, two rounds each). The build before the RoPE work
ran lower still, so this is more than RoPE ever cost. Qwen3-1.7B decode barely
moved, and prefill is unchanged on both. The output did not change: the kernel
dumps are bit-identical to the build before, the tolerance rows are identical,
and greedy `infr run` text is identical.

What is known:

- The decode dispatch structure is the same. `prof.stages` shows the same
  barrier counts per submit; the exec time per token is in
  `perf/devices/xe1-anv.md`.
- The decode submits are not in the `prof.ops` report, which covers only the
  prefill chunks. In prefill, the `qk_norm_rope` dispatch time is in
  `perf/devices/xe1-anv.md`, which is far too little to explain 11 ms a token.
- A review of the diff found no skipped or shortened work: the workgroup counts,
  fused KV writes and record-once path are unchanged.

It is Intel-only. The Windows session ran the same three builds alternated
(72e8d84f, 0642de45, 100302da; `infr bench -r 3`, six rounds, AMD Windows driver
2.0.353); its gemma-3-1b tg128 rows are in `perf/devices/rx7900xtx-amdwin.md`
and `perf/devices/raphael-amdwin.md`. On neither GPU is the result above the
pre-RoPE build. It is not the GLSL built-ins being slow on Xe1 either: the
pre-RoPE build used `pow`, `sin` and `cos` and decoded at the same rate as
0642de45.

A guess, not shown: the decode path's record-once `qk_norm_rope` variants
(`USE_PARAMS`, BDA) were slow on ANV in a way the static ones are not. Examples
are register spills, or a heavy per-workgroup lane-0 prologue that serialised a
latency-bound dispatch. To find out, get per-op device times for the decode
submits on both builds.

### B-ROPE-REFUSAL-TIMING — the RoPE context refusal fires at the first generate (2026-11-27)

**Kind:** gap found in review, not fixed (low severity: it needs a context past
`infr_core::math::ROPE_ANGLE_MAX` tokens).

`refuse_rope_past_angle_limit` runs in `generate_dense_backend_bound`'s init,
which every path reaches before anything rotates. But a persistent session
(`vulkan_session*`, `metal_session`, `diffusion_gemma_cpu_session`) stores its
`max_ctx` at open, and the KV cache and the check come on its first generate. If
`serve`'s warmup does not generate on the real session's window, an
`infr serve --ctx` past the limit starts and then fails every request. Not
checked. The fix is to call the refusal from `SeamModel::session_ctx`, the one
point every session entry resolves its context through, which needs the rope
divisors there. Also: `MtpHeadSession::new_vulkan` / `new_cpu` allocate the
draft head's cache before the check (still refused before any rotation).

### B-METAL-ROPE-BUILTINS — Metal's RoPE still takes the built-in `pow`, `sin` and `cos` (2026-11-27)

**Kind:** accuracy defect, not fixed. **Blocked on:** a Mac to run it on.

The Vulkan RoPE shaders compute their angles and their sine and cosine from a
shared include (`crates/infr-vulkan/shaders/rope_angle.glsl`) instead of the
GLSL built-ins, because Mesa ANV's built-ins missed the CPU reference
(B-INTEL-IGPU). Metal still calls the built-ins: `rope_ffn.metal` (its three
rope kernels) and `attention.metal` (the MLA rope). Metal's `pow`, `sin` and
`cos` default to fast math unless the library is built with precise math, and
neither has been measured against the CPU reference over the RoPE domain. Port
the include to Metal (`metal::precise::` alone does not make the frequency
bit-identical to `rope_freqs`), with the same kind of test the Vulkan side has
(`ops::tests::rope_angle_matches_f64`), and run it on macOS CI or a Mac.

### B-ORDER-2026-11-27 — the order of work agreed with the owner

**Kind:** a record of an agreement on the order of work (the owner's other
decisions are in B-DECISIONS-2026-11-25 and B-DECISIONS-2026-11-26).

Agreed with the owner on 2026-11-27, to follow the fp32 K-quant GEMM's
compensated-sum fix (B-KQ-FMA-GEMM-UNVERIFIED): plan 18's T0 (measure where a
test run's time goes) and T1 to T3 (keep a backend alive across test runs); then
B-PIPELINE-CACHE-PER-SHADER if T0's figures justify it; then the float lineup
(plan 16). The serve slices of plan 18 follow unless the owner moves them up.
Two of plan 18's open decisions gate T1 and are unanswered: the gate's loop
order (decision 12) and the CI default of the reuse switch (decision 15); the
plan recommends turning the loop around and `verify`.

### B-HANDOFF-2026-11-26 — where the session of 2026-11-25/26 stopped

**Kind:** work raised and not finished, in the order it should be picked up.

1. **Plan 14 slices L and W** (placement label; bounded wait at start-up).
2. Then B-DECISIONS-2026-11-25 from item 3 on.

Plan 15 R0 (the live KV spill priced before the weights' automatic host tier)
covers only the spill placement decides before the load, a streamed dense
session whose whole cache goes to system RAM. Left and not verified:

- **A spill decided after the load is still checked beside a tier sized without
  it.** The re-clamp's `CtxRung::Spill` (`seam::reclamp_ctx_with_host`) runs
  when the room measured after the load is short of what placement priced for a
  cache in device memory; by then `vulkan_host_tier` has built its arena (dense
  or MoE) from the whole spare, and `refuse_unhostable_kv` charges it
  (`host_tier_bytes`). Read from code, not reproduced. Plan 15 R1 (the ledger)
  is where it gets priced first.
- **`infr serve --parallel N` forks are not priced before the tier.** Placement
  prices one slot; `refuse_unhostable_forks` checks the other N-1 spilled caches
  after the arena was sized. Not run.
- **Seen and not investigated:** SmolLM3-3B Q4_K_M on the RX 7900 XTX with
  `INFR_VRAM_LIMIT=3g INFR_CACHE=1g INFR_KV_OVERFLOW=1 --ctx 32768` fails on the
  VRAM guard ("205.5 MiB requested + 2.79 GiB already in use > 2.75 GiB budget")
  instead of spilling the cache. The R0 change does not touch that path; whether
  it failed the same before was not run.
- **The dense call site's wiring is covered only by the ignored test.**
  `seam::price_host_tier` is what both placement and the non-ignored order test
  call, so the order inside it fails a CI test when broken; the call site in
  `vulkan_moe_binder` passing `None` for the spill (or no reading) would pass CI
  and fail only `a_streamed_spill_is_priced_before_an_automatic_host_tier`.
- Not run: Metal, Windows, a MoE model with a spill. The R0 real-model test
  (`a_streamed_spill_is_priced_before_an_automatic_host_tier`) needs
  `systemd-run --user` to limit host memory and skips without it.

PR #110 (Gemma 4 image input) had no answer to the rework request, so the work
is ours (owner, 2026-12-06): B-IMAGE-INPUT.

Not verified in the follow-ups to PRs 113–116 (one KV format resolver,
`seam::kv_ladder_fmts`; per-block `head_count_kv`; the eager rope grid): no
Qwen3.5 GGUF with a per-block `head_count_kv` array was available, so the array
path ran on synthetic fixtures only (both cached Qwen3.5 files write the
scalar); the NextN block's entry is held to the attention blocks' count, which
no real file has confirmed; Metal's coupled-f16 clamp moved into the resolver
unrun on Metal; the rope grid change was not measured for prefill.

Not verified for `mmv_mw.moe_float`, now on by default (slice `54448f08` and the
default flip after it): the pipeline and tensor-parallel paths refuse a MoE
model (`dense_multi_gpu_guard`), so the switch cannot reach them; the
expert-parallel path was exercised only (Qwen3-30B-A3B, two ranks on the RX 7900
XTX and the integrated GPU: the same 40 greedy tokens as a single-device run,
with the switch on and off), not checked for which kernels its segments build;
`expert_parallel_matches_single_device` skipped for host memory, and
ERNIE-4.5-21B-A3B is refused by expert parallelism (shared expert). The
layer-span mark in the seam's graph builder is read by code only: a layer span
is a prefill, which the switch does not touch unless it is an MTP verify batch.
The MTP draft head keeps int8 GEMVs with the switch on (a choice, not checked
for effect on acceptance). Nothing ran on Windows or Metal.

### B-PLACEMENT-TOKEN-FLIP — a streamed, spilled session decodes other tokens than a resident one: the prefill chunk, not a defect (2026-11-26)

**Kind:** behaviour that surprised us and is not a bug.

**What was seen.** SmolLM3-3B Q4_K_M on the RX 7900 XTX (`INFR_DEV=Vulkan0`),
`infr run --temp 0` with two chat turns piped on stdin, resident against
`INFR_VRAM_LIMIT=4g INFR_KV_OVERFLOW=1 --ctx 32768` (weights streamed, 70 to 72
of the 72 KV buffers in system RAM): the replies differ in places. The earlier
note said the first turn was identical and the second differed; that was the one
prompt. Four other conversations all diverged within the FIRST reply (at reply
tokens 33 to 95), so nothing is specific to the second turn, the prefix reuse or
the re-prefill at an offset.

**The one factor.** Each variable alone, with every decode row's logits dumped
and compared bit for bit against the resident default (both turns):

| run                                                      | logits vs resident        |
| -------------------------------------------------------- | ------------------------- |
| `--ctx 32768`, resident                                  | bit-identical             |
| KV spilled (`INFR_KV_OVERFLOW_VRAM_MB=64`), weights res. | bit-identical             |
| weights streamed (`INFR_CACHE=1g`), KV resident, 1024    | bit-identical             |
| `INFR_UBATCH=128`, everything resident                   | differs from turn one on  |
| streamed + spilled (the reported placement)              | = `INFR_UBATCH=128`, bits |

The streamed placement settles on a 128-row prefill chunk (`vulkan_moe_binder`'s
sweep down `seam::ubatch_candidates` / `DENSE_UBATCH_LADDER`; the log says
`chunk=128`), where resident keeps 1024. With 1024 a 256-token chat prompt is
one chunk; with 128 it is three, and the later chunks attend to cached rows
through the split-KV attention (`attn_partial_bda` + `attn_combine`,
`attn_flash_warp` + `attn_flash_combine`) instead of `attn_kv_bda`, and run
their GEMMs at another `m`. Reduction order differs, so the KV rows the prompt
writes differ in the last bits, and every later row (turn two included) reads
them. Streaming and the spill themselves change nothing: same chunk, same bits,
which is what `spilled_kv_gives_the_logits_of_a_resident_one` claims, here
confirmed on a 3B model across two chat turns.

**Against the CPU reference** (`SeamModel::forced_logits` with
`ForcedOn::CpuReference`, prefill head on every row, along the conversation's
own tokens up to the flip): both placements are equally close. Per-row KL from
the reference, means over the reply up to the flip, resident / chunk 128:
2.44e-4 / 2.45e-4, 1.49e-4 / 2.10e-4, 3.06e-4 / 2.79e-4; max abs logit
difference about 0.4 on both. Resident and chunk 128 differ from each other by
max abs 0.3 to 0.5 and KL 3e-4 to 1.5e-3 at the flip. Every flip is a near tie
in the reference: top-2 margins 0.065, 0.059 and 0.0023 logits. Which placement
picked the reference's token there varies (chunk 128 on two, resident on one).

**Why it is not a defect.** GPU kernels are not chunk-height invariant by design
(only the CPU backend is, plan 11), and the chunked prefill is already held to
the reference by the tolerance gate's `SMALL_UBATCH` runs. Neither placement is
further from the reference than the other. If greedy output that does not depend
on the chunk height is ever wanted, that is a feature (chunk-invariant GPU
prefill), not a fix to the streaming or spill paths.

**Not verified:** other models and devices; prompts longer than a few hundred
tokens (more chunks); the `INFR_VRAM_LIMIT=3g INFR_CACHE=1g` refusal from the
handoff entry, which is a separate question. Streamed weights with a resident KV
at chunk 128 was not run on its own: every `INFR_VRAM_LIMIT` small enough to
stream refused a resident cache on this desktop (B-VRAM-LIMIT-REFUSES-STREAM),
so it was forced with `INFR_CACHE=1g` at the default chunk instead.

### B-DECISIONS-2026-11-26 — owner's decisions on the MoE switches and accuracy (2026-11-26)

**Kind:** decisions taken, with the work each one queues. The two default flips
are built (both parameters on by default, `docs/gpu-tolerance.md`, "On by
default"); what is below is not.

- **Rule: accuracy first.** A performance change is accepted only with no
  accuracy drawback; fast and wrong is not an option (now in `AGENTS.md`, "What
  to work on"). The decisions below follow from it.
- **Not run where the two defaults also switch on: Windows, NVIDIA, Intel.** Ask
  the Windows session for the parity tests (`moe_ffn_batched_experts_hi_switch`,
  `moe_decode_float_switch`,
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`) and the MoE
  models' `measure_gpu_tolerance` on both its GPUs; NVIDIA and Intel have no box
  here. The decode and prefill cost was not re-timed with the flip: the figures
  are the earlier A/B's (ERNIE-21B tg128 -18.4% on the integrated GPU, -3.3% on
  the RX 7900 XTX; pp512 -1.1% and -1.4%, measured before the PR #111 staging
  rewrite, item 9 of B-PR-AUDIT-2026-11-26); a quiet-window A/B of the shipped
  build against both parameters off is owed.
- **Win back the integrated GPU's decode speed with `mmv_mw.moe_float` on** (a
  faster float GEMV for its decode), without going back to int8.
- **MoE families that now get both defaults and were never measured with them:**
  DiffusionGemma (its denoise canvas runs the batched MoE arm on every step, and
  its denoise loop amplifies numeric noise into different tokens), gemma4moe
  (gemma-4-26B-A4B), Qwen3.6-MoE (`qwen35moe`) and llama4. None has a GGUF in
  the local HF cache (checked 2026-11-26: the cached gemma-4 files are the dense
  12B and E2B, the Qwen3.5 files the dense 0.8B and 4B-MTP). Needed: a Q4_K_M
  (Q4_K/Q6_K experts, so the outlier build is reached) of each, then
  `measure_gpu_tolerance` with `INFR_TOL_ONLY=gpu,gpu-ub32,gpu-moe-switches-off`
  on both GPUs, forced and unforced; for DiffusionGemma also its own
  bit-identity and denoise checks with both parameters off against on.
- **MTP verify on a MoE model with `mmv_mw.moe_float` on (read from code, not
  run):** `quant_linear` (adapter) drops the int8 `mrow` tiers for a verify
  batch of a routed-expert graph
  (`!(graph.mtp_verify && moe_decode_float(..))`), and above 8 rows there is no
  dequantizing `mrow`, so a verify batch of 9 to 16 rows falls to the GEMM tier
  (the int8 `mmq` tile on a device without cooperative matrices) while one-row
  decode runs the float GEMVs: the decode/verify mismatch `mrow_int8_dtype_ok`'s
  doc warns flips greedy tokens. Dormant while MTP is parked; resolve before MTP
  is un-parked for MoE models (a float GEMM or float multi-row tier for verify
  on such graphs, or a cap on the verify height).
- **No gated tolerance row exercises either default.** The real MoE models have
  no table row, and the synthetic MoE (`synthetic_moe`) has f32 experts and
  takes no batched prefill, so neither the outlier quantizer (Q4_K/Q6_K resident
  experts, batched prefill above `moe.small_m`) nor the float decode switch
  (one-row quantized `Linear`s at int8-GEMV size) is reached by the gate. A row
  needs either a real MoE model in the gate (Int8 and Float rows for
  Qwen3-30B-A3B or ERNIE-4.5-21B-A3B, set from both GPUs' shipped figures in
  `docs/gpu-tolerance.md`, "On by default", and the gate's time: about 70 s
  forced per model on the RX 7900 XTX, 250 s on the integrated GPU), or a
  synthetic MoE with Q4_K experts, a batched prefill and quantized dense
  projections large enough for the int8 decode GEMVs, with a planted bug that
  shows each row can go red.
- **ERNIE-21B's first rows on the integrated GPU are worse with the outlier
  quantizer** (forced worst 1.7e-3 to 2.3e-3; its int8 dense prefill GEMM sets
  them). Not investigated.
- **The remaining routing gap is to be investigated and closed, on CPU and
  GPU.** After both switches roughly 260 expert selections on Qwen3-30B-A3B
  still differ from the reference where an all-float run differs at 13 to 20,
  from int8 rounding of activations; and the CPU production path differs from
  the reference in more selections than the GPU does (1003 to 1135), probably
  from its 256-element activation blocks. The owner wants both made accurate and
  fast, not accepted. Leads so far, none measured for speed: finer activation
  blocks (8 elements simulated at about 40% fewer differing selections on the
  GPU; 32-element blocks cut the CPU's dense-Linear part 3 to 7 times), and
  float activations with a faster kernel. B207 holds the study's detail.
- **Plan 14, slice D:** when every expert is back in VRAM and the pager is
  dropped, an explicitly sized RAM tier (`INFR_DRAM_CACHE`) keeps its address
  range and releases its pages to the OS until needed again. That needs the
  shrinkable arena from plan 15 (slice R3) first, so D follows R3, or drops the
  tier with a log line until R3 exists.

- **How to read the unforced (own-routing) figures, measured 2026-11-26.** A run
  that picks its own experts is deterministic (two processes gave byte-identical
  scored lines), but its figures move between configurations of equal accuracy
  by where a router near a tie falls. Between the shipped prefill chunk height
  and 32-row chunks, under the same parameter settings, Qwen3-30B-A3B on the RX
  7900 XTX moved by up to 182 differing selections, 6 top-1 matches and half a
  decade of decode worst KL; the all-float runs, which differ at 49 to 377
  selections, still show a prefill worst KL of 5.0e-2 on the integrated GPU,
  above both int8 defaults. So a one-run unforced comparison of two settings is
  weak evidence. Old defaults against new, the unforced losses were inside that
  spread on Qwen3-30B-A3B (RX 7900 XTX) and ERNIE-21B (integrated), and reversed
  at the other chunk height. Outside it, all small: Qwen3-30B-A3B on the
  integrated GPU, prefill worst 2.25e-2 to 3.83e-2 and mean 2.38e-3 to 2.62e-3
  (`quant_q8.experts_hi`); ERNIE-21B on the RX 7900 XTX, prefill mean 9.69e-4 to
  1.04e-3 (`quant_q8.experts_hi`) and widest differing margin 6.5e-3 to 9.1e-3
  (`mmv_mw.moe_float`); some of those spreads are zero only because a prompt
  shorter than 32 tokens is one chunk at either height. First rows went from
  8.3e-2 to about 5e-3 on Qwen3-30B-A3B on both GPUs. To do: a scoring of
  unforced runs that is not hostage to one tie (several prompts and chunk
  heights, reported as a distribution) before the next default is judged on it.

### B-PIPELINE-CACHE-PER-SHADER — plan a pipeline cache that survives a shader edit (2026-11-27)

**Kind:** a plan to write, raised by the owner; nothing designed in detail or
built. Decide whether to build from plan 18's T0 measurement.

The on-disk `vkPipelineCache` (`crates/infr-vulkan/src/pcache.rs`, one file per
device under the cache directory) is keyed on `SHADER_SET_FINGERPRINT`, a hash
over every compiled SPIR-V blob, so changing one shader discards the whole file
and every pipeline is compiled again. That is deliberate (entries of retired
variants would otherwise accumulate), but every kernel slice then starts cold.
What it costs is not measured for the tests: the module's doc records about 5 s
of pipeline creation for one cold DiffusionGemma forward, and Mesa's own shader
cache softens a cold start.

To write as `docs/plan/NN-…`, if T0 (plan 18: backend creation, weight upload,
pipeline creation warm and cold, and the run, per forced run) shows pipeline
creation is worth it:

- **One entry per pipeline** (or per shader family: to settle in the plan),
  keyed by that kernel's SPIR-V content and everything else that decides the
  binary (specialization constants, pipeline flags, driver version, the driver's
  cache UUID, the device), merged into the in-memory cache at start-up. A
  changed shader then misses alone.
- **Cleanup in place of wholesale discard:** last-used age and a size cap,
  deleting only files the cache can prove its own (the rules of plan 17's
  reference cache).
- **What it must hold to:** a stale binary is a hung GPU, not a wrong number
  (the project has had a poisoned pipeline cache), so the key is stored verbatim
  and compared on read, with a test that changes one byte of one shader and sees
  that entry miss while the others hit; the device-loss tripwire kept, per
  entry, naming the kernels in use; a verify mode showing results bit-identical
  with the cache off and warm; the tolerance gate on both GPUs in both states;
  tests that can fail for a tampered entry, each cleanup rule, two processes
  writing at once, and a planted device loss;
  `kernels.vulkan.pipeline_cache_disk` stays the off switch; the sealed-file
  envelope of `infr_core::kernel_cache` reused, no new dependency.
- **Not verifiable here:** NVIDIA, Intel and the Windows AMD driver (ask the
  Windows session before it is trusted there). Metal's binary archive is
  separate and out of scope.

**When:** after plan 18's T0 and T1. T1 keeps a backend alive across test runs,
which removes most repeated pipeline creation within a process and so changes
how much this is worth; and before the float lineup's kernel slices (plan 16, S3
on), which edit shaders in every slice.

### B-SERVER-PANIC-GAUGE-FLAKE — `streaming_panic_is_reported_as_a_failure` fails now and then (2026-11-27)

**Kind:** flaky test, not diagnosed. In a full
`INFR_DEV=Vulkan1 cargo nextest run --workspace --locked`, the infr-server test
`tests::streaming_panic_is_reported_as_a_failure` failed once on its assertion
that the slot gauge is released by the unwind (gauge 1, expected 0). It passed
five times alone and in the next full run (1814 of 1814). The guess, untested:
the assertion reads the gauge before the panicking stream task's unwind has
dropped its slot, a race with the runtime's worker thread. The change under test
that day touched only Vulkan kernels. It failed the same way again on
2026-11-28, in a full run under load during plan 19 S5's checks (a tuning-table
change), and passed in three re-runs of its own. On a Linux box (Ryzen 5 7600)
on 2026-11-29 it failed in at least 3 full-workspace runs across three worktrees
(`cargo nextest run --workspace`), made while GPU tests or other cargo jobs
loaded the machine, and passed when run alone and within `-p infr-server`, which
fits the load-dependent race guessed above.

It failed once more on 2026-11-30, in
`cargo nextest run --workspace --locked --exclude infr-llama --no-fail-fast` on
the Linux laptop (nvidia/shared-instance's gate), and passed five of five reruns
alone.

### B-TOL-DROP-LAG — the tolerance gate's back-to-back runs on a 16 GB card (2026-11-29)

**Kind:** open question, not measured. The tolerance gate opens a fresh Vulkan
backend for every forced run (`tolerance::gate::forced_along` through
`SeamModel::forced_logits`, driven from
`crates/infr-llama/tests/support/forced.rs`), and the driver goes on counting a
dropped backend's memory for a while (B-GUARD-POOLED, "The driver's reported
usage lags this process's frees"). On `ernie-21b-moe` on a 16 GB card, a run
opened during that lag is placed against less room than the card has, and the
automatic MoE placement pages experts it would have held resident: the row then
scores paged kernels where it means resident ones, and still passes.
`qwen3-30b-moe` never fits resident on a 16 GB card, so every run of it pages
there anyway; the same risk applies to it only on larger cards, where it fits.
The paged-MoE tests in `cpu_backend.rs` wait for the figure to settle between
runs (`settle_freed_vram`); the gate does not. What would settle it: on the RX
9060 XT, run the gate on `ernie-21b-moe` with `paging.stats` and see whether any
forced run after the first reports a pager. The fix's shape is library code in
`tolerance::gate`: wait for the device's memory in use to settle before each
forced run, or hold one backend per configuration (plan 17's slice 3), which
removes the back-to-back opens.

Re-checked 2026-11-30: still open, and not seen on the MX550, where the gate's
only failing case for want of memory (`lfm3-q4`) did not fit even one resident
run and now skips on a discrete device whose room, read on the backend
`forced::test_device` opens, is short of `placement_room::resident_floor`. That
probe backend was opened and dropped there before this change too; only the
reading is new. It is dropped just before the CPU reference runs, so with the
reference cache warm the first forced run may open within its lag. Not measured.

### B-REFERENCE-CACHE — what slice 1 of the reference cache left (2026-11-26)

**Kind:** remaining work and gaps; slice 1 shipped (plan 17,
`docs/gpu-tolerance.md` "The reference cache").

- **The cache saves less than hoped, because the reference is about a quarter of
  the gate.** `gpu_seam_tolerance`, 14 of 14 in every run, not in a quiet
  window: on the RX 7900 XTX 401 s with the cache off, 284 to 289 s warm; on the
  integrated GPU 989 s warm against 1087 to 1166 s in earlier uncached runs of
  other commits (not a same-commit comparison). The rest is the GPU side: every
  forced run and greedy generation opens a fresh Vulkan backend and uploads the
  weights again. Plan 17's slice 3 (one backend per configuration) is the larger
  saving and is not built.
- **Slice 2 is not done:** the quiet-window measurement, cache off against cold
  against warm, alternated, on both GPUs.
- **Not checked:** Windows (renaming over a file being read, symlinks, the
  lock); the memory and time of the second model load the separately loaded
  reference costs on large models; whether any code the CPU reference runs lives
  in a crate the fingerprint does not hash, beyond a spot check (a test now
  fails when a new workspace crate is reachable and unclassified).
- **Known limits:** the canary recomputes one run per case, so a key gap that
  only affects longer prompts or the KV-format and forced-along runs is caught
  by `INFR_TOL_REFCACHE=verify`, not by `on`. The fingerprint does not cover
  external crates' feature unification or a local `[patch]`. A generation was
  about 2.2 GB before the 16K deep cases, which add their 100 to 170 MB entries,
  and a new one starts with most commits that touch the hashed crates; old ones
  go after three days or past the 16 GB cap.

### B-SERVE-COMPLETIONS-LOGPROBS — what the `/v1/completions` and logprobs follow-ups left (2026-11-26)

**Kind:** decisions for the owner and gaps, after the follow-ups to PRs #117 and
#118.

- **Decision: what a reported logprob includes.** Values come from the logits
  after `logit_bias` and the penalties and before temperature and the truncating
  samplers, as the contributor wrote it. llama.cpp's server reports from the raw
  logits. Documented in the README; changing it is a small edit in the seam
  runner (`token_logprob`'s caller) plus the docs.
- **Decision: `max_tokens: -1`** means the server's default budget on both
  routes (`sampling.max_new`), not llama.cpp's "until the context is full". The
  chat route's doc comment says this is deliberate; completions follows it.
- **`/v1/completions` returns logprobs in the chat shape**, not the legacy
  `tokens` / `token_logprobs` arrays, and `echo` gives the prompt no entries, so
  an evaluation harness that sends the legacy integer still cannot read the
  reply. With `top_logprobs` absent the default is the llama.cpp one (twenty
  alternatives); OpenAI's chat route defaults to none. Not changed.
- **A logprobs request can change a seeded sampled reply** on a backend that
  samples on the GPU or runs MTP: it moves to the host sampler and plain decode,
  which draw from the same distribution but not the same tokens. Greedy output
  is the same. Not measured: how often they differ.
- **The normalizer's log is binary32** (`infr_core::math::ln`), because the
  platform `ln` is forbidden in production code (`no_platform_libm`); a binary64
  `ln` in `infr_core::math` would remove the last few 1e-7 of error.
- **Decision: a stray `</think>` in a streamed reply is content text.**
  `ChatStream` used to panic on one (and, pushed whole, drop the text before
  it). `split_think`, the non-streaming history parser, reads the text before a
  stray closer as reasoning; a stream can only match that by holding every
  reply's content back until it ends. The two now disagree on such a reply.
- **Not re-timed:** the tool-call parsers after their tracing was made opt-in (a
  review measured the always-tracing version at about ten times HEAD on a 148 KB
  reply, once, not in a quiet window).
- **Test nits not fixed:**
  `completions_route_matches_the_engine_on_a_real_model` binds port 0, drops the
  listener and lets the server bind (a race), because `infr_server::serve` takes
  an address, not a listener; `cached_qwen3_0_6b` repeats `infr-llama`'s
  crate-private `test_hub_gguf`. Fixing either needs a new public function or a
  dependency edge.
- **Not checked:** GPU, Metal, the parallel generator and Windows for the
  logprobs paths (read only); the real-model tests run on the CPU backend.

### B-MODEL-FORMATS — formats beyond GGUF: safetensors, FP8, MLX, EXL3 and more (2026-11-26, widened 2026-12-06)

**The plan is `docs/plan/31-model-formats.md`** (owner, 2026-12-06: "we will
need to add support for other formats as well"). It covers containers (Hugging
Face and diffusers directories, MLX, EXL3) and encodings (FP8, NVFP4 / MXFP4,
affine int, the Bonsai ternary packs). The 2026-11-26 decisions below still bind
it.

**Kind:** owner's decision of 2026-11-26; plan 31 S1 done 2026-12-06
(unquantised `qwen3` safetensors directories, in `infr-gguf`'s `hf` module), S2a
done 2026-12-06 (`qwen2`, and `infr pull` for a repo with no GGUF, in
`infr-hub`'s `hf_dir` module), S2b done 2026-12-06 (shape-only transforms,
tensors built at load, `lfm3`).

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
- **For a directory, the engine widens `.bias` and the short-convolution weight,
  and nothing else**: of what a directory can load today (qwen2, qwen3, lfm3),
  `wload` widens a bf16/f16 bias and a bf16 `shortconv.conv.weight` to f32, as
  the converter writes them; norms stay bf16. (`wload` widens more for other
  files: any non-F32 `ssm_conv1d` or `shortconv.conv` weight, and deepseek2's
  `attn_k_b` / `attn_v_b`, which it dequantizes.) All of it is checked on CPU
  only: the qwen2, qwen3 and lfm3 pair tests are bit-identical, and
  `bf16_biases_in_a_directory_run_as_their_f32_values` (`hf_safetensors.rs`) and
  `f16_qkv_biases_under_the_qwen2_permute_run_as_their_f32_values`
  (`seam/runner.rs`) hold the widened biases to their f32 values. No GPU backend
  has run a directory: not a widened bias, a bf16 norm, LFM3's widened conv
  weight or bf16 attention gate, nor the upload of a built `rope_freqs`.
- **A directory warns about less than its GGUF twin.** The CLI warns about
  `general.sampling.*` keys it does not apply (`unapplied_sampling_keys`); a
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
- **Rope scaling on `qwen3`:** a YaRN or linear `rope_scaling` is mapped onto
  the `rope.scaling.*` keys as the converter writes them, and `Config` refuses
  the load, as it does for a GGUF declaring them, until infr applies scaling on
  `qwen3` (`B-ROPE-SCALING`; `a_directory_declaring_yarn_is_refused_like_a_gguf`
  holds the directory to that).
- **Not run:** GPU (Vulkan, Metal) loads of a directory; a model large enough
  for the streaming tiers to page from safetensors shards.

- **EXL3 (ExLlamaV3's quantization format) is intended, not soon.** The owner
  first tabled it, then decided it is a good feature to support; issue #104 was
  told so on 2026-11-26 (safetensors first, EXL3 after, a plan and a dependency
  decision before either, and no pull requests for either until the plans
  exist). The contributor's fork has work on it (`exl3_dot.comp`,
  `exl3_hadamard.comp`, a branch `exl3-phase0-perplexity`), none of it reviewed
  here. Its reference has to be ExLlamaV3 itself, since llama.cpp does not read
  the format, and under the accuracy rule that comparison is designed first.
- **Loading models from safetensors is wanted** ("a given"), but not as an
  ad-hoc addition: it needs a plan under `docs/plan/` first. What the plan has
  to settle: which sources (a Hugging Face model directory with `config.json`
  and tokenizer files; which architectures map onto the seam's existing
  configs), full-precision only or with quantization at load, how weights stream
  from disk (the same disk to RAM to VRAM tiers as GGUF), where the CPU
  reference comes from (transformers, or llama.cpp on a converted file), and
  what it shares with the GGUF loader.
- **A dependency policy is owed with it.** Decide which new dependencies are
  acceptable and on what terms before either feature is planned in detail: the
  rules so far are case by case (a new dependency is the owner's call and lands
  as an optional feature; `gemm`/`image` were refused for PR #110 in favour of
  the seam and our own `crcbl-image`; `redb`/`redis` were refused for the KV
  store). The policy should say what earns a dependency (untrusted-format
  parsing someone else has hardened, versus arithmetic we already have), whether
  it must be optional, limits on its transitive tree, `unsafe` and licences
  (`deny.toml` exists), and whether a small format such as the safetensors
  header (a JSON header and raw tensors) is written here instead.

### B-LFM3-ROPE-TRANSFORMERS — transformers' in-tree LFM3 rotates every rope pair (2026-12-06)

**Kind:** behaviour that surprised us, settled; an upstream transformers
discrepancy, not an infr defect. Already reported upstream as
huggingface/transformers PR #50853 (2026-11-17), which LiquidAI acknowledged as
a known discrepancy to be fixed by changing the Hub config's `rope_type` to
`proportional`; infr's loader accepts both. With the owner's OK we added the
numbers below there (2026-12-06,
https://github.com/huggingface/transformers/pull/50853#issuecomment-7458072883)
instead of opening a duplicate. Nothing is owed.

`LiquidAI/LFM3-1.7B`'s `config.json` sets the full-attention rope to
`rope_type: default` with `partial_rotary_factor: 0.5`. llama.cpp's converter
writes `rope_freqs` (1.0 for the first 32 of 64 pairs, then 1e30), so the rest
stay unrotated, and infr does the same for a GGUF and for a directory. The
publisher's own modeling code does the same: the repo's `auto_map` files
(`modeling_lfm3.py`, `configuration_lfm3.py`), which the model card loads with
`trust_remote_code=True`, rotate the first `int(0.5 × head_dim) // 2` pairs on
the full head-dimension progression and zero the rest. Those files are not in
the cached snapshot (`infr pull` fetches only what the loader reads); they were
fetched from the repo into a session scratchpad and read, never run.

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
come from `cpu_prefill_matches_llama_debug_dump_lfm3` (`cpu_backend.rs`) on the
same dump (where that test then fails its F16-file bound, `LFM3_F16_MAX_ABS`
(`cpu_backend.rs`), because of llama.cpp's own BF16 offset below). The largest
absolute logit difference over infr's top-5 ids: 0.26 for transformers as
shipped, 0.0015 for transformers with the type forced to `proportional`. Against
llama.cpp over the whole vocabulary: as shipped, max |Δ| 0.48, KL 6.8e-3, top-5
4/5; `proportional`, max |Δ| 0.12, KL 3.0e-4, top-5 5/5; infr, max |Δ| 0.12,
top-5 5/5. llama.cpp's BF16 CPU path sits about 0.12 off both infr and
transformers, which agree with each other to f32 noise. So LFM3 runs correctly
in infr; transformers' in-tree class is a valid reference for this checkpoint
only with the type forced to `proportional`. The scripts (`oracle.py`,
`top5.py`) live only in a session scratchpad, which is not durable; rerun them
from this description.

### B-ACCURACY-AUDIT — default-on kernels that fail accuracy go default off (2026-11-26)

**Kind:** audit owed, started with two parameters; the owner's instruction of
2026-11-26: "If there are other kernels that are default on now, that fail due
to accuracy we should also switch them to default off."

The tolerance gate passes 14 of 14 on the two GPUs here at their defaults, so
nothing default-on fails on the tiers we can run natively. The tiers we cannot
run natively take other kernels by default, and those have only been measured
when a pull request forced them:

- **The emulated-dot tier** (drivers that do not report the packed int8 dot as
  accelerated: Polaris, Vega, older Intel): `gemm.kq_fma` (PR #112) failed
  gemma-3's row when forced and is now default off on every device (with no int8
  arm running, its float-row gap is fixed); `gemv.kq_fma` (PR #107, default on
  there) passes the whole gate forced but is further from the reference on
  gemma-3, inside its bound, so it stays on (the owner's rule: a kernel that
  passes its rows stays on). The figures are in B-KQ-FMA-GEMM-UNVERIFIED.
- **To do:** for every default that depends on a device fact (the tuning
  parameters in `tuning/families.rs` whose default is a rule, and every kernel
  tier chosen from capabilities: no f16 matrix units, no int8 dot at all,
  wave64-only, the integrated-GPU overrides), force that tier on the RX 7900 XTX
  and the integrated GPU where the hardware allows it and run the whole
  `gpu_seam_tolerance` gate. A parameter whose default-on value fails a row that
  its other value passes goes default off, with its figures in the changelog and
  here. One that stays inside its bound but sits further from the reference than
  its alternative is reported to the owner, not switched.
- **What forcing cannot show:** a driver's own code generation. A tier forced on
  RADV says what the kernels compute, not what a GCN card's driver does with
  them. Those rows need the hardware (the contributor has an RX 580).
- Which forcing knobs exist: `INFR_NO_COOPMAT=1` (honoured by the test helpers
  since the PR #112 follow-up), `INFR_TUNE=<param>=<value>`, and the
  `kernels.vulkan.*` switches. A tier with no forcing knob is a gap to list.

### B-PR-AUDIT-2026-11-26 — second pass over the pull requests merged this session (owner's request)

**Kind:** review owed, not started; the owner asked for it on 2026-11-26, to run
once the queued merges are in.

PRs #111, #112, #113, #114, #115, #116, and #117 and #118 once merged, each had
one fresh review plus a check of that review. Several findings since then came
from a second look, not the first: an explicit KV format priced without the
runner's alignment fallback, a rope dispatch site the fix missed, a test that
passed without the change it was added for, and a later pull request (#119) that
reverted a follow-up fix. So the merged changes get one more pass, by reviewers
that did not see the first reviews, looking for the same kinds of thing:

- a site with the same defect that the fix did not reach;
- a test that cannot fail, or does not exercise the line that changed;
- an estimate or gate that disagrees with what the code it guards really does;
- a claim in a comment, doc or changelog entry that the code does not bear out;
- an input the new code neither handles nor refuses;
- interactions between the merged changes themselves, and with our follow-ups.

Scope is the merge commits and our follow-up commits from `1b292bb5` on.
Findings go through the normal coder then reviewer flow.

**First part done 2026-11-26: #113, #114, #116 and our follow-up (`f492c19a`,
`fc8511e4`).** No case was found where an estimate prices a KV format pair other
than the one the runner allocates. Found while fixing that part's findings and
not fixed:

- **Other model dimensions still fall back silently on a wrong-typed value:**
  `meta_u64` returns `None` for a float or string, and keys such as
  `attention.key_length`, `rope.dimension_count` and `context_length` then take
  their defaults without a word. Only the KV head count readers refuse a wrong
  type now.
- **LFM3's `head_count_kv` refuses a negative entry as `holds I64(-1)`**
  (`lfm3_layer_kinds`), where the other readers say "must be positive"; it is
  refused either way. Its zeros are layer markers, so "positive" would misstate
  that key.
- **`qwen35::Cfg::from_gguf`** (the raw metadata parse only tests use) reads
  `head_count_kv` as a scalar with no check; it feeds no attention, so it was
  left.
- **Behaviour, not a bug:** llama.cpp does not refuse a KV head count that does
  not divide the head count at load either (`llama_hparams::n_gqa` truncates
  `n_head / n_head_kv`); its graph build aborts instead, on the
  `ggml_can_mul_mat` broadcast assert that both `ggml_mul_mat` and
  `ggml_flash_attn_ext` make (`ggml/src/ggml.c`).

To fix, none done yet:

5. **Older, lower:** the Vulkan prefill's `kvdeq_k`/`kvdeq_v` scratch for a
   non-f16 KV side (two buffers of two bytes an element, up to the full context)
   is priced by nothing (about 128 MiB for Qwen3-14B at 32768 tokens; not
   checked whether `ACT_RESERVE_PAD` absorbs it); the multi-GPU backends' names
   fail `kv_ladder_fmts`'s backend check, so a named KV format silently
   allocates f16 there; `infr bench` prints `kv f16` for an explicit q8_0, f32
   or turbo cache (`BenchPlacement.kv_q8` is only the auto-q8 pin).

**Second part done 2026-11-26: #111, #115, our rope follow-up and our MoE
outlier-quantizer commits.** No wrong-result defect found. The pair nobody had
reviewed together is clean: PR #111's prefetch writes only per-thread registers,
and the outlier term reads the current block's staged data and its own `hres`
entry.

Items 6 and 7 (the attention and expert-parallel remap grids, the recorder rope
oracle) are fixed. Left from them:

- **Plain `Recorder::dispatch` sites whose 1-D count can pass the guaranteed
  65,535 at a real shape, not changed** (each runs only where the tier is taken;
  RADV reports an x limit of 4,294,967,295, so nothing here can show a failure):
  the int8-coopmat prefill GEMMs (`matmul_i8cm_*`, `m/128 * n/16` workgroups:
  114,688 at an 8192-row chunk of a 28,672-wide FFN); the f16 coopmat GEMMs
  (`matmul_native_off`, `_f16a`, `_f32a`, `matmul_f8cm_*`, `matmul_bf16cm`, at
  most `m/64 * n/64`: 57,344 there, past the limit only above an 8192-row
  chunk); `matmul_native_cm8` (the Arc opt-in tier, on ANV, which enforces the
  minimum) at a multi-row lm_head; the flash-attention prefill's combine
  (`mpad * nh`, 524,288 at 8192 rows of 64 heads) and `tile_wg`; the split-KV
  combine in `attn_kv_split_impl` (`rows * nh * 4`, past the limit once
  `rows * nh` passes 16,383; whether that path takes so many rows was not
  checked). The fix is `dispatch_wide` plus the flat-index rebuild in each
  shader, which most of these do not have.
- **`moe_ep_band_remap` still records through plain `dispatch`:** its shader
  indexes by `gl_GlobalInvocationID.x`, so it cannot take `dispatch_wide`'s
  split without a shader change. Correctly sized it passes the limit only past
  4,194,240 assignments (a 524,288-row chunk at top-8).
- **Not reproduced:** the old remap's 65,536-workgroup grid at an 8192-row top-8
  chunk was shown by arithmetic, not on a device that enforces the minimum (no
  such device here). The resized remap was run on a real model only at world=1
  (Qwen3-30B-A3B Q4_K_M, `INFR_EXPERT_PARALLEL=Vulkan0`, greedy text the same
  with the old and new sizing); world=2 on a real model was not run, since the
  integrated GPU here lost the device holding the replicated 30B model before
  (`ep_matches_single_device_synthetic` covers world=2 on tiny experts).

- **A recorder dropped without `finish` leaks its segment timestamp pool:**
  under the validation layer,
  `embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `moe_topk_refuses_above_the_expert_ceiling` and
  `moe_topk_refuses_groups_it_cannot_route` each end in
  `VUID-vkDestroyDevice-device-05137`, "1 leaked objects … VkQueryPool", on both
  GPUs, on `5135b8b5` as well. Each test gets a refusal from a recorder op and
  drops the `Recorder` unfinished; `Recorder` has no `Drop`, and
  `seg_query_pool` is destroyed only on the finish and discard paths. Whether a
  production error path drops a recorder the same way was not checked.

To fix, none done yet:

8. **Builds no op-level test dispatches:** `native_gemm_mmq_q4k_xpg` (the paged
   64-row tile); the dense resident and `_streamed` builds are held to the host
   only at a loose bound and to each other bit for bit, on shared staging code;
   `moe_ffn_batched_experts_hi_switch` reaches one `_hi` tile at one superblock;
   nothing tests the layer-span `part_of_routed` mark in the seam's graph
   builder.
9. **To re-measure:** the cost of `quant_q8.experts_hi` (changelog and
   `docs/gpu-tolerance.md`, "Speed") was measured before PR #111, which adds
   prefetch registers to the `_hi` builds. The changelog entry for PR #111 says
   "instead of byte by byte", which is true of the scales only; activations and
   nibbles were word loads already.

The standing fact behind several of these: CI runs no Vulkan GPU test (it passes
`--include-ignored` for the Metal crate only), so every claim about a kernel
rests on local runs.

**Third part done 2026-11-26: #112, #117, #118 and their follow-ups**, by
reading (nothing run on a GPU). The kernel findings (the split-K sum pass past
the workgroup limit, `gemm.kq_fma` turning a breaching weight into an error, no
test of the adapter's split-K route) were fixed the same day. The shader's index
arithmetic was worked by hand for several shapes and found consistent; the
shared-memory figure matches the shader's arrays. To fix, none done yet:

10. **The MTP gating for penalties and `logit_bias` is unobservable, and the
    changelog describes it as live.** `mtp_enabled()` returns `false` (MTP is
    parked), yet a `Fixed` entry says an MTP-enabled model now applies a
    request's penalties and `logit_bias`, and the logprobs entries describe
    skipping the MTP draft-verify loop. Correct the wording. If MTP is
    un-parked: no MTP entry point (`generate_mtp_spec_*`) takes a `RequestCtx`,
    so that path would also ignore the request's temperature, top-p, top-k, seed
    and min-p, miss the stop-sequence abort, and never see the server's deadline
    or a disconnect; a slot would be held until `max_new`.
11. **`SpecMetalChat::generate` drops the penalties silently** (macOS, read from
    code, not run): `refuse_seam_only_fields` refuses `logit_bias`, `min_p` and
    `logprobs` but not `presence_penalty`, `frequency_penalty` or
    `repeat_penalty`, and `generate_metal_spec` gets no request. Refuse them
    there or apply them.
12. **`/v1/completions` parsing:** `prompt: []` answers "batched prompts are not
    supported" (an empty array matches the batched arm) where "prompt is
    required" is meant; `n`, `best_of` and the legacy `logprobs` count are plain
    integers, so `"n": 1.0` is a generic body-parse 400 where the chat route
    accepts it.

Not looked at in the third part: the tolerance-doc and harness edits of
`022f34c9`; whether resident buffers and streamed arena slots leave the few
bytes of tail slack the Q4_0 decoder reads past a weight's last block (the same
pattern the existing word-load decoders use); `cancel_on_hangup`, `arm_deadline`
and `DoneGuard` beyond their call sites; the Metal backend; the CI workflow
edits.

### B-KQ-FMA-GEMM-UNVERIFIED — `gemm.kq_fma` stays off until it passes the float rows and the prefill is f32 throughout (2026-11-26)

**Kind:** open work; plan 12's S4. PR 112's fp32 K-quant prefill GEMM
(`native_gemm_kq_fma`, chosen in `nc_gemm_choice` through `kq_fma_plan`) is on
`main` as the tuning parameter `gemm.kq_fma`, off by default on every device
(the owner's accuracy rule, B-DECISIONS-2026-11-26: a default-on kernel that
fails a row its alternative passes goes off).

**Where no int8 arm runs it now passes the float rows (fixed 2026-11-27, first
measured under RADV on 2026-11-26).** It had put gemma-3 at worst KL 2.65e-3 on
the integrated Ryzen GPU against its FloatNoCoopmat bound of 1.8e-3. The cause
was its summation, one f32 running sum per output over the whole `k` range; it
now Kahan-adds 32-element partials, and its split-K path sums the slices with
`splitk_reduce_kahan`. Under RADV on Linux, gemma-3's float rows measure 3.4e-4
on the integrated GPU and 1.5e-4 on the RX 7900 XTX (the GEMV: 7.1e-4 on both);
the AMD Windows driver's figures are in the next paragraph. The method, the
per-Linear figures and every gated model's before and after are in
`docs/gpu-tolerance.md`, "The fp32 K-quant prefill GEMM in the float runs".
`nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
`nc_kq_fma_splitk_is_as_accurate_as_the_gemv` (`nc_gemm_parity.rs`) hold both
paths to the GEMV's error against an f64 host reference, and to a bound against
that reference itself (`KQ_FMA_REL_BOUND_EPS`).

**The int8 mix is closed (2026-12-03).** `nc_gemm_choice` now takes the graph
and picks the tile only when the prefill is f32 throughout
(`prefill_is_f32_only`: no prefill `Linear` on an int8 `mrow` arm, no dp4a `mmq`
tile for a weight the tile cannot serve, no `Op::MoeFfn` past `moe.small_m`;
decode rows do not count), with the multi-row decision behind one shared
`mrow_arm` predicate. Reproduced first under RADV on the RX 7900 XTX with the
cooperative-matrix tier masked (`INFR_NO_COOPMAT=1`, the stand-in this entry
already used): gemma-3's `gpu` row measured prefill `kl_max` 0.7447 at position
13 against the 0.52 bound, with `native_gemm_kq_fma_q4k_t64`/`_q6k_t64` beside
`native_gemm_mmq_q5_0`/`_q8_0`; after the gate, `gemm.kq_fma=true` builds no
such kernel there and reproduces the default's 0.5175 / 6.3767e-2 / 0.684093 to
the digit. Where the prefill has no int8 arm the tile still engages: Qwen3-0.6B
Q4_K_M prefill `kl_max` 3.0e-6, 2.7e-6 and 1.9e-5 over three prompts, and
Qwen3-30B-A3B builds no tile (its experts are int8).

**Nothing is on by default yet.** No device class has a measured row: RX 580
(real GCN), Intel Arc without f16 cooperative matrices and the MX550 each need
one, plus the prefill speed A/B this entry lists. The XTX under
`INFR_NO_COOPMAT=1` is a stand-in, not a class. The entries below stay as the
record of the mix and of the Windows `moe_float` bit-identity failure.

**On the NVIDIA MX550 too (2026-11-30):** with `gemm.kq_fma` on where int8 arms
run, gemma-3-1b-it Q4_K_M's `gpu` rows fail at prefill KL 1.19 against a 0.52
bound, while its float configurations, where no int8 arm runs, pass
(B-MX550-FLOAT-FORWARD has the figures).

**Under the AMD Windows driver, on both GPUs (2026-11-27):** the
`nc_gemm_parity` tests and the split-K, reduce and `kq_fma` tests of the
`infr-vulkan` lib pass on each, and each new test was seen to fail on the
integrated GPU against a changed kernel. The whole `gpu_seam_tolerance` set ran
on each at the defaults and with the parameter on, with and without
`INFR_NO_COOPMAT=1` (the routed-expert test not under `INFR_NO_COOPMAT=1`, and
the integrated GPU not under `INFR_NO_COOPMAT=1` alone); with the parameter on,
nothing fails that does not fail without it except gemma-3's Int8 rows and, on
the integrated GPU, the greedy check of gemma-3's Int8 run. **The gemma-3 float
figures are not RADV's.** Integrated GPU: GEMV 1.6e-3, contributed tile 2.6e-3,
fixed tile 7.8e-4: RADV's order, with the GEMV and the fixed tile at about twice
RADV's values and the contributed tile at RADV's (2.65e-3). RX 7900 XTX: GEMV
3.0e-4, contributed tile 1.7e-3, fixed tile 4.8e-4, so there the fixed tile is
further from the reference than the GEMV, inside the row's 1.8e-3, while per op
it is closer on every case of the accuracy tests on that card. Not looked into;
it is a reason not to read "closer than the GEMV" as a property of the tile on
every driver, and something S1 of plan 16 should look at before the tile goes on
under Float. The figures and the list of what was not run are in
`docs/gpu-tolerance.md`, same section. Two gate tests fail under this driver at
the defaults, with or without this change: B-GEMMA3-FLOAT-GREEDY-WIN-IGPU and
B-MOE-FLOAT-BITS-WIN-XTX.

**Why it is off.** It moves only the Q4_0/Q4_K/Q6_K prefill Linears with
`in_f % 256 == 0` to f32; everything else on that tier stays on the int8 `mmq`
tile. On gemma-3-1b Q4_K_M that mix measured further from the CPU reference than
all-int8: worst prefill KL 0.31 to 0.74 at position 13 of prompt 1, past the
Int8 row's 0.52 (the table and the method are in `docs/gpu-tolerance.md`,
"Mixing f32 and int8 prefill Linears"; forced on the RX 7900 XTX with
`INFR_NO_COOPMAT=1`, not on a GCN card). The f32 dequant GEMV given the same
Linears lands further out (1.12), and the Float rows with the new kernel pass on
both GPUs, so the mix, not either kernel, explains this figure. The summation
fix above moved the mix further out again, as the GEMV did: gemma-3's Int8 row
under `INFR_NO_COOPMAT=1` with `gemm.kq_fma` on, worst prefill KL of prompt 1,
0.74 to 1.19 on the RX 7900 XTX and 0.67 to 1.22 on the integrated GPU. The more
exact the f32 Linears, the further the mix sits from the reference, which fits
the cancellation guess under "Also open" and does not prove it. Ruled out by
runs that did not move the figures: the activation memo, split-K, the kernel at
gemma-3's shapes.

**The int8 mix is gated out instead (2026-12-03).** `nc_gemm_choice` now chooses
the fp32 K-quant tile only when the whole prefill runs f32:
`prefill_is_f32_only` refuses the graph when any `Op::Linear` of more than one
row takes an int8-activation arm — the int8 multi-row GEMV (`mrow_arm`, the same
predicate the Linear routing now calls) or the dp4a `mmq` tile for a weight the
tile cannot cover (Q5_0/Q8_0, a K-quant whose `in_f` is not a multiple of 256) —
or when any `Op::MoeFfn` past `moe.small_m` can run the batched int8 expert
GEMMs. Decode rows are not part of the phase and do not count. The GPU-free
tests `the_fp32_kq_tile_is_chosen_only_into_an_f32_prefill` and
`an_int8_multi_row_gemv_keeps_the_fp32_tile_out_of_the_prefill` (plus
`a_routed_expert_prefill_past_the_small_batch_threshold_is_not_f32_only`) assert
the exact choices and were seen to fail on the pre-gate choice.

Measured 2026-12-03 under RADV (Mesa 26.3.1, RX 7900 XTX, `INFR_NO_COOPMAT=1` as
the non-coopmat stand-in), gemma-3-1b Q4_K_M prompt 1, the harness's `gpu`
configuration. With `gemm.kq_fma` forced on and no gate: prefill worst KL 0.7447
at position 13 (bound 0.52), mean 8.00e-2, cosine 0.695 — the size the entry
records before the summation fix, not the 1.19 it records after it (the
difference is not explained here). With the gate: the same run builds no
`native_gemm_kq_fma` kernel and measures the default's values to the digit
(kl_max 0.5175, mean 6.3767e-2, cosine 0.684093). **The default itself is
outside the Int8 row's mean and cosine bounds on that forced configuration**
(6.3767e-2 against 2.7e-2 and 0.684093 against 0.7106, with the parameter on or
off; `infr tune check` fails it), which is a separate finding — the row's
worst-KL bound alone (0.5175 < 0.52) does not show it. Qwen3-0.6B Q4_K_M does
take the tile (every `in_f` a multiple of 256): prefill worst KL 3.0e-6, 2.7e-6
and 1.9e-5 on prompts 0-2, its kernels the `native_gemm_kq_fma_*` tiles.
Qwen3-30B-A3B with the parameter on builds no tile either (its expert GEMMs are
int8), prefill worst KL 7.3e-4 on prompt 0. **The default stays off:** no device
class that takes this tier has a measured row. Owed, each with the prefill speed
A/B the entry already lists: GCN (RX 580), Intel Arc without f16 coopmat, and
the MX550.

**The owner's direction is a full float lineup on every GPU without a natively
accelerated int8 dot** (plan 16: what each class runs today and what is
missing). **To turn it on by default, the tier's prefill has to be f32
throughout:** an f32 tile for what `nc_gemm_choice` still sends to `mmq` there.
On gemma-3 (the choice log of the forced run) that is Q5_0 (q/k/v, gate/up) and
Q8_0 (v, the head), plus any Q4_0/Q4_K/Q6_K Linear whose `in_f` is not a
multiple of 256 (gemma-3's are all `in_f = 1152`). In general it is every format
of `infr_core::tensor::MOE_MMQ_DTYPES` the f32 tile does not cover. Then the run
is in the Float class, and once the tile meets the float rows the default can be
on there.

Also open:

- **No speed figure exists for the compensated tile.** It holds a second
  accumulator set per thread and does three more adds per 32 FMAs, and the
  compensated reduce three more adds per plane; only those carry `NoContraction`
  (`kahanStep`; the fix's first form, inline `precise`, had marked the whole
  kernel, dequantization included, see `docs/gpu-tolerance.md`, "The fix"). A
  quiet-window A/B of prefill (the two builds alternated, on each GPU) is owed
  before the parameter is recommended to anyone for speed; the contributor's
  figures in `CHANGELOG.md` are of the tile before the fix.
- **An overflowed sum is now NaN where it was inf.** Once a 32-element partial
  or the running sum reaches ±inf, the Kahan compensation is inf − inf, so the
  tile (and `splitk_reduce_kahan`, the same way across planes) writes NaN where
  the plain sum wrote inf. Read from the arithmetic, not run. It arises only
  when an output has already left f32's range, and the next normalization turns
  an inf into NaN anyway, so nothing was changed. A guard that keeps inf as inf
  without touching a finite sum's bits would be a select on `isinf(t)` zeroing
  the carry: one compare and select per accumulator per 32 FMAs in the tile, one
  per plane in the reduce; its cost is not measured. The owner's call.
- **The compensated reduce has no wide-split case.** The bit-identity test of
  split grids in `recorder.rs` (the case list that names `splitk_reduce` through
  `matmul_native_splitk`) has no case for `splitk_reduce_kahan`. It would go
  through `matmul_kq_fma_splitk` with a Q4_K weight and a grid wide enough to
  split; the split-K sum's two-dimensional grid is covered by
  `kq_fma_split_k_sum_past_the_limit_splits`, which checks the recorded grid and
  the host within the tile's bound, not that the split grid writes the unsplit
  grid's bytes.
- **Not established why the mix is worse than all-int8.** The guess, untested:
  error cancellation between the int8 Linears that a partial switch to f32
  breaks.
- **All-int8 gemma-3 is already at worst KL 0.31 at position 13** on this tier,
  an accuracy gap of its own; it belongs to the int8 investigation in
  B-DECISIONS-2026-11-26 ("the remaining routing gap"), not repeated here.
- **`gemv.kq_fma` (decode, PR 107, on by default on that tier) has the same
  shape**: f32 decode GEMVs for Q4_K/Q6_K among int8 ones. The whole
  `gpu_seam_tolerance` gate on the RX 7900 XTX under `INFR_NO_COOPMAT=1`, with
  `gemm.kq_fma` off, passes 14 of 14 both with `INFR_TUNE=gemv.kq_fma=false` and
  `=true`, so the default was left on. Int8 `gpu` row, decode rows, worst KL off
  against on: gemma-3-1b is further out with it on at every prompt (prompt 0
  1.52e-2 to 1.61e-2, prompt 1 6.04e-2 to 9.06e-2, prompt 2 0.173 to 0.189; mean
  KL 3.80e-3 to 4.29e-3, 1.24e-2 to 1.30e-2, 6.77e-3 to 7.15e-3), all inside its
  bounds; Qwen3-0.6B (worst 0.20 to 0.61 times off's), Qwen3.5-0.8B (0.08 to
  0.31 times), ERNIE-0.3B Q4 (0.35 to 1.03 times) and LFM3 Q4 (0.55 to 1.08
  times) mostly come closer. Whether gemma-3's smaller margin is acceptable is
  the owner's call; S8's full float lineup would make the question moot.
- `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` skipped as a
  whole on the integrated GPU under `INFR_TUNE=gemv.kq_fma=true` ("ernie-21b-moe
  cannot run on this device") where the default run went through; not looked
  into.
- Not verified: pp512 against llama.cpp and a profile on the GCN tier itself
  (needs the card; the contributor's speed figures are in `CHANGELOG.md`); the
  shared-memory check and the wide-grid fallback ran only on fixtures,
  `kq_fma_plan` tests and a synthetic `maxComputeWorkGroupCount[0]`
  (`TEST_KERNEL_LIMITS`).

### B-SPLITK-REDUCE-KAHAN — the cooperative-matrix split-K GEMM could take the compensated reduce (2026-11-26)

**Kind:** decision for the owner, with the work it would take; nothing broken.

`splitk_reduce.comp` now has two builds: the plain one (`splitk_reduce`, an
in-order f32 sum of the k-slice planes) and `-DKAHAN` (`splitk_reduce_kahan`,
Kahan-compensated). Only the fp32 K-quant tile's split-K path
(`Recorder::matmul_kq_fma_splitk_at`) takes the compensated build. The
cooperative-matrix split-K GEMM (`Recorder::matmul_native_splitk`, on by default
on our GPUs) keeps the plain build bit for bit
(`recorder::tests::splitk_reduce_builds_match_their_host_sums` holds each build
to a host emulation of its own sum, bitwise).

**What the compensated reduce did for the K-quant tile.** Per Linear, against an
f64 host reference, counting the Linears whose RMS error is above the per-row
GEMV's on the same activations (gemma-3-1b: 52 Linears, Qwen3-0.6B: 196, one
prompt, the integrated GPU; the slice sums are the fixed tile's either way):

| Model   | Slices | Linears counted        | Plain reduce      | Compensated reduce |
| ------- | ------ | ---------------------- | ----------------- | ------------------ |
| gemma-3 | 4      | the 26 with `k` = 1024 | 2 of 26, GPU      | 0 of 26, GPU       |
| Qwen3   | 4      | all 196                | 5 of 196, emul.   | 0 of 196, GPU      |
| gemma-3 | 8      | all 52                 | 32 of 52, emul.   | 2 of 52, emul.     |
| Qwen3   | 8      | all 196                | 155 of 196, emul. | no figure          |
| Qwen3   | 8      | the 28 with `k` = 2048 | no figure         | 0 of 28, GPU       |

"GPU" is the kernel run on the integrated GPU under RADV; "emul." is a host
emulation of the same sum, which matched the GPU bit for bit wherever both ran
(under RADV; not compared on another driver). The two Qwen3 rows at 8 slices are
different sets of Linears and are not a before and after of each other. gemma-3
at 8 slices exists only in emulation: its `k` values are 1024 and 6912, and the
plan picks at most 4 slices for the first and none for the second
(`kq_fma_split_plan` keeps every slice a multiple of 256). So the compensated
reduce is not at or below the GEMV everywhere: in emulation it leaves 2 of
gemma-3's 52 Linears above it at a slice count the plan does not pick for them.

**For the cooperative-matrix path, what it would need:** the tolerance gate on
both GPUs with that path on the compensated build (the Float and Int8 rows of
every gated model, against today's figures), and a speed A/B of prefill in a
quiet window, since the compensated sum costs three more adds per plane. Not
measured: whether its plain sum costs it anything against the reference today.

### B-ANV-F16-ROUNDTRIP-FOLD — Mesa folds an f16 round trip back to f32 (2026-11-29)

**Kind:** findings left by the fix, not fixed.

Mesa's NIR treats `f2f32(f2f16(x))` as foldable to `x` unless the conversions
are marked exact, and on ANV it does fold it. GLSL has no way to mark a
conversion exact (`precise` decorates the arithmetic, not `OpFConvert`). That
broke the two-code quantizer's block-sum remainder (fixed in `edd85852`:
`quant_q8.comp`'s `-DLO` build now rounds with `f16_round`, on the bits). Seen
in an `INTEL_DEBUG=cs` NIR dump on the Raptor Lake-U iGPU; a variant with only
those two `OpFConvert`s decorated `NoContraction` kept them. Left:

- **`mlround` in `attn_partial.comp`.** It rounds the inline dequant through
  `f16vec4` so that it matches the f16 prepass bit for bit, and its comment says
  that round survives. In the NIR dump of the inline Q4_0 `attn_partial` build
  on ANV there is no `f2f16` after `d*(nib-8)`, so the round is folded there and
  the inline path can differ from the prepass (inferred, not observed). Not an
  accuracy defect: the folded value is closer to the exact dequant. No test
  shows it on that device: `attn_partial_mainline_matches_prepass` uses blocks
  with `d = 1.0`, where every value is exact in f16; `kv_addr_parity` is the
  byte-identity check that would. Fixing it means bit-op rounding in the decode
  attention loop, which needs a perf measurement and a test with non-trivial
  scales.
- **A driver that flushes f16 denormals.** `f16_round` keeps an f16 subnormal
  block sum (under 2^-14) that such a driver's `sact` store or read could flush
  to 0, so `sact + slo` would then miss it, by at most 6.1e-5 absolute.
  Theoretical: the devices that run `gemm.mmq_lo` keep f16 denormals, and a
  flushing device would flush a subnormal `dact` too.

### B-DP4A-GEMMA3-INT8 — gemma-3's int8 rows on the non-coopmat dp4a tier: what the two-code fix leaves (2026-11-28)

**Kind:** findings, unfinished checks, a tuning candidate.

Localized and fixed on the Windows machine (the Ryzen integrated GPU, and the RX
7900 XTX with `INFR_NO_COOPMAT=1`, AMD proprietary driver 2.0.353):
`docs/gpu-tolerance.md`, "gemma-3 on the non-coopmat dp4a tier". The prefill
GEMM of that tier (`NcGemm::Mmq`) runs on two int8 codes per activation when the
Vulkan tuning parameter `gemm.mmq_lo` is on. It is off by default: both AMD
devices pass gemma-3's gate on one code at `infr tune check`'s prompts, so they
keep the speed. What is left:

- **The dp4a K-quant tile off on the RX 7900 XTX without coopmat** (the AMD
  session, 2026-11-29, `a314dafc`, AMD Windows driver 2.0.353, `infr bench -r 3`
  pp512, 4 rounds flipped, load 0.1 to 9.7%): the figures are in
  `perf/devices/rx7900xtx-amdwin.md` and `perf/devices/raphael-amdwin.md`.
  gemma-3 passes either way with two codes. No row: no shipped default runs that
  path there. The Ryzen iGPU wants the tile on.
- **Intel Xe1 under ANV: the class row is swapped; MoE is unchecked there.**
  `intel-xe-lp-anv-integrated-mmq-lo` sets `gemm.mmq_lo = true` in place of the
  former `device.i8_dot = false` row, gated on the Raptor Lake-U iGPU on
  2026-11-28 (the row's source holds the runs). The routed experts' `_xp` GEMMs,
  which `gemm.mmq_lo` does not reach, run on one int8 code again on that class,
  and no MoE model was checked there: the smallest MoE the engine supports,
  ERNIE-4.5-21B-A3B Q4_K_M (about 13 GB), does not fit the gate laptop's 15 GiB
  of host memory. The owner chose to land the row with that gap open. To close
  it:
  `infr tune check --dev <Intel iGPU> unsloth/ERNIE-4.5-21B-A3B-PT-GGUF:Q4_K_M`
  on an Intel Xe1 machine with enough memory, or on a smaller MoE once one is
  supported; if it fails, a row can turn `device.i8_dot` off again.
- **One code on gemma-3 has no Intel kernel defect behind it; it is that
  fragile** (investigated 2026-11-29 on the Raptor Lake-U iGPU, Mesa ANV, `main`
  at `d0c9ab18`, `INFR_TUNE=gemm.mmq_lo=false`, reference cache on). The gate
  fails it on two prompts:
  - **Prompt 2 (180 tokens):** prefill mean 5.69e-2, worst 0.59 at position 155.
    With `--set kernels.vulkan.dp4a_kq=false` (now
    `INFR_TUNE=gemm.dp4a_kq=false`) it is 6.17e-3, which matches the CPU
    simulation of exact one-code quantization on that prompt (`cpu_act_quant`'s
    `per_position_against_the_reference`, scheme `32:0:0:127`, on the gate's
    prompts: a mean of 6.1e-3 from position 2 on, the decoded positions
    included). Every other check found the tile correct:
    - `dp4a_kq_matches_its_decomposition`, run at `ffn_down`'s shape (K 6912, N
      1152, M 180): worst 4.1e-8 to 5.2e-8 of the term sum.
    - On gemma-3's real `ffn_down` weights (layers 0, 3, 8, 12, 20 and 25), fed
      the CPU run's real prompt-2 activations, at M 180 (and 128 for layers 0, 8
      and 20), it is as accurate against the decomposition as the `mmq` tile:
      7.7e-6 to 2.7e-5 of the row RMS for both. `attn_output` was checked on
      real weights with synthetic activations only.
    - `debug.full_barrier=true` leaves every value bit-identical.
    - In the model, the `mmq` tile overwriting its output restores 6.17e-3 bit
      for bit, so it writes nothing outside its output.
    - In the model, on the same inputs, the two tiles' outputs differ by at most
      3.7e-5 of the row RMS (median 3.6e-6, 156 dispatches), with no non-finite
      scale or sum.

    So a last-bit change in one GEMM moves the prompt's KL ninefold. On AMD (the
    Windows session, the same build) the same switch moves prompt 2 the other
    way: the Ryzen iGPU from 9.06e-3 to 1.62e-2, the 7900 XTX without coopmat
    from 5.3e-3 to 7.5e-3. Changing the chunk height does not test this: each
    tile sums a row in an order that does not depend on the chunk, and prompt 2
    stayed at 5.65e-2 at 96, 160 and 180 rows.

  - **Prompt 1 (33 tokens):** 3.36e-2 with either tile. It never reaches
    `dp4a_kq` (`DP4A_KQ_MIN_ROWS`). The 7900 XTX without coopmat fails the same
    prompt at 5.97e-2, the Ryzen iGPU passes it at 6.0e-3, and both run the same
    kernels. Intel, the XTX and the CPU simulation all peak at position 13
    (0.22, 0.36, 1.37).

  What it means: whether gemma-3 passes on one code depends on last-bit
  rounding, not on a kernel being wrong. No kernel fix makes it pass reliably.
  What would: a better one-code scheme, such as the `-DHI` outlier split applied
  to the dense prefill (not measured), or two codes (`gemm.mmq_lo`, shipped for
  this class). Intel being four to six times AMD's figures is this scatter, not
  a defect.

  llama.cpp (`ref/llama.cpp` at `9fa7a33cb`) runs the same scheme on this iGPU:
  its Vulkan backend reports `int dot: 1 | matrix cores: none` and quantizes
  every quantized matmul's activations to `Q8_1`, one int8 code per element in
  32-element blocks. Its `llama-perplexity --kl-divergence` on gemma-3-1b
  Q4_K_M, against its own float run (`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`),
  16 chunks of 512 tokens of this repo's README and `docs/gpu-tolerance.md`:
  mean KLD 5.15e-3, 99th percentile 4.40e-2, maximum 1.27; with `-ub 32`,
  4.82e-3 and maximum 0.61; its CPU backend 4.70e-3 and maximum 0.38. It has no
  gate, and a maximum of 1.27 is past the gate's 0.52 per-position bound for
  this model.

- **The RX 7900 XTX without coopmat fails gemma-3's Int8 row on one code at
  `measure_gpu_tolerance`'s 33-token prompt** (prefill mean 5.97e-2 over
  2.7e-2), while `infr tune check` passed it in the localization runs (prefill
  mean 1.35e-2). The device runs coopmat at its defaults, so no row was added
  (the owner's call); a device class that runs this tier for real and sits that
  close to the bound would want the parameter.
- **The two-code tests skip where the int8 dot is off**:
  `two_code_gemms_match_the_exact_dot`,
  `two_code_quantizer_matches_the_plain_one_at_f16_range_edges`,
  `int8_kernels_keep_f16_subnormal_scales` and `two_code_linear.rs`'s
  `mmq_lo_runs_two_codes_through_the_adapter` need `caps.i8_dot`. The streamed
  tests in `streamed_nc_gemm.rs` skip on a coopmat device unless
  `INFR_NO_COOPMAT=1`.
- **f16 subnormal scales are not the Intel cause.**
  `int8_kernels_keep_f16_subnormal_scales` passes on Intel (RPL-U, Mesa 26.3.1
  ANV, the Intel session's run of an earlier build of the test, worst error
  9.6e-8 of the term sum) as on both AMD devices. A driver that flushed them
  would still lose decode accuracy; the fix for one is a `DenormPreserve`
  (16-bit) declaration armed by a probe, as `arm_f16_rounding` arms
  round-to-nearest. Not built. `store_q8.comp` (the q8 KV cache) stores its
  block scales the same way.
- **The int8 decode GEMVs keep one code** (`mmv`, `mmv_mw`, `mrow`): with two
  codes in the prefill, gemma-3's decode means stay at 9e-5 to 1.5e-2, all of it
  theirs. Two codes there would read each weight twice per token; the option, if
  a device needs it, is a fused kernel that reads the weight once for both.
- **The routed experts' batched GEMMs keep one code** (the `_xp` tiles), as do
  the int8 coopmat K-quant GEMM and the coopmat tier's own Q4_K `mmq` arm.
- **Tuning candidate: `TILE_BKS=1` in the dp4a K-quant GEMM's two-code build**
  (`native_gemm_dp4a_{q4k,q5k,q6k}_lo`, one k block staged per step): a scratch
  build of the first two-code build ran Qwen3-1.7B pp512 faster with it on the
  7900 XTX without coopmat and slower on the integrated GPU, in single runs
  whose output was not recorded, so no figure is quoted. It wants a per-device
  tuning parameter and a proper A/B on the fixed build. Two codes on the
  32-element formats only was measured and dropped (ten times the distance); no
  way of skipping the second code per block was found that keeps a guarantee.
- **Not understood:** a scratch build that raised f16-subnormal block scales to
  the least normal value moved prompt 1's prefill rows, where a NaN-scale build
  shows no block with a subnormal scale, while a synthetic comparison found its
  other blocks bitwise unchanged.
- **`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` fails on the
  RX 7900 XTX** ("ernie-21b-moe: mmv_mw.moe_float (shipped on) changed the
  logits bits", B-MOE-FLOAT-BITS-WIN-XTX's text), with `INFR_NO_COOPMAT=1` (on
  the first build, which ran two codes there by default) and at the defaults on
  `0642de45` plus the change. At the defaults the two-code path is not reached,
  so the change is not its cause there; without coopmat it was not run without
  the change.
- **`slo` in f32 costs the integrated GPU about 2.6% of Qwen3-1.7B pp512 with
  two codes on**: 138.87 to 135.22 t/s under `agent-lock perf` (six rounds,
  total CPU load 1.5 to 9.1%), the f16 build based on `main` at `3cadb520`
  against the branch tip based on `2ce44bc1`, so `main`'s changes between the
  bases are not separated out. gemma-3-1b measured −0.3% and the 7900 XTX
  without coopmat −0.6%/+0.4% in a busier window. Storing the integer part as
  int16 beside an f16 correction takes the same four bytes per block, so the
  lead is the read itself: the dp4a K-quant GEMM's staging of `slo`
  (`kq_stage.glsl`'s `pre_as2`), which Qwen3's Q4_K/Q6_K Linears go through. The
  parameter is off by default, so no shipped default pays it.
- **A single NaN among finite values is not covered at the quantizer:** both AMD
  devices' subgroup max drops it, so `quant_q8`'s plain and `-DLO` builds alike
  give the block a finite scale (the NaN element's code is whatever the device's
  float-to-int conversion makes of it). An all-NaN block is covered by
  `two_code_quantizer_matches_the_plain_one_at_f16_range_edges`.
- **Not run:** Intel ANV with the fix, RADV, GCN. B-GEMMA3-FLOAT-GREEDY-WIN-IGPU
  (the iGPU's `gpu-float` greedy run, which `infr tune check` still reports
  outside tolerance on a build based on `main` at `3cadb520` with two codes,
  fused or two-pass; one code was not run there) is a different symptom and was
  not looked at.

### B-GEMMA3-FLOAT-GREEDY-WIN-IGPU — gemma-3's float greedy check fails on the integrated GPU under the AMD Windows driver (2026-11-27)

**Kind:** failing gate test at the shipped defaults, on `main`; not diagnosed.

**Reproduced on a second machine (2026-11-29):** the windows-9060xt-infr box's
Ryzen 5 7600 iGPU (`0x164e`, AMD proprietary 26.11.2, driverVersion 2.0.353)
fails it with the same figures, 95 of 126 and an 8.311-nat widest miss
(`Summary [1439.121s] 14 tests run: 13 passed, 1 failed`, `main` at `d82a7611`),
and again with `INFR_TOL_REFCACHE=verify`, which flagged no stored reference as
differing, so a stale cached reference is ruled out. The RX 9060 XT on the same
machine and driver passes all 14 `gpu_seam_tolerance` tests.

`INFR_DEV=Vulkan1 cargo nextest run --release --run-ignored all --test-threads 1 -E 'test(gpu_seam_tolerance_gemma3)'`
fails on the Ryzen integrated GPU ("AMD Radeon(TM) Graphics") under the AMD
Windows driver (AMD proprietary 2.0.353, `driverInfo` "25.10.42 (AMD proprietary
shader compiler)", read with `vulkaninfo --summary`), Windows 11, reference
cache on: "gpu-float chat prompt greedy: the greedy token differs from the
reference's at positions [13 to 23, 25 to 28, 30 to 45], each with a reference
margin over 0.25 nats". The float run's greedy summary is 95 of 126 tokens the
reference's, widest miss at an 8.311-nat margin. On that chat prompt the Int8
run's generation ends on an end token after 9 tokens (and its greedy check
passes, 67 of 67); the float run's goes the full 33 without one. Every
teacher-forced row of the same test passes: the float runs' worst KL is 1.617e-3
(prompt 1, prefill, position 13) against a bound of 1.8e-3, which under RADV
measures 7.1e-4.

Seen twice with the same failure text and figures: on `main` at `2813f6e4`, and
on the compensated-sum change on top of it with `gemm.kq_fma` at its default
(off), where none of the changed kernels is built. With
`INFR_TUNE=gemm.kq_fma=true` the float greedy check fails the same way (95 of
126), and so does the Int8 run's (60 of 84), beside the Int8 rows that the
parameter is known to fail (B-KQ-FMA-GEMM-UNVERIFIED).

The same test passes on the RX 7900 XTX under the same driver, the same day (the
gate at the defaults, 13 of 13 without the routed-expert test). Not known: which
kernel the production float decode takes on the integrated GPU that the
teacher-forced decode rows do not, and when it started (no earlier Windows run
of this test on this device was looked for). The first thing to do is the float
run's greedy tokens and logits at position 13 of the chat prompt against the
reference's.

### B-MOE-FLOAT-BITS-WIN-XTX — the routed-expert decode switch test fails on the RX 7900 XTX under the AMD Windows driver (2026-11-27)

**Kind:** failing gate test at the shipped defaults, on `main`; not diagnosed.

`INFR_DEV=Vulkan0 cargo nextest run --release --run-ignored all --test-threads 1 -E 'test(gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only)'`
fails on the RX 7900 XTX under the AMD Windows driver (AMD proprietary 2.0.353,
`driverInfo` "25.10.36 (LLPC)", read with `vulkaninfo --summary`), Windows 11:
"ernie-21b-moe: mmv_mw.moe_float (shipped on) changed the logits bits". That
assertion comes after the one on the kernels, so the shipped run of
ERNIE-4.5-21B-A3B built the kernels of `gpu-dense-decode-float` and gave other
logits bits; the Qwen3-0.6B half of the test had passed by then. Seen once on
`main` at `2813f6e4` and twice on the compensated-sum change on top of it (at
the defaults and with `INFR_TUNE=gemm.kq_fma=true`), the same text each time. On
the integrated GPU under the same driver the test passes, at the defaults and
with the parameter on (both models ran, no skip).

Not known: whether two runs of one configuration agree bit for bit on that card
and driver (the test compares two configurations and does not run either twice),
which is the first thing to check, and how far apart the two runs' logits are.

### B-WIN-VRAM-LIMIT — `vram_limit_tests` fail on both GPUs under the AMD Windows driver (2026-11-28)

**Kind:** failing ignored GPU tests at the shipped defaults, on `main`; not
diagnosed. Seen on `72e8d84f` and identical on the change tested on top of it,
so not caused by that change; not re-run since.

- **RX 7900 XTX (Vulkan0):** six tests in `seam::model::vram_limit_tests::tests`
  fail because the room left under the test's VRAM limit comes out as zero:
  `clamped_default_ctx_allocates_its_estimate`,
  `clamped_kv_opens_no_pooled_block`,
  `explicit_ctx_f16_cannot_hold_is_served_in_q8`,
  `explicit_ctx_short_of_the_room_after_the_weights_is_refused`,
  `overflow_spills_a_second_slot_past_the_reserve` and
  `overflow_spills_the_minimum_when_nothing_fits`.
- **Integrated GPU (Vulkan1):**
  `overflow_refuses_what_cannot_stream_before_the_load` fails: "not the refusal
  with the sizes: context 4096 does not fit this device: after its KV cache
  (0.47 GB in F16/F16) and the activation reserve, 0.00 GB is left for streaming
  the 0.39 GB of dense weights", so the refusal fires, but with a message the
  test does not expect.
- **First thing to check:** what the driver reports as the heap budget under the
  test's limit on each device (the budget extension's numbers against the limit
  the test sets), since both failures point at the room after the limit being
  read as zero. The Intel iGPU's budget work (B-ANV-UMA-BUDGET-GUARD) is
  ANV-only and does not touch this path.

### B-GQA-DECODE-PARKED — a GQA-batched decode attention pass, parked (2026-11-28)

**Kind:** considered and declined for now. Grouped decode attention has since
landed in-tree as `attn_split.decode_gqa_heads` (B-DECODE-GQA-LEFT); what
follows is about the contributor's separate kernel. PR #120's contributor wrote
a decode attention pass that batches the query heads of one KV group, and
measured it 1.8% slower on their RX 580; our notes record grouped decode
attention as 1.87x slower on RDNA3. Asked on the PR (2026-11-28) to keep it on
their branch. If it comes back, it should be a per-device tuning parameter in
`crates/infr-vulkan/src/tuning/` rather than a global `kernels.vulkan.*` key,
and needs: a test running every (head dim, group) build it adds, with a
per-shape check that the batched kernel ran; timings out of code comments;
`attn_decode_parity.rs`'s module doc updated; a Breaking entry for any new
`VulkanCfg` field; and the MTP verify path gated the same way as decode. The
same PR's `nc_fa` P·V unroll cap was asked for as its own PR, to be measured
here on the iGPU and on the RX 7900 XTX with `INFR_NO_COOPMAT=1`.

### B-KQ-FMA-BW-IGPU — `kq_fma_mrow_bw` trips the integrated GPU's watchdog (2026-11-26)

**Kind:** failing ignored test, on `main` before and after PR #111; not
diagnosed.

`INFR_DEV=Vulkan1 cargo test --release -p infr-vulkan --test kq_fma_gemv -- --include-ignored kq_fma_mrow_bw`
fails on the Ryzen integrated GPU (RADV): after printing its bandwidth table the
backend reports that a segment of 32 `native_mrow_q4k` dispatches was signalled
complete without its closing timestamp (the driver reset the GPU). It is a
bandwidth bench, ignored by default, and the other tests of that file pass. Not
known: whether the bench's dispatches bypass the work-bounded submit splitter
that keeps production forwards inside the watchdog. It passes on the RX 7900
XTX.

### B-DECISIONS-2026-11-25 — owner's decisions, and the slices they queue (2026-11-25)

**Kind:** decisions taken by the owner on 2026-11-25, one question at a time.
Each is a slice to run through the usual coder, reviewer and gate flow; delete a
line when its slice ships.

Queue order (the owner's): MoE routing first, then the rest in the order below.
(Item 1, the download fan-out, shipped; see B-FANOUT for what it left.)

2. **MoE routing: keep int8, fix the GPU activation quantizer (B207).** The
   slice ran 2026-11-25 (`docs/gpu-tolerance.md`, "The routed experts' outlier
   quantizer"): f32 block scales and sums change nothing; carrying each
   32-block's outlier exactly fixes the first rows, and is built as the Vulkan
   tuning parameter `quant_q8.experts_hi` (built off; on by default since
   2026-11-26). It takes Qwen3-30B-A3B's first rows from 3.8e-2 to 2.5e-4 (RX
   7900 XTX) and 1.3e-3 (integrated GPU) and lowers the forced KL on the RX 7900
   XTX, but leaves the routing gap: forced, the selections differing fall by 1%
   to 21% (Qwen3-30B-A3B on the RX 7900 XTX: 339 to 318), where the Float runs
   differ at only 13 to 20 selections. The dense decode GEMVs on float
   (`kernels.vulkan.mmv_mw = false`, now `mmv_mw.decode_int8 = false`; measured,
   not built as a MoE-only switch) take 7% to 19% off the selections differing
   and 5% to 44% off the mean KL. Timed on the RX 7900 XTX (the doc's Speed
   tables): the parameter costs 8.7% of pp512 on Qwen3-30B-A3B and 8.0% on
   ERNIE-21B-A3B; float dense decode GEMVs cost nothing on Qwen3-30B-A3B (+0.4%)
   and 3.4% of tg128 on ERNIE. **Decided 2026-11-25 (superseded 2026-11-26, both
   on):** (i) `quant_q8.experts_hi` stays off; make the remainder load cheaper
   and re-time; (ii) build a MoE-only float dense decode switch, default off.
   **Both built 2026-11-25** (the doc's Speed section and "(d)"): (i) a split
   block is now marked by the sign bit of its f16 scale, so the expert GEMMs
   read a remainder only for marked blocks; output is bit-identical to the first
   build's, and pp512 now costs 1.1% on Qwen3-30B-A3B and 1.4% on ERNIE (was
   8.7% and 8.0%; RX 7900 XTX; measured before the PR #111 staging rewrite,
   re-measurement owed), what is left mostly the quantizer's two extra
   reductions. (ii) is the tuning parameter `mmv_mw.moe_float` (harness
   configuration `gpu-moe-decode-float`): on a MoE model it runs exactly what
   `mmv_mw = false` runs, so its accuracy rows are `gpu-dense-decode-float`'s;
   tg128 +0.2% on Qwen3-30B-A3B and -3.3% on ERNIE on the RX 7900 XTX, -18.4% on
   ERNIE on the integrated GPU (Qwen3-30B-A3B not timed there). **The owner
   decided both defaults on (2026-11-26, built):** `quant_q8.experts_hi` (first
   rows 3.8e-2 to 2.5e-4 on Qwen3-30B-A3B for about 1% of prefill) and
   `mmv_mw.moe_float` (7% to 19% fewer forced selections differing, free on
   Qwen3-30B-A3B's decode, 3% of ERNIE's on the RX 7900 XTX and 18% on the
   integrated GPU; a device-specific default is possible, it is a tuning
   parameter). Still open: (iii) whether the routing gap is worth more (the
   simulation's only lever was finer blocks, 8 elements: about 40% fewer
   selections differing, a change to every int8 kernel family). The real MoE
   models still have no tolerance table row; with the defaults decided, rows can
   be set from the shipped configuration's figures (`docs/gpu-tolerance.md`, "On
   by default"), not done.
3. **`kv.overflow` without `VK_EXT_memory_budget`.** Stays off there
   (`kv_spill_armed`). Add a one-line load warning that the flag has no effect
   on this driver and why.
4. **Breaking API changes in `[Unreleased]`.** Accepted as they are; the next
   cut is a minor bump. No shims.
5. **Spill ordering and the spilled session's chunk.** Measure decode and
   prefill for spill-before-stream against stream-before-spill, and a short
   against a tall prefill chunk on a spilled session (RX 7900 XTX under
   `INFR_VRAM_LIMIT`, quiet window). Change the defaults where the result is
   clear; bring a real trade-off back to the owner.
6. **`sample_topk` exact ties (B120).** Make the tie-break deterministic and
   equal to the host sampler's, with a test that plants more than k tied logits,
   then a decode A/B. A measurable slowdown goes back to the owner before it
   ships.
7. **CPU single-row Q5_0 and `cpu_golden_gemma3`.** Approved with evidence:
   route the single row through `vec_dot_q5_0_32_batch`, show the new output is
   at least as close to the f64 reference as the old and that decode and prefill
   rows agree bit for bit, then re-bless. Otherwise back to the owner.
8. **A bare model reference always means the default quant** (`store.rs`
   `fallback_quant`): `infr run org/repo` fetches the default quant when it is
   not cached, as `llama-cli -hf` does, rather than running whichever quant is
   cached. Fix in the same slice, no decision needed: `Match::Exact` returning
   before the `is_mmproj` exclusion, and `is_mmproj` missing the
   `name.mmproj-Q8_0.gguf` form.
9. **Sampler order: match llama.cpp.** Top-p on the raw probabilities,
   temperature last, in `sampling.rs`, `infr-cpu`'s `sample_token`,
   `sample_topk.comp` and the Metal sampler together; a test at logits
   `[2, 0, 0]`, temperature 0.6, top_p 0.9; decode speed check.
10. **Penalties, split by the API that defines each.** `repeat_penalty` follows
    llama.cpp: seeded from the prompt, windowed to `repeat_last_n`, and
    `repeat_last_n` accepted as a request field. `presence_penalty` and
    `frequency_penalty` keep the OpenAI definition. Fix
    `RequestSampling::default`'s doc.
11. **`/status` and `infr tune show` under `INFR_VRAM_LIMIT`.** Additive: keep
    total and free as the budget in force, add the configured limit and the
    device's real total; `infr tune show` gains a memory line with the same
    figures.

### B1 — `kernels.vulkan.dn_chunk_scan` reads opposite to its name

**Tag:** CR-N10 · **Needs:** a decision (re-read 2026-11-12)

The env key is right: setting `INFR_DN_CHUNK_SCAN` forces the chunked scan. The
config field it fills is inverted — `dn_chunk_scan == true` selects the
sequential path — and its doc comment in `config/mod.rs` is wrong the other way
again (it says the key turns off the chunked path). The field cannot simply be
renamed: `kernels.vulkan.dn_chunk_scan` is a user-visible TOML key and `--set`
path, named in `docs/config.md`. Options: rename it and keep the old spelling as
an alias (the project's env policy is to drop old spellings, so this would be a
breaking rename); flip the polarity under the same key (silently changes the
meaning of an existing config file); or fix only the comment and live with the
name.

### B3 — the VNNI kernels' bounds assertions run on the dev box, not in CI

**Tag:** CR-U3 coverage gap · **Blocked on:** CI hardware

Corrected 2026-11-12: the dev machine (Ryzen 9 9950X3D) has `avx512_vnni`, so
`cargo test -p infr-cpu` there does run the `*_vnni` kernels and their
`debug_assert!`s; the earlier form of this entry said no machine did. What is
unknown is whether the GitHub runners have it — the SIMD tier tests cover only
the tiers the runner's CPU reports, so in CI the VNNI tier may be compiled and
skipped. To close it: log the detected tier in the test output and read one CI
log, or add a job that runs `cargo test -p infr-cpu` under an emulator (Intel
SDE).

### B4 — tensor-parallel has no automated coverage

**Tag:** CR-C10 · **Blocked on:** CI hardware

`TensorParallelBackend` needs ≥2 physical GPUs, so nothing in CI exercises it.
The C10 byte-accounting bug (KV checkpoints allocated at `full/W²` while the
copy moved `full/W`) went unnoticed because of this, and was only caught when an
unrelated bounds guard turned it into an error.

The fix landed with unit tests on the pure parts — `TpBuffer::len_bytes()` per
kind, `shard_bytes`' divisibility guard, and the
`shard_bytes(len_bytes()) == per-rank` round trip — but the real path is still
unrun.

**To do:** a two-GPU smoke run with tensor parallelism on — there is no
`--tensor-parallel` flag; it is `multi.tensor_parallel` (`INFR_TENSOR_PARALLEL`,
or `--set multi.tensor_parallel=…`). The KV-checkpoint path was exercised by
MTP, which is parked (`mtp_enabled()` returns `false`), so while MTP stays
parked a smoke run proves the sharded forward pass but NOT the checkpoint bytes;
that half needs another caller of the checkpoint path, or MTP revived. Worth
doing once by hand even without CI.

### B5 — `infr serve` has no rate limiting

**Tag:** CR-S7 (partial) · **Decision:** out of scope for this binary

The per-request wall-clock deadline landed (`serve.request_timeout_secs`), which
bounds how long one request can hold a `--parallel` slot. Rate limiting —
bounding how many requests one client may make — deliberately did not.

**Reasoning:** every operator exposing this to a network already has a reverse
proxy, and that is where connection limits, per-IP quotas and burst control
belong. Reimplementing them in a single-binary inference server means owning a
worse version of solved infrastructure.

**Revisit if:** someone wants to expose `infr serve` directly to untrusted
traffic with no proxy in front. That is a different product decision, not a
missing feature.

### B6 — a four-token bench column resolves nothing under ~10%

**Tag:** diagnosed + fixed 2026-08-02 · **Blocked on:** nothing; what is left is
a measurement floor nobody intends to chase

The prefill columns' 6.8–34.5% run-to-run spread was **not** tier
nondeterminism, which is what this entry originally claimed: `INFR_PROF_OPS=1`
over six back-to-back runs produced a byte-identical (op name, dispatch count)
signature while throughput moved 1029.5 → 1120.4 t/s, and nothing feeds a tier
decision live VRAM at bench scale. The cause was that `bench_vulkan`'s untimed
warmup was a hardcoded `(8, 2)` turn, so the first TIMED rep of any other shape
paid that shape's one-time costs — pipeline variants, first-touch scratch pools
— inside the measured window. Fixed by warming at the measured shape.
`pp4@d4096` peak-to-peak went 8.4% / 20.2% to 4.3% / 7.9% over four sweeps each
way, and the worst named row (Qwen3.6-35B-A3B UD-IQ3_S) 20.2% → **1.4%**.

**The residual, accepted.** Qwen3-0.6B and gemma-3-1b keep ~8% peak-to-peak on
`pp4@d4096`. That column times four tokens — ~3.7 ms wall per rep of which ~2.8
ms is device time — so roughly a quarter is host-side record/submit/fence and
its jitter is what is left. Options if it ever matters: raise `-r` for that
column only, report the median instead of the mean, or accept that a four-token
measurement resolves nothing under ~10%. `infr bench` prints the per-rep min-max
and spread on every line, so this is visible in the output rather than inferred.

**Methodology that outlived the diagnosis:** alternate A/B legs at least twice
and report every repeat, never a single value or an average that hides the
spread. A single-leg A/B on this box has been wrong by 9% — that outlier (one
leg in thirteen, gemma-3-12b `tg128 @ d8192`, 75.9 against a 83.0–83.3 cluster,
and it was the FIRST leg run against that model) was measured on the pre-fix
binary and never re-run, so it is a reason for the rule and not evidence about
the current tree.

### B7 — decode at depth: two designs declined, one landed, one still open

**Tag:** measured 2026-08-02 · **Blocked on:** nothing; slices 3a and 3b have
LANDED and are deleted from here — what remains open is (b), width by workgroup
count

The largest remaining gap to llama.cpp is decode at depth, not prefill.
Qwen3-30B-A3B Q4_K_M on a 7900 XTX against `llama-bench c629da5` loses at depth
while `pp512` holds parity; the depth rows are in
`perf/devices/rx7900xtx-radv.md`. (Those are the PRE-slice-3a baselines;
`INFR_NO_ATTN_DECODE=1` reproduces them.) `attn_partial_bda` is **59% of decode
GPU time** at d32768 and scales exactly linearly with KV.

**Two designs are DECLINED — do not re-try either as written.** Both reached
agreement with the reference (GQA bit-identically, the k-tile to 9.6e-7), so
they were correct, just slower:

- **GQA head-grouping**, one workgroup per (KV-head, chunk) covering all
  `g = nh/nkv` query heads: cuts K/V traffic 8× (537 → 67 MB per layer-token)
  and measures 1.87× slower (the timings are in `perf/playbook.md`). Grouping
  serializes 8 cross-lane reductions into one wave that previously ran on 8 CUs;
  the re-read it eliminates was nearly free out of Infinity Cache. Not
  starvation either: the matched-parallelism re-run and the smaller-chunk
  comparison are in `perf/playbook.md`, with `attn_combine` going 24.5 → 146 µs
  on the 8× larger `pacc`. So neither traffic nor occupancy is the lever.
  Reverted; the tree is unchanged. **That verdict holds only while a layer's K/V
  fits the last-level cache** (67 MB a layer there, against 96 MB of Infinity
  Cache). Past it the repeated loads reach memory: Qwen3-8B (134 MB a layer at
  d32768) gained 24% from grouping on the same card, with each head's arithmetic
  kept so the output is bit-identical; it is the tuning parameter
  `attn_split.decode_gqa_heads` (B-DECODE-GQA-LEFT,
  `perf/vulkan-long-context.md`).
- **The LDS-staged K-tile** — the design `recorder.rs`'s `attn_kv_split_impl`
  comment names ("per-thread full dots, no cross-lane reductions, which is how
  llama.cpp wins that cell"). Best of four configs is slower than the shipped
  kernel; the timings and the LDS-budget ladder are in `perf/playbook.md`. Not
  an implementation miss: the ISA shows **0 cross-lane ops** against
  `attn_partial_bda`'s 54, so the reduction really is gone — the LDS transpose
  that buys its removal costs more than the reduction saved, because the K tile
  has ZERO data reuse (every byte written once, read once) and time is monotone
  in LDS budget. Survives unwired as `tests/attn_ktile_probe.rs` +
  `shaders/attn_ktile.comp` because it is the measurement rig for the next
  attempt.

**What the oracle actually does**, read rather than guessed (`ggml-vulkan.cpp`,
`get_fa_tuning_params_scalar`, our shape on RDNA3): `path = FA_SCALAR` — coopmat
is **deliberately avoided at decode** ("scalar is faster than coopmat when
N==1"), which kills the matrix-core / `gqa_ratio` idea this entry once proposed;
`shmem_staging = 0` on AMD, independently corroborating the k-tile negative;
`block_rows = 1`, `block_cols = 64`, `workgroup_size = 128`; and
**`d_split = 8`** — the width of the group that cooperates on one key's dot, the
one parameter none of the experiments varied.

**The `d_split` sweep** (`shaders/attn_partial_dsplit.comp`,
`tests/attn_dsplit_probe.rs`) produced two SEPARABLE findings, and the `w=32`
control is what separates them:

1. **Specialization is free 6–9% at every depth with no algorithmic change** —
   `w=32` reproduces the shipped mapping exactly yet beats it, because a
   decode-only copy allocates **96 VGPRs against 120** with zero spills either
   way, so more waves fit per SIMD. This is what slices 3a/3b shipped.
2. **Narrow width wins only where workgroup parallelism is short**, monotone in
   workgroup COUNT rather than depth: 512 wg → best 2.01×, 1024 wg → 1.46×, 2048
   wg → every width loses. At depth the kernel is already at ~3.0 TB/s
   (Infinity-Cache rate) and splitting a wave's contiguous 512-byte K read into
   `32/w` segments costs more than the shallower reduction saves. So llama.cpp's
   `d_split = 8` is right for ITS configuration, not universally, and **the
   original B7 target (d32768) remains a negative**.

**Still open — (b) width by workgroup count.** Choose `w` from `nh * n_chunks`
against the device CU count rather than from depth. Needs shapes the probe never
covered — it only tested `nh=32 nkv=4 hd=128` — and its per-width numbers were
measured against the OLD reference, so the ratios overstate the remaining
headroom by the 4–8% slice 3a already took. Treat it as a mid-depth lever: it
does NOT close the headline gap, where the model is still ~0.64× at d32768.
Before leaning on that probe again, spend ten minutes on **the unexplained
9.6e-7 drift at w=32** — `attn_decode` itself is bit-identical, and neither
making every reduction `subgroupClusteredAdd(., 32u)` nor constant-folding
`sqrt(float(pc.hd))` reproduces it. Also note `dsplit_bench`'s "SHIPPED
reference" leg now measures `attn_decode`, so re-run it under
`INFR_NO_ATTN_DECODE=1` to compare against the old baseline.

**Still falling back to `attn_partial`** — each would need its own member of the
`attn_decode` family: planar-Q8 and mainline-inline quant KV (**this is what
gemma runs by DEFAULT at full context, so it is the biggest remaining coverage
hole**), the DiffusionGemma canvas mask, `rows > 1` (small-m spec-verify and
prefill), the bound-SSBO (non-BDA) dispatch, `chunk > 512` (only reachable above
~524k keys under `INFR_KV_OVERFLOW`), head dims other than 128/256/512, and a
RING cache on a `window == 0` layer (unreachable today — only SWA layers are
allocated as rings — and the static gate's row bound rejects it rather than
assuming).

**Two traps the shipped kernels carry, worth reading before touching them.**

- The hd 256/512 QK tail loop must keep `attn_partial`'s redundant
  `if (r < hd4)` guard AND read `hd4` from the push constant at runtime. Folded
  to a build-time literal the guard vanishes, ACO fuses the terms into one FMA
  chain, and the chunk score moves 1 ULP — which `attn_combine`'s `exp(m_c - M)`
  weight turns into 136/2048 non-identical outputs. The shader says so; do not
  "clean it up".
- `INFR_NO_ATTN_HD=1` is a **DIAGNOSTIC, not a bitwise A/B**. It deletes the
  specialized arm for the general runtime-`hd4` loop — a different summation
  order — and on Qwen3.5-9B the output stays coherent and correct while
  splitting from the shipped text at generated byte 302 of 396, where shipped
  and `INFR_NO_ATTN_DECODE` are byte-equal. Verified BY KERNEL NAME that both
  the static and replay gates honour it. Its cost is in `perf/playbook.md`.

**Why the gains are model-shaped:** 4–7% on Qwen3-30B-A3B but ~0.5–1% on gemma
and a wash on Qwen3.5-9B, because attention SHARE differs (2.9% of decode GPU
time on qwen35 at d4096, 8.7% on gemma-3-12b), not because the kernel is worse —
at d32768 `attn_decode_hd256` beats `attn_partial_bda` 152.9 vs 167.0 µs on
qwen35. Gemma's 40 SWA layers are window-capped (18.4 µs flat from d4096 to
d32768), so most of its layers cannot grow with depth. The one place the
specialization LOSES is gemma above d16384 — see B15.

### B8 — what is still ESTIMATED after the measured-fit slice

**Tag:** re-measured 2026-08-04 · **Blocked on:** nothing; each item below is a
bounded piece of work, and none of them is currently causing a failure

The original entry claimed the reserve's runaway term was the non-flash score
tile, priced as "2 live pools at the final ctx" while the real pools "ACCUMULATE
across the ~150+ chunks of a deep prefill". **Both halves were wrong**, and the
measurement that settled it is now permanent machinery:
`Backend::activation_peak` (a high-water mark of live `Activations` bytes) and
the runner's `activation reserve too low` warning. Each chunk's `execute` drops
its pool before the next builds, and every layer of a chunk shares one `kv_len`,
so ONE tile is live — the model was over-reserving, by 3.5x at a 128-row chunk.

What actually broke the fit, on the reported gemma-4-31B UD-Q5_K_XL case
(reproduced at margin 1.0, `bench -p 0 -n 4 -d 19000`, which died on a 4 MiB
alloc **2 MiB** past the guard budget):

| term            | planner        | actual                         | delta   |
| --------------- | -------------- | ------------------------------ | ------- |
| weights         | 21 871 930 488 | 22 353 012 736 (217 arena blk) | +481 MB |
| KV              | 2 559 590 400  | ~2 504 MB                      | −56 MB  |
| activation peak | 911 343 616    | 262 MB                         | −649 MB |
| driver-side     | 0              | 187 MB after load → 368 at pk  | +368 MB |

So the fix was not a better activation model: it was to stop estimating the
things the device can be ASKED about. `reclamp_ctx_to_live_room` re-decides the
window between the weight upload and the KV allocation, against
`Backend::device_alloc_room`. What is still predicted at that point:

- **The activation reserve**, now re-fit to measured peaks with named MoE and
  DeltaNet terms and a 1.5x pad (`ACT_RESERVE_PAD`, sized by the worst arch
  measured — Qwen3.5-4B-MTP at 1.42x).
- **`POST_KV_DEVICE_RESERVE`** (256 MiB) — the pipelines/descriptors the driver
  builds while recording the first forwards, measured at 181 MiB on the largest
  model here.

**What is left, in the order it matters.**

1. **The per-arch activation algebra is whack-a-mole, and the structural fix is
   known.** Every term in `dense_act_reserve_at` re-derives, in the seam, what
   `runner.rs`'s `build` closure already declares exactly (`g.internal(...)`,
   each `batch * <width>`), plus what the Vulkan adapter's `pooled(...)` sites
   allocate. Fitting it per arch found three misses in one afternoon (MoE expert
   scratch, qwen35's DeltaNet mixer, qwen35's double-width `qg`/`gate_a` pair) —
   each caught by the new warning, none by a test. The fix is to SUM the graph's
   `Internal` tensors instead of modelling them, which needs the graph buildable
   for a shape before the KV cache exists; today `build` is defined after the
   cold-init block and closes over the KV handles. The pooled attention/MoE
   terms would still need the adapter's tier predicate (the old option 1).
2. **The chunk rung is still chosen pre-load, against the light weight
   estimate.** The re-clamp can LOWER it (`repin_ubatch_lower`) when that buys
   context, but placement's resident-vs-stream decision itself is unchanged and
   ~2% optimistic on weights. It self-corrects into a smaller window rather than
   a failure, so this is a context cost, not a correctness one. Whenever the
   reserve moves, re-check `docs/perf/results.md`'s placement box, which names
   the rung a model settles on: gemma-3-12b went 256 → 1024 rows at ctx 131072
   in this slice (780 t/s, was 760), while gemma-4-31B's documented 256 rows at
   d4096 and 1024 rows at `pp512` were re-measured and still hold.
3. **The context is ~1.5k tokens more conservative than the device strictly
   requires.** gemma-4-31B advertises 14 592 (the interim-margin build said 15
   872, and 19 021 was measured to miss by 2 MiB). The gap is
   `POST_KV_DEVICE_RESERVE` + the allocator's own 256 MiB `GUARD_HEADROOM` + the
   reserve's pad. Reclaiming it means measuring the driver-side growth on more
   than one GPU first — 181 MiB is one sample, on one RADV version. The 14 592
   was measured while every estimate still added 64 rows per layer; those rows
   are gone (B13), so the figure is a little higher now and was not re-measured.
4. **Every measurement here is from one 7900 XTX on RADV.** The arena-tail
   percentage, the driver-side growth and the activation peaks are all
   Mesa/RADV/discrete numbers. An Intel or NVIDIA driver could report its budget
   with different granularity, and an iGPU shares the heap with the host.
5. **Metal and CPU are untouched by design**: `device_alloc_room` and
   `activation_peak` default to `None`, so both keep exactly their previous
   behaviour and neither gets the measured clamp. Metal has a working-set query
   that could implement the first.
6. **`infr serve --parallel N` was exercised at N=2** (two 40960-token slots on
   Qwen3-1.7B, a request served) but not at a size where the re-clamp fires, so
   the interaction between a shrunk window and `vulkan_slot_ctx`'s divide-by-N
   is reasoned, not measured.

### B12 — what the explicit `--ctx N` fit ladder still does not cover

**Tag:** raised 2026-08-02 · **Blocked on:** nothing; the ladder shipped (q8
2026-10-27, refuse 2026-10-28), these are its gaps

**DECIDED 2026-08-12 (user):** an explicit `--ctx N` that does not fit must try
q8_0 KV first, then refuse — f16, then q8_0, then refuse.

**Shipped:** `SeamModel::fit_explicit_ctx` pins q8_0 when f16 misses and q8_0
holds `want * n_slots`. `SeamModel::refuse_explicit_ctx` then refuses, before
any weight loads, when `seam::kv_floor_alloc_bytes` (each side at the cheapest
of the requested format, f16 and q8_0, the ring wherever possible, the shortest
prefill chunk) exceeds `alloc_room()`. The runner repeats the check with the
exact buffers against the measured room between the weight upload and the KV
allocation. Both count only buffers of at least
`infr_vulkan::VRAM_GUARD_MIN_ALLOC`, and both skip under `INFR_KV_OVERFLOW` and
`INFR_NO_VRAM_GUARD`. Observed on the iGPU: Qwen3-0.6B at `INFR_CTX=1000000` is
refused in under a second with the sizes.

**Gaps:**

- **The refusal ignores the weights**, so it covers only "the KV cache alone
  cannot fit". A window whose KV fits but KV + weights does not stops at dense
  placement's streaming-floor error, which now names the context and the KV size
  (observed on the iGPU: Qwen3-0.6B, f16 KV, `INFR_CTX=500000`). Folding the
  weights into the early refusal is provable only for a model that cannot stream
  them.
- **Observed now, on the integrated GPU only, under `INFR_VRAM_LIMIT`**
  (`seam::model::vram_limit_tests`, Qwen3-0.6B with 1880 MiB of room above what
  is in use): `explicit_ctx_f16_cannot_hold_is_served_in_q8` (f16 fit 7 546
  tokens, q8_0 14 204, asked 10 875, served 10 875 in q8_0) and
  `explicit_ctx_short_of_the_room_after_the_weights_is_refused`. Since the fit
  before the load prices the weights as the arena commits them, the upload
  staging and `POST_KV_DEVICE_RESERVE` (B-PRELOAD-CLAMP), the largest f16 window
  it accepts (7 546) runs as asked. The post-load refusal is reached by a window
  the fit rejects and dense placement still takes resident, because
  `vulkan_moe_binder`'s residency prices the weights at their bare footprint and
  holds no reserve: asked 11 104 with `INFR_KV_TYPE_K/V=f16` (so neither q8_0
  rung takes it), the largest window that footprint leaves, it is refused after
  the weights (1.19 GiB of KV against 1.10 GiB left); a window whose f16 cache
  cannot sit beside the footprint stops at dense placement's streaming-floor
  error first (the gap above). The q8 pin has a backstop the q8 test had to work
  around: dense placement's own auto-q8 rung in `vulkan_moe_binder` pins q8_0
  for the same window, so with `fit_explicit_ctx` disabled the window is still
  served in q8_0; the test reads the session's pins before any weight loads to
  see which rung decided. Not run on the RX 7900 XTX.
- The DEFAULT-path refuse rung stays as narrow as it was: only "no usable
  context at all" may refuse, or every ordinary long-context model breaks on a
  24 GiB card.

### B13 — the KV estimate is the allocation: what plan 13 S2 left (2026-11-24)

**Tag:** vram fit · kv · qwen35

`seam::kv_bytes_estimate_fmt` sums `seam::kv_slot_allocs`, each buffer priced by
`Backend::kv_alloc_cost` (`infr_core::KvAllocCost`), and on Vulkan every
`BufferUsage::KvCache` buffer is its own `vkAllocateMemory` (`make_alloc`), so
the estimate is what the device commits for the buffers as far as the backend
measured it. Left:

- **The refuse rung leaves the snapshot out, against plan 13 S2's text.** The
  plan had `kv_floor_alloc_bytes` gain the snapshot term. It did not: the floor
  is documented and tested as never refusing a run that would have worked, and
  the snapshot is allocated on first use, the decode loop survives its refusal
  (B131), and a slot that never snapshots never allocates it. So an explicit
  `--ctx` that fills the device is not refused over it, and the MTP path can
  still fail a request on it. The guard (and so the floor) counts only buffers
  of at least `infr_vulkan::VRAM_GUARD_MIN_ALLOC`: on Qwen3.5-0.8B each DeltaNet
  layer's S state is exactly 1 MiB and counts, and only its 73 728-byte
  convolution state is skipped (18 layers x (73 728 + 1 048 576) = 20 201 472
  bytes, the snapshot the estimate adds).
- **Callers can still pass the estimate something the runner will not
  allocate.** The function is exact for the ring flag, chunk height and formats
  it is given; three callers derive those apart from the runner. The MoE arm of
  `vulkan_moe_binder` prices `kv_ring_wanted` and `kv_auto_q8()` (f16 or q8_0)
  and so ignores an explicit `INFR_KV_TYPE_K` / `INFR_KV_TYPE_V`.
  `SeamModel::kv_fit_fmts` prices a requested format the runner may gate back to
  f16. `cpu_committed_bytes` prices f16 with no ring whatever the run picks.
  Each is an estimate of the inputs, not of the bytes; none was changed.
- **Extra slots are divided, not priced.** `SeamModel::vulkan_slot_ctx` gives
  each of `n_slots` a context of one slot's fit divided by `n_slots`, so every
  term that does not scale with the context is counted once for all of them:
  - A recurrent layer's state and its snapshot. On Qwen3.5-0.8B, 2 x 20 201 472
    = 40 402 944 bytes (38.5 MiB) per extra slot.
  - The sliding-window rings, the largest. With the ring on, each slot's window
    layers hold `kv_rows_at`'s `window + chunk` rows (rounded to 64) whatever
    its context. Arithmetic from gemma-3-1b-it's GGUF metadata, not a run: 26
    layers with a period of 6 leave 22 window layers, window 512 and the
    discrete 1024-row chunk give 1536 rows, and a row of K and V at f16 is 2 x 1
    KV head x 256 x 2 bytes = 1024, so 22 x 1536 x 1024 = 34 603 008 bytes (33.0
    MiB) per extra slot.
  - A V4 layer's compressor rings.
  - Since each KV buffer is now its own allocation, also its step's rounding and
    the per-allocation overhead per buffer per extra slot (up to a page per
    buffer on the integrated GPU).
- **What the device reports taken beyond the estimate, unexplained.** Measured
  2026-11-24 on the integrated GPU (RADV, RAPHAEL_MENDOCINO) through the
  runner's `kv_committed_bytes` (the live `device_alloc_room` before the KV
  allocation less after): Qwen3-0.6B Q4_K_M under `INFR_VRAM_LIMIT` 2640 to 2740
  MiB, 335 872 bytes past the estimate at every limit (56 buffers, about 6.0 KB
  each); `vram_limit_tests` rooms, Qwen3-0.6B 323 584 to 335 872 (56 buffers)
  and Qwen3.5-0.8B 163 840 to 188 416 (48 buffers). The allocations themselves
  commit exactly their price: infr-vulkan's
  `kv_buffers_commit_no_more_than_their_price` reads the process heap usage
  (`VK_EXT_memory_budget`'s `heapUsage`) and finds each dedicated KV buffer, 16
  bytes to 48 MiB + 8, at its size rounded up to 4096, nothing past. So the
  remainder is memory the device's budget loses outside this process's heap
  usage while the KV cache is allocated and zero-filled; kernel page tables for
  each new mapping are a guess, not verified. A one-off throwaway read of the
  room around plain allocations, without the runner, was not usable: on the iGPU
  it fell 12 464 128 bytes less than the heap usage rose for 56 buffers of 23
  MiB, and not at all for the same allocated again (`vram_info` clamps each
  heap's free figure to the heap's size, a likely cause, not checked). Not
  priced; `clamped_kv_opens_no_pooled_block` allows 16 KiB a buffer for it. At
  about 6 KB a buffer, a 15-slot V4 serve (15 x 272 buffers) would lose about 24
  MB, under `POST_KV_DEVICE_RESERVE` (256 MiB), which covers it here. Pricing it
  would mean measuring it somewhere other than the UMA budget (the probe's
  per-allocation overhead reads the process heap usage, which does not show it);
  decide once it is measured on the RX 7900 XTX, where the budget is plain VRAM.
- **`kv_alloc_cost`'s measurement, where it was not made.** The backend measures
  it once at construction (`probe_kv_alloc_cost`): the median of three dedicated
  allocations of each of `KV_COST_PROBES` (4 bytes, 64 KiB, 64 KiB + 4, 2 MiB +
  4), read off the process heap usage, giving a step for buffers below
  `KV_LARGE_FROM` (2 MiB), one for buffers from it up, and the overhead the
  exact 64 KiB probe commits past its size (`kv_alloc_cost_from`). Read on the
  integrated GPU only: 4096 in both classes, no overhead; every dedicated
  allocation from 4 bytes to 100 MiB + 4 committed its size rounded up to 4096
  (a throwaway measurement, four allocations per size, and the test above at
  eight per size). Probed since on the RX 7900 XTX under the AMD Windows driver,
  where it over-prices each buffer (a first-use chunk, and a transient in a
  process that just dropped a backend; the fix is branch `nvidia/kv-probe`, its
  backlog item B-KV-PROBE-CHUNK); not probed on other drivers. A device without
  `VK_EXT_memory_budget`, or whose heap usage does not move, gets a guess: a 64
  KiB small step and a 2 MiB large one, no overhead. Blind spots: a driver that
  rounds only allocations larger than 2 MiB + 4 further (a probe a word past
  `DEDICATED_MIN` would see more, but on the integrated GPU the pages a probe
  frees stayed counted as in use by the live budget, about 80 MiB of reported
  room for that one, so it was dropped); a class whose step changes between
  probes; and the host-visible memory type the UMA spill and
  `INFR_KV_OVERFLOW`'s host KV allocate in. Its cost: about 0.1 ms in-process on
  the integrated GPU (a throwaway timing of an earlier, larger probe set, ten
  runs, median 115 us), and backend open (`infr tune show`, ten runs alternated
  with HEAD's build) 24.7 ms median against 23.8, inside a 20 to 26 ms spread,
  load average 1.2. Run at construction rather than on first use: run lazily,
  between two budget reads of one sizing decision, its freed pages moved
  Qwen3-0.6B at `INFR_VRAM_LIMIT=2640m` from an f16 cache of 13 060 tokens to a
  q8_0 cache of 16 510.
- **The allocation count.** Each KV buffer counts against
  `maxMemoryAllocationCount` (RADV reports 4 294 967 295 on both GPUs here;
  Vulkan guarantees only 4096, and a driver may report just that; none here
  does). Per slot, read in code (`kv_slot_allocs`): two per layer, plus three
  per V4 HCA layer and six per CSA layer, plus two per recurrent layer's
  snapshot. DeepSeek V4-Flash (43 layers: 2 ratio-0, 21 CSA, 20 HCA) is the
  largest in the codebase: 2 x 43 + 20 x 3 + 21 x 6 = 272.
  `infr serve --parallel N` has no upper bound and allocates every slot at
  startup (`ParallelSeam::init_slots` forks them). 15 x 272 = 4 080, so against
  a limit of 4096 a V4 serve has room for 15 slots at most, fewer once the
  weights' own allocations are counted (one per arena block, a block being at
  most `maxMemoryAllocationSize`). Qwen3-0.6B's run holds 64 device memory
  allocations in all with its 56 KV buffers, and Qwen3.5-0.8B 57 with 48 (the
  `vram_limit_tests` lines), so the rest of a run is a handful. `make_alloc`
  refuses a KV allocation that would pass the limit, naming the count and the
  limit (`admit_memory_allocation`, tested without a GPU). It reads counters
  kept where allocations are made and freed
  (`VulkanBackend::memory_allocations_bound`): exact for the backend's own
  allocations and gpu-allocator's dedicated ones, an upper bound for its shared
  blocks (one per live pooled allocation, plus one emptied block per memory
  type); only when that bound reaches the limit does it walk gpu-allocator's
  report for the exact count. P2P exports and imports (`p2p.rs`) are not
  counted. Best-effort near the limit: the check and the allocation are not
  atomic, and only KV allocations are admitted this way, so any other class past
  the limit fails inside the driver. Where it fires: at serve startup for
  `--parallel`; on a request for a session-pool fork (`SlotPool::pick`, which
  then recycles the LRU slot) and for a slot's first recurrent snapshot (the
  decode loop carries on, the MTP path fails the request, as for any refused
  snapshot). No up-front check that a configuration fits the count before the
  weights load; never exercised against a real 4096 limit.
- **To measure on Windows:** a session-pool fork during a request
  (`SlotPool::pick`) now makes one `vkAllocateMemory` per KV buffer of the new
  slot (bounded by `INFR_KV_SLOTS`; each already did a one-shot submit for its
  zero-fill). Not timed anywhere; the cost of an allocation on a WDDM driver is
  the question.
- **Wrappers that report no rounding make no budget decision with it.** The
  multi-device wrappers (`PipelineBackend`, `TensorParallelBackend`,
  `ExpertParallelBackend`) forward neither `kv_row_align` nor `kv_alloc_cost`.
  None of them implements `Backend::device_alloc_room` either, whose default is
  `None`: `reclamp_ctx_to_live_room` then returns the context at once, and the
  runner's post-load `refuse_unallocatable_kv` returns `Ok` without calling its
  fit closure (`kv_guarded_bytes` is `None` without a room). So through those
  wrappers only the `KV cache allocated` debug line uses the default cost; no
  budget decision does. Read in code. Metal keeps the default
  (`KvAllocCost::IDENTITY`); what a Metal shared buffer commits was not checked.
- **A split model and KV allocations past two per layer.**
  `PipelineBackend::next_kv_device` places `KvCache` allocations by pair index
  and, on more than one device, refuses any past `2 x n_layer`
  (`kv_past_the_last_layer_is_refused_across_devices`). Neither a recurrent
  snapshot nor a V4 compressed buffer reaches it today: `dense_multi_gpu_guard`
  refuses recurrent-state and MoE models (V4 is MoE) under `INFR_PIPELINE` and
  `INFR_TENSOR_PARALLEL` before anything is allocated. If those guards were
  lifted, V4's cold init would fail on its first compressed buffer
  (`alloc_dsv4_comp_bufs` runs after the pair loop), and a snapshot would be
  refused on first use: the decode loop carries on without it, MTP fails the
  request. Read in code, not run.
- **Coverage of the clamped runs.** `clamped_default_ctx_allocates_its_estimate`
  and `clamped_kv_opens_no_pooled_block` run Qwen3-0.6B and Qwen3.5-0.8B on the
  integrated GPU only. No qwen35moe file is cached, so its expert budget was not
  run. gemma-4-31B's documented context (B8) was measured with the 64 rows and
  not re-measured.
- The MTP head's own K and V cache stays outside the fit (B191).

### B-GUARD-POOLED — what the pooled-block charge left (2026-11-24)

**Tag:** vram guard · vram fit · **Blocked on:** nothing

`VulkanBackend::check_vram_commit` charges a device-local allocation what it
commits (`pool::Commit`): an allocation of its own its size, a pooled buffer
nothing when it fits the free space of an open gpu-allocator block, and the
whole block when it opens one (checked even below `VRAM_GUARD_MIN_ALLOC`).
`pool::Pool` holds gpu-allocator and a copy of its shared blocks
(`pool::PoolLedger`) behind one lock and is the only way to reach gpu-allocator;
the guard's check runs under that lock, before the allocation it admits. Left:

- **The fit reserves activations in bytes; the estimate's margin is what covers
  the blocks.** The guard charges a new shared block whole, but the context fit,
  the post-load re-clamp and placement still hold back `dense_act_reserve_at` in
  bytes. Measured only on gemma-4-12b Q4_K_M (RX 7900 XTX, RADV) plus the small
  `vram_limit_tests` models: activations peaked at 153 MB with a 128-row chunk
  and 1.12 GB with a 1024-row chunk, against reserves of 0.38 to 2.77 GB.
  `auto_ctx_prefills_full_chunks_on_a_large_model` with the reserve scaled down
  (a throwaway edit): the 1024-row chunk ran at 30 % of the reserve and was
  first refused by the guard at 20 % (10 500 MiB of room); the default chunk ran
  at every factor down to 10 %. So the estimate carries at least about 3.3 times
  what the 1024-row prefill needed there. Not measured on any other model,
  driver or GPU.
- **Considered and declined: pricing the reserve in whole blocks.** Built and
  measured 2026-11-24 (`Backend::activation_block`, the reserve rounded up to
  whole gpu-allocator blocks plus one) and taken out: no run with the reserve in
  bytes failed under the new guard, and the block pricing cost context that
  worked. RX 7900 XTX, auto context, HEAD against blocks: Qwen3-0.6B with 1150
  to 1536 MiB of room 1 637 to 4 400 tokens against refused, 2600 MiB 14 090
  against 9 746; Qwen3.5-0.8B 1280 to 1700 MiB 1 280 to 29 696 against refused,
  3200 MiB 132 096 against 104 980; gemma-4-12b under `INFR_VRAM_LIMIT` 10 500
  MiB 32 000 against 14 080. **What would reopen it:** a guard refusal during
  prefill or decode on a context the fit admitted.
- **No live budget, no change.** Without `VK_EXT_memory_budget` every request is
  still charged its size against `device_used`, which counts each
  sub-allocation's size and never a block's free tail, so there the guard
  under-counts blocks. Making it count blocks whole needs a decision on the
  unified-memory spill (`device_local_room` reads it too) and a device without
  the extension to test on; none here lacks it.
- **Coupled to gpu-allocator's internals.** The ledger copies its block sizes
  (`AllocationSizes::default`, which `Allocator::new` uses whatever it is
  given), its memory type choice per location, its free-list placement and its
  keep-the-last-block rule. `the_mirror_is_of_the_resolved_gpu_allocator` fails
  without a GPU when Cargo.lock resolves another version than
  `pool::MIRRORED_GPU_ALLOCATOR`; `ledger_matches_gpu_allocators_blocks` and
  `predicted_commits_are_what_gpu_allocator_opens` compare the copy with
  gpu-allocator's report on a device. A `CpuToGpu` request that fails in its
  preferred type and is retried in another is not foreseen (only host-visible
  types, which the guard does not check). A mismatch found at run time
  (`PoolLedger::lose`) logs once and charges every pooled request a whole block
  from then on.
- **The unified-memory spill still diverts a buffer that fits an open block.**
  `make_buf_ex` spills any `GpuOnly` buffer to the overflow heap once
  `device_local_room` is short of its size plus a margin, block room or not; it
  is charged its size there (the spill is decided before the guard).
- **Cost.** Each pooled allocation and free updates the ledger under the pool's
  lock. Release build, in-process, 2000 allocate-and-free cycles with 300 pooled
  buffers live, medians of 7 rounds over 3 alternated runs, load average 4.05
  (from the builds just before; the CPU was otherwise idle): a 256 KiB buffer
  284 to 292 ns on HEAD and 451 to 458 ns now on the RX 7900 XTX, 410 to 469
  against 576 to 595 on the integrated GPU; a 2 MiB buffer (one the guard
  checks), which no longer queries the driver's budget when it lands in an open
  block, 535 to 559 against 444 to 450, and 574 to 595 against 576 to 580.
  Decode and prefill do not move: `infr bench` on Qwen3.5-0.8B Q4_K_M, RX 7900
  XTX, 6 rounds alternating which build ran first, load average 1.92 to 2.17:
  decode (`-p 0 -n 128`) median 452.26 tok/s on HEAD (450.78 to 453.33) and
  452.52 now (451.44 to 452.95); prefill (`-p 512 -n 0`) 23 449 (22 642 to
  24 134) and 24 048 (22 365 to 24 702). Measured with the block pricing still
  in the fit, which no allocation path read.
- **The large-model run is discrete only in the gate.**
  `auto_ctx_prefills_full_chunks_on_a_large_model` (gemma-4-12b, skipped when it
  is not cached) skips on an integrated GPU: the integrated GPU here took 430 s
  for it (passing). It runs four rooms at the default chunk and at a pinned
  1024-row chunk.
- **`PoolLedger::lose` is sticky.** After one mismatch between the ledger and
  what gpu-allocator did, every pooled `GpuOnly` request is charged a whole
  block until the process restarts, so a run within one block of its budget
  would have every scratch allocation refused. Safe (it never admits more than
  the device commits); no trigger is known and there is no path to resynchronise
  from gpu-allocator's report.
- **`a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` on a
  unified-memory device.** Where the device-local heap's room is under the
  request plus `UMA_SPILL_MARGIN`, `make_buf_ex` spills the probe buffer to the
  overflow heap, charged its own size, and the test's expected refusal would not
  come. Not observed on the integrated GPU here.
- **Without a live budget the ledger is kept but never read.**
  `PoolLedger::commit` returns the request's size when `live` is false, and
  `Pool::allocate`'s `live` argument always receives `has_mem_budget`, which
  could live inside `Pool`.
- **Not checked: that RADV's reported heap usage counts a shared block in full
  from the moment it is allocated,** which the whole-block charge relies on. The
  guard tests pass on RADV, which is indirect evidence only.
- **The driver's reported usage lags this process's frees.** Measured on the RX
  7900 XTX: the first reading after gemma-4-12b's session was dropped was 4 456
  771 584 bytes, and it settled at 1 832 218 624 half a second later. A
  `vram_limit_tests` limit built on the first reading left the next test
  gigabytes of extra room (the 2026-11-24 flake in
  `clamped_default_ctx_allocates_its_estimate`, and, inferred from the same
  mechanism rather than observed, a streaming-floor error in
  `explicit_ctx_short_of_the_room_after_the_weights_is_refused` after its probe
  backend was dropped); `settled_use` (now in
  `crates/infr-llama/tests/support/vram_settle.rs`) waits for the figure to
  settle, and every session's limit is built on a reading taken just before it,
  through one reader backend the test process never drops. Separately, other
  processes on the shared GPU moved the reading by 60 to 77 MB within one
  `auto_ctx_before_the_load_is_the_ctx_after_it` run (observed twice on the RX
  7900 XTX, 2026-11-24), past `AGREEMENT_SLACK`; that test now runs such a room
  once more and fails only if it fails again. Anything in the product that reads
  the room right after freeing a large session (a serve that swaps models) sees
  the same lag; not investigated.
- Not run on Windows, Metal (which has no gpu-allocator) or any driver other
  than RADV.

### B-PRELOAD-CLAMP — what the pre-load fit still cannot price (2026-11-24)

**Tag:** vram fit · **Blocked on:** a decision (the staging term)

On Vulkan the fit before the load (`SeamModel::preload_held`) holds back what
the post-load re-clamp (`seam::reclamp_ctx_to_live_room`) will measure: the
weights as the resident arena commits them at the least
(`seam::weight_arena_floor` over `seam::weight_upload_units`, the arena's
geometry from `VulkanBackend::weight_load_cost`), the upload staging ring still
allocated when the re-clamp reads the room, and `POST_KV_DEVICE_RESERVE`. The
re-clamp never keeps less than `min(MIN_SESSION_CTX, window)`: below it, it
retries q8_0 where the auto-q8 policy allows, spills at it under `kv.overflow`,
and otherwise refuses (`seam::post_load_ctx`). Left:

- **The staging ring is priced at its size, and the integrated GPU charges less
  of it.** Measured there without a limit: the weight load took 517 881 856
  bytes for Qwen3-0.6B Q4_K_M and 665 952 256 for Qwen3.5-0.8B Q4_K_M, which is
  the arena floor (396 061 696 and 544 133 120) plus 121 820 160 and 121
  819 136. The arena opens exactly the blocks the floor counts on both models
  and both GPUs (`arena_commits_its_floor_for_a_model`, which counts blocks;
  their sizes follow from the placement rule, not a device read), so the rest is
  the ring, charged about 12.4 MB below its 134 217 728 bytes. Why was not
  found; the same device also charged a fresh 64 MiB weight block at 54 411 264
  in a throwaway probe after the backend had freed memory, which suggests the
  budget reuses freed pages, unverified. Since the re-clamp only shrinks, every
  room where the clamp binds serves that much less context there than before:
  108 tokens on Qwen3-0.6B and 780 to 816 on Qwen3.5-0.8B in
  `auto_ctx_before_the_load_is_the_ctx_after_it`'s sweep. The RX 7900 XTX
  charges the ring in full: its load took 300 032 (Qwen3-0.6B) and 299 008
  (Qwen3.5-0.8B) bytes MORE than the floor and the ring, which the re-clamp
  takes back as 0 to 24 tokens. Options: (a) keep it (safe, the loss above); (b)
  allocate the ring when the backend opens, so both readings include it (128 MiB
  held by sessions that never load, and an infr-vulkan change); (c) let the
  re-clamp raise an auto-sized window back toward the window the pre-load clamp
  cut from (the runner would need that bound, and placement and the chunk pin
  were decided at the smaller window).
- **Releasing the staging ring before the post-load check would return nothing
  measurable.** The ring is drained when the weight-load scope ends, after the
  KV allocation, so the re-clamp sees it allocated. Draining it first would help
  only on a device that gives freed memory back to its budget at once. Measured
  2026-11-24 with a throwaway probe (one weight block, one staged upload to
  create the ring, then the drain): the ring took 134 463 488 bytes of
  `alloc_room` on both the integrated GPU and the RX 7900 XTX, and the drain
  returned 0 on both, read straight after it. Whether the room comes back later
  was not measured.
- **Not priced, and not knowable before the load:** tails first-fit strands past
  the floor (none on the two cached models; gemma-4-31B's 2.20% tails were
  measured before the floor existed, and how much of them it covers was not),
  the driver's own memory during the load (the 0.3 MB above on the RX 7900 XTX,
  none on the integrated GPU), and memory another process takes meanwhile. Each
  makes the pre-load window larger than the re-clamp's, which cuts it as before.
- **More memory can give fewer tokens.** The default ladder's policy pins q8_0
  only for a full rescue or for the minimum, so a room where f16 holds the
  minimum gets f16 at fewer tokens than a slightly smaller room that fell to
  q8_0: Qwen3-0.6B on the integrated GPU ran 1 641 tokens in q8_0 at 1150 MiB of
  room and 1 330 in f16 at 1200. A visible consequence of the policy (f16's
  faster decode over a larger window), not a defect in the fit.
- **An explicit window can still load and be refused** (medium: the refusal is
  clean and names the sizes, after a full weight load). `refuse_explicit_ctx`
  checks the cache's floor against `alloc_room` alone, and `vulkan_moe_binder`'s
  dense residency and streaming budgets price the weights at `weight_footprint`
  and hold no reserve, so an explicit f16 window between the fit and what the
  footprint leaves is placed resident and refused after the weights by
  `refuse_unallocatable_kv` (B12's test). Options: the binder prices
  `preload_held`'s weights and staging, so such a window streams or takes q8_0
  instead; or `refuse_explicit_ctx` folds the weights in for a model placement
  keeps resident. Not done: the same budgets size the streaming and MoE tiers.
- **MoE: the paged fit and placement now hold back the same bytes, and a
  boundary room was measured.** The re-clamp's minimum and refusal reach an MoE
  session (its q8_0 retry does not: `may_auto_q8` excludes MoE). Its pre-load
  fit goes through `paged_load_held` (the resident weights at their arena floor,
  the pager's arenas and upload ring, the staging, `POST_KV_DEVICE_RESERVE`),
  and placement's pager budget holds back the same bytes, so the arena cannot
  consume the staging and reserve the fit left for the cache. Measured on the RX
  7900 XTX: at a room whose paged fit was 2048 tokens the clamp opened 1280 (the
  model backend's own driver memory takes the difference from the room the test
  computed), the re-clamp kept 1280 and the generation ran; at 10 GiB the fit is
  73216 and the served window is the 40960 placement want. The arena floor is a
  conservative over-estimate for a model whose embedding table is not uploaded
  (Qwen3-30B-A3B: 390 MiB here), which masked the old budget's
  staging-and-reserve overstatement at these rooms; the arithmetic regression
  test (`the_pager_grant_leaves_the_fitted_context_its_room`) prices the exact
  allocations and is what fails on the old budget.
- **Not verified:** Windows drivers, Metal (no `device_alloc_room`, unchanged),
  the multi-device wrappers (they never call the pre-load fit, read in code),
  and `infr serve --parallel N`, whose per-slot window is now divided from the
  priced fit (not run).

Also from the VRAM limit slice, not done: `infr serve`'s `/status` reports the
limited `VramInfo` totals without saying they are limited
(`infr_server::DeviceMemory` has no field for it); `infr tune show` prints no
memory figure, so only its startup log line names the limit.

### B14 — verification gaps from the 2026-08-02 decode-attention and KV-fit slices

**Tag:** raised 2026-08-02 · **Blocked on:** nothing; each is a measurement
someone has to run

Recorded as gaps rather than left implicit. Everything below shipped without the
check named, and in each case the check is cheap — the reason it is missing is
time or hardware, not difficulty.

- **Metal and CPU are unexercised for the KV-fit change.** Only the Vulkan path
  was measured. The Apple `#[cfg]`-gated code does not compile locally at all,
  so CI is the only thing that judges it — and CI does: the
  `cargo test (macOS / Metal)` and `cargo check (infr-metal, Apple target)` jobs
  are green. That settles compilation, not behaviour; nobody has run the fit
  math on an Apple device or on the CPU backend. The 2026-08-04 measured
  re-clamp does not change that either way: both backends return `None` from
  `Backend::device_alloc_room`, so they keep the estimate-only path unchanged
  (B8).
- **`infr serve --parallel N` is exercised at N=2 only, and not at a size where
  the window moves.** Two 40960-token slots on Qwen3-1.7B served a request
  (2026-08-04), which covers the fork path but not `vulkan_slot_ctx`'s
  divide-by-N against a window the post-load re-clamp shrank — the engine now
  reads its advertised window back from slot 0 after the warmup, and no run has
  put those two together.
- **The refuse rung's `Err` has never been printed by a real run.** No model on
  this box drives `max(fit_f16, fit_q8)` under `MIN_SESSION_CTX`, so the message
  text — the thing a stuck user actually reads — is untested against a human.
- **The iGPU chunk-ladder filtering is reasoned, not measured.** Filtering
  `ubatch_candidates` to heights below the current one also stops a placement
  sweep raising an integrated GPU's chunk above its watchdog-safe default. That
  argument was never run on an iGPU, and the watchdog is exactly the thing that
  punishes being wrong (see `docs/igpu.md`). `repin_ubatch_lower` (B8's measured
  re-clamp) refuses to RAISE a height for the same reason, and is equally
  unmeasured there.
- **The tightened placement budgets were only exercised on their RESIDENT
  branch** (the 2026-08-02 placement-budget slice). gemma-4-31B, gemma-3-12b and
  Qwen3-30B-A3B all stay resident on this box, so `dense_stream_budget_at` and
  `moe_expert_budget`'s `None` arm (dense weights + KV past the ceiling — the
  hard error) were verified only by unit test, never by a run that actually
  streams or pages. A model that does not fit this card would cover both;
  `INFR_CACHE=<size>` forces the streaming path but with the caller's budget,
  not the derived one.

### B15 — `attn_decode` crosses over and LOSES on gemma above d16384

**Tag:** measured 2026-08-02 · **Blocked on:** a decision — gate the
specialization, or accept 1.5% at deep context on gemma

`attn_decode` (B7 slices 3a/3b) is bit-identical to `attn_partial` and leaner on
paper (96 VGPRs / 3072 B LDS against 120 / 5120), and it wins at every depth
measured before this one. On **gemma-3-12b at d32768 it loses 1.5%** (tg128 70.8
/ 70.8 / 70.6 / 70.6 ON against 71.9 / 71.9 / 71.7 / 71.7 OFF).

**Where the time goes.** At d32768 the specialized family costs 128 × 335.7 µs +
640 × 18.1 µs = **54.6 ms** across the same 768 pass-1 dispatches that
`attn_partial_bda` serves in **51.0 ms** — 7.1% slower on attention, which lands
as +1.4% on the device total (229.8 vs 226.6 ms) and shows up as the 1.5%
throughput loss. `attn_combine` is untouched (9.3 ms both legs), so the whole
difference is pass 1.

**The global (non-SWA) layers are the regressor, and the argument needs no
modelling.** Because the SWA kernel is flat in depth, the d8192 → d32768 DELTA
belongs entirely to the 128 global dispatches: ON `attn_decode_hd256` goes 79.2
→ 335.7 µs (**+256.5**), OFF `attn_partial_bda`'s total goes 22.3 → 51.0 ms
(**+224.4 µs** per global dispatch). The specialized kernel scales **14% worse
with depth**. Taking the SWA cost as equal in both legs (18.4 / 18.4 / 18.5 /
18.1 µs, measured on the ON leg) the implied per-dispatch global cost is:

| depth | `attn_decode_hd256` | implied `attn_partial_bda` global | ratio |
| ----- | ------------------- | --------------------------------- | ----- |
| 4096  | 40.1                | ~43                               | 1.08× |
| 8192  | 79.2                | ~82                               | 1.04× |
| 16384 | 153.4               | ~163                              | 1.06× |
| 32768 | 335.7               | ~308                              | 0.92× |

**Crossover is between d16384 and d32768**, and end-to-end tg128 agrees: 1.008×
at d16384, 0.985× at d32768.

**Why gemma and not qwen35, at the same head dim and the same depth.** Both are
`nh=16 hd=256`, so both grids move the same 537 MB per layer-token — but gemma
has `nkv=8` where qwen35 has `nkv=4`, so gemma's UNIQUE KV footprint is 268 MB
against 134 MB and it gets half the re-read reuse out of the 96 MB Infinity
Cache. Achieved rate at d32768: qwen35 537 MB / 152.9 µs = **3.5 TB/s**
(cache-served, and the specialization wins 1.09× there); gemma 537 MB / 335.7 µs
= **1.6 TB/s**, far closer to DRAM. HYPOTHESIS, consistent with all the data but
NOT directly instrumented (no counter was read): the leaner kernel's extra
occupancy — 16 waves/SIMD against 12 — helps while the kernel is
occupancy/latency-limited and hurts once it is streaming-bound, because more
concurrent streams cost locality. Reading RGP/`RADV` memory counters on the two
builds at d32768 would settle it.

**The options.** (a) Leave it: 1.5% on one model at one depth, against 4–7% on
Qwen3-30B-A3B and 1.09× on the qwen35 kernel. (b) Gate `attn_decode` on
something that predicts the regime — the crossover tracks `kv_len * nkv * hd`
against cache size, not depth alone, so a depth threshold would be wrong on
qwen35, which is still gaining at d32768. (c) Chase the occupancy hypothesis and
fix the kernel rather than gate it. Nothing here is urgent; it is recorded so
the next profile does not rediscover it as a mystery.

**Related, not the same thing:** `docs/perf/results.md` used to say "the
decode-at-depth cells are now stale by 4–8%". The 2026-08-03 re-sweep settled
that: the `tg64@d4096` column moved **+0.021× averaged over all 35 rows**, with
the gain concentrated on Qwen and MoE rows (Qwen3-30B-A3B 0.91× → 0.96×,
Qwen3-14B Q4_K_M 0.94× → 1.00×) and nothing measurable on gemma (Gemma-3-12B
1.13× → 1.14×). The doc now says that instead of extrapolating. The d32768
regression this entry is about is beyond the table's depth and unaffected.

### B17 — the submit splitter arms for real on Qwen3.6-27B at d4096

**Tag:** measured 2026-08-03 (the `results.md` re-sweep) · **Blocked on:** a
decision — soften the trigger, or accept that one table row is measured with a
different submit structure

B6 recorded `VulkanBackend::observe_forward`'s submit splitter as a latent
hazard that had never fired. It fires. Benching **Qwen3.6-27B Q4_K_M** at
`-d 4096`, the untimed depth prime is a single 1633-dispatch forward that takes
**~1.01 s** — just past the 1 s `SUBMIT_DANGER_NS` threshold — so the cap
latches and every later forward in the process, **including the timed ones**,
splits every ~400 dispatches. Reproduced in **3 of 3** processes (caps 392 / 401
/ 403, read from the `submit_cap` field `infr bench --json` emits and the
matching WARN line). It also arms on **Qwen3-30B-A3B** on four of the nine
deep-context legs: cap 269 on `pp512`/`tg128` at `-d 32768`, and 342 / 222 on
`pg8192,512` at d16384 / d32768. It does not arm on the d16384 `pp512`/`tg128`
legs or anywhere at d8192, so the trigger tracks the single longest forward in
the process, not the depth. Also observed 2026-08-04 on **gemma-3-12b Q4_K_M at
`-p 131056`** (cap 133) — a whole-window prefill is long enough to latch it, so
any deep-prefill measurement on that model is split too.

**Why it matters.** The dispatched kernels stay byte-identical, so this is
invisible to `INFR_PROF_OPS` and to any golden; only the submit structure
changes. Two consequences:

- `results.md`'s Qwen3.6-27B `tg64@d4096` and `pp4@d4096` cells, and every
  deep-context row past d8192, are measured under a split submit while every
  other cell in the table is not. The doc flags this; the cells are not wrong,
  they are just not the same experiment.
- The trigger is a **wall-clock sample of one forward, at a threshold this model
  sits within 2% of**, so a slightly warmer or busier box would flip the row.
  Reproducing 3/3 here is the luck of that margin, not stability.

**What was NOT done:** no A/B of the split against `INFR_SUBMIT_DISPATCHES=0` on
this model, so the size of the effect on those two cells is **unknown** — it may
be nothing. That measurement is the obvious next step and is cheap.

**Options.** (a) Leave it. (b) Exclude the untimed depth-prime forward from
`observe_forward`'s sampling, which is arguably what the guard always meant —
the watchdog risk is about user-visible forwards, and the prime is one
deliberate bulk operation. (c) Raise the threshold. (b) looks right but changes
iGPU watchdog behaviour, so it is not a one-liner — see `docs/igpu.md`.

### B18 — three rows the 2026-08-03 re-sweep left unexplained

**Tag:** measured 2026-08-03 · **Blocked on:** nothing; each needs a profile

Recorded so the next `results.md` reader does not have to re-derive them. All
three are reproducible, not variance: `pp512` and both decode columns now repeat
to under 3.4% peak-to-peak over four full runs (see the doc's variance box).

- **Gemma-3-1B Q4_K_M `pp512` = 0.95×, and it is real.** Four independent runs
  gave 0.95 / 0.95 / 0.95 / 0.94. The doc used to dismiss the small-model
  `pp512` cluster as "prefill variance, not a real deficit"; that explanation
  died with the warm-rep fix. It is **dtype-specific, not architectural** — the
  same model's Q2_K reads 1.05× and its Q8_0 1.30× on the same column. Nobody
  has profiled the Q4_K prefill path on a 1B gemma.
- **Qwen3-14B Q8_0 `pp4@d4096` = 0.95×** — the table's only `pp4@d4096` loss.
  `results.md` footnote ⁷ used to imply this cell was 1.18×; that figure was the
  legacy-int8-GEMV slice's own before/after A/B, never a table cell, and the doc
  now says so. Why the small-m prefill path loses on Q8_0 specifically, when the
  same slice's +28.8% held on every other legacy format, is unexplained.
- **Llama-3.2-1B `tg64@d4096` = 0.88× (Q8_0) / 0.94× (Q4_K_M)** — the worst cell
  in the table, on the smallest model in it, while both of that model's other
  columns win. Reproducible (0.92–0.94× on Q4_K_M across four runs). An isolated
  small-model decode-at-depth deficit with no named cause.

**Coverage gaps in that sweep, stated plainly.** The Ternary-Bonsai Q2_0 table
(CPU oracle), the Llama-4-Scout pager figures and DiffusionGemma's `dg-e2e` were
**not** re-measured — of the DG pair only `dg-step` was. Metal was not measured
at all. The oracle was a cached `llama-cpp-vulkan-b9833` release build run
through an `LD_LIBRARY_PATH` shim, because the distro `llama-cpp` (b10182) links
ggml 0.17 against an installed `ggml-vulkan` 0.15.3 and **no system llama.cpp
binary runs on this box** (`undefined symbol: ggml_dsv4_hc_post`). The packaging
fix is not ours; the shim lived in session scratch and will not survive, so the
next sweep needs its own working oracle before it starts.

### B21a — the DG abort poll is wired but has never fired in a real run

**Tag:** CR-2026-08-03 M3 residual · **Blocked on:** nothing; it is a test that
needs a live DG serve request

`DiffusionGemmaChat` now threads `RequestCtx` into `diffusion_generate`, which
polls the abort latch at each BLOCK boundary, and the per-request seed is
resolved by `resolve_seed` (unit-tested). What is not tested is the poll
actually stopping anything: `diffusion_generate`'s loop needs a loaded
DiffusionGemma model, so no unit test can drive it, and the wiring was verified
by reading rather than by cancelling a real request.

Two things to check by hand against `infr serve` hosting a DG model: a client
disconnect mid-generation stops at the next block instead of running every
remaining block, and `serve.request_timeout_secs` does the same. Both latch the
same flag, so one test covers the mechanism.

Also still true, and by construction: a block is the finest granularity
available. `denoise_block` runs a whole canvas to completion, so a cancelled DG
turn stops at a block boundary, not immediately.

### B30 — the GGUF weight mmap trusts the file, and cannot enforce it

**Tag:** PR#90 · **Blocked on:** nothing outstanding; detection SHIPPED, the
preventing half is deliberately not attempted

`Gguf::open` maps the model file and hands out `&[u8]` slices into it for the
mapping's whole life. Nothing stops another process writing or truncating that
file: a write mutates memory Rust believes is frozen, and a truncation turns a
resident page into `SIGBUS` on next touch. That invariant is stated on `open`
and remains **UNENFORCED** — `infr_gguf::watch::WeightWatch` notices the breach,
it does not prevent it. Statting the HELD DESCRIPTOR rather than the path is the
load-bearing choice and `a_rename_into_place_is_not_a_change` pins it:
`infr pull` renames into place, which leaves a live mapping on the old inode
perfectly intact, so a path-stat would cry wolf on the one file-replacing
operation infr itself performs.

**Known boundaries of the detection, none worth closing on current evidence:**

- A same-length in-place write whose mtime is then restored is invisible. The
  only alternative is hashing gigabytes per check.
- `serve` checks per REQUEST, so a change landing mid-request is caught by the
  next one, after that response has already streamed. Post-checking would not
  un-send it.
- **The CLI's watches are still a second open of the model.** Since 2026-11-25
  `WeightWatch::for_model(&Gguf)` watches a loaded model's own descriptors
  against the stamps `Gguf::open` took before mapping (`Gguf::shard_handles`),
  and the pager's reader is built from the same handles
  (`FileBlockIo::from_handles`). But every `infr-cli` caller (`run_chat`,
  `SeamGenerator`, `ParallelGenerator`, the bench arms) still calls
  `WeightWatch::open_model(path)`, which maps the model a second time, because
  the model's own `Gguf` lives inside `SeamModel` (and the DiffusionGemma, Metal
  and `ParallelSeam` paths) and none of them hands it out. So a rename landing
  between the CLI's watch and the model's load leaves the two on different
  inodes — a missed detection, never a false one. Closing it means exposing a
  `WeightWatch` built from the loaded model (e.g. a `SeamModel` method) and
  threading it through each of those paths in `infr-cli`.
- **The Windows side of the shared descriptors has only run in CI.** Every
  reader handle is `infr_plat::fileio::reopen_for_reads` of the mapped
  descriptor (`ReOpenFile` on Windows, a file object of its own per handle).
  Compiled here for `x86_64-pc-windows-msvc`; whether a rename over a mapped or
  open file is refused or allowed there, and whether NTFS shows another handle a
  writer's mtime change before that writer closes its handle, are both unknown
  until the CI Windows job runs the tests (which accept either rename outcome).
- **mtime resolution is coarser than it looks.** In the 2026-11-25 red runs a
  file written, renamed over the original and stamped within a few milliseconds
  on this box's filesystem carried the SAME mtime as the file it replaced, so a
  same-length in-place rewrite landing in the load's own timer tick is invisible
  to every stamp check here, not only one whose mtime was restored on purpose.
  The tests move the mtime explicitly for that reason.

**Considered and rejected: copying the file into an anonymous mapping.** PR #90
did exactly that and it works, but it is not affordable. Measured on a 16 GiB
Qwen3.6-27B, warm page cache, two reps each: warm load 1.87 s → 10.5 s (5.6x,
re-opening almost exactly the gap `model-load-time` closed), and 14 GiB of
evictable page cache became 20.2 GiB of anonymous RSS. Anonymous pages are
swap-only, so a model larger than RAM goes from slow to unrunnable — the Llama-4
Scout blob on this host is 47.5 GiB against 60 GiB of RAM. Reverted in
`5ba6b3f`; the same PR's tensor byte-count overflow check was kept.

**Considered and rejected: an advisory `flock`.** `infr` cannot corrupt its own
mapping in the first place — `pull.rs` downloads to a temp and renames, nothing
anywhere opens a blob for writing — so a lock has no in-house writer to conflict
with. And it does not bind the writer that actually matters:
`cp new.gguf live.gguf` opens the destination `O_TRUNC` and takes no lock, nor
does any editor, nor llama.cpp. Reusable machinery exists (`FileLock` in
`pull.rs`) if this is ever revisited, and it should be taken SHARED — exclusive
would stop two `infr` processes sharing one model. `FileLock` is portable as of
PR #91: the `libc::flock` call is now a `cfg(unix)` arm with a `LockFileEx`
counterpart, so a revisit no longer has to solve Windows first, and CI tests it
on windows-2025 as well as ubuntu-26.04 and macos-15.

### B31a — what the weekly miri job does NOT cover

**Tag:** PR#90 review residual · **Blocked on:** nothing; recorded so the
coverage claim stays accurate

Miri runs weekly against `SpinPool` and `infr_core::hostpager` via
`.github/workflows/cron.yml` (which carries the reasoning for its flags — two
upstream workarounds are load-bearing and must not be "simplified" away). That
covers `collect`'s raw base pointer, its `set_len` over uninitialized slots,
`CollectGuard`'s `drop_in_place` during unwinding, the `Vec::from_raw_parts`
rebuild, and the host pager arena's per-slot raw-pointer slices across threads.
What it does not, and will not:

- **`kernels.rs`** — 168 of `infr-cpu`'s 191 `unsafe` uses are x86 SIMD, which
  miri cannot execute. That unsafe stays unchecked by anything but review.
- **Every FFI crate**, by construction: `infr-vulkan` dlopens `libvulkan`,
  `infr-metal` talks to a real GPU, `infr-gguf` maps a file, `infr-hub` takes an
  `flock`.
- **`infr-core` and `infr-chat` in FULL** — both probed crate-wide, neither
  finished inside the window it was given (10 and 50 minutes; `infr-chat` had
  completed 16 of 58 tests when stopped). Those bounds are "did not finish by",
  not measured durations. Little is lost: `infr-chat` contains no `unsafe`, and
  `infr-core`'s uses outside `hostpager` are three, one being a `libc::kill`
  miri cannot execute. The `hostpager::` filter added later runs in seconds, so
  the crate-wide cost was never the obstacle for the part that matters.

### B34 — no fuzz targets, and there is an obvious first one

**Tag:** cron slice 2026-08-04 · **Blocked on:** nothing; scoped out of the cron
slice that surfaced it

The sibling repos' `cron.yml` runs `cargo-fuzz`; this one does not, because the
tree has no fuzz targets. hjkl's job guards its absence with
`if [ -d .../fuzz ]`, which is a job that reports "skipping" forever — a check
that cannot fail — so it was left out rather than copied.

`infr_chat::tools::parse_tool_calls` is the target that has already earned it.
It parses model output, which on `infr serve` is steerable by whoever sent the
request, and it has produced one unbounded-allocation hang in that position
(`{a:[}]}`, fixed in `0aa0661`). `delimiter_soup_always_terminates` now covers
every 6-byte body of container punctuation exhaustively, which is a floor rather
than a ceiling — libFuzzer over the same entry point would reach the string,
escape and `\u` paths that the punctuation alphabet cannot.

Adding it means a `fuzz/` crate, a nightly job, and a decision about how long
per target per week.

### B35 — tiered weight paging: phase 4 unbuilt, phase 5 one lever in

**Tag:** design slice 2026-08-04 · **Blocked on:** phase 4 needs Apple hardware
this host does not have

`docs/disk-streaming-plan.md` carries the design and the per-phase verification.
**Phases 0-3 have LANDED** (baseline measured, core `blockio`/`hostpager`/pins,
CPU backend on the DRAM tier, and the Vulkan third tier under BOTH dense
streaming and the paged MoE cache — numbers in `docs/perf/results.md`), and the
tier now **beats mmap on both backends**: CPU 2.06x at a 1.5 GB cap, Vulkan
2.17x on decode at an 8 GB cap with a 7 GB arena (1.41x with a 3 GB one). What
is left:

- **Phase 4, Metal / UMA collapse.** Unbuilt and **unverifiable here**: no Apple
  hardware, and `infr-metal` does not compile on this box. Writing it blind
  would produce code whose only evidence is that it type-checks in CI. Its own
  precondition is the `qui_cache` gate below. The options and their trade-off
  are written out in the plan's §7 as an open question for the user — do not
  re-derive them.
- **Prefetch is deprioritized, and that reversal is the useful part.** It is
  still unbuilt on every backend (`HostPager::pin` reads synchronously, and on
  Vulkan under the dense/MoE session mutex). It was recorded here as "the
  leading suspect" for the GPU tier being slow. It was not: the run is I/O-bound
  by orders of magnitude — roughly 12.5 GB read per token against tens of
  milliseconds of GPU compute — so hiding a read behind compute has nearly
  nothing to hide it behind. The read was too SLOW, not too LATE, and the
  concurrent reader is what fixed it. Prefetch only becomes interesting once the
  arena is big enough that the tier stops being I/O-bound. Do not build it
  before then.
- **The reader's concurrency, by platform.** `FileBlockIo` splits a block across
  `IO_FANOUT` concurrent positioned reads, measured 1.2-1.5 → 2.2 GB/s on Linux
  on the Samsung 980. On Windows a handle opened for synchronous I/O runs its
  requests one at a time, so since 2026-11-16 every shard is opened `IO_FANOUT`
  times and reads take the handles in turn: with random 2.75 MB reads of the 98
  GB V4 file, sixteen threads on one handle read 0.65 GB/s (one thread's speed)
  and four threads on a handle each 1.05 GB/s, eight or sixteen no more
  (standalone bench). Untested on macOS. A rotational disk is also untested and
  is the one case where the concurrency could plausibly HURT (seek
  interleaving); nothing in the code adapts to device type.
- **The rest of phase 5**, still gated on measurements not taken: io_uring only
  if the reader proves queue-depth bound beyond what `IO_FANOUT` concurrent
  `pread`s reach (on this drive they already hit the device ceiling, so there
  may be nothing left), frequency-warmed DRAM for MoE-on-GPU, exclusive
  VRAM/DRAM placement for MoE, and multi-GPU/MTP coverage (TP/EP/pipeline
  binders and MTP's second weight set bypass the tier entirely).

Constraints the remaining phases must handle, recorded so they are not
rediscovered:

- `infr-metal`'s `qui_cache` factored arm copies the transformed weight out and
  retains it unboundedly, keyed by `MTLBuffer::id()`. Correct, but it is a
  second full copy of every touched weight in host RAM, so a paged Metal model
  must gate or budget it (plan §3.4).
- **Host paging is single-process-shaped.** `HostPager`'s exhaustion error names
  `paging.dram`, but nothing sizes the arena against `infr serve --parallel N`:
  the floor is N concurrent working sets and only 1 is priced. A tight budget
  under `--parallel` will surface as that error rather than a deadlock, which is
  the safe failure, but the sizing is still not done. The Vulkan tier is less
  exposed than the CPU one — `DensePagerSession::stage` drops its pin before
  returning, so its floor is one slot per pool regardless of N — while the CPU
  interpreter holds a whole op's pins across the op.
- **The per-read file check (2026-11-25): what it costs and what it leaves.**
  `FileBlockIo::read_block` re-stats every shard a block touched, after the
  read, and fails it by name on a changed length or mtime. The small blocks that
  matter are experts: `Pageable::class` (`infr-cpu/src/paged.rs`) applies
  `MIN_PAGED_BYTES` to a whole expert bank and then cuts it per expert, so
  expert blocks of a few hundred KiB are normal. The measured costs are in
  `perf/playbook.md`. So at a realistic expert size the cost is about 1% of a
  page-cache hit and less against a read that goes to disk. A cheaper form (stat
  once per request or per forward pass) was not built; it would give up catching
  a change between two reads of the same request. Windows' `metadata()`
  (`GetFileInformationByHandle`) was not measured. What it leaves: a block
  already resident in the DRAM arena before the change keeps being served (it
  holds the bytes the model loaded, so it is consistent, not wrong); nothing
  reloads, so every later request fails until a restart; and the failure has
  only been driven by unit tests, never through `infr serve` or a paged run. A
  failing `fstat` after a read is reported with the path and the read's own
  error, but no test drives that path.

### B36 — paging optimizations found by review, measured but not built

**Tag:** paging review 2026-08-04 · **Blocked on:** nothing; each is scoped out
of the slice that found it

A read of the whole paging path (DISK `blockio`, DRAM `hostpager`, VRAM
`infr-vulkan::pager`, the CPU `paged` pools and the seam placement) against the
counters `INFR_PAGER_STATS` reports. Three items LANDED from it — the concurrent
reader, the admission doorkeeper, and auto-sizing — and only the last leaves a
residue worth tracking; what follows is that plus what was deliberately left.

- **Auto-sizing LANDED on every platform; only Linux has been measured.**
  `infr_core::hostmem::available_bytes` sizes the arena from
  `infr_plat::mem::available`, which now has a Linux arm (`MemAvailable` floored
  by the tightest cgroup limit), a macOS arm (`host_statistics64`) and a Windows
  arm (`GlobalMemoryStatusEx`, clamped by a Job Object limit). The tier turns
  itself on whenever a model does not fit. Measured on Linux only: it picks 7.44
  GB under an 8 GB cap and reaches 0.38 t/s against the swept best of 0.39. The
  macOS and Windows arms are only checked for plausible figures (the
  `*_live_probe_is_plausible` tests, which pass on CI's macOS and Windows legs);
  neither has been benchmarked against a cap. **The rule changed on 2026-11-16**
  from leaving an eighth of available memory to leaving half (and, on the CPU,
  pricing the run's KV cache, unpaged weights, a 1 GiB activation reserve and
  the repack cache first): an eighth sized a 38.47 GB arena on the Windows box
  and starved it (§ B-DSV4-REAL). The Linux 7.44 GB / 0.38 t/s figure above was
  taken under the old rule and was not re-measured; under an 8 GB cap the new
  rule takes about half as much, for the Vulkan tiers too. The trade on the GPU
  side, measured on this box by forcing the two rules' budgets for a 9
  GB-available machine on Qwen3-30B-A3B Q4_K_M (RX 7900 XTX, `paging.cache` 2
  GiB): decode 7.96 → 7.53 tokens/s, host-tier hit rate 53-55% → 37-39%. Run
  automatically on this box both rules size the whole 17.55 GB of experts, so
  comparing against the old tree there would measure nothing.
- **The unified-memory path's sizing is unverified.** An iGPU/APU streams
  `DISK → GPU-accessible RAM` with no host cache (`HostPager::stream_only`,
  selected by `DeviceCaps::unified_memory`). The MECHANISM is covered on a
  discrete GPU by `INFR_DRAM_BYPASS` — the dense leg in `dense_tier_parity`
  content-checks it and the MoE leg in
  `gpu_seam_paged_moe_host_tier_matches_resident` is token-identical. The
  SELECTION is seen on the Ryzen 9950X3D's Raphael iGPU (RADV): `unified_memory`
  is set there and the banner prints `UNIFIED MEMORY` (run). What is NOT covered
  is the sizing: nothing sizes `paging.cache` (which on such parts comes out of
  shared RAM) against HOST memory the way `paging.dram` is. Streamed models DO
  run on the Windows box's iGPU (`Vulkan1`, 2026-11-15, the arena-less
  `stream_only` host tier selected automatically): ERNIE-4.5-0.3B and LFM3-1.7B
  F16 at `paging.cache=200m` are token-identical to resident
  (`gpu_seam_dense_stream_f16_matches_resident`), and the GPU gate filter
  (`test(gpu_seam) | test(stream) | test(tier) | test(paged)`, the Qwen3-1.7B
  `gpu_seam_dense_stream_*` tests among them) passes there; ERNIE-4.5-0.3B F16
  measured pp512 271.1 and tg32 11.9 t/s streamed against 295.7 and 37.4
  resident. Left: the feature (a host-memory term in the arena sizing). Metal
  has no pager until phase 4, so it inherits none of this yet.
- **Layer-major prefill LANDED; what is left is where it does not reach.** The
  chunk loop now runs inside the layer loop for a streamed model
  (`seam::layer_major_prefill`, the `spans`/`chunks` walk in
  `generate_dense_backend`), so a prompt sweeps the weight set once instead of
  once per chunk. Re-measured on the B36 shape — Qwen3-14B Q8_0 / RX 7900 XTX,
  `MemoryMax=8G`, `paging.cache=2g`, `paging.dram=6g`, P=4096, three rounds with
  the arm order permuted and a cold page cache before every run — at the
  1024-row default chunk: 25.27 → 6.31 GB read and 341.9 → 779.9 pp t/s, the
  read volume now exactly a single-chunk prefill's. The residue:
  - **The remaining gap to the single-chunk arm is HOST cost, not I/O.** Same
    6.31 GB, but 779.9 t/s against 1049.6: layer-major builds and compiles a
    graph per (layer, chunk) — 40 x 4 here — where the one-chunk arm builds one.
    `build` re-declares every weight handle for the whole model on each call and
    `alloc_scratch` re-allocates the whole Internal set per execute, so both
    scale with the dispatch count. A per-(layer, batch-shape) plan cache, or a
    span band wider than one layer, is the obvious next lever; neither was
    tried.
  - **The activation reserve is priced at the FULL context, not the prompt.**
    `layer_major_act_bytes` reserves `ctx * n_embd` f32 out of the streaming
    budget (`dense_stream_budget_at`) because those buffers are allocated
    mid-prefill and the arenas are sized before any prompt arrives. A session
    that never fills its window holds that back for nothing — at ctx 32k /
    n_embd 5120 it is 671 MB of arena. Sizing it against a per-request prompt
    length, or reserving in bands, needs the budget to be re-decidable after
    load, which it is not today.
  - **Only the dense Vulkan path, and DeepSeek V4 on the CPU's host arena**
    (since 2026-11-17, `Backend::host_streams`; § B-CPU-EXPERT-PAGING). Vulkan's
    MoE expert paging, MTP, the qwen35/DeltaNet bespoke path, Metal and every
    other family on the CPU keep chunk-major: the gate is `Backend::dense_paged`
    (or `host_streams` with `seam::host_layer_major`), and the E2B arch is
    refused by `layer_major_prefill`'s `spannable` arm (its `per_layer_inp` is
    prologue-built and a later span cannot see it). That gate is load-bearing,
    not belt-and-braces: E2B DOES take the batched-prefill path, so while the
    only refusal was the `assert!` in `build`, a streamed E2B panicked on an
    ordinary `infr bench <e2b> --set paging.cache=200m`. Covered by
    `gpu_seam_streamed_e2b_stays_chunk_major`. A paged MoE prefill has the same
    `ceil(P/ubatch)` structure and was never swept; whether the expert cache's
    locality makes it the same win is unknown.
  - **Not measured: more than one prompt length, and any model but this one.**
    The sweep is P=4096 on one dense model, one drive, one GPU. The claim that
    the ratio grows with prompt length is arithmetic (`ceil(P/ubatch)` sweeps
    become one), not an observation.
  - **`Capabilities::graph_input_inplace` is answered, not tested, for Metal.**
    It is set true there on the strength of `infr_core::exec::writes_back` being
    shared with the CPU interpreter — read, not run. Nothing on Metal takes the
    layer-major path today (its backend hosts no dense pager), so the flag is
    inert there until something forces it on.

- **The dense session mutex spans the disk read.** `stage_dense_linear`
  (`infr-vulkan/src/adapter.rs`) holds `be_.dense_pager().lock()` across
  `DensePagerSession::stage`, which reaches `HostPager::fill` and blocks on I/O.
  Irrelevant to `bench` (one sequence), but under `infr serve --parallel N`
  every sequence serializes on every other sequence's disk reads. Related to the
  `--parallel` sizing gap recorded in B35 but a distinct problem: that one is
  about arena capacity, this one is about lock hold time.

### B37 — a macOS break in `infr-llama` still costs a macOS runner (2026-09-02)

**Tag:** ci coverage · **Blocked on:** nothing; what is left is latency, not
coverage, so it may never be worth doing

This was "the cheap guard does not guard the crate that keeps breaking", and the
coverage half of it is closed. `clippy` and `test` now run natively on
`macos-15` over the whole workspace, so a `WBytes`-style break in `infr-llama`'s
`#[cfg(target_os = "macos")]` arms — the failure that left `test-macos` red from
`e657a66d` to `588653b` — is caught on every commit instead of being discovered
by whoever next looked at the Metal job.

What remains is only how FAST it is caught. `metal-check` cross-lints from the
Linux runner in about a minute and covers the nine crates that cross-build;
`infr-llama`, `infr-hub`, `infr-chat`, `infr-engine`, `infr-server` and
`infr-cli` cannot join it because `ring` and `esaxx-rs`/`onig_sys` compile C for
the target and need an Apple SDK (locally both fail with
`unrecognized command-line option '-arch'`). So a break in those six is found by
a macOS runner in about three minutes rather than a Linux one in about one.

That is a small enough difference that paying for an SDK (osxcross or similar)
on the cross-lint job is probably not worth it. Recorded so the question is not
re-opened from scratch.

### B48 — the segment-abort error paths are wired but never fired (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** a way to make these calls fail

Every `?` exit inside `execute_static`'s op loop that can drop a live recorder
now routes through `abort_segment`: both `lower_op` sites (since B45), plus
2026-10-27's `resolve` for the paged-MoE gate and the streamed `Linear` weight,
`execute_paged_moe`, and `stage_dense_linear`. `Recorder::finish_nowait` was
checked and needs nothing: it frees its own command buffer and pools on each of
its error exits.

Only the `lower_op` route has been observed. The B45 guard test
(`mla_oversized_dims_are_refused`) is clean under
`VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation` (re-run on the iGPU
2026-10-27), and printed `VUID-vkDestroyDevice-device-05137 … 2 leaked objects`
before its fix. The four newer sites fail only on a broken binding or a paging
I/O error, and no test produces either, so their cleanup is unverified.

### B49 — the full-softmax MoE weight has no regression test, and cannot have one here (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** hardware — a Vulkan
implementation that preserves f32 subnormals

The defect this entry opened with is FIXED: `moe_topk.comp`'s
softmax-without-renormalization branch summed `exp(logit - mx)` over every
expert while `mx` was the max over the SELECTED ones, so a router bias or group
mask could leave the largest raw logit unselected, overflow the denominator to
`+inf` and zero every weight. It now computes its own max over all experts,
matching the CPU oracle's constant.

What stays open is that **nothing guards it**, and nothing can on this box. A
selected expert's weight is `1 / D` where `D` is the denominator the wrong shift
computes; the bug needs `D` past f32's max (3.4e38) to overflow, so the correct
answer the fixed kernel must produce is always below 2.9e-39 — inside the
subnormal range. Measured on an RX 7900 XTX (RADV, no denorm-preserve execution
mode): a weight of 1.8e-35 comes back exactly, a weight of 5.5e-42 comes back as
`0.0`. The fixed and the broken kernel return the same bytes there, so a test
would be a green light wired to nothing; one was written, measured, and deleted
rather than landed. lavapipe was tried as a denorm-preserving second
implementation and the backend refuses it (it needs a pinnable subgroup size of
32; lavapipe's range is [8, 8]).

To close this, either run it under an implementation that preserves subnormals,
or enable `VK_KHR_shader_float_controls`'s denorm-preserve on the pipeline and
re-run the deleted case. The finding and these numbers are also recorded in the
shader beside the fix.

Unrelated residual in the same branch: the extra serial `mx_all` scan runs on
thread 0 once per token per MoE layer, and V2-Lite does take this branch
(softmax gating, `norm_topk_prob = false`). The cost was not measured.

### B50 — Metal cannot run a DeepSeek MoE layer (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** nothing; it is a missing
kernel feature, not a bug, and no one has asked for DeepSeek on Metal

`infr-metal`'s `Op::MoeFfn` arm implements softmax gating + top-k renorm +
output-weighting and asserts on anything else. V2-Lite ships
`norm_topk_prob = false` and V3 is sigmoid-gated, so both already fail that
assert — DeepSeek MoE layers are CPU + Vulkan only. MLA attention itself IS
implemented on Metal and is unaffected.

The arm also read neither `exp_probs_b` nor the group-routing fields: it
destructured them away with `..`, so softmax + renorm + `expert_group_count > 1`
— a legal `deepseek2` config — passed the assert and then routed with neither
the bias nor the group mask applied, picking the wrong experts with no error.
That combination now asserts too, so the gap is loud rather than silent, but the
underlying feature is still missing.

Closing it means teaching the Metal router the same two extensions
`moe_topk.comp` grew: select on `probs + exp_probs_b` while weighting from the
unbiased probs, and mask all but the top `n_expert_groups_used` groups scored by
their top-2 sum. `moe_topk.comp` is the working reference. Note there is no
Apple hardware on the dev box, so this can only be verified on the macOS CI job.

### B52 — weight shapes: which tensors the loader still does not check (2026-11-12)

`seam/wshape.rs` derives each weight's expected dims from `Config` and `wload`
refuses a mismatch by name with both shapes (trailing size-1 dims ignored, as in
llama.cpp). DeepSeek V4's mixer, compressor, indexer and hyper-connection
tensors are checked too (`dsv4_weight_shape`, transcribed from
`deepseek4.cpp::load_arch_tensors`; `attn_output_a` is compared with its dims
past the first folded, so llama.cpp's 3-D form loads), and a V4 file whose
tensors follow a different `attention.key_length_swa` is refused by name.
`synthetic_deepseek2.rs` grows each V4 tensor by one row and expects that
refusal. Not checked, because the expected shape could not be derived with
confidence or the loader does not go through `wload`:

- MLA `attn_k_b` / `attn_v_b` (the `Op::Mla` kernels read them in their own
  head-major layout), and the V3.2 lightning indexer.
- qwen35 DeltaNet tensors, the dual-FFN router / banks / extra norms, E2B
  per-layer embedding tensors, DiffusionGemma's self-conditioning MLP.
- A KV-sharing layer's `attn_k` / `attn_v` (loaded when the file ships them,
  never read).
- `token_embd` when only the host embedding path reads it (CPU backend, untied
  `output.weight`): that path does not call `check_weight_shape`, so a wrong
  `ne0` is read at the wrong stride. Applies to every arch, not only V4.
- The MTP head, whose loader does not go through `wload`.
- V4's `ffn_gate_tid2eid` is checked, but by `generate_dense_backend`'s own
  vocabulary check rather than by `wshape.rs`.
- A LEADING size-1 dim is not ignored; no GGUF writer is known to emit one.

### B-G4-SHARED-KV — what the optional shared-layer K/V slice did NOT verify (2026-11-25)

`session_stable` now loads a gemma4 KV-sharing layer's `attn_k` / `attn_k_norm`
only when the file ships them (`SessionStable::has_wk` / `has_k_norm`; `attn_v`
was already presence-gated by `has_wv`), and `AttnW::wk` is an `Option`.
Verified: `tests/synthetic_gemma4.rs` (CPU, plus Vulkan on both local devices),
and unsloth `gemma-4-E4B-it-qat-UD-Q2_K_XL.gguf` against `llama-debug` logits on
a 10-token prompt (CPU and Vulkan, 5/5 top-5, same argmax). Not verified:

- Metal: runs only in CI, and no CI test loads a file with stripped shared
  layers on Metal.
- Tensor parallelism and pipeline split on such a file (never run; both key
  weights by name, so a missing tensor should simply not appear).
  `dense_multi_gpu_guard` refuses every file with per-layer embeddings, so the
  real E2B and E4B files cannot reach either path; only a gemma4 file that
  shares KV without per-layer embeddings could.
- Depth: the real-file oracle prompt is shorter than the 512-token window, so
  the shared window layers reading past it was not exercised on the real file
  (the synthetic test does exercise it, with a 4-token window).
- Greedy text against `llama-cli`: the local `llama-cli` build ignored `-no-cnv`
  and ran a chat turn, so only the logits oracle was compared.
- `Config::kv_src_layer` is llama.cpp's reuse rule as written (the lambda next
  to `n_layer_kv_from_start` in `llama-model.cpp`), assumption included: the
  last own-KV layer is full attention and the one before it sliding-window. That
  holds for E2B and E4B. Neither implementation checks the source layer's window
  type or head width against the sharing layer; whether infr validates that
  anywhere else was not checked.
- Found by the review, older than this slice and not fixed: `has_wv` in
  `session_stable` is gated by the tensor's presence on every architecture, so a
  file of any family missing `attn_v` would run with V = K where only gemma4
  defines that. Read in code; whether another per-architecture tensor check
  refuses such a file first was not checked.

### B58 — what the concurrent-pull slice did NOT verify (2026-08-10)

**Tag:** concurrent-pull slice coverage · **Blocked on:** nothing; each line is
a gap, stated so the coverage claim stays honest

`hub.pull_jobs` and `pull::fetch_all` are covered by six tests against a local
HTTP origin (`infr-hub/src/testhttp.rs`) — all files land, the bound is asserted
on the peak the SERVER observed, `jobs = 1` stays sequential, a planted partial
resumes under concurrency, a stale `If-Range` restarts rather than splices, a
sha256 mismatch is refused and unlinked, and a failure stops the fan-out — plus
one real 229 GB five-shard pull. Not covered:

- **A concurrency bound above 5 in anger.** SUPERSEDED in part by the ranged
  slice, which ran the default 8 against one object: aggregate 79.9 MB/s, 10.0
  MB/s per connection against 15.6 MB/s for a lone one. So the knee is somewhere
  between 5 and 8 and the AGGREGATE is flat across it (78.7 MB/s at five, 79.9
  at eight) — this host tops out near 80 MB/s whatever the count. What is still
  unmeasured is a bound above 8, and whether the ceiling is the link, the CDN or
  a per-client cap.
- **Two `infr` processes pulling the same model at once.** The per-blob `flock`
  that serialises them is unchanged and still unit-tested (`infr_plat::lock`'s
  `a_held_lock_excludes_a_second_holder`), but no test starts a second process,
  and the cross-process case is now N locks held at once instead of one.
- **A repo with more files than the bound.** `DeepSeek-V3.2-REAP`'s 236 shards
  is the case the bound exists for, and it has only been exercised at 10 files /
  3 workers against a local origin with the progress group HIDDEN. What that
  leaves unknown is the shape of the bar block over a long queue: `indicatif`
  reaps a finished bar's line only once every bar ahead of it has also finished
  (`BarState::drop` marks a zombie; `MultiState::draw` reaps consecutive zombies
  from the head), so files completing out of order could leave the redrawn block
  growing past `pull_jobs` lines. Five shards did not show it. If it turns out
  to matter, the lever is `MultiProgress::remove` / `finish_and_clear` on each
  completed bar, at the cost of the per-shard `✓` line.
- **`HF_TOKEN` on a gated repo.** The token now reaches `download_to_blob` from
  inside rather than as a parameter; unchanged in effect, but no gated repo was
  pulled.
- **The progress rendering was read, not eyeballed live.** The five-bar block
  was captured from a `script`-allocated pty and inspected as escape sequences
  (one line per shard, `MultiProgress::suspend` clearing the block around each
  log line), not watched on a real terminal.

### B59 — what the ranged-download slice did NOT verify (2026-08-11)

**Tag:** ranged-pull slice coverage · **Blocked on:** nothing; each line is a
gap, stated so the coverage claim stays honest

Intra-file ranged parallelism (`infr_hub::ranged`, `infr_hub::parts`) is covered
by tests against the local origin (`infr-hub/src/testhttp.rs`) plus unit tests
for the sidecar, the grid, the identity check and the connection budget — each
one shown red before green by breaking what it guards — and by one real pull of
`unsloth/DeepSeek-V3.2-GGUF:UD-TQ1_0`: 161 280 830 528 bytes over 2 404 ranges
through two deliberate `SIGKILL`s, 33.6 minutes at 80.0 MB/s end to end, sha256
equal to HF's `lfs.oid`. Not covered:

- **A re-upload of a REAL object mid-download.** The splice guard is exercised
  only against the local origin. In production the guard that actually fires is
  the plan-time comparison of HF's LFS oid (`x-linked-etag`) with the one in the
  sidecar; the per-chunk `If-Range` has never been seen to reject anything,
  because the CDN answered all 2 404 chunk requests `206`.
- **A connection freed mid-chunk.** A range worker only tries to grow the
  fan-out between chunks (`ranged::grow`), so a download already inside its last
  chunk cannot pick up a permit another file just released. Bounded by one chunk
  time (64 MiB, seconds), and not worth a wake-up mechanism until something
  measures it.
- **An `ETag` that differs between CDN edges.** If one ever did, `If-Range`
  would make that chunk come back `200` and the file would restart as a single
  stream — correct, but slow, and nothing would say why beyond one `warn!`.
  Unobserved in a 2 404-chunk pull, so the risk is bounded but not zero.
- **Chunk retry, beyond the local origin.** A transient failure (send or read
  error, short body, `5xx`, `429`) is retried in place up to `CHUNK_ATTEMPTS`
  times, tested with one dropped body and one `503`. Not tested: the progress
  bar giving back a failed attempt's bytes (`ProgressBar::dec`, read only), and
  a retry against the real CDN, which never failed a chunk in the 2 404-range
  pull.
- **The 64 MiB chunk size was not swept.** It was picked from the two costs it
  trades (a request per chunk against work lost on interruption) and the real
  pull confirms the request overhead is not visible at 80 MB/s, but 32 or 128
  MiB were never run.
- **`hub.pull_jobs` above 8.** See B58: aggregate throughput is flat between
  five and eight connections on this host (78.7 → 79.9 MB/s), so the interesting
  question is now whether anything is left above 8 — untried.
- **Two processes pulling the same big file.** The per-blob `flock` that
  serialises them is unchanged and still unit-tested, and both modes take it
  from the same `.dl-…lock` name so a mode difference cannot dodge it. No test
  starts a second process.
- **A gated repo over ranges.** The bearer token is attached to the probe and to
  every chunk request, but reqwest drops `Authorization` across the cross-origin
  redirect to the CDN (as it should — the CDN URL is pre-signed), and no gated
  repo was pulled.
- **The progress block was read, not eyeballed.** One bar per file is what the
  code does (chunk workers all `inc` the same bar); the real pull ran with
  stderr redirected to a file, where bars are hidden.

### B-FANOUT — what the download fan-out slice left (2026-11-25)

**Tag:** B-DECISIONS-2026-11-25 item 1 · **Blocked on:** nothing; findings and
gaps

What shipped: every file of more than one chunk is fetched as ranges when the
server serves them, even with nothing spare at its start (`fetch_ranged`), and
files starting together divide the spare permits by `Claim::take_share`
(`ceil(spare / files still starting)`, the claims registered in `fetch_all`
before any file takes its share; growth through `ConnBudget::try_grow` is held
off while a file is still starting). A ranged worker alone on its file asks for
every missing cell up to the next landed one in one request (`ranged::span_end`)
and abandons that request at the boundary where a new worker took the next cell.

Real pull, `Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M` (two shards, 3.993 + 0.690
GB), anonymous, cold cache, A = `f3cfa973`, B = this slice, alternated, load
average under 4.2 throughout:

- `hub.pull_jobs = 8`: A 58.3 / 59.3 s, B 59.0 / 64.4 s. Starting fan-outs: A
  seven connections for the small shard and one for the big, B four each. A tie:
  the link is the cap (about 80 MB/s, as B58/B59 found).
- `hub.pull_jobs = 2`: A 62.3 / 91.2 s, B 64.5 / 62.7 / 64.2 s (the third B run
  only verified the bound). A's big shard finishes on its one stream; B's takes
  the small shard's connection when it finishes (socket sampling: one receiving
  socket for most of A's run, two for B's tail; never more than two sockets
  receiving at body rate, 114 of 125 samples at two). The gain depends on how
  fast one connection happens to be: one connection ran at 44 to 64 MB/s in A's
  tails, where `HubCfg::pull_jobs`'s doc still quotes 8.8 MB/s from 2026-08.

Left open:

- **Growth is greedy, not per-file fair.** When a file finishes, its permits go
  to whichever surviving worker reaches a chunk boundary first, one permit per
  worker per boundary, so two survivors can end up unequal. The fair split is
  only at the start. Not required by the decision; a lever if it is ever seen to
  matter.
- **A starting file holds off everyone's growth while it starts.** From its
  claim to its share it is the LFS `HEAD` (retried up to `HEAD_ATTEMPTS`), the
  blob lock and the probe `HEAD`. Bounded by the metadata timeouts; a contended
  lock stands the claim aside first, because another process can hold it for a
  whole download. A late claim can still lose a permit to a growth that checked
  just before it registered (documented on `try_grow`).
- **A file that will not split still counts as starting until it stands aside.**
  A one-chunk object, a range-refusing server or (only when it is found late) a
  stream partial shrinks the first share of every file starting alongside it,
  until growth at their chunk boundaries takes the difference back. A stream
  partial on disk is now seen before any network call (`fetch_and_link` stands
  its claim aside first), so in practice it no longer costs anything — but that
  is a race between one thread start and the other files' `HEAD`s, not a
  guarantee. The other two need a round trip to know (the LFS `HEAD` for the
  size, the probe for ranges) and are left.
- **What a file on one connection still pays over a stream:** one probe `HEAD`
  (the LFS `HEAD` plus the probe took about 0.75 s together in the B logs), and
  an `fdatasync` plus a sidecar rewrite per 64 MiB chunk. A 64 MiB `fdatasync`ed
  write took 35–40 ms here against about 35 ms unsynced. On one connection the
  0.69 GB shard took 14.9 / 15.6 s as a stream and 16.1 / 26.1 / 16.0 s ranged,
  while sharing the link with the other shard, so the overhead is not isolated.
  The lever, if it shows: sync every few chunks on the span path, at the cost of
  re-fetching those chunks after a crash.
- **Abandoning a span costs a connection.** When a lone worker grows, it drops
  its request mid-body at the next boundary: one new TLS connection, and
  whatever was in flight for the cell another worker now owns. Once per growth
  from one worker, not per chunk. The same happens when a server answers a range
  short (`fetch_chunk_once` keeps the whole cells and drops the rest).
- **A dropped request's socket can outlive the next request's start.** After a
  span is abandoned, or a reply too short for one cell is dropped, the next
  request can start a moment before the old socket is gone. Permits are never
  exceeded — the permit is the worker's, not the socket's — but the test hub
  cannot show either way: it stops counting a body before writing it, so a
  socket dropped mid-body is invisible to `peak_concurrent_bodies`, while one
  dropped on its headers is still counted through `BODY_DELAY` and reads as an
  extra body (which is why
  `a_server_that_caps_range_length_still_assembles_the_file` asserts no peak for
  its below-one-chunk case).
- **`hub.pull_jobs` 0 or 1 with a ranged partial on disk** (left by a run at a
  higher setting) still finishes it as ranges, one request per run of missing
  cells, as before this slice. Streaming it instead would throw the partial
  away. The "one request per file" promise is for a fresh download.
- **A one-chunk LFS object no longer probes** (`obj.size` is the hub's LFS size,
  which the probe is checked against anyway). A non-LFS file of one chunk still
  pays the probe.
- **Not verified:** a real server that refuses ranges (local origin only); a
  repo with more shards than connections beyond two (the 236-shard case);
  Windows, including `cargo clippy` for `infr-hub`, which cannot build on this
  Linux host (a C dependency needs `lib.exe`).

### B60 — three CPU-vs-Vulkan tests still pass or fail on a whole-vocab logit cosine (2026-08-11)

**Tag:** CR-2026-08-11 · **Blocked on:** the models (none is ≤1B, so none runs
on this box under the iGPU rule)

`cpu_prefill_matches_llama_debug_dump` showed a whole-vocab logit cosine cannot
separate a match from a mismatch: a **correct** V2-Lite row (both engines pick "
Paris", probability cosine 0.9969) scored **0.774**, while two **unrelated**
Qwen3-0.6B rows scored **0.851** (probability cosine 0.0164). The bias every row
of a model shares dominates it.

Swept 2026-10-28: the docs no longer quote an infr-vs-llama.cpp logit cosine as
evidence (`docs/deepseek.md`'s YaRN entry carries the correction). The
CPU-vs-Vulkan figures in `docs/deepseek.md` and the synthetic tests in
`tests/synthetic_deepseek2.rs` also assert the two backends' argmax is equal, so
the cosine there is a report, not the gate. What still gates on it, all in
`crates/infr-llama/tests/cpu_backend.rs`:

- `gpu_seam_matches_cpu_qwen35moe`: top-5 overlap plus `cos > 0.5`.
- `gpu_seam_matches_cpu_diffusion_gemma`: `overlap || cos > 0.78`, then
  `cos > 0.7`. On the B60 numbers an unrelated row clears both.
- `gpu_seam_matches_cpu_diffusion_gemma_denoise`: per row
  `overlap || mask_tie || cos > 0.8`, and a min-row floor of `0.75`.

Their thresholds were calibrated against measured healthy runs (the comments
record 0.74–0.89), which is exactly the range an unrelated pair also reaches.
Replace each with a cosine over softmax probabilities, re-measured on the model
it guards, and show a broken backend fails it. Needs Qwen3.5-MoE and
DiffusionGemma-26B, plus a GPU the user allows them on.

### B65 — compute grids that can still exceed `maxComputeWorkGroupCount[0]` (2026-11-12)

The spec guarantees 65,535 workgroups per dimension. The elementwise kernels,
the KV store / quantise / dequantise family, rope, `qk_norm_rope`, `attn_kv`,
`attention` and `linear_bf16` now go through `dispatch_wide`, and their shaders
rebuild the flat index from the 2-D grid; a grid at or below the limit is
dispatched exactly as before. A default prefill already takes the split on every
device (`quant_q8` at 512 rows and a 4096-wide layer is 65,536 groups).
`elementwise_ops_split_wide_grids` forces a split for each converted kernel and
compares every byte, with sentinel bytes past each buffer's end. Still on a flat
or tiled grid, each needing real shader rework:

| Sites                                                                                                                      | Grid                                                        | Overflows when                                                                 |
| -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `matmul_proj_at`, native off / cm8 / f16a / f32a, split-K's main GEMM                                                      | tiles: ⌈m/64⌉·(n/64), or n/128 for the warp tiles, × splits | m = 1,024 with n ≥ 262,144 (only if the vocab head ran over every prefill row) |
| i8cm (three variants)                                                                                                      | ⌈m/128⌉·(n/16)                                              | m = 1,024 with n > 131,070                                                     |
| f8cm (two variants), bf16cm                                                                                                | tiles                                                       | not computed                                                                   |
| `attn_kv_split_impl`                                                                                                       | rows·nh·4, shared memory                                    | rows·nh > 16,383 (small-m decode path)                                         |
| `attn_kv_split_dyn_inner`                                                                                                  | nh·n_chunks, shared memory                                  | nh·n_chunks > 65,535; the adapter's bound on n_chunks was not checked          |
| `attention_prefill_flash`, `flash_reg`, `nc_fa`                                                                            | ⌈mpad/bm⌉·nh, shared memory                                 | (mpad/64)·nh > 65,535                                                          |
| layernorm, softmax, the eager `ops.rs` rmsnorm, `embed_gather`, `dg_eb_sample`, `moe_topk`, `quant_f8_row`, `quant_q8_row` | one workgroup per row                                       | rows > 65,535                                                                  |
| DeltaNet norm and scan passes, `hyper_mix`, `conv1d_silu_at`, `moe_ep_band_remap`                                          | per the dispatcher                                          | not computed                                                                   |

Only the GEMM tiles are near today's shapes. `decode_gemv_bw` (a bench) skips an
integrated device: its single-submit loop reset the iGPU when pointed at it.

### B-DSV4-WIRING — what the V4 graph slice still owes (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** nothing

**Slice A (ratio 0) is DONE and generates** — see `docs/deepseek.md` § Stage 4,
"Slice A". What is left:

**Slice B — ratios 4 and 128.** Both compressed tiers are DONE on the CPU (plan
09 S5 to S7, 2026-11-16): the compressor emit (`seam/dsv4_emit/`), the CSA
tier's lightning indexer, the persistent caches and rings
(`seam::dsv4_comp_bufs`, `SeamKv::cbufs`), the `wpush` handles and the no-rewind
predicate (`Config::has_unrewindable_state`), matched to llama.cpp's logits on
the synthetic all-HCA, all-CSA and every-tier files (`docs/deepseek.md` § "The
HCA tier" and "The CSA tier", plan 09 § "S5 and S6" and § S7 for the numbers and
the breaks). What is left:

- **The shipped V4-Flash file's numbers.** It runs on the CPU since 2026-11-16
  and generated coherent text for two prompts (§ B-DSV4-REAL), but no oracle has
  checked a number it computes: llama.cpp cannot load it on this machine. Its
  geometry (43 layers: 2 ratio-0, 21 CSA, 20 HCA; head 512 with a 64-dim rope;
  indexer 64 heads × 128, `top_k` 512; window 128) is read off the first shard's
  metadata. The comparison is plan 09 S8.
- **The LID cache's width under the KV formats.** The compressed caches take the
  raw cache's format (`check_attention` demands one dtype across segments).
  `kv_row_align_ok` holds every compressed row to the 32-element blocks, and
  TurboQuant's 128-element groups are now held to every compressed row too
  (`kv_turbo_align_ok`). No quantized KV format has been run on a V4 file (§
  below on the rotation).
- **GPU backends.** A compressed layer on Vulkan or Metal is refused by name
  (`gpu_synthetic_deepseek4_refuses_a_compressed_layer_on_vulkan`). Nothing in
  the HCA graph has been run on a GPU: `Op::GatherRows`, `Op::CompressPool`,
  `Op::EmbedGather` over an f32 APE table, the ring persisted by `Op::Copy` into
  an f32 Input, and the two-segment attention all exist on Vulkan, but no
  GPU-vs-CPU test of the whole tier exists (plan 09 S9).
- **Batched prefill is the CPU's only.** Since 2026-11-16 the CPU prefills a V4
  prompt in chunks (`dsv4_emit::batched_prefill_ok`; plan 09 § 5 "Batched
  prefill"), bit-identical to one position per graph on every synthetic layout.
  A GPU backend still prefills one position per graph: the compressed tiers are
  refused there anyway, and a multi-row ratio-0 V4 graph (the hyper-connection
  ops, `Op::GatherI32`, the sinks attention at `rows > 1`) has never run on
  Vulkan. Lifting it there is part of plan 09 S9, with a GPU-vs-CPU test of the
  chunked graph.
- **Chunked and one-position prefill differ on int8-path expert banks.** The
  CPU's `Op::MoeFfn` sets `int8_ok = rows >= 2 && !reference`, so a chunk feeds
  Q4_K, Q5_K, Q6_K and Q8_0 expert banks int8-quantized activations
  (`expert_acts_kind`) where a one-row graph (one position per graph, and every
  decode step) feeds them f32; the difference reaches the routers, the indexer's
  selections at near-ties and the logits. Measured on the synthetic file with
  Q8_0 banks
  (`quantized_banks_chunked_prefill_is_close_and_reference_is_exact`): 1.71e-4
  at the prompt's end, 2.37e-4 at the first decoded position, 87 of 594
  selections flipped; bit-identical in reference mode. Every MoE model's CPU
  batched prefill makes this trade; it is recorded, not a defect. The shipped
  V4-Flash file's routed banks are all Q2_K (read from its tensor-info header),
  which stays on f32 activations at any row count, so it does not reach that
  file's experts; the synthetic file in the shipped dtypes is bit-identical
  chunked and one position per graph
  (`shipped_dtypes_chunked_prefill_equals_one_position_per_graph`). Not checked
  on the real file itself: a long prompt there at `INFR_UBATCH=1` against the
  default (§ B-DSV4-REAL: a 5-token prompt alone takes 16 s).
- **Quantized KV caches round differently from llama.cpp's.** At a quantized
  `type_k` with a head width divisible by 64 (q8_0, q4_0 on V4-Flash's 512),
  llama.cpp's `llama_kv_cache` rotates q, the raw row, the compressed row and
  the attention output by a Hadamard matrix (`attn_rot_k`); infr quantizes the
  unrotated rows. Exact at f16 (neither cache is rotated there), equal in exact
  arithmetic otherwise, but the quantization error differs. To measure: the
  `hca` oracle case at `INFR_KV_TYPE_K=q8_0` against llama.cpp at
  `--cache-type-k q8_0`, which needs a fixture head width divisible by 64 (the
  oracle fixture's is 48). Not attempted.
- **One sequence per session.** `build_dsv4_comp_plan` refuses a ubatch of
  several sequences (as the reference does for one stream) and ports none of the
  rollback (`n_rs_seq`) planes, so a V4 session cannot roll back a speculative
  draft; it re-prefills instead. Parallel serving forks one session per slot,
  which this covers. A multi-stream graph would need per-sequence ring and cache
  offsets and the per-sequence block padding.
- **The rings round-trip through the CPU interpreter's store every step.** A
  ring is an f32 Input mutated by `Op::Copy`, so the interpreter loads it whole
  and writes it back after each graph (`infr_core::exec::writes_back`): 512 KiB
  per HCA layer at V4-Flash's head width, both ways, per token. Not measured
  against the rest of a V4 decode step. A CSA layer has two rings (8 rows of
  1024 and of 256 f32 on V4-Flash, kv and score), a far smaller round trip.
- **Per-step inputs are allocated per step.** `upload_step_i32` allocates and
  uploads one small staging buffer per V4 compressor input per graph; a decode
  that kept them across steps would save the allocations. Not measured.
- **The reset does not zero the compressed caches**, where llama.cpp's
  `clear_compressed` does. Every row a graph reads was written since the last
  reset by the one contiguous sequence the session holds (an extending turn
  reads the rows earlier turns wrote; every other turn resets), a compressed row
  is read only once committed, and zeroing a CSA cache costs a context-sized
  upload per new prompt (`runner::zero_unrewindable_state` has the argument).
  Decided, not an oversight; revisit if a path ever reads a compressed row past
  a row's own `(pos+1)/ratio`, or resumes a session without that reset.

**What slice A left unverified, in its own right:**

- **`batch > 1` runs on the CPU only** (see "Batched prefill is the CPU's only"
  above). The fixture's f32 expert banks fail `moe_batched_ok`, which the V4
  gate does not consult on the CPU, whose `Op::MoeFfn` takes any dtype at any
  row count.
- **A partial layer span carries the widened stream since 2026-11-17**
  (`DecodeHandles::hc_resid`, `docs/deepseek.md` § "Layer-major prefill on the
  CPU"), so layer-major prefill serves V4 on the CPU. Not run on any GPU
  backend: V4's batched prefill is the CPU's only.
- **Metal has never been executed** (no Apple hardware). The V4 emit is
  backend-generic, so Metal will take it as soon as its own gaps close — but its
  DEVICE MoE path asserts `MoeGating::Softmax` and V4's gating is mandatory
  `SqrtSoftplus` (§ B-DSV4-HASH), so a V4 MoE layer aborts there first.
- **A real V4 GGUF HAS now been opened** (2026-08-12) —
  `ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S`, 43 layers, 1328 tensors. Every
  tensor name and every shape `dsv4_model`'s formulas derive, evaluated at the
  real file's hyperparameters, matches the file exactly: no missing tensor, no
  extra tensor, no shape mismatch. `Config::from_gguf` and `wload`'s `is_dsv4`
  arm both run clean and the model reaches the designed compressed-layer
  refusal. The formulas that were only inferred and are now MEASURED:
  `attn_output_a` = `[n_head·key_length/o_groups, o_lora_rank·o_groups]`,
  `attn_output_b` = `[o_groups·o_lora_rank, n_embd]`, `hc_*_fn` =
  `[hc_mult·n_embd, (2+hc_mult)·hc_mult]` with a `[3]` scale, the compressor's
  `coff = 2 iff ratio == 4` channel doubling, and `attn_compressor_norm` staying
  `[key_length]` in BOTH tiers while `_kv`/`_gate`/`_ape` widen with `coff`.
  What is still NOT verified against a real file: any NUMBER the graph computes
  — the refusal fires before a single forward pass, so shapes and names are all
  this proves.

### B-DSV4 — what the V4 attention primitives do NOT cover yet (2026-08-10)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the primitives, emit nothing"

Each of the three new capabilities lives in exactly ONE kernel per backend
rather than across the whole attention/norm/rope tier ladder. That was
deliberate — a tier that quietly ignored a sink or a sign would produce
plausible wrong numbers, and there is no caller yet to justify the fan-out — but
the V4 wiring slice inherits the list. Every refusal below is a loud error, not
a silent fallback.

- **`Op::Attention { sinks }` on Vulkan** runs only `attn_kv.comp`'s `-DSINKS`
  build: f16 K/V, bound descriptors, static recording, causal/SWA. Refused: a
  Q8_0 or any other non-f16 cache (the dequant→f16 prepass sits below the early
  return that routes to the sinks kernel), and `AttnMask::Canvas`.
  `decode_eligible` also returns false for any graph containing a sinks op, so a
  V4 decode loses the record-once replay tape. Nothing routes to flash,
  non-FA-coopmat, split-K or the mrows tier, so a sinks layer runs the scalar
  one-workgroup-per-(row, head) kernel at every depth — the thing `attn_partial`
  exists to avoid. A perf pass means teaching at least `attn_partial` +
  `attn_combine` the sink (it folds cleanly into the combine's final `(m, l)`,
  which is where the split-K partials already merge).
- **`Op::Attention { comp }` on Vulkan** (2026-11-16) is `attn_kv.comp`'s four
  `-DCOMP` builds (with and without sinks and the segment bias): f16 raw and
  compressed caches, head dim up to `ATTN_KV_MAX_HD`, static recording only
  (`decode_eligible` refuses it). It is the scalar one-workgroup-per-(row, head)
  kernel and attends EVERY visible compressed key, masking the unselected ones
  with the bias, so a CSA layer's cost grows with `n_visible` (ctx/4) where the
  reference's flash path compacts to the top-k (B-DSHW-FUSED-REF). The
  tensor-parallel lowering refuses it (the compressed cache has no per-rank
  split). **Metal refuses `comp`** outright: V4's head dim 512 is past its
  attention bound, so a kernel there would serve no model yet (plan 09 S10).
  Metal's indexer kernel takes `block_ratio` but has not run anywhere; the macOS
  CI job runs `crates/infr-metal/tests/parity.rs`, whose indexer case is
  ratio 1.
- **The CPU attention arm widens the compressed prefix to f32 on every call**
  (2026-11-16): `len` rows per op, the same pattern as its raw cache, so a CSA
  layer at long context converts `ctx/4` rows per decode step before attending
  any of them. Converting per key inside the dot (or an f32 shadow cache) would
  remove it; not measured yet (plan 09 § 5).
- **`Op::Attention { sinks }` on Metal** runs only `ATTN_SINKS_KERNEL`'s two
  instantiations (`attention_sinks_f32`, `attention_sinks_f16kv`). Refused: a
  decoupled or quantized K/V pair, `AttnMask::Canvas`, and the decode-replay
  tape. Same tier story as Vulkan.
- **`Op::QkNorm { weight: None }` on Vulkan** is `rmsnorm.comp`'s `-DNO_WEIGHT`
  f32 build only; an f16 `x` (llama4's post-rope L2-norm shape) errors. V4's Q
  norm reads the f32 `wq_b` output, so nothing needs the f16 twin yet, and a
  build nothing dispatches is a build nothing tests.
- **`Op::Rope { backward: true }` on Vulkan** is static f32 NORM only
  (`rope_back`, `rope_ff_back`). NEOX+backward, f16-out and the record-once
  `_dyn` path all error. V4's de-rope is NORM on an f32 scratch. Metal's rope is
  one runtime-parameterised kernel, so it carries `backward` on every path
  already.
- **A V4 graph cannot take the record-once decode replay tape at all** — four of
  its ops (`Attention{sinks}`, the three `HyperConnect*`, `Rope{backward}`,
  `QkNorm{weight:None}`) have no `_dyn` twin, so `decode_eligible` is false and
  the seam's mirror gate excludes `c.deepseek4` explicitly. Every V4 decode
  token therefore rebuilds + recompiles its graph. That is a real per-token host
  cost (the thing the tape exists to remove) and the first perf item for this
  arch.
- **`Op::Linear` with `w_off` on an F16 weight is still refused on Vulkan.** F32
  now rides a shifted `bufferDeviceAddress` base (the grouped output
  projection's caller); F16 would need the same at `matmul_proj` / `linear` /
  `linear_f16_noext`, plus a `w_off % 2 == 0` obligation on the two that read
  the weight as packed u32 words. Nothing produces an f16 `w_off` today.
- **gemma4's V-norm and llama4's L2-norm still pass a ones-vector weight** to
  `Op::QkNorm`. They could pass `None` and drop a per-graph `head_dim`-float
  allocation each; the numbers are bit-identical (`x * s * 1.0` is `x * s` in
  IEEE, which `qknorm_weightless_matches_a_ones_weight` asserts at
  `max_err == 0`). A cleanup, not a defect. Blocked for llama4 by the missing
  f16-x weightless kernel above (its L2 norm reads f16); for gemma4, no gemma-4
  model is cached here to confirm its goldens after the change.

### B-DSV4-HC — what the Sinkhorn hyper-connection ops do NOT cover yet (2026-08-10)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the ops, emit nothing"

`Op::HyperConnectMix` / `HyperConnectPre` / `HyperConnectPost` are implemented
and parity-tested on CPU + Vulkan (and typechecked on Metal). What is left:

- **The weightless RMSNorm over the flattened `hc*n_embd` row went the
  ones-vector way**, not the `Op::RmsNorm { weight: Option<_> }` way: one
  `hc_mult*n_embd`-wide vector of 1.0 is uploaded per V4 session, matching the
  three ones-vectors gemma4 / dual-MoE / llama4 already upload. Extending
  `Op::RmsNorm` the way `Op::QkNorm` was extended would drop that allocation for
  all four callers and is the tidier end state; it was out of scope here because
  it is a change to every backend.
- **Performance was not considered at all.** Every kernel is the naive shape:
  `hyper_mix` runs ONE THREAD per token with the `hc × hc` matrix in a private
  array (dynamic indexing into a private array is the classic scratch-memory
  spill), and `hyper_pre` / `hyper_post` are one thread per output element with
  a serial `hc`-term loop and no vectorisation. At `hc = 4` the mix op is
  `rows × 24` floats of work, so it is unlikely to matter; `hyper_post` writes
  `rows × hc × n_embd` and is the one to measure first. Nothing here is
  measured.
- **`hc_mult` is capped at `HYPER_CONNECT_MAX_MULT`** by a host check in each
  backend, and the kernels size a private array by their own copy of it.
  `adapter::tests::hyper_mix_bound_matches_host` fails if `hyper_mix.comp`'s
  `HC_MAX` drifts from the Rust constant; the MSL copy in
  `elementwise_norms.metal` has no such test (Metal is not built on the Linux
  box, so the test would have to live in `infr-metal` and run on the macOS CI
  job).
- **`n_iter` is not exercised above 40, and `eps` only at 1e-6 / 1e-2.** The
  real V4 values come from `{arch}.hyper_connection.sinkhorn_iterations` and
  `.epsilon`, neither of which has been recorded from a real GGUF (see § "Open
  questions" 1 in `docs/deepseek.md`). Blocked on the real model
  (`ggml-org/DeepSeek-V4-Flash-0731-GGUF`), which is not cached here.
- **The four eps sites are not all pinned at production eps.** At `eps = 1e-6`
  the over-dst site moves the answer by ~3e-7, below the 1e-5 tolerance the
  backend comparisons run at; only the synthetic `eps = 1e-2` case pins it for
  an f32 kernel. Same for the asymmetric iteration COUNT (~1e-11 at 1e-6). Both
  are pinned in exact arithmetic by `hyper_connect_details_are_load_bearing`. If
  a real V4 GGUF turns out to use a small eps, a backend that dropped the
  over-dst eps would pass every test here. Same blocker: the real file's eps.

### B-DSV4-CPU-PERF — what the V4 compressed layers still cost on the CPU (2026-11-16)

**Tag:** deepseek · performance · **Blocked on:** nothing (plan 09 § 5)

The S7 review's two findings are fixed: `Op::Attention` attends only the
compressed keys whose top-k bias is finite and converts only the cache rows some
query keeps (`infr-cpu`'s `attn_kv::comp_rows`), and `Op::LightningIndexer`
scores one row's keys across the pool and keeps its top-k by a partial selection
(`infr-cpu`'s `indexer` module). Output is bit-identical (`docs/deepseek.md` §
"The CSA tier's CPU cost"). What remains, measured with
`crates/infr-llama/tests/dsv4_cpu_bench.rs` (one decode row at V4-Flash's
geometry over random f16 caches, 32 threads, a quiet Ryzen 9 9950X3D):

- **The attention re-reads the kept rows once per head.** The layer costs at 64k
  context, and the split between the indexer and the attention, are in
  `perf/cpu.md`. The attention is flat in the context (it reads at most `top_k`
  compressed rows); part of it is the raw window and the op's fixed costs. The
  rest is 64 heads each streaming the same 512 converted rows (1 MiB of f32)
  twice, for the dot and the weighted sum: one task is one head
  (`Op::Attention`'s dispatch), so V4's single KV head is read 64 times from
  L2/L3. Grouping the heads that share a KV head into one task, each kept row
  loaded once and dotted with every head's query, would cut that traffic by the
  group size. It changes the attention dispatch every model uses, so it needs
  its own measurement across models; the per-head arithmetic would not change,
  so `attention_blocks_match_one_pair_per_task_bitwise` and the two-segment
  concatenation test keep their bit-for-bit checks.
- **The bench pays a pool wake per op.** It executes each op as its own graph,
  so the pool's workers have parked between ops; in a decode they would still be
  spinning. The fixed 0.2 ms above is an upper bound for that reason.
- **A quantized compressed cache still converts a prefix.** At f16 (the default)
  and f32 the attention converts the kept rows only; at any other KV format it
  dequantizes the prefix up to the last kept row (`attn_kv::comp_rows`' fallback
  arm), which at 64k is most of `len`. Converting quantized rows one by one
  needs a per-row dequant for every KV format, including TurboQuant's rotated
  blocks.
- **Multi-row graphs: measured for the indexer alone, on DeepSeek V3.2's
  shape.** `Op::LightningIndexer` is also what V3.2 emits, with `rows: batch`
  and `block_ratio` 1, so its prefill and decode take the same new scoring and
  selection. A reviewer's scratch bench at 64 heads × 128, `top_k` 2048, f16
  keys, 32 threads, old against new with equal output digests: 512 rows × 4096
  keys 462-464 → 39.9 ms; 512 × 16384 2030-2037 → 149-151 ms; 32 × 16384 134-143
  → 9.5 ms; 1 × 16384 61 → 0.37 ms. Not in the tree's bench, and no V3.2 model
  was run. The score buffer is `rows × keys` f32 (32 MiB for 512 rows at 16k
  keys). This entry used to say "about 335 MiB at a 160k context": that is 512
  rows × 163 840 keys × 4 bytes, V3.2's block ratio 1 (one key per token), and
  is 335.5 MB, i.e. 320 MiB, not 335 MiB. On V4 the keys are blocks of 4, so 512
  rows at 160k take 80 MiB and a 1024-row chunk 160 MiB, plus a top-k bias of
  the same shape. V4's prefill now shrinks its chunk to keep each within 64 MiB
  (`dsv4_emit::prefill_chunk_rows`, `DSV4_PREFILL_SCORE_BYTES`: 1008 rows at
  64k, 408 at 160k, 63 at 1M) and the CPU executor recycles both buffers across
  CSA layers; V3.2's prefill has no such bound and is not run on this box. The
  attention converts the union of the rows' kept sets, at most
  `min(blocks, rows × top_k)` rows (on V4-Flash 32 MiB at 64k, 80 MiB at 160k),
  not bounded further. None of it was timed on a V4 chunk at V4-Flash's
  geometry; `dsv4_cpu_op_bench` times one decode row.
- **Batched prefill: measured on the synthetic file and on one expert layer, not
  on the real file.** The figures are in `perf/cpu.md`. The one-row baseline
  repeats one row, so its experts stay warm in L3: conservative. The real file
  streams its banks from disk, where a chunk reads each routed expert once for
  all its rows. On the real file (§ B-DSV4-REAL) the figures are in
  `perf/cpu.md` too; whether the default chunk height is right for a long prompt
  there was not measured.
- **The rings' round trip** (§ B-DSV4-WIRING) is per token but not O(context):
  it was not measured here.

- **The bench's absolute figures are best-case.** It repeats one op over one
  layer's caches (16 MiB compressed, 4 MiB indexer), which stay in the 9950X3D's
  L3 between runs; a real decode walks every compressed layer's caches. That
  flatters the old code more than the new, which reads only kept rows, so the
  ratio is not inflated. `dot_mn` keeps 16 eight-wide accumulators live, which
  likely spills on AVX2-only x86 and on NEON: speed only, not measured on
  either.

### B-DSV4-POOL — what `Op::CompressPool` does NOT cover yet (2026-08-13)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the primitive, emit nothing"

`Op::CompressPool` is implemented and parity-tested on CPU + Vulkan (and
typechecked on Metal): the four ggml nodes both V4 compressor variants share,
fused, with the permutes folded into the indexing. What is left:

- **Nothing emits it.** `crates/infr-llama/src` was deliberately untouched. The
  op is only half of what slice B needs: the GATHER that produces its
  `[blocks, window, n_embd]` operands — the `[persistent | scratch | sentinel]`
  layout and the two-contiguous-halves read order for the overlapping
  compressors — is the other half and does not exist (see § B-DSV4-WIRING).
- **An all-`-inf` window returns `0.0`, deviating from ggml's `NaN`.** The
  reasoning is on `Op::CompressPool`'s doc and in `docs/deepseek.md` § "The
  compressed-KV state machine"; the ggml behaviour was read off
  `ggml_vec_soft_max_f32` in `ggml-cpu/vec.cpp`, not assumed. What is NOT
  established is whether a real V4 forward pass ever PRODUCES such a window —
  `dsv4_build_comp_plan` should only ever pool blocks with at least one real
  row, so the case may be unreachable in practice. If it turns out to be
  reachable, the choice of `0.0` becomes a numerical difference from llama.cpp
  worth re-arguing rather than a defensive default.
- **Scores are assumed finite-or-`-inf`.** A `+inf` or `NaN` score is out of
  contract and unchecked on every backend; it would produce `NaN` silently. The
  gather that will feed this op is what should make that impossible, and it does
  not exist yet.
- **Perf is unmeasured, and the kernel is the obvious shape, not a tuned one.**
  Vulkan and Metal run one thread per output element, each walking its own
  window with stride `n_embd`, and read `scores` twice (max pass, then exp
  pass). At HCA's `window = 128` that is 128 strided loads per lane; a
  workgroup-cooperative form (one group per block, lanes splitting the window, a
  subgroup max/sum reduction) is the natural next step but has nothing to
  justify it until there is a caller to profile. The CPU arm keeps two
  `n_embd`-wide scratch vectors per block, allocated inside the chunk closure —
  fine for a test, worth hoisting if it ever runs hot.

### B-DSV4-HASH — what hash-routed MoE / the SwiGLU clamp do NOT cover yet (2026-08-13)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing

Hash routing now EMITS and generates on CPU + Vulkan: `Op::GatherI32`
(`gather_i32.comp`, and the CPU interpreter arm) reads the token's row of
`blk.N.ffn_gate_tid2eid` into the `[batch, n_expert_used]` selection
`Op::MoeFfn::expert_ids` consumes, and `generate_dense_backend` no longer
refuses a hash-routed layer. See `docs/deepseek.md` § Stage 4, "Slice A2". What
is left:

- **`Op::GatherI32` is REFUSED on Metal**, by name, in `run_op`. Implementing it
  alone would move the failure one op later without making anything work: the
  Metal DEVICE `Op::MoeFfn` path asserts `MoeGating::Softmax` and V4's gating is
  mandatory `SqrtSoftplus`, so a V4 MoE layer cannot run there either way (the
  same blocker this entry has recorded since 2026-08-10). Whoever lifts the
  sqrt-softplus assert owns the gather too — it is one small MSL kernel, or a
  host arm beside `Op::MoeFfn`'s existing host fallback, which already
  implements `expert_ids`.
- **The gather has NO `_dyn` twin and was not considered for the replay tape.**
  It falls through `decode_eligible`'s `_ => {}`, i.e. it is treated as
  replay-safe (it is: pos-independent, and its `ids` input is the same buffer
  `Op::EmbedGather` reads under the chained decode). Nothing exercises that,
  because V4 is excluded from the tape outright for four other reasons (§
  B-DSV4). Re-examine when V4 gets its tape.
- **The gather runs once per hash layer per step, un-fused and unmeasured.** All
  `hash_layer_count` layers gather the SAME token's ids at the same `n_used`
  width, so the whole selection could be one dispatch over a stacked table (or
  cached across layers) instead of one dispatch each. At `hash_layer_count = 3`
  on the shipped file that is 3 dispatches of 6 threads — expected to be noise
  next to the MoE itself, but nothing was profiled.
- **The table is read as ONE bound storage buffer**, not through the
  resident-BDA arena. Fine at `n_expert_used * n_vocab` dwords (3.1 MB on the
  shipped file, 8 MB at a 256k vocab and `n_used = 8`), and `Recorder::vkb`
  asserts the range against the device's real `maxStorageBufferRange` — but a
  future table that tripped that assert would need a `-DSTREAMED` twin, which
  does not exist.
- **The host-gather alternative was reconsidered and declined again.** The token
  ids ARE host-known on every V4 path today (V4 takes neither the record-once
  tape nor the chained decode, so every step goes through the per-token loop
  where the host has just fed `cur[pos]`), so a host gather would have worked
  with no new kernel. Declined because it needs one extra graph Input and one
  extra per-step upload PER HASH LAYER, a host dequant of every table, and
  because it would have to be undone the moment V4 gets a GPU-resident decode —
  where the sampled id never reaches the host. The device gather costs one small
  shader and reuses the ids Input that already exists.
- **`batch > 1` runs on the CPU only.** The CPU's batched V4 prefill gathers
  each row's experts by its own token id, from the chunk's ids (`PfChunk::ids`
  when the embedding is gathered on the host, the chunk's input when it is
  gathered in the graph); `seam/dsv4_emit/tests/prefill.rs` holds both to one
  position per graph. On Vulkan V4 still prefills one position per graph (§
  B-DSV4-WIRING), so `gather_i32.comp` has run at `rows > 1` only in the
  op-level parity test.

- **The Vulkan PAGED MoE path refuses both features.** `execute_paged_moe`
  returns an error for `expert_ids` and for a clamp with
  Sigmoid/`weight_before`. The pager exists for an expert bank too large for
  VRAM (Llama-4-Scout); a V4 hash layer is not that model, and a second untested
  hash path there would have had no caller. If a V4 checkpoint ever needs the
  pager this is the gap.
- **Metal's DEVICE MoE path is only reachable for softmax gating.** Its arm
  asserts `MoeGating::Softmax`, and V4's gating is mandatory `SqrtSoftplus`, so
  a real V4 MoE layer on Metal would abort at that assert even with the gather
  in hand. Hash routing and the clamp are implemented there anyway (`moe_topk`'s
  `hash` flag, `gatedact_f32`'s `do_clamp`/`limit`) and
  `moe_ffn_hash_routing_parity` covers the softmax shape; the sqrt-softplus
  refusal is the real blocker for V4 on Metal and is untouched. Lifting it is
  what makes the refused `Op::GatherI32` above worth writing.
- **Vulkan's strided/sigmoid gated forms refuse the clamp.** `gelu_mul_off`
  (gemma4's per-layer-embd gate) and `mul_sigmoid` push the clamp words as zero
  and the adapter returns an error if a clamp reaches them. V4 is SiLU, so
  nothing needs them; a future clamped GELU-with-strides would.
- **Performance was not considered.** The clamp adds a workgroup-uniform branch
  and one `min`/`clamp` per element to `silu_mul`/`silu_mul_fused` — expected to
  be free, not measured. `moe_topk`'s hash branch replaces the whole `n_used`
  reduction with an `n_used`-element copy, so it can only be faster; also not
  measured.

### B-DSV4-REAL — the shipped V4 file runs on CPU (2026-08-13, run 2026-11-16)

**Tag:** deepseek · streaming · **Blocked on:** nothing

**It runs.** `ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S` (98.6 GB) generates
coherent text on the CPU backend of the 64 GB Windows box, through the host
weight arena:
`INFR_DRAM_CACHE=12g infr run ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S "Hi" --dev cpu --temp 0 --max-new 9 --ctx 1024 --no-think`
printed `Hi! How can I help you today?`, and the default budget (no
`INFR_DRAM_CACHE`) counted from one to twenty-three in words for "Count from one
to forty in words." with `--max-new 48`. Those are the only two prompts run.

**Speed, before and after 2026-11-16's fixes** (CPU, Ryzen 9950X3D, 32 threads,
the box has a Samsung SSD 980 1TB and a KINGSTON SNVS1000G; which one holds the
HF cache was not checked). The table is in `perf/cpu.md`.

**Where a decode token's time went.** Before: every expert bank was ONE block of
704.6 MB, so a routed expert dragged in its whole bank; 4 forward passes read
336.11 GB of banks (477 reads) plus 24.83 GB of dense weights, which the
proportional budget split had left few slots, at about 0.70 GB/s — about 90 GB
per token. After (12g, tokens 2-9): 292.5 expert reads of 2.75 MB a token, 481.5
expert hits (62%), no dense reads at all (every whole weight resident, 0
evictions), 0.84 s a token waiting on residency and about 0.31 s of compute. The
disk-bound estimate — the per-token expert bytes at the drive's measured four
concurrent-read rate (a standalone positioned-read bench) — is 0.77 s, plus
compute 1.08 s against 1.15 s measured.

**Not established: any NUMBER the graph computes on this file.** The synthetic
oracle (§ B-DSV4-ORACLE) says the emit computes what llama.cpp computes on small
files at this file's hyper-connection count and YaRN keys; it says nothing about
the quantized weights, the 64-head indexer at `top_k` 512 past 2051 tokens, or
long-context top-k selection, and llama.cpp cannot load this file on this
machine (plan 09 § 4). Coherent English for two prompts is the only evidence.
Its tokenizer IS checked: `joyai-llm` now maps to the `deepseek-v3` regex list,
and `deepseek_v4_tokenizes_as_llama_cpp` holds twelve strings to
`llama-tokenize`'s ids (vocabulary only, first shard). The "Hi" prompt's ids
(`[0, 128803, 23166, 128804, 128822]`) did not change with the mapping. Vulkan
and Metal refuse the file's first compressed layer by name.

**What is left, ranked:**

- **Decode is disk-bound on expert misses at the 12g cache.** A bigger cache
  helps only as it warms. Levers not built: overlapping the next pin wave with
  compute (routing for layer l is only known after its attention, so this would
  be the down bank's reads behind the gate/up GEMMs, or a speculative prefetch
  from the previous token's routing); unbuffered reads
  (`FILE_FLAG_NO_BUFFERING`), which would also stop the double caching below.
- **Compute is about 0.31 s a token** and was not profiled per op on this file.
- **Prefill of a cold model reads every whole weight once** (7.6 GB of dense
  classes, 4.8 s of summed read time at 12g) before the experts; 16 s for five
  tokens. Not optimized.
- **A long prompt prefills layer-major since 2026-11-17** and reads each routed
  expert once (§ B-CPU-EXPERT-PAGING has the runs and what is left); a
  1443-token prompt in two default chunks prefilled in 195 to 207 s.
- **Buffered reads grow the system file cache's working set.** On the 48-token
  default run `\Memory\Cache Bytes` rose from 245 MiB to 3701 MiB, which counts
  as in use, not available; available memory bottomed at 19154 MiB against the
  21687 MiB (half of 43329 MiB) the budget rule leaves. The process itself
  stayed inside its budget (private bytes 20872 MiB for a 21.55 GB arena plus
  1.19 GB priced). The `RANDOM_ACCESS` and `SEQUENTIAL_SCAN` open flags did not
  prevent it in a standalone bench; unbuffered I/O would, and needs
  sector-aligned reads.

Measured from the file's metadata (`block_count = 43`, `hash_layer_count = 3`,
`compress_ratios` = `[0, 0, 4, 128, 4, 128, …, 4]` over the 43 layers, then
three surplus zeros): **no layer of the real model is both ratio-0 and
bias-routed.** Layers 0 and 1 are the only ratio-0 layers and both are
hash-routed; layers 2..42 are all compressed (alternating 4/128), and layer 2 is
compressed AND hash-routed. The geometry
`kv_footprint_of_deepseek4_flash_counts_its_compressed_tiers` prices: head 512
with a 64-dim rope, indexer 64 heads × 128 with `top_k` 512, window 128,
`compress_rope_freq_base` 160000, YaRN factor 16 over 65536.

### B-CPU-EXPERT-PAGING — what per-expert CPU paging left (2026-11-16)

**Tag:** streaming · cpu · **Blocked on:** nothing

`infr_cpu::paged` pages a MoE bank one block per expert and `Op::MoeFfn` pins
only its routed experts (`CpuBackend::moe_banks`). Left:

- **The expert pool needs one op's worst case to exist at all:** `n_expert`
  slots for each bank of that pool's slice size one layer has (three on
  V4-Flash's split banks: 768 slots, 2.1 GB), because a prefill chunk can route
  to every expert and the op pins all of a layer's banks together. Below that
  the banks stay mapped, as any unseatable class does. Pinning per bank, or per
  group of buckets, would lower the floor; not built, and no budget that small
  was tried on a real MoE file.
- **`infr serve --parallel N` on the CPU** holds up to N ops' pins at once; the
  floor prices one (the gap B35 records for the whole tier, now larger for
  experts). And each CPU resident sizes its arena when it opens: a second
  generation that starts while the model's own resident is out opens another
  (`SeamModel::with_cpu`), which measures available memory at that moment —
  after the first arena was taken — and takes half of what is left. Two
  concurrent generations can so hold three quarters of what was available at the
  first one's start. Behaviour read from the code, not run on a large model.
- **The repack cache is priced at its whole budget** (`cpu_repack_reserve`, 4096
  MiB by default) whenever the fused Q4_K expert path can fill it, though the
  packs a run actually keeps may be fewer; not measured on a paged Q4_K MoE
  model (qwen35moe, gemma4's MoE).
- **`cpu_committed_bytes` prices the KV cache without the sliding-window ring**
  (`cpu_kv_bytes`): in the formats the runner resolves on the CPU
  (`kv_ladder_fmts`), through `kv_bytes_estimate_fmt`, the function the GPU fit
  uses, so V4's compressed caches are priced at what the session allocates for
  them (`dsv4_comp_allocs`, each buffer `Dsv4CompBuf::bytes`), but the raw cache
  is priced at the whole context without the ring the CPU uses, which
  over-prices it (conservative). The 1 GiB activation reserve is a reserve, not
  a measurement per model.
- **A V4 prompt of several chunks now prefills layer-major and reads each routed
  expert once (2026-11-17); what that left.** `docs/deepseek.md` § "Layer-major
  prefill on the CPU" has the design, the tests and the runs. On the real file a
  1443-token prompt in two default chunks (1024 + 418) read 23 292 expert blocks
  (64.1 GB), each exactly once by the pager trace, and prefilled in 206.83 and
  195.16 s; chunk-major had spent 209.5 s on its first chunk alone when the run
  guard stopped it at 235 s. Left:
  - **Small chunks stay chunk-major, by measurement only.** In 32-row chunks a
    69-token prompt was slower layer-major (98.96 and 114.89 s against 91.59 s),
    so the default needs chunks of `seam::HOST_LAYER_MAJOR_MIN_ROWS` (256);
    nothing between 32 and 1024 rows was run, so the threshold is a choice
    between two points. The likely cause is that a small chunk's sweep (about 20
    GB) stays in the OS file cache, so chunk-major's re-reads are copies; that
    was inferred from timings, not measured per read (the re-read counters
    `HostPagerStats::rereads` now exist; no chunk-major run printed them).
    Unbuffered reads (B-DSV4-REAL) would remove the confound and the double
    caching both, and might let the order pay at any height.
  - **The chunk-major arm of the decisive comparison did not finish**: the run
    guard stopped it at 11.5 GB available (the box's buffered reads grow the
    system cache; another session held memory too). Its total is an estimate
    from the rate of its last 11 layers (about 310 s).
  - **Non-wait time of the 32-row runs** (16.0 s layer-major against 8.8 s) is
    unexplained: the synthetic bench shows no per-span cost (229.3 against 230.8
    ms for 16 graphs against 80), so it was not the span graphs.
  - **The decode warm start keeps only the last row's experts and the most
    routed of the last chunk** (`paged::done_keep`, 8 a bank): the first
    decode-loop pass hit 470 of 774 expert pins after a 1443-token prompt (729
    misses of 774 without it). The share now comes from the pool's room
    (`PagedWeights::done_keep_share`). Counting routed rows over all of a
    layer's chunks, not just its last, was not tried.
  - **Not measured, and so not on by default: chunks of 256 rows, and concurrent
    sessions.** `HOST_LAYER_MAJOR_MIN_ROWS` (256) admits first chunks no run had
    (only 32, slower, and 1024, faster, were measured); a request sharing the
    backend (`infr serve --parallel`, chunks of `device.ubatch_parallel`) keeps
    chunk-major whatever its height. To decide both: on V4-Flash at 12 GB, the
    same 1443-token prompt at `--ubatch 256` and `512`, layer-major against
    chunk-major (`INFR_LAYER_MAJOR`), with `INFR_PAGER_STATS` (prefill time,
    reads, re-reads and their time); then two concurrent
    `infr serve --parallel 2` requests, one decoding while the other prefills a
    long prompt, comparing the decoding one's ms a token and expert hits in both
    orders. On the CPU today two concurrent generations do not share an arena
    (each opens its own resident, `SeamModel::with_cpu`), so the question is
    their combined memory and disk bandwidth, not one evicting the other's
    experts; if they ever share one, the demotions must spare what the other
    session uses.
  - **The chunk-major run held about 8.5 GB more of the box's memory than the
    layer-major ones** (lowest free memory 11.5 GB against about 20 GB, run 6
    against 5 and 7), unexplained. The guess that a whole-model graph zero-fills
    every layer's intermediate buffers at once does not hold up in the code: the
    compressed tiers' scratch is declared once per tier and shared by every
    layer of it (`dsv4_emit::Dsv4Tiers`), and the other scratch once per graph,
    so a whole-model graph holds at most both tiers' scratch at the chunk height
    where a span graph holds one tier's — hundreds of MB at 1024 rows (the
    widened stream's two `[rows, hc_mult * n_embd]` f32 buffers are 128 MiB),
    not gigabytes. Chunk-major had read about 1.7 times the bytes by then (108
    GB predicted against 64), and buffered reads grow the system file cache's
    working set (§ B-DSV4-REAL), which is the more likely cause; not measured.
  - **An arena with no slots cannot stream** (`PagedWeights::streams` asks for
    slots): unreachable on the CPU, whose pools always have at least one
    (`HostPager::new` refuses none), kept as a guard.
  - **The pool still needs one layer's every expert** (768 slots, 2.1 GB on
    V4-Flash): layer-major reads each expert once only while a layer's union
    fits beside what is pinned, which the floor guarantees.
  - **Other families keep chunk-major on the CPU arena**
    (`seam::host_layer_major`): no other family was checked bit for bit
    layer-major on the CPU (gemma4's KV-sharing layers read another layer's
    cache, which needs its own argument). `paging.layer_major = true` forces it
    on any family.
- **The six-minute hang on a broken bank stride (2026-11-16) is explained as far
  as it can be: not the pool; a same-thread double lock is the one mechanism
  found, and it now fails loudly.** Breaking `CpuBackend::moe_banks` so every
  bank held whole takes the gate bank's stride fails
  `paged_experts_compute_what_whole_banks_compute_while_evicting` in about a
  second (checked with and without `RUST_BACKTRACE=1`): `SpinPool::run` already
  caught task panics and waited for its workers. Writing that same break as
  `bufs[0].len_bytes()` inside the `.map` that holds `b.read()` hangs instead,
  with no panic at all: for bank 0, `len_bytes` relocks the `Mutex` whose guard
  `read()` holds, and a `std` mutex is not reentrant. Whether the original break
  was spelled that way is unknown. The graph-level form of the same deadlock —
  one owned buffer bound to two operands an op holds locked at once — is now
  refused by `refuse_relock` in `Op::MoeFfn` (router against every bank,
  `down_scale` and `exp_probs_b`; each bank against the others) and `Op::Mla`
  (`k_cache` against `wk_b`/`wv_b`), pinned by
  `moe_ffn_refuses_one_owned_buffer_bound_to_two_banks` and
  `mla_refuses_one_owned_buffer_bound_to_the_cache_and_a_weight` (both hang to
  the 60 s `within` limit with the check disabled). `Op::LightningIndexer` holds
  its k-cache lock for the op body but locks no other owned buffer (its `q` and
  `weights` come from the interpreter's f32 values), so it needs no guard. No
  other arm of `CpuBackend::execute` holds two owned locks at once (read
  2026-11-17: `Op::Attention` takes its K, V and compressed-cache guards one
  statement at a time; `Op::Linear` and the gathers hold one). A code path
  outside a graph that relocks, like the `len_bytes` break above, is not
  guarded.
- **Locks above the CPU backend after a panicking forward: settled for
  `infr serve`.** A panicking generation becomes a failed request
  (`spawn_blocking`; non-streaming gets a 500 carrying the panic message,
  streaming an error frame from `DoneGuard`), and no backend state is reused:
  `SeamModel::with_cpu`'s `Lease` drops the resident (backend, caches, paged
  store, bound weights) when `std::thread::panicking()`, and its slot lock uses
  `into_inner` and is never held across the closure; `generate_dense_cpu_mode`
  allocates a KV cache per call; `lock_recovered` resets DiffusionGemma's
  session (`reset_kv` drops it); MTP on the CPU builds a `CpuBackend` per call;
  `ParallelGenerator` is Vulkan-only; and no production code catches a panic
  around `execute` and keeps going. So clearing poison in `lock_bytes` changes
  nothing a `serve` user sees; it matters to a library caller that catches the
  panic and reuses the backend, which must then discard its session state.
- **Not covered by a test on a real MoE file other than V4-Flash** (the
  synthetic V4 fixture and an op-level test cover the mechanism, the latter
  bitwise against whole banks while evicting for f32, Q8_0, Q4_K and Q2_K in
  both bank layouts; Qwen3-30B-A3B and ERNIE-4.5-21B-A3B on the CPU with
  `paging.dram` were not run).
- **`hunyuan-dense` and `hy_v4`** share llama.cpp's regex arm with `joyai-llm`
  and are still unmapped: no file with either pre-type to check ids against.

### B-DSV4-ORACLE — llama.cpp over the synthetic V4 file: what it covers and what it does not (2026-11-16)

**Tag:** deepseek · **Blocked on:** nothing (each gap names its own)

`crates/infr-llama/tests/synthetic_deepseek4_llama_cpp.rs` and
`docs/plan/09-deepseek-v4-compressed.md` section 4 have the design and the
numbers. Open items:

- **Two llama.cpp defects at `5676dfbe0`, not reported upstream.** A V4 file
  with no ratio-4 layer dies with an integer division by zero in
  `llama_kv_cache`'s constructor (the forced LID rotation loops `n_rot_k` to 0),
  and `build_hc_mixes` asserts `hc_mult == 4`. Neither affects the shipped file.
  Reporting them is the user's call; the oracle works around the first with a
  null ratio-4 tail layer (`OracleCase::null_tail`), which is exact only while
  `attn_output_b` multiplies a finite attention output.
- **Every case is scored in CI** since plan 09 S7 (`ratio0`, `hca`, `mixed`,
  `csa`; max |logit diff| at most 1.6e-4 at any stored length). `csa`'s first
  data (4 indexer heads) missed by 3.4e-3 at 131 tokens; the bisect found exact
  zero-score ties at the top-k boundary, broken differently by llama.cpp's
  `std::partial_sort` and infr's lower-index rule, which no weight noise can
  expose. `csa` now has 16 indexer heads and another prompt (`prompt_salt` 6).
  The robustness check still cannot see an exact tie; the 16 heads make one
  improbable (all 16 dots negative), and for the checked-in data infr's own
  scores showed none, measured once by hand with a temporary dump.
- **Skipping the Hadamard rotation of the LID keys flips 2 of 432 selections**
  on the `csa` run (positions 111 and 122, last layer, margins 1.2e-4 and 1.8e-4
  in infr's scores; a temporary rotation in infr made every selection agree).
  Neither reaches a stored logit. On V4-Flash, f16-scale near-ties will choose
  differently from llama.cpp at a comparable rate. **Decision for the user:**
  port the rotation (a 128 × 128 orthonormal multiply on each LID row and each
  indexer query head, 64 heads × 128² multiply-adds per token per CSA layer on
  V4-Flash) for selection-level agreement, or keep the unrotated keys, which are
  equally correct in exact arithmetic. Not done: S7 kept the plan's choice.
- **Selection agreement is checked in CI only on the stored runs**
  (`synthetic_dsv4_indexer_keeps_what_llama_cpp_keeps`: every row of the `csa`
  131-token and `mixed` 300-token one-token-per-step runs). The near-tie guard
  reads infr's scores, not llama.cpp's, because llama-debug prints only six
  values of a score row; where the engines keep the same blocks the two agree to
  f32 rounding, but a near-tie llama.cpp has and infr does not would pass it.
  `mixed`'s selection is `all` at every row by construction (its `top_k` is at
  least the padded width), so it checks only that infr keeps every block there.
- **Only the CPU backend is scored against llama.cpp.** Vulkan's ratio-0 emit is
  checked against infr's own CPU (`gpu_synthetic_deepseek4_ratio0_matches_cpu`,
  at `hc_mult = 2`), not against the oracle data; a `prefill_logits_vulkan` twin
  of `synthetic_dsv4_ratio0_cpu_matches_llama_cpp` behind the GPU `#[ignore]` is
  a few lines.
- **`hc_mult = 2` and `hc_mult = 1` cannot be oracle-checked**, because
  llama.cpp refuses them. The canonical fixture keeps `hc_mult = 2` for infr's
  own tests, so those paths stay checked only by infr's mechanism tests.
- **What the synthetic oracle cannot reach:** quantized weights (every tensor is
  f32 but the i32 routing table, so the BF16 routers and Q8_0/Q2_K paths of the
  real file are untouched), the `deepseek-v3` tokenizer, and decode past the
  prompt. infr's side of every comparison is now its batched CPU prefill; it
  gives the numbers the one-position runs gave, to the last digit printed, and
  is held bit-identical to them by `seam/dsv4_emit/tests/prefill.rs`.
- **The sums files are 52 to 66 KB each**, mostly the compressors' intermediate
  rows at 7 positions. Trimming to the final roped rows would halve them; kept
  whole because S6/S7 bisect on the intermediates.
- **The indexer's top-k is oracle-checked only up to 131 tokens, on one case
  (`csa`).** Longer prompts with a biting `top_k` always held a near-tie that
  ±1e-3 noise on the indexer weights flips (40 prompt sequences tried at 300
  tokens, 30 at 520; plan 09 section 4; at 4 indexer heads). Covering
  long-context selection needs a fixture whose indexer scores are decisive by
  construction (for example keys with a few strongly separated levels) rather
  than random; not attempted. The robustness check is by perturbation, not by
  reading the score gaps, which `llama-debug` prints only as the first and last
  three values of each row.

### B-GGUF-META-IGNORED — GGUF keys infr still does not apply (2026-11-12)

**Tag:** gguf

- **`general.sampling.*` beyond temp / top_k / top_p.** Those three are now
  applied (`arch::declared_sampling`), ordered arch table → sidecar
  `generation_config.json` → GGUF keys → anything the user set; llama.cpp reads
  only the GGUF. llama.cpp's `common_init_sampler_from_model` also applies
  `min_p`, `penalty_repeat`, `penalty_last_n`, `xtc_*`, `mirostat*` and
  `sequence`, and infr has no engine-wide setting for any of them, so a file
  that pairs a hot temperature with `min_p` or a repeat penalty gets the
  temperature without its counterweight. `unapplied_sampling_keys` names those
  keys in one load-time warning. llama.cpp also keeps a built-in `min_p` under a
  GGUF temperature; infr has no equivalent. Of the files to hand, only the
  DeepSeek-V4 one declares these keys (temp 1.0, top_p 1.0).
- **`{arch}.embedding_length_out`** = 16384 on V4 (= `hc_mult · n_embd`, the
  un-collapsed hyper-connection residual). In llama.cpp this feeds
  `llama_hparams::n_embd_out()`, which sizes the EMBEDDINGS output buffer only —
  never the logits path — so ignoring it costs nothing while infr has no
  embeddings endpoint. It becomes wrong the moment one exists for an arch whose
  output width differs from `embedding_length`.

<!-- ── hardware-capability audit, 2026-08-11 ─────────────────────────────────
     Three follow-up slices came out of one read-only audit of what infr detects
     about a GPU versus what llama.cpp detects. The prefixes are the slices:
       B-HWDET-*   detection and gating          (task #16)
       B-NVSHAPE-* NVIDIA kernel shapes          (task #17)
       B-DSHW-*    DeepSeek-specific fast paths  (task #18)
     HARDWARE REALITY FOR EVERY ENTRY BELOW: this box has one RX 7900 XTX
     (RDNA3, RADV) and no NVIDIA, Intel or Apple part. Each entry states its own
     evidence; anything about NVIDIA or Intel BEHAVIOUR is read off llama.cpp's
     source, never observed here. -->

### B-HWDET-VENDOR-RULES — the coopmat driver rules and the arch bucket exist now, and NONE of their non-RADV arms can be run here (2026-08-11)

**Tag:** vulkan · detection · **Blocked on:** NVIDIA / Intel / AMD-proprietary
hardware; nothing else

The capability-first design now has exactly one vendor-keyed exception, landed
as `caps::coopmat_trust` + `caps::device_architecture`
(`crates/infr-vulkan/src/caps.rs`), applied in `VulkanBackend::new` as a FILTER
over the enumerated coopmat shape list. Both rules are transcriptions of
llama.cpp's `ggml_vk_khr_cooperative_matrix_support` / `get_device_architecture`
(read at pin 030ebb5): AMD proprietary + AMDVLK are believed only on RDNA3+, and
Intel pre-Xe2 loses the 16x16x16 tier while keeping the 8x8x16 tile that already
sits behind `INFR_CM_8X8=1`.

**What is actually verified:** only the RADV/RDNA3 arm, on this box — the banner
now prints `AmdRdna3/MESA_RADV` and every coopmat tier stayed live
(`f16cm:y i8cm:y`), i.e. the filter is a no-op here. Everything else is
unit-tested over synthetic `DeviceProbe` values only (`caps::tests`), which
proves the RULE, not the PROBE that feeds it: no NVIDIA, Intel or
AMD-proprietary device has ever filled a `DeviceProbe` in this tree.

**The specific things a machine with one of those parts should check first:**

- That `probe_device_facts` actually fills `wavefronts_per_simd` /
  `warps_per_sm` / the packed-dot bits on that driver. A silently-zero field
  misfiles the device as `DeviceArch::Other`, which on an AMD proprietary driver
  means coopmat REFUSED (fail-safe) but on Intel means the 16x16x16 tier refused
  too.
- Whether the Intel `Tile8Only` verdict is the right shape for `infr` at all. It
  was chosen so the `_cm8` `native_gemm_warp` builds stay reachable on Alchemist
  (they are the only kernels at that shape, and the only reason the opt-in
  exists); the alternative — refusing Intel pre-Xe2 coopmat outright, as
  upstream does — would make those builds dead code on every Intel part.
- That an `AMD_PROPRIETARY` refusal is survivable: it drops the device to the
  non-coopmat ladder, which is a large prefill regression, not a failure. There
  is no force-on knob to override the deny-list; adding one is the obvious
  escape hatch if a real device is misjudged.

**Considered and declined:** generalizing the known-answer validation (option 3
of the retired B-HWDET-DRIVERID entry) to the f16/bf16/f8 coopmat tiers. The
int8 one was built because that kernel reads accumulator elements at an
implementation-defined mapping; every other coopmat kernel here moves data in
and out of fragments only through `coopMatLoad`/`coopMatStore` with an explicit
layout enum, so there is no per-element assumption to falsify — a known-answer
GEMM there would test the driver's arithmetic, not infr's assumption, and would
cost init latency on every run.

### B-HWDET-LIMITS — compute limits: what the workgroup-size guard does not cover (2026-08-11)

**Tag:** vulkan · detection · **Blocked on:** a perf measurement, and hardware
with limits below desktop drivers'

Read from the device and enforced now: `maxPushConstantsSize` and the compute
workgroup limits (`caps::KernelLimits`, checked per kernel by
`caps::check_kernel_workgroup` in `ops::try_make_compute_kernel` and in
`matmul_f32`, against the `LocalSize` `spirv::local_size` reads out of the
module), and `maxStorageBufferRange` (`Recorder::vkb`'s release assert). A
kernel the device cannot hold is refused by name, and the kernel cache releases
its lock before that panic, so later requests still build. `Recorder::rmsnorm`
asks the same predicate (`KernelLimits::admits`) before choosing the 1024-wide
`rmsnorm_wide`, so a smaller device decodes on the 256-thread `rmsnorm`. All of
this is tested through test-only overrides (see B144), not on a device that
actually has such limits. What is left:

- **The spec's subgroup-size rule (the VUID ending `-02756`): a pipeline built
  with a pinned `requiredSubgroupSize` may have at most
  `requiredSubgroupSize × maxComputeWorkgroupSubgroups` invocations.** Not
  checked; `maxComputeWorkgroupSubgroups`
  (`VkPhysicalDeviceSubgroupSizeControlProperties`) is not queried. Every kernel
  builds and the `infr-vulkan` suite passes on the RX 7900 XTX and the Raphael
  iGPU (run); whether either is near the limit was not checked, and a device
  with a smaller one would build an invalid pipeline. A `caps::KernelLimits`
  field plus a term in `check_workgroup_size`, testable through
  `TEST_KERNEL_LIMITS`.
- **A device under 256 invocations runs no rmsnorm at all.** The fallback is the
  256-thread build, so such a device is refused at the first norm. Vulkan only
  guarantees 128; desktop drivers report 1024 or more. A 128-thread twin would
  close it if such a device ever matters.
- **`maxComputeWorkGroupCount[0]`** is read (`KernelLimits::workgroup_count_x`)
  only by the batched-MoE expert GEMMs' refusal (B-EXPERT-GRID-Z):
  `Recorder::MAX_GROUP_COUNT_X` stays at the spec minimum for `dispatch_wide`,
  so every dispatch wider than that takes the 2-D split (`dispatch_wide`) even
  on RDNA3, whose limit is far higher. Correct everywhere; whether the split
  costs anything measurable has never been profiled, and that measurement is the
  blocker. The flat grids that do not go through `dispatch_wide` at all are B65.
- **`minStorageBufferOffsetAlignment`** is not queried: 256, the spec's maximum
  for it, is used everywhere (`BDA_WEIGHT_ALIGN`, `vkb`'s ranges). Correct on
  every device; the over-alignment's cost is unmeasured.

### B-HWDET-FEATUREBITS — the bf16/f8 feature-bit code is written and cannot be exercised on this box (2026-08-11)

**Tag:** vulkan · detection · **Blocked on:** RDNA4-class hardware

`VK_KHR_shader_bfloat16` and `VK_EXT_shader_float8` are no longer gated on the
extension string alone. `crates/infr-vulkan/src/vkext.rs` supplies the two
feature structs ash 0.38 predates (layout and `sType` transcribed from the
system `vulkan_core.h`), `caps.bf16`/`caps.f8` now mean extension AND feature
bit, the coopmat tiers additionally require `shaderBFloat16CooperativeMatrix` /
`shaderFloat8CooperativeMatrix` (the bits the `-DBF16CM` and fp8 kernels'
operand types actually need), and both extension+feature are ENABLED on the
device when their tier is live — which they never were before, so those kernels'
SPIR-V would have violated its VUID on the first RDNA4 run.

**None of that has run.** RDNA3 advertises neither extension, so the query is
skipped and the enables are absent; this box's device-create chain is byte
identical to before. What IS exercised here is the raw `sType`/`pNext` chaining
those structs depend on: `vkext::tests::raw_chaining_matches_ash` hand-rolls
`VkPhysicalDeviceShaderFloat16Int8Features` and asserts the bits match ash's
typed query (passes on the 7900 XTX). So the mechanism is tested and the two
payloads are not.

**First thing to check on an RDNA4 part:** that `create_device` still succeeds
with `INFR_BF16_COOPMAT=1` — enabling a feature the device reports false is a
device create FAILURE, and `ShaderBfloat16Features::enable` only asks for bits
the query returned, which is exactly the code path nobody has run.

### B-WAVE64-GCN-UNVERIFIED — the wave64 path has never run on GCN hardware here (2026-11-16)

**Tag:** vulkan · amd · **Blocked on:** a GCN card (Polaris, Vega), issue #94

Wave64-only devices run the wave32 kernels through `shaders/wave64.glsl` (ported
from the KessokuNet fork, commit `b108ff42f` by korewaChino, then reworked
here): every pipeline pins subgroup 64 and sets the `W64` specialization
constant. A workgroup of at most 32 invocations runs as one subgroup (id 0, lane
= `gl_LocalInvocationIndex`, plain subgroup operations over exactly its own
lanes); every larger one is 64-aligned in x, asks for full subgroups, and runs
each 64-lane subgroup as two 32-lane halves with cluster-32 operations.
Cooperative matrix is off on that path (`caps::subgroup_mode`, the `!wave64`
filter on `coopmat_f16`).

- **Verified here (2026-11-16/17):** the same path on RDNA, forced with
  `kernels.vulkan.force_wave64` (`INFR_FORCE_WAVE64=1`), under AMD's Windows
  driver on the RX 7900 XTX and the RDNA2 iGPU: the GPU gate (op parity, the
  `infr-vulkan` lib, the whole-model GPU-vs-CPU and golden tests) and
  `mmv_mw_parity`; results are in the PR that landed it. Both drivers report a
  subgroup range of [32, 64]. `ops::tests::subgroup_kernels_are_wave64_safe`
  checks every built module statically.
- **Not verified by us:** GCN itself. The fork author reports two GPU-vs-CPU
  model tests passing on an RX 580 (RADV, Mesa 26.2.5) with the fork's ORIGINAL
  commit, before our changes (include placement, the one-subgroup mode for small
  workgroups, the scan rewrite, full subgroups, coopmat off). GCN under AMD's
  Windows driver has not been run by anyone we know of.
- **Still assumed, and checked at startup:** a workgroup of at most 32
  invocations on a 64-pinned pipeline is ONE subgroup (wherever its lanes sit in
  the wave), and its inclusive scan runs in `gl_LocalInvocationIndex` order —
  the second only `deltanet_gates.comp` needs. `wave64_probe.comp` measures both
  on every device that takes the wave64 path (`caps::check_wave64_layout`), and
  a driver that breaks either is refused. The probe is one 32-wide workgroup; a
  driver that treated some other pipeline differently would not be caught.
- **No ordering assumption otherwise:** the 64-aligned workgroups use virtual
  subgroup ids and lanes only relative to each other, and full subgroups make
  the halves dense. The earlier note that the wave32 kernels all rely on
  in-order lane packing was wrong; only `deltanet_gates` mixes the subgroup lane
  with the invocation index.
- **Unreachable builds:** the `_sg16` decode builds include `wave64.glsl` but
  are never dispatched on the wave64 path: `sg_pref` stays 32 there, since 16 is
  outside the [64, 64] range the path reports.
- **Not checked:** `requiredSubgroupSizeStages` containing COMPUTE, for the 64
  pin and for the existing 32 pin alike. Both drivers here report it.
- **The Qwen3-30B-A3B "KV capacity 0" failures were not this path (settled
  2026-11-17):** on a quiet box, `gpu_seam_paged_moe_matches_resident_and_cpu`
  passed 62 of 62 runs alternating `origin/main` and the branch (15+15 native,
  15+15 forced, 8+8 back to back after the test that precedes it in the gate),
  and the test's resident leg measured the same live room after its weights on
  `origin/main`, the branch and the branch forced, to the byte in the same round
  (3.19 GiB at its 1-row chunk). A capacity of 0 needs that room under the 0.30
  GiB a one-token context and the driver reserve take, so about 2.9 GiB more
  device memory held by another process between the expert-budget snapshot and
  the post-load measurement. The earlier failures all came within a few hours of
  each other, when other GPU work on the box is the likeliest cause; nothing
  recorded what held the memory then. Such a session now refuses at load with
  the measured numbers (`reclamp_ctx_to_live_room`), so the next one explains
  itself.
- **Integer inclusive scan:** `vw_half_inclusive_add` is float-only, so an
  integer `subgroupInclusiveAdd` under the header fails to compile (glslc: the
  macro's float arm cannot be assigned to a `uint`). No kernel has one; a kernel
  that needs one needs an integer twin added first.
- **Possible later optimization:** the fork's wave64-native decode GEMV
  (`a1f58563b` and follow-ups) uses all 64 lanes instead of two halves. A
  32-wide workgroup on this path leaves half of each wave idle.

### B-HWDET-NO-ARCH-BUCKET — values can now be tuned per architecture; a per-kernel subgroup width still cannot (2026-11-17)

**Tag:** vulkan · detection · tuning · **Blocked on:** plan 10's S3/S6 for
per-kernel pins; measurements for everything else

The architecture bucket (`caps::DeviceArch`, see B-HWDET-VENDOR-RULES) now has a
second consumer: the tuning table (`crates/infr-vulkan/src/tuning/`, plan 10
S1). A row can match `vendor`, `arch`, `driver`, `integrated`, the subgroup
range, a compute-unit range or PCI ids, and set any HOST or VARIANT parameter
for that class — split counts, size bands, rows per workgroup, which build runs.
`infr tune list` names every parameter; `infr tune show` prints which value a
device runs with and why. What a bucket was meant to buy is therefore
representable for those values. Still absent:

- **A per-kernel subgroup width.** The only pin parameter is `device.sg_pref`
  (one width for the curated decode family); every other subgroup kernel pins
  32, `MLA_SG_WIDTH` (reported as `mla.sg_width`, fixed) or the driver's choice.
  A per-kernel pin needs the spec-constant mechanism (plan 10 S3) and is the
  per-architecture table upstream has (`gpu_pipeline_configs`). Still not
  justified by a measurement here.
- **Thresholds not yet migrated** (S1 kept them inline because no device rule
  chooses them today): `adapter::MMV_MIN_ELEMS`, the `2 << 20` floor in
  `mmv_mw_choice`, `recorder`'s `WIDE_GRID_MIN` (an occupancy number like the
  split-K window), the `DENSE_SMALL_TILE_*` bands, `DP4A_KQ_MIN_ROWS`, and
  `split_k_plan`'s clamp of 8. Each becomes a parameter when a measurement on
  some device wants a different value.
- **Wave64-only hardware runs through an emulation, not a per-op table**: a
  device that cannot pin 32 but can pin 64 (AMD GCN) takes the wave64 path,
  which is decided from the subgroup range (`caps::subgroup_mode`), not from the
  bucket. See B-WAVE64-GCN-UNVERIFIED for what is and is not verified.

### B-NVSHAPE-COOPMAT2 — `VK_NV_cooperative_matrix2` is gated and researched; the kernel path does not exist (2026-08-11)

**Tag:** vulkan · nvidia · **Blocked on:** NVIDIA hardware; nothing else

The adapter has no coopmat2 kernel — apart from the capability gate described
below, the only coopmat2 code anywhere in `crates/` is
`examples/coopmat2_test.rs`, a standalone probe with its own instance and
device. It is unusually well prepared: its header records the
`coopMatPerElementNV` signature (a `void` with an `out` result, not a
value-returning call), confirms via `spirv-dis` that it lowers to
`OpCooperativeMatrixPerElementOpNV` with no shared memory and no
`OpControlBarrier`, and it benches two epilogue strategies (single-tile and a
full 512×2048×2048 int8 GEMM) to answer whether per-element access removes the
int8 "rescale tax". **It has never been run** — RADV does not expose the
extension and there is no NVIDIA part here. So the question it was built to
answer is still open.

The direct motivation was the int8-coopmat fragment-layout question (formerly
B-HWDET-I8CM-FRAGLAYOUT, closed by `95fa3ce`, which verifies the empirically
derived mapping with an init-time probe rather than trusting it): coopmat2's
per-element callback addresses `(row, col)` **portably**, which would retire
that probe and the empirically derived fragment mapping entirely on hardware
that has it.

**The GATE now exists** (`caps::check_coopmat2_support` over `Coopmat2Probe`,
probed by `probe_coopmat2` in `lib.rs` and reported as `cm2:` in the device
banner). It is a transcription of llama.cpp's — all seven coopmat2 feature bits
plus `bufferDeviceAddress`, then fp16 A/B with fp16 AND fp32 accumulators at
BOTH 128- and 256-invocation workgroup sizes, then `maxDimension >= 512` — and
it fails closed on anything it cannot establish. What is still missing is the
kernel path: nothing consumes an `Ok`.

What has actually been exercised here: the refusal path on lavapipe, which
**does** advertise `VK_NV_cooperative_matrix2` on this box (device `Vulkan2`)
and is refused because `cooperativeMatrixWorkgroupScope` is clear — i.e. the
case that proves an extension-string check would have been wrong. No device here
has ever reached `Ok`, so the ACCEPT side of the gate rests on unit tests alone.
The optional bf16 half of upstream's gate was deliberately not copied: it only
feeds bf16 coopmat2 shaders, and there is no coopmat2 shader of any kind.

`examples/coopmat2_test.rs` deliberately does NOT go through this gate. It uses
only `coopMatPerElementNV`, not flexible dimensions / tensor addressing / block
loads, so the full gate would make it skip on hardware where its own experiment
would run.

### B-NVSHAPE-CORECOUNT — the shader-core count exists on every vendor; of the occupancy constants, only the prefill GEMM split-K uses it (2026-11-17)

**Tag:** vulkan · nvidia · intel · **Blocked on:** NVIDIA/Intel hardware to
validate; a RADV re-measure of the GEMM split-K window; per-site measurements
for the attention split-K constants

`caps::shader_core_count` sources the count the way llama.cpp does —
`VK_NV_shader_sm_builtins`' `shaderSMCount` on NVIDIA,
`VK_AMD_shader_core_properties2`' `activeComputeUnitCount` on AMD, and a PCI
device-id table on Intel transcribed verbatim from
`ggml_vk_intel_shader_core_count` — with the old `VK_AMD_shader_core_properties`
(v1) product kept as a fourth fallback so an AMD driver advertising only v1 does
not regress to 0. It lands in `Capabilities::compute_units` (0 = unknown) and in
the tuning table's device facts (`cu=` in `infr tune show`'s match key).

Verified on this box: both AMD devices report the same number through v2 as they
did through the v1 product (RX 7900 XTX 96, Raphael iGPU 2), so preferring v2 is
a no-op here. **The NVIDIA and Intel branches have never executed** — no such
part exists on this machine.

**Consequence nobody has watched run:** besides the split-K window (below), the
consumer is `infr_core::integrated_ubatch_rows` via
`infr_llama::seam::default_ubatch_rows`, which scales the integrated prefill
chunk from the count. An Intel iGPU in the table (0xB080, Panther Lake Xe3
LPG, 12) previously got 0 → the 128-row floor and would now get 768 rows. That
is what the scaling function means, but it is a 6x larger per-submit chunk on a
watchdog-sensitive part, unvalidated. If an Intel iGPU ever hangs in prefill,
this is the first thing to look at; `INFR_UBATCH` overrides it.

**The split-K window scales with the count on ONE driver.** The coopmat prefill
GEMM splits K when its plain tile grid is under
`max(split_k.fixed_grid, split_k.fill_per_cu · CUs)` (128, and 4 per CU) with
`split_k.scale_by_cu` on, else under the fixed 128 alone. The generic default is
off; the built-in table's `amd-proprietary-split-k` row (vendor `amd`, driver
`AMD_PROPRIETARY`) turns it on, because that is the one driver it was measured
on: an RX 7900 XTX (96 CUs) under the AMD Windows driver, where the 128-wg pp512
projections the fixed window left unsplit got faster (Qwen3-30B-A3B
`attn_output` 458 → 302 us, SmolLM3-3B `ffn_down` 1392 → 962 us). Below 32 CUs
the floor is the larger term, so the integrated GPU behaves as before.

**Unmeasured, so still on the fixed window:** RADV (the platform the README /
`docs/perf/results.md` benchmarks ran on, and where the fixed window was tuned),
AMDVLK, NVIDIA and Intel. To extend it to one of them: run
`infr bench -p 512 -n 0` on a dense model (SmolLM3-3B) and an MoE one
(Qwen3-30B-A3B) with `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`, once as is and
once with `INFR_TUNE=split_k.scale_by_cu=true`, interleaved, and compare the
`native_gemm_warp_*` rows at 128-384 workgroups; where they win, add a row for
that driver to `table.toml` with the numbers as its `source`.

The other occupancy constants are tuning parameters now but still constants, not
derived from the count:

- the flash and PV split-K policies (`attn_flash.*`, `attn_pv.*`: no split at
  1024+ workgroups, a target of 2048, at most 8). Their implied
  workgroups-per-core ratio (2048/96 ≈ 21 for attention) is a different
  per-kernel occupancy factor from the GEMM's, so each needs its own
  measurement, not the GEMM's constant; a row or `INFR_TUNE` can now try one
  without a rebuild.
- `gemm_i8cm_kq.l_fill_per_cu` (2) does scale with the count, on the one driver
  where that GEMM runs.
- the `wide_grid >= 128` wide-tile gates (`WIDE_GRID_MIN`, not migrated; see
  B-HWDET-NO-ARCH-BUCKET).
- The decode attention chunk policy (`attn_split.*`, reported `fixed`) is
  **duplicated in GLSL** (`attn_live.comp` recomputes it on the GPU), so a
  device-derived target there needs a new push constant first (plan 10 S11).

### B-NVSHAPE-MMQ-PER-ARCH — upstream tunes quantized-GEMM tile shape per microarchitecture; infr has one shape (2026-08-11)

**Tag:** nvidia · perf-design · **Blocked on:** nothing to read; everything to
validate (no NVIDIA hardware)

**This is a CUDA finding, and `infr` has no CUDA backend** — it is recorded as a
design reference for how far per-shape tuning can go, not as a portable path.

llama.cpp's CUDA MMQ kernel selects its configuration from a
per-microarchitecture table:
`ggml/src/ggml-cuda/mmq-config-{pascal,ampere,blackwell,cdna,rdna2,rdna3,rdna3-5,rdna4}.cuh`.
Each entry is keyed on `(quant type, J, fallback)` and carries `nthreads`,
`occupancy`, `I`, `J`, an SRAM layout, `K_vram`, and a `stream_k` flag — the
`ggml_cuda_mmq_config` struct in `mmq.cuh`. Read directly. Two rows for the same
quant type show the spread: Ampere runs `nthreads=256, occupancy=1, I=128` with
**`stream_k = true`**, while RDNA3 runs
`nthreads=128/256, occupancy=2, I=64/128` with `stream_k = false`, and the two
enumerate different J granularities. `rows_per_warp()` also branches — 16 on AMD
MFMA/WMMA, 32 on NVIDIA when `J >= 48 && J % 16 == 0`.

Two things worth carrying over independent of CUDA:

- **Stream-K decomposition** is on for NVIDIA and off for RDNA in this table.
  `infr` does not have stream-K at all (it has split-K, which is a different
  decomposition). Whether it would win is unmeasured and unknown.
- The **tile shape is a function of the quant type and the N dimension**, not a
  constant. `infr`'s GEMM shape gates are coarse by comparison (`out_f % 256` /
  `in_f % 32` style divisibility tests choosing WIDE vs NARROW_N).

For the NVIDIA tensor-core shapes themselves: `mma.cuh` issues
`mma.sync.aligned.m16n8k16` and `m16n8k32` for `s8×s8→s32`, falling back to 2×
and 4× `m8n8k16` on Turing (`__CUDA_ARCH__ < GGML_CUDA_CC_AMPERE`); f16 uses
`m16n8k16` with a 2×/4× `m16n8k8` Turing fallback; there is a tf32 `m16n8k8` and
a Blackwell block-scaled `m16n8k64` mxf4/nvf4 path. Note `TURING_MMA_AVAILABLE`
is `!defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 750`, so **none** of this is
reachable on AMD-via-HIP; AMD goes through `AMD_MFMA_AVAILABLE` /
`AMD_WMMA_AVAILABLE` instead. All read directly.

### B-NVSHAPE-AMD-NOT-HERE — CDNA MFMA and RDNA4 WMMA cannot be exercised on this box (2026-08-11)

**Tag:** amd · coverage-gap · **Blocked on:** hardware

Stated as a coverage gap, not a task. This machine's RX 7900 XTX is RDNA3
(gfx1100). From llama.cpp's own architecture constants, read directly in
`ggml/src/ggml-cuda/common.cuh`: RDNA3 is the **minimum for WMMA**, CDNA1 the
minimum for MFMA, RDNA2 the minimum for dp4a. So this box can exercise WMMA and
dp4a but **never** MFMA (CDNA/MI-series only) and never RDNA4's WMMA generation
(RX 9000).

Concretely, that means the following stay unvalidated here no matter how much
work is done: `infr`'s `coopmat_bf16` and `coopmat_f8` tiers, whose field docs
already say they are `None` on all pre-RDNA4 hardware and whose dispatches are
opt-in specifically because "this dev box has none" (read in `adapter.rs`'s
`bf16cm_ok` comment). Any claim that those tiers are correct is currently a
compile-time claim only.

### B-DSHW-MLA-SCALAR-TIER — DeepSeek attention has one subgroup tier now; the occupancy arm is still missing (2026-08-11, re-measured 2026-08-12)

**Tag:** deepseek · vulkan · perf · **Blocked on:** nothing

**Re-measured 2026-08-12** on the forward that adds attention to the residual
ONCE (7e778ee) — every number below is from this box today, RX 7900 XTX / RADV,
`JenniSD/DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF`, oracle = `llama-bench` on
llama.cpp's **Vulkan** backend, same GGUF, `build: c629da5 (417)`. `infr` rows
are the means of three reps with the arms ALTERNATED (`INFR_NO_MLA_SG` toggled
between reps, not run in blocks):

The table is in `perf/devices/rx7900xtx-radv.md`. The pre-7e778ee numbers this
entry used to carry are within noise of the "before" column, so the
doubled-residual fix moved throughput by nothing — it removed one `Op::Add` per
layer against a kernel that was 90%+ of the frame.

**What shipped: `mla.comp`'s `-DMLA_SG` builds** (`mla_sg`, `mla_sg_ff`,
`mla_sg_bias`, `mla_sg_ff_bias`), selected by `gemm::mla_sg_tier` and dispatched
through `kernel_sg(.., MLA_SG_WIDTH)`. Two structural changes to the key loop,
nothing else — same dispatch shape, same bindings, same push constants:

- **One pass, not two.** The scalar build walks the key range twice (once for
  the row max, once to exponentiate), computing every `sq · K[j]` dot twice. The
  tier carries a running max and running denominator and rescales `sv` by
  `exp(m_old − m_new)` on the keys that raise the max — the same online softmax
  `attn_flash_partial.comp` already uses.
- **`subgroupAdd` + a batch, not a 7-deep tree per key.** The scalar reduction
  is a 128-lane shared-memory tree costing 9 `barrier()`s per key per pass, 18
  per key in total. The tier scores `MLA_SG_KB` keys per barrier (a
  `subgroupAdd` each, then one ping-ponged cross-subgroup fixup), so it pays ONE
  barrier per 8 keys — and the batch's V contributions sum in a register,
  turning 8 read-modify-writes of `sv` into one.

`MLA_SG_KB` = 8 was picked by sweeping it, everything else held (3 reps each):

| `MLA_SG_KB` | 1     | 2     | 4     | 6     | 8      | 16     |
| ----------- | ----- | ----- | ----- | ----- | ------ | ------ |
| pp2048      | 839.8 | 904.9 | 936.1 | 947.8 | 852.7¹ | 834.9¹ |
| tg64 @ 2048 | 10.7  | 12.1  | 13.2  | —     | 11.8¹  | 11.6¹  |

¹ the 8/16 columns are the SHIPPED (re-reading) form; 1–6 were measured on the
held-K form below, so the two halves of that row are not directly comparable —
they are here for the shape, and the shipped column is the A/B table above.

**Still open, and now the whole remaining gap: occupancy at decode.**
`INFR_PROF_OPS` at `-d 2048` (8 tokens, `INFR_SEAM_NO_REPLAY=1`) puts
`mla_sg_ff` at **94.9%** of decode GPU time — 621.2 ms of 654.4 ms, 2.9 ms per
layer dispatch, down from 5.6 ms and 97.3% before. At prefill (`-p 2048`) it is
**86.8%**, 2.08 s of 2.40 s, 38.5 ms per dispatch, from 50.1 ms and 89.4%. So
the kernel is still the frame, and the shape that has NOT been touched is the
one the original entry named first: **one workgroup per (row, head)**, i.e.
`n_head` = 16 workgroups on a 96-CU part at decode, ~83% of the device idle.
`Op::Attention`'s split-K decomposition (`attn_partial` + `attn_combine`, chunk
policy in `infr_core::tier::adaptive_chunk`, partials pooled as
`split_pm`/`split_pl`/`split_pacc`) is the pattern to copy; `Op::Mla` has no arm
of it. Note prefill CANNOT be an occupancy story — 16384 workgroups there — so a
split-K arm buys the decode rows only.

**Measured and NOT shipped: holding the fetched K across the barrier.** V is the
leading `kv_lora_rank` columns of the same K row, so the V accumulation re-reads
columns the score loop already fetched. Holding them in registers
(`kk[MLA_SG_KB][MLA_SG_VSLOTS]`) was implemented and benched at `MLA_SG_KB` = 8;
the figures and the trade are in `perf/playbook.md`. It regressed against the
kernel it replaces on the short-prompt row, so the form that regresses nothing
shipped.

The mechanism is NOT understood, and the obvious hypothesis is RULED OUT:
`RADV_DEBUG=shaderstats` reports **96 VGPRs and 0 scratch for BOTH forms** (the
mla build is the largest compute shader in the dump — code size 18548 held vs
14692 re-reading), so occupancy per SIMD is identical and register pressure
cannot be the explanation. Trimming the provably-dead fifth held slot moved
pp512 by 3 t/s against the untrimmed held form, which also says registers are
not the lever. Whoever picks this up: the two forms differ only in the V loop,
so a selection on `rows`/`kv_len` (the way `flash_min_rows` and the `rows >= 64`
gates already work for `Op::Attention`) would take both wins — but find the
mechanism first.

**Not tried, and the next cheap idea:** `kread` issues one dword load per column
and throws half of it away — the f16 cache packs two adjacent columns per
`uint`. Giving each lane a PAIR of adjacent columns instead of a stride-128
single would halve the load instruction count outright. `key_len` is already
required to be even (`kread` addresses the row as u32 pairs), so the shape
allows it.

- **`Op::Mla` and `Op::LightningIndexer` each disqualify a graph from
  record-once decode replay — and that costs almost nothing.** The
  decode-eligibility loop in `adapter.rs` returns false on either, for stated
  reasons: MLA uses a non-standard kernel, and the indexer bakes its causal
  bound from the `pos` push constant at record time with no params-driven `_dyn`
  twin, so a replayed tape would select keys for the position it was recorded
  at. So every DeepSeek decode token does rebuild and re-record its graph — but
  `INFR_PROF_STAGES` prices that rebuild at **0.039 ms/tok of an 8.9 ms/tok**
  decode step, 0.44%, both from the same run. A separate `INFR_PROF_OPS` run
  puts GPU at 8.2 ms/tok, which INFERS (across runs, so the profiler's own
  overhead is in it) that record+submit is the only other ~0.7 ms and a replay
  tape's whole ceiling is under a tenth of the step. Do the kernel tiers first;
  this is not the DeepSeek decode problem.

### B-DSV2-ACTIVATION-PRECISION — int8 activations are not a DeepSeek defect, and landing f16 for `cfg.deepseek2` was declined (2026-08-11, closed 2026-08-12)

**Tag:** deepseek · reference · **Blocked on:** nothing; this is a decision
record and a ruled-out list, not a defect

This entry used to be B-DSV2-DEGENERATE — "DeepSeek-V2-Lite output decays into
repetition on Vulkan". **That symptom is fixed** and its cause was not
activation precision: `MixerW::Mla` in `seam/runner.rs` pushed its own
`Op::Add{a: hidden, b: sub, dst: hidden}` AND fell through to the shared
post-mixer residual add, so the attention output entered the residual stream
TWICE on every DeepSeek2 layer, on both backends. Removed 2026-08-12; the
generation that named this entry now reads

```
The sky appears blue because of a phenomenon called Rayleigh scattering. When
sunlight enters the Earth's atmosphere, it collides with molecules and small
particles in the air. …
```

on Vulkan (`--temp 0 --max-new 60`, `Why is the sky blue?`), with the CPU run
differing in one word ("process" for "phenomenon") — a near-tie flip, not
degeneration. `gpu_seam_matches_cpu_deepseek2` measures the whole-vocab
CPU/Vulkan cosine at **0.99861** on the 55-token sky paragraph, against the
0.9385 recorded here at 56 tokens before the fix, and that prompt + a 0.99 floor
is now what the test carries.

What is worth keeping is everything that was ruled OUT on the way, each by
measurement, plus one decision.

#### The activation-precision lead is DEAD — do not re-open it

The reading that the Vulkan `Op::Linear` int8 activation prepass (`quant_q8`,
per-32-block symmetric) was the error rested on a layer-0 isolation showing the
int8 route at 6.423e-3 relative L2 against an f64 oracle where the
f32-activation GEMV is 9.081e-8. That isolation is correct about the MATMUL and
wrong about the CONCLUSION. Two independent measurements killed it, both taken
while the doubled residual was still in the tree:

**1. Taking every activation off int8 did not fix the output, and barely moved
the agreement.** Whole-vocab CPU-vs-Vulkan logits cosine on llama.cpp's own 56
token ids for the sky-scattering paragraph, one model load per row. The rows,
the cosines and their pp512/tg64 prices are in `perf/playbook.md`.

All three still degenerated end to end. The perf column there is the honest
price of each, and the f32 row is the all-f32-activation route the reverted
`exact_linear_acts` flag measured.

Coverage was checked rather than assumed. `mmq` off removes the only int8
dense-Linear arm a Q4_K prefill can take on this box (`nc_mmq` needs
`!f16_coopmat()`, which is false on RADV); `moe_small_m = 64` routes the whole
56-row MoE onto `linear_native_id_multi`'s native-block f32 GEMVs instead of
`quant_q8_gather` + `matmul_mmq_experts`; the m=1 decode GEMV was already
`linear_native` on AMD (`mmv_mw_choice` returns `None`, `mmv_decode` defaults
off), which is why tg64 is flat across all three rows. `gemm_warp` off on top of
the f16 row changed the output BIT-IDENTICALLY (cos 0.951823 twice), i.e. no
warp-tile shape was in play to begin with.

**2. llama.cpp's Vulkan backend uses the SAME int8 activation prepass here.**
Read at pin 030ebb5. `ggml_vk_mul_mat_q_f16`
(`ggml/src/ggml-vulkan/ggml-vulkan.cpp:9172`) sets `quantize_y` from
`device->integer_dot_product && src1 is contiguous f32 && (ne11*ne10)%4==0` and
then tries the mmq pipeline FIRST, with no perf heuristic — it is demoted only
if no q8_1 pipeline exists for the dtype, and Q4_K has one. `quantize_q8_1.comp`
is a per-32-block symmetric `d = amax/127` quantizer, and `mul_mmq_funcs.glsl`'s
Q4_K arm is `dotPacked4x8EXT` integer dot. The gate is
`VK_KHR_shader_integer_dot_product` +
`integerDotProduct4x8BitPackedSignedAccelerated`, on by default (kill switch:
`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT`), which RADV satisfies. Decode is the same
prepass behind a per-vendor `k` threshold (`ggml_vk_should_use_mmvq`: AMD uses
int8 once `k >= 2048`). The one architecture that never gets int8 activations at
prefill is coopmat2 (NVIDIA `VK_NV_cooperative_matrix2`), which force-converts
src1 to f16 at `ggml-vulkan.cpp:9163` and builds no q8_1 pipelines at all.

So **infr's int8-activation default is not a divergence from upstream**: the
coherent reference implementation reduces activations exactly the same way on
exactly this hardware.

#### Also ruled OUT by measurement — do not re-walk these

- **`mla.comp` is not a defect.** Two independent checks. (1) A DeepSeek-sized
  sweep (`n_head` 16, `kv_lora_rank` 512, `qk_nope_dim` 128, `qk_rope_dim` 64,
  `v_head_dim` 128) over `kv_len` 2…2048, with and without the `-DFREQ_FACTORS`
  build, against an f64 reference: max relative error 6e-7…4e-6. (2) The REAL
  layer-0 `Op::Mla` inputs (`q`, the f16 KV rows, `wk_b`, `wv_b`,
  `freq_factors`, `rows`=59, `kv_len`=59) captured out of the CPU backend's own
  arm and replayed through `Recorder::mla`: per-row cosine 1.00000000 against
  the CPU's output, max absolute error 1.8e-7.
- **Not the YaRN trunk scale, not the rope type, not the freq_factors ramp** —
  every constant read out of llama.cpp at the pinned revision and compared to
  what infr dispatches: `kq_scale` 0.11472137 on both,
  `llama_model_rope_type(LLM_ARCH_DEEPSEEK2)` is `LLAMA_ROPE_TYPE_NORM`
  (`neox: false`), and infr's `yarn_ff` divisors reproduce `rope_yarn_ramp`
  exactly (p=0 → 1.0, p=11 → 1.081081, p≥23 → 40.0).
- **Not the in-shader Q4_K WEIGHT dequant.** `native_decode.glsl`'s `dqblk` was
  read out of the device for EVERY element of the real
  `blk.0.attn_kv_a_mqa.weight` (Q4_K, 2048→576) by dispatching
  `native_gemv.comp` with one-hot activations: 1179648 elements, **0 not
  bit-identical** to `infr_gguf::dequant::dequant_block`.
- **Not `Op::EmbedGather`'s dequant of `token_embd`** (Q4_K, 2048×102400): 64
  rows spread across the vocabulary gathered on the GPU, 131072 elements, **0
  not bit-identical**.
- **Not `Op::RmsNorm` on `attn_norm`**: real weight, real embedding rows, eps
  from the file, against an f64 reference — max relative error 2.365e-7
  (256-thread prefill build) / 1.191e-7 (`-DWIDE` decode build).

All three dequant/norm results are guarded by
`crates/infr-vulkan/tests/weight_dequant_parity.rs`, and each assertion was
shown to go red before being trusted.

#### Considered and declined

**Landing the f16 activation route for `cfg.deepseek2`.** It is nearly free (the
pp512 prices are in `perf/playbook.md`) and its matmul really is more accurate
than int8. Declined: it did not fix the reported bug (the residual did), its
CPU-agreement gain was not even monotone across prompt lengths (worse than int8
at len 16 and 32, better at 56), and upstream ships int8 on this exact path. The
lever already exists as `INFR_NO_MMQ` if a later slice wants to A/B it again —
nothing needs to be built.

#### Coverage gaps, stated plainly

- The f32-activation row above also drops coopmat from the ATTENTION kernels
  (`INFR_NO_COOPMAT` disables the device feature wholesale), so it is not a pure
  activation-precision A/B. Its pp512 matching the earlier `exact_linear_acts`
  measurement to within a point is what makes it trustworthy as one anyway.
- The Metal MLA path was not looked at at all, and the residual fix was verified
  on CPU and Vulkan only. Metal shares the same `seam/runner.rs` emit, so it
  gets the fix by construction, but nothing was RUN there.
- Whether V3/V3.2/V4 were affected is **untested**. They share the `MixerW::Mla`
  arm, so they were, but the 671B V3.2 has no llama.cpp oracle on this box (it
  cannot load there). `cpu_deepseek_v32_golden` was re-blessed afterwards (its
  comment records the 2026-08-12 re-bless and the text it now generates), but it
  locks what infr does, not what is correct — see B102.

### B-DSHW-FUSED-REF — where upstream's fused DeepSeek kernels live (2026-08-11, updated 2026-11-16)

**Tag:** deepseek · reference · **Blocked on:** nothing; this is a design
reference, not a defect

At llama.cpp `5676dfbe0` the DeepSeek ops `GGML_OP_LIGHTNING_INDEXER`,
`GGML_OP_DSV4_HC_COMB` / `_PRE` / `_POST` and `GGML_OP_TOP_K_MASK` have a case
in the CPU, CUDA and Metal backends' op switches. Vulkan has the indexer and the
three hyper-connection ops (`lightning_indexer.comp`, `dsv4_hc_comb.comp`,
`dsv4_hc_pre.comp`, `dsv4_hc_post.comp` under
`ggml/src/ggml-vulkan/vulkan-shaders/`) but no `GGML_OP_TOP_K_MASK` case; SYCL
likewise has the four but not the mask. Listed by grepping each backend's op
switch and the Vulkan shader directory, not by reading the kernels. These are
the reference kernels to read before writing or tuning infr's own (B-DSV4-HC and
the indexer's Vulkan cost in plan 09 § 5).

The reference's CSA attention is sparse where flash attention is on.
`deepseek4.cpp`'s `build_top_k_mask` still expands the selected indices into a
`-inf` mask over every compressed row, but `build_csa_attention` passes
`n_kv_max` (the raw window plus the top-k count) through `build_attn_mha` to
`ggml_flash_attn_ext_set_n_kv_max`, and the CUDA and Vulkan backends compact the
mask and attend over at most that many columns (`fattn-common.cuh`'s
`use_sparse`; `flash_attn_sparse_compact.comp`); Metal has `n_kv_max` handling
in `fa_aux.metal`. Read on 2026-11-16, kernels not run. So infr's two-segment
attention (`Op::Attention::comp`), which masks rather than gathers, does more
work than the reference from position 2051 on, when a CSA row's visible blocks
first outnumber the top-k; plan 09 § 5 lists gathering the CSA top-k as its
answer. The OpenCL and Hexagon backends also have cases for these ops and were
not looked at.

### B-DSHW-PULL — the llama.cpp reference has moved past the pin the docs name (2026-08-11, updated 2026-11-12)

**Tag:** deepseek · reference · **Blocked on:** nothing

**The checkout is no longer at the pin below.** `~/Projects/mxaddict/llama.cpp`
is now at `b10688-1-g57291f2` (`57291f2644af8c9df0dd8d44395881c5bdcf0ecd`), 331
commits past `030ebb5`. Those commits were NOT re-diffed against
`docs/deepseek.md`; re-read at `57291f2` (read, not diffed) were only
`deepseek4.cpp`'s `load_arch_tensors` shapes — which still size V4 tensors with
`n_embd_head_k()`, layer 0's and so the sliding-window head width (see B52) —
and the hyper-connection stream seed in its graph prologue (`ggml_repeat_4d` of
the token embedding across the `hc_mult` streams, which is what infr does).
Everything below is the record of the earlier pull.

`~/Projects/mxaddict/llama.cpp` was pulled from `b10218-1-gc629da5`
(`c629da565c80b0b17fac6262acdca4d772e745d8`) to `b10356-2-g030ebb5`
(`030ebb558a5820b444a8f836ed5cdd46c9b4bd7a`) — 139 commits, and all four files
`docs/deepseek.md` names as the source of its maths changed.
`docs/deepseek.md`'s pin line was updated to the new SHA in the same pass.

**Re-verified unchanged** (each by extracting the block from both revisions and
diffing a non-empty extraction, not by reading a diffstat):

- The trunk **YaRN pre-scale** in `deepseek2.cpp`'s `graph::graph` —
  `attn_factor_org`, `mscale`, `kq_scale` — byte-identical.
- The **lightning indexer** in `deepseek32.cpp` — every line of the indexer body
  is unchanged; the file's additions are all MTP.
- The **hyper-connection helpers** in `deepseek4.cpp` — `build_hc_pre`,
  `build_hc_post`, `build_hc_head` — 201 lines compared, identical.
- **`build_moe_ffn`'s router bias** in `llama-graph.cpp` — the bias is still
  added to `probs` (the gated/sigmoid output) and not to `logits`, which is the
  semantics `fa6a7a8` fixed on the Vulkan side.

**Changed, and worth knowing:**

- `build_moe_ffn` changed by **exactly one line**: the asymmetric-gate SwiGLU
  clamp arm, previously `arch == LLM_ARCH_DEEPSEEK4`, now also fires for
  `LLM_ARCH_DFLASH` when `dsv4_hc_mult > 0`. The clamp maths itself
  (`ggml_clamp(gate, -INFINITY, limit)` with a symmetric `[-limit, limit]` on
  `up`) is untouched.
- `deepseek4.cpp` now reads `swiglu_clamp_exp` / `swiglu_clamp_shexp` over
  `n_layer_all` rather than `n_layer()` — an array **length** change to cover
  MTP layers, not a change to the clamp.
- `deepseek32.cpp`'s layer-count→model-type switch moved from `case 62` to
  `case 61`, consistent with it now switching on `hparams.n_layer()` (trunk
  only) rather than the all-layers count.
- **A second copy of the YaRN pre-scale now exists** in `deepseek2.cpp`'s new
  `graph_mtp`, and it divides by `n_embd_head_k_mla` where the trunk copy
  divides by `n_embd_head_k`. Flagged because `docs/deepseek.md` treats the YaRN
  block as having one home; anyone re-deriving it from upstream will now find
  two, and should read the trunk one.
- MTP/NextN support landed for **V3.2 and V4** (`graph_mtp` in both
  `deepseek2.cpp` and `deepseek32.cpp`, plus `load_mtp`/`TENSOR_SKIP` loader
  plumbing). `infr`'s MTP work may want to track it; not assessed here.

**Not checked:** everything else in the 139 commits. The Vulkan backend moved
only three commits in that range (a submission-batching fix,
`GATED_LINEAR_ATTN`, and a `topk_moe` fusion extension), so the
capability-probing findings elsewhere in this group are current; no other
subsystem was diffed.

### W2 — GGUF tensor lookup is O(n) per call (CR-N2, perf half)

Re-read 2026-11-12 and declined as it stands: each lookup scans the tensor
names, so a load costs about n² name comparisons — around 10⁶ at n ≈ 10³,
milliseconds against seconds of load. Four more `tensors().iter().find` scans in
infr-llama mean indexing `resolve` alone would not remove the cost. Worth doing
only after measuring total name-lookup time on a model with about 2000 tensors.

### B-KV-TIERS — KV cache tiers: disk is planned, remote is not (2026-11-25)

**Owner's decision, 2026-11-25** (given in answer to issue 109, "tiered KV
cache", which asks for KV spill to system RAM and to remote stores such as
Redis, in the manner of LMCache):

- The KV cache is to have the same tiers the weights have: VRAM, system RAM and
  disk.
- **VRAM to system RAM is built** for dense models (`kv.overflow`; what it
  leaves open is B62 below).
- **The disk tier is planned and not designed.** Nothing in the tree spills or
  persists KV rows to disk. What a design has to settle: which rows leave RAM
  first (the oldest positions are read on every token by full attention, so a
  disk tier is only cheap for rows a sliding window or a compressed tier no
  longer reads, or for a parked session's whole cache), the block size and the
  read path back (the weight path's `FileBlockIo` and `HostPager` are the
  existing pieces to compare against), and how the three placements are priced
  by one rule, as `kv_spill_split` does for two.
- **A remote KV cache has no plan.** Not declined: not designed. The questions
  put to the issue's author: network latency on a path read every token, what a
  generation does when the store is slow or gone, and how stored state is keyed
  and invalidated across models, quantizations and KV formats.

The author has an experimental refactor on a fork that unifies the tiers; it was
not read. Replies on the issue state the above.

### B62 — what the overflow spill still leaves open (2026-11-25)

**Tag:** vram · kv · **Blocked on:** nothing

The spill itself ships: under `kv.overflow` an explicit window no cache format
fits beside the weights, and the auto-sized minimum when nothing fits, open and
run with the part of the cache that does not fit in system RAM. One rule says
how much of a cache goes to device memory (`seam::kv_spill_split` over
`infr_vulkan::kv_vram_bytes`, the rule the allocation applies buffer by buffer,
`kv_stays_in_vram`), one figure says what it leaves free
(`seam::kv_spill_reserve`), and the fit before the load, dense placement's spill
rung, the re-clamp and the backend (`Backend::set_kv_spill_reserve`) all read
them. GPU tests in `vram_limit_tests` (`overflow_*`,
`spilled_kv_gives_the_logits_of_a_resident_one`). Left:

- **The two sides read "explicit" from different places** (read in code, not
  run). Before the load it is which entry point was called:
  `SeamModel::vulkan_session_on` and the token-count arm of
  `SeamModel::vulkan_slot_ctx` go through `fit_explicit_ctx`. After it,
  `seam::reclamp_ctx_to_live_room` reads `ec.device.ctx.is_some()`. So
  `vulkan_session(N)` on a model whose config sets no `device.ctx` (tests can do
  this) is explicit before the load and auto-sized after it: the pre-load side
  keeps N (`Spill(N)` under `kv.overflow`, `Serve(N)` without it) and the
  re-clamp cuts it to the fit. That second case predates S3. A percentage
  context goes through `vulkan_session_frac` (or `vulkan_slot_ctx`'s percentage
  arm), which has no pre-load ladder, yet the re-clamp takes it as explicit
  because `device.ctx` is set. The product path (`chat::vulkan`'s
  `ensure_session`) sets `device.ctx` exactly when it calls the explicit entry
  point, so it is consistent there.
  `preload_and_post_load_agree_for_the_same_room` passes the same flag to both
  sides, so it cannot see this.
- **The ladder covers single-slot, auto-sized sessions only** (read in code, not
  run). `vulkan_slot_ctx` with more than one slot, or with a percentage, divides
  the fit by the slot count and floors it at `MIN_SESSION_CTX` without
  `preload_ctx`: no q8_0 rung, no refusal, and `kv.overflow` is not read before
  the load, so a slot opens at the minimum whether or not it fits. An explicit
  token count with N slots does go through the ladder (`fit_explicit_ctx` with
  `n_slots`), and under `kv.overflow` the forks spill past the one reserve the
  backend holds (`overflow_spills_a_second_slot_past_the_reserve`, RX 7900 XTX).
- **Some refusals come at the first generation, not at session open.** The
  streaming-floor refusal is before any weight is uploaded (dense placement runs
  first; `overflow_refuses_what_cannot_stream_before_the_load` checks the room
  did not move), but the session object opened, so `infr serve` reports it at
  its warmup or first request. Moving it to the open needs the streaming floor
  priced before the load: the binder's pool grouping (`vulkan_moe_binder`'s
  `pools`, `stream_floor`) factored into a function the fit before the load can
  call. The re-clamp's two spill checks (the measured room under the spill
  reserve; the spilled part past what the host may give it beside the weights'
  host tier) come after the weight upload and before any KV buffer: they catch
  what the pricing before the load cannot see, first-fit tails past
  `weight_arena_floor` and the driver's own memory, so they cannot move earlier
  without pricing those.
- **The host check before the load counts no host tier.** Placement sizes one
  only for streamed weights, after the fit; it and the re-clamp check the spill
  again with the tier counted (`host_tier_bytes`). The tier is sized with half
  of what is free left alone and does not know about the spill, so a streamed
  spill can be refused where a smaller tier would have let it run; sizing the
  tier net of the spilled part would fix that.
- **The streamed spill's window is narrow.** Qwen3-1.7B Q4_K_M, ctx 40960, RX
  7900 XTX, 2026-11-25: 1800 MiB of room left the arenas short of their floor,
  1850 and 1900 streamed with the whole cache in system RAM, 1950 kept the
  weights resident. The test derives its room from the spill rung's own pricing
  (`spill_resident_room`) and skips, saying so, where no window exists. The
  reserve's layer-major term is priced at the whole window, which a short prompt
  never uses.
- **Forks after startup are not host-checked.** `ParallelSeam::init_slots`
  checks the forks it makes at boot (`refuse_unhostable_forks`); a fork
  `SlotPool::pick` makes on demand is not, and a host allocation it cannot get
  fails the fork, which `pick` already degrades to recycling a slot. The check
  also counts the diagnostic cap (`kv.overflow_vram_mb`) from the first fork,
  where the allocation counts what the first slot placed too.
- **The fork check over-counts a touched host tier.** After the warmup
  generation part of the weights' host tier is touched and visible to the host
  probe, and `host_tier_bytes` still counts all of it (doc of
  `PlacementPins::host_tier_bytes`). Conservative; traced in code, not run.
- **Spill before stream is unmeasured** (plan 13 S3's departure). Measure decode
  speed of a resident-weights session with a spilled cache against the same
  model streaming its weights with the cache resident, at shallow and deep
  context (for example Qwen3-1.7B at 512 and 32768 tokens of depth, at a room
  where both are possible), in a quiet window; if streaming wins at depth, the
  rung should choose by the window.
- **The spill at the minimum keeps the session's own format.** An auto-sized
  window below the minimum in both formats spills f16 (`clamp_rung` tries q8_0
  only for a whole fit), so more of it goes to system RAM than a q8_0 cache
  would send. Measured 2026-11-25, Qwen3-0.6B at 1188 MiB of room on the RX 7900
  XTX: 31 MB of the f16 minimum in VRAM, 86 MB in system RAM. Worth deciding
  together with S3's "more memory can give fewer tokens" (B-PRELOAD-CLAMP).
- **Multi-device sessions and MoE.** The multi-device wrappers (`tp`, `ep`,
  `pipeline`) do not forward `set_kv_spill_reserve`, nor `device_alloc_room`, so
  under `kv.overflow` their KV still fills each device to the guard. MoE
  placement prices the whole cache in VRAM (`moe_expert_budget`) and has no
  spill rung; the runner's reserve still applies to an MoE session's cache. Not
  run on either.
- **The refusal messages still suggest `INFR_KV_OVERFLOW=1` on a unified-memory
  device**, where it changes no context decision.
- **Not measured:** decode or prefill speed with a spilled cache (no hot path
  changed: the KV read seam was always by device address; a spilled run reads
  the spilled layers over PCIe), and the integrated GPU's behaviour under a real
  (not `INFR_VRAM_LIMIT`) memory shortage.

### B63 — deep-context performance is unmeasured across the whole model matrix (2026-08-12)

**Tag:** perf · coverage-gap · **Blocked on:** nothing

Every performance number this repo records is short-context: pp512 / tg128, or
pp2048 at most (`perf-state-2026-07-20`, the cross-model sweep in
`bench-profile-commands`). **Nothing has ever been measured at agentic-workload
depth.**

User, 2026-08-12: _"benchmark deep context for some models and optimize deep
context, i.e. 35k context prefill + tg512 at depth 35k, so we can see which
parts of infr are slow at those deeper context … I want to be able to run Qwen
3.6 27b locally with larger context for agentic workflow"_, then: _"We should
probably have the same perf sweep for all our supported models."_

**The measurement**, per model: `pp35000`, `tg512 @ depth 35000`, and an
`INFR_PROF_OPS` per-op profile **at depth** — the profile is the deliverable,
not the throughput, because the question is WHICH parts degrade. Score against
llama.cpp's Vulkan backend on the same GGUF wherever it can load it. One size
per family that fits 24 GiB, and always name the quant.

**The matrix** is README's own supported-model table (that table is the
authority; do not re-derive it): `llama`, `llama4`, `qwen2`, `qwen3`,
`qwen3moe`, `gemma3`, `gemma4` (dense / E2B / MoE), `qwen35`, `qwen35moe`,
`diffusion-gemma`, `deepseek`, `deepseek2`/`deepseek32`, and the ternary
`bitnet` / Ternary-Bonsai models.

Two cells are worth more than the rest:

- **SWA models (`gemma3`, and anything with a sliding window) should be FLAT in
  depth by construction** — the window caps the key range, so cost per token
  must not grow with context. If they are not flat, that is a BUG, not a perf
  item, and it is the single most informative measurement in the sweep.
- **`qwen35` / `qwen35moe` are hybrid**: DeltaNet layers are linear in sequence
  length, the attention layers are not, so their depth curve should bend
  differently from every dense model. Nobody has measured it — and this is the
  family the user's Qwen3.6-27B target rides.

**Precedent that this will find something.** DeepSeek V2-Lite decode collapsed
111 → 6.3 t/s between short context and `-d 2048` (34× off llama.cpp), and one
kernel's inner loop was the entire cause — see `B-DSHW-MLA-SCALAR-TIER`, fixed
in fa9dd2c to 11.9 t/s. An identical collapse in any Qwen or Gemma model would
be invisible today, because no measurement in this repo would show it.

Methodology, learned the hard way this session: benches run ONE AT A TIME (a
concurrent GPU process skews everything), arms alternate across reps, and the
spread is reported rather than just the mean.

### B74 — LNK4098 on every Windows link: `esaxx-rs` forces the static CRT (2026-09-23)

**Tag:** Windows review · **Blocked on:** upstream (`tokenizers` /
`toktrie_hf_tokenizers`)

Every Windows link of `infr-cli` prints
`LINK : warning LNK4098: defaultlib 'LIBCMT' conflicts with use of other libs`.
The cause is `esaxx-rs`, whose `build.rs` compiles its C++ with
`.static_crt(true)` while everything else links the dynamic CRT. It arrives
through `tokenizers`' default `esaxx_fast` feature, which only the Unigram
_trainer_ uses — infr never trains a tokenizer. Turning it off in the workspace
manifest does not help: `toktrie_hf_tokenizers` depends on `tokenizers` 0.21
with default features, and feature unification turns `esaxx-rs/cpp` back on.
Harmless so far (no heap object crosses the CRT boundary on the inference path),
but it is a warning a `-D warnings` link policy would fail on. Options: ask
upstream for `default-features = false`, or patch the crate.

### B75 — Windows-specific leftovers from the 2026-09-23 review (2026-09-23)

**Tag:** Windows review · **Blocked on:** nothing; each is small and none is on
a hot path

- **The iGPU's first submit cap costs ~5% decode on small models.** The Ryzen
  iGPU figures are in `perf/devices/raphael-amdwin.md` (the integrated default
  is `initial_submit_dispatch_cap`, 128 dispatches per submit); prefill is
  unchanged. Left alone: the cap guards a large model's first forward against
  TDR before the adaptive splitter has measured anything, and the splitter only
  ever ratchets down. A per-model starting cap would need the same watchdog
  evidence the current one was set from (see [igpu.md](igpu.md)).
- **Declined: keeping an existing blob instead of renaming over it.** The review
  suspected that committing a download over an already-cached blob would fail on
  Windows while another infr has that blob memory-mapped. std's `fs::rename`
  succeeds there (POSIX semantics, and std opens files with
  `FILE_SHARE_DELETE`); `MoveFileExW`, which `persist::commit_file` adopted on
  2026-11-12, does not ("Access is denied", run 2026-11-13). `commit_file` now
  falls back to std's rename plus a flush of the renamed file when `MoveFileExW`
  refuses, and `a_commit_replaces_a_mapped_file` holds the case on every OS.
- **Which `link_blob` arm runs on Windows.** Observed on this dev box: the
  snapshot entry `infr pull` made on 2026-09-23 is a symlink, so the
  `symlink_file` arm ran (Developer Mode grants the privilege). The hard-link
  fallback is what a machine without that privilege takes; neither is logged.
  `windows-smoke` cannot answer it for CI: it restores `~/.cache/huggingface`
  from the Actions cache, so on a hit `link_blob` never runs there. Left
  unlogged on purpose — `infr-plat` has no logging dependency, and both arms
  yield a working entry that `link.rs`'s tests read through.
- **No read-ahead hint at model load.** `infr-gguf`'s `WillNeed` advice is
  `cfg(unix)`; the Windows equivalent is `PrefetchVirtualMemory`. Not measured
  whether load time on Windows suffers for it.
- **`K=turbo2` is far from the CPU on both GPUs.** A throwaway diagnostic
  (2026-11-13) compared `prefill_logits_vulkan` with `prefill_logits_cpu` on
  prefixes of `kv_check_prompt` (40, 70 and 80 tokens): `K=turbo2` with an f16 V
  scored a logit cosine of 0.5 to 0.74 on both GPUs, against 0.94 to 0.99 for
  `V=turbo2` with an f16 K. That is the "K needs more precision than V" rule,
  and `K=turbo2` is not a configuration any test runs; recorded so the number is
  not rediscovered as a GPU bug. (The 7900 XTX failure of the old text-asserting
  Vulkan KV test, which this bullet used to describe, went with B141's numeric
  check: `gpu_seam_kv_formats_track_cpu` passes on both GPUs.)
- **Remaining iGPU benchmark exclusions.** `decode_gemv_bw` honours `INFR_DEV`
  and skips an integrated device; measuring there still needs scaled
  cache-busting allocations, bounded repetition submissions and asserted parity.
  `bandwidth_probe` needs a separate small-workload/upload-cache design;
  `interconnect_probe` remains blocked by B69. Do not run these unchanged on a
  small Windows iGPU. The selected bounded command is in
  [windows.md](windows.md#bounded-igpu-benchmarks-2026-10-09).
- **Benchmark hardware coverage remains limited.** The bounded Windows run did
  not exercise discrete profiles, direct cooperative-matrix kernels,
  shared-memory-ineligible K-tile/DeltaNet variants, Linux GPUs or other
  vendors. One cold expert-GEMM sample exceeded the completed-batch budget and
  stopped without measured throughput; full timing coverage is not claimed.
- **Default-parallel local nextest exceeds available Windows commit capacity.**
  Validation hit allocation failures and `os error 1455` (paging file too
  small). The whole workspace passed with `--test-threads=1`; no assertions or
  system memory settings were changed. Revisit parallel resource scheduling
  separately.

### B76 — the physical-core thread default is Windows-only until Linux is measured (2026-09-23)

**Tag:** Windows optimisation · **Blocked on:** a Linux measurement

With no `-t`, infr now publishes one thread per physical core on Windows
(`infr_plat::cpu::physical_cores`, used by `default_thread_count` in
`infr-cli`), because the CPU backend's spin pool with a worker on both
hyperthreads of every core decoded Qwen3-0.6B at ~65 tok/s against ~127 on the
same Ryzen 9 9950X3D with one per core; prefill improved too, and a GPU run's
end-to-end time did not change. Linux keeps rayon's logical-count default
because nobody has measured it there — the contention mechanism is not
Windows-specific, so it probably applies, but that is a guess.

To close: run `infr bench --dev cpu -p 0 -n 64 -r 5` with `-t` at the physical
and logical counts on Linux. If physical wins, give `physical_cores` a Linux arm
(count unique `core_id`s per `physical_package_id` under
`/sys/devices/system/cpu`, restricted to the process's affinity mask) rather
than widening the Windows one. macOS would need the same measurement and
`sysctl hw.physicalcpu`.

### B77 — what the 2026-09-23 Windows session did not verify (2026-09-23)

**Tag:** Windows session residual · **Blocked on:** hardware or a way to trigger
it; nothing here is known broken

Coverage gaps, stated plainly:

- **The console close / logoff / shutdown path of the Windows Ctrl-C handler.**
  Ctrl-C was verified end to end (a real `CTRL_C_EVENT` sent to an idle
  `infr run`, a generating `infr run` and an `infr serve`: each exited 130 after
  draining). `CTRL_CLOSE_EVENT` cannot be generated programmatically, so the
  branch that parks the handler thread until `main` drains is covered only by
  the unit test's event-to-signal mapping. Closing a console window during a
  long generation, and checking the process exits 143, is the missing check.
- **The f16 rounding probe off AMD's Windows driver.**
  `VulkanBackend::arm_f16_rounding` armed on the RDNA2 iGPU and stayed off on
  the RDNA3 7900 XTX under Windows. On Linux RADV it stays off on the RDNA2 iGPU
  (no arm line in an `infr run --dev vulkan1`, run 2026-11-12), matching the
  function's doc. NVIDIA and Intel were not run, so which of those default to
  truncation is unknown — hardware this project does not have. The probe decides
  for itself, so a wrong guess costs nothing, but no patched module has ever
  been compiled by a non-AMD driver.
- **Broader Q4_K performance and portability coverage.** The packed-word
  `native_gemm_mmq_q4_k.comp` optimization has only been measured on cached
  Qwen3-0.6B Q4_K_M with the Windows AMD RDNA2 iGPU. Other small models,
  drivers/vendors and Linux GPU execution remain unverified. The entire ignored
  GPU suite was deliberately not run because its dGPU-sized probes can exceed
  the iGPU watchdog; selected parity suites do not cover every tile variant.
  Decode results were mixed, so no decode improvement is established. See
  [windows.md](windows.md#packed-q4_k-follow-up-2026-10-08) for measurements.
- **Windows memory-budget scope.** `mem::windows_job::probe` queries the
  immediate job; tighter ancestor jobs remain unaccounted for. Nested-job
  budgeting needs a separate design and regression test. Whether host budgeting
  should also clamp `ullAvailPhys` by `ullAvailPageFile` remains unverified.
  Application Verifier required elevation and did not run; native job tests
  passed under AddressSanitizer instead, which does not validate every Win32
  handle/API contract.
- **Emoji through console input.** Typed input round-tripped `café`; an emoji
  came back as `�` in the screen scrape, but conhost's screen buffer cannot draw
  astral characters either, so whether the bytes the model received were right
  was not established.

A structural problem noticed, not addressed (out of scope for the session):
`crates/infr-vulkan/build.rs` (3,708 lines, most of it one shader build list)
and `crates/infr-vulkan/src/lib.rs` are monoliths, and `lib.rs` is still
growing. The build list would split naturally by kernel family into data files
or per-family modules; `lib.rs` along its existing sections (device creation,
probes, allocation).

### B70 — no MoE model above 256 experts has ever been run (2026-09-03)

**Tag:** Vulkan MoE coverage · **Blocked on:** nothing; a gap, stated so the B67
fix is not mistaken for more than it is

B67's out-of-bounds `ssel_adj` write is fixed and the ceiling is now enforced
(`MOE_TOPK_MAX_EXPERTS` in `infr-vulkan/src/recorder.rs`, refused loudly; the
shader sizes the array from its own scan headroom, and
`moe_topk_shader_ceiling_matches_host` fails if the two ever drift). What that
does NOT establish is that a >256-expert model routes CORRECTLY: the OOB was
read off the code and never observed, and no such model has been run here or
anywhere in this tree. The two Qwen3.8 MoE models (512 experts — see
[qwen38.md](qwen38.md)) are the first that would exercise it, and neither has
been pulled.

So the guard is verified and the fix is not. The check to run when one of those
models is available is expert-routing parity against the CPU router, which is
`Vec`-based and was never affected.

### B68 — the Metal backend is gated on the host OS, not on itself (2026-09-02)

**Tag:** infr-plat residual · **Blocked on:** a decision between the two options
below

`docs/infr-plat.md` called this Problem B and deliberately scoped it out: it is
a feature-gating question, not a platform-plumbing one, and moving the gates
into a crate would relocate them rather than remove them. The platform seam has
landed without touching it, so the analysis is recorded here.

The `#[cfg(target_os = "macos")]` sites — most of the remaining ones in the tree
— do not mean "spell this differently here". They mean "the Metal backend exists
here": conditional re-exports in `infr-llama/src/chat/mod.rs`, a
`metal_chat_model` constructor, and errors like `chat/cpu.rs`'s _"the Metal
backend is only available on macOS"_. The consequence is that on a Mac the
"Metal unavailable" path cannot be compiled at all, and everywhere else the
"available" path cannot — each arm is built by exactly one runner and neither by
both.

Two facts settle the design, both verified by experiment rather than recalled:

1. **A build script cannot set a Cargo feature.** Feature resolution finishes
   before any build script runs, so `cargo:rustc-cfg=metal` injects
   `--cfg metal` and never `--cfg feature="metal"`. The two predicates are
   disconnected.
2. **Cargo CAN enable a dependency's feature per target**, via
   `[target.'cfg(..)'.dependencies] dep = { features = [..] }`. What it cannot
   do is let a crate enable its OWN feature per target — which is what consumer
   code would need to keep today's "on by default on macOS" behaviour.

So:

- **Option A — one build-script `cfg(metal)`, used uniformly.** No Cargo
  feature. Every crate gating on Metal emits `cfg(metal)` from its `build.rs`
  when `CARGO_CFG_TARGET_OS == "macos"` unless an opt-out env var is set. This
  matches in-tree precedent: `infr-core`, `infr-cpu`, `infr-gguf` and
  `infr-llama` already carry byte-identical build scripts of that shape for
  `INFR_PROFILE` → `cfg(infr_profile)`. Cost is two new `build.rs` files.
- **Option B — a real Cargo feature end-to-end.** Discoverable via `--features`,
  no build script, but consumer code still cannot key on its own feature per
  target, so only `infr-metal` itself becomes feature-gated and about 55 gates
  stay exactly as they are. It does not solve the problem.

Either way, guard the confusing failure: today selecting Metal off macOS fails
cleanly at runtime with a sentence, and if a feature can be forced on for a
non-Apple target the build instead dies inside unresolved `metal`/`objc`
imports. What this buys is that both arms become compilable on macOS; what it
does not buy is cross-building Metal from Linux, since `metal`/`objc` link the
Objective-C runtime.

### B69 — cross-process Vulkan sharing is POSIX-fd-only, with a stub on Windows (2026-09-02)

**Tag:** infr-plat residual · **Blocked on:** nothing but the work itself

`infr-vulkan`'s `p2p.rs` and `tp_sem.rs` export device memory and semaphores
between processes by duplicating POSIX file descriptors — `vkGetMemoryFdKHR`,
`libc::dup`. It looks like it has a Windows arm and does not: `p2p.rs` declares
`#[cfg(target_os = "windows")] type RawFd = std::os::raw::c_int`, which exists
only to keep `P2pExport`'s field type-checking. There is no `HANDLE` and no
`VK_KHR_external_memory_win32` anywhere in the tree, so every call site is
POSIX-only and the multi-GPU sharing path does not work on Windows.

This is why `infr-vulkan` is the one crate allow-listed to depend on `libc` in
`infr-plat`'s `platform_seam` test. Hoisting the stub into the seam would
launder it into an abstraction; implementing `external_memory_win32` is feature
work, not a move. Either do that, or delete the Windows alias in favour of a
refusal that says so.

### B78 — release channels still open (2026-10-27)

**Tag:** delivery

`ci.yml` packages `infr` for x86_64/aarch64 Linux (zigbuild, glibc 2.28), x86_64
Windows and both macOS arches in the `dist` matrix on every `main` push. On a
`v*` tag, `publish-github-release` attaches the archives, `SHA256SUMS` and a
completions plus man page tarball, and then `publish-crates`, `aur-bin`,
`brew-tap` and `scoop-bucket` publish from `pkg/*.in` (decided 2026-10-29:
crates.io, AUR, Homebrew and Scoop). Their secrets are kryptic-sh organisation
secrets visible to every repo. The shipped binaries are built with
`CARGO_PROFILE_RELEASE_STRIP=debuginfo`, so profiling a release build with line
attribution means building it locally. What is NOT done:

- **Verified on `v0.2.0` (2026-10-29), the first tag to run the publish jobs:**
  all 14 crates are on crates.io at 0.2.0, `infr-bin` 0.2.0-1 is on the AUR, and
  the tap's `Formula/infr.rb` and the bucket's `bucket/infr.json` carry 0.2.0,
  each with the checksums in the release's `SHA256SUMS`. Not checked: an actual
  `brew install`, `yay -S infr-bin`, `scoop install infr` or
  `cargo install infr-cli` on a clean machine.
- **`cargo install infr-cli` needs `glslc`**, like any source build:
  `infr-vulkan`'s build script compiles the shaders and has no prebuilt SPIR-V
  fallback.
- **The tap and bucket READMEs** (`kryptic-sh/homebrew-tap`,
  `kryptic-sh/scoop-bucket`) don't list infr; they were already behind on hrdr
  and the others.
- **`.deb` / `.rpm` and Alpine.** hrdr builds them with `cargo-deb` /
  `cargo-generate-rpm` and an `APKBUILD`; infr has no `[package.metadata.deb]`
  or `generate-rpm` section in `crates/infr-cli/Cargo.toml`, and Alpine is musl
  (see the next point).
- **No musl targets, by design:** ash loads `libvulkan` with `dlopen`, which a
  static musl binary cannot do.
- **Not verified:** that the glibc-2.28 Linux binary actually starts on an old
  distro. The smoke step runs `--version` on ubuntu-26.04 only, and aarch64
  Linux is never executed at all (it is cross-built).

### B79 — a GUI for infr: declined for now, service first (2026-10-28)

**Tag:** product · **Decision:** the user's, 2026-10-28 — focus on infr as a
service

Considered and declined, recorded so it is not re-argued from scratch. Any chat
GUI that speaks the OpenAI API (Open WebUI, Jan, Chatbox, Msty) already works
against `infr serve` through `/v1/chat/completions` and `/v1/models`, so an infr
chat app mostly duplicates them. A native desktop app (Tauri, egui) would add a
new dependency tree, per-OS installers, code signing and notarization, and its
own CI, all competing with engine and backend work.

If it is reopened, the cheap shape is a status page compiled into the binary
(`include_str!`) and served at `/` by the existing axum router in
`crates/infr-server`, like llama-server's built-in UI, reading `GET /status` and
`GET /metrics` (built 2026-10-29 for operating the service; see B80). Model
management (pull with progress, cache listing, a fit estimate per quant) would
come after that, and a native wrapper only if there were demand for a tray app.

### B80 — what `/status` and `/metrics` do not report yet (2026-10-29)

**Tag:** serve · **Blocked on:** nothing; scoped out of the first slice

The two routes (`crates/infr-server/src/status.rs`, `metrics.rs`) shipped with
these gaps:

- **Only `ParallelGenerator` reports a device.** `SeamGenerator` (CPU, Metal,
  diffusion-gemma, and anything else served through `build_chat_model`) reports
  its backend label and `null` device, context and memory, because that
  information sits behind the `ChatModel` mutex a generation holds and
  `ChatModel` has no accessor for it. Fixing it means capturing the figures at
  construction (context, device name) and adding a lock-free memory query: host
  RAM through `infr_plat::mem::available()` for CPU, the Metal working-set
  budget for Metal.
- **No latency histograms.** vLLM and TGI export time-to-first-token and
  end-to-end latency histograms; `/metrics` has only the prefill and decode
  second totals, which give mean rates but no tail. `ReqRecord` already carries
  `prefill` and `total`, so a fixed-bucket histogram is a matter of atomics per
  bucket.
- **Counters are server-wide, not per model.** `ServeStats` is shared by every
  hosted model, so under `infr multi` the token and request counters cannot be
  split by model; only the slot, context and memory gauges carry a `model`
  label.
- **Prompt tokens mean "prefilled".** `infr_prompt_tokens_total` sums
  `ChatOutcome::prompt_tokens`, which on the Vulkan seam is the uncached suffix
  (`GenStats::n_prompt`), so a request that reuses a cached prefix adds only its
  new tokens. Seen live on the iGPU: a repeat of a 10-token prompt added 1. A
  separate counter for the whole prompt would need the generator to report it.
- **A failed request's partial tokens are not counted** in the lifetime counters
  (they have no authoritative `ChatOutcome`); the periodic log line does count
  them, live.
- **Not verified:** a real Prometheus scrape. The format was checked by the
  route tests and by reading a live `/metrics` body, not by a Prometheus or
  `promtool check metrics` run (neither is installed here).

## Whole-codebase correctness review 2026-08-30

### Decision — a deadline that fires during prefill returns HTTP 500

Since the prefill fix, a `serve.request_timeout_secs` deadline that fires before
the first token makes `run_chat` fail with
`aborted: request cancelled during prompt prefill`. The non-streaming handler
answers every generator error with `500 server_error`, and the streaming one
sends an error frame. A deadline hit AFTER output started is a `200` with
`finish_reason: "length"`. Verified on CPU with Qwen3-0.6B (2026-10-27).

Options: keep the 500 (honest: nothing was produced), or map
`deadline_hit && Err` to `504 Gateway Timeout` / a `timeout` error type so
clients can retry it differently from a crash. Needs the user's call on the
status code; the change itself is a few lines in `infr-server`'s two chat
handlers.

### Cleared

- Empty-logit sampling does not expose a reachable empty-vocabulary generation
  path; its public helper's token-zero result remains internal behavior.
- DSV4 compressor zero-dimension arithmetic is currently unreachable bring-up
  code, not a production defect.
- Ordinary-attention `key_bias` is retained because incompatible flash/dynamic
  paths are rejected and biased attention is routed through consuming kernels.
- Sampled GGUF shard and tensor offsets use checked arithmetic and validate
  alignment and mapped ranges before slicing.
- Examined stop matching, SSE terminal framing, and completion accounting retain
  their stated token-boundary invariants.
- Unknown model IDs intentionally route to the documented default hosted model.

### Hardening

- `download_to_blob` trusts an existing expected-hash blob because its
  content-addressed filename exists; rehashing would detect external cache
  corruption, but no repository-controlled invariant break was found.
- DSV4 compressor-plan constructors should reject zero ratio/state dimensions if
  that bring-up path becomes reachable.
- Keep the non-empty distribution contract explicit in sampling internals rather
  than relying on current callers.

### Coverage

Reviewed the clean working tree across workspace entry points, public APIs,
unchecked arithmetic/indexing, panic and error paths, cancellation, HTTP range
handling, unsafe/FFI boundaries, and sampled CPU, Vulkan, Metal, GGUF, server,
CLI, hub, chat, profiling, and llama paths.

**Gaps:** most numerical kernels and shader math were not reviewed line by line;
platform-only Metal and Windows behavior was not executed. No formatter, linter,
build, or test command was run for this report.

## Whole-codebase review 2026-11-08

Three read-only review passes over `main` @ `f2f89cb` (correctness, performance,
docs/backlog drift). Nothing below is fixed; nothing below was measured. Each
entry says what was traced in the code versus what is inferred. Baseline at the
time: `cargo clippy --workspace --all-targets -- -D warnings` and
`cargo test --workspace` both green on Linux.

### B82 — `infr serve`: what the 2026-11-12 fixes left open

Fixed that day: `finish_reason: "length"` on a context-cut reply, whole-prompt
`usage.prompt_tokens` with `prompt_tokens_details.cached_tokens`, the poisoned
model lock after a panic, cancel on client hang-up,
`400 context_length_exceeded` (and a typed SSE error frame on a stream), 413 /
415 for body rejections, `stream_options.include_usage`, the bearer check before
the body, `-1` for `seed` / `max_tokens`, and the 401 body. Left:

- **`ctx_full` and `natural_stop` are set only on the dense seam paths.** The
  MTP, diffusion and Metal speculative paths report `false` for both, so a
  context-cut reply there still says `stop` and an end token on the last allowed
  position still says `length`. The runner setting `natural_stop` was read, not
  run: it needs a model. `ran_out_of_context` and the CLI's `finish_reason` have
  unit tests.
- **Panic recovery resets session state only.** `lock_recovered` clears the
  poison and calls `reset_kv`; state inside a backend that the panic broke (a
  poisoned lock, a half-recorded submit) is not repaired, and requests reaching
  it keep failing. `DiffusionGemmaChat::reset_kv` drops its whole session and
  has no test (it needs a real GGUF). A non-streaming 500 body still includes
  the panic message.
- `infr-cpu/src/pool.rs` still sets a process-wide panic hook in two tests.
- The hang-up tests use real sockets with 2 s bounds; a loaded Windows or macOS
  runner could fail them. A failure would be an assertion, not a hang.

### B88 — special-token text in user messages tokenizes as control tokens (2026-11-08)

**Needs:** a decision. A user message containing the text of a control token
(`<|im_start|>`, `<|eot_id|>`, …) is tokenized as that control token, because
the rendered prompt is encoded with special-token parsing on
(`SeamModel::encode`). Checked 2026-11-12: llama.cpp's server does the same —
`handle_completions_impl` tokenizes the rendered chat prompt with
`parse_special=true` (`tokenize_input_prompts` → `tokenize_mixed`) — so infr
already matches the reference, and a user can forge a turn boundary on both.

Options: (a) render with placeholders and tokenize the user segments with
specials off, which diverges from llama.cpp and breaks templates that transform
content (`.strip()`, splitting on `</think>`) by mangling the placeholders; (b)
keep parity and document it as a property of the chat endpoint.

### B90 — chat stream: what the 2026-11-12 rework changed and left (2026-11-12)

`ChatStream` streams a plain JSON answer as soon as its first object closes
(with tools on, a reply starting with `{` used to be held to the end), streams
content that precedes a late `<think>`, and settles every stretch it held at a
tool-call opener: calls fire, reasoning inside the stretch goes out as reasoning
where it sits, and the rest is content, in the order it was written. A lead-in
held at an opener before `<think>` is settled when the `<think>` arrives (its
end is known then), ahead of the reasoning; a stretch in the main content region
is settled at `finish`. Decided on the way, and worth knowing:

- **A tool-call block that does not parse is shown as content**, alone or beside
  a valid call, in both the Hermes and the pipe dialect. A block cut off by
  `max_tokens` appears in the reply. A reply with no parsed call is emitted byte
  for byte (`a_reply_with_no_parsed_call_is_byte_identical`).
- **Whitespace changes only at a removed call.** Where a removed call had
  whitespace on both sides, one gap survives: the side holding a line break (the
  longer if both do), else one space — so a call on its own line does not join
  the paragraphs or list items around it, and `A <call> B` reads `A B`. This is
  in `tools::remove_spans`, so the non-streaming parsers' `clean` text follows
  it too. In the stream, a call that opens a text span is judged against the
  content actually shown so far, and only the stretch's last text span loses a
  trailing gap, at the end of the reply.
- **Mixed dialects fire Hermes calls first, then pipe calls**, not in the order
  they appear in the text; every call in a stretch fires after the stretch's
  text.
- **The cut detection is textual** (`cut_edges` compares the span with the
  parser's output from both ends). A removed call whose neighbouring text
  happens to repeat the characters it shares with the output can be misjudged;
  only whitespace is affected. Not seen in a test.
- The "lead-in first seen during the final flush" path was made consistent with
  streaming but has no test: every `push` runs a non-final pass first, so the
  case cannot be produced today.

### B92 — `top_k == 0` and penalised requests fall off GPU sampling and chaining (2026-11-08)

**Tag:** perf · decode · **Verified:** gate read; cost from the in-code
measurement, not re-measured

The `gpu_sample` gate in `generate_dense_backend` requires
`(2..=Recorder::SAMPLE_KMAX).contains(&top_k)` and `!penalize`; `can_chain`
needs `gpu_argmax || gpu_sample`. So Llama-3's shipped defaults (temp 0.6, top_p
0.9, `top_k = 0`) and any request with repeat/presence/frequency penalties take
the per-token host path: a submit + wait, a full-vocab logits download and
`truncated_softmax` on the host (~0.5 ms at n = 128256 per the doc comment in
`sampling.rs`), no chaining. Estimated 5–10 % of tg on 8B-class, more on small
models.

A request with a `logit_bias` takes the same host path, and so does one with
`min_p > 0` when `Op::Sample` would otherwise run (the kernel has no min-p cut;
greedy keeps `Op::Argmax`, which min-p cannot change).

Options: extend `Op::Sample` to full-vocab top-p (stage 1 emits per-workgroup
max / rescaled sum-exp partials so the denominator is full-vocab; fall back to
the host for the rare token whose top-`SAMPLE_KMAX` set does not reach `top_p`);
a device penalty kernel over a history buffer is a separate, larger slice.
Smaller host-side items in the same file: `Penalties::apply` rebuilds a
`HashSet` of the whole `recent` window per token (O(window) with SipHash); the
`top_k > SAMPLE_KMAX` arm of `truncated_softmax` allocates a vocab-sized
`Vec<usize>` per token for `select_nth_unstable_by`. Measure: `infr bench` with
`--temp 0.6 --top-p 0.9 --top-k 0` vs `--top-k 40`, 0.6B and 8B.

### B93 — serve callbacks run while holding the GPU baton (2026-11-08)

**Tag:** perf · serve `--parallel N` · **Verified:** scope read; cost NOT
measured

In `generate_dense_backend`'s chained-decode loop, `_gp = req.gate_pass()` lives
to the end of the iteration, and the `on_token` calls (detokenize,
`ChatStream::push`, `StopMatcher`, SSE JSON, channel send) run inside it after
`execute_chain` has already returned. Every other slot waits on that host work.
The per-token path has the same shape. Fix: drop the pass once the GPU calls
return, before the callbacks; teardown takes its own pass. Check first that no
callback touches the queue or a command pool (the pass's invariant). Measure:
serve load test with `--parallel 4`, aggregate t/s and inter-token latency.

### B94 — chain k+1 is not submitted until the host has processed chain k (2026-11-08)

**Tag:** perf · decode · **Verified:** PLAUSIBLE design lead

`RecordedCmd::replay_n` (`crates/infr-vulkan/src/recorder.rs`) does
`queue_submit` then `queue_wait_idle`; the runner then reads the id ring, runs
the callbacks and uploads before the next submit, so the GPU idles for that
window every chain (estimated 100–300 µs; 1–3 % of tg). The sampled id and
position already live on the device, so chain k+1 does not depend on the host
reading chain k. Lead: submit k+1 behind a fence before draining k, accept an
overshoot of at most `chain_n` tokens on EOS/stop (rows past `last_written` are
already ignored), and mind the iGPU submit splitter, abort polling and the
baton. Measure with `INFR_PROF_STAGES=1` on a 0.6B tg128.

### B95 — CPU spin-pool atomics share a cache line (2026-11-08)

**Tag:** perf · CPU backend · **Verified:** layout read; effect NOT measured

`Shared` in `crates/infr-cpu/src/pool.rs` packs `seq` (spun on by idle workers),
`cursor` and `done` (hit with `fetch_add` on every task claim / check-in),
`n_tasks`, `panicked` and `shutdown` next to each other with no alignment, so
every claim invalidates every spinner's copy of the line. Fix: put `seq` and the
write-hot counters on separate `#[repr(align(128))]` wrappers — scheduling is
unchanged, outputs stay bit-identical. Estimate 1–3 % of CPU decode on a
many-core box; measure with `samply` / `perf c2c` on `infr bench --ngl 0`.

Same backend, smaller: on the m = 1 path of CPU `Op::Linear`
(`crates/infr-cpu/src/lib.rs`), `quantize_q8` of the activation row runs
serially per projection, so Q/K/V/gate/up re-quantize the same normed input.
Estimated well under 1 %.

### Review coverage gaps (2026-11-08)

What those three passes left unread has since been read or is listed under
"Review coverage as of 2026-11-12" at the end of this file. Cleared by the
correctness pass (do not re-open without new evidence): GGUF header parsing
bounds, hub path validation and resume, server bearer comparison / auth gating /
`StopMatcher` / `[DONE]` guard, sampling seed and penalty indexing, KV
prefix-reuse rules, the template fuel bound, and the `unsafe` in `infr-plat`
lock/signal, `infr-core` `hostpager.rs`, and `infr-cpu` `pool.rs`. Cleared by
the perf pass: compiled-template caching, `ChatStream` / `StopMatcher` cursors
(not quadratic), mapped host-visible `upload`/`download`, lazy `token_embd`
dequant.

### B97 — docs still to condense or restructure (2026-11-08, updated 2026-11-10)

**Tag:** docs · **Needs:** a decision on the plan layout

The 2026-11-10 cleanup retired the shipped parts of the plan docs: `audit.md`
was deleted (its deferrals are B98), and the finished plan / status sections of
`diffusion-gemma.md`, `qwen35.md`, `igpu.md`, `perf/cpu.md`,
`disk-streaming-plan.md` §5 and `plan.md`'s milestone table were cut, their open
items moved to B35/B36 and B99–B101. Still open:

- **`docs/mtp.md`** — MTP is parked and the Phase 1–3 build plan is history, but
  code comments in `crates/infr-llama/src/mtp/` cite "mtp.md Phase 1/2/3" by
  name. Condensing it means rewording those comments in the same change.
- **Plan layout.** The global working rules put plans in `docs/plan/` with a
  `00-index.md` and one `NN-name.md` per phase; this repo has `docs/plan.md`
  plus free-standing plan docs (`deepseek.md`, `qwen38.md`, `train.md`,
  `synthetic-models.md`, `disk-streaming-plan.md`). Options: migrate to
  `docs/plan/` (one index line per campaign, campaign docs moved under it), or
  keep the current layout and say so in `docs/README.md`. Needs the user's call
  — it moves files that code comments and every other doc link to.
- **`docs/plan.md`'s "As built (2026-08-05)" table** is dated and was only
  patched for the DeepSeek line; re-date it when it is next reviewed whole.
- **Code comments not swept:** any comment citing an env var or doc section that
  has moved. (The `arch.rs` DeepSeek comments and `deny.toml`'s wildcard comment
  were corrected on 2026-11-12.)

### B98 — the codebase audit's four deferred findings (2026-07-21, moved 2026-11-10)

**Tag:** audit · **Blocked on:** each is a deliberate deferral, not a blocker

The 2026-07-21 module-by-module audit (`docs/audit.md`, deleted 2026-11-10 —
`git log -- docs/audit.md` has it) closed 153 of 157 findings. These four were
deferred, each because the fix risks the byte-identity goldens or is a mass
migration out of proportion to the defect:

- **`make_compute_kernel` panics on recoverable driver / OOM errors**
  (`crates/infr-vulkan/src/ops.rs`). `kernel` / `kernel_sg` return a bare
  `ComputeKernel`, so a late `OUT_OF_DEVICE_MEMORY` during a kernel compile
  aborts the process. Threading `Result` reaches every recorder dispatch helper
  that returns `()` (ops / gemm / recorder); the panic message names the kernel
  and points here. A full `Result`-ification of the recorder dispatch surface is
  its own effort.
- **`attn_combine.comp` and the flash kernels (perf / DRY).** `attn_combine`
  recomputes `mm` / `l` over all `nch` in every lane; the causal-mask +
  online-softmax block is copy-pasted across the flash kernels (the
  shared-memory O rescale pass after it is one include,
  `attn_flash_rescale.glsl`); ring `RROW` / `rcap` and the Q8 / f16 vec4 readers
  are duplicated. Deferred because `attn_combine` is dispatched without a pinned
  subgroup size (a subgroup reduce would be wrong on a 16-lane device without
  `requiredSubgroupSize = 32`), the `l` reduce is only within-tolerance rather
  than byte-identical, and an include-refactor of the flash mask / rescale would
  perturb their numerics.
- **The int8 dp4a decode helpers** (`rb` / `ru16` / `f16tof32` / `k4` and the
  per-format `dpsub` / `wdec`) are copy-pasted across the `native_mmv*` and
  `native_gemm_mmq_*` shaders, and the `KV_IQ4NL_W` table is duplicated. A
  shared include has to reconcile per-file conditional helper sets and add
  `build.rs` include wiring; textual drift risks the compiled SPV on the
  byte-identity GEMM / MoE goldens.
- **`qk_norm_rope` vs `_interleaved`, `sample_topk` vs `moe_sample`** look
  duplicated but differ in push-constant and binding layouts (`kcap` + the SWA
  ring modulo; two-stage `PASS1` / `PASS2` / `CHAIN` with a buffer-sourced `u`
  vs single-stage with `u` in the push constant). Folding them means reconciling
  those structs and the `build.rs` compile list, for a DRY gain.

Re-read 2026-11-12: all four are still true and none is a clear pure win; each
needs GPU byte-identity runs. The audit's `partial_cmp(..).unwrap()` theme is
closed — the last production sites (CPU MoE routing, `truncated_softmax`,
`infr-cpu` `sample_token`) use `total_cmp`, so a NaN no longer panics the sort.
It still ranks first and the output is still NaN: nothing downstream handles a
NaN logit or router score.

### B99 — iGPU perf: beat llama.cpp's Vulkan backend on the iGPU (moved 2026-11-10)

**Tag:** iGPU · **Blocked on:** nothing but priority

Correctness on the iGPU is complete (`docs/igpu.md`); perf was never started. In
the order the iGPU campaign left them (not re-measured since):

1. **The no-coopmat prefill tier is the whole gap** (the figure is in
   `perf/devices/raphael-radv.md`). RDNA2 has no cooperative matrix, so prefill
   falls to the scalar / f16-warp ladder. The dominant lever.
2. **Re-audit the UMA placement for headroom.** The UMA slice (`4771cda`) made
   `unified_memory` real in the Vulkan caps, skipped the pointless host →
   staging → device copy, and let the VRAM guard treat GTT as system RAM; the
   campaign asked for a re-audit of the headroom it leaves, which was not done.
3. **Revisit `INFR_UBATCH` on the iGPU.** Rows barely affect submit time now
   that submits are duration-bounded, so the 128-row prefill cap is likely
   costing throughput — do a FLOP-aware budget (llama.cpp's shape) before
   raising it.
4. **The default-ctx clamp collapsing to 1024** on many models — recorded as a
   wart during the survey; not re-checked against the current fit ladder (B12).

Operational rule from `docs/igpu.md` applies to every item: never let a timeout
kill `infr` mid-submit on the iGPU, and run GPU work serially.

### B100 — DiffusionGemma on Metal: unvalidated on hardware, MoE on the host path (moved 2026-11-10)

**Tag:** metal · DiffusionGemma · **Blocked on:** Apple hardware with a DG model

Phase D (Metal denoise) is built and its kernel-level checks run in the macOS CI
job (`cargo test -p infr-metal -- --include-ignored`: MSL compile, the
`attention_canvas_split*` parity tests against the CPU reference,
`kernel_names`). What has never happened is a real DG model on an Apple GPU:

- `infr run --dev metal <dg-gguf>` producing coherent text, including across
  several self-conditioned steps — the first dispatch of `softmax_wide_f32` and
  `sc_embT`'s dequant-to-f32 `Linear` at the real `[canvas, vocab]` shape.
- `infr bench --dev metal <dg-gguf> -p 128 -n 256` giving a sane rate, ideally
  beside the Vulkan figure on the same machine.
- On a memory-constrained device, telling the `weight_buf` "would exceed the GPU
  working set" error (`sc_embT` cached as f32, ~2x its f16 size) apart from a
  correctness bug.

Separately, **DG's MoE runs on Metal's host path**: the device MoE arm in
`exec.rs` (`device_ok`) requires separate gate / up banks and no per-expert down
scale, and DG has a fused `gate_up_exps` plus `ffn_down_exps.scale`. A device
path for that layout was judged too large to write blind. Metal's canvas
attention also always takes the split-KV canvas kernel, never the flash / vec
tiers, so its denoise rate is a conservative lower bound until profiled.

### B101 — CPU backend perf: what the CPU worklist left open (moved 2026-11-10)

**Tag:** perf · CPU backend · **Blocked on:** nothing; each item is a slice of
its own

From `docs/perf/cpu.md`'s worklist, whose quant-coverage slices all landed:

1. **Native AVX-512-FP16 / BF16 dots** for f16 / bf16 weights. They already read
   native 2-byte (bandwidth minimal) but accumulate in f32 after widening; a
   native dot is a compute-only, prefill-leaning win. Changes accumulation
   precision → tolerance parity and a re-bless if the f16 / bf16 goldens move.
2. **Op fusion** beyond `GatedActFused` / `RmsNormAdd`: norm → linear and
   residual chains, so intermediate activations never round-trip to DRAM.
   Bit-identical if each fused op keeps the same values and order; verify per
   fusion.
3. **A VNNI tier for IQ4_XS.** `vec_dot_iq4xs` and `vec_dot_iq4xs_batch` in
   `crates/infr-cpu/src/kernels.rs` stop at AVX-512BW / AVX2; the other int8
   formats have VNNI. (VNNI cannot be exercised on any dev or CI box — B3.)

Declined, kept so it is not re-proposed: **DeltaNet input-clone elimination**.
The DeltaNet arm clones `q/k/v` to split borrows; measured ~216 MB of memcpy per
512-token prefill on the 9B, about 0.1% of a ~4.7 s prefill, with no RSS cost
and nothing to clone at decode. Revisit only if a profile flags DeltaNet
allocation.

## Plan and code review 2026-11-11

Every plan doc (`plan.md`, `deepseek.md`, `qwen38.md`, `synthetic-models.md`,
`train.md`, `mtp.md`) was read against the tree and corrected in place where it
had drifted; the entries below are what that pass and the accompanying code
review left open. `disk-streaming-plan.md` was not re-read in this pass (it was
condensed on 2026-11-10).

### B102 — a real DeepSeek V3.2 file runs without the lightning indexer (2026-11-11)

**Tag:** deepseek · **Kind:** surprising, not a bug; plus the coverage it leaves
open

`deepseek.md` and the root `README.md` said no real V3.2 file could be obtained.
One can, and the tree already tests it: `cpu_deepseek_v32_config` and the
`#[ignore]`d `cpu_deepseek_v32_golden` in
`crates/infr-llama/tests/cpu_backend.rs` run against
`unsloth/DeepSeek-V3.2-GGUF`. That file declares
`general.architecture = "deepseek2"` and carries no indexer tensors, so it runs
the stage-2 dense-MLA path.

Public files that DO declare `deepseek32` exist too, contrary to what the docs
and the V3.2 test module's comment in `cpu_backend.rs` said: the Hugging Face
API (`/api/models/sszymczyk/DeepSeek-V3.2-Exp-light-GGUF`, read 2026-11-16)
reports `architecture: deepseek32` for that repo's Q4_K_M split, about 404 GB in
all — V3.2-Exp weights, tensor list not read. It cannot run on this box, so the
`deepseek32` arch (MLA plus the indexer) is still exercised only by the
synthetic fixtures. All three now say so.

What that leaves unverified:

- **The original model attends sparsely; the GGUF attends densely.** V3.2's
  indexer keeps `attention.indexer.top_k` keys per query. While the context is
  no longer than that, dense and indexed attention are the same computation
  (`synthetic_deepseek32_full_top_k_matches_no_indexer_at_all` pins exactly
  this). Past it, a `deepseek2`-declared V3.2 file computes something the
  original model does not. infr is faithful to the file, and llama.cpp reading
  the same file does the same, so this is a converter property — but nobody has
  measured what it does to output quality at long context.
- **The golden is self-blessed.** `cpu_deepseek_v32_golden` cannot be compared
  against llama.cpp (the 671B model does not load there on this box), costs
  about 26 minutes per run, and is `#[ignore]`d. The correctness claim rests on
  the V2-Lite oracle over the same shared MLA graph.
- **Group-limited routing and the `exp_probs_b` bias have real-file coverage on
  CPU only.** Both tests that open the V3.2 file are CPU tests; on Vulkan those
  two mechanisms are covered by the synthetic fixture alone
  (`gpu_synthetic_deepseek2_routing_paths_execute`).
- **`deepseek-v3` pre-tokenizer ids are still unchecked** (`deepseek.md` open
  question 3). Not looked at in this pass: whether the cached V3.2 GGUF declares
  `tokenizer.ggml.pre = "deepseek-v3"`. If it does, the `llama-tokenize`
  comparison that was only possible for `deepseek-llm` can now be run for it.
- **Stage 1's `gpu_seam_matches_cpu_deepseek` is still not written** — recorded
  in `deepseek.md` § Stage 1, repeated here so it is not only in a plan.

### B103 — the released binaries' CPU baseline: stated now, still unchecked (2026-11-11)

**Tag:** release / CI · **Kind:** fragile, not currently broken

`.cargo/config.toml` sets `-C target-cpu=native` for `x86_64-unknown-linux-gnu`
and `x86_64-pc-windows-msvc`, and until 2026-11-12 the `dist` job in
`.github/workflows/ci.yml` built those triples with no flags of its own. Read
alone, that said the release archives are compiled for whatever CPU the runner
had, and would `SIGILL` on an older one.

They are not. Disassembling the v0.2.0 release assets shows a baseline build:
legacy-SSE moves outnumber VEX ones 168838 to 4877 in the Linux binary and
193129 to 6653 in the Windows one, which a `native` build on an AVX2 runner
would invert. The AVX2/AVX-512 code present is the runtime-dispatched kernels.

The reason is in the job log, not the repo:
`actions-rust-lang/setup-rust-toolchain` exports `RUSTFLAGS=-D warnings` by
default, and an environment `RUSTFLAGS` replaces `[target.*] rustflags`
wholesale. So:

- **The baseline is now stated, not inherited** (2026-11-12): the `dist` job
  passes `-D warnings` as `rustflags` to the toolchain action and as `RUSTFLAGS`
  on both build steps, with a comment saying the releases are baseline builds.
  Still missing: an artifact check that would catch a release built for the
  runner's CPU (a VEX / legacy-SSE ratio, or a `zmm` count outside the kernel
  modules), and a decision on whether the floor should be raised (for example
  `x86-64-v2`).
- **Every CI job that uses that action tests the baseline build, not the
  `native` one developers run.** The comment in `.cargo/config.toml` says the
  CPU backend leans on host-CPU autovectorisation; that code path as compiled
  locally is therefore never what CI's `cargo test` or the CPU goldens execute.
  `docs/ci-matrix.md` now says so.
- **Not checked:** the macOS x86_64 asset, which has no rustflags table at all
  and so compiles every `f32::mul_add` in the CPU backend without FMA; whether
  that is a libm call per element there was reported by the review and not
  measured.

### B104 — tokenizer: where infr still differs from llama.cpp (2026-11-12)

The 2026-11-12 slice made runs of spaces, the Llama-3 and Qwen3.5 pre-tokenizers
(and the aliases that share a regex infr has) and the end-of-generation set
follow `llama-vocab.cpp`, checked against the vocab fixtures in the llama.cpp
checkout (`models/ggml-vocab-*.gguf.inp/.out`): gemma-4 46/46 rows, llama-bpe
47/47, qwen35 51/51. What still differs:

- **SPM decode keeps a leading space llama.cpp's `detokenize` would drop.**
  `add_space_prefix` now defaults as the reference does, the prefix is added
  before every fragment that starts the text or follows a special token, and
  Phi-3 / jina / modern-bert whitespace stripping around special tokens is
  ported (`SpecialStrip`). The decoder never strips: every infr caller decodes
  generated ids, and llama.cpp's server keeps the space on a reply. Decoding a
  whole BOS-less sequence from position 0 therefore differs by one space; no
  path does that. Fixture round-trips are 46/46 only when that one space is
  allowed for.
- **Phi-3's `</s>` is not stripped around**: llama.cpp forces that token to
  CONTROL and infr does not (next bullet).
- **UNKNOWN-typed tokens are now special**, as in `cache_special_tokens`, so a
  literal `<unk>` in text becomes that token, and a generated one is dropped by
  the reply paths that decode with `skip_special = true` (streaming and the
  `generate_*` helpers) — llama.cpp's server does the same unless run with
  `--special`. Gemma 3's vocab was not checked for other type-2 tokens; the
  golden did not move.
- **End of generation is narrower than llama.cpp's on purpose.** llama.cpp
  matches its list by text and then forces the token to CONTROL, so it stops on
  Qwen's `</s>` (a NORMAL token in the qwen2 / qwen35 vocabs). `eog_ids` counts
  a text match only when `tokenizer.ggml.token_type` says CONTROL or
  USER_DEFINED, so a literal `</s>` in a reply still prints; ids the GGUF
  declares as eos / eot / eom always count. With no token-type array the set is
  the old three names. llama.cpp's FIM pad / rep / sep ids are not in infr's
  set. Not checked against vocabs outside the fixtures (gpt-oss, Kimi, MiniMax).
- **Pre-types with a regex infr does not have** (tekken, minicpm5, youtu,
  falcon, starcoder, refact, command-r and any unknown name) still get the GPT-2
  regex, now with a warning; llama.cpp throws on an unknown one. Erroring was
  not chosen because it would refuse files that load today.
- gemma4's newline-run split and whole-token special case in llama.cpp are not
  replicated; the fixture matches without them.
- The forced-tool grammar still receives only the model's single EOS, not the
  whole end-of-generation set (`OaiRenderer::tool_constraint`).
- Local Qwen3.5 golden hashes may have moved, since `qwen35` changed regex; they
  need the model to re-bless and it is not on the dev machine. The two CI
  goldens (Qwen3-0.6B, gemma-3-1b) were run and did not move.

### B108 — CPU attention converts the whole KV prefix per layer per token (2026-11-11)

**Tag:** CPU perf · **Kind:** perf, confirmed by reading; the depth cost is
measured, its cause not yet profiled. **Priority queue item 8**, with
`B-BONSAI-CPU-OPT` (owner, 2026-12-06). It costs every model on the CPU at
depth, not only Bonsai.

**Measured 2026-12-06** (Ryzen 9 9950X3D, 16 threads, `agent-lock perf`,
`Ternary-Bonsai-1.7B` `Q2_0_g64`, `infr bench --ngl 0` at `b8b45814` against
`llama-bench -ngl 0` from `ref/llama.cpp` `5676dfbe0`): decode falls from 45.5 /
45.3 t/s at d0 (llama.cpp 129.5 / 122.4) to 13.1 / 13.0 at d4096 (56.4 / 59.1)
and 3.72 / 3.65 at d16384 (23.8 / 23.7), so infr's share drops from 0.36× to
0.15× with depth (prefill at depth is not measured yet: see `B-BONSAI-CPU-OPT`
and `B-BENCH-CPU-DEPTH`). The fall with depth fits this entry; a profile at
depth still has to confirm it.

In the `Op::Attention` arm of `crates/infr-cpu/src/lib.rs`, the `deq` closure
builds a fresh `Vec<f32>` of the K cache and another of the V cache —
`min(kv_len, cap_rows) * n_kv * head_dim` elements each — before the per-head
loop, on one thread, on every call. For the default F16 KV that is a scalar
`f16 -> f32` per element; for F32 KV it is a `.to_vec()` of data that could be
borrowed; for a sliding-window layer on a non-ring cache it converts the whole
prefix when only the window is read. The cost grows linearly with context depth
and is paid once per layer per decoded token.

Belongs with B101. Options: borrow F32 directly; convert only the rows the mask
admits; do the conversion per head inside the pool; or keep an incrementally
extended f32 shadow. Measure first (`samply`, deep context) — the review's
estimate of the cost was arithmetic, not a profile.

### B110 — hub selection: cached-quant fallback and the mmproj ordering (2026-11-11)

**Tag:** hub · **Kind:** one decision, one bug

`infr_hub::ensure` asks the local store before the network, and `pick_gguf` in
`crates/infr-hub/src/store.rs`, given no explicit quant and no cached
`DEFAULT_QUANT`, returns `fallback_quant`: the first non-float GGUF in the order
`snapshot_ggufs` got from `read_dir`, which is not sorted.

- **Decision needed.** After `infr pull org/repo:Q8_0`, a bare
  `infr run org/repo` runs the cached Q8_0 rather than fetching the default
  quant. That is defensible (do not download gigabytes unasked) or surprising
  (the same command means different models on different machines). If kept, it
  should be deterministic — sort — and say which file it chose.
- **Bug.** `Match::Exact` returns before the `is_mmproj` exclusion, so
  `org/repo:F16` or `:Q8_0` can select an `mmproj-…-f16.gguf` projector as the
  weights when it comes first. Skip mmproj files before matching. `is_mmproj`
  also only recognises a leading `mmproj`, not a `name.mmproj-Q8_0.gguf` form.

### B112 — a foreign `tokenizer.json` beside the GGUF is only warned about (2026-11-12)

**Needs:** a decision. `load_tokenizer` now compares a sample of the sidecar's
ids against `tokenizer.ggml.tokens` and warns loudly on a mismatch, but still
uses the sidecar: falling back could break a model that only works because of
it. Options: keep the warning; fall back to the embedded tokenizer on a
mismatch; refuse to load. The check cannot see a vocabulary that spells every
sampled id the same (one that extends or truncates the model's own, since sizes
are not compared — padded GGUF vocabularies differ in size legitimately), or a
change only in the pre-tokenizer or merges. The serve renderer and grammar now
load the same resolved tokenizer as generation; that wiring is compile-checked
only, since a test needs a GGUF file. `DiffusionVisual` still opens its renderer
with the embedded tokenizer, for display only.

### B115 — malformed `INFR_*` numbers are dropped silently (2026-11-11)

**Needs:** a decision. `num`, `num_pos`, `opt_size`, `opt_mib` in
`crates/infr-core/src/config/env.rs` ignore a value that does not parse, which
`config.md` documents as frozen behaviour. The consequence for the serve safety
limits: a typo in a request-timeout or max-tokens-cap variable leaves the server
with no limit and no message. Options: warn for every key; error for the serve
safety keys only; keep the documented behaviour.

### Review coverage gaps (2026-11-11)

One reviewer, reading only — nothing was built or run by it. Each finding above
was then re-read at its call site before being recorded, and B103 was checked
against the released binaries and a CI job log; "plausible" entries say what was
not established.

The areas this pass left unreviewed were taken up afterwards; see "Review
coverage as of 2026-11-12" at the end of this file for what is still unread.

## Remaining-area review 2026-11-11

The areas the earlier 2026-11-11 pass listed as unreviewed, taken one at a time.
Same method: one reviewer reading only (nothing built or run), each finding then
re-read at its site before being recorded. What was confirmed by that re-read
and what is still the reviewer's inference is stated per entry. Coverage is at
the end of the section.

### B116 — what the Vulkan lowering fixes left untested (2026-11-12)

The prefill over-read of the dequantised KV scratch, both MoE placeholder
buffers, the pager claiming blocks from a discarded segment, and the two
error-path leaks are fixed. What is left is all test coverage:

- **The over-read test only bites in a debug build.**
  `attention_q8_kv_prefill_off_tile_matches_host` fails before the fix because
  of the `debug_assert!`s in `Recorder::attention_prefill_flash` /
  `attention_prefill_nonfa`. In release the old read is out of bounds with
  undefined contents; on RADV it returned zeros and the test stayed green. It
  also needs the f16 cooperative-matrix tier, so it skips on the iGPU.
- **"Destroyed while bound" has no test.** The validation layer reported no
  error for the old `hash_buf` even before the fix, presumably because the
  binding goes through push descriptors. A test needs a recorder hook that
  checks every bound buffer outlives the recording. The arena-growth assertion
  in `moe_ffn_graph_matches_host` covers the leak half, and not the replay-tape
  path.
- **Failed submits and failed `end_command_buffer` are fixed by reading only.**
  `submit_nowait` / `submit_wait` undo a recording's staged placements when its
  submit fails, and `Recorder::end_segment` / `discard` free their command
  buffer and pools on an error. Nothing in the repo can make a submit, an
  `end_command_buffer` or a memory bind fail (same blocker as B48), so none of
  these, nor the `make_buf_ex` bind-failure cleanup, has a test. The
  `record_decode_replay` leak does: `tests/replay_error_teardown.rs` makes the
  recording fail and reads the validation layer's log, and skips visibly without
  the layer.
- **The pager's staged-placement journal assumes one recording at a time per
  backend.** Under `serve --parallel N` that holds: every GPU step in
  `generate_dense_backend`, each prefill chunk included, takes the `StepGate`
  (read, not run). The diffusion-gemma denoise, MTP verify and the `mtp/`
  forwards execute without it; the parallel server cannot reach them today, and
  wiring any of them in would break the assumption.
- The dense-streaming `forget_unsubmitted` and the host-read-failure ordering
  have no direct test.

### B120 — Vulkan findings confirmed by reading and not fixed (2026-11-12)

The 2026-11-12 slice fixed the tall lm_head over-read, the narrow warp GEMM at
`in_f % 64 == 32` (every BK=64 route, not only `matmul_native_off`), the mmq
scratch rows, the `store_q8` subgroup pin, the unchecked device features, the
zero split override, the `tp_record_copies` extents and the unused descriptor
pool. These were confirmed and left:

- **`sample_topk` exact ties are resolved by scheduling.** When more than k
  logits tie exactly at the threshold, Phase B's `atomicAdd` slot claim decides
  which survive. Needs a decision: a deterministic tie-break has to match the
  host sampler, and the decode sampler needs a perf check afterwards.
- **UMA budget drift.** On a unified-memory device without
  `VK_EXT_memory_budget`, spilled bytes are never added to `device_used` while
  the total counts every heap (`budget_snapshot`). Both GPUs here expose the
  extension, so no test can fail here.
- **The replay guard is silent.** A replay whose bound buffers differ from the
  recording now drops the tape and records again (`execute`) or declines
  (`execute_chain`). No path in the tree rebinds a replay-eligible plan, but a
  caller that alternated a binding would re-record every token with no log line;
  a one-time debug message would make that visible. A non-`VkBuffer` wrapper
  (multi-GPU) is identified by object address, so a freed address being reused
  can hide a rebinding.
- **The Q3_K decoders read one word past an odd last block** in source, into the
  unused `.w` lane. Not observable: a 610304-row tensor exactly filling its
  arena block ran under GPU-assisted validation with no report, the dead load
  being removed by the compiler. Left as is.
- **`cmd_pool`'s Mutex serialises nothing**; only its comments were corrected.
  The pool's external synchronisation relies on one thread driving a backend at
  a time (`StepGate` under `serve --parallel`).

Not verified, because no device here can show it:

- `store_q8` / `store_q8_dyn` now pin a 32-wide subgroup. Both RADV devices
  already have a minimum of 32, so no test fails without the pin; it needs a
  device whose default subgroup is narrower (Intel ANV at SIMD16).
- A device missing `shaderInt8` or `computeFullSubgroups` is refused at backend
  creation with the feature named, after the subgroup check. The check itself
  has a unit test; the call site has never run against a device that lacks
  either.
- An `Activations` or `KvCache` buffer larger than `maxStorageBufferRange` is
  refused at creation, since both are bound whole. On RADV no buffer can be
  created that large. On a driver with a lower limit, an over-size KV cache
  fails model load with a clear error and an over-size activation scratch fails
  mid-generation, and nothing in the fit ladder reads the limit. Binding the
  inert KV descriptor with an explicit capped range would remove the KV half.
- The B122 and mmq-scratch tests (`mmv_mrow_tall_head`, `mmq_scratch_rows`) can
  only fail through GPU-assisted validation: the over-read changes no output.
  Without the Khronos validation layer they check the numeric result only and
  print a warning saying so. They are `#[ignore]`, so CI never runs them.

Worth measuring in a quiet window: decode on a 262144-token head with a narrow
embedding (padding workgroups now exit at once, so it should be faster), and the
KV-store kernel on RADV after the subgroup pin.

### B125 — Metal: fixed by reading, verified only by CI (2026-11-12)

The 2026-11-12 Metal slice was written on Linux: the code was cross-linted for
`aarch64-apple-darwin` and first compiled and run by the macOS CI jobs. Fixed:
the sampler's uniform slot (the runner now writes each draw to slot 0 and to
`pos & 63`, so the Metal sampler reads a fresh draw whether or not it replays),
the scratch pool (one buffer per tag, growing by at least doubling, clamped to
the device maximum), DeltaNet key-head widths the kernel does not fit (host
path), replay admission (`RmsNormAdd`, the fused / scaled MoE, and
`no_decode_replay` are refused), the nil-buffer check (`new_shared_buffer`), the
reply cap on the Metal chat path, and a chain that ran one step reporting it.
Left:

- **No test samples a llama-family model on Metal** (the B142 gap): it needs a
  model file. `a_step_uniform_reaches_both_sampler_slots` covers the runner side
  on any OS.
- **Scratch buffers never shrink** while the backend lives; each tag keeps a
  buffer under twice its largest request.
- **A chain that returns fewer ids than asked** (reachable only when two threads
  share one backend and the tape changes under it) leaves `written_end`
  overstated, costing a qwen35 re-prefill, and has spent sampling draws for
  steps it did not run, so a seeded run diverges from a per-token one. Also,
  pre-existing: `execute_graph_chain` re-takes the tape lock and checks only
  that a tape exists, not that its fingerprint still matches.
- **`replay_fp` now hashes `MetalBuffer::uid`** instead of wrapper addresses; no
  test, because address reuse cannot be forced.
- **CPU single-row Q5_0 still takes the generic arm**, so a decode row and its
  prefill row differ in the last bits. Routing it through
  `vec_dot_q5_0_32_batch` fixes that and was tried, but it moves the
  `cpu_golden_gemma3` hash; it needs the owner's go-ahead to re-bless.
- **CPU single-row MoE dequantises to f32**
  (`int8_ok = rows >= 2 && !reference`): deliberate, documented in `moe.rs`, and
  changing it also means re-blessed goldens.
- **`x_stride`:** CPU `QkNorm` and `Rope` now assert it is zero, like Metal.
  Vulkan ignores it on those ops and when `freq_factors` is set; `QkNormRope`
  uses a `2*hd` head offset on CPU and Vulkan and `x_stride/n_head` on Metal,
  which agree for the only emitter.
- Building docs for the Apple target fails on a public doc in `shaders.rs`
  linking the private `crate::pcache`, and on an unresolved
  ``[`MtlBuffer::contents`]`` in `lib.rs`. CI does not run that build.
- B50 (a DeepSeek MoE layer on Metal) could be written blind, since a no-model
  CPU parity test would check it in the macOS job, but it is a router-shader
  feature and was not started.

### B129 — what the qwen35 state-reset and Q8 KV seed fixes left untested (2026-11-12)

Both bugs are fixed: `generate_dense_backend` zeroes the DeltaNet state whenever
`cached` is empty and keeps `cached` empty across a qwen35 prefill, and KV
prefix seeding goes through `Backend::copy_kv_prefix`, which Vulkan overrides
for its planar Q8_0 layout. What is left:

- The `cached.clear()` after `cached.truncate(start)` is now a backstop, not the
  guard: `written_end != cached.len()` already refuses the overrun state, so
  `qwen35_aborted_prefill_matches_a_fresh_slot` goes red only with both removed.
  The clear's one remaining effect is to skip the snapshot-resume arm after an
  aborted call, which costs a re-prefill from zero.
- The Vulkan Q8_0 seed is covered only by
  `seeded_kv_prefix_decodes_like_its_source_vulkan`, which is `#[ignore]` and
  returns early without a device, so CI never runs it (see B140). It was run red
  and green on the iGPU.
- The `copy_kv_prefix` overrides in `tp.rs`, `ep.rs` and `pipeline.rs` compile
  and were read, but were never run: they need a multi-GPU session.

### B131 — qwen35 resume and the ring guard: what is left (2026-11-12)

`SeamKv::written_end` records one past the highest position any execute may have
written, and replaces `cached.len()` as the high-water mark: qwen35 reuses its
recurrent state only when the two agree, and the sliding-window ring guard uses
it. When a qwen35 chain stops early, the next turn restores a snapshot of the
state taken at the previous turn's prefill boundary and prefills from there
instead of from zero. Left:

- **The MTP path's snapshot failure still fails the request** (`?`) where the
  decode loop degrades: one warning, no snapshot on that slot, and the next
  mid-chain turn re-prefills from zero. The fit counts the snapshot (B13), so an
  auto-sized context leaves room for it. The refuse rung does not, since the
  decode loop survives its refusal, so an explicit `--ctx` that fills the device
  can still have it refused.
- **The MTP rollback can leave a half-restored state behind.**
  `mtp_restore_delta` (in `seam/weights.rs`, called from the MTP loop in
  `mtp/mod.rs` after a partial accept) copies the snapshot layer by layer and
  only then truncates `cached` and sets `written_end`. If a copy fails partway,
  the error propagates with `cached`/`written_end` unchanged and the snapshot
  still valid, while the live state is part snapshot, part live; a later turn
  that extends `cached` would take plain reuse on it. The decode loop's resume
  arm had the same hazard and now clears `cached` and `written_end` before the
  copy and invalidates the snapshot on failure
  (`qwen35_failed_resume_is_not_reused_vulkan`). The MTP side was left because
  its fix is the same reordering plus an invalidate inside `SeamKv`, not a
  one-line change, and no test injects a failing copy into an MTP run (the
  resume test's `RefuseKv` wrapper is the pattern to copy).
- **Temperature-0 output can depend on where a chain stopped.** A resumed turn
  re-prefills the previous reply as a batch, where plain reuse had fed it token
  by token; the batched DeltaNet kernels chunk from the dispatch's first row, so
  logits differ at about 1e-5..1e-4 and a near-tie can sample differently.
  Bit-identity across turn splits did not hold before either.
- **Untested:** the `seed_from` high-water change, and the snapshot under a real
  VRAM refusal (the test injects one through a wrapping backend, because no knob
  makes the guard refuse a chosen allocation). The qwen35 chain and snapshot
  tests are `#[ignore]` and need a device whose `max_decode_chain` is at least
  2; the iGPU's watchdog caps it at 1, so there they print a skip naming the
  reason (`with_q35_vulkan`), and they run only on the RX 7900 XTX.
- B94 leans on rows past `last_written` being ignored. That is no longer true
  for ring and qwen35 sessions, which now track them; re-read B94 with that in
  mind before building it.
- The DiffusionGemma "Paris" coherence tests in `tests/cpu_backend.rs` have not
  been re-run since the seeded RNG changed (every even seed, the default 42
  included, now draws a different stream); the model is not on the dev machine.

### B136 — pipeline-cache tripwire: accepted limits (2026-11-12)

Liveness is now an advisory lock each instance holds on its marker, with the pid
check kept where no lock can be taken. Accepted and documented in
`kernel_cache.rs`: a still-running pre-lock `infr` loses the cache once across
an upgrade; and when the rename into place fails, a sweep landing between
opening and locking the fallback marker discards the cache once and leaves that
run unprotected against its own hang. Not run: real NFS (where `flock` is
emulated per process — the in-process registry is there for it). Windows was run
on 2026-11-13: renaming a marker while its lock is held and unlinking one under
a lock both work there (`arming_renames_the_locked_marker_into_place` observes
the rename, which the fallback would otherwise hide). The cgroup headroom fix
(`cgroup_level_headroom` subtracts inactive file cache) was likewise not run
inside a real container, and does not subtract `active_file`.

### B133 — what the loader, host-pager and LRU fixes left open (2026-11-12)

The malformed-GGUF panics, the host tier's insertion-order LRU and the block
stranded as `Loading` by a panicking read are fixed, each with a test run red
first. What is left:

- **I2S on ARM-quantised files, suspected.** `Gguf::open` now requires an i2_s
  element count to be a multiple of `I2S_GROUP_ELEMS`, which the decoder always
  assumed. The reviewer recalls bitnet.cpp using a group of 64 on ARM builds;
  there is no reference checkout here to check. Such a file would have decoded
  wrongly before and is refused now if its count is not also a multiple of the
  x86 group.
- **`Claim` in `hostpager.rs` cannot be tested for a panic in the slot
  arithmetic** without fault injection into `Arena`; it is built before that
  code, and only the panicking-read case has a test. A poisoned `HostPager`
  mutex after a successful read still panics the next caller, as before.
- **`bytes_to_f32`'s integer arms drop a trailing partial word** where the old
  cast panicked. The loader never produces a byte length that is not a multiple
  of 4.
- The KV-cache `cast_slice` calls in infr-cpu (`dequant_cache_prefix`, the
  attention `deq` closure) were left: they read buffers the backend allocates,
  not the GGUF mapping.

### B137 — `infr serve`: what JSON mode, the Host check and prepare-once left (2026-11-21)

`response_format`, the `Host` check, SSE keep-alive, `serve.max_body_bytes` and
preparing a request before it takes a slot have shipped. Left, all read in code
unless marked:

- **JSON mode narrows numbers.** A number the schema leaves unbounded is limited
  (`NUMBER_LIMIT`, `NUMBER_STEP` in `infr-llama/src/grammar/caps.rs`) and
  exponent form is never produced, so `6.02e23` cannot be written. The fraction
  limit is coarser than llama.cpp's because llguidance's `multipleOf` matcher
  does its arithmetic in 32 bits. Strings, array lengths and nesting are not
  bounded, as in llama.cpp, so a reply can still run to `max_tokens` inside a
  string.
- **Numbers in intersected subschemas keep only the schema's own bounds**
  (`allOf`, applicators beside sibling keywords, a property matching a pattern
  property, definitions referenced from those places): adding bounds or the
  any-value definition there makes llguidance refuse valid schemas. A digit run
  there can still reach `max_tokens`.
- **The schema guard over-refuses by design** (`grammar/shape.rs`,
  `grammar/caps.rs`). It exists because llguidance compiles recursively and a
  stack overflow aborts the process: a flat `$ref` chain killed the server
  before it. Refused although some could compile: any `$ref` that is not a plain
  local pointer; `$id`, `$anchor` and the dynamic/recursive keywords even where
  inert; a draft-04 `$schema`; a 2019-09+ keyword under a draft-06/07 `$schema`
  even as an annotation; two `multipleOf` steps that would combine badly but
  never meet; a `multipleOf` coefficient above `MAX_STEP_COEFFICIENT`, which
  llguidance compiles slowly or fails on at the first mask. Fractional steps
  that llguidance's own float conversion mangles (`0.0007`) are its 400, not
  infr's.
- **The stack measurements behind `MAX_COMPILE_LEVELS` are debug-build ones**;
  intersection-heavy chains were not re-measured in release, where frames are
  smaller. `the_keyword_lists_match_the_installed_llguidance` notices an
  llguidance upgrade that refuses or implements a listed keyword, not one that
  starts implementing a keyword infr treats as an annotation. A grammar built
  through the public `Constraint::new` gets the compile stack but not the shape
  check.
- **A mask-time grammar error** is a 500, or a `server_error` frame after the
  200 on a stream; the session stays usable (read, not run).
- **Thinking is off under `response_format`.** llama.cpp lets the model reason
  first and constrains only the content, through a per-template reasoning parser
  infr does not have.
- **The prompt is still tokenized twice** — once to count it, once inside the
  backend, which takes text. Removing that needs a token-input path on every
  backend. The render and the grammar compile happen once.
- **CPU and MTP sessions report no context limit before generation**, so an
  over-long prompt there is still refused by the runner, as a typed error frame
  on a stream.
- **A keyless server bound to `0.0.0.0` is not Host-checked** unless
  `serve.allowed_hosts` is set, though it is reachable through `127.0.0.1` and
  so open to the same rebinding. A resolver that forwards `*.localhost` names to
  DNS (plain glibc without nss-myhostname) weakens that allowance.
- **Not compiled or run here:** the macOS-only `supports_constraint` and
  `max_prompt_tokens` overrides in `chat/metal.rs`; JSON mode on Metal; the
  DiffusionGemma reply trim on a real model (its sizing is tested as a pure
  function); the arrival log line's `prompt_tokens`, checked by eye only.
- **`crates/infr-cli/src/main.rs` keeps growing**: the serve adapter and its
  tests belong in their own module.
- **`max_tokens: -1` means the server default (`sampling.max_new`)**, chosen on
  2026-11-12; llama.cpp reads `n_predict: -1` as "until the context is full".
  Recorded so the difference is a decision and not an accident.

### B232 — `strftime_local` reads `TZ` unsynchronised with `std::env::set_var` (2026-11-23)

**Tag:** plat · chat · soundness · **Kind:** open, needs a decision

`infr_plat::localtime::strftime_local` (the chat templates' `strftime_now`)
calls the C library's `localtime_r` on Unix. The C library takes the zone from
the `TZ` environment variable, reading the process environment directly and not
under `std`'s environment lock, so a `std::env::set_var` or `remove_var` on
another thread during that read is a data race. Edition 2021 lets safe code call
`set_var`, and `std`'s lock is private, so the function cannot enforce the
condition; its doc comment states it as a limitation. This is the class of
RUSTSEC-2020-0159, which `chrono` avoided by reading the zone files itself.

When the read happens differs by C library, which decides both the width of the
window and whether a later change to `TZ` is seen:

- **glibc 2.44, run here** (a C program and a Rust one: `setenv` one zone,
  `localtime_r` and `strftime`, `setenv` another, convert again): the second
  zone is not seen, by `localtime_r` or by `strftime`, however many times they
  are called. A `localtime` or `tzset` call takes the new value. So the zone is
  read at the process's first local-time conversion and then fixed, and the
  window is that first read, unless other code in the process calls `tzset` or
  `localtime`. Nothing in `infr-plat` does; C libraries loaded into the process
  were not checked.
- **musl, run here** (the same Rust program built for
  `x86_64-unknown-linux-musl`, statically linked): the second zone is seen by
  the next `localtime_r`. Every call reads `TZ`, so every call is a window. Not
  a target the project ships.
- **Apple's libc: not checked.** The doc comment says to assume the musl-like
  window.
- **UCRT, from its source only** (`ucrt/time/tzset.cpp` in the Windows SDK):
  `__tzset` initialises the zone once under the runtime's time lock and returns
  early afterwards, reading `TZ` through `_wgetenv_s`. Not run, and how that
  read interacts with a concurrent `std::env::set_var` was not checked.

It is safe today only because the one `set_var` outside tests,
`publish_thread_count` in `infr-cli`'s `main.rs`, runs in `main` before any
other thread exists (found by a grep of the workspace's `.rs` files for
`set_var` and `remove_var` on 2026-11-23; the others are in
`infr-vulkan/tests/gpuav_support` and `infr-metal/tests/pcache.rs`, test
binaries that do not render templates).

What would close it, cheapest first:

- Move the workspace to edition 2024, where `set_var` is `unsafe` and the
  obligation sits on the writer, which is where it can be discharged. The
  migration point is already marked at `publish_thread_count`.
- Deliver the thread count to rayon without the environment (build the global
  pool with `ThreadPoolBuilder::num_threads`), leaving no environment write in
  production code at all, and guard that with a test over the sources as
  `platform_seam.rs` guards manifests.
- Stop calling the C library: resolve the local offset once at startup while
  single-threaded and format from it, or read the zone data directly. This is a
  date library's job, so it means a new dependency or a sizeable module.

### B233 — `%Z` in `strftime_now` on Windows: failure modes read from source, never run (2026-11-23)

**Tag:** plat · chat · windows · **Kind:** coverage gap, unverified on Windows

`infr_plat::localtime::strftime_local` formats `%Z` through the UCRT's
`strftime`, which writes the system's localized zone name and converts it from
wide characters through the time locale's code page; the startup "C" locale sets
that to `CP_ACP` (`ucrt/locale/nlsdata.cpp`, `ucrt/time/strftime.cpp`). Read
from the SDK's source, not run on a Windows machine:

- A zone name with non-ASCII characters, on a machine whose ANSI code page is
  not UTF-8, comes back as bytes that are not UTF-8, which `strftime_local`
  refuses as `StrftimeError::NotUtf8` so that no replacement character reaches a
  prompt.
- If the conversion back from wide characters fails, `_Strftime_l` returns 0.
  `field_text` cannot tell that from a full buffer and reports
  `StrftimeError::FieldTooLong`. When that conversion fails was not traced.

Either way a chat template whose `strftime_now` format contains `%Z` fails to
render on such a machine; formats without `%Z` are unaffected, and no cached
template is known to use it (not surveyed). What is tested: `field_text` on
Windows-1252 bytes, on any platform; CI's Windows leg runs `%Z` only under
`TZ=XXX-5:30`, an ASCII name. To verify: run `strftime_now('%Z')` on a Windows
machine with a non-English display language. If it matters, the fix is to take
the name from the wide API (`wcsftime` or `GetTimeZoneInformation`) and convert
it to UTF-8 in Rust.

### B138 — smaller infr-core findings (2026-11-11)

- **`cpu_arena_plan` (`hostmem.rs`) has no headroom in its fit test.** It
  returns `Skip::Fits` when `pageable <= available`, a deliberate choice with a
  unit test pinning it, while the arena it would otherwise size keeps headroom
  free. A model that just fits stays on mmap and competes with KV, activations
  and the repack cache for the same RAM. Changing it needs a measurement (a
  model that just fits, mmap against arena).
- `fusion::dst_only_read_by_next` is still used by `plan_linear_add`, but its
  doc claims a backend post-filters with it and none does; making it private is
  a breaking change to the published crate.

### B139 — NaN-aware comparisons: what the sweep could have missed (2026-11-12)

`infr-testkit` exports `nan_max` / `nan_max64`, and every pass/fail maximum
found in the test suites now propagates NaN (an `f32::max` fold scores an
all-NaN output as error 0). The sites were found by grepping for `f32::max` /
`f64::max`, `fold(0…max`, `x = x.max(` and `if e > m`; a gate written another
way is not covered. `infr-llama` does not depend on `infr-testkit`, so
`seam_op_parity.rs`, `synthetic_deepseek2.rs`, `cpu_backend.rs` and the qwen35
reset test in `seam/runner.rs` carry local copies. The Metal sites compile for
the Apple target but were not run.

### B140 — tests that CI reports as passed without running them (2026-11-11)

- **Model-gated unit tests in infr-llama that still skip.** `cpu-goldens` now
  also runs the library tests, so the grammar tests and
  `user_text_special_tokens_are_literal` execute. Still skipping there:
  `embedded_tokenizer_matches_sidecar` (needs a `tokenizer.json` beside the
  GGUF, which an HF cache snapshot does not have) and `loads_and_dims` in
  `qwen35.rs` (needs Qwen3.5-0.8B, which the job does not download).
- **Metal model-level tests.** The `metal_*` tests in `cpu_backend.rs` are
  macOS-only and model-gated, and `test-macos` runs only `-p infr-metal` and
  downloads nothing (confirmed in `ci.yml`). Metal's runner, session, slot pool
  and sampling integration therefore never executes anywhere — no one on the
  project has a Metal device. `docs/ci-matrix.md` was corrected on this point.
- **CPU goldens on Windows** are never asserted in CI: `cpu-goldens` is
  Ubuntu-only. Since `infr_core::math` (plan 11, S2) every case has one hash for
  every platform, identical natively on Windows and under WSL on the dev box; a
  Windows leg for the goldens is plan 11's S3.
- **Tests that skip on an integrated GPU, and pass.** The qwen35 snapshot tests
  in `seam/runner.rs` (`with_q35_vulkan`) skip where `max_decode_chain` is 1,
  because no chain runs and no snapshot is taken. They print the reason on
  stderr even without `--nocapture`; a run on the iGPU alone therefore does not
  check them.

### B141 — assertions weaker than the tests' names (2026-11-11)

- **What the Vulkan KV-format check cannot see.** `gpu_seam_kv_q8_tracks_cpu`
  and `gpu_seam_kv_formats_track_cpu` score every format through
  `assert_vulkan_kv_formats_track_the_cpu`: the Vulkan seam's last-row logits on
  `KV_VULKAN_PREFIXES` prefixes of `kv_check_prompt` (each a batched prefill
  that writes the cache, then one decode step that reads it) must differ from
  the Vulkan f16 cache's, and must reach a per-bit-width cosine floor against
  the CPU reference backend running the same format. Measured 2026-11-13 on
  Qwen3-0.6B; each item names its device. What it leaves uncovered:
  - **An f32 cache is exempt from the "differs from f16" half, by design.**
    Vulkan's attention is f16. The f32 cache is written by
    `store_kv_f32_from_f16` for K (the f16 rope output) and `store_kv_f32` for V
    (`store_kv_dense_kernel`), and read back through the `store_f16` cast into
    the f16 scratch (bf16 goes through `dequant_kv_f16` instead). So the f32
    cache holds K at f16 precision and V's cast to f16 moves from the write to
    the read; its logits equal the f16 cache's bit for bit on every prefix,
    observed on both GPUs. `store_kv_dense.comp` calls this a storage choice
    bounded by the f16 query precision. An f32 KV cache on Vulkan therefore
    costs twice the f16 memory and changes no logit — not a bug, but worth
    knowing before recommending it.
  - **A uniform scale error of a few percent passes** (all on the integrated
    GPU). Inflating the GPU-stored block scale by 5% left the worst cosine at
    0.9690 for a q4_0 V cache (floor 0.95) and 0.9952 for coupled q8_0 (floor
    0.98). By 25% both fail: q4_0 at 0.9421 on the 31-token prefix, q8_0 at
    0.9656 on the 31-token prefix (the first prefix under each floor; the run
    stops there). The floors sit under what correct caches reach — turbo3 0.9722
    on the 7900 XTX, iq4_nl 0.9749 and turbo2 0.9581 on the integrated GPU — so
    a smaller error is inside one row's noise.
  - **The coopmat prefill attention tiers are never reached.**
    `verify_dense_vulkan` sizes the KV cache at the prompt plus two rows, and
    the flash and nonfa tiers each need the KV length rounded up to their tile
    to fit the cache, so on the 7900 XTX the prefixes long enough for those
    tiers (64 prefill rows or more) fall back to the split-K or scalar
    attention, while the integrated GPU (no coopmat) runs `attn_nc_fa` for them.
    The two GPUs therefore run different prefill attention in this test, and the
    flash prefill with its padded dequant scratch is exercised by no KV-format
    test. Established by reading the gates; which of split-K or scalar runs was
    not instrumented.
  - **Multi-step decode is covered only by text.** With `logits_out` set, the
    chained decode is off and each forward runs exactly one decode step, so the
    replay tape advancing over many steps, and decode reading rows written by
    earlier decode steps, are reached only by the q8 test's
    `generate_vulkan_session` text check.
  - **Every quantised format sits on V except q8_0.** No low-bit, iq4_nl or
    turbo K is quantised and no coupled low-bit K==V pair runs, so the
    `flash_dequant` path and the opt-in inline decode (`kv.inline_decode`) are
    never reached.
  - **Only the last row of each prefix is scored**, so the batched prefill's
    attention is checked only through what it writes into later layers' cache,
    not row by row.
- **Reported, not re-read:** `metal_kv_scratch_paths_are_coherent` pins one hash
  for eight KV formats with no f16 control; `mtp_head_trunk_acceptance_rate`
  prints the rate and asserts nothing about it (its model is not cached); no
  Metal parity test names `Op::CopyStrided`, `MulVec`, `Softmax`, `TopkMask` or
  `RmsNormAdd`. Metal's own `mla_parity` was not checked for the
  identical-K-rows weakness the infr-llama one had.
- **Hygiene, reported:** `test_serial_lock` and `gpu_serial_lock` are in-process
  mutexes, which do nothing under nextest's process-per-test model if the
  ignored GPU tests are ever run that way; the SIMD tier tests cover only the
  tiers the runner's CPU has (see B3).
- The CPU KV check adds about a tenth to the `cpu_backend` golden run on the dev
  machine (60 s against 55 s, the later figure taken at load average 10–16, the
  earlier at 1.3 — not a clean comparison). Read the `cpu-goldens` job time
  after it lands.

### B142 — none of this review's bugs has a test that would catch it (2026-11-11)

The test reviewer was asked, for six of the findings above, whether an existing
test would fail. All six answers were no; B116, B129 and B130 have since been
fixed with tests, as have B122 and B123, and the remaining one is:

- B125 (Metal sampling on a llama-family model): the sampling test uses Qwen3
  and compares Metal with Metal; the Llama test is greedy; neither runs in CI.

This is the reviewer's answer from reading the tests, not re-checked. It is the
test to write first when the entry is picked up.

### B143 — the macOS `glslc` install is retried but not cached (2026-11-12)

`.github/actions/install-glslc` now retries its install on every platform, and
on Linux and Windows it also keeps what it installed in the Actions cache (the
`.deb` files; `glslc.exe` copied out of the Vulkan SDK), keyed on the runner
image version, so a warm run needs no package feed. That followed the 2026-11-11
Ubuntu mirror outage, which failed every Linux job of three runs in a row.

macOS has the retry only. `brew install shaderc` still fetches Homebrew's
formula index even when the bottle is on disk, so caching the bottle does not
make the install offline, and caching the installed keg (`shaderc` plus the
`glslang` and `spirv-tools` it depends on) and relinking it was not tried. A
Homebrew or GitHub Packages outage longer than the retry window still fails the
macOS jobs, and through them a release.

Not verified: the two fallback paths (feed down with an older cache entry
present; exact hit whose cached copy fails to install). Nothing in CI can take a
feed down, so they have only been read, not run.

### B144 — device-limit refusals are tested through overrides, not on such a device (2026-11-12)

The Vulkan refusals for a device with smaller limits than this box's are tested
by playing that device on one test thread: `TEST_KERNEL_LIMITS`
(`VulkanBackend::kernel_limits`, read by the kernel build and by
`Recorder::rmsnorm`'s wide-vs-narrow choice) and `VKB_RANGE_CAP` (the
`maxStorageBufferRange` `Recorder::vkb` holds a sub-tensor bind to). The tests —
`a_workgroup_past_the_device_limit_is_refused_by_name`,
`rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device`,
`a_refused_kernel_does_not_poison_the_kernel_cache`,
`vkb_refuses_a_sub_tensor_past_the_storage_range` — run on both GPUs here. What
they cannot show:

- That a real driver reporting those limits fills them the way the overrides do.
  No device with limits below desktop drivers' is available.
- Anything the overrides do not reach: the process-global
  `max_storage_buffer_range` used by `check_bindable_size` has its own
  `TEST_BIND_LIMIT`, and the subgroup-size rule in B-HWDET-LIMITS is not
  modelled at all.
- A kernel refused at build still panics (the kernel cache is infallible until
  B98 threads a `Result` through); only the lock is released first.

### B-EXPERT-GRID-Z — the batched-MoE expert GEMM grid is refused past the x limit, not split (2026-11-25)

Plan 13 S9 split the dense tiled GEMMs without matrix units past the workgroup
limit (`dispatch_wide`). The batched-MoE expert GEMMs (`matmul_mmq_experts`,
`matmul_mmq_experts_paged`) put the expert id on `gl_WorkGroupID.y`, so that
split cannot apply; their x count is refused by name instead, against the limit
the device reports (`caps::KernelLimits::workgroup_count_x`, read by
`Recorder::expert_grid_x_or_refuse`; predicate `expert_grid_x`): the dispatch is
not recorded, the open command buffer is never submitted, and finishing the
recorder returns the error. Both RADV devices here report 4,294,967,295, so the
refusal can only fire on a device with a lower limit (Intel ANV reports the
spec's 65,535). The refusal has run on both GPUs here only against a limit
played smaller through `TEST_KERNEL_LIMITS`
(`expert_grid_refusal_follows_the_device_limit`, resident twin only); the paged
twin shares the check but no test drives it, and no real driver at the limit has
been seen to refuse.

Arithmetic, not measured: the x count is `ceil(rows/bm) * (n/bn)` with `rows`
the chunk's token count. At the default chunk (1024 rows) it needs `n` past
131,008 columns on 32-row tiles (262,080 on 64-row tiles), which no shipped
expert width approaches. A Llama 4 Scout-shaped expert up projection (`n` =
8192, `k` = 5120, 16 experts with one used: `bm` = 64 and `bn` = 64 by the tile
rules in `matmul_mmq_experts`) passes the spec's 65,535 above 32,704 rows, so
only a user-set `INFR_UBATCH` that large reaches it, and only on such a device.

To lift it: put the extra rows on `.z` (the expert stays on `.y`) in the
`EXPERT_GRID` arm of every `native_gemm_mmq_*` shader, rebuilding the x tile as
`gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x`, with a matching 3-D
split in both recorders; the work splitter's `Split::WideGrid` cuts only a grid
of under two dimensions, so it would need a rule for this one. Test it as S9's
`nc_gemm_split_grid_matches_unsplit` does, through `WIDE_SPLIT_AT`.

### B-PINS-CLASS — what moving the device class into the pins left (2026-11-25)

Plan 13 S4 made the default prefill chunk a field of `seam::PlacementPins`, set
by `PlacementPins::for_caps` from the backend's `Capabilities`, and deleted
`infr_vulkan::device_class()`. Each Vulkan entry point enters a scope made for
its backend (`seam::enter_backend_scope`, or a session's own pins). Left:

- **The guards are debug-only, and the runner's is a class match, not a scope
  check.** `seam::debug_assert_pins_for` (the runner, every one-shot) only
  compares the pins' default chunk with the backend's class, so a Vulkan
  one-shot that forgot its scope passes on a discrete GPU, whose chunk is the
  fallback's; it then writes its placement pins into the process-wide
  `FALLBACK_PINS`, where the next unscoped call inherits them.
  `seam::debug_assert_scope_for` (placement, `generate_dense_vulkan_session`,
  the `SeamModel` fit helpers) requires a scope, but only on Vulkan-only
  functions. A release build checks neither. Requiring a scope on the CPU and
  Metal paths too would let the fallback go, at the cost of a scope at every
  CPU/Metal entry point and test.
- **One-shots no longer share pins across calls.** An unscoped Vulkan one-shot
  (`SeamModel::generate_dense_vulkan`, `generate_vulkan_ids`, the verify and
  forced runs, `greedy_tail_vulkan`, `bench_vulkan`, the MTP driver) used to
  read and write the process fallback, so a chunk or auto-q8 pinned by one call
  stuck for every later one in the process; each now gets fresh pins for its own
  backend. Traced in code, not measured on a model that pins.
- **Not run on the integrated GPU:** the MTP driver
  (`generate_mtp_spec_vulkan_timed_on`), `bench_vulkan`, the DiffusionGemma
  Vulkan session, `forced_run_vulkan` and `greedy_tail_vulkan` were changed but
  not exercised on Vulkan1 by the runs that verified the slice; the multi-device
  wrappers (`backend_chunk_scope`) were not changed beyond building their pins
  with `for_caps`.

### B146 — Vulkan lowering review, 2026-11-12: what was fixed, refused and left (2026-11-12)

A read of every `lower_op` arm outside attention and MoE, with the recorder
methods each calls and each shader's push block, bindings and indexing, found no
push-constant layout mismatch, no binding or write-tracking error and no
undersized scratch. Fixed from it: an F16 `Linear`+`Add` fused onto a float16
shader on a device without `shaderFloat16` (or under `INFR_NO_F16`); a panic
under `INFR_MMV_FUSE_QUANT=1` on any decode dtype but Q4_K / Q6_K and under
`INFR_NO_MMV_M4` on a fused decode (selection now asks the same table the
recorder dispatches from, `mmv_mrow_variant`); the rmsnorm family and
`deltanet_norm` on an unsplit grid; and a set of limits that were only
`debug_assert!`ed and are now errors from `lower_op` (DeltaNet key-head width,
`QkNormRope` head dim, `Sample` top-k range, Q8_0 `WriteKv` row width, the `Mla`
cache dtype). Left:

- **Refusals for shapes nothing emits today:** `QkNormRope` with both `x_stride`
  and `freq_factors`; a record-once `Rope` or interleaved `QkNormRope` writing K
  into a cache a sliding-window attention reads (those two kernels have no ring
  wrap); `Op::Copy` between dtypes other than identity and F32→F16. A same-dtype
  `Op::Copy` of a block-quantised dtype still sizes its bytes from
  `dense_bytes(1).unwrap_or(4)`, which is wrong; nothing emits it.
- Two tests hold by construction and prove little:
  `mmv_choice_offers_only_built_variants`' "offered ⇒ built" half, and the new
  gate-vs-table asserts for `native_mrow` / `native_gemm_fma` in `linear.rs`.
- **Not read by that pass:** the bodies of the native GEMV / mmv / GEMM kernels
  (dequant and indexing), `streamed_prefill_gemm` (since removed),
  `native_sg_choice` / `native_rm_choice`, the DeltaNet recurrence maths, the
  `mla.comp` body, and the `argmax_prob`, `quant_kv`, `store_kv_dense`,
  `quant_turbo` and `embed_gather` shader bodies.
- To measure in a quiet window: per-op decode time for `rmsnorm` /
  `rmsnorm_wide` and `deltanet_norm` after the added uniform branch.

### B-ATTN-TEMP — what `Op::AttnTemp` and the MLA magnitude left (2026-11-25)

Plan 13 S5 added `Op::AttnTemp` (CPU, Vulkan `attn_temp.comp`, Metal
`attn_temp_f32`), emitted on the MLA query for Mistral-Large-3's attention
temperature (`Config::attn_temp_scale`) once a batch reaches its
`temperature_length`; applies a DeepSeek MLA model's YaRN magnitude
(`Config::mla_rope_magnitude`) as an `Op::MulVec` on the MLA query and, on
deepseek32, the indexer query; and gives deepseek32 the reference's own YaRN
attention-factor rule (`config::yarn_mscale_ratio`).

- **The Metal kernel has only been compiled for `aarch64-apple-darwin`, never
  run.** `attn_temp_matches_the_reference_factor` in
  `infr-metal/tests/parity.rs` runs it in CI's macOS Metal job; the MSL source
  itself is compiled only at run time on a Mac. Nothing runs a Mistral-Large-3
  graph on Metal anywhere.
- **A graph holding `Op::AttnTemp` loses the decode replay** on Vulkan
  (`decode_refusal`, `NoDynKernel`) and on Metal (`replay_shape`,
  `static_walk_live_positions`), because the op's position is baked in. Those
  refusals can never fire for a decode: the record-once plan is built at
  position 0 with one row, and the runner emits no `Op::AttnTemp` there. So the
  runner keeps any model with a temperature off the replay plan itself
  (`replay_plan_covers_every_step`, tested by
  `a_temperature_keeps_decode_off_the_replay_plan`); the test bypass of
  `mirror_admits` does not lift it. Mistral-Large-3 lost nothing by it: its
  decode was already the per-token rebuild (`mirror_admits` excludes every
  `deepseek2` model, and both backends refuse `Op::Mla`), which bakes each
  step's position into the op. llama4 is capped before its temperature would
  emit. A `_dyn` build reading the position from the replay params, as
  `rope_f16_dyn` does, plus a plan that holds the op from position 0, would be
  needed once MLA (or llama4's f16 K write) could otherwise replay.
- **Not done: fold the decode temperature into `Op::Mla`'s scale.** For a
  single-row decode the factor is one scalar, so past the length it could
  multiply the MLA score scale instead of running an `Op::AttnTemp` dispatch,
  saving one dispatch per layer per token. Not measured.
- **Tensor parallelism refuses `Op::AttnTemp`** through the catch-all arm of
  `TensorParallelBackend`'s lowering in `infr-vulkan/src/tp.rs`. The op is a
  per-row scale, so a sharded input only needs its `n` divided by the world. A
  Mistral-Large-3 run under `INFR_TENSOR_PARALLEL` is refused before any
  lowering, as it was before this slice, by `dense_multi_gpu_guard` (it is MoE);
  a dense `deepseek2` file with a temperature (none is known) would now be
  refused at the `AttnTemp` op where it was refused at `Op::Mla`.
- **The expert-parallel and pipeline wrappers have not run `Op::AttnTemp`.**
  Both pass the op through unchanged (read); no test runs a Mistral-Large-3
  graph through `INFR_EXPERT_PARALLEL` or `INFR_PIPELINE`, though the expert-
  parallel path is the one a model of its size would take.
- **The llama.cpp oracle checks the temperature one row at a time only.** The
  oracle file's f32 expert banks have no batched MoE kernel, so every token
  there is a one-row graph. A chunk straddling the length is checked against
  that one-row path instead
  (`synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time`, CPU
  bit-exact; Vulkan at the default chunk too). Quantizing the oracle file's
  experts to Q8_0 so llama.cpp sees the batched chunk was tried and left: infr's
  CPU then missed llama.cpp by 2.08e-2 / 1.31e-2 / 7.5e-4 at 16 / 17 / 40 tokens
  (f32 KV, flash attention off), with the temperature off as far apart at 16
  tokens, so the gap is the expert activations' int8 rounding (infr's float
  reference backend was 4.3e-2 to 5.2e-2 away), not the temperature, and too
  wide to judge a row mapping (the per-head red moved the f32 oracle by 5.9e-3).
  Measured 2026-11-25.
- **No real Mistral-Large-3 file has been run.** The temperature is checked
  against llama.cpp only on the synthetic file
  (`synthetic_mistral_large3_cpu_matches_llama_cpp`); the real one is about
  675B.
- **The synthetic deepseek32 file does not load in llama.cpp** (`030ebb5`), so
  the deepseek32 YaRN rule is checked against the reference's formula in f64
  (`synthetic_deepseek32_yarn_rule_matches_the_reference`), not against the
  engine. With the MLA cache keys added (`attention.head_count_kv` 1,
  `key_length`, `value_length`) it fails `GGML_ASSERT(ggml_can_mul_mat(a, b))`;
  with the indexer widened to 64 it fails a view-size assert instead. Not
  investigated further.
- **The `deepseek2` rule without a multiplier rounds differently from the
  reference.** With YaRN and no `yarn_log_multiplier`, `llama-context.cpp` sets
  `yarn_attn_factor = get_mscale(f, 1) · (1 / (1 + 0.1·ln f))`, which infr's MLA
  score scale takes as exactly 1 (and the rope magnitude as `get_mscale(f, 1)`):
  equal for `f ≥ 1` up to the rounding of that product, but for a YaRN factor
  below 1 the reference's factor is `1 / (1 + 0.1·ln f)` and infr's is 1. Read,
  not run; no file declares YaRN without a multiplier or with a factor below 1.
- **llama.cpp's CPU flash-attention path rounds the query to f16**, which put it
  4e-3 (max logit difference) from infr on the synthetic Mistral-Large-3 file at
  an f32 KV cache; with `--flash-attn off` the two are 4e-6 apart (measured
  2026-11-25, `030ebb5`). An oracle fixture that should judge differences below
  that needs the flag, as `synthetic_mistral_large3_*` does.
- **The MLA magnitude gain rows are synthetic weights**
  (`mla_q_rope_gain_rows`), uploaded after the ones-vectors the same way. Not
  run with a magnitude other than 1: the pipeline and expert-parallel wrappers,
  and any real file (none has one).
- **`synthetic_deepseek2_mla_magnitude_without_a_multiplier_matches_the_reference`
  holds to `NO_MULTIPLIER_TOL` (2e-4) of the logit rms**, because moving the
  twin's gain by one f32 ulp moved that file's logits by up to 1.12e-4 of their
  rms (measured). The power-of-two cases agree to the bit.
- **Validation finding, pre-existing and not introduced here:** under
  `VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation`,
  `cargo test -p infr-vulkan --lib -- --include-ignored` reports
  `VUID-vkDestroyDevice-device-05137` (child objects alive at device destroy)
  once each in
  `recorder::tests::embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `moe_topk_refuses_above_the_expert_ceiling` and
  `moe_topk_refuses_groups_it_cannot_route`, on both GPUs. Each test makes a
  dispatch refuse with an error and drops its recorder without `finish` (read,
  likely the cause, not confirmed); this slice's diff leaves those tests and the
  methods they call untouched. Confirmed pre-existing 2026-11-25: a detached
  worktree of `824c5989` (before the `quant_q8.experts_hi` slice) reported the
  same error once in each of those three tests on the integrated GPU. Not fixed.

### B-PP-SLOW-RUNS — a run started right after another paged its experts (2026-11-25)

**Kind:** fixed 2026-12-02 — plan 14 is complete (the bounded start-up re-read,
the placement label, promotion at safe points, and the pager drop that restores
decode replay). Kept as the record of the mechanism the code comments cite:
`vram_info` reports `heapBudget - heapUsage`, which keeps counting a process
that has just exited until the driver releases its buffers, so a first-load read
within ~150 ms of another infr exiting could page every expert layer for the
run's whole life or refuse it outright; on a 24 GiB card, paging every layer of
Qwen3-30B-A3B costs 59% of decode (88.4 against 217.9 t/s), which is why the
promotion path exists. `amdgpu.lockup_timeout` is 2000 ms by default on the
compute ring here, which is what `submit.budget_ms`'s 500 ms assumes.

### B-MOE-EXPERT-TILE — batched expert GEMMs take only whole 64-column tiles (2026-11-25)

**Kind:** what the fix for the synthetic deepseek2 Q8_0 NaN left, and what it
measured on the way.

The batched `MoeFfn` arms' expert GEMMs (`Recorder::matmul_mmq_experts` and
`matmul_mmq_experts_paged`, every `native_gemm_mmq_*` EXPERT_GRID build) cover
`n` in whole `MOE_EXPERT_GEMM_TILE_N` tiles (`tilesN = n / BN` in the shaders,
`expert_grid_x` on the host). An `n_ff_exp` of 32 got no workgroups and 96 lost
its last 32 columns, so the synthetic deepseek2 file with Q8_0 banks
(`n_ff_exp` 32) prefilled to NaN from the first chunk past `moe.small_m`. The
fix sends such a width to the small-m id-GEMV arm
(`infr_core::tensor::moe_expert_gemm_widths_ok`, read by both adapter arms),
makes `expert_grid_x_or_refuse` refuse it by name, and caps the model's Vulkan
prefill chunk at `MOE_SMALL_M_CHUNK_CAP` through the placement pins
(`moe_small_m_chunk_cap`, read by `ubatch_rows`). Left:

- **Kernel tail support was not written.** The other fix is a column guard in
  every `native_gemm_mmq_*` shader: `tilesN` rounded up, the weight-column index
  clamped to `n - 1` in the staging loops (the last expert's overread would
  otherwise leave the bank), and the store skipped past `n`; the host grid would
  use `n.div_ceil(bn)`. Declined for now because it changes the SPIR-V of every
  shape that is already right (a `min` per staged column and a compare per
  store, unmeasured) to serve shapes no known shipped file has; the gate costs
  aligned shapes nothing (one host-side branch). With it, such a model would
  also get its full prefill chunk back.
- **The small-m recorders are not under the work-bounded submit splitter.**
  `linear_native_id_multi`, `linear_native_id_multi_at` and
  `linear_native_id_multi_paged` dispatch through `dispatch_wide` and never call
  `work_next`/`tag_gemm` (read in `recorder.rs`, not run), so a small-m chunk's
  cost is bounded only by the chunk height, which is why the capped model above
  relies on the chunk cap rather than on the splitter.
- **A device without `caps.i8_dot` runs every MoE model's prefill on the small-m
  arm at full chunk height.** The resident and paged batched arms both require
  `i8_dot`, and nothing caps the chunk for that case, so the watchdog exposure
  `moe_small_m_threshold`'s doc records (a 1024-row chunk through that arm hung
  the GPU) applies there to every MoE model, not just narrow ones. Read from
  `adapter.rs` and the seam's chunk funnel; not run (no such device here).
  `moe_small_m_chunk_cap` could take the device's `i8_dot` as a second reason to
  cap.
- **The capped path was run at toy sizes only.** `moe_batched_ffn_widths.rs` and
  the synthetic deepseek2 tests (prompts to 198 tokens, three capped chunks and
  a partial one, and the paged arm) cover it; no real-sized model with such a
  width exists here to time or to check against the watchdog.
- **Vulkan's small-m arm is up to 9.5e-2 of the logit RMS from the CPU on the
  Q8_0-banked synthetic deepseek2 file** (`n_ff_exp` 32, prompts 1 to 66, both
  GPUs), against 7.2e-2 for the batched arm at `n_ff_exp` 64. The op-level test
  holds the small-m arm to `SMALL_M_MAX_REL` (1e-4 of the RMS) against an f64
  reference with f32 activations, and it measured about 1e-6 there, so the gap
  is presumably the CPU's int8 activation rounding compounding over two MoE
  layers; not checked against the CPU's `reference()` mode.
- **Validation layers do not see this class.** The pre-fix repro ran clean under
  `VK_LAYER_KHRONOS_validation` on the discrete GPU: a zero-workgroup dispatch
  is legal and an uninitialised read is not flagged. GPU-assisted validation was
  not tried. The debug build's `alloc_uninit` poison (0xFF, NaN as f32) is what
  made the symptom a deterministic NaN.
- **Routing near-ties look like kernel errors on unbiased synthetic files.** A
  sweep of the deepseek2 file with flat routing and no `exp_probs_b` showed
  isolated prompt lengths 1.1 to 2.4 RMS away from the CPU on Vulkan (both arms,
  Q8_0/Q5_0/Q4_K banks), with neighbours at 2e-2 to 7e-2; consistent with a
  routing flip, not verified. The tests use `FORCE_BIAS` or a routing margin.

### B-MLA-KV-SHIFT — a KV shift re-ropes cached K with the magnitude (2026-11-25)

**Kind:** finding read from the reference, not verified by a run.

llama.cpp's KV shift (`build_rope_shift` in `llama-kv-cache.cpp`) re-ropes the
cached K with `ggml_rope_ext(…, yarn_ext_factor, yarn_attn_factor, …)`, so it
puts the YaRN magnitude on the cached rotary half again. infr caches an MLA
`k_pe` without the magnitude and puts `m²` on the query instead
(`mla_q_rope_gain`), so a shift ported from the reference would have to leave
the magnitude out (or account for it) to stay equal. It matters only if infr
ever shifts an MLA cache of a file whose magnitude is not 1; infr has no KV
shift today and no published file has such a magnitude.

### B147 — seam emitters against llama.cpp, 2026-11-12: fixed, capped, refused and left (2026-11-12)

Every graph emitter in `seam/runner.rs` was compared op by op with its llama.cpp
builder (checkout `57291f2`). DeltaNet, the DeepSeek MLA and V4 ratio-0 paths
and MoE routing for every MoE arch match. Fixed from it: `rope_freqs.weight` is
applied for the llama and llama4 archs on every rope path (it was gemma4-only,
so Llama 3.1+ and Llama 4 rotated a large share of their rotary pairs too fast);
the strided DeltaNet path (`deltanet_strided.comp` wrote its output at an input
offset, and the emitter enabled the mode on backends that do not implement it);
slot `fork` / `seed_from` reading the wrong prefill-chunk height;
tensor-parallel classifying q/k/v biases as weights. Capped or refused instead
of implemented:

- **Llama 4 is capped at `Config::faithful_ctx_limit()`** (one token short of
  its attention chunk). Past it the reference uses chunked attention
  (`LLAMA_SWA_TYPE_CHUNKED`) and a position-dependent temperature on the NoPE
  layers; the mask needs a new attention-mask kind in the CPU, Vulkan and Metal
  kernels. Implementing both lifts the cap (plan 13 S6).
- **A `.scale` tensor the reference applies and infr does not is refused at
  load** (`applied_weight_scales`, one row per llama.cpp builder; scales the
  builder ignores load as before). This is the NVFP4 / ModelOpt case. Applying
  the scales would lift the refusal. The diffusion-gemma row copies gemma4's:
  the checkout has no builder for it.
- A qwen35 file whose `attention.recurrent_layers` is not the periodic layout is
  refused; no converter writes one.

Left, confirmed by reading and not changed:

- **`dsv4_plan.rs` is dead code and diverges from the reference** (no HCA dummy
  block when none completes; `n_kv` not padded to a multiple of 256). Part of
  the V4 compressed-tier feature.
- The runner's prefill chunk height still reads the live `ubatch_rows(ec)` where
  the ring uses the slot's recorded value; they agree on every entry found, and
  `.min(recorded)` would make the bound hold regardless.
- Numerically negligible differences: the DeltaNet L2 norm's epsilon form, and
  the MoE renormalisation clamp.
- For a llama4 file with `sliding_window == 0` llama.cpp makes the last layer
  NoPE and then asserts; infr ropes every layer. No known file.
- Not read by that pass: the DiffusionGemma emitters against an actual reference
  (the fork checkout is absent).

### B148 — multi-GPU wrappers and shader bodies, 2026-11-12: fixed, refused and left (2026-11-12)

`tp.rs`, `tp_allreduce.rs`, `tp_sem.rs`, `p2p.rs`, `ep.rs`, `pipeline.rs`,
`linear.rs`, `vkext.rs` and the non-test part of `caps.rs` were read in full for
the first time, and every in-shader weight decoder was compared with
`ggml-quants.c` (all match; the i-quant grids and sign tables were compared by
script). Fixed: the in-graph sampler could evict a value above the threshold
when keys tied at the k-th place (`sample_topk.comp` now takes the strictly
greater keys first and breaks ties by lowest index); `attn_partial.comp`'s
shared array overflowed for a DiffusionGemma canvas past a few thousand keys
(the chunk is capped at `ATTN_PARTIAL_MAX_CHUNK`, and the rows-batched kernel at
its own bound); `embed_gather` wrapped its u32 byte offsets before its element
count on very large tables; `moe_topk.comp`'s group arrays had no host bound;
the multi-GPU wrappers reported rank 0's capabilities, so an integrated GPU
behind a discrete one got the discrete prefill chunk; `p2p_import` did not check
the importer's size requirement. Refused or left:

- **Expert-parallel refuses gemma4moe (the dual-FFN MoE).** Its dense-branch
  output is written before the MoE cut and read after it as scratch, which each
  segment zero-fills, so it read as zero (seen on one GPU: the result differed
  from single-device by more than 1); and its per-expert down-scale table is
  indexed by global expert id while the band remap makes ids rank-local, wrong
  on every rank but the first (read, not run: a one-rank world has only rank 0).
  To support it: carry `d_out` across the cut and split the scale table by band.
  `multi::refuse_scratch_across_cuts` now refuses any such crossing in EP, TP
  and pipeline by name; it treats a partial write (`dst_off`) as a full one, so
  it can miss a refusal, never invent one. Not run against a real qwen3moe EP
  graph (the model is not cached); read to pass.
- **Expert-parallel refuses a graph ending in `MoeFfn`.** With several MoE
  layers and a trailing one the last partial was never all-reduced.
- **Needs a decision — a lost GPU hangs the semaphore all-reduce.**
  `tp_queue_wait_idle` has no timeout. A timed wait is small, but on timeout the
  healthy ranks' gather command buffers stay pending on a semaphore that will
  never be signalled, and teardown hangs anyway. Options: host-signal the
  imported timeline semaphores to release the waiters, or give up the
  zero-host-stall property.
- Pipeline refuses a second KV set (a `fork`, the MTP checkpoint) when the world
  has more than one device: an allocation cannot say which layer it belongs to.
- `INFR_F8_COOPMAT`'s GEMM casts dequantised weights to E4M3 unscaled, so most
  weights land in the format's subnormal range. It is opt-in, never validated on
  hardware, and now says so in a warning; a per-column scale undone in the
  epilogue would fix it.
- Eleven shader variants are built and never selected (`attn_partial_mrows`
  base, several `native_mmv_mw_*_sg16`), so subgroup-16 devices fall back for
  those shapes. Performance only.
- Suspected, read only: `tp_record_copies` has no barrier between the previous
  submit's compute write and the copy that reads it (it relies on the host-side
  wait); TP's `Op::Add` marks its output replicated even when an input is split.
- **Kernel families with no host-parity test:** the int8-activation arms of
  `native_mmv.comp` / `native_mmv_mrow.comp` for Q4_K, Q6_K and IQ4_XS; the
  `f8cm` GEMM; turbo quant / dequant on the GPU against `turbo.rs`; `quant_kv`
  against a host quantiser; `lightning_indexer`; `moe_topk` grouping.
- To measure in a quiet window: the sampler's added single-lane sort per stage-1
  workgroup (estimated at microseconds per token, not measured).
- `build.rs`'s list was checked by script (no duplicate output, no missing
  source, every referenced variant built), not read entry by entry.

### B149 — CLI, hub, chat templates and platform crate, 2026-11-12: fixed and left (2026-11-12)

`infr-cli`, `infr-hub`, `infr-chat` (outside `stream.rs` / `tools.rs`) and
`infr-plat` were read in full (production code; not their tests). Fixed: a
GGUF's chat template could panic the process (`strftime_now` with an unknown
specifier) or request an unbounded allocation through a helper's width argument;
tool-call ids never reached the template; a same-host redirect without a digest
header skipped sha256 verification; a download was renamed into place without
being synced, and an existing blob was trusted whatever its size; two concurrent
pulls of one model failed at the link step; the cache did not work without
symlinks; a backslash in a repo id escaped the cache on Windows;
`generation_config.json` was never found for a GGUF in a subdirectory;
`infr compare` did not pass its config to its children; `infr multi` ignored
`INFR_CTX`. Left:

- **A hostile chat template can still exhaust memory.** Widths passed to helpers
  are bounded (`TEMPLATE_WIDTH_MAX`; one `format` call's total padding by
  `FORMAT_NUMBER_MAX`), but string repetition (`"x" * n`), list repetition and
  repeated `~` / `+` doubling are evaluated by minijinja's own operators
  (`ops::mul`, `ops::string_concat`, `ops::add`), which have no size check, and
  minijinja 2.21 offers no hook: no operator override, no size or memory limit,
  and fuel charges one unit per instruction however much it allocates. A
  template is input from a downloaded file. Closing this needs an upstream
  feature or a different engine.
- **Client-minted tool-call ids are passed through unchanged.** infr now mints
  nine-character alphanumeric ids (the only shape Mistral's template accepts),
  but an id a client made itself (`call_…` from another provider) still fails
  that template; vLLM normalises those and infr does not.
- **A copy is recognised as a blob only by size.** On a filesystem with neither
  symlinks nor hard links the snapshot holds copies, which doubles disk use per
  model (logged once) and means an up-to-date pull whose HEAD cannot be answered
  fails rather than keeping the file.
- **Repo ids:** `a--b/c` and `a/b--c` map to the same cache directory, since the
  cache folds `/` to `--`. Whether Hugging Face forbids `--` in a name was not
  checked (`huggingface_hub` is not installed on the dev machine).
- Temp files left by OTHER processes that crashed between link and rename are
  not swept; with the copy fallback one is model-sized.
- A hostile hub that misreports a file's size can force a re-download on every
  pull (the replacement only lands after its sha256 checks out).
- **Run on Windows 11 on 2026-11-13** (and by CI's `windows-2025` test job): the
  `MoveFileExW` commit, the symlink → hard link → copy fallback (the refusals
  are injected, so the hard-link and copy arms run even where symlinks work) and
  file identity by volume serial and file index. The run found the commit
  refusing a memory-mapped destination (fixed; see B75). **Not run:** a real
  power loss, or a filesystem that refuses a directory sync.
- **Tests that did not test.** Two dozen model-gated tests in
  `tests/cpu_backend.rs` returned early and counted as passed in every CI job;
  they are `#[ignore = "needs …"]` now, so that job runs the tests whose model
  it has and reports the rest as ignored. The CPU `decode_parity` sweeps use the
  decoder the kernels share, so they prove the GEMV path and cannot see a decode
  bug: `infr-gguf` gained known-answer tests for Q8_0, Q3_K, Q4_K, Q5_K and Q6_K
  transcribed from `ggml-quants.c`. Of the `cpu_golden_qwen3_quant_*` tests, CI
  runs only the Q4_K_M one. Still open from the test read: several Metal
  attention parity tests use a tolerance about as wide as one key's
  contribution, so they cannot catch an off-by-one mask; `pcache.rs`'s
  round-trip test returns before any assertion on a device without binary
  archives; the Metal `*_probe` and `*_wall` tests assert nothing and run in CI
  under `--include-ignored`.

### B150 — Metal shaders and tests, 2026-11-12: fixed on Linux, first run in CI (2026-11-12)

The Metal `.metal` sources and tests were read against their Vulkan and CPU
counterparts, and the fixes were written on Linux: cross-linted for
`aarch64-apple-darwin`, with the decision logic in `src/policy.rs` unit-tested
on any OS, and first compiled and run by the macOS CI jobs. Fixed: `moe_topk`
used an unclamped winner index when no router logit was finite; the flash
attention kernels read whole key blocks past the newest key with nothing
guaranteeing those rows exist (the kernel is now chosen only when they do —
`policy::select_attention` — and Metal KV caches are padded to
`policy::KV_ROW_ALIGN` rows through `Backend::kv_row_align`, so an ordinary
prefill still takes flash); the Q4_0 / Q5_0 KV writers chose the block scale
differently from the CPU on a tie; `argmax_f32` broke ties by lane; the two-row
Q4_K / Q6_K GEMV bodies read a weight row past the bank for an odd output width;
`pcache_blob::encode` wrote blobs its own `decode` rejects. Left:

- **Vulkan's `quant_kv.comp` still breaks a ±max tie toward `vmax`** for Q4_0
  and Q5_0, where the CPU, Metal and ggml's `quantize_row_q4_0_ref` take the
  first element of largest magnitude. Exact ties are rare in real activations.
- **The MTP head's KV cache is not padded** (`mtp/mod.rs` allocates it
  directly), so on Metal its multi-row attention near the cache end takes a
  slower exact kernel. MTP is parked.
- **No test observes which attention kernel a real device takes.** The decision
  function is tested on Linux; the device's choice end to end is not.
- `linear_q4k_mr` / `linear_q6k_mr` in `linear.metal` are dispatched by nothing
  (multi-row K-quants use the `_mrv` kernels); delete them.
- `device_token` is injective only up to ASCII case. Two device names differing
  by case share a cache file and rebuild it for each other; they never load each
  other's pipelines, because the stored key holds the name verbatim.
- The mask-sensitivity check `kvquant_newest_key_is_attended` relies on a margin
  that was estimated, not measured, for the lossiest format.
- **In the macOS test job the bandwidth benches are most of the test time**
  (`gemv_bw` about 48 s of about 81 s summed in run 43212953975). They assert
  nothing and run because the job passes `--include-ignored`. They also fail the
  job: on 2026-11-13 run 43369452255 failed once in `f16_native_probe`
  (`crates/infr-metal/tests/gemv_bw.rs`) with "dequant-cached f32 weight would
  exceed the GPU working set: 4.64 GiB allocated + 0.28 GiB … > 4.67 GiB
  budget", and passed on a re-run with no code change (the same failure, at 4.54
  GiB allocated, on 2026-11-25, passing on the next push), so the probe's memory
  use depends on the runner it lands on. The allocation total suggests buffers
  accumulating across the probes in that test binary (not verified). The fix is
  to stop running assert-nothing probes in the CI test job, or to bound their
  allocations.
- Not read by any pass: `kv_cache.metal`'s first f16 / f32 writers, the
  `topk_mask` and lightning-indexer tail of `attention.metal`, the rest of
  `elementwise_norms.metal`, most of `tests/parity.rs`, and
  `tests/kernel_names.rs`.

### B151 — MTP as parked: what un-parking it would hit first (2026-11-12)

`mtp_enabled()` returns `false` and every production entry point goes through it
(read 2026-11-12); `tests/cpu_backend.rs` still calls the public API. Found by
reading `mtp/`:

- **The MTP branch drops the `RequestCtx`.** `chat/{cpu,vulkan,metal}.rs` call
  the speculative generators without `req`, and `generate_mtp_spec_core` has no
  parameter for it — so abort (the stop-sequence latch), cancel (deadline,
  client hang-up), the `StepGate` baton and per-request sampling would all be
  lost. First bug on re-enable.
- **It cannot give output identical to plain decode** beyond the documented int8
  noise: candidates are computed at `m > 1` where decode uses `m = 1`; a qwen35
  rollback re-prefills committed rows at another batch size; and at `temp > 0`
  `spec_accept_stochastic` preserves the distribution but consumes the RNG in
  another order, so a seed gives different text.
- It reports `natural_stop: false` always; a snapshot failure aborts the whole
  generation where the decode loop degrades; its context is sized with no
  `reply_budget` or trained-context clamp; and `mtp_restore_delta`'s callers
  leave `cached` / `written_end` unchanged when a restore fails part-way
  (harmless today: the state is a local dropped on the error).
- Not read: `build_mtp_graph`, `build_mtp_draft_chain_graph`,
  `upload_mtp_head_bufs`, `load_mtp_head`.

### B152 — smaller findings from the 2026-11-12 CPU and seam reads (2026-11-12)

- **Dense Q5_0 on the CPU computes decode and prefill differently** (`m == 1`
  takes an f32 dot, `m > 1` the int8 `vec_dot_q5_0_32_batch`). Every other
  32-block format uses one kernel for both. The fix is one arm, and it moves the
  `cpu_golden_gemma3` hash: needs the owner's go-ahead to re-bless (same item as
  B125's Q5_0 bullet).
- **Suspected:** in `vulkan_moe_binder` a paged MoE layer whose expert bank does
  not arrive as `WBytes::Mmap` falls through to a full resident upload after the
  pager already budgeted for it. Not established whether any architecture hands
  over a non-mmap bank.
- **Suspected, low:** `turbo.rs` `quantize_block` stores `grp_norm / recon_norm`
  as f16, which overflows to infinity for a group whose L2 norm exceeds the f16
  range; and `dequant_prefix_orig` zero-fills when the length is not a multiple
  of its group (only a `debug_assert` on the write side).
- `pool.rs`: a panic payload whose own `Drop` panics would kill a worker and
  leave `run` spinning; `seq`, `cursor`, `done` and `n_tasks` share a cache line
  (B95).
- CPU kernels not compared with a reference: `turbo.rs` (llama.cpp's checkout
  has no counterpart).

### B153 — cargo 1.100's unused-dependency warnings (2026-11-13)

Rust 1.100 (local on the Windows box on 2026-11-13; CI was still on 1.99.1 the
day before) turned on `cargo::unused_dependencies`, and its clippy found
`needless_range_loop` and `duplicate_attributes` sites, fixed the same day.
These manifest warnings are left, since they do not fail `-D warnings`:

- `bytemuck` and `infr-prof` in `infr-core` are reported only by
  `cargo clippy -p infr-core`, not by a `--workspace` run, so their use
  presumably hangs on a feature another crate turns on (not checked).

### B154 — the 2026-11-13 Windows run: what executed, what did not (2026-11-13)

The 2026-11-12 fixes were written on Linux. They were run the next day on the
Windows 11 dev box (Ryzen 9 9950X3D, AMD proprietary driver) with
`INFR_DEV=Vulkan1`, the integrated RDNA2 GPU, single-threaded. All of it passed:

- `cargo nextest run --workspace` and `cargo clippy --workspace --all-targets`.
- `infr-vulkan`: the library tests and every test binary under `tests/` except
  the benches and probes (`attn_dsplit_probe`, `attn_ktile_probe`,
  `bandwidth_probe`, `decode_gemv_bw`, `gemm_bench`, `interconnect_probe`,
  `small_m_bench`, `moe_id_gemv_real_dims`), with `--include-ignored`.
- `infr-llama`: `seam_op_parity` and `synthetic_deepseek2` with
  `--include-ignored`, the library tests, and from `cpu_backend` the tests whose
  model is cached: `cpu_golden_qwen3`, `cpu_golden_gemma3`, `cpu_golden_qwen35`,
  `cpu_golden_qwen3_quants` (now `cpu_golden_qwen3_quant_*`; the rows whose file
  is cached), the `cpu_kv_*_coherent` tests, the CPU paging tests,
  `gpu_seam_golden_qwen3`, `gpu_seam_flash_matches_cpu`,
  `gpu_seam_kv_mainline_quants_coherent` and `gpu_seam_kv_q8_coherent` (since
  replaced by `gpu_seam_kv_formats_track_cpu` and `gpu_seam_kv_q8_tracks_cpu`),
  `gpu_seam_kv_reuse_matches_fresh`, `gpu_seam_matches_cpu_gemma3`,
  `gpu_seam_matches_cpu_qwen2`, `gpu_seam_multi_slot_prefix_sharing`,
  `h_tap_matches_lm_head`, `qwen35_trunk_unaffected`,
  `unified_qwen35_gpu_seam_matches_cpu` and `unified_qwen35_session_no_rewind`.

Notes and gaps:

- **The 7900 XTX was run afterwards, the same day** (`INFR_DEV=Vulkan0`): the
  same `infr-vulkan` selection passed (293 tests by the runners' own totals),
  and so did the `infr-llama` selection apart from
  `gpu_seam_kv_mainline_quants_coherent`, which was B75's known failure. The
  multi-GPU tests (`expert_parallel_*`, `tensor_parallel_*`,
  `pipeline_matches_single_device`, `two_models_two_devices_concurrent`) were
  included there and reported ok; whether each executed or returned early was
  not checked. The benches and probes were not run on it, and the parked `mtp_*`
  tests were not run on either GPU.
- Three `infr-vulkan` library tests open every enumerated device (`multi.rs`,
  `pipeline.rs` and `adapter.rs` call `VulkanBackend::new_on` per index), so a
  library-test run touches the discrete GPU whatever `INFR_DEV` says.
- **Every model-gated test whose model is not cached.** They print `skip:` and
  count as passed under `--include-ignored`. That includes
  `gpu_seam_matches_cpu_llama`: it wants the Q8_0 file and the box has
  Llama-3.2-1B in Q4_K_M only.
- No performance figure was taken; other work was running on the machine.

### B155 — Vulkan streamed prefill and the default decode GEMV, 2026-11-13 read (2026-11-13)

A read-only pass over the Vulkan code the coverage list had as unread
(`streamed_prefill_gemm`, since folded into `adapter::quant_linear`,
`native_sg_choice`, `native_rm_choice`, the `native_gemm_fma.comp` body, the mmq
shader headers). Nothing was built or run by it. The `native_gemv_rm_v2` finding
was re-read at its site afterwards; the rest is the reviewer's account.

- **Streamed quantised Linear routing: what is still unverified.** Since
  2026-11-15 resident and streamed quantised Linears share `quant_linear` (plan
  08 step 4), so the earlier divergences (`INFR_NO_GEMM_WARP`, the per-row GEMV
  at small m) are gone; the opt-in tiers a streamed slot skips are in B193.
  Verified on `Vulkan0` and `Vulkan1` by `tests/streamed_nc_gemm.rs`. Not
  verified: Intel Arc; a device without int8 dot (the fma arm only); a whole
  streamed model with bf16 weights. A non-coopmat grid past the x limit no
  longer leaves the tiled GEMM (plan 13 S9: it takes `dispatch_wide`'s split,
  covered by `nc_gemm_split_grid_matches_unsplit` at a lowered split point); no
  grid past the real limit has been dispatched on a GPU.
- **Correctness, conditional, confirmed by re-reading:
  `native_gemv_rm_v2.comp`'s `VARIANT_REG` sizes `reg_part` for subgroups of at
  least 16** (`THREADS / 16u` slots, written by `gl_SubgroupID`), and
  `Recorder::linear_native_rm_v2_at` builds it with `VulkanBackend::kernel`,
  which pins no subgroup size. `gemv.variant` defaults to `reg`, so this is the
  default single-row Q4_K decode GEMV. On a device whose default subgroup size
  is below 16 the write is out of bounds. No such device is known to pass
  backend init (which demands a pinnable 32), so this is a latent assumption,
  and the kernel also ignores `caps.sg_pref`. Building it with
  `kernel_sg(..., self.sgp())` changes the subgroup size the default decode
  kernel runs at on AMD, so it needs a decode measurement first.
- **Suspected, not established:** `native_rm_choice`'s doc says large GEMVs stay
  on RM=1, while `rm_maxout` defaults to `usize::MAX`; the RM kernel is
  described as bit-identical, so this is a performance question at most.
  `native_gemm_mmq_nvfp4.comp`'s `ue4m3` uses `exp2()`, which GLSL does not
  require to be exact.
- **Tests that cover no production code** (reviewer's account):
  `deltanet_shared_capacity_boundaries`, the `routing_rejects_*` tests and most
  of `integrated_routing_and_bank_layout` in `tests/gemm_bench.rs`;
  `selected_profile_invariants` and `required_timing_rejects_incomplete_samples`
  in `tests/moe_id_gemv_real_dims.rs`. Nothing unit-tests the decisions of
  `native_sg_choice` or `native_rm_choice`, and the recorder's ignored GPU tests
  that need f16 coopmat print `skip:` and pass on a device without it.
- Read with nothing found: `streamed_prefill_gemm` (since removed),
  `native_sg_choice`, `native_rm_choice`, the `native_gemm_fma.comp` body, and
  the header blocks of the mmq shaders (not diffed against a llama.cpp
  checkout). Not reached: `matmul_native_off`, `matmul_native_splitk`,
  `matmul_native_f16a`, `matmul_native_f32a`, `dispatch_gemv_chunked`, and the
  ignored GPU test bodies in `recorder.rs`.

### B156 — pager survey leftovers: MoE touch costs, test-only GPU pager surface, MoE DRAM policy (2026-11-13)

Findings of the 2026-11-13 pager survey (`docs/plan/06-pager-eviction.md`, "What
the survey found") that are not fixed, each re-read at its site on 2026-11-13;
what is inference is said.

- **Split-path ids are not deduplicated.** On a small-m `MoeFfn` with an absent
  expert, `execute_paged_moe` (`adapter.rs`) downloads the router's ids buffer
  and passes all `rows × n_used` entries to `stage_and_window` as they are. A
  repeated expert is a same-batch VRAM hit (`moe_tier_parity`'s
  `a_repeated_expert_is_staged_once` pins that it reaches the host tier once),
  but each repeat is still a `Pager::touch` and counts as a hit in
  `paging.stats`, so the hit rate on that path is inflated by repeats. Only rows
  above one can repeat an expert (one row's top-k is distinct — inferred from
  top-k, not checked in the router shader). Listed with the plan's small items.
- **A wholly resident layer's experts all rank as used, routed or not.** The
  cost is gone (`all_resident` and `touch_all_hits` are one call per layer and
  role: a block group in `Pager`, `pager::groups`), but the policy was kept on
  purpose: a group touch is defined as an MRU touch of every member in id order,
  and the recorded Qwen3-30B-A3B runs (18 GB and 4 GB/12 GB budgets) make
  identical eviction decisions before and after. So after a fast-path token
  every expert of the layer ranks above anything used earlier, in id order, and
  a miss that reaches such a layer takes its lowest-numbered expert, not its
  least-routed one. Ranking by routed use needs the routed ids on the host — the
  readback the fast path exists to avoid — or a usage record the GPU writes and
  the host reads later, off the critical path. Needs a decision, after a `sim`
  comparison on an almost-resident trace whether any other ranking misses less
  there; none was run.
- **The fast path still copies a LUT window per layer and role per token.**
  `lut_window` writes `n_expert` words into the tape (512 B per layer and role
  on Qwen3-30B-A3B) even when nothing in the layer moved. Considered and
  declined for now: reusing an earlier window would need a per-group residency
  generation plus knowing that the tape region still holds it — the tape cursor
  starts at zero for every `execute_static` call and resets at every
  `sync_stream`, so a window outlives neither. Not measured on its own.
- **`INFR_SUBMIT_DISPATCHES=0` does not stop the submit splitter arming, though
  its warning says it does.** The `ARMED` warning in `infr-vulkan`'s `lib.rs`
  tells the user to set it to 0 to disable splitting, but a cap of 0 is the
  never-split state the arming check starts from (`cur == 0` and a forward past
  `SUBMIT_DANGER_NS` arms it), so 0 changes nothing. Seen on 2026-11-13: a paged
  Qwen3-30B-A3B bench with the variable at 0 still reported `submit split/16`.
  Either the warning or the knob is wrong; no way to keep a dGPU from splitting
  exists today. Matters for measurements: whether the host's recording is on the
  critical path depends on it.
- **`GpuPager::ensure_resident` (test-only) does not roll back a failed
  upload.** `Pager::touch` admits the block before `vk.upload` and
  `copy_into_slot` run, and an error from either leaves it resident (and now
  counted in its group) with no bytes and no LUT entry. The production paths go
  through `fill_or_roll_back`; only the paged-kernel parity fixtures call this.
- **`HostPager::fill` clones the block descriptor on every call.** The first
  thing its loop does under the lock is `inner.descs.get(&id).cloned()`, a heap
  copy of the extent list, before the resident check — so hits pay it too.
  `fill` serves the dense host tier and the arena-less (unified-memory) MoE
  tier. Listed with the plan's small items.
- **Test-only GPU pager surface: `GpuPager::ensure_resident`, `flush_lut`,
  `lut_buffer` and the device LUT.** No production path calls them (the MoE
  execution path reads the LUT tape), but they are how the paged-kernel parity
  binaries fill an arena: `grid_mmq_parity`, `moe_id_gemv_new_formats_parity`,
  `moe_mmq_fp4_parity`, `moe_mmq_q2_0_parity`, `nc_gemm_parity`,
  `pager_gemv_multi_parity`, `pager_gemv_parity`, `pager_mmq_parity`. Deleting
  them means porting each fixture to `touch_staged` under a recorder plus a tape
  window. Meanwhile every `GpuPager` allocates and seeds a device LUT of
  `n_blocks` words that production never reads, and `MoePagerSession::lut` has
  no caller at all.
- **The MoE DRAM tier sees only VRAM misses, and what that costs is not
  measured.** Experts that keep hitting in VRAM age out of DRAM. That frees DRAM
  for experts VRAM does not hold, but an expert hot for a long stretch and then
  evicted from VRAM may have left DRAM too, so its next miss reads the disk
  (`disk-streaming-plan.md` §3.6). Which misses less depends on the routing
  trace; the plan's two-tier simulator is the instrument. One data point, from
  `infr run` on Qwen3-30B-A3B-Q4_K_M (7900 XTX, `paging.cache=4g`,
  `paging.dram=1g`, greedy, 32 tokens): the host tier, smaller than VRAM there,
  had no hits at all. A DRAM tier smaller than the VRAM arena may buy nothing
  for MoE; whether auto-sizing should skip it in that case is open.
- **`disk-streaming-plan.md` §3.5 describes a fault-injecting in-memory
  `BlockIo` in `infr-testkit`; none exists.** The tests that inject read
  failures define their own (`hostpager.rs`'s `FakeIo`, `moe_tier_parity`'s
  `BankIo`, `dense_tier_parity`'s `FaultIo`). A shared one is worth building
  when a fourth copy would be needed.

### Review coverage as of 2026-11-12

Eight further read-only passes on 2026-11-12 went through what the earlier
reviews had listed as unread. Each pass reported its own coverage; none built or
ran anything. Their findings are B146–B152, each saying what was confirmed at
its site and what is a reviewer's inference. What has now been read in full,
beyond the 2026-11-11 list:

- **infr-vulkan:** every `lower_op` arm with the recorder methods it calls;
  `tp.rs`, `tp_allreduce.rs`, `tp_sem.rs`, `p2p.rs`, `ep.rs`, `pipeline.rs`,
  `linear.rs`, `vkext.rs`, the non-test part of `caps.rs`; the logic of
  `build.rs` (its several-hundred-entry build list was checked by script).
- **Shaders:** every in-shader weight decoder against `ggml-quants.c`; the mmq,
  i8cm / f8cm, MLA, lightning-indexer, MoE, DeltaNet, turbo, KV store / quant /
  dequant, sampler, softmax and layernorm bodies; the flash, partial, decode,
  nc_fa, ktile and `attn_kv` attention kernels.
- **infr-llama:** every graph emitter in `seam/runner.rs` against its llama.cpp
  builder; `seam/mod.rs`, `seam/model.rs`, `seam/sc.rs`, `seam/dsv4_plan.rs`,
  `qwen35.rs`; most of `mtp/`.
- **infr-cpu:** every kernel family in `kernels.rs` across its SIMD tiers
  against `ggml-quants.c`; `turbo.rs`; `pool.rs`.
- **infr-core:** `iquant_grids.rs` (compared with `ggml-common.h` by script,
  element by element) and `config/manifest.rs`.
- **infr-cli, infr-hub, infr-chat, infr-plat:** production code in full.
- **infr-metal:** `pcache_blob.rs`, `profile.rs`, `common.metal`, the weight
  decoders, the GEMV / GEMM bodies, the KV writers and dequant kernels, the
  attention kernels, the sampler stages, `moe.metal`, `rope_ffn.metal`,
  `embed_gather.metal`.

Still not read by any pass, stated as a gap:

- **Tests, mostly.** The test code was swept for specific patterns and partly
  read. Not read end to end: most of `infr-metal/tests/parity.rs` and
  `kernel_names.rs`; the non-ignored host tests in
  `infr-vulkan/tests/ gemm_bench.rs` and `moe_id_gemv_real_dims.rs`; most of
  `tests/synthetic_deepseek2.rs`; the bodies of the non-ignored `seam_op_parity`
  tests; the `#[cfg(test)]` modules of `seam/runner.rs`, `seam/weights.rs` and
  `recorder.rs`; `infr-hub/src/testhttp.rs`; `infr-plat`'s Windows-job native
  tests; the infr-server tests beyond a grep.
- **Vulkan:** `matmul_native_off`, `matmul_native_splitk`, `matmul_native_f16a`,
  `matmul_native_f32a` and `dispatch_gemv_chunked` (what this list named before
  was read on 2026-11-13; see B155).
- **Metal:** the first f16 / f32 writers in `kv_cache.metal`, the `topk_mask`
  and lightning-indexer tail of `attention.metal`, the rest of
  `elementwise_norms.metal`, the DeltaNet recurrence in `deltanet.metal`.
- **infr-llama:** the MTP graph builders and head loader; the DiffusionGemma
  emitters against an actual reference (the fork checkout is not on the dev
  machine).
- **References that could not be checked:** NVFP4, Q2_0 and the I2S layout in
  `infr-gguf` (no reference to hand); `turbo.rs` (llama.cpp has no counterpart);
  the 331 llama.cpp commits between the pin the docs name and the checkout
  (B-DSHW-PULL).
- **Nothing was run on:** an Intel or NVIDIA GPU, a multi-GPU world beyond
  opening one, or a Metal device outside CI. Windows was run on 2026-11-13; see
  B154 for what that covered.

### B157 — SmolLM3 decodes without the record-once replay (2026-11-13)

**Tag:** vulkan · metal · seam · performance

The replay gate in `generate_dense_backend`
(`crates/infr-llama/src/seam/runner.rs`) no longer carries correctness: after
compiling the position-0 decode plan the runner asks
`Backend::decode_replay_ready` and takes the per-token path on a "no", and the
graph is marked `Graph::replay_only`, which Vulkan, Metal and CPU refuse to run
in a way that would read its baked positions. The gate's `mirror_admits` terms
are now only a way to skip building a plan that would be refused. What is left:

- **SmolLM3 still decodes per token on Vulkan**, recording each token's graph
  statically (`gpu_seam_smollm3_decode_records_no_replay` asserts it records no
  replay). Seen on 2026-11-13 on a busy machine, not a measurement: 217 tok/s
  decode on Vulkan0 and 11 tok/s on Vulkan1 (`infr bench -p 0 -n 64`), against
  780 and 55 for Qwen3-0.6B. Closing it needs either a `_dyn` twin for the
  standalone f16→f16 `WriteKv` (the K write a NoPE layer makes) or a fuse that
  writes the cast K straight into the cache the way `plan_kv_write` does for
  rope → `WriteKv`. llama4's rope layers have the same need, for their L2-normed
  K. Then drop the `c.no_rope_step == 0` / `!c.llama4` gate terms.
- **Metal's answer is not run on Metal.** `decode_replay_ready` there is true
  when the tape replays the plan (`replay_capable`) or the static walk takes
  every position from the bound positions buffer
  (`policy::static_walk_live_positions` in `crates/infr-metal/src/policy.rs`, an
  exhaustive `match` over `Op` that is unit-tested on every OS through
  `crates/infr-metal/tests/policy.rs`). The rest (`static_walk_live`,
  `refuse_replay_only`, the `execute_graph` / `execute_graph_chain` checks) was
  cross-linted for `aarch64-apple-darwin` only; no Metal device has executed it.
  The predicate's per-op decisions were read off the walk's arms in `exec.rs`
  (`dynpos` overriding single-row `WriteKv` / `Attention`, `Rope` loading its
  positions per execute, `QkNormRope` reading the bound buffer), not observed on
  a device.

### B158 — chat-template renders: what still differs from Python Jinja2 and llama.cpp (2026-11-13)

**Tag:** chat · correctness

**The rule (decided 2026-11-13):** infr renders chat templates as Python's
Jinja2 does in the environment Hugging Face transformers builds for
`apply_chat_template` (`_cached_compile_jinja_template` in
`transformers/utils/chat_template_utils.py`: `ImmutableSandboxedEnvironment`,
`trim_blocks`, `lstrip_blocks`, `loopcontrols`, its own `tojson`), since that is
what a model was trained on. Where llama.cpp's engine departs from Python, infr
follows Python. The oracle is `crates/infr-chat/tests/fixtures/jinja2_text.py`
(Jinja2 3.1.6 on Python 3.15.2 here); its table of how each construct turns each
kind of value into text is checked row by row by `tests/jinja2_text.rs`, whose
`KNOWN_GAPS` holds every row infr does not match, each pinned to today's output.

**Real templates, checked 2026-11-13.** Each cached GGUF's template
(Qwen2.5-0.5B, Qwen3-0.6B / 1.7B / 30B-A3B, Qwen3.5-0.8B, gemma-3-1b,
Llama-3.2-1B, SmolLM3-3B, ERNIE-4.5-0.3B), nine conversations each (plain,
system, multi-turn with and without thinking, one and two tools, tool-call
history with none / bool / `1e-07` / `1e+16` / `1e+22` / nested arguments and
tool results), through the oracle and infr: all 81 match (three are refused by
both: Llama 3.2 with two tool calls, Gemma 3 on the tool role). The plain-chat
renders are byte-identical to infr 0.3.0's. The 74 templates in llama.cpp's
`models/templates` (at `5676dfbe0`), nine conversations with thinking on and off
(1332 renders, scratch-only: that directory's README gives provenance but no
licensing, so none is copied into this repo; re-run 2026-11-14 once the
`{% generation %}` tag was supported, `crates/infr-chat/src/generation.rs`):
1084 match, 178 are refused by both, 36 differ, 34 are refused by Python only,
none by infr only. Every non-match:

- **`~` on a float (26 of the 36 that differ):** GigaChat3 and GigaChat3.1
  (`' // default: ' ~ default`, `minimum` / `maximum`) and functionary v3.2
  (`' Default=' ~ default_value`, `Maximum=`, `Minimum=`) print a float default
  or bound with Rust's digits: Python `// default: 1e-06`, `// maximum: 1e+16`;
  infr `// default: 0.000001`, `// maximum: 10000000000000000.0`. A list default
  now matches (`crates/infr-chat/src/pyvalue.rs`).
- **functionary v3.1 and Markup (the other 10):** it writes
  `"Use the function '"|safe + name + …`. In Python a `Markup` (`|safe`) plus a
  plain string escapes the plain one even with autoescaping off, so the
  reference prompt reads `&lt;now&gt; &amp; &#39;later&#39; &#34;x&#34;` and the
  whole tool JSON is entity-escaped. minijinja concatenates a safe string
  plainly. Surprising, not fixed: no other checked template relies on it.
- **Python refuses, infr renders (34):** Cohere command-r-plus and Hermes 2 Pro
  / Hermes 3 tool-use iterate `tools` when it is none (Python raises; minijinja
  loops zero times, B170); llama.cpp's own `llama-cpp-deepseek-r1` passes a
  `map` generator to `tojson` (Python cannot serialize a generator; infr's
  `tojson` walks it).

What is left:

- **Known gaps against Python** (rows in `KNOWN_GAPS`):
  - `~` on a float: minijinja concatenates with its own `Display`
    (`ops::string_concat`), which has no hook, and a float cannot be wrapped the
    way the request's lists and dicts are, since it must stay a number. Outside
    `1e-4 <= |x| < 1e16` it comes out in fixed notation, `nan` as `NaN`, and a
    tie rounds up (Rust's `{}`). Reached by GigaChat3 / 3.1 and functionary v3.2
    (above). A list or dict the template builds itself (`'x' ~ [1, 'a']`) is
    also written JSON-style; no checked template does that.
  - minijinja has no tuple and no range type: `(1, 2)`, `dictsort`, `items` and
    `range(3)` print as lists.
  - A float in a `str.format` field with a spec but no type (`{:>20}`) gets
    minijinja's six-digit `%g`; only an argument that meets nothing but
    spec-less fields is converted first (`crates/infr-chat/src/pyformat.rs`).
  - `'%r' | format`, `'{!r}'` and `'{!s}'` are refused by minijinja's formatter.
  - An unassigned code point (Unicode category Cn) inside a container is written
    raw; Python escapes it (`is_printable` in `crates/infr-chat/src/pystr.rs`
    covers every other non-printable category, checked against every such
    character in Python's Unicode 17.0 table).
  - A list or dict the template builds (`tools.l | list`, a slice, `+`,
    `dict(...)`) is minijinja's own value: `~` writes it JSON-style
    (`["string", "null"]`), while the request's lists and dicts print as
    Python's. No checked template concatenates one.
  - `capitalize` upper-cases the first character where Python title-cases it:
    `'ß'` gives `SS` (Python `Ss`), `'ǆ'` gives `Ǆ` (Python `ǅ`). The standard
    library has no titlecase mapping, and a hand-written table was declined.
  - `is sequence`: minijinja's `map` gives a list (Python an iterator: false)
    and its slice a lazy iterable (Python a list: true), so those two answer the
    other way round. `reverse` matches.
  - minijinja's formatter applies some specs its own way: `'{:,}'.format(false)`
    gives `False` (Python formats the integer, `0`) and `'{:.3}'.format(5)`
    gives `5` (Python refuses a precision on an integer).
  - Deliberate limits: a value nested deeper than `tojson::NESTING_MAX` is
    refused where Python prints it, and minijinja refuses a string repeated past
    100,000,000 bytes (`MAX_REPEATED_STRING_LEN`).
- **llama.cpp departs from Python here, and infr follows Python** (from the same
  table, llama.cpp at `5676dfbe0`): bare `{{ none }}` and a list or dict printed
  bare come out empty or as concatenated items; `join` refuses non-strings;
  printf-style `| format` substitutes nothing (`'%s %s' | format(true, none)`
  prints `%s %s`); `none | default('d')` gives `d`; a float literal in exponent
  form (`1e16`) is refused; a small float prints as `0.0` in bare `{{ }}`,
  `join` and `str.format`; `1e16` prints `10000000000000000.0` bare; a string
  holding both quote kinds is repr'd in double quotes (Python: single quotes and
  `\'`), which shows in SmolLM3's `tool | string` for such a description.
- **`tojson` divergences kept on purpose.** Integers outside the signed 64-bit
  range: llama.cpp wraps them (`[18446744073709551615, 9223372036854775808]`
  prints `[-1, -9223372036854775808]`), infr prints the true values. The indent
  bound: `tojson(indent=2000)` renders in llama.cpp and is refused by infr
  (`TEMPLATE_WIDTH_MAX`, the guard against a template-sized allocation).
- **Tools and messages are passed as the request wrote them.** llama-server
  rebuilds each tool as `{type, function: {name, description, parameters}}`
  (`common_chat_tools_parse_oaicompat` then
  `common_chat_tools_to_json_oaicompat` in `common/chat.cpp`): other keys
  dropped, `description` filled with `""`, keys in that order. infr hands the
  request's `tools` to the template as they came, so a request with other keys
  or another key order prints a different tool block. Messages are built as
  `role, content, reasoning_content, name, tool_call_id, tool_calls` there and
  `role, content, tool_calls, tool_call_id, name` in `message_to_json`, which
  shows only in a template that `tojson`s a whole message (none of the cached
  ones). Read in the code, not rendered. A tool-call `arguments` string that is
  not JSON stays a string in infr (`parse_oai_tool_calls` in `infr-server`);
  llama.cpp refuses it for templates that take object arguments.
- **Variables.** infr always passes `tools` (null without tools) and
  `add_generation_prompt`; llama.cpp leaves `tools` out when there are none and
  `add_generation_prompt` out when false. Only Llama 3.2's template asks
  `tools is defined`, and it then sets `tools = none`, so it renders the same;
  rechecked by rendering a tool-less conversation with `tools` left out on the
  reference side through every cached template: all match.
- **Lexer edge cases, none copied.** Each was read in both lexers
  (`common/jinja/lexer.cpp`; minijinja 2.21.0 `src/compiler/lexer.rs`) and
  rendered through both engines. None is expected in a real chat template; every
  cached template starts with a tag and has no `\r`. Copying the first two would
  mean copying llama.cpp bugs.
  - **First text before the first tag.** llama.cpp's `lstrip_blocks` walk drops
    the template's first text when it reaches offset 0 over spaces or tabs, or
    when that text is a single character: `A{% if true %}B{% endif %}` and
    `A  {% if true %}B{% endif %}` render `B` there, `AB` and `A  B` in
    minijinja; `\n{% if true %}A{% endif %}` renders `A` there, `\nA` in
    minijinja.
  - **Unicode whitespace before a line-start tag.** minijinja strips it
    (`char::is_whitespace`); llama.cpp does not (byte-wise `isspace`):
    `A\n　{% if true %}B{% endif %}` renders `A\nB` in minijinja and keeps the
    U+3000 in llama.cpp.
  - **A lone `\r` line break.** llama.cpp turns `\r\n` and `\r` in the source
    into `\n` before lexing; minijinja keeps them and does not treat a lone `\r`
    as a line start for `lstrip_blocks`: `A\r  {% if true %}B{% endif %}`
    renders `A\nB` in llama.cpp and `A\r  B` in minijinja.
  - **`{%+` / `+%}`.** minijinja reads them (keep the whitespace at that tag);
    llama.cpp's lexer has no such case, and `test-chat-template` exited with no
    output on `{% if true +%}\nA{% endif %}` (minijinja: `\nA`).

### B159 — SmolLM3's tool definitions are dropped silently (2026-11-13)

**Tag:** chat · tools

`render_template` (`crates/infr-chat/src/template.rs`) passes tool definitions
as `tools`. SmolLM3's template reads `xml_tools` and `python_tools` and never
`tools`, so a request with tools renders exactly as one without them, and the
model is never told they exist. Nothing errors.

llama.cpp does the same: nothing in `common/` names `xml_tools` or
`python_tools`, and no specialized handler matches SmolLM3, so its own render of
a tools request (checked through `test-chat-template` with the common path) also
has no tool block. Mapping `tools` to `xml_tools` would therefore depart from
the reference, and is more than a variable:

- The template prints each tool with `tool | string`, Python's `str(dict)` in HF
  (single quotes). infr's `string` filter now writes that (B158), checked by
  rendering this template with `xml_tools` set to a tools list.
- The template has no `tool_calls` branch for assistant messages, so a replayed
  call is lost from history; tool results go through its `tool` role branch.
- Replies come as `<tool_call>{"name": …, "arguments": …}</tool_call>`, the
  Hermes shape `parse_hermes_tool_calls` reads; not run against SmolLM3 output.

Options: refuse tools for a template that names `xml_tools` but not `tools` (an
honest error), or build the mapping with those three pieces and a test against
an HF render.

### B160 — deepseek2 loader: what the reference-parity fixes did not reach (2026-11-13)

**Tag:** deepseek · config

`Config::from_gguf` now ignores `rope.scaling.yarn_beta_fast` / `_slow` for
`deepseek2` and `deepseek32`, picks sigmoid for an absent `expert_gating_func`
on GLM 4.7 Lite's shape, and refuses `deepseek32.expert_gating_func = 0`, as
llama.cpp's loaders do (for the last: llama.cpp keeps the 0 and `build_moe_ffn`
in `llama-graph.cpp` hits `GGML_ABORT` on it, so it cannot run such a file
either). Covered by config tests on synthetic fixtures only. No real `deepseek2`
GGUF is cached here, so none of it was run end to end. Left:

- **GLM 4.7 Lite files converted with MTP are refused at load.** llama.cpp's
  converter (`Glm4MoeLiteModel` in `conversion/glm.py`, arch `deepseek2`) writes
  `nextn_predict_layers` and counts those layers in `block_count` unless run
  with `--no-mtp` (or the HF config has no `num_nextn_predict_layers`). infr
  refuses `nextn_predict_layers` on `deepseek2` (only qwen35 and `deepseek32`
  handle the split), so only `--no-mtp` or older conversions reach the new
  gating rule. llama.cpp applies the rule to the trunk depth, loads the NextN
  layers with `TENSOR_SKIP` unless MTP is requested (`nextn_flags` in
  `llama-model.cpp`), and its text-generation graph runs only the trunk
  (`il < n_layer` in `deepseek2.cpp`). Supporting these files for plain
  generation therefore looks like what infr already does for `deepseek32`: split
  the trunk off and skip the NextN blocks. A small follow-up slice, not started;
  read in the code, not run.
- **YaRN betas in real files.** Converters do write them for `deepseek2` files:
  `set_mistral_config` (`conversion/mistral.py`, used by `MistralMoeModel` on
  arch `deepseek2`) writes the Mistral `yarn.beta` / `yarn.alpha`, and
  `TextModel.set_gguf_parameters` (`conversion/base.py`) writes HF
  `rope_scaling.beta_fast` / `beta_slow` when present. So files with non-default
  values plausibly exist, and infr now follows llama.cpp in ignoring them.
  Whether that matches the HF reference implementation of those models (which
  presumably uses the config's values) was not checked.

### B161 — the SmolLM3 golden runs nowhere by default, and its first case is a near tie (2026-11-13)

**Tag:** tests · ci

`cpu_golden_smollm3` (`crates/infr-llama/tests/cpu_backend.rs`) is `#[ignore]`d
because the `cpu-goldens` CI job downloads only Gemma 3 1B and Qwen3 0.6B. Its
two 32-token hashes were captured on Windows only; 32 is the length the other
goldens keep OS-stable, but no Linux run has confirmed it for this model. To run
it in CI: add `unsloth/SmolLM3-3B-GGUF` `SmolLM3-3B-Q4_K_M.gguf` (about 1.9 GB)
to that job's download list, bump its cache key and drop the `#[ignore]`; one
hash serves every platform (plan 11).

Against llama.cpp, measured 2026-11-13 on this Windows box, CPU, on identical
prompt ids (llama.cpp's own 39-token render, which infr's now matches byte for
byte): the ocean case matches for all 32 tokens. The France case matches for 7
tokens (`The capital of France is Paris.`); infr then ends the turn, and
`llama-completion` continues `Paris is a city known for …`. The 8th token is a
near tie between end-of-turn (128012) and ` Paris` (12366), and llama.cpp itself
picks differently depending on how it gets there:

| engine and path, over the same 46 ids                    | 128012 |  12366 | margin               |
| -------------------------------------------------------- | -----: | -----: | -------------------- |
| infr CPU prefill (raw logits)                            | 29.185 | 29.139 | end-of-turn by 0.047 |
| llama.cpp `llama-server` prefill (logprobs)              | −0.847 | −0.911 | end-of-turn by 0.064 |
| llama.cpp `llama-server` token-by-token decode (logprob) | −0.970 | −0.818 | ` Paris` by 0.152    |

A logprob difference is a logit difference, so the margins compare directly.
Third place is ` It` (1102) in every row, about 1 logit further down. infr's
decode path, the one the golden runs, was not dumped; it ends the turn. The infr
row came from `cpu_prefill_matches_llama_debug_dump` fed a hand-made token file
(`llama-debug` does not parse special tokens in `-p`) and an unrelated logits
file, so only its printed infr top-5 means anything, and that run fails the
test's comparison by construction. The golden is kept: the flip sits inside
llama.cpp's own prefill-versus-decode spread.

### B163 — whether `schedule` should close its small gap to Belady on a cyclic sweep (2026-11-13)

**Tag:** pager · policy · **Needs:** a decision, low priority

`Pager::schedule` keeps a stable resident prefix on a cyclic sweep:
`n_slots − 1` hits per pass. Belady's MIN rotates which blocks it keeps and does
a little better; in steady state the difference tends to
`(n_slots − 1)/(n_blocks − 1)` misses per pass (simulated with `pager::sim`:
0.3375 per pass at 10 blocks / 4 slots over 400 passes against 1/3, 0.1925 at 40
/ 8 against 0.1795; short runs carry an end effect of a few misses). The docs
and the test that used to call `schedule` Belady-optimal were corrected in the
pager-instruments slice (`schedule_cyclic_sweep_keeps_a_stable_prefix`).

Open: is the gap worth closing? On the recorded dense trace (Qwen3-1.7B,
`paging.cache=400m`, iGPU; `docs/plan/06-pager-eviction.md`, "Measurements")
Belady saves 0.5–5.8% of each pool's misses, the most on the pool with the most
slots (pool0: 2600 against 2449). A rotating policy would give up the stable
prefix's fixed slot assignment, which
`schedule_stable_prefix_keeps_its_slots_across_passes` pins, for at most that.
Not worth it unless a dense run is found where those uploads dominate.

### B165 — the slot-indexed pager: what step 2 left (2026-11-13)

**Tag:** pager · **Needs:** nothing; records

`infr_core::pager::Pager` now keeps its state by slot with recency as a linked
list (`docs/plan/06-pager-eviction.md`, step 2). Checked against the old
implementation, kept as `pager::reference`, by a differential test; what that
does not cover, and what was decided:

- **Behaviour that may surprise: the group-touch path's timing moves with code
  it does not run.** Resident decode with group touches measured 4.2–4.7 ns per
  group touch slower than `HEAD` with the first build of step 2 and 3–4 ns
  faster with the final one, which changed only the id hash's finish and a pin
  check on the miss path. Read a few nanoseconds per call on that path as code
  placement, not as a change, unless it holds across builds.
- **Considered and declined: a direct-index `id → slot` table.** Measured 1–4 ns
  per call faster than the FxHash map, but it sizes itself to the largest id
  named, and `BlockId` is opaque to the pager: a caller packing sparse ids would
  allocate up to 16 GiB. Worth revisiting only with a constructor that takes the
  id space (`trace::PoolInfo::n_blocks` already carries it for traced pools).
- **Considered and declined: batch-aware victim selection.** A batch of k
  cold-end misses walks past its own k earlier inserts, k²/2 steps; on the
  DeepSeek-scale generated prefill that is 66–127 ns per miss all in.
- **Behaviour that may surprise:** after a group touch the members' own list
  nodes stay where they were, stale, and are unlinked when a victim walk reaches
  them; a group's node is dropped once no member is left in its run. Neither
  changes an outcome (the differential test), but a debugger shows both.
- **Not verified:** the Vulkan pager parity tests and the paged MoE seam tests
  ran on the RX 7900 XTX only, not on the integrated GPU;
  `gpu_seam_paged_moe_matches_scout_oracle` passed in 0.018 s by returning at
  its `need_model!` check: no Llama-4-Scout file is in the local cache. The 18
  GB end-to-end configuration was not rerun. B164's anomaly (`infr-core`'s build
  of the old pager ran ~1.5× slower than the same source built alone) no longer
  reproduces with the new code; its cause was never identified.

### B166 — infr never adds a BOS outside the chat template, whatever `add_bos_token` says (2026-11-13)

**Tag:** chat · tokenizer · **Needs:** a decision on honouring `add_bos_token`

**The rule, read in the code:** nothing in infr reads
`tokenizer.ggml.add_bos_token`. `SeamModel::encode` calls
`Tokenizer::encode(text, false)`, which adds no special token, and `render_core`
(`crates/infr-chat/src/template.rs`) hands the BOS to the chat template only as
the `bos_token` variable. So a prompt starts with a BOS exactly when the
template writes one, for every model, and a raw prompt (no template) never gets
one. llama.cpp prepends the BOS whenever the file sets `add_bos_token`. There is
no ERNIE-specific rule in either engine; for ERNIE 4.5, infr matching the
reference is a consequence of that general policy, not of a check.

**What the reference wants for ERNIE 4.5:** Baidu's `tokenizer_config.json` for
ERNIE-4.5-0.3B-PT has `add_bos_token: false`, and the model card tokenizes the
chat render with `add_special_tokens=False`, so the reference input starts with
the template's own `<|begin_of_sentence|>` and no `<s>`. The unsloth 0.3B GGUF
sets `add_bos_token = true` (the 21B-A3B GGUF sets it `false`), so llama.cpp
prepends `<s>` on the 0.3B file: `llama-completion -sp` prints
`<s><|begin_of_sentence|> User: …`.

**It changes the output.** Measured 2026-11-13 on the CPU unless noted,
`--temp 0`, on the chat-rendered "What is the capital of France? Answer in one
paragraph.":

- llama.cpp F16 with its `<s>`: "The capital of France is Paris."
- llama.cpp F16 with `add_bos_token` overridden to false: "The capital of France
  is Paris. It is located in the heart of the country and is known for its rich
  history, cultural attractions, and international influence." infr F16 on the
  CPU and on Vulkan0 prints exactly this.
- llama.cpp Q4_K_M with its `<s>`: "France is the capital of France."
- llama.cpp Q4_K_M without it: "France is known for its rich history, culture,
  and political power. The capital of France is Paris. …"; infr Q4_K_M on the
  CPU and Vulkan0 starts the same and continues "… is Paris, which is located
  …".

So on this file infr follows the reference and llama.cpp does not. **The open
question is the general policy:** a model whose template omits `{{ bos_token }}`
and whose reference relies on the tokenizer adding it would lose its BOS in
infr. None of the cached families was checked for that. The options are to
honour `add_bos_token` (then this ERNIE file regresses to llama.cpp's behaviour
unless its flag is overridden), or to keep the template-only rule and record it
as deliberate.

**Related, not verified:** the same `tokenizer_config.json` has
`add_prefix_space: false`. The converter writes `add_space_prefix` from that key
(`Ernie4_5Model.set_vocab` in `conversion/ernie.py`), but the unsloth 0.3B GGUF
carries no `tokenizer.ggml.add_space_prefix`, so both llama.cpp and infr prefix
a space (the tokenizer test pins llama.cpp's ids). Whether the Hugging Face
tokenizer agrees was not checked.

Also seen, not a bug: `<|end_of_sentence|>`, which the template writes after
each assistant turn, is in neither engine's end-of-generation list. The 0.3B
model ends its turns with `</s>`, the declared EOS.

### B167 — the ERNIE 4.5 golden runs nowhere by default, and the ocean prompt is a near tie at Q4_K_M (2026-11-13)

**Tag:** tests · ci

`cpu_golden_ernie4_5` and `ernie4_5_tokenizes_as_llama_cpp`
(`crates/infr-llama/tests/cpu_backend.rs`) are `#[ignore]`d for the same reason
as B161: the `cpu-goldens` CI job downloads only Gemma 3 1B and Qwen3 0.6B. The
golden's two 32-token hashes were captured on Windows only; no Linux run has
confirmed them. To run them in CI: add `unsloth/ERNIE-4.5-0.3B-PT-GGUF`
`ERNIE-4.5-0.3B-PT-Q4_K_M.gguf` (240645600 bytes) to that job, drop the
`#[ignore]`s; one hash serves every platform (plan 11).

`cpu_golden_ernie4_5_moe` (the 21B-A3B MoE) is `#[ignore]`d too. Its two hashes
are the same on Windows and Linux (WSL, 2026-11-14), but its file is 13331015456
bytes, which is not a download for the `cpu-goldens` job.

`gpu_seam_matches_cpu_ernie4_5` (retired 2026-11-23 to
`gpu_seam_tolerance_ernie`, which holds the GPU's greedy tokens to the reference
only outside near ties; `docs/gpu-tolerance.md`) ran the ocean prompt on the F16
file (723955168 bytes) because on Q4_K_M it failed on both GPUs: after "The
ocean is a vast," the f32-activation CPU oracle (`generate_cpu_reference`) picks
" vast", while the Vulkan decode, infr's production CPU path and llama.cpp's CPU
pick " dynamic". Prefill logits at that token, measured 2026-11-13 (they
reproduce the review's figures):

| path                         | " dynamic" (11290) | " vast" (12791) | top-1 by |
| ---------------------------- | -----------------: | --------------: | -------- |
| infr production CPU (int8)   |          16.520996 |       16.190592 | 0.330    |
| Vulkan0 prefill (7900 XTX)   |           16.47949 |       16.536148 | 0.057    |
| Vulkan1 prefill (integrated) |          16.530031 |       16.559702 | 0.030    |

The reference backend's own value is not exposed (no reference-mode prefill).
The docs on `SeamModel::generate_cpu_reference`, `seam_vulkan_matches_cpu`,
`CpuBackend::reference` and `generate_dense_cpu_mode` said the int8 activation
error is invisible at Q4_K and above; they now say it can flip a near tie.
`gpu_seam_matches_cpu_ernie4_5_q4_k_m` (retired the same day to the same case)
covered the Q4_K_M kernels on a prompt chosen for its margins instead. Its
9-token answer was clear by at least 1.46 on every path, which also made it
blind to a Vulkan rope base off by 1000x (the 32-token F16 case caught that
one); it did catch a halved attention scale. Neither red path has been shown
again on `gpu_seam_tolerance_ernie`.

### B169 — the llama.cpp logit oracle passes an ERNIE 4.5 with permuted Q/K (2026-11-13)

**Tag:** tests · oracle

`cpu_prefill_matches_llama_debug_dump` scores infr against a `llama-debug` dump
on mutual top-5 containment and a probability cosine above 0.7, floors set for
DeepSeek's quantized noise. With `ernie4_5` mutated to permute its Q/K rows, the
F16 story-prompt comparison still passed (probability cosine 0.9992, shared
top-5 4/5) while the max absolute logit difference it now prints went from
0.0057 to 4.27. So a green run of this test does not show an arch is right; the
printed max difference does, read against the F16 figures in
`docs/plan/02-ernie4-5.md`. Making it a check needs per-file floors (an F16 dump
can be held to about 0.01, a Q4_K_M one cannot: llama.cpp's own CPU and Vulkan
differ by 1.2 on ERNIE 4.5 0.3B Q4_K_M).

### B170 — Jinja behaviour that differs from Python and is not text conversion (2026-11-13)

**Tag:** chat · correctness

Found by the Python oracle table (B158, `crates/infr-chat/tests/jinja2_text.rs`,
the last group of `KNOWN_GAPS`) and the llama.cpp template corpus; each was
rendered through Python Jinja2 3.1.6 and infr. `{% break %}` / `{% continue %}`
(minijinja's `loop_controls` feature) and `is iterable` / `is sequence` were
fixed; these were not, and none is reached by a cached template:

- **Unary minus binds tighter than attribute access**: minijinja parses `-v.i`
  as `(-v).i` and refuses it; Python gives `-(v.i)`. `-(v.i)` works.
- **`2 ** -1` is refused** (Python `0.5`); **`1 / 0` prints `inf`** (Python
  raises); **`1 < nan` is true** (Python false; `nan < 1` and `nan == nan` are
  false in both).
- **`'abc' | float` and `'abc' | int` are refused** (Jinja2 returns the default,
  `0.0` / `0`).
- **`round` rounds half away from zero** (`2.5 | round` is `3.0`; Python's
  `round` gives `2.0`) and takes no `method` argument (`round(0, 'floor')` is
  refused). `replace` takes no `count` argument.
- **`center`, `wordcount` and `striptags` do not exist** (minijinja-contrib has
  `wordcount`, `striptags`, `truncate` and `wordwrap`, but `build_env` does not
  add them); `true | indent(2)` renders `True` where Python raises.
- **Iterating none is an empty loop** in minijinja; Python raises. Cohere
  command-r-plus and Hermes 2 Pro / 3 tool-use iterate `tools` and so render in
  infr for a conversation without tools, where Hugging Face refuses.

### B187 — `{% generation %}` as `{% with %}` is looser than Jinja2 in a macro-only corner (2026-11-14)

**Tag:** chat · compatibility · **Needs:** nothing now

`rewrite_generation_tags` (`crates/infr-chat/src/generation.rs`) compiles the
tag as `{% with %}`. transformers parses the body into a `CallBlock`, a macro
body, so three things differ, none of which a template that renders on Hugging
Face can show:

- `{% break %}` / `{% continue %}` directly inside the tag inside a loop: Jinja2
  raises a syntax error ("outside loop"); minijinja's `parse_with_block` keeps
  the loop state, so infr accepts it.
- `caller`, `varargs` and `kwargs` read inside the tag are the body macro's own
  in Jinja2 (`{}` / `()` at top level, "No caller defined"); under `with` they
  are the enclosing macro's or undefined.
- A tag written with non-ASCII whitespace before `%}` (a no-break space) is
  accepted by Jinja2 and refused by infr with "takes no arguments"; minijinja
  without its `unicode` feature refuses such whitespace in any block.

Evidence: the Jinja2 side was run (3.1.6, the oracle's environment); the
minijinja side was read in its parser, not run. The unit tests' expected strings
in `generation.rs` are hand-written constants checked once against Jinja2, not
rows the oracle regenerates; moving them into the `jinja2_text.json` fixture
would stop them drifting. The corpus counts under B158 come from a scratch
harness over llama.cpp's templates that is not checked in.

### B171 — minijinja 3.x is out; infr is on 2.24 (2026-11-13)

**Tag:** deps

`Cargo.lock` holds `minijinja` and `minijinja-contrib` 2.24.0, the newest 2.x;
3.1.0 is published. A new major version is its own change: `build_env`
(`crates/infr-chat/src/template.rs`) wraps several of minijinja's filters by
their signatures (`indent`, `format`, `batch`, `slice`, the string filters), and
the Python text rules lean on `Value::is_kwargs`, `Kwargs::args` / `peek`, the
formatter hook (`pystr.rs`, `pyformat.rs`) and on wrapping a `DynObject` to
replace only its `render` (`pyvalue.rs`). Check whether 3.x gives `~` a hook or
tuples a type before porting: either would close a B158 gap. Not read. A way to
register a statement there would also let the source rewrite that compiles
`{% generation %}` as `{% with %}` (`crates/infr-chat/src/generation.rs`) go.

### B173 — what the CPU backend still leaves on dense prefill and decode (2026-11-14, re-measured 2026-11-15)

**Tag:** perf · cpu

On 2026-11-15 (CHANGELOG: pool threads kept off each other's SMT siblings, the
decode Q4_K/Q6_K dot rewrite, blocked prefill attention) Windows CPU pp512 is
level with llama.cpp on Qwen3-1.7B and LFM3-1.7B Q4_K_M and decode is within
about 6%. What is left, from `INFR_PROF_OPS=1` on one warm pp512 forward of the
final build, 16 threads:

- **Qwen3-1.7B pp512**: the per-op breakdown, and LFM3-1.7B's window in the same
  profile, are in `perf/cpu.md`.
- **Attention.** Single-threaded on a Qwen3 pp512 layer (34.49 ms): taking the
  `exp` out left 32.62 ms, taking the PV accumulation out as well left 20.37 ms,
  so the q·k dots and their bookkeeping are about 60% and PV about a third
  (measured with the PV chunking declined below in place, which changed
  nothing). A register-blocked q·k tile (several queries against several keys,
  each dot keeping `dot`'s eight-lane FMA order so the result stays
  bit-identical) is the untried next step; see "considered and declined" for
  what did not help.
- **Decode**: Qwen3-1.7B's tg128 against llama.cpp, and the single-threaded
  comparison, are in `perf/cpu.md`. The gap is in scaling past 8 threads; not
  profiled further. Candidates: the per-op handoff (about 480 ops per token),
  the serial ops between the GEMVs, and the activation quantization the q/k/v
  and gate/up Linears each redo on the same input (`quantize_q8` measured 1.27
  us per 2048-element row, so at most a fraction of a millisecond per token).
- **A fresh process's first forward pays the mmap page-in**: about 3 s on
  Qwen3-1.7B whatever the thread count (single-thread pp512's first rep is in
  `perf/cpu.md`; 16 threads, pp64 first rep 20.18 t/s against 1076.55-1096.52),
  so the soft faults serialize. `infr bench` pp runs no longer show it (the
  warmup is the timed prompt itself; Qwen3-30B-A3B's first pp512 rep 417.37
  against 415.36-418.04), but a real first request does. The CPU bench's warmup
  is now a whole timed rep, so a MoE model's first tg rep no longer pays for
  experts the one-token warmup never routed to (Qwen3-30B-A3B tg64 reps 3.68,
  26.24, 25.24 and 3.66, 27.58, 27.68 before; 26.53, 27.02, 27.20 and 27.32,
  27.43, 27.17 after). Windows gets no `WillNeed` hint (the `madvise` in
  `Gguf::map_and_parse` is `cfg(unix)`); whether `PrefetchVirtualMemory` maps
  pages in or only reads them into the standby list (the file is already cached
  on a re-run, so the second would not help) was not tested.
- **Thread placement is Windows only.** The spin pool's threads select CPU sets
  naming one logical processor per allowed core
  (`infr_plat::cpu::spread_placement`) when they fit one per core. Linux and
  macOS have no placement in `infr_plat::cpu`, so the OS places the pool there;
  whether Linux has the same SMT placement problem was not measured (B76). Under
  a restricted affinity the placement stays inside it: `start /affinity 5` ran
  Qwen3-1.7B on two threads, logical processors 0 and 2 at 98.46-100% and 1, 3
  and 30 at 0-5.97% (`typeperf`). Not measured or not verified:
  - A hybrid part. The fastest-class preference is unit-tested only, and whether
    the default thread count should be the P-cores alone there (it counts every
    allowed core, so an 8P+16E part gets 24 threads, of which the E-cores may
    slow a spin-waiting pool) is unmeasured.
  - More than 64 logical processors. On Windows 11 a process's threads span
    every group, yet `process_mask` (in `infr_plat::cpu`) reads
    `GetProcessAffinityMask` and `GetProcessGroupAffinity`; if the latter
    reports a single group (the primary one) and the former a non-zero mask for
    it, as the documentation suggests for a process not yet spread over groups,
    `physical_cores` and every placement would be confined to that one group. A
    suspicion from the documentation, untested.
  - Job objects with CPU-set limits, and CPU sets the OS flags Allocated or
    Parked (the flags byte of each record is not read). Untested; a placement
    the OS refuses fails safe (one warning, the OS's placement).
  - Work outside the spin pool: `SpinPool::run`'s rayon fallback (another job
    holds the pool, or `kernels.cpu.spinpool = false`) runs on rayon threads,
    which get no placement. The MoE expert fan-out runs on the spin pool
    (checked: that fallback is the only rayon use left in `infr-cpu` outside
    tests).
  - A process started with default CPU sets (left alone by design).
- **Ideas not tried**: quantizing a shared input once for the Q, K and V Linears
  (and gate/up); building MoE stage C's activations from tiles of the o-major
  gate/up block, which it now reads with stride `count`; a vectorized Q6_K pack
  expansion (`q6k_pack_group_into` is scalar bit-fiddling, paid per call per
  group); a 16-row by 4-token GEMM tile (one activation broadcast feeding two
  weight vectors) for the packed K-quant GEMM.

**Considered and declined, with what was measured (2026-11-15):**

- **Several 8-row groups per GEMM task with a 64-token block** (each task packs
  four groups into thread-local scratch and walks token blocks across them, so
  activations come from L2 rather than L3): LFM3 pp512 forward 389.3, 390.4 and
  398.7 ms against 396.4, 398.1 and 399.7 without, interleaved. Within the
  window's noise once the threads were pinned; not kept.
- **Attention's PV accumulated in 64-element register chunks across the keys**
  (the same FMA chain per element): 2797.1 to 2909.5 us per layer, no gain.
- **Eight keys per `dot_n` in attention instead of four**: 20.37 to 20.86 ms on
  the single-thread layer with `exp` and PV removed, no gain.
- **`SetThreadIdealProcessorEx` as the placement**: Qwen3-1.7B pp512 reps
  1074.94, 930.14, 748.02, 761.68, the same decay as no placement (1072.52,
  991.43, 765.08, 750.60), against 1096.27-1152.17 with one fixed core per
  thread.
- **One fixed core per thread (hard affinity), the first version of the
  placement**: no faster than the CPU-set placement that shipped (one window:
  Qwen3-1.7B pp512 1099.74-1159.29 against 1115.18-1147.24, LFM3-1.7B
  1212.47-1267.58 against 1212.27-1262.83), it overrode a restricted process
  affinity, and every pool took the same cores, so two concurrent `-t 4` benches
  ran at 218.77-225.92 t/s each against 392.25-412.41. The fallback the review
  proposed, a group-affinity mask of first siblings, was not built, since CPU
  sets held the rate.

### B174 — the loose MoE prefill comparison passes a Vulkan router that ignores the bias (2026-11-14)

**Tag:** tests · moe

`gpu_seam_matches_cpu_ernie4_5_moe` scores the Vulkan prefill against the CPU in
the recipe's loose MoE form (mutual top-5, a cosine floor). Run against the
`moe_topk.comp` from before the softmax-plus-bias fix — which, on this model,
routes as if the bias were absent — it still passed: cosine 0.9976271849367727
and max |Δlogit| 0.813328 against 0.9986429426009094 and 0.5761112 with the fix.
The token test on a margin-checked prompt
(`gpu_seam_matches_cpu_ernie4_5_moe_tokens`) is what failed ("one, two, three,
…" against "1. One\n2. Two\n…"). So for a MoE port the loose form shows the
graph is wired, and only a token comparison on a prompt with measured leads
shows the router picks the reference's experts. `docs/plan.md`'s recipe step 3
says only the loose form for MoE; adding the token test to it is the change. Not
done here because the recipe is shared text the next port should decide on.

### B175 — llama.cpp's ERNIE 4.5 MoE loader and graph disagree on layer kinds for an interleave step above 1 (2026-11-14)

**Tag:** moe · reference

`llama_model_ernie4_5::load_arch_tensors` (`src/models/ernie4-5.cpp`) creates
MoE tensors on every layer from `leading_dense_block_count` on, whatever
`interleave_moe_layer_step` says, while the graph (`ernie4-5-moe.cpp`) runs a
layer as MoE only when it is past the lead AND `(il + 1) % step == 0`. With a
step above 1 a file cannot satisfy both: the loader wants expert tensors on the
off-step layers, the graph then runs them dense with tensors it never created.
infr follows the graph (`Config::is_moe_layer`, and `ernie4_5_moe_tensors`
expects dense FFN tensors off the step and refuses MoE tensors there). Every
ERNIE 4.5 MoE file seen has step 1 (the 21B-A3B Q4_K_M), where the two agree.
Not checked: which layout Baidu's checkpoints or the converter would produce for
a step above 1, or what the Hugging Face modelling code does. Revisit if such a
file appears.

### B176 — the renormalized MoE weight sum is clamped at 6.1e-5 in llama.cpp and at 1e-20 in infr (2026-11-14)

**Tag:** moe · numerics

llama.cpp's `build_moe_ffn` (`src/llama-graph.cpp`, the `norm_w` branch) clamps
the selected weights' sum with
`ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY)` (the smallest normal
f16) before dividing (except `LLM_ARCH_DEEPSEEK41`, which adds 1e-20). infr's
CPU backend (`Op::MoeFfn`), the Metal host path, the Metal `moe_topk` kernel and
the parity harness's `moe_ref` use `max(sum, 1e-20)` on the selected
probabilities; Vulkan's `moe_topk.comp` renormalizes exponentials shifted by the
selection's largest logit, whose sum is at least 1, so its clamp never acts and
it divides by the true sum. The two rules differ only when the selected UNBIASED
probabilities sum below 6.1e-5, which a selection bias can in principle cause:
ERNIE 4.5 MoE is the first softmax model with one. On the 21B-A3B Q4_K_M file it
does not come close: `llama-eval-callback` on the chat-rendered "What is the
capital of France? Answer in one paragraph." (19 prompt tokens, one generated)
printed 314 values of `ffn_moe_weights_sum` across the 27 MoE layers (it elides
middle rows), between 0.1847 and 0.8639. No change made; matching the clamp
would only matter for a router whose bias routinely selects
near-zero-probability experts.

### B177 — the CPU f32 expert dot keeps hand-written Q4_K/Q5_K/Q6_K/Q8_0 decoders beside `factor_block` (2026-11-14)

**Tag:** perf · cpu · duplication

`dequant_row::decode_span` decodes Q4_K, Q5_K, Q6_K and Q8_0 through its own
`q4k_block`/`q5k_block`/`q6k_block`/`q8_0_block`, which repeat the bit layouts
`infr_gguf::dequant::factor_block` owns; the other six affine formats go through
`factor_block` + `expand_factored` (the decode `bytes_to_f32` uses). Routing the
four through the shared pair was tried and measured slower; the figures are in
`perf/cpu.md`, and the microbenchmark did not account for the whole production
gap. The cause was not found. The duplication is held by
`decode_span_matches_bytes_to_f32_bitwise` and the two dot tests, which compare
every format bit for bit against `bytes_to_f32`. Closing it means finding what
the shared form costs in the multi-threaded expert GEMM (a profile of
`expert_gemm_range` on both builds) and making `factor_block`'s hot arms as
cheap as the hand-written ones, then deleting the four copies.

### B178 — codebook and fp4 expert banks still dequantize per row through `bytes_to_f32` on CPU decode (2026-11-14)

**Tag:** perf · cpu · moe

`dequant_row::dequant_dot_rows` decodes only the formats with a factored form.
Every other dtype — the IQ and TQ quants, MXFP4 (gpt-oss's expert banks), NVFP4,
Q2_0 — still takes `dot(&bytes_to_f32(row, dt), x)` per weight row per routed
expert on a single-token MoE step, the allocation-heavy path behind the decode
slowdown before the affine formats moved off it (the figure is in
`perf/cpu.md`). Not measured on a model in those formats (none is cached on the
Windows box). The fix is the same shape: a per-block f32 decode into a stack
span from the codebook decoders `dequant_codebook` already has, held bit for bit
against `bytes_to_f32`.

### B179 — what keeping one CPU backend per model left (2026-11-15)

**Tag:** perf · cpu · design

Since 2026-11-15 a `SeamModel` keeps a `seam::CpuResident` (backend, paged
store, bound weights) between CPU generations (`generate_cpu`,
`generate_cpu_constrained`, `generate_cpu_ids`, `bench`). Left as it was, or not
verified:

- **The spin pool is still built per generation.** A pool kept across requests
  prefilled ERNIE-4.5-21B-A3B Q4_K_M about 10% slower (three interleaved rounds,
  six warm requests each, prompt ms: kept 208.9-222.8, 197.4-212.7, 205.0-219.0;
  pool rebuilt per request 178.0-207.3, 183.5-200.9, 184.1-207.5; whole backend
  rebuilt 184.4-199.7, 182.7-200.1, 185.2-201.9), spread over every op in the
  per-op profile rather than one kernel. So each generation ends with
  `CpuBackend::release_pool`. Why a long-lived pool is slower was not found;
  Windows thread scheduling of long-parked workers is a guess. Fixing it would
  save the pool spawn per request, which was not separately measured.
- **The repack cache's gain is unmeasured.** It only serves models with a fused
  `ffn_gate_up_exps` (gemma4 26B-A4B, Diffusion-Gemma), none of which is on the
  Windows box. It now lives as long as the model, bounded by
  `kernels.cpu.repack_mb` (default 4096 MiB) and never evicted, so an idle model
  holds up to that much; before, it was freed at the end of each request.
- **Memory held while idle.** Everything the resident holds now stays allocated
  between requests: the paged store's arena (`paging.dram`), which is what makes
  it a cache; every weight the loader rewrote into owned memory instead of
  mapping it (BitNet i2_s dequantized to f16, qwen2's NEOX-permuted q/k,
  deepseek2's `attn_k_b`/`attn_v_b` expanded to f32, f16 or bf16 conv weights
  widened to f32); and the backend's `weight_cache` (the dequantized norm
  weights). Under automatic paging (`paging.dram` unset), both whether to page
  at all and the arena's size are decided once, from the host memory available
  at the model's first CPU generation.
- **No way to drop a model's resident short of dropping the model.** It matters
  in a mixed process: a model loaded with `paging.dram` that runs a CPU oracle
  through `generate_cpu_ids` beside its GPU sessions keeps that CPU arena for
  the model's life. Nothing in the tree does this outside tests, so no API was
  added; a `SeamModel` method that empties the slot (when no generation has the
  resident out) would be the fix, and is small.
- **A second generation while another holds the resident** opens its own and
  drops it at the end, never putting it back, since it was sized while the
  model's own was still allocated (its arena may be smaller, or absent).
- **`paging.stats` counts are cumulative** since the model's first CPU
  generation, not per request.
- **Still per call**: `generate_cpu_reference` (a reference-mode backend, the
  oracle path), the CPU MTP path (`mtp::backends`), the `verify_dense_cpu`
  family, and the overflow generation above (with its own paged arena if
  `paging.dram` asks for one, as every generation did before). `infr serve`
  serialises CPU requests behind one lock, so that last case does not arise
  there.
- **Pool placement** is computed on the thread that builds the pool, now the
  thread of each generation as before, so nothing changed there.

### B180 — ERNIE prefill was 1.5× faster with `kernels.cpu.repack_mb=0`; reproduced, gone, cause unproven (2026-11-14)

**Tag:** perf · cpu · moe

Reproduced on the old build (HEAD 62f85532): the figures are in `perf/cpu.md`,
along with the new build's. The only thing the budget changed on ERNIE was
whether the dense Q6_K packs were kept (the MoE split gate/up never used a
pack); the MoE GEMMs it slowed then allocated a few dozen buffers per 8-row
group per call (`vec_dot_q4k_batch8_ilv_vnni`, blocks of 20 KB and more, above
the heap's low-fragmentation sizes) and faulted fresh pages for each stage
buffer. Those allocations are gone and the Q6_K pack cache was removed, so the
plausible mechanism (heap behaviour under the retained packs) can no longer be
tested on the current code. Sampled with `typeperf` over each whole run (model
load included), the old build averaged 353% user CPU at the default budget and
493% at 0, of the 1600% its 16 threads could use: it was mostly waiting, not
computing. Kept as a surprise, not a bug.

### B181 — the Diffusion-Gemma Q6_K lm_head now packs per call instead of from a session cache (2026-11-14)

**Tag:** perf · cpu · unverified

The dense Q6_K prefill path packs each 8-row group into a per-thread scratch
group per call (`repack::q6k_pack_and_gemm_group`); the session-long Q6_K pack
cache it replaced (`q6k_pack_for`, ~740 MB for gemma's tied 262k-row lm_head)
was removed, because at the time every other CPU path built its backend per
request and the cache cost a full rebuild per call. Since 2026-11-15 the plain
CPU generations keep one backend per model (`seam::CpuResident`, B179), so a
pack cache would now survive between requests there too, at its full size held
for the model's life. For the Diffusion-Gemma session, which keeps its backend,
the cache had been built once; now each denoise step pays one pack pass over the
lm_head (a pass the step's GEMM over all canvas rows shares). Not measured: no
Diffusion-Gemma model is on the Windows box. If a measurement shows a loss, a
per-backend pack keyed as before is the fix, bounded like `repack_cache`.

### B182 — the per-op profile drops a reference-mode prefill Linear (2026-11-14)

**Tag:** perf-tooling · cpu

The `Op::Linear` arm's reference-mode branch ends with `continue`, which skips
the per-op timing at the bottom of the interpreter loop, so `INFR_PROF_OPS=1`
with `kernels.cpu.reference` leaves those Linears out of the table. Noticed
while restructuring the prefill Linear; not changed.

### B183 — what CI exercises of the CPU prefill paths depends on the runner's CPU (2026-11-14)

**Tag:** tests · ci · cpu

The packed K-quant GEMM (`repack::q4k_pack_and_gemm_group` /
`q6k_pack_and_gemm_group`, behind `linear_packed_ok` and `expert_gemm_range`'s
VNNI arm) only runs on a CPU with AVX-512BW and AVX-512 VNNI; elsewhere the same
ops take the per-row batch kernels (`vec_dot_q*k_batch`, and
`vec_dot_q4k_batch8` for Q4_K 8-row tiles). The workflow does not pin a CPU, so
whether a run of `.github/workflows/ci.yml` exercises the packed path depends on
the hardware GitHub assigns, and nothing in the logs says which. What each job
covers:

- `cargo test (ubuntu/macos/windows)` (`cargo nextest run --workspace`):
  `linear_prefill_matches_the_single_token_kernels_bitwise` (lib.rs) and
  `expert_gemm_range_matches_the_single_token_kernels_bitwise` (moe.rs) run on
  every host and compare whatever route it takes against the single-token
  kernels, on both sides of `repack::packed_min_tokens`. The packed-only tests
  (`linear_packed_matches_the_single_token_kernels_bitwise`,
  `q4k_pack_gemm_bit_identical_to_scalar`,
  `q6k_pack_gemm_bit_identical_to_batch`) print a `SKIP` line and pass without
  VNNI. macOS (aarch64) compiles none of the packed code. Since 2026-11-17
  `tests/linear_batch_identity.rs` holds every weight dtype's prefill
  `Op::Linear` to its one-row bits on the host's own route, and
  `kernels::batch_tier_tests` calls the tier kernels directly for each
  one-row/batch pairing an x86_64 host can dispatch (scalar, AVX2, AVX-512BW
  without VNNI, VNNI), skipping the tiers the runner lacks: a runner with
  AVX-512 VNNI covers every pairing an AVX2-only or AVX-512-without-VNNI host
  would run, and any x86_64 runner covers the scalar and (with AVX2) AVX2 ones.
  The packed GEMM still needs a VNNI runner.
- `cargo test (CPU goldens, real models)` (ubuntu, release,
  `--test cpu_backend`): downloads gemma-3-1b and Qwen3-0.6B Q4_K_M only. Their
  multi-token prompts run prefill `Op::Linear` on Q4_K/Q6_K weights (packed with
  VNNI, per-row without), `QkNormRope`, `Attention` (the `dot_n` scoring) and
  the buffer recycler. No MoE model is downloaded, so `Op::MoeFfn`'s changed
  stages (the packed expert tiles, the down-stage scatter, the `dot_n` f32
  router) are not reached by any CI golden; the MoE goldens
  (`cpu_golden_qwen3moe`, `cpu_golden_ernie4_5_moe`) ran only on the Windows dev
  box. Plain `Op::Rope` (SmolLM3's path) is likewise exercised only there.

Closing the gap would mean a small MoE GGUF in the goldens job and a way to
force the per-row route on a VNNI host (or the packed route's absence) so both
are tested on one machine.

### B184 — what still separates Vulkan MoE prefill and decode from llama.cpp on the RX 7900 XTX (2026-11-14)

**Tag:** vulkan · perf · **Blocked on:** nothing; each item is its own slice

**Swept 2026-12-02** (`infr compare --sweep`, RX 7900 XTX under Mesa RADV
26.3.1, llama.cpp `89a6a470` with `-DGGML_VULKAN=ON`, `build-vulkan` in
`ref/llama.cpp`, static, r=3): the dense models are ahead — pp512 1.28x on
Qwen3-1.7B Q4_K_M and 1.07x on Qwen3-8B Q6_K, tg128 1.02x and 1.04x, tg64@d4096
1.09x and 1.04x, pp4@d4096 1.42x and 1.39x; Qwen3-0.6B is 1.48x on pp512 but
**0.92x on tg128**. The MoE model is behind on every ar-shaped metric:
Qwen3-30B-A3B Q4_K_M pp512 3921 against 4192 (**0.94x**), tg128 217 against 243
(**0.90x**), tg64@d4096 184 against 200 (**0.92x**), pp4@d4096 1.02x. This is
the RADV column of the gap this entry describes; the paragraphs below are the
AMD Windows driver's, and the experts' int8 prefill tier the Windows driver runs
is off here (B231 measured it losing 7.5-11.5% under RADV), which is the first
difference to explain in the prefill row.

Measured on the RX 7900 XTX with the AMD Windows driver (not RADV), pp512 / tg,
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1` against llama.cpp `5676dfbe0`'s
`GGML_VK_PERF_LOGGER=1`, after the Q6_K expert GEMM, split-K window, router
top-k and router GEMV fixes. ERNIE-4.5-21B-A3B Q4_K_M pp512 device time is 157.5
ms against llama.cpp's 129.4 ms; what is left, largest first:

- **Dense K-quant prefill now runs on int8 coopmat (2026-11-15, CHANGELOG); what
  that slice left:**
  - The GEMM is gated on the AMD proprietary driver (`i8cm_kq_ready`). RADV
    RDNA3/RDNA4 was not measured; the old Q8_0 int8 kernel lost to f16 there
    (`docs/perf/playbook.md`), but that kernel staged a 16-column tile per
    workgroup and is not evidence about this one. Measure there before widening.
    **Measured on RDNA3 RADV 2026-12-02 (B231): the tier arms and passes its
    parity there, and it loses prefill — 11.5% on Qwen3-1.7B Q4_K_M, 7.5% on
    Qwen3-8B Q6_K — so it is not widened to RADV.**
  - Q8_0, Q4_0/Q5_0/Q4_1/Q5_1, IQ4_NL/IQ4_XS, MXFP4 and Q3_K prefill still
    dequantize into `native_gemm_warp_*`; llama.cpp runs all of them on the same
    int8 coopmat MMQ on RDNA3. Each is a weight decode in `prefetch` /
    `store_to_shared` of `native_gemm_i8cm_kq.comp` plus a build; the existing
    `native_gemm_i8cm_q8_0.comp` measurement kernel would then be redundant.
  - The MoE expert GEMMs (`native_gemm_mmq_q4k_xp` and siblings, dp4a) do not
    use it; the streamed dense path does since 2026-11-15 (plan 08 step 4).
    llama.cpp's `matmul_id_subgroup_q4_k_q8_1` is the expert analogue.
  - Tiles: two (`I8cmTile::L` 128x128, `M` 64x64) chosen by grid fill
    (`i8cm_kq_choice`). Forcing one tile everywhere on Qwen3-1.7B pp512: the
    fused gate/up 417.1 us (L) against 491.6 us (M); the 2048-wide projections
    103.6 against 101.5 us; `ffn_down` 347.6 / 304.7 against 354.7 / 298.8 us
    (Q6_K / Q4_K); the 1024-wide K/V 101.4 against 64.2 us. No split-K variant;
    no tile between the two was tried.
  - Precision: B192 has the measured cost on real text.
  - The gate is `DriverId::AMD_PROPRIETARY`, which Linux AMDGPU-PRO reports too;
    only the Windows driver was measured. On those devices the int8
    accumulator-layout probe (`verify_i8_coopmat_layout`) now runs at init by
    default, where it used to run only under `INFR_I8_COOPMAT=1`; a failure logs
    an error and leaves the int8 GEMMs off.
  - Q6_K reads `d` and its scale pair as the whole 32-bit word holding them, as
    `native_decode.glsl`'s `ru16` does: for a word-aligned superblock the `d`
    word runs 2 bytes past the superblock's end. That stays in bounds because
    every weight upload is padded to a 4-byte multiple
    (`linear::pad_to_u32_align`): only an odd superblock count ends a buffer on
    a word-aligned last superblock, and its 210-byte tail is then 2 bytes short
    of a word, which the pad fills. The `ql`/`qh` reads end inside the
    superblock.
- **Expert gate/up dp4a GEMM (`native_gemm_mmq_q4k_xp`):** 946.3 us vs 903.8 us
  per call (54 calls), ~2.3 ms per pp512. Small; the Q6_K down that was 3x
  behind is now at parity (1087.5 vs 1071.3 us).
- **Activation quant passes:** `quant_q8_gather` 97.9 us + `quant_q8` 73.2 us
  per MoE layer; llama.cpp's `MUL_MAT_ID` quantizes inside its own pipeline.
- **Decode:** the figures are in `perf/devices/rx7900xtx-amdwin.md`. Per-op the
  id-indexed expert GEMVs are close; per-token device time (no replay) is below
  the wall time, so part of the rest is host/submit side and was not profiled.
  Qwen3-30B-A3B decode per-op is at or below llama.cpp's.
- **Decode, like for like (2026-12-01).** Those decode figures came from infr
  decoding the model's own tokens. Since `infr bench` decodes llama-bench's
  random ids (`docs/perf/benchmarking.md`), the gap still stands: Qwen3-30B-A3B
  tg64 d0 on the XTX is 165.0 against 202.7 (−18.6%), and ERNIE on the RX 9060
  XT under RADV is in `perf/devices/rx9060xt-radv.md` (three alternated rounds,
  main `440c828e`). The per-op parity above says the remainder is outside the
  expert GEMVs: profile a whole decode token against llama.cpp's, host and
  submit side included, before choosing a kernel.

**Paged decode throughput** is no longer here: the early-submit cadence
(`paging.early_submit`) replaced the overlap the accidental watchdog split used
to give, and the measured breakdown of a paged decode step and the larger
options it points to are in `docs/plan/06-pager-eviction.md` ("A paged decode
step, host and GPU" and step 5). What that slice found and left is B185.

**Not re-measured:** the README / `docs/perf/results.md` table, which is a RADV
snapshot; nothing here was run on RADV.

### B185 — what the paged early-submit slice found and left (2026-11-14)

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding `paging.early_submit` (`adapter::EarlySubmit`); the
measurements are in `docs/plan/06-pager-eviction.md`, "A paged decode step, host
and GPU".

- **The splitter undercounts a paged forward's dispatches.** `execute_static`
  adds to `submitted_dispatches` only the segments its own cut submits and the
  last one; segments submitted by the paged MoE path (`rotate_stream`,
  `sync_stream`) and by dense staging rotations are not counted, while their GPU
  time is in `ForwardClock`'s sum. `submit_cap_from_measurement` therefore sees
  more GPU time per dispatch than there was and, once armed, picks a smaller cap
  than it should: the safe direction, but the cap on a paged iGPU forward is
  tighter than measured. Read in code, not measured. Fix: carry a dispatch count
  on `PagedStream` and add it.
- **The early cadence costs ERNIE-4.5-21B-A3B about 1.5% on the router-readback
  path with nothing evicting** (`paging.cache=20g`, `-p 0 -d 0`: 141.6, 141.5 →
  139.8, 139.1 t/s, interleaved). There every MoE layer drains the queue for its
  router ids, the segment between drains is about 28 dispatches, and a cut costs
  12-18 µs of host time (a submit, a fence, a timestamp query pool, a new
  command buffer) against little recording left to hide. Qwen3-30B-A3B gains on
  the same path (116.1, 117.5 → 120.5, 120.3). That configuration needs a decode
  with no prefill (a prefill of 48 or more tokens makes every layer resident at
  that budget and takes the inline path), so it was left; a cadence that does
  not restart after a drain is the obvious variant to measure.
- **`seed_barrier` at an early cut could not be shown to matter here.**
  Commenting it out left `paged_early_submit` and its bit-identity checks green
  on the RX 7900 XTX (three runs): the AMD Windows driver evidently serializes
  submits on the queue. The barrier stays (it is what the Vulkan spec requires),
  but the tests do not prove it on this hardware; RADV or another vendor might.
- **Considered and declined:** busy-polling the fence instead of
  `vkQueueWaitIdle` at the per-layer router drain (`sync_stream`) — 75.1-76.0
  against 80.9-81.7 t/s on Qwen3-30B-A3B at `paging.cache=4g paging.dram=12g`;
  and splitting an expert's staging memcpy across the rayon pool
  (`par_copy_to_mapped` at 256 KiB chunks instead of 4 MiB) — 62.2-62.5 against
  81.4-81.8 t/s. The single-thread copy into the ReBAR ring already runs near
  the PCIe link rate. Also declined: carrying the early cadence on across a
  staging-ring rotation (`rotate_stream` leaves the GPU busy, unlike a drain),
  which was 1-2% slower on the evicting Qwen3-30B-A3B decode and level on dense
  streaming; figures in plan 06 next to the fixed-count variant. Why starting
  over wins there was not measured.
- **ERNIE's paged decode after a prefill starts with a burst of misses.** At
  `paging.cache=4g paging.dram=12g -d 365`, a 64-forward window right after the
  prefill averaged 21.6 ms per forward (11.6 ms of it staging), later windows
  7.1-7.2 ms: the prefill sweep evicts the decode hot set and decode pays to
  refill it. `tg128` (88-90 t/s) averages over both. A policy question for step
  3 of the eviction plan.
- **Paged decode with no prefill at `paging.cache=4g` is far below the same
  budget after a prefill** (Qwen3-30B-A3B 50-52 t/s at `-d 0` against 82 at
  `-d 365`). Not investigated. A guess, unchecked: the host tier starts empty,
  so the decode reads its misses from disk until it fills.

### B186 — what the MoE fill slice found and left (2026-11-14)

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding fills (`MoePagerSession::request_fills`, `stage_ready_fills`,
the drain arm of `adapter::execute_paged_moe`); the measurements are in
`docs/plan/06-pager-eviction.md`, "Filling a cache that holds the model".

- **A short decode from no prefill still pays for the fill reads.** At
  `paging.cache=20g`, tg128 with no prefill is about 3% below the build without
  fills on Qwen3-30B-A3B and 2% on ERNIE (plan 06 has the interleaved figures;
  the first fill build was 6% and 5% below), and the A/B there pins it on the
  reader's file reads themselves: with the read replaced by a 2 ms sleep and
  everything else unchanged (staging, copies, partial residency) the forwards
  ran at the no-fill rate, and with `paging.stats` the decode made no demand
  miss in either timed rep, so the reads are not delaying routed misses on the
  shared handle either. (The sleep run filled garbage, so its tokens differed; a
  decode step's time depends on its tokens only through routing, and that run
  missed 25 experts in its second 128 forwards and none in its third, by a
  temporary print.) What in the reads slows the forward was not found: CPU or
  cache interference of the kernel's buffered-read copy, interrupts, or the file
  cache are all unchecked guesses. Two things to try, both outside the fill
  code: a file handle of the reader's own opened for overlapped or unbuffered
  I/O (`FileBlockIo` reads through one synchronous handle, B35), and reading a
  run of a bank's adjacent experts in one call (`HostPager::read` reads one
  block).
- **Fill throughput is the reader's, and it is slow.** One background thread
  reads one expert at a time; an expert no token routed to was never read, so it
  comes off the drive cold. Timed with a temporary print in the reader on
  Qwen3-30B-A3B (`paging.cache=20g`, default DRAM tier): 1.3-6.1 ms per 0.9 MB
  expert, with stalls of 48-200 ms. More reads in flight would shorten that,
  under the same handle caveat as above.
- **Only a cache that holds every expert fills.** A budget that holds most of
  the model (ERNIE at `paging.cache=10g` holds its routed set, not every expert)
  never fills and keeps the readbacks. Filling there would need a policy for
  which free slots a fill may take without starving a later routed miss; not
  designed. The GPU-side LUT with a miss flag and redo (plan 06, step 5) is the
  general answer for those budgets.
- **The demand gate is per layer and per forward.** A layer requests fills only
  when no expert was missed since its previous call; one miss anywhere cancels
  the queued reads. A decode that keeps missing now and then (a long, varied
  generation from a cold cache) therefore fills slowly. A stricter gate (eight
  whole forwards without a miss before any read) was measured and was not faster
  at tg128 (plan 06), so the softer direction (a miss rate) is the one left
  untried. Because any demand miss cancels every queued fill, a varied
  generation may not start filling until its routed set is nearly warm; the
  end-to-end test (`gpu_seam_paged_moe_fills_until_wholly_resident`) repeats one
  prompt, so it does not show this, and it is unmeasured.
- **Tried and declined**, each against interleaved runs of the build without
  fills (figures in plan 06): the forward copying each read expert from a host
  buffer into the staging ring (the first version of this slice); the reader
  reading straight into a ReBAR staging buffer (the forward's copy is gone, but
  the reader's writes cross the bus; no faster than host memory, and it takes
  VRAM outside the cache budget); submitting the fill copies on their own right
  after the drain (about 50 us of host time per submission on the critical path,
  measured with a temporary timer); copies without the arena barriers around
  them; one fill per drain; throttling the reader's writes to 64 KiB per 20 us.
  None closed the gap the reads leave. From the first version: fills read
  synchronously in the forward (bounded at 128 MiB per forward, `infr run`
  decode fell from 5.6 to 2.5 tok/s; at 2 ms, bench tg128 85.3-85.9 t/s); a
  reader with no demand gate (`infr run` decode 6.8 to 4.7 tok/s); gating per
  call rather than per layer's forward (5.6 tok/s). Single runs, CPU load not
  recorded for those three.
- **`infr run` at `paging.cache=20g` prefills a 9-token prompt in about 6.7 s**
  (Qwen3-30B-A3B, before and after this change alike). Not investigated; likely
  the same cold reads as B185's last item.
- **`infr-vulkan/src/pager.rs` grew by the fill machinery** (`FillReader`,
  `FillQueue`, `FillMemory`, `Fills`, and `MoePagerSession`'s `request_fills`,
  `stage_ready_fills`, `fills_copied`, `end_forward`), which is a seam of its
  own: a `pager::fill` child module could hold all of it, the session methods as
  an `impl` block there. Not split in this slice, which was scoped to the
  existing files.
- **Not verified:** a model whose expert pools mix slot sizes (UD quants), where
  one role's pool can hold every expert and another's cannot — such layers never
  fill, by `MoePagerSession::fills_layer`, but no test runs one. Throughput was
  measured on the RX 7900 XTX only; the integrated GPU ran the fill tests for
  correctness, not for speed.
- **Test gaps:** no test kills the reader inside a session or a forward (the
  dead-reader path is tested on `FillReader` alone, in `pager.rs`), and
  concurrent forwards on one backend were not reviewed against
  `MoePagerSession::fills_copied`, which frees every staging slot whose
  recording's serial is at most the one just waited. The case to check: a second
  forward on another thread holding a recording with a lower serial that is not
  yet submitted, whose slots that call would free while its copies have still to
  run. Not reviewed.
- **The reader is still joined under the `moe_pager` lock on the rare paths:**
  `end_forward` hands it back to be dropped outside the lock, but turning fills
  off (`MoePagerSession::fills_off`, on a failed fill or a dead reader) and the
  last staged slot of an off session (`release_staged_fills`) drop it in place,
  waiting for a read in progress. Once per session at most; left as is.

### B188 — LFM3 against llama.cpp: CPU closed, Vulkan0 attention and head gate left (2026-11-14, profiled 2026-11-15)

**Tag:** perf · lfm3 · **Blocked on:** nothing; what is left is the Vulkan0
attention and head gate, each its own slice (the CPU remainder is in B173)

`LFM3-1.7B-Q4_K_M.gguf`, `infr bench` against `llama-bench` (llama.cpp
`5676dfbe0`), measured on 2026-11-14 with the CPU 1–3% busy before each run
(`typeperf`); no other session was asked to pause:

| device                | infr pp512 | llama.cpp pp512 | infr tg128 | llama.cpp tg128 |
| --------------------- | ---------: | --------------: | ---------: | --------------: |
| Vulkan0 (RX 7900 XTX) |     7259.0 |        10103.09 |      488.6 |          379.54 |
| Vulkan1 (integrated)  |      138.3 |          195.94 |       23.6 |           25.11 |
| CPU (16 threads)      |      565.5 |         1082.25 |       51.3 |           60.43 |

Every infr CPU pp512 mean includes a cold first rep near 160 t/s (the mmap
page-in of B173). Profiled on 2026-11-15 with `INFR_PROF_OPS=1` (plus
`INFR_PROF_OP_SHAPES=1` on Vulkan) against llama.cpp's `GGML_VK_PERF_LOGGER=1`.

**What the profile pinned on LFM3, now fixed:** the CPU `Op::ShortConv` took
4130.8-4279.0 us per layer per pp512 chunk, 53.70-55.63 ms of a 661.6-665.1 ms
warm forward, in serial index arithmetic around a scalar conv; it now takes
389.8-435.3 us (CHANGELOG). The rest is not LFM3-specific: Qwen3-1.7B Q4_K_M, a
dense model of the same width, trails by about the same ratio on each device
(pp512: CPU 742.9 best warm rep against 993.53, Vulkan0 7597.2 against 9730.23,
Vulkan1 126.3 against 186.83; CPU tg128 49.6 against 56.64).

- **Vulkan0, the dense GEMM: closed by the int8 coopmat K-quant GEMM**
  (CHANGELOG; LFM3 pp512 7165.3 / 7045.8 to 12098.1 / 12075.9 t/s against
  llama.cpp's 10172.32). What is left on that device's pp512 profile
  (`INFR_PROF_OPS`, 2 reps): the head-gate GEMV (below) at 80.8 us per attention
  layer, attention (`attn_flash_warp_bm32` 275.5 us, `attn_pv_warp` 215.9 us),
  and the quant passes at 14.7 us each.
- **Vulkan1 (integrated): closed, prefill and decode now ahead of llama.cpp**
  (2026-11-15, CHANGELOG: the register-blocked `native_gemm_dp4a_kq` GEMM, the
  register-blocked `attn_nc_fa`, a four-output int8 decode GEMV at every width).
  `infr bench` three reps, interleaved with the previous build, against
  `llama-bench` in the same window: Qwen3-1.7B pp512 231.9-232.0 against 187.04,
  tg128 27.4-27.5 against 25.46; LFM3-1.7B pp512 236.7-236.8 against 195.95,
  tg128 26.7 against 25.27. What is left on the pp512 profile (one rep,
  `INFR_PROF_OPS`): Qwen3 2.20 s of device time (llama.cpp's perf logger
  2.72966e+06 us), of it the dp4a GEMMs 1.80 s, `attn_nc_fa_hd128` 254.8 ms
  (llama.cpp `FLASH_ATTN_EXT` 325380 us), `quant_q8` 84.1 ms over 448 passes;
  LFM3 2.16 s, of it the fused gate/up 971.0 ms (10.1 ms per call), `ffn_down`
  250.0 / 243.1 ms (Q6_K / Q4_K), attention 94.2 ms, the head-gate GEMV
  (`gemv_streamed:m128:2048x16`) 9.2 ms. Open on this device:
  - The dp4a GEMM reaches about 805 GFLOPS on the gate/up shape (2·128·2048·
    12288 in 8.0 ms); the device's dp4a peak was not measured. In the tile sweep
    below the larger per-thread tiles lost to register spills. Untried:
    nibble-packed Q4_K in shared memory (half the weight reads, llama.cpp's
    layout) and a wider k step with fewer staging registers.
  - Prefill chunks of 64 rows or fewer keep the `native_gemm_mmq_*` tile
    (`DP4A_KQ_MIN_ROWS`, measured on Qwen3 only: pp64 139.3 t/s dp4a against
    145.3 mmq, pp80 162.6 against 93.8). A 64-token dp4a tile was not built.
  - Decode device time (`INFR_SEAM_NO_REPLAY=1`, 32 tokens): LFM3 1.20 s, Qwen3
    1.18 s, against llama.cpp's 39666.6 and 40111.4 us for one token. The LFM3
    2048x512 k/v projections stay on the dequant GEMV (61.1 us `gemv_rm_v2`,
    Q4_K; 80.4 us plain, Q6_K) against llama.cpp's 22.672 and 30.52 us; see the
    declined item below for why. The Q6_K lm_head is behind too: 7.6 ms (LFM3)
    and 9.0 ms (Qwen3) against 7319.04 and 8460.76 us; llama.cpp runs Q6_K on
    its dequant GEMV on AMD, infr's scalar Q6_K GEMV is far slower there (19.5
    ms for the LFM3 lm_head with `kernels.vulkan.mmv_mw=false`, now
    `mmv_mw.decode_int8=false`).
  - Not measured: any other non-coopmat GPU. Intel Arc, a discrete RDNA1/RDNA2
    card or anything else without an f16 cooperative matrix now takes the dp4a
    GEMM and the new attention unmeasured; the four-output GEMV change is gated
    on `Capabilities::integrated` and reaches no discrete GPU. It does reach
    every other device that reports itself integrated: Intel iGPUs and Apple
    GPUs under MoltenVK now take the four-output GEMV at every width, measured
    on neither. Small-m prefill (rows 2-8) on an integrated GPU now takes the
    four-output GEMV at in_f >= 2048 too, unmeasured.
  - Verify batches past 8 rows take the two-output m16 GEMV build, so on an
    integrated GPU decode and such a verify no longer share a reduction at
    in_f >= 2048 (they already did not below 2048 on any device).
  - `kquant_linear_*_within_int8_bound` (`seam_op_parity`) runs through the
    adapter and so through the dp4a GEMM on this device, but asserts which GEMM
    ran only for the int8 coopmat one; a dp4a counter like `i8cm_kq_counts`
    would make it say so.
- **CPU: closed for prefill, LFM3 decode level** (2026-11-15, CHANGELOG: the
  spin pool's threads had been sharing cores, and the decode Q4_K/Q6_K dots took
  a horizontal sum per sub-block). The figures are in `perf/cpu.md`. What is
  left on the CPU is in B173.

**Open, measured once:**

- **The int8 decode GEMV for the small k/v projections on an integrated GPU**
  (dropping `mmv_mw_choice`'s 2M-element floor when `Capabilities::integrated`).
  Measured on the RDNA2 iGPU, LFM3-1.7B: the figures are in
  `perf/devices/raphael-amdwin.md`. It was declined because it moves numerics
  and so flipped the text hash `gpu_seam_golden_qwen3` on that device (got
  `0xe91c03c96815974c`, text still coherent). That hash is retired since
  2026-11-23 (plan 11's G4), so the reason is gone and the change is open. What
  it needs now: the `gpu_seam_tolerance_*` tests passing on the integrated GPU
  with the floor dropped (int8 activations on those GEMVs are Int8-class
  arithmetic, which the rows already admit; not run), and the speed measured
  again in a quiet window on more than LFM3, under both drivers (the one figure
  is from the Windows driver).

**Considered and declined, with what was measured:**

- **Tiles for the dp4a K-quant GEMM on the integrated GPU**: the sweep is in
  `perf/playbook.md`. A required subgroup size of 32 measured identical: the
  driver already picks wave32.
- **Plain `dotPacked4x8EXT` plus an add instead of the saturating accumulate**
  in the old mmq kernel: the gate/up call went from 13.6 to 14.5 ms; the
  saturating form maps to the native instruction on this driver.
- **A larger ubatch on the integrated GPU** (pp512 is compute-bound there):
  126.5 t/s at 256 and 126.6 at 512 against 126.2 at the default 128, before
  this slice.
- **Fused QKV for LFM3 on Vulkan.** `fuse_qkv_decision` refuses it because the
  short-convolution layers have no `attn_q` and because 5 of the 11 attention
  layers carry a Q6_K `attn_v`. On Vulkan0 the separate q, k and v GEMMs cost
  152.8, 47.5 and 47.5-50.5 us plus their split-K reduces; fusing can save at
  most part of the k and v share, and a per-layer rule would fuse 6 layers. Not
  built or measured.
- **The head-gate projection (2048x16) at m=512 on Vulkan** runs as the per-row
  GEMV (`gemv_streamed`, one workgroup per output): 75.3 us per layer on Vulkan0
  against llama.cpp's 3.956 us, 1.25% of device time; 162.6 us per chunk on the
  integrated GPU. No prefill GEMM tiles n below 64, so a fix is a small-n
  kernel, or a padded weight plus a gate stride on `Op::HeadGate` on all three
  backends. Not done for that share.
- **`Op::ShortConv` on Vulkan** recomputes `B ⊙ X` per tap and runs as two
  dispatches, and is already ahead of llama.cpp: `shortconv_par` 19.7 us and
  `shortconv_shift` 1.9 us per layer on Vulkan0 against `SSM_CONV` 20.483 us
  plus a `CONCAT` and two `MUL`s; 278.9 us against `SSM_CONV` 1023.68 us on the
  integrated GPU. No change.

### B189 — what the LFM3 phase did not verify (2026-11-14)

**Tag:** tests · lfm3 · metal

- **Metal not run.** `Op::ShortConv` / `Op::HeadGate` have MSL kernels
  (`shortconv_f32`, `shortconv_par_f32`, `shortconv_shift_f32` in
  `deltanet.metal`, `head_gate_f32` in `elementwise_norms.metal`), exec arms
  with a host fallback (`host_causal_conv`), replay gating, and parity cases
  (`shortconv_parity`, `head_gate_parity` in `infr-metal/tests/parity.rs`). They
  compile under `cargo clippy -p infr-metal --target aarch64-apple-darwin`; the
  MSL itself is compiled only at backend init on a Mac, so a syntax error there
  would surface first in CI's macOS job, and take every Metal test with it.
  Phase 03 closes once that job has run them.
- **The goldens run nowhere by default.** `cpu_golden_lfm3` and every LFM3 GPU
  test are model-gated; the `cpu-goldens` CI job downloads Gemma 3 1B and Qwen3
  0.6B only. The Q4_K_M file is 1099627808 bytes. Hashes captured on Windows
  only. To run it in CI: add `LiquidAI/LFM3-1.7B-GGUF` `LFM3-1.7B-Q4_K_M.gguf`
  to that job, drop the `#[ignore]`; one hash serves every platform (plan 11).
  The synthetic tests (`synthetic_lfm3.rs`, `seam::runner`'s
  `lfm3_divergent_turn_matches_a_fresh_slot` /
  `lfm3_extending_turn_matches_a_fresh_prefill`) do run in CI.
- **Only the CPU is scored against llama.cpp in CI.**
  `synthetic_lfm3_cpu_matches_llama_cpp` holds the CPU to a committed llama.cpp
  fixture (`crates/infr-llama/tests/fixtures/synthetic_lfm3_llama_cpp.txt`,
  regenerated by the ignored `synthetic_lfm3_regenerate_llama_cpp_fixture`).
  Vulkan and Metal are compared with the CPU only, and those tests need a GPU.
  The generic oracle (`cpu_prefill_matches_llama_debug_dump`) keeps its
  model-agnostic floors, which pass with the head gate dropped (5.780733) or the
  window pattern ignored (5.19669); its LFM3 sibling
  (`cpu_prefill_matches_llama_debug_dump_lfm3`, bound 0.02) is the check on the
  real file, and runs only where a dump and the F16 file are given.
- **Session tests are text-level on the real model.** An 8-token answer does not
  move when the convolution history is stale or one token off (it reaches six
  tokens back): a no-rewind test like qwen35's passed with the zeroing removed,
  and was not added; `gpu_seam_lfm3_session_extends_past_the_window` (F16)
  catches a wrong history kernel but not a one-token re-feed. The exact-logit
  synthetic tests in `seam::runner` are the guard for the reuse rule.
- **Snapshot resume with a window ring is covered on a chaining GPU only.**
  `lfm3_chain_stopped_early_resumes_past_the_window_vulkan` and
  `lfm3_snapshot_behind_a_recycled_ring_is_not_resumed_vulkan` (`seam::runner`,
  synthetic LFM3) skip on a device whose decode chain is one step, which
  includes the integrated GPU here, and on CI, which has no GPU. The ring
  fallback after the recurrent-state arm (a `debug_assert` with a
  zero-and-refill path in release) is unreachable by construction and has no
  test. Multi-GPU (pipeline, tensor-, expert-parallel) refuses LFM3 by its
  recurrent state, as it refuses qwen35.
- **GPU parity tests pass silently without a device.** `seam_op_parity.rs`'s
  `gpu()` returns `None` when no Vulkan device opens and every case returns
  early as a pass, with nothing on stderr; `synthetic_lfm3_vulkan_matches_cpu`
  and the other `prefill_logits_vulkan` tests fail instead. A run on a GPU-less
  box therefore reports the parity cases green. Printing the skip on the
  harness's stderr (as `with_chain_vulkan` does) would at least show it; making
  an explicit `--run-ignored` run fail without a device is the stronger option.
- **Not supported:** the non-causal "d1" variant (`attention.causal = false`) is
  refused at load; `lfm2` / `lfm2moe` are separate archs and were not looked at
  beyond `lfm-base.cpp`, whose short convolution and dense FFN they share.
- **Near tie on the integrated GPU:** at Q4_K_M, the marble-boxes prompt of the
  window-extension test splits at its third token between the integrated GPU's
  fresh 1999-token prefill (" does") and every other path (" marbles": that
  device's own session, the 7900 XTX, CPU production and reference). The same
  device's F16 prefill is within 0.0053259134 of llama.cpp on the 1092-token
  prompt, so the test runs on F16.

### B192 — what int8 prefill activations cost in accuracy (2026-11-15)

**Tag:** vulkan · precision · **Needs:** a decision on the default (the numbers
for it are here)

The int8 coopmat K-quant prefill GEMM (CHANGELOG) quantizes activations to int8
per 32-element block, as llama.cpp's Vulkan backend does on the same card, where
the f16 coopmat GEMM rounded them to f16. Measured on the RX 7900 XTX with
`int8_prefill_accuracy` (`crates/infr-llama/tests/`, ignored, a measurement): 6
windows of 512 tokens of wikitext-2 `wiki.test.raw`, the second half of each
scored (1530 positions), every backend against infr's CPU reference
(`kernels.cpu.reference`, f32 activations), on the exact tokens
`llama-perplexity -c 512 --chunks 6` used (llama.cpp `5676dfbe0`):

| Qwen3-1.7B Q4_K_M | KLD mean | KLD max |  top-1 |     PPL | cos mean |  cos min | max abs Δlogit |
| ----------------- | -------: | ------: | -----: | ------: | -------: | -------: | -------------: |
| infr CPU ref      |        0 |       0 |      1 | 16.3087 |        1 |        1 |              0 |
| infr int8 off     | 0.000003 | 0.00013 | 0.9987 | 16.3126 | 0.999999 | 0.999752 |         0.4452 |
| infr int8 on      | 0.001722 | 0.09546 | 0.9765 | 16.3407 | 0.999644 | 0.955304 |         6.5250 |
| llama.cpp Vulkan  | 0.001792 | 0.26817 | 0.9824 | 16.2741 |          |          |                |
| llama.cpp CPU     | 0.008603 | 0.28568 | 0.9529 | 16.2613 |          |          |                |
| _as dumped:_      |          |         |        |         |          |          |                |
| infr CPU ref      | -0.00024 | 0.00004 |      1 |         |          |          |                |
| infr int8 off     | -0.00024 | 0.00011 | 0.9987 |         |          |          |                |
| infr int8 on      | 0.001479 | 0.09518 | 0.9765 |         |          |          |                |

| SmolLM3-3B Q4_K_M | KLD mean | KLD max |  top-1 |    PPL | cos mean |  cos min | max abs Δlogit |
| ----------------- | -------: | ------: | -----: | -----: | -------: | -------: | -------------: |
| infr CPU ref      |        0 |       0 |      1 | 8.2465 |        1 |        1 |              0 |
| infr int8 off     | 0.000002 | 0.00008 | 0.9987 | 8.2475 | 1.000000 | 0.999988 |         0.1723 |
| infr int8 on      | 0.000730 | 0.01062 | 0.9863 | 8.2575 | 0.999871 | 0.993740 |         1.7175 |
| llama.cpp Vulkan  | 0.000328 | 0.01412 | 0.9863 | 8.2638 |          |          |                |
| llama.cpp CPU     | 0.002466 | 0.04499 | 0.9739 | 8.2610 |          |          |                |
| _as dumped:_      |          |         |        |        |          |          |                |
| infr CPU ref      | -0.00039 | 0.00001 |      1 |        |          |          |                |
| infr int8 off     | -0.00039 | 0.00001 | 0.9987 |        |          |          |                |
| infr int8 on      | 0.000335 | 0.01035 | 0.9863 |        |          |          |                |

llama.cpp's rows come from its `--kl-divergence-base` dumps, which keep each
row's log-probabilities only down to 16 nats below the top, so they carry no
logit cosine, and their PPL is llama.cpp's own `Final estimate` (a perplexity
read back from the clamped dump is biased low); its CPU backend quantizes
activations too (`q8_K`), hence its larger KLD.

**Scored here as the candidate against infr's reference, a dump's clamp biases
KLD low too, so llama.cpp's KLD only compares with the "as dumped" rows.** Every
token below the floor reads back at the floor, above its true log-probability
(the dumped row no longer sums to one), and the reference's mass down there
enters the sum with a negative sign. This is a property of how this test scores
a dump, not of llama.cpp's own `--kl-divergence` run, where the dump is the base
and terms below the floor are dropped. The test now also scores infr's logits
put through the dump's own encoding (`as_dumped`, the encoding
`perplexity.cpp`'s `log_softmax` writes): the reference against its own dump is
the bias alone, -0.00024 on Qwen3-1.7B and -0.00039 on SmolLM3-3B, which has
more tail mass below the floor. On that common footing infr's int8 prefill is
closer to the f32 reference than llama.cpp's Vulkan backend on Qwen3-1.7B (KLD
0.001479 against 0.001792) and level with it on SmolLM3-3B (0.000335 against
0.000328, and llama.cpp's row also carries its f16 KV cache and flash
attention). The "SmolLM3's KLD is twice llama.cpp's" reading of the raw rows
(0.00073 against 0.00033) was this bias, not the kernel. Per a reading of
llama.cpp `5676dfbe0`, not a measurement, the two kernels do the same thing: it
quantizes activations for every Q4_K and Q6_K matmul in both files, lm_head
included (`ggml_vk_mul_mat_q_f16`: `can_quantize_y` with no size or type
exception beyond `GGML_PREC_*` source precision, which these files do not set);
`quantize_q8_1.comp` is infr's `quant_q8` (32-element blocks, d = amax/127
rounded to f16 after quantizing with the f32 d, round to nearest, f16 Σd·q);
`mul_mmq_cm1.comp` scales each block's int32 dot in f32 with the same d·sc /
dmin·m terms and f32 accumulators. Nothing was changed in the kernel. The f16 KV
cache and flash attention share of llama.cpp's row was not measured. Top-1 is
unaffected by the clamp (the top token is never clamped), and there infr trails
llama.cpp on Qwen3-1.7B, 0.9765 against 0.9824, and ties on SmolLM3-3B; not
looked into, and small next to the KLD ordering.

Against the f16 path, top-1 agreement with the reference falls from 0.9987 to
0.9765 / 0.9863 and perplexity rises by 0.17% / 0.12% (16.3126 to 16.3407,
8.2475 to 8.2575).

**Greedy continuations** (64 tokens after the first 256 tokens of each window,
the same decode GEMV either way; leading tokens shared, re-tokenized from text):
Qwen3-1.7B on/off 64, 12, 24, 10, 33, 33 (off against the CPU reference 20, 22,
56, 64, 45, 52); SmolLM3-3B on/off 8, 29, 64, 64, 13, 46 (off against the
reference 8, 7, 64, 25, 64, 50). Continuations split at near ties within a few
dozen tokens whichever prefill runs, the f16 path included; neither prefill
tracks the reference's greedy text better on these prompts.

**Tests that score it:** `gpu_seam_int8_prefill_tracks_cpu` (Qwen3-0.6B, f16 KV,
default path) holds the shipped prefill's logit cosine against the CPU reference
to 0.995 (measured 0.9984) and fails if the int8 GEMM did not run;
`gpu_seam_kv_formats_track_cpu` pins `gemm_i8cm_kq.enabled = false` so its
floors score the cache format alone (with the int8 GEMM its turbo2 case measured
0.9213 against a 0.93 floor). `seam_op_parity`'s
`kquant_linear_*_within_int8_bound` hold each K-quant Linear to a worst-case
bound of the activation quantization (worst observed 0.087-0.205 of it), and
`i8cm_kq_matches_its_decomposition` holds the kernel to its own decomposition.

### B191 — MTP sessions are sized outside the context fit (2026-11-15)

**Tag:** correctness · vram fit · qwen35 · mtp

The first reading of this entry was that the MTP head's own K and V cache
(`MtpHeadSession::build` in `infr-llama/src/mtp/mod.rs`) should be added to the
context fit (`kv_bytes_estimate_fmt` in `seam/mod.rs`). Checked by reading, that
fix would price nothing real, so it was not made:

- MTP is parked: `mtp_enabled` returns `false`, so `should_use_mtp` never
  returns `true` and no chat path builds a head. The `infr bench` `mtp` arm and
  `infr compare`'s `mtp128` column check `mtp_enabled` too.
- With MTP on, the fit is not used for it. `generate_mtp_spec_*_timed` sizes
  both the head's cache and a fresh trunk session (`run_verify` into
  `generate_dense_backend`, which takes `max_ctx` as given) to
  `prompt tokens + max_new + DEFAULT_N_MAX + 8`, per call. `DenseSeamChat`'s MTP
  branch of `generate` never opens the fitted persistent session, and neither
  does its warmup, which goes through `generate`.
- When the head's allocation is refused, `build` returns the error and the
  request fails; there is no fallback to plain decode.

What is real, for whoever unparks MTP: `DenseSeamChat::generate_constrained`
always opens the fitted persistent session, which the default context sizes to
fill VRAM, and keeps it. A later MTP `generate` then allocates the trunk session
and the head's cache on a second `VulkanBackend` (`mtp_vk`) beside it, so a
server that answered one forced tool call first can have every MTP request
refused. The fix belongs to the MTP session lifetime (share the persistent
session, or drop it before an MTP turn), not to the fit. The head also uploads
its own copy of the embedding table (`build_embed_chain_buf`) on GPU backends
that run the fused draft chain, which nothing counts either.

The trunk estimate also counts one snapshot copy that a device with a one-step
decode chain (CPU, Metal) never allocates, which is a small over-count on the
safe side.

#### Also from the same review, not fixed

- infr refuses LFM3 files llama.cpp accepts, none of which exists yet: attention
  layers with different nonzero `attention.head_count_kv`, a scalar
  `head_count_kv` (llama.cpp reads it with `get_key_or_arr`), layers that
  disagree on carrying sandwich norms, and an `attention.sliding_window_pattern`
  shorter than the layer count. Each is a refusal at load, not a wrong result.
- The widening of qwen35's `ssm_conv1d` kernel to f32 at load has no qwen35
  test; the LFM3 one (`synthetic_lfm3_vulkan_reads_an_f16_conv_kernel`) covers
  the shared code.

### B190 — `seam/runner.rs` keeps growing with no seam (2026-11-14)

**Tag:** maintainability · seam

`crates/infr-llama/src/seam/runner.rs` is one file holding the whole
`generate_dense_backend` (one function spanning most of the file) and its test
module. Every new arch adds a mixer arm to the graph build and a rule to the
session start, so each port makes the function longer and every review of it
reads all of it. The seams it already has, each nameable and testable alone:

- **Session start** — the `start` computation: prefix reuse, the recurrent-state
  rules (extend, resume from the snapshot, zero), `ring_keeps` and the
  fallbacks. Pure over `cached`, `written_end`, the snapshot length and the ring
  geometry, so it could be a function with unit tests rather than a block
  reached only through whole generations.
- **Mixer emits** — the `MixerW::Attn` / `DeltaNet` / `ShortConv` / `Mla` /
  `Dsv4` arms of the per-layer build, one module each.
- **Weight loading** — the `wload` sequence and its `wpush` mirror, which must
  stay in the same order (one module would put the two side by side).
- **The decode loop** — chain, per-token and replay paths.
- **The tests** — `mod tests` as `seam/runner/tests.rs`.

Not started: a move-only split first, then behaviour changes in their own
commits.

### B193 — what float dense streaming left (2026-11-15)

**Tag:** streaming · plan 05 · **Blocked on:** nothing; each is its own slice

F16 and F32 dense projections stream on Vulkan since 2026-11-15: the planner
admits `infr_vulkan::linear::dense_stream_supported` dtypes, and a streamed
float `Op::Linear` runs `float_linear` (adapter) — the resident float dispatch —
at the arena slot's address. What that slice did not do:

- **A streamed f16 Linear+Add pair is unfused.** `execute_static` removes every
  streamed weight's `Linear→Add` fusion because the native fused kernels bake a
  zero offset, so a streamed f16 decode residual runs `linear_f16` plus a
  standalone Add where the resident one runs `linear_res`. Same arithmetic (the
  fused kernel adds the residual to the same reduction), one more dispatch per
  pair. `Recorder::linear_add_at` already takes an address, so keeping the f16
  pairs fused is a filter change plus a test. Not measured.
- **The resident footprint still misprices two load-time widenings.**
  `weights::tensor_resident_bytes` now counts every dtype at its file bytes
  except `I2S`, but `wload` also widens an f16/bf16 depthwise conv kernel
  (`ssm_conv1d`, `shortconv.conv`) and deepseek2's quantised `attn_k_b`/
  `attn_v_b` and a bf16/f16 `.bias` from a safetensors directory to f32. Small
  tensors; the estimate is low by their difference.
- **The streamed path costs throughput even when every block is resident.**
  Measured and split in `docs/plan/08-streamed-at-resident-speed.md` (step 0).
  Steps 1 and 2 there landed on 2026-11-15: layer-major prefill now runs only
  for a multi-chunk prompt on a cache that cannot hold every block, and the
  arena barriers only around a staging copy. The ERNIE-4.5-0.3B F16 and
  Qwen3-1.7B Q4_K_M figures are in `perf/devices/rx7900xtx-amdwin.md`; the
  integrated GPU's are in `perf/devices/raphael-radv.md`. Step 4 landed the same
  day: a streamed quantised Linear now takes the resident routing
  (`adapter::quant_linear`) at every row count — that was the old streamed GEMV
  route, the suspect named here before. Step 3 landed the same day: a session
  whose cache holds every block now decodes through the record-once replay and
  the chain, re-recording when the dense pager's placement epoch moves. What is
  left is Linear+Add fusion for streamed weights (step 5), the known difference.
- **Replayed streamed decode steps count no pager hits.** A replay makes no
  `DensePagerSession::stage` call, so `paging.stats` and `dense_pager_totals`
  cover static forwards and the staging pass only: a session holding every block
  shows its prefill's hits and nothing for its decode. Documented on
  `print_stats_if_enabled`; crediting hits per replay would need a counter-only
  entry point on `infr_core::pager::Pager`, not built.
- **Streamed quantised Linears skip four opt-in tiers.** `quant_linear` runs a
  streamed slot past the `_cm8` warptile (`INFR_CM_8X8`), the fp8 coopmat GEMM
  (`gemm_f8cm.enabled`), the int8 Q8_0 coopmat GEMM (`gemm.i8_coopmat_q8`) and
  the bf16 coopmat GEMM (`gemm_bf16cm.enabled`), because their dispatches bind
  the resident weight buffer, and takes the next tier down instead. With one of
  those switches on, a streamed Linear therefore runs a different-precision
  kernel from its resident twin and the outputs are not bit-identical; on the
  default configuration no route differs. What enabling each would take: the
  `_cm8` and BF16CM warptiles already compile under `-DSTREAMED`
  (`native_gemm_warp`'s arena reads), and `build.rs` drops their twins only
  because nothing calls them (`dead_streamed_twin`) — emit the twins and add
  `_at` recorder methods. The int8 Q8_0 GEMM has an arena-addressed build and
  recorder method (`Recorder::matmul_i8cm_q8_0_at`), compiled only for its
  parity test (`parity` feature); its row-scale variant's `_streamed` SPV is
  built but has no `_at` method. The fp8 GEMM has no streamed build at all
  (`native_gemm_f8cm_q8_0.comp` reads a bound weight; only the prepack's
  `repack_q8_to_f8` has a `-DSTREAMED` twin), so it needs a shader change. None
  is measured or tested on a streamed weight.
- **SmolLM3-3B decodes faster streamed than resident** (RX 7900 XTX, tg128:
  251.3 t/s at `INFR_CACHE=2G` against 228.3 resident, 2026-11-15). Linear
  routing is identical at m = 1, and neither run replays (SmolLM3's NoPE layers
  keep it off the record-once replay, B157; resident with
  `INFR_SEAM_NO_REPLAY=1` is 228.4). The difference is early submit
  (`paging.early_submit`), which only a paged forward gets: the streamed run
  with `--set paging.early_submit=0` drops to 223.0, and resident with
  `INFR_NO_FUSE_ADD=1` (the Linear+Add fusion the streamed run lacks) is 224.8,
  so streamed without early submit sits just below resident for the missing
  fusion. Resident static decode records the whole forward before submitting,
  and the streamed one overlaps recording with the GPU. One `INFR_PROF_OPS=1`
  tg64 of each shows the same kernels except the fused `_res` GEMVs against
  plain GEMVs plus `add` (resident 40128 dispatches, streamed 44736), but
  profiling itself serializes the forward (resident with and without replay give
  the same 40128-dispatch report, 255.8 and 256.9 ms device total, so it cannot
  show the overlap) and the streamed profile's per-dispatch times came out about
  twice the resident ones (attention 43.8 against 24.1 us), which reads as a GPU
  clock difference under the profiler, not a kernel one. Suggests: early submit
  for resident static forwards (a non-replaying model such as SmolLM3) could be
  worth about 10% decode there. Not tried.
- **The paged MoE path still records arena barriers on a hit.** Plan 08 step 2
  made the dense pager record them only around a copy;
  `adapter::execute_paged_moe` still records one before and one after every
  paged `MoeFfn`'s staging, copy or not, so a wholly resident expert layer pays
  two full barriers per forward. Not measured; applying the same rule there is a
  possible later step.
- **The arena-barrier change is checked by output, not by a validator.** The
  streamed parity suites passed 5 times on `Vulkan0` and 3 on `Vulkan1` after
  barriers went to copies only. Synchronization validation was tried
  (`VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation` with
  `VK_LAYER_VALIDATE_SYNC=1`, SDK 1.4.357) and logged no hazard, but it logged
  none either with `INFR_NOBARRIER=1`, so it was not shown to be running and
  proves nothing; it also cannot see the arena's pointer reads at all. A working
  syncval recipe, checked against `INFR_NOBARRIER`, is still to find. The same
  holds for the streamed decode replay (plan 08 step 3): its ordering argument
  is written on `DensePagerSession::stage` and checked only by token identity,
  the streamed parity suites passing 5 times on `Vulkan0` and 3 on `Vulkan1`
  with no flake.
- **Streamed replay under `serve --parallel` rests on the step baton.** The
  replay's ordering assumes executes on one backend are serialised: two
  unserialised threads could have a replay read a block whose copy another
  thread recorded but has not submitted (the dense session's mutex does not
  prevent that; see `DensePagerSession::stage`). Every execute reachable from
  `ParallelSeam::generate` (`generate_dense_vulkan_session` into
  `generate_dense_backend_bound`) was traced to a `RequestCtx::gate_pass` scope
  on 2026-11-15: placement and the cold init, the prefix-seed KV copy, the
  recurrent-state restore and snapshot, the decode IO allocations, each prefill
  chunk or layer-major span, the record-once plan's build and its drop, and
  every decode-loop iteration (chained chunk, replayed step, per-token rebuild,
  and the logits, hidden-state and sampled-id readbacks). The verify and denoise
  branches are not reachable from it. The engine's warmup decodes a token before
  any request, which stages every block, so under `serve --parallel` a cache
  that holds every block is full before two sequences run and its epoch then
  moves only on a taken-back or rolled-back placement.
  `synthetic_streamed_parallel_sequences_rebuild_on_an_epoch_move` runs two
  sequences on one engine with a forced move between them. A new execute site
  added without the baton would break this silently; nothing checks it
  mechanically.
- **The placement epoch is global to the session.** Any placement moves it,
  including one of a block no current recording reads, which then costs every
  live recording a needless re-record (one per sequence). Holding every block,
  that happens only while blocks are first placed, so it was left; a per-block
  check (compare the recording's own slots) would remove it.
- **A session whose cache holds every block still reserves the layer-major
  activation.** `dense_stream_budget_at` holds `layer_major_act_bytes` back from
  the arenas for every streamed session, because the arenas are sized before it
  is known whether they will hold every block. A session that ends up holding
  them never runs layer-major, so that reserve (`ctx * n_embd * 4` bytes) is
  unused; at a borderline budget it can be what keeps the cache from holding
  every block. Safe direction, not measured.
- **Not verified:** a slot placed past 4 GiB of an arena (the base is a 64-bit
  host-computed address and the float kernels never add the slot position in
  u32, read in `DensePagerSession::stage`, but no test allocates such an arena);
  an f16 or f32 model larger than VRAM under AUTO placement (every run here
  forced the cap with `paging.cache`; the f32 pricing fix that placement depends
  on is unit-tested only); an f16 `w_off` (refused, as it is resident); the
  Metal backend (no pager, unchanged).

### B194 — the Qwen3-30B-A3B tests take host RAM low on the discrete GPU too (2026-11-15)

**Tag:** test suite · host memory · **Blocked on:** nothing

The integrated-GPU half is done: `cpu_backend`'s `resident_room` /
`need_resident_room!` skip a test that would hold a multi-GB model on a
unified-memory device unless `UNIFIED_RESIDENT_FACTOR` times the GGUF size plus
the margin `unified_host_margin` gives (`tests/support/hostroom.rs`) is
available (`docs/windows.md` has the rule).

**The discrete-GPU cause was measured and fixed (2026-11-16).** A resident load
on `Vulkan0` kept every mapped page the upload read in the process working set
for as long as the model was loaded; on Windows those count as in use, not as
standby. Measured with `typeperf` on an `infr serve` process (load, an 800-token
prompt with 600 generated tokens, 8 s idle): working set minus its private part
was 1.01 to 1.04 times the file (LFM3-1.7B F16 3.47 GB: 3351 MiB; SmolLM3-3B
Q4_K_M 1.92 GB: 1886 MiB; Qwen3-1.7B Q4_K_M 1.11 GB: 1100 MiB), the private
working set only 0.22 to 0.26 GB, and it held through prefill, decode and idle.
`paging.release_uploaded` (default on) now releases each resident weight's
mapped pages after its upload (`TensorBytes::release_resident`,
`infr_plat::mem::release_mapped`), and the same runs keep about 50 MiB mapped:
available memory falls 0.33 GB instead of 3.6 GB for the F16 file. Re-run on
`Vulkan0` at `9bc928cb` (2026-11-16): the filter
`(test(gpu_seam) | test(paged)) & (test(moe) | test(ernie))` with
`--run-ignored all --test-threads 1` passed 15 of 15, the Qwen3-30B-A3B and
ERNIE-4.5-21B-A3B tests among them, and available memory sampled every 2 s over
the whole run never fell below 24821 MiB. Only the minimum over the run was
recorded, not a figure per test.

What remains:

- **Commit charge is still about the model's size.** `Private Bytes` of the same
  serve processes was 1.9 GB (Qwen3-1.7B), 2.7 GB (SmolLM3) and 4.1 GB (LFM3
  F16) with a private working set of about 0.24 GB in each, with or without the
  release, so it is committed but not resident: most likely the driver's commit
  for the device-local weight allocations. It does not lower available memory,
  but it counts against the commit limit, which is what B75's `os error 1455`
  (paging file too small) runs out of. Not investigated further.
- **Not released:** weights the loader rewrites (`WBytes::Owned`: the qwen2 q/k
  permute, the conv and MLA dequants, BitNet) leave their source pages resident;
  the multi-GPU binders (pipeline, tensor and expert parallel) and MTP's weight
  set do not release; a unified-memory device does not either, where the mapped
  pages are part of `UNIFIED_RESIDENT_FACTOR` and releasing them was not
  measured. macOS and the BSDs answer `Unsupported` (macOS's `MADV_DONTNEED` is
  a priority hint whose effect nothing here can observe).
- **Linux is only CI-verified** (`infr-plat`'s and `infr-gguf`'s unit tests:
  `madvise(MADV_DONTNEED)` and `/proc/self/pagemap`); no model has been run
  there with the release. Linux's `MemAvailable` already counts part of the page
  cache, mapped pages included, so the gain there may be smaller than on
  Windows; not measured.

- **Left from the review of the release (2026-11-16), none a wrong result:**
  `vulkan_moe_binder` builds a `PageReleaser`, and so spawns and joins a thread,
  on every call, including every Diffusion-Gemma denoise step and prefill, where
  it releases nothing (start the thread on the first release instead);
  `release_mapped_pages` warns once per weight on an error, which can be
  hundreds of identical lines per load (warn once per binder); every fresh
  binder releases again, so a CPU resident on the same model re-faults the file
  after each one-shot GPU call, and a re-upload after a state reset reads from
  standby or disk; a tied `token_embd.weight` read by the host gather is
  released and then faulted back whole once.

### B195 — sampling and constrained decoding: what a first full read found (2026-11-15)

**Tag:** sampling · serve · parity · perf · **Evidence:** read from the code and
compared with llama.cpp `5676dfbe0` (`common/common.h`, `src/llama-sampler.cpp`,
`tools/server/server-context.cpp`); nothing was built or run. Earlier passes had
cleared only seed handling, penalty indexing, `StopMatcher` and the GPU sampler
shader bodies.

- **`SpecMetalChat` drops the request's `RequestCtx`.**
  `SpecMetalChat::generate` (`chat/metal.rs`) takes `_req` and
  `SeamModel::generate_metal_spec` has no parameter for it and polls no latch.
  Under `infr serve` on macOS with `INFR_SPEC_DRAFT` set, a stop sequence, a
  deadline or a client hang-up does not stop decoding (the text is still cut by
  `StopMatcher`, the compute runs to `max_tokens` holding the model), and a
  request's `temperature`, `seed` and penalties are ignored without a word. B151
  records the same for the parked MTP path only; this one is live. Fix: thread
  `req` through, poll `abort_requested(req)` per draft/verify round, and reject
  or log a request with `temperature > 0`. Needs macOS to run.
- **Temperature is applied before top-p; llama.cpp applies it after.**
  `truncated_softmax` (`sampling.rs`) cuts the nucleus on tempered
  probabilities, and `infr-cpu`'s `sample_token`, `sample_topk.comp` and the
  Metal sampler copy that order. llama.cpp's default chain ends with temperature
  and its top-p takes the softmax of the raw logits. Logits `[2, 0, 0]` at temp
  0.6, top_p 0.9: llama.cpp keeps all three tokens (raw 0.787 / 0.107 / 0.107)
  and draws token 0 at 0.933; infr's tempered 0.933 already passes the cut, so
  it always draws token 0. Below temp 1 infr's nucleus is systematically
  smaller. infr's order is the one HF transformers uses, and `arch_sampling`
  defaults come from HF `generation_config`; nothing says which was intended.
  **Needs a decision:** keep the HF order and document the difference, or
  switch, which changes four implementations together and re-pins the GPU parity
  and `reference_full_sort` tests.
- **Penalties differ from llama.cpp.** `Penalties::resolve` starts empty and
  `observe` sees generated tokens only, where llama.cpp's server feeds every
  prompt token to the sampler first; presence and frequency count over the whole
  generation, where llama.cpp windows one count to `penalty_last_n` for all
  three. `RequestSampling::default`'s doc says a request setting only
  `repeat_penalty` "gets llama.cpp's behavior", which is false, and
  `repeat_last_n` is not a request field. **Needs a decision:** match llama.cpp,
  or keep the OpenAI reading for presence/frequency and seed only the repeat
  window from the prompt. Fix the doc either way.
- **What is left of `logit_bias`, `min_p`, `logprobs` and `n`.** `infr serve`
  now applies `logit_bias` (in `Penalties::apply`, ahead of the penalties) and
  `min_p` (in `truncated_softmax`) on the dense seam decode loop, answers
  `n > 1` with a 400, and returns `logprobs` (B-SERVE-COMPLETIONS-LOGPROBS).
  Still open: DiffusionGemma's denoise sampler and `SpecMetalChat` apply
  neither, and now refuse a request carrying either (`refuse_seam_only_fields`,
  a 400) — applying them there is separate work, and both still ignore the
  penalties without a word; the parked MTP paths read only the process sampler;
  `infr run` has no `--min-p`, which needs a `sampling.min_p` config key, its
  env and manifest entries and the flag, and the GGUF's `general.sampling.min_p`
  is still ignored (see `unapplied_sampling_keys`). Returning several choices is
  feature work nobody has asked for. `sample_from_dist` (MTP's draw over
  `truncated_dist`, id order when `top_p` is 1) keeps the zero-draw shape
  `sample_logits` was fixed for: a uniform of exactly 0 takes the lowest id with
  any mass. `top_k` is still typed `Option<i64>`, so `"top_k": 40.0` or a string
  is a body-parse 400 that names no parameter, where `n` and `top_logprobs` now
  name theirs. The `SpecMetalChat` refusal compiles only on macOS and has not
  been built or run. B137 records what JSON mode (`response_format`) left.
- **MTP's `residual_dist` is quadratic in the support.** `dist_prob` is a linear
  search and `residual_dist` (`seam/model.rs`) calls it per entry, so two
  distributions spanning the vocabulary cost about the square of its size per
  call. A `top_p` of 1 with no top-k always returns the whole support (the old
  sorted path usually did too). Only matters once MTP is un-parked with sampling
  on; index one side by token id.
- **Question, needs a run:** `constrained_step` (`grammar.rs`) resamples the
  whole row, with a new vocabulary-sized vector, each time `try_accept` rejects
  a candidate. The module doc implies the mask and `consume` agree, so
  rejections may never happen; count them on a forced tool call before changing
  anything.

Checked and found right: empty and all-`-inf` rows, a `-inf` token is never
drawn while a finite one exists, the top-p `>=` comparison, request parameter
ranges, and no sampler plan is cached across requests. Not read: MTP and
Diffusion-Gemma sampling, `moe_sample.comp` and the argmax shaders, the
recorder's sampling dispatch, CLI flag validation, and the tokenizer beyond the
streaming detokenizer.

### B196 — pull requests compile nothing for x86_64 macOS (2026-11-16)

**Tag:** ci coverage · **Blocked on:** a decision on runner cost

`dist` packages five targets but skips pull requests, and the table in
`docs/ci-matrix.md` (§ Release targets on pull requests) lists what compiles
each one there instead. `x86_64-apple-darwin` is the one with nothing: the
`macos-15` runners are Apple Silicon, so `clippy`, `test` and `test-macos` all
build `aarch64-apple-darwin`, and `metal-check` cross-lints that same triple
from Linux. A break confined to x86_64 macOS (an x86_64 SIMD arm gated on
`target_os = "macos"`, a `MACOSX_DEPLOYMENT_TARGET = 10.15` API floor) is found
by the packaging leg on `main` after merge, as issue #93 was on aarch64 Linux
before `linux-arm-check`.

Options, none tried:

- **`cargo check --target x86_64-apple-darwin` on a `macos-15` runner.** Xcode's
  clang builds both arches, so the C/C++ build scripts (`ring`, `esaxx-rs`,
  `onig_sys`) should work with no extra toolchain; this is a guess, not run.
  Costs a macOS runner, the highest billing multiplier, for one check step.
- **Add `x86_64-apple-darwin` to `metal-check`'s Linux cross-lint.** Cheap, and
  the nine crates it covers include `infr-cpu`, which holds most of the
  `target_arch` code, but it leaves out `infr-llama`, `infr-hub`, `infr-chat`,
  `infr-engine`, `infr-server` and `infr-cli`, whose C/C++ dependencies need an
  Apple SDK.
- **Leave it.** x86_64 macOS shares `c_char` signedness with x86_64 Linux, which
  `clippy` and `test` cover, and no `cfg` in `crates/` combines
  `target_os = "macos"` with `x86_64` today, so the class of break this misses
  is narrower than the aarch64 Linux one was.

Separately, `linux-arm-check` runs `check`, not `clippy`. Nothing is lost by
that today: `crates/` has no `target_arch = "aarch64"` cfg, so aarch64 Linux
compiles the same code paths that `clippy` lints on x86_64 Linux and aarch64
macOS. The first aarch64-only arm would be linted nowhere; switching the job to
`cargo-zigbuild clippy` would then cover it at about the same cost.

### B197 — Actions cache pressure: pull-request saves and per-run Zig entries (2026-11-16)

**Tag:** ci cost · **Blocked on:** a decision; nothing is failing

The repo's Actions cache was observed at about 10.43 GB in 35 entries, all on
`main`, against GitHub's default 10 GB limit, so new entries evict old ones.
`linux-arm-check` saves its Rust cache only on `main` (`save-if`) and runs
setup-zig with `use-cache: false`. The rest of `ci.yml` was left as it was:

- **Every other `Swatinem/rust-cache` step saves on pull requests too.** A pull
  request's entry is readable only by that pull request, so each one can evict a
  `main` entry that every later run would have used. The same
  `save-if: ${{ github.ref == 'refs/heads/main' }}` would stop that, at the cost
  of a cold second run within a long-lived pull request.
- **`dist`'s setup-zig saves a new Zig cache entry on every run,** about 21 MB
  each: the pinned action (v2.2.2) keys it on the run id and attempt. Turning it
  off with `use-cache: false` is safe for what a release contains, since the
  cache only speeds up zig's own builds, but would cost link time on both Linux
  legs, unmeasured. Left alone because it touches the release job.

### B198 — tests creating a temp file on Windows now and then get "Access is denied" (2026-11-17)

**Tag:** tests · **Kind:** fix landed, not yet seen to hold

`tempfile::NamedTempFile::new()` (and `tempdir()`) in the shared temp root
failed on the `cargo test (windows-2025)` runner with `PermissionDenied`,
"Access is denied" (os error 5), before infr code ran: `infr-gguf`'s
`write_temp_gguf`, in `tests::zero_alignment_errors` (2026-11-30, `967f3e72`)
and `a_tensor_at_the_wrong_offset_is_refused` (2026-12-06, `959c43f4`), and a
local failure of `tests::unquantised_numel_is_never_rejected` (2026-11-17, no
message captured) may have been the same. Something on the host (antivirus, the
indexer) holding the fresh path fits; `tempfile` 3.27 tries a fresh name only
after `AlreadyExists` or `AddrInUse`, never after `PermissionDenied`. Every
`tempfile` constructor call in the tests (`NamedTempFile::new`, `tempdir`) now
goes through `infr_plat::test_support::retry_denied` (the `test-support`
feature), which retries a denial with a doubling wait (`DENIED_ATTEMPTS`,
`DENIED_BACKOFF`). **Not covered:** code that builds a path under
`std::env::temp_dir()` by hand, among them `infr-cli`'s `main.rs` sampling and
bench scratch files, `infr-core`'s `kernel_cache` tests, `infr-llama`'s
`hf_safetensors` `synthetic_dir`, `infr-testkit`'s `TempGguf`, the tolerance
oracle's refcache support, `infr-metal`'s `tests/pcache.rs` and `infr-cpu`'s
op-hash files (`grep -rn 'env::temp_dir()' crates` lists every one). None has
been seen to flake; wrap one in `retry_denied` only if it does. Never
reproduced, so a green run says little: if the failure comes back, it now comes
after the last attempt, which says the denial outlasts the backoff, and the next
step is a test-owned directory per test binary.

### B199 — llama.cpp divides by zero on a `deepseek4` file with no ratio-4 layer: reported (2026-11-17)

**Tag:** reference · **Kind:** upstream bug, filed

Filed as ggml-org/llama.cpp issue 32424. In the `llama_kv_cache` constructor the
DeepSeek branch sets `attn_rot_k` without the `n_embd_head_k_all > 0` check the
general condition has; for a model with no ratio-4 layer the indexer cache has
no layers and a head width of 0, the
`while (n_embd_head_k_all % (2*n_rot_k) == 0)` loop doubles `n_rot_k` until it
wraps to 0, and the next test divides by zero. The synthetic oracle files keep
their null tail layer (B-DSV4-ORACLE) until a llama.cpp with the fix is the
pinned reference; then that layer can go.

### B200 — what the CPU `Op::Linear` row-count identity slice left (2026-11-17)

**Tag:** tests · cpu · **Kind:** coverage gaps and recorded behaviour

`tests/linear_batch_identity.rs` holds every weight dtype's prefill `Op::Linear`
(F32, F16, BF16 and every `WEIGHT_QUANTS` format) to its one-row bits and to an
f64 reference under a bound derived from the int8 activation quantizer;
`kernels::batch_tier_tests` does the same for each x86_64 tier pairing. Q5_0 was
the one dtype that differed until its one row moved onto the int8 kernel (B201).
What it left:

- **Paths no switch reaches.** The kernel tier is chosen by runtime feature
  detection; `Op::Linear` has no config knob for it, so the op-level test runs
  only the host's own tiers (the kernel test covers the other x86_64 pairings).
  There are no NEON kernels: aarch64 runs the scalar ones, which macOS CI runs
  through both tests. `kernels.cpu.repack_mb` does not reach `Op::Linear` (its
  packed GEMM packs each call into scratch; the repack cache serves `Op::MoeFfn`
  only), so it is not a route to force here. `Op::Linear` has no bias; a bias is
  a separate op and was not part of this check.
- **What the int8 activation quantizer does at the edges** (`quantize_q8`,
  `quantize_q8_32`), the same on every route, so not a row-count difference: a
  block whose largest magnitude is so small that `127 / max` overflows (around
  3.7e-37 and below) gives every nonzero value the full code, an error of up to
  that maximum where the bound elsewhere is half a step; a NaN is dropped to
  code 0 (the f32 dtypes propagate it); an infinity sets the block scale to
  infinity and its codes to 0, so the block contributes NaN. Neither NaN nor
  infinity has a defined result there, so the identity tests do not feed them.
- **Not reviewed:** `Op::MoeFfn`'s row-count behaviour beyond what the V4
  fixtures pin (its int8 switch is documented in `docs/deepseek.md`), and the
  paged-weights route into `Op::Linear`, which reads the same bytes through
  another path.

### B201 — Q5_0 `Op::Linear` at one row: int8 activations chosen over f32 (decided 2026-11-17)

**Tag:** cpu · precision · **Kind:** decision made, alternative declined

**Was.** A one-row `Op::Linear` on a Q5_0 weight dequantized the row and took an
f32 dot, while several rows quantized the activations to int8 per 32-element
block and ran `vec_dot_q5_0_32_batch`, so Q5_0 was the one weight dtype whose
prefill and decode were not bit-identical (2.6e-3 of the output's `Σ|w·x|` on
ordinary rows of `tests/linear_batch_identity.rs`).

**Decision (owner, 2026-11-17): int8 activations at one row**, for consistency
with every other quantized dtype and decode speed, over the small distance to
llama.cpp that f32 keeps. Landed the same day: one row runs the batch kernel on
its own int8 activation, and the identity test checks Q5_0 bit for bit like
every other dtype. The options as weighed:

- **int8 at one row (taken).** Prefill and decode bit-identical, as for every
  other dtype; one-row `Op::Linear` 2.2-8.8x faster on 4096×4096, 4096×14336 and
  14336×4096 (CHANGELOG). Slightly further from llama.cpp's CPU logits: the
  reviewer's measurement on gemma-3-1b Q4_K_M (50 prefix lengths, one row per
  graph) gave mean KL 8.64e-3 for int8 against 7.04e-3 for f32, top-1 agreement
  45/50 against 48/50, int8 closer on 17 of 50 prompts, max |logit difference|
  between the two 1.315.
- **f32 for batches too (declined).** Closest to the exact sum, and bit-identity
  either way, but Q5_0 prefill would lose the int8 kernel. Measured (release,
  the generic dequantize-then-`dot` arm infr would fall back to, medians, two
  interleaved rounds, other builds sharing the machine), int8 against f32: 64
  rows 4096×4096 3.85 / 19.7 ms, 4096×14336 12.2-12.3 / 72.6-78.3 ms, 14336×4096
  12.6 / 74.2-75.2 ms; 512 rows 4096×4096 30.1-30.6 / 189-205 ms, 4096×14336
  103-123 / 624-716 ms, 14336×4096 111-123 / 578-767 ms: 5 to 7 times slower. A
  purpose-built f32 GEMM would narrow that; none exists.

**Context for the next time this comes up.**

- llama.cpp runs Q5_0 against int8 activations too (`ggml-cpu.c`:
  `[GGML_TYPE_Q5_0]` has `vec_dot_type = GGML_TYPE_Q8_0`), with an fp16 block
  scale (`block_q8_0`'s `ggml_half d`) where infr keeps the activation scale in
  f32, so the two still round differently.
- Cached models with Q5_0 tensors (read from their tensor-info headers):
  gemma-3-1b-it Q4_K_M, 117 (every layer's `attn_q`, `attn_k`, `ffn_gate`,
  `ffn_up`, and 13 `attn_v`); Qwen2.5-0.5B-Instruct q4_k_m, 133 (every layer's
  `attn_q`, `attn_k`, `attn_output`, `ffn_gate`, `ffn_up`, 12 `attn_v`, and
  `token_embd`, which is also its tied output head).
- Batched prefill stops one token short: the prompt's last token always runs as
  a one-row graph, so the first sampled token's logits come from the one-row
  path. The choice therefore moves `SeamModel::prefill_logits_cpu` and the CPU
  side of `prefill_matches_llama_debug_dump`, not only the decode steps.
- `Op::MoeFfn`'s one-row Q5_0 expert path stays on f32 activations on purpose
  (`int8_ok = rows >= 2 && !reference`, `crates/infr-cpu/src/moe.rs`); this
  decision is about `Op::Linear` only.
- What int8 activations cost in accuracy in general is B192.

### B202 — what the `infr_core::math` migration (plan 11, S2) left (2026-11-17)

**Tag:** cpu · determinism · math

- **Decision for the owner: `silu(-inf)` and `gelu_tanh(-inf)` are NaN.** The
  helpers reproduce the expressions the call sites always wrote,
  `x / (1 + e^-x)` (`-inf/inf`) and `0.5 x (1 + tanh(...))` (`-inf * 0`), so the
  migration changed no special value. The mathematical limits are 0 and `-0`.
  Returning them would touch every SiLU/GELU activation (`act_slice`, the gated
  norms, the short convolution, Metal's `act_fn`, the Diffusion-Gemma
  self-conditioning GELU) and needs the special-value tables in `docs/math.md`
  and `helper_special_values` changed; an `-inf` activation input is already a
  broken forward, so the gain is only that it would not turn into NaN there. The
  GPU shaders compute their own and were not checked.
- **`powf` is correctly rounded on every input tested, not proven** (see
  `docs/math.md`). Its production uses are RoPE's frequencies (`rope_freqs`,
  once per op) and the pager's Zipf shape; a proof needs a worst-case search
  over the pairs RoPE uses at least.
- **aarch64 is compiled, never run or measured.** CI's macOS job runs the grid
  hashes; the speed of the two-lane NEON path (the baseline tier there) against
  Apple's libm is unknown: run `bench_against_std` on a Mac (`docs/math.md`).
- **Not migrated to slices (scalar `math` calls, not hot):** the MoE router's
  sqrt-softplus, the hyper-connection sigmoids, DeltaNet's per-head gates,
  `Op::HeadGate` and `MoeSharedExpertAdd` (one sigmoid per head or row), the MLA
  rope's sines and cosines (per query, head and pair) and the Metal backend's
  host fallbacks. (Sinkhorn's softmax does use `exp_sub_slice`.)
- **`docs/synthetic-models.md` still argues that exact-token goldens are not
  portable** (its "Failure mode 2"). Plan 11 found the cause of the case it
  cites (the AVX-512 Q8_0 kernels, fixed in S4) and the CPU output is now the
  same on every OS, tier, thread count and chunk height tested; the section's
  advice (logits with tolerance, wide-margin weights) still holds for synthetic
  models, but its premise should be rewritten once CI's three systems have run
  the goldens.
- **What the S2 review checked only by reading.** The reviewer compared the
  branch op hash for op hash against a control (`origin/main` with every
  platform call rewritten one for one to scalar `infr_core::math`) across seven
  model families and the synthetic oracles. These paths were read but no run
  exercised them: `Op::Softcap`, the `Op::Softmax` op, `ArgmaxProb` and MTP,
  `MoeSharedExpertAdd`, diffusion and self-conditioning. The Metal backend's
  host math was compiled for aarch64, never run.
- **A decode `Linear` kernel's per-call time moves between builds that do not
  touch it.** gemma-3-1b's `Linear m=1 1152x6912 Q5_0` took 249-259 µs per call
  in two builds and 280-282 µs in a third (`INFR_PROF_OPS=1`, tg64, two
  interleaved rounds each, 2026-11-17), whose source differed from the second in
  the RoPE frequency cache (the one change on gemma's decode path), the math
  tier switch and its config type, `deltanet_scan` and the pager's Zipf shape:
  enough to move gemma's whole decode about 5%. A review found nothing in those
  changes on the one-row Linear path itself. Two guesses, neither confirmed:
  code placement (alignment of the hot loop), or the cache removing one
  allocation and free per RoPE op, which changes the allocator state and with it
  the address and alignment of the recycled activation buffer the Q5_0 Linear
  reads. Comparing that input's address mod 64 and mod 4096 in the two builds
  would settle the second. It means a decode A/B on this machine can show a few
  percent that belongs to neither side; a per-op profile shows where it lands.
- **`deltanet_scan` gaps a review found, neither reachable today.** Every shape
  in `deltanet_scan_bit_identical_to_serial` has `kd == vd`, so a transposed
  key/value dimension in the indexing would pass (real Qwen3.5 is square too).
  And `rows == 0` or a zero head dimension now panics in `chunks_mut` where the
  old form returned an empty result; the only producer (`runner.rs`) passes the
  batch size, and no zero-batch path was found.
- **Worth understanding: the int8 path amplifies last-bit differences.** Old
  against new decode logits on Qwen3-0.6B differ by up to about 1.2 absolute (KL
  up to 6e-2), from RoPE values that changed only in the last bit. The presumed
  mechanism is the int8 re-quantization of activations before each `Op::Linear`
  (a last-bit change moves a value across a rounding boundary of the int8 grid,
  a jump of one int8 step), but that is not confirmed. If it is the mechanism,
  it says how numerically sensitive the production int8 path is compared with
  `CpuBackend::reference()`, and a test that measures the amplification (one
  last-bit perturbation, logits distance on both paths) would put a number on
  it. Plan 11's Q8_0 fix (a last-bit change in one kernel's summation order)
  gave the same picture on Qwen3.5-0.8B (measured by the S3/S4 review,
  2026-11-17): before either golden forks, the top logit already differs by 0.07
  to 0.79 between `origin/main` and the branch; France forks at step 13 with
  top-two margins 0.62 and 0.22 on the two sides, the knight story at step 31
  with 0.034 and 0.099. This bears directly on plan 11's section 6: a GPU scored
  against the CPU reference must be teacher-forced and judged by
  distribution-level metrics, not by logit differences, which move this much
  from a last-bit change on the CPU alone.

### B206 — CPU speed from narrower datatypes: what is not int8 yet (2026-11-18)

**Tag:** cpu · perf · **Kind:** queued work, in this order

Quantized weights already run through int8 kernels on x86 (AVX2, AVX-512, VNNI)
with 8-bit activations. Where that is not yet the case, as reported by plan 11's
S3/S4 work and not re-read for this entry:

1. **aarch64: most families have no NEON kernel yet.** The `dotprod` tier
   (`kernels/neon.rs`) covers Q4_K, Q6_K and Q8_0, one-row and batch; CI's macOS
   leg holds them to the scalar bits (`tier_tests`, `op_hashes`) and prints
   their speed against scalar (`kbench:` lines); the `cpu-bench-macos` job
   prints the whole model's (`mbench:`). Measured on shared runners on
   2026-11-19 (`docs/math.md`, aarch64, has the tables; the figures are in
   `perf/cpu.md`). **Next for prefill: an aarch64 packed or tiled GEMM** for the
   batch path; that this is where prefill time still is, is an inference from
   the low prefill gain and speed, not a measured profile. Still scalar on
   aarch64, in rough order of use: Q5_K (`Q5_K_M`), the native-32-block batch
   family (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 below 256 wide, IQ4_NL, MXFP4, NVFP4),
   Q3_K, Q2_K, IQ4_XS, the grid and ternary formats, and the f32/f16/bf16 dots.
   Also left: a NEON form of the Q4_K 2- and 8-row tiles (they run the batch
   kernel row by row, so each activation load serves one weight row where the
   AVX-512 tile's serves eight) and of the packed GEMM; an `i8mm` tier (`smmla`
   multiplies 2x8 by 8x2 bytes, a natural fit for the batch tiles, but its
   intrinsics are not stable Rust as of 1.100). **Unresolved: what the batch
   tiles' scale hoist (`b0dbceea`) did to speed.** Across two CI runs on
   different runner sessions, whose scalar baselines differ by 20 to 70%, the
   Q4_K and Q6_K batch ratios rose (2.57 to 3.04, 4.61 to 5.08) and Q8_0's fell
   (1.68 to 1.27); two runs cannot attribute that to the hoist. If the Q8_0
   batch kernel matters, the owed check is a controlled before/after in one
   process: both variants timed side by side, rounds interleaved. Issue 100's
   Mac owner can give quiet-machine figures: the commands in `docs/math.md`,
   aarch64.
2. **One-row MoE**: done; one-row `Op::MoeFfn` takes the int8 expert kernels
   (CHANGELOG), and decodes about 2% faster than the f32 path did on
   Qwen3-30B-A3B and ERNIE-4.5-21B-A3B (`docs/cpu-activations.md`, MoE models).

### B204 — what plan 11's S3/S4 (tier, thread and row identity) left (2026-11-17)

**Tag:** cpu · tests · ci · **Kind:** coverage gaps and open items

- **The CI cache will exceed its limit.** The repository's Actions cache was at
  10.52 GB before this work (`gh api`, 2026-11-17), with the old `-v2` Linux
  models entry still live; the golden steps add about 2.3 GB once `-v2` is
  evicted. Eviction is least-recently-used, so rust-cache entries will churn.
  The Windows models entry also stores Qwen3-0.6B a second time, beside the
  smoke job's `hf-windows-smoke-qwen3-06b-q4km-v1`; sharing one entry would save
  about 370 MB (see B197).
- **No test stops `CpuBackend::execute` from always taking the uncapped copy.**
  Every tier gives the same bits, so `op_hashes` and the capped goldens would
  still pass. A review confirmed the routing by planting a bit flip in an
  AVX-512 kernel (seen at `avx512` and uncapped, not at `avx2` or `scalar`). The
  missing test: run `execute` under a per-thread tier on a one-thread pool and
  assert the recorded tier. Likewise the uncapped half of `tier_tests` records
  no tier, so an uncapped copy that fell to scalar would be a slowdown no test
  sees.
- **The two interpreter copies decide "AVX-512 is present" differently.** The
  uncapped dispatch checks only `avx512bw`, as before; `SimdTier::Avx512` and
  `capped()` require F, DQ, VL and BW. On a machine that hides DQ or VL (some
  VMs) a ceiling of `avx2` would leave `capped()` false and the uncapped copy
  would still run AVX-512 kernels. Bits are unaffected; using one feature set in
  both costs nothing on a native build.
- **Thread counts: one threshold case does not vary its split.** `op_hashes.rs`
  now has a case past each pool threshold, but the lightning-indexer case splits
  into the same tasks at every thread count (its comment says otherwise). By
  reading, every parallel op partitions outputs and never splits one reduction
  across tasks (`Argmax`, `ArgmaxProb` and the samplers run serially).
- **`mul_add_exact` tests double rounding only in its constructed cases.** A
  random input lands on a halfway trap with probability around 2^-28, so the
  random cases do not test it; infinity and NaN inputs are not tested.
- **The goldens are weak detectors on their own.** A one-bit error planted in a
  Q8_0 batch kernel left the Qwen3 and Qwen3.5 golden tokens unchanged; the
  op-hash suite and the row-identity test caught it.
- **`docs/math.md` groups the synthetic LFM3 row test with heights 512/7/3/1;**
  that test uses 64/5/3/1.
- **Not traced: gemma-3-1b decodes faster on native builds** (tg64 about 41 on
  `main` against 45-46 on this work), level on baseline builds. See
  `docs/math.md`.
- **The interpreter is compiled twice.** infr-cpu's release `.text` grew from
  952 KB to 1160 KB with the two copies (833 KB on `main` before the ceiling).
- **The ±0/NaN audit's harmless sites** (`docs/math.md`, "Identity across tiers,
  threads, row counts and architectures"): softmax and attention row maxima, the
  lightning indexer's `d.max(0.0)` ReLU, the SwiGLU clamp's `gate.min(limit)`,
  the int8 quantizers' `|x|` maxima. If one of them is ever used for more than
  an `exp(x - max)` offset or a sum term, revisit it.
- **No NEON kernels.** aarch64 runs every family's scalar kernel. A NEON tier
  must compute the scalar expression; `kernels/tier_tests.rs` will hold it to
  that once it is a tier `crate::simd` dispatches.

### B207 — what the GPU tolerance gate (plan 11, G1/G2) cannot see, and left (2026-11-18)

**Tag:** gpu · tests · tolerance · **Kind:** coverage gaps, findings, decisions

`docs/gpu-tolerance.md` describes the gate; `tolerance::table::TABLE` holds its
values. What it leaves:

- **The production CPU's first-token row is wrong on SmolLM3-3B, and the
  production CPU is far from the reference elsewhere on gemma-3 and ERNIE.** Not
  noise and not the harness: the reviewer of this slice forced the reference's
  tokens through the production CPU on SmolLM3-3B and found every large KL at
  position 0 (prompt "Write…": KL 4.88; reference top-1 `"system"` at p=0.996,
  production top-1 `"bdb"` at p=0.169, its logits collapsed to [-13.5, 13.8];
  the other two prompts 3.33 and 1.92 at position 0), every later position at
  most about 2e-2. The measurement here (`measure_gpu_tolerance`, RX 7900 XTX
  native, CPU production against the CPU reference, worst KL at the first two
  positions / worst from position 2 on, per prompt 0, 1, 2):

  | Model            | First rows                         | From position 2 on              |
  | ---------------- | ---------------------------------- | ------------------------------- |
  | SmolLM3-3B       | 1.92, 4.88, 3.33 (all position 0)  | at most 2.0e-2                  |
  | gemma-3-1b       | 7.9e-3, 4.6e-2, 1.88 (pos 1, 1, 0) | 2.2e-2; **1.35 (pos 13)**; 0.97 |
  | ERNIE-4.5-0.3B   | 0.60, 0.27, 0.84 (all position 0)  | 0.22 (decode, pos 36); 0.12     |
  | Qwen2.5-0.5B     | 2.2e-2, 0.10, 5.1e-2               | at most 1.6e-2                  |
  | LFM3-1.7B Q4_K_M | 5.2e-2, 0.10, 9.9e-2               | at most 4.5e-2                  |
  | Qwen3-0.6B       | 7.5e-2, 7.7e-2, 3.7e-2             | at most 6.1e-2                  |
  | Qwen3.5-0.8B     | 2.6e-2, 8.7e-3, 6.8e-2             | at most 3.4e-2                  |

  On the same rows the shipped int8 GPU stays within 0.33 (gemma-3 position 0)
  and 8e-3 (SmolLM3). **Cause proven and fixed (2026-11-18):** `quantize_q8`
  took one scale per 256 activations, so the first token's massive-activation
  dimensions rounded the rest of their blocks to 0 or ±1; it now splits such
  outliers into a sparse part, and position 0 is at its steady-state order on
  every model above that was measured (`docs/cpu-activations.md` has the
  evidence, the options and the before/after tables). gemma-3's large distances
  away from position 0 are not outliers: B209 owns them. The table above was
  taken before the fix; the tolerance table's CPU-side rows were not re-run.

- **The int8 class only catches gross bugs.** With the int8-activation kernels
  on (the shipped default for every quantized model) the GPU's own activation
  quantization is two to three orders of magnitude larger than its float
  rounding. On Qwen3-0.6B (RX 7900 XTX, static decode path) an RMSNorm epsilon
  ten times too large and a 1% scale error on every block of one `ffn_down`
  tensor left the int8 run's distance where the clean run's is (steady KL
  1.35e-2 and 1.46e-2 against the clean run's 1.47e-2), so no bound on that run
  can see them, even after the first rows got their own bound; the int8-off
  (`vulkan_float`) run caught both. A bug that lives only in an int8 kernel is
  that run's blind spot: it is left to the op-level bounds (`seam_op_parity`'s
  `*_within_int8_bound`, `i8cm_kq_matches_its_decomposition`). An op-level check
  for each int8 kernel against its own decomposition, for every family the
  tuning table can switch, is what would close it.
- **A single mis-scaled block is invisible** (one Q4_K block's scale times 1.01:
  every metric at half its bound or less in both classes). Only a weight-level
  check (the dequant parity tests) covers it.
- **What the mutation demonstrations (G3) do not cover.** They are committed
  (`infr-llama`'s `mutations` feature, `tests/planted/`) and ran on both GPUs of
  the Linux machine:
  - **The GPU demonstrations are in no CI job**: they need a GPU. CI runs the
    CPU one (`planted_bugs_fail_the_gate_on_the_cpu`) and clippy with the
    feature, on the Linux legs of the `test` and `clippy` jobs.
  - **Not planted:** a dropped bias (q/k/v bias, Qwen2.5), any bug with the q8
    KV cache, any bug in a real MoE model (the synthetic MoE takes the router
    bias and two in its routed expert banks; its batched and int8 expert kernels
    never run), and any model but Qwen3-0.6B, gemma-3-1b, ERNIE-4.5-0.3B F16 and
    the synthetic ones. Bugs (a) and (b) opt their graphs out of the replayed
    decode, so the replayed decode never runs with either of them planted; every
    other bug reaches it.
  - **Two catches on the synthetic llama are thin.** In the CPU demonstration
    (c) is caught at a worst KL of 1.19x its bound (and a logit deviation of
    4.43e-3 against 3.9e-3), and (d) only on mean KL, at 1.43x (worst KL 0.73x).
    They are the first to turn into misses if the synthetic model or its row
    changes.
- **Routed-expert (MoE) models are forced along the reference's routing; what
  that leaves** (2026-11-23). A router near tie used to throw the comparison
  off: on the synthetic MoE both RADV GPUs select another expert at position
  107, layer 0, where the CPU reference's margin is 2.14e-4 of selection
  probability, and every later row inherited it (worst KL 2.87e-3 scored, 0.371
  at the position itself). A forced run now takes the reference's expert
  selections as well as its tokens (`Op::MoeFfn::expert_ids`), reads back what
  each of its own routers would have selected (`Op::MoeRoute`), and the gate
  holds those selections to the row's `route_near_tie`
  (`tolerance::metrics::RouteScore`); the synthetic MoE has a row and a gate
  test (`gpu_seam_tolerance_synthetic_moe`), and `docs/gpu-tolerance.md` has the
  mechanism, the measurements and the planted bugs. Open:
  - **No real MoE model has a row or a gate test; the routing investigation is
    done, the decision is the owner's** (2026-11-25, `docs/gpu-tolerance.md`,
    "MoE routing, int8 against float", which has the tables and commands).
    ERNIE-4.5-21B-A3B and Qwen3-30B-A3B Q4_K_M (`measure_gpu_tolerance`, keys
    `ernie-21b-moe` and `qwen3-30b-moe`) on both RADV GPUs, forced and unforced.
    Verified in code: no router dispatch in `adapter.rs` reaches an int8 tier,
    whatever the router's dtype, and the router reads the f32 `hn` before the
    experts quantize theirs. Both files ship `ffn_gate_inp` as F32, which takes
    `linear_f32r_*` in the shipped and the Float runs alike (kernel lists read
    for both models). So "the router fed float activations" is what ships; no
    switch was built (it would select no other kernel), and the int8 error
    reaches the routers through the hidden state. Forced, shipped runs select
    differently at 242 to 574 selections (margins up to 3.2e-2 on ERNIE, 1.7e-2
    on Qwen3-30B-A3B), Float runs at 8 to 23 (up to 2.7e-5 and 3.4e-4). The
    upstream share is per device: on the RX 7900 XTX the routed experts' int8
    batched prefill GEMM is the larger part and the dense decode GEMVs the rest;
    on the integrated GPU the dense prefill GEMM (the int8 `mmq` tile of
    `nc_gemm_choice` whenever `i8_dot` is on and `mmq_fallback` is not off)
    carries most of it: with the other two float 353 (ERNIE) and 389
    (Qwen3-30B-A3B) selections still differ, and with `mmq_fallback` off as well
    13 and 14, the Float run's figures exactly
    (`gpu-ub32-both-float-nofallback`, measured directly). The decomposition is
    closed on both devices. **Recommended: keep the default as shipped; give the
    Int8 class of a real MoE row no routing check (its near tie would have to be
    4.9e-2 on ERNIE and 2.5e-2 on Qwen3-30B-A3B, about three times a uniform
    share, which holds nothing) and let its Float rows carry the routing, at
    4.0e-5 (ERNIE) and 5.1e-4 (Qwen3-30B-A3B) by the 1.5x rule.** That needs
    `route_near_tie` to be settable per class to "not checked", which `Entry`
    cannot say today (`None` means "no router"). The owner may prefer instead to
    move MoE models to float kernels, or to take the next item's upstream fix
    first; what either costs is unmeasured. Adding a row is a measurement plus a
    `gpu_seam_tolerance_*` test; whether the gate should carry a 13 to 19 GB
    model is the owner's call (on the integrated GPU the test's memory rule
    needs about 39 GB of free host memory for ERNIE, about 50 GB for
    Qwen3-30B-A3B).
  - **The GPU activation quantizer, measured and partly built (2026-11-25,
    `docs/gpu-tolerance.md`, "The routed experts' outlier quantizer").**
    Simulated on the CPU reference's own expert activations (a scratch
    instrumentation of its expert banks, not committed): (b) f32 scales and sums
    change nothing; (a) carrying a 32-block's largest value exactly when it is
    over 16 times every other fixes the first rows (Qwen3-30B-A3B 3.4e-2 to
    2.5e-4) and lowers the forced KL; (c) 16- and 8-element blocks only shrink
    the first rows (9.4e-3, 3.4e-3) but are the one lever on the routing gap (8
    elements: 314 to 188 selections differing on Qwen3-30B-A3B). (a) is built
    behind the tuning parameter `quant_q8.experts_hi` (on by default since
    2026-11-26): `quant_q8.comp -DHI` and the Q4_K/Q6_K resident expert tiles
    `-DACT_HI`, switched in `Op::MoeFfn`'s resident batched arm. Left: the
    prefill and decode A/B (commands in the doc); the paged expert path (`_xpg`)
    and the other expert formats keep the shipped quantizer; the integrated
    GPU's int8 dense prefill GEMM (`nc_gemm_choice`'s `mmq` tile), the larger
    share of that device's gap, has no outlier handling, nor do the dense decode
    GEMVs; Windows has run none of it. The ratio (16, the CPU's) is a trade the
    simulation puts close: 8 takes a little more of the steady KL.
  - **Decode and prefill cost of the float alternatives: timed once, not in a
    quiet window** (`docs/gpu-tolerance.md`, "Cost"). A quiet window is still
    owed; the A/B commands are in `docs/gpu-tolerance.md`. The router itself
    costs the same in every configuration (one F32 GEMV per routed layer per
    token, no activation pass). Float loses the int8 dense decode GEMVs and,
    with `i8_dot` off, the routed experts' batched prefill GEMM altogether
    (every chunk then takes the per-row small-batch path), so its prefill cost
    may be large.
  - **Qwen3-30B-A3B's first rows are far off on the shipped GPU path**: 3.8e-2
    (RX 7900 XTX) and 3.9e-2 (integrated GPU) in the first two positions, three
    times the CPU production's 1.1e-2. Cause found: position 0's massive
    activations make the other 31 elements of their 32-block quantize to 0 in
    the routed experts' activations. Fixed with `quant_q8.experts_hi` on (2.5e-4
    and 1.3e-3, the rest on the integrated GPU being its int8 dense prefill
    GEMM); on by default since 2026-11-26, so the shipped path no longer has it.
  - **The CPU production path is far from the reference on both MoE models**:
    forced along the reference's routing, 1003 (ERNIE) and 1135 (Qwen3-30B-A3B)
    selections differ, at margins up to 1.5e-2 and 1.8e-2, and the worst KL from
    position 2 on is 3.3e-2 and 5.2e-2, against at most 1.3e-2 and 3.4e-3 on the
    shipped GPU. Candidate causes, inferred: `quantize_q8` takes one scale per
    256 activations where `quant_q8.comp` takes one per 32; the outlier split
    acts only above `HI_RATIO`; and the CPU quantizes every K-quant `Linear`,
    the prefill's attention projections included, where the RX 7900 XTX keeps
    its dense prefill on f16 cooperative-matrix GEMMs. **Partly tested**
    (`cpu_act_quant`'s `per_position_against_the_reference`, its own four chat
    prompts and 8 decoded tokens, routing forced, the simulation on dense
    `Linear`s only, the expert banks and the router left float): the CPU
    reference with its dense activations round-tripped through production's rule
    (`256:2:16:127:1`) measures a mean KL from position 2 on of 1.8e-3, 1.9e-3,
    4.2e-3 and 8.5e-4 on Qwen3-30B-A3B's four prompts (production: 4.0e-3,
    2.6e-3, 4.9e-3, 1.9e-3), and through 32-element blocks (`32:0:0:127`)
    3.9e-4, 4.2e-4, 7.6e-4 and 2.7e-4; on ERNIE 2.8e-3, 2.9e-3, 3.7e-3, 7.8e-4
    (production 4.5e-3, 3.7e-3, 3.8e-3, 1.05e-3) against 6.3e-4, 4.5e-4,
    6.25e-4, 1.4e-4. So the dense `Linear`s' 256-element blocks carry much of
    production's distance and 32-element blocks would cut that part three to
    seven times; the rest is the expert banks, which the simulation does not
    reach (`linear_tap::simulated` is read in `Op::Linear` only). Routing
    selections were not counted in the simulation. Next: the same with the
    expert banks simulated, then a decision on the CPU block size with its speed
    measured.
  - **Unforced KL is a poor measure on a routed-expert model**: Float runs left
    on their own routers measure up to 5.0e-2 (Qwen3-30B-A3B, integrated GPU),
    worse than the shipped run's 2.2e-2 there. At that row (prompt 2, prefill
    position 163) the routers first part from the reference's at layer 16 on a
    4.1e-6 margin and nine later layers of the position follow; that the KL
    comes from those differences is inferred, not shown by flipping one
    selection. Any user-facing comparison of the two classes should use top-1
    agreement or a forced run.
  - **The routing near tie has no rule for a model that never selects
    differently.** The synthetic row's is 1.5 times the one legitimate
    difference seen. A row whose legitimate runs show none would get 0 by that
    rule, and then fail on the first device that does differ at a real near tie.
    The top-1 near tie has a floor for this (0.25 nats, 1 nat); a floor in
    selection score would have to be argued per model, since a router's margins
    scale with its expert count. Not decided.
  - **Windows has run none of it**: the row, the gate test, the own-routing
    check and the planted bugs are RADV only.
  - **A paged MoE model cannot be forced.** `execute_paged_moe` (Vulkan) refuses
    `expert_ids`, so a forced run of a model whose experts are paged fails with
    that error instead of running. Implementing the supplied selection there is
    the change.
  - **`Op::MoeRoute` on Vulkan repeats the router dispatch of the `Op::MoeFfn`
    lowering** (the choice between `linear_native`, `linear_f32` and `linear` by
    the router's dtype) so that no existing line of the adapter moved.
    **[read]** That choice is now written out in
    `crates/infr-vulkan/src/adapter.rs` at each of: the `Op::MoeRoute` arm of
    `lower_op`, the batched branch and the small-m branch of its `Op::MoeFfn`
    arm, and `execute_paged_moe`. They must stay in step. The one drift guard,
    `gpu_seam_tolerance_own_routing_is_the_selection_it_runs`, runs the
    synthetic model one token at a time: it covers the small-m branch with an
    f32 router (`linear_f32`) against the `Op::MoeRoute` arm, and neither the
    batched branch, nor the paged path, nor a quantized or f16 router. The fix
    is one helper that every one of those sites calls. Not done in this slice:
    it moves existing lines of a file a Windows session is working in.
  - **Vulkan reads back the selection, not the scores** (`moe_topk` does not
    write them; `Op::MoeRoute::dst_scores` is refused there), so only a CPU run
    can be the reference of a routing comparison. Metal refuses `Op::MoeRoute`
    by name: a `ForcedOn::Metal` arm needs it implemented first.
  - **The dual dense-and-MoE layers** (gemma-4 MoE, DiffusionGemma) emit the
    same readback and take a supplied selection through the same helper
    (`emit_route`), and no such model is cached here: **not run**.
  - **A forced run does not run the path from a router's own pick into its
    experts.** Its expert kernels read the supplied ids. That the two paths
    compute the same bits is shown on the synthetic model only (the own-routing
    check above, replayed and static decode, both GPUs), not on a batched
    prefill and not on quantized expert banks.
  - **A 1% scale of one layer's routed down bank is missed** by the synthetic
    row (0.35 of the KL bound and 0.77 of the mean bound on the CPU reference;
    1.36 times the mean bound on both GPUs, where the device's own distance adds
    to it). The shared expert beside the bank is not scaled.
- **Gate and up swapped (e) gives NaN logits on the RX 7900 XTX and finite ones
  on the integrated GPU** (both RADV, Qwen3-0.6B, both classes; KL 620x and
  3.3e5x its bound on the integrated GPU). The gate fails either way; why the
  two devices handle the same overflow differently is not looked into.
- **gemma-3-1b's rows were re-set on RADV; what that leaves** (2026-11-23, Linux
  7.3.5-arch1-1, Mesa `mesa` and `vulkan-radeon` 26.3.1-2, headless, no
  compositor running). Its Float check is split in two
  (`PathClass::FloatNoCoopmat`, the fine row, scored with the cooperative-matrix
  tier off, and Float, now a smoke row for the f16 cooperative-matrix prefill
  path), its Int8 smoke row's near tie is raised, gemma-3 is a planted-bug
  target (`gpu_planted_gemma3`), and `gpu_seam_tolerance_gemma3` passes on both
  RADV GPUs with no environment knob (`docs/gpu-tolerance.md`, "The table" and
  "Mutations", has the values and both sides of each gap). Open:
  - **Windows has not run the new rows.** FloatNoCoopmat is set from RADV alone
    (worst KL 8.81e-4 on both GPUs): no Windows run of the
    `gpu-float-nocoopmat*` configurations exists. The one older Windows figure
    that may be of this path, the integrated GPU's Float worst of 1.6e-3 quoted
    under "Against Windows" below, has no printed run behind it, is from the
    code of 2026-11-18, and is of this path only by inference (that device took
    the non-coopmat GEMMs on Qwen3); it set nothing, and would sit inside the KL
    bound. Owed on the Windows box: `gpu_seam_tolerance_gemma3` on both GPUs,
    and `measure_gpu_tolerance` for gemma with the three `gpu-float-nocoopmat*`
    configurations, natively and with wave64 forced. A run outside the row there
    is a finding to investigate, not a reason to widen it.
  - **The fine row's gap to (d) is thin.** A 1% scale of one layer's FFN output
    (on gemma the post-FFN norm's gain, `blk.10.post_ffw_norm`: the norm absorbs
    a scale of the whole `ffn_down`) measures a steady worst KL of 2.6e-3 on the
    CPU reference against the clean reference and 2.3e-3 on both GPUs: 1.26
    times the row's KL bound. It also fails the first rows' mean KL (2.5 times
    its bound on both GPUs, where the legitimate value is 1.6e-6 against a bound
    of 1.2e-4) and the steady cosine (1.5 times its bound's distance from 1).
    (c), the epsilon, is 14 times over the KL bound.
  - **gemma's Int8 smoke row does not hold at moved prompt ends, so those runs
    set none of it.** With prompt 1 ended early (`INFR_TOL_SPLIT`), so that
    position 13 and its neighbours are int8 decode rows, the RX 7900 XTX (native
    lanes, `gpu`) measures a decode worst KL of 0.618 (ended after 10 tokens,
    position 13; mean 9.0e-2, logit deviation 0.165) and 0.70 (after 12,
    position 40; mean 8.8e-2, deviation 0.192, cosine 0.546): over the row's
    steady KL, mean and deviation bounds, with a top-1 miss at a 1.349-nat
    reference margin (after 10, position 22, where the GPU's choice is 1.96 nats
    under the reference's), wider than the near tie. On the integrated GPU the
    prefill mean goes over its bound with prompt 2 ended after 16 tokens
    (3.46e-2 over 13 rows) and after 4 (4.0e-2, one row), and with prompt 1
    ended after 16 (3.2e-2); its worst KL there is 0.478 (prompt 1 after 12,
    position 13), inside. No gate configuration ends a prompt there, but a
    different prompt set could. Position 13 of prompt 1 is the row the
    production CPU misses by 1.35 (the table at the top of this entry; B209).
    Not looked into: whether the int8 decode GEMVs' distance on that row is all
    activation quantization. Needs a decision: re-derive the whole row with the
    moved ends in (it then admits more than it does now), or find why those rows
    are that far first.
  - **The Int8 row's margins at the gated prompt ends are thin on the integrated
    GPU.** Configuration `gpu` (the RX 7900 XTX with wave64 forced gives the
    same digits): worst KL 0.310 at prompt 1, position 13, against the 0.26 the
    row was set from on Windows, 1.7 times under the bound; mean KL 1.65e-2,
    1.63 times under; logit deviation 0.115, 1.30 times under. The rule asks for
    2, 2 and 1.5. Only the steady near tie was re-set (1.5 times the 1.185-nat
    miss at prompt 2, position 179).
  - **The coopmat-free runs repeat the Float runs on a device without the
    tier.** Where the Float run builds no cooperative-matrix GEMM (the
    integrated GPU; any device with wave64 forced) the three
    `gpu-float-nocoopmat*` runs build the kernels the three `gpu-float*` runs
    built and measure the same values, and gemma's test went from 116 s to 202 s
    on the integrated GPU. The obvious option: skip them when the two kernel
    lists are equal, which
    `gpu_seam_tolerance_nocoopmat_runs_build_no_coopmat_gemm` already computes,
    and hold the Float runs to the fine row there instead. Not done in this
    slice.
  - **The f16 cooperative-matrix prefill path's accuracy cost is unfixed.** On
    the RX 7900 XTX under RADV gemma-3's Float configurations measure a worst KL
    of 1.02e-2 (prompt 1, position 13) where the f32-operand path measures
    7.14e-4, and no tuning row matches RADV (B231), so the card's Int8
    configurations prefill on the same f16 GEMMs. The product option: run the
    first positions of a prefill through f32-operand kernels. It would help
    every cooperative-matrix device, Windows included; but the simulation below
    says a handful of rows is not reliably enough (three held, four to eight did
    not, of this prompt's 32), so it is a kernel-selection change with a
    prefill-speed cost on short prompts, unmeasured on any GPU, in code another
    session owns. Its size is not known until the first-rows curve is taken on a
    GPU and on more than one prompt. The evidence, all from before the rows were
    re-set ("the bound" below is the Float row's of the time, 6.4e-3 worst KL):
    - _Which kernels **[ran]**: the cooperative-matrix f16 prefill GEMM path._
      With `kernels.vulkan.coopmat` off (`gpu-float-nocoopmat`, the whole
      cooperative-matrix tier) position 13 measures 7.14e-4 and position 40
      4.22e-4, what `Vulkan1`, which has no cooperative matrices, measures. The
      two runs build the same kernels except `native_gemm_warp_q4k_sk_ag`,
      `_q6k_sk_ag`, `_q8_0_sk_ag`, `_q8_0_n128_ag` (or its `_bm16` build),
      `_q5_0_n128`, `splitk_reduce` and `store_f16` on one side and `native_q4k`
      on the other; every decode and attention kernel is in both lists, so
      decode runs the same kernels in both. (Forced wave64 selects the same f32
      prefill kernels and is not a second sample.) Turning off the attention
      warp kernels, `nc_fa`, the small row tiles, or staging A directly, and
      prefill chunks of 8, 16 or 32 rows, change no digit.
    - _Where it enters **[ran]**: through the KV of the first few positions, not
      through row 13's own prefill._ `INFR_TOL_SPLIT` ends the prompt early, so
      later positions are decode rows on kernels both configurations share.
      Position 13 / position 40 with the cooperative-matrix GEMMs on, by the
      number of rows the batched prefill ran: 3 rows 8.73e-3 / 6.55e-3; 4 rows
      7.42e-3 / 6.37e-3; 5 rows 1.03e-2 / 6.91e-3; 7 rows 5.86e-3 / 4.67e-3; 9
      rows 7.09e-3 / 6.13e-3; 11 rows 6.30e-3 / 5.23e-3; 13 rows 5.87e-3 /
      5.12e-3; 15 rows 1.02e-2 / 8.13e-3; 19, 23 and 27 rows 1.02e-2 / 7.85e-3,
      7.45e-3, 7.69e-3; all 32 rows 1.02e-2 / 7.87e-3. With only positions 0 to
      2 through those GEMMs the distance is already most of the whole, and from
      15 rows on position 40 stays within a tenth of its final value. The same
      splits with the tier off: 4.11e-4 / 2.90e-4 (3 rows), 6.19e-4, 8.07e-5,
      3.27e-4, 4.27e-4, 8.81e-4, 7.36e-4, then 7.14e-4 from 15 rows on (position
      13), so the f32 path's own value at that row moves elevenfold with where
      the prompt ends.
    - _Mechanism: f16 operand rounding, inferred, with a simulation that
      supports it **[ran, CPU]**._ The swap above changes kernel, tiling,
      summation structure and operand type together, and no f32-operand build of
      the cooperative-matrix kernel exists to hold the rest fixed (its operand
      type is a shader define with f16 and bf16 values only; whether the device
      enumerates an f32 cooperative matrix was not checked). What was run
      instead holds the kernel and changes only the operands, on the CPU: the
      reference backend with a scratch hook (not committed) that rounds the
      activations and the decoded weights of every batched-prefill `Op::Linear`
      to f16, to nearest even, and still takes its exact f32 dot. Against the
      unmodified reference that run measures 3.44e-3 at position 13 and 2.04e-3
      at position 40 (weights alone 5.08e-3 / 4.13e-3, activations alone 2.17e-3
      / 1.79e-3). The GPU's Float run scored against it measures 1.82e-3 and
      1.89e-3, where against the unmodified reference it measures 1.02e-2 and
      7.87e-3. So operand rounding alone produces a distance of this order on
      these rows and accounts for most of the GPU's; it is not shown to be all
      of it.
    - _How few rows matter **[ran, the same simulation]**._ Rounding one
      position's rows only: position 0, 2.14e-3 / 1.11e-3; position 1, 2.25e-3 /
      1.41e-3; position 2, 3.3e-4 / 1.8e-4; positions 3, 5, 8 and 12, at most
      3.6e-4 / 1.6e-4; position 13 itself, 6.6e-4 / 4.9e-4; positions 14, 15, 16
      and 20, at most 2.9e-5 at position 40. Keeping the first N positions exact
      and rounding the rest: N=1 2.35e-3 / 1.60e-3; N=2 4.48e-3 / 3.06e-3; N=3
      1.84e-4 / 2.68e-4; N=4 1.27e-3 / 1.26e-3; N=6 3.09e-3 / 2.08e-3; N=8
      2.31e-3 / 1.90e-3; N=10 4.6e-5 / 5.5e-5; N=12 3.4e-4 / 2.8e-4; N=14, 15
      and 16 at most 6.5e-5 at position 40. Positions 0 and 1 each carry about
      as much as the whole, the effects do not add, and no N under 10 holds the
      distance down reliably (N=3 does, N=4 to 8 do not). One prompt of one
      model; on the GPU only the complement was run (the split curve above).
    - _What the driver computes, as far as it was probed **[ran]**._ One
      variant, `native_gemm_warp_q4k_n128_ag`, at one shape (64 x 512 x 256) on
      synthetic operands, against host models: weights rounded to f16 to nearest
      even, exact products, summed: relative L2 1.66e-6; weights truncated to
      f16: 3.6e-4; products rounded to f16: 6.6e-5. gemma's failing value comes
      through the `_sk_ag` builds with `splitk_reduce`, `q5_0_n128` and
      `q8_0_n128_ag`, which were not modelled. In the gate on this device
      `recorder::tests::matmul_native_splitk_f16_matches_cpu` (a split-K build
      within its own 5e-2 absolute bound) and
      `gemm::tests::warp_gemm_matches_cpu` (the generic `gemm_warp` kernel, not
      a native-block one) pass; neither bounds rounding.
    - _The value moves with the summation **[ran, one reordering]**._
      `INFR_TUNE=split_k.fixed_grid=0` turns split-K off (the `n128_ag` builds
      run in place of `sk_ag` and `splitk_reduce`): position 13 measures 4.18e-3
      and position 40 1.98e-3, inside the row, and under the shipped int8 decode
      position 62 goes from 2.29e-2 to 0.112 with three top-1 flips. That is one
      sample (the other `split_k` settings tried changed no digit), and it does
      not exclude that the split-K path is the less accurate of the two. Read
      from the shader, the two builds differ in the order of the f32 sums over
      the same f16 operands; that a difference of that size moves this row by
      2.4 times is an inference, supported by the split curve, where position 13
      ranges from 5.86e-3 to 1.03e-2 with split-K unchanged.
    - _Why int8 on and off agree._ No row of `tuning/table.toml` matches RADV
      (B231), so the int8 cooperative-matrix GEMM is off and the Int8
      configurations prefill on the same f16 GEMMs as Float: the identical
      1.022885e-2.
    - _Against Windows._ The same card and kernel family measured a Float worst
      of 3.2e-3 there (position 40), against 3.0e-4 with wave64 forced and
      1.6e-3 on the integrated GPU, and it set the bound. Why that run is lower
      than this one was not established.
  - **The dp4a K-quant prefill GEMM is the far int8 kernel on the integrated
    GPU.** Configuration `gpu`, prompt 2 (180 tokens), position 179, the first
    decode row, flips its top-1 at a 1.185-nat reference margin (KL there 0.18);
    the near tie now admits it. Every Float configuration measures 3.1e-6 at
    that position.
    - _It does not follow the end of the prompt **[ran]**._ Ended at 150 tokens
      (position 179 a decode row 30 past the boundary) it measures 0.200 and
      flips; at 170, 0.170 and does not; at 183 and 190 (position 179 a
      batched-prefill row) 0.166 and does not.
    - _It is the KV the dp4a K-quant prefill GEMM wrote **[ran]**._ With
      `kernels.vulkan.dp4a_kq` (now `gemm.dp4a_kq`) off (`gpu-no-dp4a-kq`:
      `native_gemm_dp4a_q4k` and `_q6k` are the only kernels that drop out,
      their weights then taking `native_gemm_mmq_q4k_streamed` /
      `_q6k_streamed`, still int8 activations, and the int8 decode GEMVs
      unchanged) position 179 measures 2.17e-2 and does not flip, the decode
      phase's worst KL goes from 0.180 to 2.17e-2 and the prefill's mean from
      1.53e-2 to 5.9e-3. Positions 0 to 2 keep their values to every digit
      (0.68, 0.81, 0.18), which was not explained. This is a lead for the entry
      below on gemma's int8 distance on this GPU: the far kernel is the dp4a
      K-quant GEMM, not the `mmq` one.
    - Position 179 is the last token of the prompt, where the reference's top
      two candidates are 1.185 nats apart; a KL of 0.17 to 0.20 is enough to
      swap them in some runs.
  - **Should every model have a FloatNoCoopmat row?** Only gemma-3 has one,
    because only its Float row was outside its bound on a cooperative-matrix
    device. The other models' Float rows carry the same f16-operand cost inside
    their bounds (Qwen3-0.6B's clean Float run is at 0.31 of its KL bound on the
    RX 7900 XTX and 0.13 on the integrated GPU, the planted-bug table), so a
    coopmat-free row per model would be a tighter fine check for each. Not
    measured for any other model: it needs `measure_gpu_tolerance` with the
    `gpu-float-nocoopmat*` configurations per model on every device, and three
    more runs per model in the gate.
  - **Not done:** the first-rows curve on a GPU; the split-K builds against a
    host model; any planted bug that lives only inside a cooperative-matrix
    GEMM, which is what the Float smoke row and the op-level tests are left to
    catch.

- **What the greedy check leaves** (2026-11-23; `docs/gpu-tolerance.md`, "The
  greedy check"). A forced run records and executes a fresh decode plan per
  step, so it never replays one recording at advancing positions and never
  chains. Each gate case now also generates greedily three ways (chained, one
  replay per token, the forced driver on its own argmax), from its plain prompts
  and from one chat-templated prompt, requires the same stop, the same tokens
  and bit-identical logits one step later, and holds the tokens to the CPU
  reference outside near ties. Open:
  - **Lost with the retired tests:** a 48-token generation (the longest is now
    33), the text hash through detokenization (token ids are compared; the CPU
    goldens still hash text), and the red paths shown on the old tests (a Vulkan
    rope base cut 1000×, a halved attention scale, LFM3's history rebuild), none
    shown again on a gate case.
  - **Windows has not run it.** Bit-for-bit agreement of a chain, a replay and a
    fresh recording was measured under RADV only, on both GPUs. A difference
    under the Windows driver would be a finding about that driver's replays, and
    would show as a red gate case, not a silent pass.
  - **The integrated GPU chains nothing** (`Backend::max_decode_chain` is 1 on a
    device that splits its submits), so on the Linux machine the chained decode
    is compared on the RX 7900 XTX alone; the integrated GPU compares the
    replayed decode with the stepped one.
  - **A chained step's logits are never read.** The check sees a chain through
    its tokens and through the one row after it. An error in the head or the
    argmax of a chained step that flips no token is not seen. A forced chain
    would need the chain to read back every step's logits.
  - **Not exercised:** the chained sampler (`Op::Sample`'s uniform ring,
    temperature above 0), a chain length other than the shipped
    `spec.decode_chain`, a chain or a replay on a KV format other than f16 and
    coupled q8_0, on a session continued from an earlier turn, and on every
    model without a gate case.
  - **The token rule sees gross bugs only.** On Qwen3-0.6B, both GPUs
    (`gpu_planted_greedy_tokens`): gate and up swapped and the rope pairing put
    several tokens of a prompt past the near tie in both classes; the nibble map
    and a dropped attention residual one token each (the residual, in Int8, on
    the chat prompt alone); the epsilon and the 1% scale none. The logit rows of
    the forced runs are what catch those.
  - **The stop rule and the chained count were shown red by throwaway edits**,
    not by a committed test (the runner returning after its first chained
    submit; the chained generation ignoring end tokens). A planted bug for each
    would make that permanent.
  - **A routed-expert model's greedy tokens are not held to the reference.**
    Left to its own routers a run parts from the reference at a router near tie,
    which the token rule cannot tell from a wrong token; a rule that reads the
    routing along the GPU's own tokens would be needed. Its chained, replayed
    and stepped generations are compared with each other. Only the synthetic MoE
    is a gate case, and it does not chain.
  - **The synthetic models do not chain** (their token embedding is gathered on
    the host), so the chained decode is exercised on real model files only.
- **The `Vulkan1` table data predates the full prefill head there.** Until
  2026-11-22 the integrated GPU's int8-off runs scored the prefill on each
  chunk's last row only, under a submit cap of 4, because the full head (one
  vocabulary-wide `native_q6k` dispatch, 3.26 s at the default 128-row chunk)
  was reset by Windows. The backend now cuts that dispatch into ranges, each in
  its own submit (plan 12 S2, B226), the workaround is gone, and the tolerance
  tests pass there with every prefill row scored and no table row changed. What
  is left: the `Vulkan1` rows were SET from the workaround runs (native lanes,
  tuning rows on only; gemma-3's and Qwen3.5's full-head int8-off runs had not
  completed), so `measure_gpu_tolerance` has not been re-run there to see how
  much room the full head leaves under them.
- **gemma-3-1b's int8 distance is ten times larger on the integrated GPU than on
  the RX 7900 XTX: explained 2026-11-27** (`docs/gpu-tolerance.md`, "gemma-3 on
  the non-coopmat dp4a tier"; B-DP4A-GEMMA3-INT8 has what is left). The model
  keeps five of a layer's seven projections in Q5_0 or Q8_0; a device with
  cooperative matrices runs those on f16 warp GEMMs and only the K-quants on
  int8, while the non-coopmat tier runs all of them on the int8 `mmq` GEMMs
  (kernel lists of the 7900 XTX with and without `INFR_NO_COOPMAT`). No kernel
  is wrong; the distance is the 32-element int8 rounding's own. What follows is
  the record as it stood. Worst KL from position 2 on, configuration `gpu`: 0.26
  on `Vulkan1` (prompt 2, position 115; 0.87 at position 1), 2.6e-2 on the 7900
  natively (0.33 at position 0), 0.11 with wave64 forced, 1.2e-2 with the
  generic tuning (rows off). The other models' int8 rows stay within about 3x
  across the same paths, apart from LFM3 Q4_K_M (9x, its rows-off run the low
  one). The 7900 natively runs the int8 coopmat GEMM (`native_gemm_i8cm_*`);
  with wave64 forced, and on the integrated GPU, the dp4a `native_gemm_mmq_*`
  runs instead (the int8-free check's kernel lists, on Qwen3 **[ran]**; on gemma
  **[I]**). Those are the two far paths, so the mmq GEMM on gemma's large
  activations was the first guess. A later run on `Vulkan1` under RADV points at
  the dp4a K-quant GEMM instead (`native_gemm_dp4a_q4k` / `_q6k`: with
  `kernels.vulkan.dp4a_kq` (now `gemm.dp4a_kq`) off, prompt 2's decode worst KL
  goes from 0.180 to 2.17e-2 and its prefill mean from 1.53e-2 to 5.9e-3; the
  entry above on RADV). The localization since puts it on the int8 rounding
  itself, on every int8 path, not on one kernel; until a device runs
  `gemm.mmq_lo`, gemma's Int8 row stays a smoke check.
- **The int8-free check's marker list is typed by hand** (`INT8_KERNEL_MARKERS`
  in `tests/gpu_tolerance.rs`): the Vulkan crate has no central list of
  int8-activation kernels, so an int8 kernel named outside the markers would
  pass it unseen. A per-kernel "reads int8 activations" fact beside
  `tuning/classes.rs`'s classification would close it.
- **The top-set cosine is nearly blind on high-entropy rows.** Its single
  rest-of-mass component dominates when the union holds little mass (two rows
  flat over different 1000-token sets of a 32000 vocabulary: 0.99993 at KL 30),
  and `1 - cos` grows with the square of the leaked mass. KL gates the same
  rows, so nothing passes on the cosine alone. A Bhattacharyya coefficient
  (`Σ √(p q)`) would have the right shape; not changed now, because it means
  re-deriving the table.
- **One unreproduced failure of
  `gpu_seam_tolerance_prefill_head_leaves_decode_unchanged` on `Vulkan1`**, in a
  full GPU gate run (2026-11-18, the tree at `ad3b4458`, after about 170 other
  GPU tests, failed after 7.8 s; the assertion message was not captured here).
  The same binary then passed five times alone and three times after a
  neighbouring test (`goes_red`, `lfm3`), and the reworked test (two hook-off
  runs compared first, then `All` and `LastOfChunk`, small chunks) passed six
  times. That gate overlapped this round's stall experiments on the same GPU
  (section 0b of plan 12: hung and lost-device runs), the likeliest cause, but
  not shown. If it recurs, the reworked test's message says whether two hook-off
  decodes already differ (nondeterminism) or the head changed them, with the
  first differing row and token.
- **One run starved the host.** A full-configuration measurement of LFM3-1.7B
  F16 on `Vulkan1` took available memory from 32.5 GB to 2.4 GB before the
  memory guard stopped it; a repeat with one configuration peaked near 11 GB
  used and returned it between runs. Another session's WSL VM was also growing
  at the time, so the cause is not settled. The tolerance tests now skip, with a
  printed line, on an integrated GPU whose free host memory is under twice the
  model plus a margin (`unified_host_margin`); that prices one resident load, so
  it would not stop growth that is the harness's own.
- **The q8_0 KV class sits two orders above the float class** (Qwen3-0.6B worst
  KL about 2e-2 against 4e-5): the GPU quantizes the f16 RoPE output into the
  cache, the CPU reference its f32 one. It catches what the int8 class catches.
  Below 8 bits it is worse: K=f16 V=turbo3 measured KL 0.34-0.37 against the CPU
  reference running turbo3, with top-1 flips at 1.3-1.6-nat margins (Qwen3 0.6B
  and 1.7B), against 0.12-0.17 for V=q4_0. Worth checking that the GPU and CPU
  turbo3 codecs agree; not looked into, and no low-bit KV row is in the table.
- **Qwen2.5-0.5B's float prefill is twenty times further than the other Qwens'**
  (worst KL 8.1e-4, one top-1 flip; decode is normal). It carries q/k/v biases,
  which the others do not. Not looked into; Qwen2.5 has no gate row.
- **On the integrated GPU the gate filter leaves out every test named `moe` or
  `ernie`** (`& not (test(moe) | test(ernie))`, `docs/gpu-tolerance.md`,
  "Running it"). Pre-existing, and the doc gives no reason beside it; the reason
  inferred from the doc's other sections is host memory, since a resident MoE
  model on a unified-memory device takes twice its file plus a margin and the
  real MoE files are ERNIE-4.5-21B and Qwen3-30B. The cost: `test(ernie)` also
  drops `gpu_seam_tolerance_ernie` and the other tests of the 240 MB
  ERNIE-4.5-0.3B, and `test(moe)` drops the synthetic MoE's tolerance case, so
  those run there only when someone runs them by hand (2026-11-23: the whole
  `gpu_seam_tolerance_*` set was, and passes). Every ERNIE-21B GPU test has
  `moe` in its name, so `test(moe)` alone would keep the real MoE models out and
  let the small ERNIE cases back in, and the two synthetic MoE tolerance tests
  could be named back in; not changed here because the filter is the record of
  what was run.
- **`gpu_seam_tolerance_float_runs_build_no_int8_kernel` fails at its own guard
  when `gemv.kq_fma` is forced on under RADV** (2026-11-23, RX 7900 XTX,
  `INFR_TUNE=gemv.kq_fma=true,attn_split.decode_min_chunk=16`): the shipped run
  then builds no int8 kernel at all (fp32 decode GEMVs, and no int8 prefill GEMM
  under RADV, B231), and the test says it cannot fail. It is right to refuse to
  pass, and wrong to count as a gate failure on a device whose shipped path is
  int8-free: such a device (an RX 580 class under RADV, by default) cannot run
  the tolerance set green. What the test should do instead: when the shipped run
  builds no int8 kernel, print that the Int8 and Float classes run the same
  kernels on this device and assert that the two kernel lists are equal, the way
  `gpu_seam_tolerance_nocoopmat_runs_build_no_coopmat_gemm` treats a device
  without the cooperative-matrix tier. Not done: it changes what a pass of that
  test means, which is the owner's call.
- **Not covered by the gate:** every real MoE model (the synthetic one is; see
  the routed-expert entry above), KV formats other than f16 and q8_0, models not
  cached here (B60's Qwen3.5-MoE and DiffusionGemma), Metal (no Apple hardware:
  the doc says how a Mac owner would add it), and every device but these two.
- **`infr tune check` sees what the gate sees and no more** (2026-11-23). It is
  the same evaluation on the same prompts, so every blind spot above is the
  command's too: a tuning parameter whose effect lives only in an int8 kernel is
  judged by the Int8 smoke row; one that acts only past the prompts' depth (the
  longest prompt is under 200 tokens and each run decodes 32 steps), in a
  context deeper than that, in a batch shape the prompts never make, in the
  chained sampler or at another chain length, is not exercised at all. A PASS
  says the device is inside the model's rows on these runs, not that the
  parameter is safe at every shape. B220 has what the command itself left out.

### B234 — tolerance rows are keyed by file name: key them by content, and name a hub file without fetching it (2026-11-23)

**Tag:** gpu · tolerance · cli · hub · **Kind:** design gap, needs a decision

`tolerance::table::TABLE` finds a model's rows by its GGUF file name
(`Entry::model`), which is all `infr tune check` and the `gpu_seam_tolerance_*`
tests have to go by. **[read]**

- **A renamed file, or another repository's or quantizer's file under the same
  name, is scored against rows measured on a different file.** What stands in
  the way today: the command prints the row it matched and what the file says of
  itself (`general.architecture`, `general.name`, quantized or float weights,
  tensor count and bytes), and `gate::check_file` refuses a file whose weights
  are float where the model has an Int8 row, or quantized where it has none.
  That is the one fact the rows carry about their file. Two Q4_K_M files of one
  model from two quantizers (different imatrix, different per-tensor formats)
  pass it, and their distances to the CPU reference are not the same.
- **What keying by content would take.** A column per model in the table (not
  per row: a model's rows share a file): the file's identity as measured, for
  example the hub's LFS sha256 of the blob (the cache already names blobs by it,
  so a cached model costs a `readlink`, and a plain path costs a hash of the
  whole file), or a cheaper digest of the tensor directory (names, formats,
  shapes, sizes), which tells quantizers and re-quantizations apart without
  reading the weights and misses a file with the same layout and other values.
  Options: refuse a mismatch; or score it and mark the verdict as "of another
  file". The table's existing rows would need their files' identities read on
  the machines that have them (both GPUs' rows were measured on files from the
  `unsloth`, `LiquidAI` and `Qwen` repositories of `MODELS` in
  `tests/support/forced.rs`; the hashes were not recorded with the
  measurements). Not decided: which identity, and refuse or mark.
- **`infr tune check org/repo:QUANT` downloads the model before it can say there
  is no row**, when the repository is not in the cache. The file name such a
  reference resolves to comes from the hub's file listing (`repo_info` and
  `pick_gguf` in `infr-hub`), which only `infr_hub::pull` reaches, and it
  downloads what it picked. A path, a cached model and an explicit `.gguf`
  selector are refused before any fetch (`name_without_fetching` in
  `crates/infr-cli/src/tune_check.rs`, tested without network). Closing the rest
  takes a public `infr-hub` call that returns the picked file name from the
  listing alone; `infr-hub` was outside the slice that built the command.

### B231 — RADV runs on the generic Vulkan tuning: no table row matches it (2026-11-23)

**Tag:** vulkan · tuning · linux · perf · tests · **Kind:** coverage gap,
measurement to run

`crates/infr-vulkan/src/tuning/table.toml` has MESA_RADV rows for the RDNA2
iGPU, both RDNA4 cards and each card's `device.llc_bytes`, but **no row sets a
performance parameter on RDNA3 under RADV**, so the RX 7900 XTX runs the generic
defaults (`split_k.scale_by_cu` off, `gemm_i8cm_kq.enabled` off) and the
integrated GPU the generic `queue.family`. **[read]** the table; **[ran]** the
kernels a shipped run builds on the RX 7900 XTX under RADV 26.3.1 hold
`native_gemm_warp_*` and no `native_gemm_i8cm_*` (Qwen3-0.6B and gemma-3-1b,
2026-11-23).

- **Coverage.** The Linux GPU gate never runs `native_gemm_i8cm_kq` through a
  model: on the RX 7900 XTX under RADV the Int8 tolerance configurations prefill
  on the f16 cooperative-matrix GEMMs, as the Float ones do (gemma-3's prefill
  rows are identical in both, B207), so the table's Int8 rows are scored there
  on int8 decode only. The kernel's own tests in `infr-vulkan` still run.
- **Performance.** The rows were measured on the Windows driver; their evidence
  fields give `attn_output` 458 to 302 us for the split-K row and pp512 of
  Qwen3-1.7B from 7580.6 to 11901.5 t/s for the int8 K-quant row. **The int8
  K-quant row was measured under RADV on 2026-12-02** (RX 7900 XTX, Mesa RADV
  26.3.1): the tier arms there — the layout probe recognises this driver's
  fragment layout, and `i8cm_kq_matches_its_decomposition` passes for
  Q4K/Q5K/Q6K (worst error / term sum 3.79e-8 to 4.46e-8) when forced with
  `INFR_TUNE=gemm_i8cm_kq.enabled=true` — and it LOSES prefill: pp512 falls from
  14,721–14,829 to 13,012–13,141 t/s on Qwen3-1.7B Q4_K_M (−11.5%) and from
  3,258–3,279 to 3,007–3,017 on Qwen3-8B Q6_K (−7.5%), three interleaved runs
  each; tg128 is unchanged (120.2–121.0 against 120.4–121.4). So RADV gets no
  performance row for it and the gate stays as it is: the int8 tolerance
  configurations keep preflighting on the f16 cooperative-matrix GEMMs there.
  Still unmeasured under RADV: `split_k.scale_by_cu` and the decode GQA ladder.
- **What a tuning pass on RADV needs:** a quiet window; `infr bench` pp512 and
  tg128 on the models the rows cite, each parameter forced both ways with
  `INFR_TUNE`, interleaved; `i8cm_kq_matches_its_decomposition` and the int8
  cooperative-matrix layout check passing on Mesa 26.3.1 before anything is
  timed; the GPU gate with the candidate values forced; then rows keyed on the
  RADV driver name with those figures as their source.

### B208 — what the FMA tier (plan 11 S6) left (2026-11-18)

**Tag:** cpu · perf · tests · **Kind:** coverage gaps and open items

- **A baseline build still trails a native one, outside the f32 dots.** On a
  quiet machine (2026-11-19, twelve paired rounds, `docs/math.md`, the FMA tier
  section) a baseline build of the tier ran Qwen3-1.7B Q4_K_M pp512 at 90% of
  the native build (1021.7-1044.8 against 1114.2-1158.2 tok/s), gemma-3-1b pp512
  at 99%, and decode at 92% (Qwen3-1.7B) and 90% (gemma-3-1b). An earlier per-op
  profile, taken with another agent's test spinning one core, put the prefill
  gap mostly in the int8 `Linear` kernels (2048x6144 Q4_K 2.63-2.65 ms per call
  against 2.47-2.53 natively), whose surrounding code the compiler
  autovectorizes with the build's own features. Not investigated further.
- **Native reference mode is slower than baseline in the weight decode.**
  Confirmed on the quiet machine: Qwen3-0.6B tg64 in reference mode ran 8.1%
  faster on the baseline build (median paired, 12 of 12 rounds), and the native
  build was as slow before the FMA tier. With reference-mode `Linear` timed in
  two halves (a scratch build), the f32 dot takes the same time on both builds
  and `bytes_to_f32` (the Q4_K / Q6_K row dequantization to f32 it runs per
  weight row, allocating each row) takes 8 to 17% longer natively: the 1024x3072
  Q4_K rows 2.0-2.1 ms against 1.8 ms per call summed over threads, the Q6_K
  output head 115-117 against 106-107 ms. Why the native code generation of
  those decoders is slower is not traced (`dequant_dot_rows`' decoders, below,
  go the other way). Reference mode is the test oracle, so this costs test time,
  not users.
- **The per-op profile does not time reference-mode `Linear`.** Its branch in
  `CpuBackend::execute_with` ends in `continue`, which skips the per-op timer
  (`__t0`) at the end of the loop body, so `INFR_PROF_OPS=1` on a reference run
  shows a device total of a few percent of the wall time and no `Linear` row.
  Recording the time before the `continue` fixes it; not done here.
- **f32 multiply-adds not on the tier.** `seam/sc.rs` (Diffusion-Gemma's host
  self-conditioning: the soft embedding's f16 `mul_add` and the down phase's) is
  in `infr-llama`, which has no SIMD dispatch; putting it on the tier means
  making `kernels::Dots` public from `infr-cpu`. Not measured.
- **`dequant_dot_rows`' FMA copy decodes at baseline.** Its span decoders are
  separate functions, compiled for the build's own target: the Q4_K row took
  0.179 ns per element on the baseline build's FMA tier against 0.115 natively
  (`bench_float_dots`). It serves expert banks without an int8 kernel (Q2_K,
  Q3_K, the codebook formats: the shipped V4-Flash file's banks) and reference
  mode.
- **Short calls still pay a call.** The FMA copies cannot inline into the
  baseline-compiled interpreter: a lone 128-element `dot` took 0.252 ns per
  element against 0.243 natively, `axpy` 0.127 against 0.036. Moving a whole
  op's loop into the FMA compilation would remove it; nothing measured it at the
  op level.
- **Verified only on this AVX-512 Ryzen.** The "AVX2 without FMA or F16C" branch
  (the dots then run the C runtime's `fmaf`) is checked by reading only. The f32
  dots' NaN payloads are not compared (`tier_tests` folds NaN; no input makes
  one); the f16 KV write's NaNs are, exhaustively, and match.
- **Not run: a whole f16-weight model.** No F16 GGUF is cached here; the f16
  dot's gain (native 0.321 to 0.084 ns per element) is from the microbench.

### B220 — next up: the rest of plan 11's G4; then the queues (2026-11-22)

**Tag:** handoff · **Kind:** queue

**Top priority, the first slice when work resumes: what is left of plan 11's
G4** (`docs/plan/11-cpu-bit-identical.md`, section 6). It can be done on the
Linux machine as well as on the Windows box.

- **Done, 2026-11-23:** every gate case runs the greedy check (the chained and
  the replayed decode against the per-token path bit for bit, from plain and
  chat-templated prompts, with the stop and the chain-to-replay hand-off held,
  the greedy tokens against the reference outside near ties), and
  `gpu_seam_golden_qwen3`, `gpu_seam_flash_matches_cpu` and the exact-token
  tests of ERNIE-4.5-0.3B, Qwen3.5-0.8B and LFM3 are retired to their models'
  `gpu_seam_tolerance_*` tests. `docs/gpu-tolerance.md` has the check ("The
  greedy check") and the record of every exact and cosine GPU test with what
  covers it ("The exact and cosine GPU tests"); B207 has what the check leaves.
- **Done, 2026-11-23: `infr tune check <model>`.** The gate's evaluation is
  library code now (`infr_llama::tolerance::gate` and `greedy`; the
  `gpu_seam_tolerance_*` tests and the command both call `gate::check`, and
  `gate::runs_for` reads a model's runs off its rows), and the command scores a
  Vulkan device under the tuning in effect against a model's rows
  (`docs/gpu-tolerance.md`, "The command", has the interface and the recorded
  runs). What it left:
  - **No measuring mode.** A model with no row is an error. Printing distances
    with no verdict (`--measure`) was left out: without a row there is no class
    to pick the runs by and no near-tie margin to score top-1 at, so it would be
    `measure_gpu_tolerance` rebuilt in the command (every configuration, margins
    at 0, the three-way comparison) rather than a flag. Worth doing when someone
    without a checkout has to set a row.
  - **No op-level families**, which plan 11's first wording gave it: they are
    test binaries of `infr-vulkan`. Plan 10 (section 3.5) still lists
    `check [family]` as each family's known-answer check at the resolved
    parameters, a different command under the same name; the two need
    reconciling when plan 10's S5 is taken up (a subcommand argument, or another
    name). Not decided.
  - **No watchdog and no host-memory check**, which the tests have. On an
    integrated GPU a model that does not fit beside the reference in host memory
    is not refused.
  - **Run by hand only on RADV** (both GPUs, Qwen3-0.6B Q4_K_M). No automated
    test runs the command against a GPU: the tests cover its arguments, its
    refusal of a model with no row and its report, and the evaluation under it
    is the gate's. Windows has not run it.
  - **The reference is loaded under the shipped defaults**, apart from the
    configuration under test, so a setting that changes the CPU reference's
    arithmetic (a KV format) shows as a distance. Each run reports the settings
    its own edit wrote over (`gate::overridden`), but a setting given at its
    default value is not listed (the resolved configuration does not say which
    layer set a value), and nothing lists the settings that differ from the
    defaults and were left alone; `tune_hash` and `infr tune show` are how to
    see the tuning.
  - **Rows are found by file name only, and a quant selector of an uncached
    repository is downloaded before it can be refused** (B234).
- **Tests still to convert, each needing a row first** (the record in
  `docs/gpu-tolerance.md` lists them one by one): `gpu_seam_golden_qwen3moe`,
  the last text hash, and the real-MoE token and cosine tests (the Int8 routing
  near tie of a real MoE model is undecided, B207); the exact-token tests of
  Qwen2.5, Llama-3.2-1B Q8_0 and SmolLM3 (no row; the Llama-3.2-1B Q4_K_M file
  has rows since 2026-11-29); the KV-format cosine tests (only the coupled q8_0
  cache has a row; turbo3's distance is unexplained, B207); the models not
  cached on the Linux machine. `gpu_seam_matches_cpu_gemma3` goes once
  `gpu_seam_tolerance_gemma3` has passed on the Windows box against the rows
  re-set under RADV.
- **Owed on the Windows box:** the `gpu_seam_tolerance_*` tests on both GPUs
  with the greedy check in them, which has run under RADV only.
- **What the retired golden unblocks:** `attn_split.decode_min_chunk` on the RX
  7900 XTX, held at 64 by that hash where 16 measured about 4% faster decode at
  shallow depth. `infr tune check` with the floor at 16 alone passes there under
  RADV (B227 has the measurement, the verdict and what the change still needs).

Then:

- **Waiting on other people:** issue 94 (the RX 580 owner; a follow-up with
  commands for the work bound is drafted, not posted), issue 100 (Apple Silicon
  numbers for the CPU math), issue 101 (the reporter was invited to open a PR
  for an incremental shader cache), llama.cpp issue 32424.
- **Next in the queues, not started:** the review findings on the PR follow-ups
  (B229); the families still scalar on aarch64 and the packed GEMM there (B206);
  plan 10's tuning slices S2 onward; plan 12's kernel ports from the fork; the
  activation split's sparse dot on the grid formats (B223).

### B229 — review findings on the PR 105 to 107 follow-ups, not yet fixed (2026-11-22)

**Tag:** vulkan · review · **Kind:** findings, not fixed (the session ended)

A reviewer read the follow-up commits on PRs 105 to 107 (B227) and found nothing
that blocked landing them. These were left; each was read in the code by the
reviewer, none was run.

- **Verify batches on the slow class cut at floor 16, unmeasured.** PR 105
  applied 16 to one-row decode only; `uses_decode_floor` extends it to every MTP
  verify batch that reaches split-K, so an RX 580 verify batch under 2048 keys
  runs up to four times the workgroups it did as merged.
- **`attn_combine.comp` changed on every device with no timing.** PR 105's
  rewrite (shared arrays, an extra barrier, batched loads) is ungated. The sum
  order reads unchanged and the goldens pass; no old-against-new timing exists.
- **Streamed weights never take the kq_fma kernels.** The dispatch in
  `quant_linear` needs `w.buffer`, and the streamed arm passes none, so on a
  `gemv.kq_fma` device a paged model decodes on the int8 or dequant route while
  its resident twin runs fp32. `quant_linear`'s doc lists its exceptions and
  omits this one. Inherited from PR 107.
- **GPU skips: what the helper does not cover.** Every test that opened a Vulkan
  backend or listed the devices and returned on an error now goes through
  `infr_testkit::gpu_or_skip_noted` or `gpu_devices_or_skip_noted`
  (`gpu_env.rs`), which fail when `INFR_FORCE_WAVE64` is set or `INFR_DEV` names
  a Vulkan device, as `infr_core::config::vulkan_dev_spec` reads it (the
  predicate `resolve_infr_dev_index` is built on, so a bare index or a padded
  value counts). What is left:
  - **Three skip policies, not one.** `tests/bench_support/mod.rs`
    (`unavailable`) skips only on a no-driver or no-device message and fails on
    any other init error, but only when no device is named;
    `tests/work_split_parity.rs` fails when a device is present or named and the
    backend did not open; the testkit helpers skip on any error unless a device
    is named. Unifying them, and classifying "no driver, no device" against a
    real init failure on a present GPU so that the latter fails with no device
    named, is not done. There is no switch that makes a GPU test fail when none
    opens and none is named (`INFR_TEST_REQUIRE_MODELS` is about models only).
  - **A listing does not fail for a missing named device.**
    `VulkanBackend::enumerate_devices` drops the pick error (`.ok()`) and
    returns the list with no device marked `is_default_pick`. The tests that
    list devices are refused in `gpu_devices_or_skip_noted` instead, which
    panics when a Vulkan device is named and none of the listed ones is the
    pick. The production listing is unchanged.
  - **Left as they are, by design.** `resident_room`
    (`infr-llama/tests/cpu_backend.rs`) treats a failed listing as "no verdict":
    the load that follows reports the failure itself. `integrated()`
    (`infr-vulkan/tests/work_split_parity.rs`) reads a failed listing as "not
    integrated": the test has already opened its backend through that file's own
    policy.
  - **Not uniform under capture.** The integration tests under `crates/*/tests`
    that already called `gpu_or_skip` still print their own skip line with
    `eprintln!`, which libtest captures on a pass; only the unit tests and
    `interconnect_probe.rs` use the noted helpers. nextest hides a passing
    test's output either way.
  - **Metal:** its tests open the backend with `expect` or `unwrap`; no test
    there returns on a failed open, and no Metal skip helper exists.
- **No host-referenced cover for windowed or canvas split-K spans.**
  `tests/attn_split_host.rs` holds exactly-once scanning against a host
  attention for full-causal spans only, and is ignored;
  `tests/attn_decode_parity.rs` has windowed and ring cases but compares two
  kernel builds. `the_chunks_cover_each_key_once`, which only checked a helper
  of its own, is deleted.
- **The AMD integrated `queue.family` row cannot be limited to Windows.** The
  tuning table's `Match` has no OS field, so an AMD integrated GPU on a Linux
  driver reporting the same driver id would get the compute-only family,
  unmeasured. The row also rests on one integrated GPU.
- **`precise` does not cover every add in the kq_fma kernels.** `hsum`, the
  accumulator adds, the cross-subgroup sum and `subgroupAdd` are undecorated. No
  multiply is uncovered. The per-device parity tests are the guard.
- **Smaller:** the two Q4_K kernels do not spell identical float operations (one
  multiplies by a power of two where the other shifts; equal except at subnormal
  products); the `rule` strings of the tuning parameters in `tuning/families.rs`
  still spell their defaults' digits beside the constants (the convention of
  every parameter there, left alone), and comments in `adapter.rs` and
  `recorder.rs` that spell the split policy's numbers were not touched.

### B209 — gemma-3-1b's mid-sequence CPU distance is int8 noise, not outliers (2026-11-18)

**Tag:** cpu · accuracy · **Kind:** finding, needs a decision

Found while fixing the first-token defect (`docs/cpu-activations.md`). Against
the CPU reference, teacher-forced, gemma-3-1b Q4_K_M's production CPU has single
positions at KL 0.40 to 0.67 well past position 0 (its prompts' last positions;
the GPU-tolerance review saw 1.35 at position 13 and 0.97 on another prompt),
while its position 0 is ordinary. Those rows are not outlier rows: they split
the fewest activation blocks of any (`cpu_act_quant`'s
`localise_the_position_0_error` with `INFR_AQ_ROWS`), every op's own error on
them is ordinary, and the distance builds up through the layers (final hidden
state 0.09 to 0.17 relative distance against 0.04 at a quieter row). Simulated
in the reference (`linear_tap::simulate`): int16 activations on the 256-block
weights alone take the worst row from 0.52 to 0.09, on the 32-block weights
alone (gemma's Q5_0 and Q8_0 projections at width 1152) to 0.32, on both to
1e-5. So it is the int8 activations' ordinary rounding on a model that amplifies
it, on both activation paths. Options: 16-element activation scales (simulated
0.14 worst on that prompt, a rewrite of every kernel's epilogue), int16 for the
32-block path only, or accept it as gemma's sensitivity and score gemma's CPU
with a looser tolerance. Not measured: what llama.cpp's CPU gives on the same
rows.

### B210 — the activation split's ratio: speed against margin (2026-11-18)

**Tag:** cpu · accuracy · perf · **Kind:** decision taken, alternatives recorded

`quant::HI_RATIO` is 16 (`docs/cpu-activations.md`). The figure that costs is
the per-row one on the FFN-down inputs, where the split fires all through a
sequence (measured by the review: 5.4% / 16.1% of rows on Qwen3-1.7B's Q4_K /
Q6_K down inputs on the bench prompt (ids 0 to 99 then), 32% / 38% on
gemma-3-1b; about 1,930 and 7,100 split blocks per forward), not the per-block
rate this entry first quoted (0 to 1.1% of all projection-input blocks past
position 0 on that bench prompt). As first landed, each split block cost a
one-block kernel call per weight row (about 70 to 90 ns, 15 to 20 times a block
of the packed GEMM): 3.5% of Qwen3-1.7B pp512 and 1.9% of gemma-3-1b's on a
native build, 1.65% and 1.5% on a baseline build, and 2.9% of
ERNIE-4.5-21B-A3B's MoE prefill (quiet machine, 2026-11-19). The exact sparse
dot (`kernels/hi.rs`, 2026-11-19) evaluates the same expression from the codes'
weight elements alone, with no output bit changed, and brought every prefill
back to within the noise of the build before the split, native and baseline
(`docs/cpu-activations.md`, "Speed with the exact sparse dot"; the medians and
the A-against-A noise are in `perf/cpu.md`). What is left: gemma-3-1b's FFN-down
layers at about 5 ms of an 850 ms forward in the per-op profile, and the grid
formats (B223). At 8 the split is somewhat better (ERNIE-4.5-0.3B's position 1,
which attends to position 0's value row, reaches 0.029 against 0.13 at 16 and
0.19 before) but measured 14 to 17% slower Qwen3-1.7B pp512 in three disturbed
pairs with the one-block kernel calls; it fires on several times as many blocks,
and what that costs with the exact sparse dot is not measured. At 32 Qwen3-1.7B
pp512 was level in this branch's rounds, but 32 is the last ratio that still
fixes ERNIE's and SmolLM3's first tokens (64 leaves them at 0.61 and 0.30), so
it has no margin. Do not raise the ratio; whether 8 is now affordable is open (a
measurement, then the owner's call: it changes output bits).

**One position the split made worse, looked at (2026-11-19).** Qwen3-0.6B
position 18 of `cpu_act_quant`'s first prompt (KL 0.109 before the split, 0.402
after) is the `assistant` token after `<|im_start|>`; the same token is the
worst row of the two other chat prompts (prompt 1's position 23: 0.033 to 0.203;
prompt 2's position 23: 0.097 to 0.087, better). "Before" here is a scratch
build with `HI_RATIO` infinite, which never splits and so quantizes exactly as
before; it reproduced the review's 0.109 and 0.033.
`localise_the_position_0_error` on rows 17 and 18, before against after, per
`Op::Linear`:

- Row 18's own blocks barely split: 0.1% of its blocks over all ops at ratio 16,
  0.6 to 0.7% at ratio 8 (so about six times as many sit at 8 to 16 times their
  next magnitude as split, the review's proportion, but on a tiny base). Each
  op's own error on the row (`local`) is the same before and after to within
  ±10% all the way down (ratios 0.85 to 1.15, apart from one op that is smaller
  after: layer 7's FFN down, 0.56), and identical through the first two layers.
- The first difference is at op 17, layer 2's attention output projection (its
  input mixes earlier positions' values), and there the row's drift from the
  reference is smaller after (0.038 against 0.043). Drift moves both ways (0.66
  to 1.34 times its old value) until layer 24, then grows through the last four
  layers: the attention output inputs 0.118 to 0.170 (layer 24) and 0.116 to
  0.167 (layer 27), the output head's input 0.093 to 0.127.
- Row 17 (control) ends lower after (output head input 0.082 to 0.079).

So the worse KL is not this row's own quantization near the 16x threshold; it
arrives through attention from other positions whose keys and values the split
changed (position 0 the likeliest; no per-position ablation was run), and grows
in the last layers on a row the model is likely very sensitive on. A hint, not a
proof: the reference with the old 256-block quantizer simulated
(`linear_tap::simulate`, `256:0:0:127`) scores the same position at 0.484, four
times the real old production's 0.109. That simulation runs in reference mode
(weights decoded to f32, f32 dots, the simulated quantizer applied to `Linear`
inputs only), so the two differ in more than activation rounding, and part of
the gap may be that difference rather than the row's sensitivity alone.
Controlled here: the same prompt, tokens and teacher forcing, and the same
production code with only the split switched off. Not controlled: which of the
other positions' changes reach row 18 (no per-position ablation was run). Input
for the ratio question above, not a defect to fix.

### B211 — the 32-element activation path is not split (2026-11-18)

**Tag:** cpu · accuracy · **Kind:** open

`quantize_q8_32` (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, NVFP4, Q2_0, and Q8_0
at a width that is not a multiple of 256) has one scale per 32 elements and no
split. Its blocks are small enough that the first token's outliers cost less
(gemma-3-1b's position 0 is at KL 2e-4 to 7e-4), but its row-0 local error is
still about twice the other rows' (gemma's Q5_0 projections: 1.6e-2 against
8e-3). The same split would apply (a one-block `Q8x32` part per split block).
Not measured on a model whose 32-block weights meet a large first-token outlier.

### B212 — llama.cpp parity at position 0 now differs by design (2026-11-18)

**Tag:** cpu · parity · **Kind:** behaviour to know

llama.cpp's CPU quantizes K-quant activations to `Q8_K` (256 elements, one
scale), the scheme infr used before the split, and has the same first-token
error: SmolLM3-3B's position 0 is at KL 1.85 from infr's reference in llama.cpp
and was 1.92 in infr. After the split infr's position 0 is close to its
reference and therefore 9.5 from llama.cpp's (Qwen3-0.6B 0.075, ERNIE BOS 0.094;
the first draft of this entry quoted 9.2, 0.073 and 0.085, measured at ratio 8,
before the committed ratio of 16). A parity test against a llama.cpp dump that
reads position 0 (a one-token prompt) will now see that distance; later
positions agree as before.

### B223 — the activation split's sparse dot on the grid formats (2026-11-19)

**Tag:** cpu · perf · **Kind:** open, small

The sparse part's dot (`kernels/hi.rs`, `docs/cpu-activations.md`, "How a part
is dotted") reads only the weight elements at a part's codes for the K-quants,
IQ4_XS, the TQ formats and Q8_0, about 6 ns per part and weight row against 115
ns for the old one-block kernel call (`kernels::hi::tests::microbench`,
single-threaded). The grid formats (IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS,
IQ1_S, IQ1_M) still expand the part's whole 256-element block
(`*_expand_row(blk, 256)`, two allocations and 32 grid lookups) for each part
and weight row, then sum only the codes' groups: 97 to 181 ns against 252 to 292
ns for the old call, so 1.6 to 2.7 times faster, not 20. A per-group decoder for
each grid format (the grid index, signs and scale of the one 8-element group a
code sits in) would bring them in line; it duplicates each `*_expand_row`'s
per-group logic unless those are refactored to call it, which touches the IQ
batch kernels' hot path. Not measured on a model: no grid-format model is in the
bench set.

Also left as it was: a split block still costs `quant::split_off`'s sort of 256
indices in the quantizer (a first-token row with two split blocks, 2048 wide,
6.9 µs against 1.3 for an ordinary row), and the first-token row's parts in the
attention and FFN-in projections each read their weight elements in a pass of
their own on the o-major routes (the packed VNNI GEMM adds them in its group
tasks).

### B224 — measurements that drift with the date or the binary's file (2026-11-19)

**Tag:** cpu · tests · perf · **Kind:** open, protocol

- **Date-stamped chat templates.** SmolLM3's template writes
  `Today Date: {{ strftime_now("%d %B %Y") }}` into its default system block,
  and `infr-chat`'s `strftime_now` (`template.rs`) formats
  `std::time::SystemTime::now()` through `infr_plat::localtime::strftime_local`
  with no way to fix the clock: no parameter, environment variable or test hook.
  So `cpu_act_quant`'s chat prompts on SmolLM3 tokenize differently every day,
  and its per-position KL after the date (positions 0 to 240 of those prompts
  are the shared system preamble that follows it) is comparable only within one
  day: on 2026-11-18 the worst chat position was 229 at 0.33 (240 at 0.22); on
  2026-11-19, on `origin/main` and the exact sparse dot alike, 240 at 0.691 (229
  at 0.027, the review's run). Nothing regressed. Fix: a way to pin the date for
  tests and measurements (a render option or a test-only clock in `infr-chat`),
  then use it in `cpu_act_quant`; not done here, to add no production surface in
  a CPU slice. Goldens checked (2026-11-19): `cpu_golden_smollm3` renders
  through `smollm3_render`, whose `/system_override` system message replaces the
  dated block, and asserts the render has no `Today Date`; of the cached GGUFs
  the CPU goldens use (Qwen3, Qwen3.5, gemma-3-1b, ERNIE, LFM3, Qwen3-30B-A3B,
  ERNIE-21B), only SmolLM3's template contains `strftime_now`. gemma-4-E2B's
  template was not checked (not cached here; its golden skips).
- **The binary's file.** In the 2026-11-19 rounds (`docs/cpu-activations.md`,
  "Speed with the exact sparse dot") a copy of the native binary ran 1.22% ahead
  of the original in 12 of 12 Qwen3-1.7B prefill rounds although the order was
  reversed every other round: an offset tied to the file, not its position. Next
  time, rotate the physical copies between rounds (each build as several copies,
  a different one each round) or take an A-against-A pair per build; until then
  a paired difference under about 1.2% is unresolved however many rounds agree.

### B214 — CPU goldens the activation split could not re-bless or confirm (2026-11-18)

**Tag:** cpu · tests · goldens · **Kind:** verification gaps

- **`QWEN3_QUANT_GOLDEN`** (`cpu_golden_qwen3_quant_*`, one test per row) skips
  a row whose file is not cached, and that is how three rows went stale unseen
  (all eight were re-checked on 2026-11-19, Windows and WSL agreeing). CI's
  golden job caches only Q4_K_M, so CI runs that one row; the other seven run
  only on a machine that has their files (3.8 GB in all). A skipped row's test
  prints that it skipped. Closing the gap means caching the seven files in CI
  (cache cost, B204) or accepting a local-only check.
- CI does not run the MoE goldens (`cpu_golden_qwen3moe`,
  `cpu_golden_ernie4_5_moe`); both give the same hash on Windows and under WSL
  (`qwen3moe` checked 2026-11-19).
- Not run under WSL: the MoE models' chunk-height identity
  (`cpu_rows_give_the_same_bits_in_any_chunks`, which loads ERNIE-4.5-21B-A3B
  and Qwen3-30B-A3B one after the other; Windows passed). WSL here has a 30 GB
  limit, and the one 18.6 GB `qwen3moe` run took Windows free memory from 31 GB
  to 14 GB through the VM's file reads; the two in one process were not
  attempted.

### B226 — the work bound (plan 12 S2): what it leaves out, and what was not verified (2026-11-22)

**Tag:** vulkan · submit · watchdog · **Kind:** coverage gaps, decisions

`crate::work` estimates the GPU time of the heavy prefill dispatches and cuts by
it (`submit.budget_ms`): a dispatch estimated past the budget is recorded as
ranges of its grid, each in its own submit, and a submit is closed at the next
op boundary once its estimated work reaches the budget. Plan 12 sections 0d and
0e have the measurements behind it. What it does not do:

- **The budget is where cutting starts, not a ceiling.** A submit is closed at
  the next op boundary after its estimate reaches the budget, so one that was
  just under it takes one more op and can hold about twice the budget; and a
  dispatch has no more ranges than workgroups along the dimension that is cut
  (`WorkModel::pieces`), so a range of a coarse grid can pass the budget on its
  own. The defaults are set for the first: twice the budget is a quarter of the
  2 s limit on the devices that get reset and half of it elsewhere (500 ms since
  the second fix round; it was 1000, which with estimates corrected to real time
  made a full submit the whole limit). The second was not seen to matter.
- **Whether a fast discrete card is reset at 2 s was not tested.** The 500 ms
  default assumes it: Windows' `TdrDelay` is a system setting, not a per-adapter
  one, and `infr_core::SUBMIT_DANGER_NS` already treats a 1 s forward as
  dangerous on any device. No submit of 2 s was run on the RX 7900 XTX to see it
  reset; the measured resets are the integrated GPU's (plan 12 section 0d) and
  the reporter's RX 580.
- **Kernels that carry no estimate count as free.** Only these say what they
  cost (`Recorder::work_next`), and only over more than one row: the GEMMs
  recorded by `matmul_native_off`, `matmul_native_cm8`, `matmul_native_f16a`,
  `matmul_native_f32a`, `matmul_native_splitk`, `matmul_i8cm_kq`,
  `matmul_dp4a_kq`, `matmul_mmq_q4k`, `matmul_mmq_q6k`, `matmul_mmq_at` and
  `matmul_fma_at` (`tag_gemm`'s call sites), the per-row GEMV
  (`linear_native_at`'s multi-row dispatch), the fork's multi-row
  `native_gemv_kq_fma_mrow`, and the non-coopmat flash prefill attention
  (`attention_prefill_nc_fa`). Everything else is bounded by the dispatch cap
  alone. That includes prefill GEMMs, which the docs first described as all
  tagged: the cooperative-matrix GEMM of f16 weights outside the split-K plan
  (`matmul_proj_at`), the BF16 one (`matmul_bf16cm`), the opt-in Q8_0
  cooperative-matrix tiers (`matmul_i8cm_q8_0*`, `matmul_f8cm_q8_0*`) and the
  batched MoE expert GEMM (`matmul_mmq_experts`, `matmul_mmq_experts_paged`).
  And the rest: the multi-row GEMVs of the 2-to-16 row band
  (`native_mmv_mrow*`), every other attention kernel (the cooperative-matrix
  flash prefill, `attn_kv*`, MLA, the split-K decode kernels), convolutions, the
  DeltaNet and hyper kernels, MoE routing and scatter, embedding gathers, norms
  and activations. None of the second group was seen heavy in the profiles of
  plan 12 section 0d (the heaviest untagged dispatch there is under 4 ms,
  `rope_f16`); the untagged GEMMs were not profiled on a slow device. A model
  whose prefill is dominated by one of them there gets no cut from the work
  bound. To add one: tag it where it is recorded, with its FLOPs and
  `work::Split` (`Flat` only if the shader does not read `gl_NumWorkGroups`,
  which `record_dispatch` checks against the SPIR-V), and add its kernel to
  `tests/work_split_parity.rs`.
- **A batched MoE layer is one op with most of its work untagged.** Checked
  because a submit is only closed between ops: one `Op::MoeFfn` records ONE
  tagged dispatch, the router GEMV (`linear_native`), and its expert GEMMs
  through `matmul_mmq_experts`, which carry no estimate. No op records several
  tagged dispatches (`quant_linear`, `float_linear` and `nc_prefill_gemm` record
  one GEMM per `Op::Linear`, read 2026-11-22), so no op can run a submit far
  past the budget by estimate; but a MoE layer's real work is outside the
  estimate altogether. On the RX 7900 XTX, Qwen3-30B-A3B Q4_K_M at
  `-u 1024 -p 1024` was estimated at 151 ms a forward against 270 to 288 ms of
  GPU time, with no work cut and nothing learned (a segment that runs slower
  than its estimate corrects nothing). Not run on a slow device.
- **Refusing an uncuttable dispatch was removed (2026-11-22).** The first
  version refused, before submit, a dispatch that could not be cut and had been
  measured far past the budget on a reset-prone device. No tagged kernel is
  uncuttable, so nothing reached it and it had no GPU test; it went, with
  `work::Split::No`. A kernel that cannot be cut the way its tag says (a `Flat`
  tag on a shader that reads `gl_NumWorkGroups`, a `WideGrid` kernel on a
  three-dimensional grid) is recorded whole. If such a kernel is ever tagged and
  heavy, a refusal needs a GPU test that produces it.
- **A recording that cannot open submits keeps heavy dispatches whole.** A
  persistent recording (the decode replay tape, replayed whole) and every
  recording under `device.submit_dispatches = 0` record a tagged dispatch as
  one, whatever its estimate. No decode recording carries a multi-row GEMM heavy
  enough to matter in what was measured; a batched decode over many sequences on
  a slow device is the case to look at.
- **The estimate follows timestamps around one dispatch, which other dispatches
  can overlap.** A timed dispatch is bracketed by two timestamps with no barrier
  before the first, so a dispatch that started while earlier work was still
  running can read short. The model keeps the slowest of a kernel's last four
  timed samples (`work::TIMED_WINDOW`), which the first dispatch of an
  overlapping group always is, and on the integrated GPU eight independent GEMV
  dispatches in one submit read the same throughput as one alone (29.2 to 29.9
  GFLOP/s over the four probe points). Not shown: a kernel whose every dispatch
  overlaps a heavier one of another kernel. What bounds the damage is the gain
  bound (`work::max_prior_gain`): no reading takes a kernel's throughput past
  it, and a reading of no time is dropped. A barrier before the opening stamp
  would make the reading exact at the cost of serialising those dispatches; not
  done, since it would change what a slow device runs.
- **A segment's time is shared among its UNTIMED kernels by their priors, and a
  segment of mostly timed work corrects nothing.** `WorkModel::calibrate` treats
  the kernels without a timed dispatch as if they had taken the whole segment,
  and scales them by one factor when even so they ran faster than estimated.
  That can only err slow for the group, and a timed kernel latched on a slow
  sample no longer pushes the others down (the first version set the measured
  time against the whole estimate, timed kernels included, and did). Subtracting
  the timed kernels' estimate from the measured time, as review suggested, was
  not done: their rate is the slowest of a few samples, so it overstates them,
  and the overstatement would be handed to the untimed kernels as speed (a timed
  kernel estimated at 100 ms that really took 50, beside an untimed one whose
  200 ms prior is exact: measured 250 less 100 leaves 150, and the untimed
  kernel would be scaled to three quarters of its true time). Two costs. Within
  the group one factor is shared, so a kernel much slower against its prior than
  its neighbours still comes out too fast, by at most the gain bound, and only a
  timed dispatch raises it; nothing was built to provoke that on a GPU. And
  where a timed kernel carries most of a segment, the untimed ones stay on their
  priors: on the RX 7900 XTX with SmolLM3-3B at `-u 4096` only
  `native_gemm_i8cm_q4k_l` is learned, and the forward is estimated at 1098 ms
  against about 850 ms of GPU time.
- **The gain bound holds estimates above real time wherever a kernel is more
  than that much faster than its prior.** It is 3 at the integrated GPU's 250 ms
  budget (it was a constant 8, which let a full submit at the floor run 4 s if
  the prior was exact) and 2 at 500 ms. On the integrated GPU the int8 GEMMs are
  held at 384 GFLOP/s (timed at 502 to 770 before the bound) and the flash
  prefill attention at 48 (170 before), so its estimates read about twice the
  GPU time: Qwen3-1.7B `pp512` 1018 to 1253 ms a forward against 510 to 594,
  SmolLM3-3B `-u 2048` 55.8 s against 27.4 to 27.6. More cuts by work, no
  failure and no throughput seen lost: SmolLM3 takes 216 work cuts a forward
  where it took 180, and Qwen3-1.7B is cut by work where the dispatch cap cut
  it, four cuts a forward either way (pp512 231.0 t/s). On the RX 7900 XTX the
  timed matrix GEMM is held at 24576 GFLOP/s (27100 to 34952 measured before the
  bound). Raising the int8 and attention priors toward what was measured would
  remove the clamp on this GPU, at the price of a less pessimistic first forward
  on devices nobody measured; not done.
- **The prior's margin is thin for one shape.** `submit.prior_gflops` is 16 on
  the 2-CU integrated GPU; its per-row GEMV measured 29.9 GFLOP/s on a 2048 x
  22016 weight and 18.8 on 22016 x 2048 (the slow-class test's shapes). The
  budget's eighth of 2 s is what absorbs a prior that is wrong.
- **No 14B-class dense model was run.** The review asked for Qwen3-14B at
  `-u 1024` on the RX 7900 XTX; it is not in the cache and is larger than the
  download allowance. SmolLM3-3B at `-u 4096` stood in (about the same FLOPs a
  forward, by the prior 1875 ms of estimated work): plan 12's S2 status has the
  cut counts and the A/B.
- **The dispatch-cap loop still judges a forward the work bound already cut.**
  `observe_forward` divides a forward's whole GPU time by its dispatch count
  (`submit_cap_from_measurement`), heavy tagged dispatches included, and lowers
  the cap to what would have put that average at 250 ms a submit. With the count
  now every range of every recorder (2026-11-22, second fix round), on the
  integrated GPU: SmolLM3-3B `-u 2048` reports 802 dispatches for 27.4 to 27.6
  s, 34 ms each, which asks for a cap of 7; `-u 512` with `INFR_NO_I8DOT=1`
  reports 874 for 100.4 s, 115 ms each, a cap of 2. Both land on the floor of 16
  (`submit split/16`), as they did with the short counts of before. So the cap
  goes as low as it can although the heavy dispatches are already held by the
  work bound, and the light ones (norms, activations, the quantisation passes)
  are then cut every 16 for the rest of the process: more submits than needed,
  no failure. It is not double counting in the count any more; it is one average
  over two kinds of dispatch. Feeding the loop the forward's time less its
  estimated work, over its untagged dispatches only, would fix it; not done,
  because the estimate reads about twice the real time on this GPU (the gain
  bound, above), so the remainder would be negative here.
- **The integrated GPU's first prefill forward takes three submits by work** at
  default settings where it took none before the work bound (the pessimistic
  prior): Qwen3-1.7B, `pp512`, counted from the `RUST_LOG=infr_vulkan=debug`
  forward lines. Since the second fix round its later forwards are cut by work
  too, in place of the dispatch cap's cuts and as many (four a forward).
- **SmolLM3-3B `-u 2048 -p 2048` on the integrated GPU reads in two states,
  about 76 and about 89 t/s, and which one a run gets is not explained.** The
  first S2 run recorded 91.3 to 91.9 t/s; on 2026-11-22, later, three runs of
  the final binary gave 72.3, 72.5 and 71.7 and one of the binary from before
  the fix round 73.6, with the same cuts per forward as the first run (72
  dispatches cut, 180 work cuts), so the same work took longer on the GPU (about
  28 s a forward). An interleaved A/B of the two binaries then (six rounds, one
  run each of two copies per round, `-r 1`) read 72.6 to 81.0 t/s in its first
  three rounds and mostly 87.0 to 90.3 from the fourth on, with single runs of
  either binary in the other state among them (one binary 76.7 then the other
  87.0 in consecutive runs; three runs at 89 to 90 then one at 76.5). Means:
  81.22 t/s after the fix round against 82.06 before, with the two copies of one
  binary 3.3% and 1.4% apart, so that set does not compare the binaries. Under
  one busy core of 32 throughout but for one round at 1.07 (Windows'
  `CompatTelRunner`). The second fix round's three runs read 73.8, 73.8 and 79.2
  t/s, the third with forwards of 23.2 to 26.9 s where the other two took 27.4
  to 28.4. Qwen3-1.7B `pp512` on the same GPU is steady (231.03 against 231.07
  t/s over six rounds). To separate the binaries on this workload the state has
  to be found first: memory bandwidth taken by another process is the first
  thing to rule out, since this GPU reads its weights from DRAM [I].
- **`device.submit_dispatches = N` moves where the cap starts, not where it
  ends** (issue 94: 128 and 256 both ended on 62). The docs now say so. A
  DECISION for the owner: whether an explicit N should instead pin the cap,
  which would let a user raise it past what the measured loop allows, at their
  own risk now that the work bound holds the heavy dispatches. Not changed.
- **The RX 580's limit on the compute ring is not known.** PR 106 moved a
  discrete card's submits to a compute-only queue family, and amdgpu's
  `lockup_timeout` gives compute jobs a longer default than the 2 s the reporter
  measured on the graphics ring. The budget still assumes 2 s. Asked on
  issue 94.
- **The ordering barrier of a cut dispatch's later submits is not covered by a
  test.** `Recorder::rollover` opens each fresh command buffer with
  `seed_barrier`; removing it left every parity test green on the RX 7900 XTX,
  whose queue runs submits in order anyway. It is kept because Vulkan requires
  it.
- **The dispatch count of a cut forward was fixed in two steps, and one path has
  no test.** The first fix round counted every buffer a recorder submitted
  itself for a segment finished without waiting (`PendingSegment::dispatches`)
  and said the forward's count was then whole. It was not: the recorder a
  forward ends with is finished by a blocking `Recorder::finish`, and for it
  `execute_static` still took the open buffer's count. The second round added
  `Recorder::total_dispatches` for that one. `tests/work_split_parity.rs` now
  asserts the count a forward reports (`VulkanBackend::last_forward_dispatches`)
  against the uncut forward's count and the ranges recorded; its forwards end in
  the recorder that made the cuts, so it covers the blocking path (it failed
  four of six with the old line: 99 reported where 104 were recorded). The
  pipelined path has no assertion: it was read off the debug line (SmolLM3-3B
  `-u 2048` on the integrated GPU, 766 dispatches a forward where the first
  branch reported 397, the same with `INFR_PROF_OPS`).
- **The paged paths leave their submits out of a forward's dispatch count.**
  `rotate_stream` and `sync_stream` in `adapter.rs` submit the open segment (a
  ring rotation, or the blocking drain before a router readback) without adding
  its dispatches to the count `execute_static` hands the dispatch-cap loop,
  while those segments' GPU time is in the forward's sum. So a paged MoE forward
  reports too few dispatches for its time, the loop sees too much time per
  dispatch, and the cap comes out lower than it should: more splitting, not
  less. It predates this branch (both functions are on `main` as they are) and
  was not changed.
- **The timed window's first-sample rule was not run on a GPU.** Since the third
  review the prior stands in for the samples a kernel does not have yet, so its
  rate comes down only after `work::TIMED_WINDOW` fast readings. Host tests
  cover it; the cut counts and throughputs recorded in plan 12 are from the
  binary before it.
- **`Recorder::free_transient`'s wait has no test.** It now waits for the
  buffers a cut dispatch already submitted before it destroys the profiling
  query pool they write to (a discarded recorder under `INFR_PROF_OPS`). It
  needs a shutdown during a cut forward under profiling and was only read.
- **`INFR_PROF_OPS` across a cut dispatch was checked once, by a run.**
  SmolLM3-3B `-u 2048 -r 1` on the integrated GPU, profiled: the per-op tables
  of the measured forward (73 of them, one a recorder) sum to 27311.6 ms against
  27266.0 ms of GPU time for that forward, no stamp was dropped, and a cut
  dispatch is counted once, with all its ranges under its one label (the tables
  count 694 dispatches where the forward reports 802; the difference fits the
  extra ranges, which were not counted separately). The warm-up forwards are not
  profiled. No test asserts any of it.
- **A timestamp counter that wraps is handled in the arithmetic only.**
  `work::ticks_between` takes an interval under the queue's
  `timestampValidBits`, with a unit test; no device here was seen to wrap, and
  the per-op profile's own differences (`Recorder::report_timestamps`) still
  subtract over 64 bits.
- **A `LiveKernelEvent` 0x141 entry does not always mean dropped work.** Two
  were logged during runs all of whose segments wrote their closing timestamps
  (plan 12 section 0d), so counting those entries over-reports.
- **Not run:** GCN itself (the reporter's card); `INFR_FORCE_WAVE64` on the
  integrated GPU beyond the work-split parity tests; a model with a
  cooperative-matrix prefill on a device slow enough to cut it (the RX 7900 XTX
  cuts those kernels only under the tests' forced budget of 1 ms).

### B227 — PRs 105 to 107 as tuning parameters: what was measured here, and what was not (2026-11-22)

**Tag:** vulkan · tuning · attention · gemv · submit · **Kind:** decisions,
coverage gaps

Three pull requests from the fork of plan 12, written and measured on an RX 580
under RADV, were merged as they stood and each changed a default on every
device. On top of them (branch `fix/pr-followups`) each choice is a tuning
parameter. `gemv.kq_fma` (PR 107: the fp32 decode GEMVs) and
`attn_split.decode_min_chunk` (PR 105: 16 against 64) default to the contributed
behaviour on that class of device only, so on the RX 7900 XTX and the integrated
GPU they resolve to what ran before the merges, and `gpu_seam_golden_qwen3`,
which PR 105's floor had moved, passes unchanged. `queue.family` (PR 106) is
`auto` by default on every discrete device and, by a table row, on an integrated
GPU under the AMD Windows driver, and `auto` takes a compute-only queue family:
the project owner's decision, for a responsive desktop.

**Measured here.** `infr bench` of Qwen3-1.7B Q4_K_M, the parameter forced each
way with `INFR_TUNE`, 6 interleaved rounds, one process per sample, two copies
of one binary rotated between the arms, context 8192. Each cell is the mean with
the lowest and highest sample; the load column is the machine's total CPU over 3
s before and after the row. `Vulkan0` is the RX 7900 XTX and `Vulkan1` the Ryzen
integrated GPU, both under the AMD Windows driver, with the Windows desktop
running on the machine.

The `Vulkan0` rows are in `perf/devices/rx7900xtx-amdwin.md`; the `Vulkan1` rows
are in `perf/devices/raphael-amdwin.md`.

**The compute-only family here.** Both devices have one (queue family 1) and it
reports 64 valid timestamp bits, read from the startup log. The `queue.family`
rows in the device files compare `graphics` with `compute`; they were taken
while the parameter was still a switch, whose two positions are those two
families. On the compute-only family, on each device, `first_forward_split`,
`work_split_parity`, `gpu_seam_golden_qwen3` (the hash unchanged, so the queue
does not change generated output) and `gpu_seam_tolerance_qwen3` / `_qwen35`
passed. Timestamps work on it: a profiled `pp512` on `Vulkan0`
(`INFR_PROF_OPS=1`) reported a device total of 42.1 ms for a forward of 47.0 ms
wall on the compute-only family, against 41.3 ms of 46.7 ms on the universal
one. The integrated GPU's row in `table.toml`
(`amd-proprietary-integrated-compute-queue`) rests on the two `Vulkan1` rows in
`perf/devices/raphael-amdwin.md`. Not measured: how long a submit may run on
that family before Windows resets the device (the `Vulkan1` figures of plan 12
section 0d are from the universal family).

**Forced configurations, `Vulkan0`.** The slice's GPU test set (49 tests: the
golden, `gpu_seam_tolerance_*`, the split and parity binaries, the new kernel
tests) passed whole at the defaults on both devices and under `INFR_NO_I8DOT=1`,
`INFR_NO_COOPMAT=1`, both together and `INFR_FORCE_WAVE64=1`. The two capability
masks do not reach the whole-model tests of `infr-llama`
(`docs/gpu-tolerance.md`), so those runs exercise them in `infr-vulkan`'s tests
only. Under `INFR_TUNE=gemv.kq_fma=true`, which does reach them, 48 passed and
`gpu_seam_golden_qwen3` did not: the fp32 decode kernels give the continuation
`0x94f246b09d34db5d`, the same one the 16-key floor gives, where the blessed
hash is of the int8 decode path. Every tolerance test passed with it on, so the
fp32 path is inside the CPU-reference tolerance; the golden is a hash of one
device's default path and is not expected to hold under a forced kernel.

**Decisions that need a call:**

- **The decode floor on the RX 7900 XTX.** 16 measured faster there at depths
  16, 64 and 256 and the same at 1024 and 4096 (table in
  `perf/devices/rx7900xtx-amdwin.md`), so by speed alone it should be 16. It
  stays 64 because 16 changes decode's attention sums for every context under
  2048 keys, and `gpu_seam_golden_qwen3` then generates a different continuation
  (hash `0x94f246b09d34db5d` where the blessed one is `0xcf56ba8c4bb5c455`, from
  the test's failure message; the text it printed reads as a normal answer).
  That golden is retired since 2026-11-23 (plan 11's G4: the chained and the
  replayed decode are held to the per-token path bit for bit instead, B207), so
  no hash holds the floor any more. Measured that day on the RX 7900 XTX under
  RADV with `INFR_TUNE=gemv.kq_fma=true,attn_split.decode_min_chunk=16` (both
  forced together; the built kernels show `native_gemv_kq_fma_*`): every model's
  `gpu_seam_tolerance_*` case passes, greedy check included. One test of the set
  fails under the two together,
  `gpu_seam_tolerance_float_runs_build_no_int8_kernel`, at its own guard: with
  `gemv.kq_fma` forced the shipped configuration builds no int8 kernel under
  RADV (the int8 prefill GEMM does not run there either, B231), so the check
  says it cannot fail. Each alone, the same day, device and driver, with
  `infr tune check` on Qwen3-0.6B Q4_K_M (every check of the model's six
  configurations and the greedy check; no default was changed):

  | Forced                                                     | Verdict | Closest to a bound                                                          | Decode worst KL, `gpu` (Int8) | Decode worst KL, `gpu-float` (Float, bound 8.5e-5) |
  | ---------------------------------------------------------- | ------- | --------------------------------------------------------------------------- | ----------------------------- | -------------------------------------------------- |
  | nothing                                                    | PASS    | 0.49 of it: `gpu-float` prefill mean KL 3.575e-6 against 7.3e-6             | 4.626e-3                      | 1.602e-5                                           |
  | `--set kernels.vulkan.tune.attn_split.decode_min_chunk=16` | PASS    | 0.53 of it: `gpu-float-ub32` decode logit deviation 1.014e-3 against 1.9e-3 | 7.588e-3                      | 1.411e-5                                           |
  | `INFR_TUNE=gemv.kq_fma=true`                               | PASS    | 0.57 of it: `gpu-float-ub32` decode logit deviation 1.091e-3 against 1.9e-3 | 1.564e-5                      | 1.564e-5                                           |

  Each override is seen in the values. Against the unforced run's table, 27
  decode lines, one prefill line (`gpu-ub32`'s logit deviation) and one greedy
  token count differ with the floor at 16; 23 decode lines, the same prefill
  line and one token count with `gemv.kq_fma`, where the shipped configuration's
  decode lands at the int8-free one's distance (its decode GEMVs are then the
  fp32 ones). So on this device and driver, for this model, each is inside the
  rows on its own. Still to do before the default changes: the whole GPU gate
  with the floor at 16 alone, on the Windows driver the speed was measured on;
  neither was run. To try it: `INFR_TUNE=attn_split.decode_min_chunk=16`, which
  reaches the tests too, and `infr tune check <model>` under it for one model at
  a time. If it is taken, a class row in `table.toml` for
  `vendor = "amd", driver = "AMD_PROPRIETARY", integrated = false` is the place,
  with these figures as its source.

- **The decode floor on the integrated GPU** stays 64: 16 measured slower there
  at depths 256 and 1024 and within the samples' spread elsewhere.
- **The compute-only family on the RX 7900 XTX** is the default
  (`queue.family = auto`) by the owner's decision and costs 4.2% of decode
  there; whether that buys a more responsive desktop on Windows was not measured
  (no frame-time or compositor statistic was taken while a forward ran). B228
  has the conditional follow-up.
- **`gemv.kq_fma` on devices with an accelerated dot** stays off: the table
  above has what on costs.

**Left inline, measured on Polaris only (PR 107):** the rows-per-workgroup
picker `Recorder::kq_fma_gemv_rows` (8 rows only when that fills the last pass
at least 1.1 times better and still leaves 4 workgroups per compute unit) and
`Recorder::linear_f32_at`'s threads-per-output choice for `linear_f32_mo` (64,
or 32 when a row has under 128 vec4s). Both are hardware-shaped numbers of the
kind plan 10 makes tuning parameters; neither was swept here, because on both
devices here the kernels they shape are off by default.
`Recorder::linear_native_routed_at`'s bf16 arm also still requires
`out_f <= MAX_GROUP_COUNT_X`, which `linear_bf16_at` no longer needs (it splits
its grid); a wider one-row bf16 weight takes the generic GEMV.

**Changed on top of the PRs without the RX 580 to check them:**

- **`precise` in `native_gemv_kq_fma.comp` and its `_mrow` twin.** It was needed
  for the verify twin to be bit-identical to the decode kernel on the RX 7900
  XTX. It can only cost speed where the compiler was contracting multiply-adds.
  `kq_fma_gemv_bw` on the RX 7900 XTX: one run before and three after, single
  shapes between 15% lower and 36% higher, which is that bench's own spread from
  run to run, so no cost was established and none excluded. Not measured on GCN,
  the class the kernels are on for.
- **Decode takes the fp32 K-quant kernel ahead of the int8 GEMV at the plain
  (non-fused) `Linear` site.** As merged, `mmv_mw_choice` ran first there, so on
  a device with an int8 dot a plain decode `Linear` of 2M elements or more kept
  the int8 kernel (the fused-residual site already had the fp32 one first). PR
  107's commit message describes the order now in the tree, and its figures were
  taken in the fork; whether the merged order was ever what ran on the RX 580 is
  not known here.
- **A device that reports no facts** (the `unknown` fixture: no matrix units, no
  accelerated dot, not integrated) gets all three contributed defaults:
  `gemv.kq_fma` on, floor 16, compute-only queue. That follows the class rule;
  nothing was run on such a device.

**Not verified:**

- **No whole-model MTP run with a parameter forced.** At the defaults, on RADV
  (2026-11-23, Linux, Mesa 26.3.1, headless, Qwen3.5-4B-MTP),
  `mtp_head_cpu_vulkan_parity` passes on the RX 7900 XTX and the integrated GPU.
  `mtp_spec_matches_target_only_greedy`, ignored as "MTP parked", passes on the
  RX 7900 XTX and fails on the integrated GPU, where the speculative stream
  differs from plain greedy from its first words; its doc comment expects a
  failure while MTP is parked, and it was not looked into. No term of the GPU
  gate's filter (`docs/gpu-tolerance.md`) selects that test, so a gate run never
  shows its state on either device. Neither was run with
  `attn_split.decode_min_chunk=16` or `gemv.kq_fma=true` forced, the two
  settings the PRs brought, nor on Windows.
- **The work bound's 2 s on the compute ring.** `crate::work` assumes a submit
  is reset after about 2 s (plan 12 section 0d), measured on the universal
  family of the integrated GPU under Windows. No reset was provoked on a
  compute-only family on any device or driver, so whether the limit there is the
  same, longer (amdgpu's documented compute-ring timeout) or tighter (what
  `docs/igpu.md` records for an integrated part under RADV) is unknown. The
  dispatch-budget probe (`tests/dispatch_budget_probe.rs`) with
  `INFR_TUNE=queue.family=compute` would measure it here; on Linux it needs the
  RX 580.
- **The compute-only family on other drivers.** NVIDIA, Intel, and RDNA under
  RADV were not run. `VulkanBackend::pick_queue_family` refuses a family with no
  valid timestamp bits; both devices here report 64 for theirs, so the refusal
  is covered by its unit test only.
- **A verify batch and decode agree bit for bit only where the chunk is the
  floor.** Past 32 times the floor the chunk is `span / 32`, and a batch's rows
  share the batch's span while each decode step has its own, so the two cut
  differently. That was so before the PRs (from 2048 keys); at floor 16 it
  starts at 512 keys.
- **Static and replay decode cut differently past `floor * 1024` rows of cache
  capacity.** The replay path bakes a floor that rises with the capacity
  (`attn_chunk::baked_min_chunk`), the static path (`INFR_SEAM_NO_REPLAY`, and
  every verify batch) does not. Before the PRs that began at 65537 rows; at
  floor 16 it begins at 16385, so a slow-class device with a context past 16384
  is in it. `replay_cuts_a_span_like_the_static_path` pins where the two agree.
- **`linear_f32_mo_covers_a_vocabulary_wide_output` does not fail without the
  grid split on the RX 7900 XTX**: with the kernel put back on a one-dimensional
  dispatch the driver ran 65536 workgroups anyway. The split is held by
  `elementwise_ops_split_wide_grids`, which lowers the split point; the
  vocabulary test fails when the kernel's flat-index recovery is removed.

### B228 — the compute-only queue on Linux: what to measure; display detection declined (2026-11-22)

**Tag:** vulkan · submit · tuning · linux · **Kind:** measurement to run,
decision

infr submits on a COMPUTE-only queue family by default where a device has one
(tuning parameter `queue.family`, default `auto`;
`VulkanBackend::pick_queue_family`). The reason is a responsive desktop: the
compositor renders on the universal family's ring, and a long forward on that
ring stalls its frames. Nothing about it has been measured on Linux by the
project. The owner has a Linux machine and will run this.

**What is unmeasured.** The cost or gain of the compute-only queue on Linux
under RADV (amdgpu), on whatever GPU that machine has, in two states:
**headless** (no compositor or display server running) and **with a desktop
session running**. The owner's hypothesis is that headless it costs nothing. The
only Linux figure is the contributor's, on an RX 580 under RADV (Polaris10), in
the description of pull request 106 under "Cost": qwen2.5-0.5b Q4_K_M, pp512
1311.6 to 1299.9 t/s and tg256 161.6 to 152.2 t/s, "about 6% decode", prefill
unchanged; and in the same description and the changelog, zeta-2.1 Q4_K_M,
prefill 153 to 166 tok/s and decode 31.2 to 30.7 tok/s while glxgears held 130
fps where it had dropped to 7. Whether a desktop was running during the qwen2.5
re-measurement is not stated (glxgears implies one for the zeta run).

**Measured on Windows** (this slice; AMD proprietary driver, desktop running,
Qwen3-1.7B Q4_K_M, 6 interleaved rounds, the universal family against the
compute-only one):

The `Vulkan0` rows are in `perf/devices/rx7900xtx-amdwin.md`; the `Vulkan1` rows
are in `perf/devices/raphael-amdwin.md`.

So on Windows it costs 4.2% of decode and 1.1% of prefill on the discrete card
and nothing measurable on the integrated one (the device files have the samples'
ranges and the load). **Desktop responsiveness was not measured there**: no
objective method was found in that session (no frame-time or compositor
statistic was taken while a forward ran), so on Windows the benefit the default
is for is unmeasured, and with a desktop running on Linux it is too, beyond the
contributor's glxgears figure.

**Measured on Linux (2026-12-02).** RX 7900 XTX under Mesa RADV 26.3.1, kernel
7.3.6-arch1-2, Qwen3-1.7B Q4_K_M, three interleaved rounds of `-r 3` per arm,
with a desktop session running (Hyprland; whether it drives the measured GPU was
not recorded):

| Arm                      | tg128, t/s          | pp512, t/s                |
| ------------------------ | ------------------- | ------------------------- |
| compute-only (`compute`) | 463.8, 462.4, 463.3 | 14839.8, 14891.8, 14780.5 |
| universal (`graphics`)   | 467.5, 466.4, 464.4 | 15090.8, 14893.0, 14859.1 |

So the compute-only family costs 0.6% of decode (mean 463.2 against 466.1) and
0.7% of prefill (14837.4 against 14947.6) here — an order of magnitude less than
the 4.2% the same card shows under the AMD Windows driver. The startup line
picked queue family 1, compute-only, with 64 valid timestamp bits. Desktop
responsiveness was still not measured (no frame-time statistic taken while a
forward ran), and the headless arm was not run: it needs the display manager
stopped, which this session could not do. The work bound's checks pass on the
compute family — `work_split_parity`'s and `first_forward_split`'s 8 GPU tests,
run with `--run-ignored all`. `amdgpu.lockup_timeout` exists here with the
`[GFX,Compute,SDMA,Video]` format and a 2000 ms default, and
`/sys/module/amdgpu/parameters/lockup_timeout` is empty (the default applies),
so `submit.budget_ms`'s 500 ms assumption against a ~2 s reset holds on the
compute ring as it does on the graphics ring.

**A confound in the Windows table, not controlled.** Which GPU drove the desktop
during those runs was not recorded. The owner's reading is that the integrated
GPU showed no cost because it was not driving any display, while the RX 7900
XTX, which was, showed 4.2%. If that is right, the cost follows the display, not
the device: it is one more reason the default is the compute-only queue (below),
and it means the tuning row that sets `queue.family = auto` for AMD integrated
GPUs on the proprietary driver rests on a measurement of an integrated GPU with
no display attached. To settle it on Windows: repeat the A/B with the monitor on
the integrated GPU's output, and again with the RX 7900 XTX driving nothing.

**Commands.** Build `infr` in release. The model is `Qwen3-1.7B-Q4_K_M.gguf`
from the `unsloth/Qwen3-1.7B-GGUF` repository (`$M` below). Pick the device with
`infr devices` and put its name in `$DEV` (`Vulkan0`, ...).

```sh
infr devices
infr tune show --dev $DEV    # the queue.family line: value, source, family picked

# The same setting from each of its three places (use any one):
#   config file:   [kernels.vulkan.tune]
#                  "queue.family" = "graphics"     # auto | compute | graphics
#   environment:   INFR_TUNE=queue.family=graphics
#   command line:  --set kernels.vulkan.tune.queue.family=graphics
infr tune show --dev $DEV --set kernels.vulkan.tune.queue.family=compute  | grep queue.family
infr tune show --dev $DEV --set kernels.vulkan.tune.queue.family=graphics | grep queue.family

# Interleave the two arms, at least 6 rounds, one process per sample.
for r in 1 2 3 4 5 6; do
  for q in graphics compute; do
    echo "round $r queue.family=$q"
    INFR_TUNE=queue.family=$q infr bench $M --dev $DEV -p 512 -n 0 -r 1 --json
    INFR_TUNE=queue.family=$q infr bench $M --dev $DEV -p 0 -n 128 -r 1 --json
  done
done
```

Run the whole loop twice: once headless (stop the display manager, or boot to a
text console, and check that no compositor is running) and once inside a desktop
session. Alternate which arm goes first between rounds if the samples drift.
Record with the numbers: the GPU, the Mesa version and the kernel version
(`uname -r`), whether a display server was running and which, whether the
measured GPU is the one driving the display, and the machine's load
(`top -b -n 2 -d 3`) before and after. A figure taken beside another build or
benchmark is labelled with that load or retaken.

**What else to check there.**

- **The family in use.** The startup log line
  `[infr] vulkan: queue.family = auto, picked queue family N (compute-only, timestampValidBits B): ...`
  names it and says why, and the `queue.family` line of `infr tune show` carries
  the same text after the value's source. Use `compute` for the measured arm,
  not `auto`, so that a fallback to the universal family is a warning and not a
  silent second `graphics` arm. `B` must not be 0: a compute-only family with no
  valid timestamp bits is refused with a warning that says so, and the universal
  family is used.
- **Timestamps on it.**
  `INFR_PROF_OPS=1 infr bench $M --dev $DEV -p 512 -n 0 -r 1` prints a per-op
  device report; its `device total` should be a little under the forward's wall
  time (512 divided by the reported t/s). On the RX 7900 XTX under Windows it
  was 42.1 ms of 47.0 ms on the compute-only family and 41.3 ms of 46.7 ms on
  the universal one. A total far off the wall time, or zero, means the segment
  timing the submit splitter and the work bound (`crate::work`) rely on is wrong
  on that family.
- **The work bound's times.** `crates/infr-vulkan/tests/work_split_parity.rs`
  and `first_forward_split.rs` pass on that family
  (`INFR_DEV=$DEV cargo nextest run --release --run-ignored all -E 'binary(work_split_parity) | binary(first_forward_split)'`;
  the first builds its config from the environment without `INFR_TUNE`, so it
  follows the device's default, which is `auto` on a discrete card).
- **The watchdog that applies.** amdgpu's `lockup_timeout` module parameter
  takes per-ring values (graphics, compute, and others; `modinfo amdgpu`
  describes the order, and `/sys/module/amdgpu/parameters/lockup_timeout` holds
  what is set; neither was read in the session that wrote this). The work bound
  assumes a submit is reset after about 2 s (`submit.budget_ms`, plan 12 section
  0d), which was measured on a graphics ring. Record the value that applies to
  the compute ring on that kernel. If it is longer, the bound is merely
  conservative there; if a reset is ever seen on the compute ring, the time the
  submit had run is the missing number (a failure lists the last forward
  segments with their GPU times).

**Measured on Linux, headless (2026-11-23).** infr at `a66f3d06`, RADV (Mesa
26.3.1, kernel 7.3.5), no display server running (Hyprland closed; the monitor
is cabled to the RX 7900 XTX and nothing drew to it), Qwen3-1.7B Q4_K_M, context
8192, 6 interleaved rounds with the first arm alternating, one process per
sample, `graphics` against `compute`. Each cell is the mean with the lowest and
highest sample. The machine's CPU was between 89.8% and 96.8% idle over 3 s
before each sample; no build, test or GPU work of ours was running, and what
used the rest was not identified.

| Device                                    | What, t/s | `graphics`                      | `compute`                       | Change |
| ----------------------------------------- | --------- | ------------------------------- | ------------------------------- | ------ |
| RX 7900 XTX (RADV NAVI31)                 | tg128     | 476.53 (476.07 to 477.22)       | 466.97 (466.56 to 467.36)       | -2.0%  |
| RX 7900 XTX (RADV NAVI31)                 | pp512     | 15155.32 (15106.65 to 15308.38) | 15122.66 (14917.06 to 15278.53) | -0.2%  |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | tg128     | 28.84 (28.68 to 28.88)          | 28.86 (28.85 to 28.87)          | +0.1%  |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | pp512     | 240.44 (240.03 to 240.61)       | 240.28 (240.02 to 240.36)       | -0.1%  |

So the owner's hypothesis, that the compute-only queue costs nothing headless,
does not hold on the RX 7900 XTX: decode is 2.0% slower with samples that do not
overlap, so part of the cost is the ring and not contention with a compositor.
Prefill and the integrated GPU show nothing beyond the samples' spread. On both
devices `compute` picked queue family 1 (compute-only, `timestampValidBits` 64),
read from the startup line. A profiled pp512 (`INFR_PROF_OPS=1`) reported a
device total of 31.8 ms on the universal family and 33.1 ms on the compute-only
one on the RX 7900 XTX, and 2.12 s on both on the integrated GPU, so timestamps
work on the compute-only family under RADV. `lockup_timeout` reads empty in
`/sys/module/amdgpu/parameters`, and `modinfo amdgpu` gives its default as 2000
ms with the format `[GFX,Compute,SDMA,Video]`: on this kernel one default covers
every ring.

**Measured on Linux, in a desktop session (2026-11-24).** The same pinned binary
(`a66f3d06`) and script (`~/.cache/infr-queue-ab/run.sh desktop`), RADV (Mesa
26.3.1, kernel 7.3.5), Hyprland running (Wayland, Xwayland beside it), DP-1
connected on the RX 7900 XTX, Qwen3-1.7B Q4_K_M, 6 rounds with the first arm
alternating, the CPU 99.4% to 99.7% idle in every reading before a sample.
Medians, with the lowest and highest sample; the headless arm's medians beside
them (a different window, so compare the changes, not the absolute figures):

| Device                                    | What, t/s | `graphics`                      | `compute`                       | Change | Headless change (medians) |
| ----------------------------------------- | --------- | ------------------------------- | ------------------------------- | ------ | ------------------------- |
| RX 7900 XTX (RADV NAVI31)                 | tg128     | 476.02 (475.26 to 476.96)       | 466.11 (465.31 to 467.62)       | -2.1%  | 476.55 to 466.99, -2.0%   |
| RX 7900 XTX (RADV NAVI31)                 | pp512     | 14805.47 (14611.26 to 14887.35) | 14718.94 (14636.36 to 14984.77) | -0.6%  | 15124.48 to 15134.65      |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | tg128     | 28.66 (28.64 to 28.68)          | 28.66 (28.65 to 28.69)          | 0      |                           |
| Ryzen integrated (RADV RAPHAEL_MENDOCINO) | pp512     | 239.25 (239.04 to 239.31)       | 238.97 (238.83 to 239.13)       | -0.1%  |                           |

So the compute-only family's decode cost on the RX 7900 XTX under RADV, about
2%, is the same with and without a desktop session: it is not caused by the
desktop sharing the GPU, and the hypothesis that it vanishes headless is
refuted. Raw samples: `~/.cache/infr-queue-ab/headless.log` and `desktop.log`
(the lines starting `sample dev=`).

**Still not measured on Linux:** any measure of desktop responsiveness, and the
work bound's tests on the compute-only family. The transfer-queue candidate
(B230) and the Windows side (the display confound above) stay open. llama.cpp
makes the same default choice (`ggml-vulkan.cpp`,
`ggml_vk_find_queue_family_index` avoiding the graphics bit) and has the same
escape hatch, `GGML_VK_ALLOW_GRAPHICS_QUEUE`, commented "it can increase
performance on RADV"; it does nothing else about the cost.

**Decided (owner, 2026-11-22): no display detection.** The compute-only queue is
the default, and a user who wants the last of the throughput at the desktop's
expense sets `queue.family = graphics` (the model runs faster, the desktop may
lag while it does). `docs/config.md` states that trade-off. Detecting whether a
GPU drives a display, and switching queues on it, was **considered and
declined**: the setting already gives the choice to the one person who knows
which they want, and detection would be per-platform code (Vulkan has no direct
query; `VK_KHR_display`, DRM connector status and DXGI outputs were the
candidates, none researched) for a queue family that is chosen once, at device
creation. The measurements above are still worth taking, as figures for the
docs, not to decide a mechanism.

**Left to do, code, not started:** the integrated-GPU rule. By rule an
integrated GPU still defaults to `graphics` (the contributor's reason: under
RADV the compute ring's hang budget measured tighter on one), with a table row
setting `auto` for the AMD proprietary driver. The decision above reads as
`auto` everywhere a usable compute-only family exists. Before changing the rule
(`queue.family`'s default in `tuning/families.rs`, the snapshots and
`queue_family_follows_the_device_facts`), check the contributor's hang-budget
finding on an integrated GPU under RADV, since the work bound assumes 2 s.

### B230 — a second queue for transfers, as llama.cpp has: a candidate for the streaming work (2026-11-23)

**Tag:** vulkan · streaming · pager · submit · **Kind:** candidate, not
researched past the reference

infr submits everything on one queue. llama.cpp's Vulkan backend (checkout at
`57291f2`) also creates a transfer queue: `ggml_vk_find_queue_family_index`
looks for a family with the transfer bit that has neither the compute nor the
graphics bit, falls back to any other family than the compute one, and its
copies can then go out on that queue (`async_use_transfer_queue`, on by default
only for AMD discrete, non-GCN devices when the graphics queue is avoided, else
by `GGML_VK_ASYNC_USE_TRANSFER_QUEUE`).

**Where it could matter here.** Not decode: infr's pipeline is GPU-resident and
a decode step moves almost nothing between host and device, so a transfer queue
would not touch the compute-only queue's decode cost (B228). The candidate is
streaming (plans 05, 06 and 08): the pager's weight uploads on a queue of their
own while a forward runs on the compute queue, where today they share one submit
stream.

**What is known.** Read with `vulkaninfo` on the Linux machine under RADV (Mesa
26.3.1): neither the RX 7900 XTX nor the Ryzen integrated GPU has a
transfer-only family. Each has a universal family (1 queue), a compute and
transfer family (4 queues), video decode, video encode, and a sparse-binding
family with no timestamp bits. So on RADV the choices are a second queue of the
compute-only family, or the universal family, which is where llama.cpp's
fallback lands there.

**Not known, needed before building anything:** whether the AMD Windows driver,
NVIDIA or Intel expose a transfer-only family (not read); whether uploads on a
second queue overlap a running forward at all on one device, or the hardware
serialises them; what the cross-queue synchronisation costs (a buffer written on
one queue and read on another needs a semaphore or a fence between the two); and
how it sits with the work bound, which times and cuts one queue's submits. The
measurement that decides it: a streamed model that does not fit, uploads on one
queue against two, tokens per second and the pager's upload time.

### B222 — what the bounded GPU waits did not verify (2026-11-18)

**Tag:** vulkan · tests · **Kind:** coverage gaps

- **Dropped work is detected on one kind of submit only.** After a watchdog
  reset AMD's Windows driver signals the fence of work it threw away (plan 12
  section 0c). The backend catches that by the segment's closing timestamp
  (`recorder::account_segment`), which exists only on a forward segment from a
  non-persistent recorder (`Recorder::finish`, `PendingSegment::wait`) on a
  queue that writes timestamps (`segment_ts_period`). NOT checked:
  `RecordedCmd::replay` and `replay_n` (every replayed decode token and the
  chained decode: persistent recorders carry no timestamps), `one_shot`
  (uploads, downloads through staging, fills, probes), the weight staging ring,
  the tensor-parallel copies, and every submit on a queue without timestamps.
  After such a wait returns, the decode reads its logits from mapped memory, so
  a reset during a replay can hand back wrong logits; the lost device is
  reported only by the next submit (in every harness run of section 0c the next
  submit did report it). That error now also lists the last forward segments
  submitted, with their GPU times (`gpu_wait::RecentSegment`), so the forward
  that was cut can be told from it; it still cannot say that a decode replay was
  the one. A general detector was considered and not built: a completion marker
  the last command of every submit writes (the host clears a mapped word before
  the submit and checks it after the fence) would cover every path, at a
  transfer write and a barrier per submit, and on the persistent replays the
  value must change per replay, which the recorded command buffer cannot do
  without re-recording or a host-side reset per token. Worth doing with a decode
  A/B to show its cost; until then this is the gap.
- **The bounded wait costs decode about 0.4%; accepted for now (2026-11-19).** A
  returned error is a better failure than a hang or a killed process.
  Interleaved A/B against `main` (`086ebff0`), Qwen3-1.7B Q4_K_M, six rounds
  each, no other session on the machine: tg128 476.87 against 478.59 t/s on the
  RX 7900 XTX (branch lower in all six rounds) and 27.20 against 27.31 on the
  integrated GPU (lower in five of six); pp512 11910 against 11970 and 231.38
  against 231.66 (lower in four and six of six). About 7.5 µs per decode token
  on the XTX and about 80 to 150 µs on the integrated GPU (two A/Bs). **The
  cause is the fence wait itself on AMD's Windows driver, on both GPUs:** with
  the fence still on the work's own submit but waited by `vkQueueWaitIdle`
  instead, decode matched `main` (XTX 478.52 against 478.28, five rounds;
  integrated GPU 27.31 against 27.30 with the branch at 27.24, six rounds). On
  the XTX, waiting on the fence with no timeout (475.64), spinning on
  `vkGetFenceStatus` for up to 5 ms first (476.45) and waiting on a timeline
  semaphore (`vkWaitSemaphores`, no fence reset; 475.90) all cost the same as
  the bounded wait, so it is how late the driver reports a fence or semaphore
  signalled, not the timeout, the reset or a wake-up; the device-fault extension
  made no difference (475.76 without it). Those four variants ran on the XTX
  only. Why the integrated GPU pays ten to twenty times more per token is not
  known. Alternatives for later:
  - `vkQueueWaitIdle` for the decode replay only, bounded from outside: a
    watchdog thread that, past the bound, reports the stuck submit and ends the
    process (the waiting thread cannot be released).
  - One watchdog for every wait: each wait stores a deadline in an atomic before
    it blocks in `vkQueueWaitIdle` and clears it after, and one monitor thread
    wakes about once a second and ends the process with the report when a
    deadline has passed. The same failure mode as the first, cheaper and simpler
    than two wait styles.
  - Not an option: bounding only every Nth token, because the others stay
    unbounded.

  The experiment code is not in the tree.

- **The missing-closing-timestamp check has no automated test.** It fired on
  real hardware in the three production runs of plan 12 section 0c (`infr bench`
  on `Vulkan1`), never in the harness runs, where the next submit reported the
  lost device first; nothing forces a fence to signal without its work. The
  queries are reset from the host at creation (`hostQueryReset`, enabled where
  offered: both GPUs here), so a dropped command buffer leaves them reliably
  unavailable; without that feature they are reset inside the command buffer,
  and a dropped buffer leaves them undefined. The timeout path has a forced test
  (`gpu_wait::tests::gpu_wait_timeout_poisons_the_backend_and_drops_cleanly`; on
  2026-11-18 it failed with the bound replaced by `u64::MAX`, "a 1 ms bound must
  time out", and passed with it restored); the lost-device path only the real
  reproduction.
- **`infr serve` with a poisoned backend was read, not run.** A request fails
  with the error (500, or the stream's error frame) and so does every later one
  on that model, as a lost device already did; the server keeps running, so
  other models it hosts stay usable and an operator restarts it. `/health` does
  not report the poisoned backend.
- **Teardown after a timeout leaks the device** (`VulkanShared::drop` skips
  every destroy once poisoned). Process exit was checked on Windows (the
  reproduction exits and `infr devices` lists both GPUs afterwards); a
  long-lived embedder that recreates backends after a failure would keep the
  leaked one.
- **Metal's waits were not reviewed** for the same unbounded-wait pattern.

### B-TOL-ROWS-LLAMA-QWEN3-1.7B — what the new Llama-3.2-1B and Qwen3-1.7B rows leave (2026-11-29)

**Kind:** coverage gap, being closed.

Llama-3.2-1B-Instruct Q4_K_M and Qwen3-1.7B Q4_K_M have Float, Int8 and KvQ8
rows in `TABLE` (`crates/infr-llama/src/tolerance/table.rs`), set 2026-11-29
from the AMD session's three devices and the Intel iGPU (docs/gpu-tolerance.md,
"The table"), so `infr tune check` scores them. Left:

- **`gpu_planted_llama32` has run on the Intel iGPU only** (2026-11-29: passed;
  (d) caught in Float at 3.19x, (d1) missed, as allowed). The AMD devices are to
  run it
  (`INFR_DEV=VulkanN cargo nextest run -p infr-llama --release --features mutations --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_planted_llama32)'`)
  and its `PLANTED` lines go in docs/gpu-tolerance.md ("Mutations"). Qwen3-1.7B
  relies on `gpu_planted_qwen3`, the same architecture.
- **No `gpu_seam_tolerance_*` test runs the two models**; only `infr tune check`
  scores them. A test calling `forced::gate("llama32-1b")` and
  `forced::gate("qwen3-1.7b")`, beside `gpu_seam_tolerance_qwen3`, would put
  them under the gate filter.
- **Qwen3-1.7B's Int8 steady KL bound is set by one run** (RX 7900 XTX with
  `INFR_NO_COOPMAT=1`, one int8 code on the non-coopmat tier), so it is loose
  for the other devices. Needs a call: keep it, or turn on two int8 codes
  (`gemm.mmq_lo`) for that tier and re-set the row without the one-code run.

### B-CPU-TUNING-TABLE — tuning per CPU and per data type on the CPU backend (2026-12-01)

**Tag:** perf · CPU backend · **Kind:** design needed, owner direction
2026-12-01 ("we might have to support both per CPU and per data type tuning on
CPU").

The CPU backend's kernel settings are single global values
(`kernels.cpu.packed_tile`, `kernels.cpu.moe_blocking`,
`kernels.cpu.moe_largest_first`, the decode-once route choices in
`crates/infr-cpu/src/lib.rs`), so a setting that wins on one CPU and loses on
another, or wins for one weight format and not another, has no home. Two
measured cases need one (B235): the packed GEMM's token tile, where six beats
eight for Q6_K on the Ryzen 5 7600 (Zen 4) and loses to it on the Ryzen 9
9950X3D (Zen 5); and the MoE expert blocking, which may pay at the AVX2 tier
only. The Vulkan backend already has the shape: a table of rows keyed by device
facts, with per-format parameters (`mmv_mw.decode_int8@q4_k`) and recorded
evidence (`crates/infr-vulkan/src/tuning/table.toml`). The CPU equivalent is
two-dimensional (owner, 2026-12-01): **per CPU and per data type**. A CPU has no
driver layer, and the CPU model already determines its architecture and ISA, so
rows key on the CPU model alone (an AVX2-only part is simply a CPU whose row
says so), and a row's parameters can differ per data type (e.g. the tile for
Q6_K alone). Each row is backed by a recorded measurement, with
`INFR_TUNE`-style overrides; a tier forced by `INFR_CPU_MAX_TIER` is a test
knob, not a tuning axis. Not designed: how to identify the CPU model portably
(CPUID vendor, family and model on x86-64; the equivalent on Apple silicon and
other ARM), how to match a model the table has no row for, and whether to share
the Vulkan table's machinery.

### B235 — CPU prefill cache blocking: what it does not cover, and what was not run (2026-11-29)

**Tag:** perf · CPU backend · **Blocked on:** other hardware for the
measurements

Plan 21 (CPU prefill cache blocking) shipped and was closed on 2026-12-01; what
it left open is below, with its results in `docs/perf/cpu.md`.

The prefill `Op::Linear` blocking (`crates/infr-cpu/src/prefill.rs`, sized from
`infr_plat::cache`) left these open:

- **The decode-once route covers four formats on x86-64 only.** Q8_0
  (256-element activation), Q4_K, Q6_K and Q5_0 at AVX2 and up are split into a
  decode and a per-token dot (`kernels/rows.rs`); the route
  (`prefill::for_decoded_rows_mut`) takes Q6_K and Q5_0 at every tier from AVX2,
  and Q4_K and Q8_0 below AVX-512. Above it Q4_K's tiles take it, and Q8_0 keeps
  the batch kernel's fixed schedule (`q8_0_decodes_once` in
  `crates/infr-cpu/src/lib.rs`), since its route lost on Llama-3.2-1B on the
  Ryzen 5 7600 at both sizes; see B236. Below AVX-512 Q8_0 trades −0.65% at
  pp512 for +4.9% at pp2048 (the i7-1355U), which the owner accepted. Q5_0, Q4_K
  and Q6_K gained 2–14% on the 9950X3D, the 7600 and the i7-1355U
  (`perf/cpu.md`, "Decode-once per-row kernels, blocked"). Still on the fixed
  schedule, since their kernels decode per call: Q5_K, Q2_K, Q3_K, the IQ and TQ
  formats, the other 32-element formats (Q8_0 at a sub-256 `in_f`, Q4_0, Q4_1,
  Q5_1, IQ4_NL, MXFP4, Q2_0, NVFP4), the float dots, the AVX-512 Q4_K 8- and
  2-row tiles, the scalar tier and every NEON kernel. Each is the same split,
  one format at a time, measured before its default turns on.
- **On the 9950X3D the AVX2 Q8_0 prefill beats the AVX-512 one.** Llama-3.2-1B
  Q8_0 with `INFR_CPU_MAX_TIER=avx2` ran pp512 at 395.6 t/s against 361.8 at the
  default tier on `main` (same six rounds, `perf/cpu.md`), and 334.6 against
  307.5 at pp2048. Both are bit-identical, so this is a free speed-up if it
  holds; not investigated (the AVX-512 kernel's 256-to-512 lane inserts and its
  two dependent adds a pair are the first suspects).
- **The dense prefill does not use the 8-row interleaved Q8_0/Q5_0 VNNI tile**
  (`vec_dot_q32_batch8`), which the MoE expert GEMMs do: gemma-3-1b's Q5_0
  projections run one row at a time. Whether the tile beats the decode-once
  per-row kernel there is not measured.
- **The span level shows no gain yet.** Forced spans at pp2048 cost nothing
  measurable on the 9950X3D, and on a Ryzen 5 7600 (plan 21 S5) automatic,
  unsplit and 4096-token spans ran within 1% at pp8192 and equal at pp16384 with
  the ubatch raised to the prompt (`perf/cpu.md`). Attention is most of those
  runs, so a few-percent effect inside the Linears is not resolved; a per-op
  profile of the Linears at depth would settle it.
- **The innermost level is not sized to L1, and need not be.** A packed 8-row
  group is about 11 bytes per input element, so past roughly 4K inputs it no
  longer fits L1d; but the single-thread microbench
  (`repack::bench::packed_gemm_time_by_reduction_length`) shows no rise in time
  per super-block per token up to 303 KiB groups on the Ryzen 9 9950X3D or 145
  KiB on the Ryzen 5 7600 (solo and with the SMT sibling busy), so splitting the
  reduction has nothing to win (plan 21 S4, closed). The token tile it ran with
  is now `kernels.cpu.packed_tile`, default eight (S4b); the 7600 favours six on
  Q6_K in that microbench. End to end on the 7600, six is level with eight at
  pp512/pp2048 and ahead on real text, by 3.5% on Qwen3-1.7B Q6_K (every round)
  and 2.3% on Q4_K_M (`perf/cpu.md`). On the 9950X3D the same Q6_K comparison
  (Qwen3-1.7B and Qwen3-8B Q6_K, six rounds) has eight ahead of six in every
  cell by 0.5 to 2.7%, so a per-format default is ruled out. Open: a per-CPU
  default (six for Q6_K on Zen 4), which needs a CPU property to key it on that
  the two measured boxes actually differ by, and whether Q4_K follows on Zen 4.
- **The MoE expert GEMMs' blocking and largest-first order are off by default**
  (`kernels.cpu.moe_blocking`, `kernels.cpu.moe_largest_first`; plan 21 S3).
  Both are bit-identical. On the 9950X3D the blocking gained on `infr bench`'s
  prompt (up to +3.5% with AVX2 forced) but stayed within ±1% on real text, and
  largest-first lost about 3% on real text (gaining at most +1.2% on the bench
  prompt) (`perf/cpu.md`, "MoE expert GEMMs"). On the Ryzen 5 7600 (32 MiB L3,
  three rounds per tier), the blocking loses at the default tier on ERNIE (−3.2%
  at pp2048) and is level on Qwen3. With AVX2 forced it gained in 22 of 24
  rounds, real text +0.9% and +2.4%. A per-tier default (on at AVX2) wants a
  six-round repeat on real text and the new bench prompt first. Not measured:
  the i7-1355U and chunks larger than the 1024-row default. Why largest-first
  loses was not investigated; a guess is that it puts the small, weight-bound
  buckets' tasks together at the end, where they contend for memory bandwidth.
- **OS arms run here: Windows, Linux and Apple silicon.** The Linux sysfs walk
  is tested against a fixture tree on every platform, and CI's Linux jobs run
  `this_host_reports_its_caches` against real sysfs. The macOS `sysctlbyname`
  reading (per performance level on Apple silicon, `hw.cacheconfig` on Intel
  Macs) is tested against recorded M1 and Intel Mac values on every platform
  (`macos_sysctl_values_read`), and `this_host_reports_its_caches` passed on
  CI's `macos-15` leg (a one-level Apple-silicon guest, its L2 shared by its 3
  processors; plan 21 S6). Intel Macs have no runner here, so that arm stays
  fixture-only. The CPUID fallback was cross-checked against Windows' report on
  the 9950X3D only.
- **Process affinity on Linux** comes from `std::thread::available_parallelism`,
  which also counts a cgroup CPU quota as a narrower affinity; that errs toward
  smaller blocks, never larger.
- **No cache counters.** `perf` is still not installed on the dev box, so the
  gain (about 2% on Qwen3-1.7B Q4_K_M) is a throughput figure, not a measured
  drop in L3 traffic.

### B236 — Q8_0 prefill on the decode-once route at AVX-512: declined for now (2026-11-30)

**Tag:** perf · CPU backend · **Needs:** its own A/B

Q8_0 takes the decode-once route (`kernels/rows.rs`, `Q8_0Rows`) below AVX-512
only (`q8_0_decodes_once` in `crates/infr-cpu/src/lib.rs`). Below it the owner
accepted the trade, a small loss on short prompts for a larger gain on long
ones. At AVX-512 the route keeps the batch kernel's fixed schedule, because it
lost at both prompt sizes on one CPU. Six alternated rounds each,
Llama-3.2-1B-Instruct Q8_0, `main` against the route (`perf/cpu.md`,
"Decode-once per-row kernels, blocked"):

- Ryzen 5 7600, AVX-512 (Zen 4): −2.8% pp512, −1.9% pp2048, every round.
- Ryzen 9 9950X3D, AVX-512 (Zen 5): +0.9% pp512, +3.5% pp2048.
- For comparison, below AVX-512: the i7-1355U −0.65% / +4.9% (means over its
  five clean rounds), and the 9950X3D held to AVX2 +3.9% / +6.5%.

**The open questions:** why the AVX-512 Q8_0 dot loses in token blocks on Zen 4
while the AVX2 one gains (on the 9950X3D the AVX2 Q8_0 prefill also beats the
AVX-512 one outright, B235), and whether the AVX-512 route pays past some prompt
size there. Either needs its own A/B on the 7600; prefill runs in ubatch-sized
chunks, so a token-count threshold would see the chunk's `m`, not the prompt's.
Not attempted.
