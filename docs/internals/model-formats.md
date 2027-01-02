# Model formats beyond GGUF: how they are read and run

infr reads GGUF files and Hugging Face directories of safetensors, unquantised
(`qwen2`, `qwen3`, `lfm3`) or EXL3. The formats still to come are in
[model-formats](../plan/model-formats.md).

## Two layers: the container and the encoding

`infr_core::loader::WeightSource` is the seam: metadata, a tensor list,
`tensor_bytes(name)` and the chat template. `infr-gguf` implements it, and a
safetensors directory builds the same `Gguf` value a GGUF file does. A new
format is two separate things.

A GGUF's tensor list is not always its directory: a qwen35 file's merged
DeltaNet weights are listed under their split names
([`models/qwen35.md`](../models/qwen35.md#merged-tensors)).

**Containers** (how tensors, metadata and the tokenizer are found):

| Container                           | Where the model description is                                           | Read |
| ----------------------------------- | ------------------------------------------------------------------------ | ---- |
| GGUF                                | in the file                                                              | yes  |
| Hugging Face directory, safetensors | `config.json`, `tokenizer.json`, `tokenizer_config.json` (chat template) | yes  |
| EXL3                                | safetensors plus its own quantization config                             | yes  |
| diffusers directory                 | `model_index.json`, one subdirectory per component                       | no   |
| stable-diffusion.cpp GGUF           | GGUF with Black Forest Labs tensor names                                 | no   |
| MLX directory                       | `config.json` with a `quantization` block                                | no   |

The safetensors container is an 8-byte length, a JSON header and the raw tensor
data. The reader is infr's own (`infr-gguf`'s `safetensors.rs`), on `serde_json`
and `memmap2`, rather than a new crate.

**Encodings** (what a tensor's bytes mean):

| Encoding                                        | Seen in                                     | How infr takes it                                                  |
| ----------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------ |
| F32 / F16 / BF16                                | every unquantised safetensors file          | existing dtypes, as is                                             |
| FP8 E4M3 with block scales (128×128)            | Qwen FP8 releases, DeepSeek                 | a new dtype with kernels, unless an existing one holds it exactly  |
| NVFP4 / MXFP4                                   | compressed-tensors and ModelOpt checkpoints | the existing `Nvfp4` / `Mxfp4` when the bytes match, else a repack |
| Affine int with group scale (and zero or bias)  | MLX packs, GPTQ, AWQ                        | new dtypes per layout, or a lossless repack where one exists       |
| Ternary or binary with a per-128 scale          | Bonsai Image (MLX and gemlite), Bonsai 2    | `PTQ1_0` / `PQ2_0` / `Q1_0`, repacked losslessly                   |
| EXL3 (trellis codes behind a Hadamard rotation) | EXL3 models                                 | `DType::Exl3` and kernels of its own, with `Op::Hadamard`          |
| HQQ, gemlite packs                              | CUDA runtime packs                          | declined unless a model ships in no other form                     |

**The accuracy rule decides how an encoding lands.** A repack into an existing
dtype is allowed only when it is lossless, shown by a test that decodes every
block of a real file both ways and compares bit for bit. Anything else is a new
`DType` with a host dequant, CPU, Vulkan and Metal kernels, and tolerance rows.
A conversion that loses precision is never done silently at load.

**A tensor is looked up by scanning the names,** so a load costs about n² name
comparisons: around 10⁶ for 1,000 tensors, milliseconds against seconds of load.
An index was declined (2026-11-12): `infr-llama` has more such scans than the
loader's own, so indexing one place would not remove the cost. It is worth
reopening only with a measured lookup time on a file of about 2,000 tensors.

## Hugging Face directories

`Gguf::open` takes the directory, single-file or sharded
(`model.safetensors.index.json`). Each safetensors file is mapped as one shard,
so the graph builders, the pager's disk tier and the weight watch read it
unchanged, and `tensor_bytes` stays a mapped slice. Pickle weights
(`pytorch_model.bin` and the like) are refused.

- **Metadata and names:** `infr-gguf`'s `hf/` maps `config.json` onto the GGUF
  keys and HF tensor names onto GGUF names, per arch, following llama.cpp's
  converter (`convert_hf_to_gguf.py` and `conversion/*.py`), permutes included.
  An arch with no table is refused by name.
- **Tokenizer and chat template:** from `tokenizer.json` and
  `tokenizer_config.json`, through the tokenizer infr already has. A
  `chat_template` that is neither a string nor a list is refused at load, where
  the converter warns and drops it.
- **Pulling:** `infr pull org/repo` on a repo with no GGUF fetches the side
  files the loader reads (`infr_gguf::hf_layout::SIDE_FILES`, the index, named
  chat templates), then the weight files the index names (or
  `model.safetensors`), then `generation_config.json`, then `refs/main`. A side
  file outside LFS is capped at the loader's JSON limit. A cached directory
  resolves to its snapshot.
- **Not carried:** `general.name` (the converter takes it from the directory or
  README; infr reads it only for the phi-3 and modern-bert special-token strip
  rules) and the `general.sampling.*` keys (the CLI reads
  `generation_config.json` itself).
- **`infr compare <dir>`** hands the directory to llama-bench, which cannot read
  it; the CLI's oracle path is GGUF only.

Per architecture:

- **`qwen2`:** the qwen3 table with q/k/v biases and without q/k norms. The
  checkout's 1-D tensors stay BF16 where the converter writes F32, so `wload`
  widens a non-f32 `.bias` to f32 before the q/k permute (every GPU `add_bias`
  reads f32).
- **`lfm3`** (`hf::lfm3`): a shape-only change adjusts `TensorInfo` with no copy
  (`Arch::gguf_shape` drops `conv.conv`'s size-1 middle dimension and refuses
  any other size). A tensor the converter computes is built at open
  (`Gguf::with_built`) and has no file range. It builds `rope_freqs.weight`,
  `head_count_kv` per layer, the sliding-window and short-conv keys and both
  rope bases; a full-attention rope type other than `default` / `proportional`,
  a partial or non-default sliding rope and biases are refused. The tokenizer is
  BPE with pre-tokenizer `lfm2`. The converter's `lfm.` strip and media-prefix
  skip, which only the VL, audio and omni checkpoints need, are not done.

**How it is checked:** `crates/infr-llama/tests/hf_safetensors.rs` compares a
directory with a BF16 GGUF of the same model: tensors (byte for byte, or value
for value where the converter widens to F32), metadata apart from a listed set,
token ids, rendered prompts and bit-identical CPU logits. Pairs:
`Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` against unsloth's,
`Qwen/Qwen2.5-0.5B-Instruct` against a twin made with llama.cpp `5676dfbe`,
`LiquidAI/LFM3-1.7B` against LiquidAI's own BF16 file. unsloth's Qwen3 GGUFs
differ from the publisher's files in `tokenizer.ggml.padding_token_id` and the
chat template (same prompts in the cases tested) and lack some keys a current
converter adds; the test lists each by name. A checkout's `lm_head.weight`
(tied) is not compared with `model.embed_tokens.weight`: transformers ignores
it.

## EXL3

### Reading the format

`infr-gguf`'s `hf/exl3.rs` opens and validates an EXL3 directory strictly.
`quantization_config` must have `quant_method` `exl3`, version `0.0.1` and no
key beyond the converter's. Each linear's `.trellis` (int16,
`[in/16, out/16, 16*K]`), `.suh` and `.svh` (F16) become one `DType::Exl3`
weight over the trellis bytes (zero-copy, no block geometry: every per-row path
refuses it), the scale vectors as F16 tensors `<weight>.exl3_suh` / `.exl3_svh`,
and an `Exl3Weight` in `Gguf::exl3_weights()`. The stored `lm_head` is the
output head whatever `tie_word_embeddings` says (ExLlamaV3's rule).
`quantization_config.json`'s `tensor_storage` is checked against the header both
ways. Refused by name: half-integer and out-of-range `K`, the `mcg` and `mul1`
codebooks (only the default 3inst is read), a linear's `.bias`, `.scale`, `.su`
or `.sv`, an incomplete linear, and a width that is not a multiple of 128.

`infr_gguf::exl3` decodes a whole matrix on the CPU, transcribed from
ExLlamaV3's `tests/testlib/trellis.py` (MIT notice in the file header), for
integer `K` 1 to 8. The Hadamard is `infr_core::graph::hadamard_block`, shared
with `Op::Hadamard`. With `INFR_EXL3_TENSOR_DUMP` set, the tests compare it with
tensors dumped by `scripts/exl3_dump_tensors.py`: the rotated weight is
bit-exact with ExLlamaV3's, and the full weight is within the bound stated on
`full_weight_bound` (the reference rounds to fp16 after each step, infr does
not).

### The oracle

ExLlamaV3 1.7.1 (MIT) runs as the reference from `ref/.venv-exl3` on CUDA; the
recipe and versions are in
[`reference-implementations.md`](../testing/reference-implementations.md).
`scripts/exl3_dump_logits.py` dumps a model's last-row logits for a prompt, with
a provenance JSON. The dump is not tracked; regenerate it and check it against
this record (2026-12-08):

- Model: `turboderp/Qwen3-0.6B-exl3`, branch `3.0bpw`, hub commit
  `d46a12a64d5a0a9a546d862855c8f390b16b7436`; `model.safetensors` sha256
  `9c0159c61063a9a2fa632f7e028eb0f1ce6fa75606859fe5d7f6bb773a56a730`.
- Runtime: ExLlamaV3 wheel sha256
  `675c3ec31657bffc8f4c7bb90cd53181c9c945d0570788844adea713de297de3`, torch
  2.10.0+cu128, no KV cache (`attn_mode` `flash_attn_nc`).
- Prompt: `The capital of France is`, no BOS, token ids
  `[785, 6722, 315, 9625, 374]`.
- Dump: 151936 f32 logits, all finite, top-5 ` Paris` (16.19), ` the`, ` `,
  ` in`, ` located`. `.bin` sha256
  `3e5846a4c3c50167c97b5eb8b6afc66e5b747dbc925c7466ba51d250ff0f66e7`;
  `-tokens.bin` sha256
  `5d2eb20a2c858ea86a32b984887767141c5b02b7530bdcc42b0fa31d31cee0d0`.
- Determinism: from an MX550 (compute capability 7.5, driver 620.85.02, CUDA
  12.8), bit-identical over two runs and a rebuilt environment. Another GPU may
  differ in the last bits, so a dump is compared within the tolerance, never by
  hash.

### On the CPU

Production CPU runs the dense weight: `wload` (`seam/runner/weight_order.rs`)
dequantizes each `Exl3` weight once at load into F16 in the graph's layout
(`seam/exl3.rs`). A linear ExLlamaV3 zero-padded to a multiple of 128 is sliced
back to the config's width; any other mismatch is refused
(`wshape::expected_weight_shape`). Reference mode (`kernels.cpu.reference`)
takes the unrounded f32 weight, so the reference carries none of the F16
rounding. Those f32 weights take twice the host memory of the F16 ones, and the
fit does not price the CPU. `Capabilities::exl3` names how a backend takes the
weight; Metal takes it dense in F16, unpadded widths only (no EXL3 model has run
there yet).

The known limit is memory: the dense weight is `16 / K` times the packed bytes.
The model above peaked at 2,153,216 KiB of RSS against 471,608 KiB for unsloth's
Q4_K_M GGUF of the same model (one run each, i7-1355U, Linux, release,
`infr run <model> "The capital of France is" --dev cpu --ctx 512 --max-new 4 --temp 0 --no-think`).
Removing it takes a CPU trellis dot
([`exl3-cpu-dense-copy`](../backlog/exl3-cpu-dense-copy.md)).

**Checks.** In CI, `tests/hf_safetensors.rs` runs a synthetic one-layer EXL3
directory and compares its logits bit for bit with the same weights stored as
F16, padded widths included. With the dump in `INFR_EXL3_DUMP` and the model in
`INFR_EXL3_DUMP_MODEL`, `exl3_last_row_matches_exllamav3`
(`tests/cpu_act_quant.rs`) asserts the top-1 token and holds KL, top-k cosine,
logit deviation and top-1 rank to the `Float` row of
`ERNIE-4.5-0.3B-PT-F16.gguf`. **Those limits are borrowed, not derived for this
model:** passing is a class check. Measured 2026-12-08: KL 1.222e-5 (limit
1.2e-4), cosine 0.999997, `logit_dev` 0.0008 (limit 1.4e-3), rank 0. With the
transpose removed every one is red (KL 15.86). One prompt of one 3 bpw model is
all that is checked.

### On Vulkan

The shaders are written from ExLlamaV3's own MIT sources, not from any fork. The
native path (`exl3.native`, default on; off falls back to the dense F16 weights
the CPU uses) keeps the packed trellis in VRAM, because the dense weights are
about 1.4 GiB of the model above and do not fit a 2 GiB card with a context.

- **Graph.** Per projection (`seam::exl3::Rotations::linear`): `Hadamard`
  (forward, `suh`), `Linear` on the trellis in the rotated basis, `Hadamard`
  (inverse, `svh / 128`). Gate and up, and q, k and v, stay separate linears,
  since each has its own signs. `check_rotated`, in the adapter's `compile`,
  refuses a graph that reads a trellis outside its rotations, and a weight that
  is not a dense transformer projection is refused at load.
- **Execution** (`adapter/exl3_linear.rs`). One row takes `exl3_mmv`, a trellis
  GEMV (folding the rotations in when `exl3_mmv.fuse_had` is enabled). Two to
  `EXL3_MROW_MAX` rows take the multi-row trellis GEMV (`exl3_mmv_mrow`). Larger
  batches `exl3_dequant` into a scratch of exact fp16 `W_hat` (provisioned by
  `compile`, freed with the backend) and then take the route of an f16 `Linear`:
  the multi-row f16 GEMV up to `GEMV_MROW_M16_ROWS` rows, the f16 GEMM beyond.
  The trellis is read by device address, so `maxStorageBufferRange` does not
  limit it.
- **The prefill GEMM is the fma one.** A cooperative-matrix GEMM rounds the
  activations to f16, which fails the row at prefill position 0 on the RX 7900
  XTX (the first token's massive activation, spread by the `suh` rotation: KL
  1.9458e-4 against 3.9369e-7 with fma). `exl3.prefill_coopmat` is off by
  default.
- **The head stays dense F16.** Padded widths are refused on the GPU backends
  (the CPU runs them).
- **Precision.** `exl3_mmv` declares f32 activations, a widened f16 weight and
  f32 accumulation and claims no bit match with the host's order; `exl3_dequant`
  is neutral, its f16 being the format's definition, bit-exact with the host.
  The kernels are held to the host by the `#[ignore]`d tests in
  `recorder/exl3_tests.rs`.
- **Tolerance.** The harness takes a model directory (`forced::DIR_MODELS`,
  found through `INFR_EXL3_DUMP_MODEL` and held to the sha256 above), and the
  reference cache's key covers every file beside the weights that the loader
  reads. The model has one `Float` row, set by the dense route's worst values on
  an Intel Xe1; it holds the native path there and on the MX550.

Why some of these limits stand (2026-12-08):

- **The dense head.** A trellis head would need a `W_hat` scratch as large as
  the dense head at every dispatch of more than `EXL3_MROW_MAX` rows. Chunking
  by output columns takes a tile-range parameter for `exl3_dequant` and a
  matching `exl3_mmv` window, which were not built (a trellis tile index is
  `kt * tn + nt`, so a column chunk is strided across tiles), and no GEMM writes
  a dst column slice.
- **The scratch is provisioned at `compile`, not at load.** The runner compiles
  each prefill chunk's graph (`dispatch` in `seam/runner/prefill.rs`), so an
  allocation failure is an error before any recording, but after the model has
  loaded. The fit prices the scratch, so it is not expected to fail; allocating
  at load needs a backend hook the runner calls after placement, which does not
  exist. The scratch never shrinks while the model lives.
- **Padded widths** would need, on the native path, a zero pad of the
  activations before the left rotation and a slice after the right one; the
  dense path could slice them. No real padded EXL3 model has been run on any
  backend.
- **Other architectures** (MoE, MLA, DeltaNet and the like) run on the dense
  fallback or the CPU. Multi-device wrappers refuse EXL3
  (`Exl3Weights::Refused`) because sharding a trellis or a rotated activation
  across ranks is untested.

What is left is in [`exl3-vulkan-left`](../backlog/exl3-vulkan-left.md) and
slice S7d-4 of [model-formats](../plan/model-formats.md).

### Decode dispatch cost

Every projection is `Hadamard`, `Linear` (`exl3_mmv`, plus a `splitk_reduce`
while `exl3_mmv.split_k` is above 1), `Hadamard`: up to four dispatches where
the dense path has one GEMV, so a layer's seven projections are up to 28
dispatches against 5 to 7. On the Xe1 (Mesa ANV, 2026-12-08), Qwen3-0.6B EXL3
3.0 bpw, `infr bench -p 0 -n 128 -r 3`, alternated under `gatr perf` (load 1.06
at the start), native against dense `t/s`: 17.19 and 17.05 against 16.32 and
16.53 (d0), 12.68 and 12.67 against 12.11 and 12.12 (d4096). So the native path
decodes 3 to 5 percent faster on this bandwidth-bound device despite the extra
dispatches. Prefill is slower, since the dequantization runs before the GEMM
([`kernel-tuning/exl3.md`](../kernel-tuning/exl3.md), `exl3.native`). On the
MX550, which runs the native path alone: pp512 780.24 and 775.17, tg128 49.29
and 49.29, tg128 at d1024 46.04 and at d2048 43.42 (`-u 128`). These figures
predate the rotations being folded into the GEMV; with `exl3_mmv.fuse_had` on,
each projection is two dispatches (an estimate from the graph, not a
measurement).

### Fit

The Qwen3-0.6B EXL3 model prices at the trellis 165,150,720 bytes, the f32 sign
vectors 2,523,136, the largest `W_hat` scratch 6,291,456, the dense head
311,164,928 and the F16 embedding table; the MX550 holds 0.92 GiB of it at a
context of 1024 (`INFR_PROF_VRAM=1`). Against the dense route, derived and not
measured: 1,503,133,696 bytes dense and 796,295,168 native, about 1.9 times
smaller, the projections alone about 5 times. The head's packed trellis would be
117 MB, about 194 MB less than the dense head.

### Gaps in the evidence

- **The dense fallback is not gated.** The gate runs the native path only. The
  dense route needs about twice the native path's KL bound (2.6057e-5 against
  1.2979e-5, its f16 rounding of `W` after the rotations), so the model's row is
  about twice as loose as the native path needs.
- **Weight-side precision mark.** The GEMM reading the scratch declares
  `Weight::F16 { exact: true }`. If
  [tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s emulation needs
  the dequant's f16 store held to its reader, that needs a `WeightF16`-style
  `Rounds` variant in `infr-core`; decide then.
