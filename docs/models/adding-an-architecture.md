# Adding a model architecture (the recipe)

This is the procedure every family since Qwen2 has followed. There is **no
plugin system**: an architecture is a set of fields on one `Config`, branched on
inside one weight-load loop and one graph builder. Work the steps in order — the
early ones are cheap and decide how much of the later ones you need.

**The rule that makes the rest cheap: make the CPU reference backend correct
first, and only then look at a GPU.** A wrong graph and a wrong shader look
identical from the top, and only one of them is cheap to debug.

## 0. Get the file and read what is actually in it

```bash
infr pull <org/repo>:Q4_K_M
cargo run -p infr-gguf --example dump -- ~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/*/<file>.gguf
```

That prints every metadata KV and the tensor directory (name, dtype, shape). Two
things come out of it: the exact `general.architecture` string, and the
tensor-name set.

## 1. Diff against a family infr already runs

Dump a GGUF of the closest supported family and diff the two tensor-name lists
and metadata keys. Then read the reference builder in llama.cpp
(`ref/llama.cpp`): `src/llama-arch.cpp` for the arch's tensor table and metadata
keys, `src/models/<arch>.cpp` for its forward pass. **That file is the
specification** — every claim you make about the maths should come out of it,
and anything you did not read there should say so.

Classify the delta before writing code:

- **only metadata differs** → step 3 alone (a config branch).
- **tensor names/shapes differ, same maths** → steps 3–4.
- **the forward pass has a step no existing `Op` performs** → steps 3–5, and
  budget for the op landing on all three backends.

## 2. Decide whether it is worth it, and write that down

If the family has no model small enough to develop against on the local card,
say so in the plan and stage the work so the pieces are independently testable
before the untestable stage starts. [`deepseek.md`](deepseek.md) is the worked
example of this shape.

## 3. Declare the arch and parse it

- `crates/infr-llama/src/arch.rs` — add the `pub const`, with a doc comment
  saying what the family does differently (that is where the next reader looks).
  Add it to `TRANSFORMER` when it goes through the shared transformer path, and
  to `ALL`. Neither list gates loading — `TRANSFORMER` is read once to render
  the rejection message and `ALL` only by `arch.rs`'s test of the stated FFN
  activations — so keep them honest, but do not expect either to make the arch
  work. `ffn_activation` does gate it: the arch needs an arm there, or its file
  is refused at load.
- `crates/infr-llama/src/config/parse.rs` — `arch_qk_norm` is the load gate: an
  unrecognised arch bails out of its `match`, so add the arm there first, then
  the per-arch flags in `ArchCtx::new` (the existing `llama4` / `gemma4` /
  `qwen35_moe` flags are the pattern to copy). Metadata keys are namespaced by
  the arch string itself (`{arch}.block_count`), which `ArchCtx::mk` and the
  local `mk` closures already handle.

**Recorded 2026-11-26 (`ea6d43f4`), behaviour, not a bug: what llama.cpp does
with a KV head count that does not divide the head count.** llama.cpp does not
refuse a KV head count that does not divide the head count at load either
(`llama_hparams::n_gqa` truncates `n_head / n_head_kv`); its graph build aborts
instead, on the `ggml_can_mul_mat` broadcast assert that both `ggml_mul_mat` and
`ggml_flash_attn_ext` make (`ggml/src/ggml.c`).

Never invent an arch string, and never rename metadata keys to be tidier: both
must match what the converter wrote into the file.

## 4. Load the weights

`crates/infr-llama/src/seam/weights.rs` holds the per-layer handle structs
(`LayerW`, `FfnW`, …); the `upload_*` functions in
`crates/infr-llama/src/seam/runner/weight_order.rs` and its modules are what
actually upload each block, each beside its `declare_*`. A new tensor means a
handle field plus a site in both, gated on the config flag from step 3 — not an
unconditional load, which breaks every other family.

## 5. Build the graph (and, if needed, a new op)

The layer graph is assembled in `crates/infr-llama/src/seam/runner/build.rs`,
with each mixer's ops in a module of its own under `seam/runner/`. Prefer
composing existing `Op`s. If the family genuinely needs a new one:

1. add the variant to `Op` in `crates/infr-core/src/graph/op.rs`, and make sure
   its `io()` names **every** buffer the body reads — the CPU backend panics on
   a read the `io()` did not declare, which is the check that catches this.
2. implement it in `infr-cpu` first;
3. add a parity case to `crates/infr-llama/tests/seam_op_parity/`;
4. implement it in `infr-vulkan` and `infr-metal`, each verified against the CPU
   result through that same parity test.

A backend left unimplemented must fail loudly, not silently skip: "not supported
here" arriving as "passed" is the failure mode this seam is most prone to.

## 6. Tokenizer and chat

Most families need nothing here — the tokenizer and the jinja chat template come
out of the GGUF. When they do:

- `crates/infr-llama/src/tokenizer.rs` — the `tokenizer.ggml.model` branch picks
  SPM vs BPE, and a `tokenizer.ggml.pre` value maps to a pre-tokenizer regex.
  Beware that these GGUF namespaces reuse arch-like literals with different
  meanings (`tokenizer.ggml.model == "llama"` means SentencePiece).
- chat-end markers are appended by `add_chat_eos`
  (`crates/infr-llama/src/eog.rs`) — it appends a fixed list, so a family whose
  end-of-turn marker is not in it and not the GGUF's declared `eos_token_id`
  will ramble.
- recommended sampling defaults go in the `arch_sampling` family table in
  `crates/infr-cli/src/sampling_defaults.rs` (optional — it falls back to a
  generic triple).

## 7. Verify against the oracle

In this order:

1. **Logits vs llama.cpp** on a fixed prompt — build the reference
   (`ref/llama.cpp`) and compare top-k on the CPU backend. Disagreement here is
   an arch bug; every later check is noise until it passes.
2. **CPU golden** — add a case to `crates/infr-llama/tests/cpu_backend/`. The
   goldens render a plain prompt through the model's own template, generate
   greedily, and lock an FNV-1a of the output. The CPU goldens are **not**
   `#[ignore]`d — each self-skips when its GGUF is not in the HF cache — so they
   run wherever the model exists. Capture with `INFR_BLESS=1`, then **read the
   generated text**: a blessed hash of garbage is a green light wired to
   nothing.

   ```bash
   INFR_TEMP=0 cargo test --release -p infr-llama --test cpu_backend -- --nocapture
   ```

3. **GPU seam** — the `gpu_seam_matches_cpu_*` tests in the same file compare
   the production Vulkan path against the CPU reference on the same model. These
   ones _are_ `#[ignore]`d behind a Vulkan device, so they need
   `--include-ignored` on a GPU box. Use the strict token-identical form
   (`seam_vulkan_matches_cpu`) for a dense model. For MoE, the loose form (top-5
   overlap + a cosine floor, as in `gpu_seam_matches_cpu_ernie4_5_moe`) is not
   enough on its own: near-tie routing legitimately flips between f32 CPU and
   f16 GPU, so a router that ignores its bias can still pass (on ERNIE 4.5
   21B-A3B it scored 0.9976 whole-vocab cosine against 0.9986 fixed). Add a
   token-identical test on a prompt with measured top-1 leads against the f32
   CPU reference (`generate_cpu_reference`, following
   `gpu_seam_matches_cpu_ernie4_5_moe_tokens` in
   `crates/infr-llama/tests/cpu_backend/ernie.rs`), where a wrong router
   diverges immediately. When adding a model to the tolerance gate
   ([`gpu-tolerance.md`](../testing/gpu-tolerance.md)), MoE runs are
   teacher-forced along the reference's expert selections (`Op::MoeFfn`'s
   `expert_ids`) so logit metrics isolate arithmetic, while `Op::MoeRoute` reads
   back what the backend's own router selected and
   `tolerance::metrics::RouteScore` holds it against the table entry's
   `route_near_tie` margin at every `(position, layer)` pair — catching a wrong
   router even when forced logits match.
4. **End to end** — `infr run <ref> "…"` produces coherent text, and
   `infr compare` puts a tok/s row next to llama.cpp.

## Performance checklist (minimum viable perf target)

A new architecture lands at production quality, not just correct: these are the
regressions earlier families shipped once and later paid to fix, so check every
one before the slice closes.

- **Host work stays `O(N)` and allocation-free per forward.** Use the zero-alloc
  `Op::visit_io` visitor rather than `op.io()` vectors, scope per-layer passes
  to that layer's own op span rather than the whole graph, and keep no `O(N^2)`
  liveness, placement, binding or fusion pass.
- **Emit fused ops from day 1**, not as a follow-up: `RmsNormAdd` for residual
  plus norm, `Silu`/`Gelu` + `Mul` as the gated activation, `QkNorm`/`Rope` +
  `WriteKv` in one chain, `-DUSE_RES` for `Linear` + residual add, strided QKV
  written without a `CopyStrided`, and fused `-DQ8` activation quantize
  producers for the Q8 path.
- **Check dispatch counts on Vulkan before landing.** Run with `INFR_PROF_OPS=1`
  and confirm each fused producer fires (and that no standalone `quant_q8`
  dispatch count grew); a fusion wired up but never selected shows up here and
  nowhere else.
- **Minimum viable perf target.** Before closing the architecture slice, run an
  ABBA `infr compare` spot-check (shallow `pp512`/`tg128` plus a depth cell)
  against `llama.cpp` on a local quant where one fits. Any shape lagging more
  than 10% is logged in `docs/backlog/` (or the owning topic doc) before the
  slice closes, with device, driver, command and both tools' `t/s`.

## 8. Land it

`cargo clippy --all-targets -- -D warnings`, `cargo fmt --all`, `cargo test` on
the workspace. Then the paperwork that keeps the docs from drifting: a
`CHANGELOG.md` entry under `## [Unreleased]`, a row in the root `README.md`
supported-models table, and — if the family got its own design doc — a line in
[`docs/README.md`](../README.md).

## Families considered and declined

Considered and declined, with the reason, so they are not re-proposed:

- **`gemma2`, `phi3` (Phi-3 / Phi-4-mini), `glm4`:** older lines, and none is
  cheap. Gemma 2 needs a soft-cap inside the attention kernels on three
  backends; Phi-3 and GLM-4 need a fused SwiGLU FFN that nothing else here uses.
  Gemma 3 and 4 are already supported. Scoped on 2026-11-13 and dropped the same
  day under the rule that an older family gets support only when it is genuinely
  little work; the scoping of Gemma 2, Phi-3, and GLM-4 is in `git log` (the
  retired early architecture plans).
- **`exaone4`, `olmo2`:** post-norm blocks with QK-norm, each with its own RoPE
  override; not recent, not requested.
- **`granite`** (Granite 3.x / 4.0): llama-shaped plus four scale factors and a
  deepstack embedding mapping that was not read through. Revisit only if it
  turns out to be config-only once dumped.
- **`glm4moe`** (GLM-4.5 / GLM-4.6 / GLM-4.7 GQA MoE; note that GLM-4.7-Flash
  uses `deepseek2` MLA, not `glm4moe`): superseded as a target by `glm-dsa`
  (GLM-5 / GLM-5.2) and `glm5-next`. Scoped as mostly a standard MoE FFN (infr's
  batched-expert path) with minor quirks (post-norm, partial RoPE); some GLM
  variants ship native MTP heads, which infr parks ([`mtp.md`](mtp.md)).

## Notes on the model phases

Every family was scoped on 2026-11-13 from llama.cpp at commit `5676dfbe0`
(`ref/llama.cpp` now holds a later pin). ERNIE 4.5 was diffed against
`src/models/llama.cpp`; LFM3 and the MLA + indexer families were scoped from the
keys and tensors their files name; Mistral Large 4 from a full read of its
builder. ERNIE 4.5's dense GGUF and its 21B-A3B MoE GGUF, and LFM3 1.7B, have
been dumped and run; step 0 of the recipe comes first for each family and may
change its estimate.

## Candidates with no phase yet

Not declined, not planned.

**Supported since 2026-12-26:** `mistral4` (Mistral Small 4, alias onto
`deepseek2`; synthetic files only, compared on the CPU with llama.cpp's logits
and infr's own `deepseek2` path). It has not been run from a real file, and GPU
runs of one may
[overflow on large expert activations](../backlog/gpu-large-activation-overflow.md).

**Supported since 2026-12-28:** [`gpt-oss`](gpt-oss.md) (gpt-oss-20b / 120b),
experts resident and paged on Vulkan; EP/TP/PP and Metal/real-file `20b`/`120b`
checks are in [`gpt-oss-refused-paths`](../backlog/gpt-oss-refused-paths.md) and
[`hot-models-real-file-checks`](../backlog/hot-models-real-file-checks.md).

**Supported since 2026-12-29:** `mistral3` (Ministral 3, Mistral Small 3.1/3.2,
Devstral Small — `llama` + YaRN + `Op::AttnTemp`), on the CPU compared with
llama.cpp's logits from synthetic files and Ministral 3 3B Instruct, with its
synthetic and real-file Vulkan seam checks passing on an RX 7900 XTX; the
tolerance gate, `infr serve` on a GPU and speed figures are open, and no Mistral
Small or Devstral file has been run.

**Supported since 2026-12-29:** `minimax-m2` (MiniMax M2 — GQA with
full-projection QK-norm, partial NEOX RoPE via load-time Q/K weight and norm
permutation, and routed-only MoE with `exp_probs_b` bias), on the CPU compared
with llama.cpp's logits (`8.94e-7` max abs diff) and an analytical reference
(`2.15e-6`) on synthetic files; GPU and real-file checks are open.

**Supported since 2026-12-29 (CPU + Vulkan synthetic parity):** `kimi-k2` /
Kimi-K2.5 (tokenizer and EOG verified on synthetic tests; real GGUF unchecked;
runs on `deepseek2`), `glm-dsa` (GLM-5 / GLM-5.2 — MLA + DSA lightning indexer +
shared-expert MoE), `minimax-m3` (MiniMax Sparse Attention + per-head QK-norm +
`swigluoai` + leading-dense and routed/shared-expert MoE), `kimi-linear`
(Kimi-Linear-48B-A3B — KDA linear-attention + MLA hybrid), and `mistral-large4`
(Mistral Large 4 — absorbed MLA with `Op::Ssmax` and shared KV/indexer layers);
real-GGUF checks remain in
[`hot-models-real-file-checks.md`](../backlog/hot-models-real-file-checks.md)
and
[`mistral-large4-real-file-check.md`](../backlog/mistral-large4-real-file-check.md).

**Supported since 2026-12-29 (CPU + Vulkan text decoders live; real-file & Metal
CI checks in
[`hot-models-real-file-checks`](../backlog/hot-models-real-file-checks.md)):**
`hunyuan-dense`, `hunyuan-moe`, `hy_v3` (Tencent Hunyuan-Dense / Hunyuan-MoE /
Hunyuan-TurboS), `hy_v4`, `hy_v4_flash` (Tencent Hy4 / Hy4-Flash / Hy4.1-Flash;
NextN/`DFlash2` draft decision in
[`hy-v4-flash-nextn-draft`](../backlog/hy-v4-flash-nextn-draft.md)), and
`hunyuan_vl` (text decoder live; `hunyuanvl` and `hy_v4_flash` vision projectors
under [image-input](../plan/image-input.md)).

**Supported since 2026-12-29 (CPU + Vulkan synthetic parity; real-file & Metal
CI checks in
[`hot-models-real-file-checks`](../backlog/hot-models-real-file-checks.md)):**
`seed_oss` (ByteDance Seed-OSS-36B), `mimo2` (Xiaomi MiMo-V2-Flash), `step35`
(StepFun Step-3.5-Flash), `qwen3next` (Qwen3-Next-80B-A3B), `nemotron_h` and
`nemotron_h_moe` (NVIDIA Nemotron-H / Nemotron-3), `kimi-k3` and `kimi-k31`
(Moonshot Kimi-K3 / K3.1 Pro), `glm5-next` (Z.ai GLM-5.3-Flash / GLM-5.4), and
`deepseek41` (DeepSeek-V4.1 / V4.1-Flash).

**Still without a phase:** none — every family read so far is planned or
declined above.

**The MLA + indexer families** (from the closed MLA + indexer plan, 2026-12-15).
**Why:** the newest large models in the reference share one skeleton, and infr
already has most of it from the DeepSeek line: multi-head latent attention
(`deepseek2`), the lightning indexer (`deepseek32`) and MoE with shared experts.
Listing each file's metadata keys and tensors (llama.cpp `5676dfbe0`) shows:

| Arch (`src/models/`)       | Added      | Lines | On top of MLA + indexer + shared-expert MoE                                                                          |
| -------------------------- | ---------- | ----- | -------------------------------------------------------------------------------------------------------------------- |
| `mistral-large4`           | 2026-10-29 | 508   | per-head attention scale and bias tensors (`attn_ssmax`, `indexer_ssmax`), a per-layer RoPE pattern, a KV source map |
| `glm5-next`                | 2026-09-30 | 1087  | hyper-connections, a pooled-key indexer (`kpool`), a KDA attention variant, SwiGLU clamps                            |
| `kimi-k31` (and `kimi-k3`) | 2026-11-06 | 701   | KDA, residual score tensors, a latent expert length, a custom activation (`situ`), recurrent memory                  |
| `deepseek41`               | 2026-10-25 | 933   | follows `deepseek4`: KV compressor, hyper-connections, n-gram embedding heads (`ple`, `engram`), attention sinks     |
| `qwen4exp`                 | 2026-08-27 | 1505  | recurrent (SSM) layers, hyper-connections, per-layer embeddings, compress ratios                                     |

**Only the key and tensor names were read**, not one forward pass. The right
column is what those names imply and nothing more.

Where each stands: `deepseek4` is
[deepseek-v4-compressed](../plan/deepseek-v4-compressed.md); `mistral-large4`
was read in full on 2026-11-13 and is now live on CPU and Vulkan (the guess in
the table held for the tensors it named and missed the removals: no query LoRA,
no router bias, no YaRN boost on the score); `glm5-next`, `deepseek41` and
`kimi-k31` are live on CPU + Vulkan (remaining real-file & Metal CI checks in
[`hot-models-real-file-checks`](../backlog/hot-models-real-file-checks.md));
`qwen4exp` is [qwen4exp.md](qwen4exp.md). `deepseek4` already has the
hyper-connection ops that `glm5-next`, `deepseek41` and `qwen4exp` need;
generalising them is in
[`dsv4-hyperconnect-ops`](../backlog/dsv4-hyperconnect-ops.md).
