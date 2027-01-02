# DiffusionGemma (`diffusion-gemma`) — design for the unified seam

## Status

Shipped on CPU and Vulkan, on the same unified transformer runner every other
arch uses (`SeamModel` + the per-backend `ChatModel` impls): `infr run`
(entropy-bound block-diffusion decode, multi-turn REPL), `infr serve` (streaming
and non-streaming, `reasoning_content` split on the
`<|channel>thought…<channel|>` markers), `infr bench` (DG-aware: pp tok/s,
generated tok/s, EB steps, in-step-parallel rate) and `infr compare` against the
reference fork's `llama-diffusion-cli` (see "Comparing against the fork
oracle"). The canvas-denoise graph is compiled once per shape and reused
(`DenoiseCache` in `seam/sc.rs`, keeping both in-graph SC shapes),
self-conditioning runs in-graph (`gpu_sc`), and `dg-step` beats the fork — the
last recorded figure (1.15×, 1228 vs 1059–1074 tok/s) is in
`perf/devices/rx7900xtx-radv.md` at `881e8c5b^`; the current device page no
longer carries one.

Metal (Phase D) is built and has run the real 26B `Q4_K_M` file on an M3 Max (96
GiB) since 2026-12-30, in the runs posted by @roehnan on
[#224](https://github.com/kryptic-sh/infr/issues/224): `infr bench --dev metal`
at `63cba91` gave `pp1` 53.5 t/s, `gen128` 5.5 t/s, 48 steps, in-step parallel
528.3 t/s and a device total of 26.4 s over 60,803 dispatches. A Mac that only
just holds the model is untested:
[`metal-dg-small-mac-untested`](../backlog/metal-dg-small-mac-untested.md).

Block text-diffusion MoE on a **Gemma-4 backbone**. Reference implementation:
llama.cpp PR #24423 (the author's checkout of the fork,
`src/models/diffusion-gemma.cpp` + `gemma4-common.h`); oracle binary
`build/bin/llama-diffusion-cli` (CPU build). Model:
`unsloth/diffusiongemma-26B-A4B-it-GGUF` (Q4_K_M ≈ 16 GB, fits the 7900 XTX).

This REPLACED the pre-seam scaffolding (`infr-model`/`infr-decode`/the
`infr-engine::Engine` stub, all dead code) — DiffusionGemma is built on the
unified transformer runner like every other arch; the scaffolding was deleted in
the unified runner's phase 4.

## Confirmed metadata (real GGUF dump, 2026-07-05)

- `general.architecture = diffusion-gemma`, 30 layers, n_embd=2816,
  vocab=262144, tied lm_head, `final_logit_softcapping=30`, rms_eps=1e-6,
  **attention scale = 1.0** (NO 1/√d — same as gemma4).
- SWA pattern 5:1 (`sliding_window_pattern` bool array; full-attn at layers
  5,11,17,23,29), window 1024.
- **Heterogeneous attn dims**: SWA layers hd=256, 16q/8kv, rope base 1e4, no
  freq_factors; FULL layers hd=512, 16q/2kv, rope base 1e6, `rope_freqs[256]`
  proportional-rope freq_factors. `attention.causal = False` in metadata (the
  forward builds its own region mask).
- **Global layers have NO `attn_v`** (missing at exactly 5,11,17,23,29): V = the
  raw k_proj output (pre-k-norm), reshaped, then the weightless V rms-norm.
- FFN per layer = **dense MLP ∥ 128-expert MoE, summed** (see wiring below):
  dense gate/up/down at n_ff=2112 (GELU-par), experts fused
  `ffn_gate_up_exps[2816,1408,128]` + `ffn_down_exps[704,2816,128]` with a
  per-expert scale `ffn_down_exps.scale[128]`, router `ffn_gate_inp[2816,128]` +
  elementwise input scale `ffn_gate_inp.scale[2816]`, 8 experts used, softmax
  gating.
- Per-layer scalars are `[1]` TENSORS: `blk.N.enc_layer_output_scale.weight`
  (encoder/prompt) and `blk.N.layer_output_scale.weight` (decoder/canvas).
- Top-level self-conditioning MLP: `self_cond_pre_norm[2816]`,
  `self_cond_gate/up [2816,2112]`, `self_cond_down [2112,2816]`.
- `diffusion.canvas_length = 256`, `tokenizer.ggml.mask_token_id = 4`.

## The architecture, per the PR source (verified)

- **Backbone identical to gemma4** (shared `gemma4-common.h`): SWA pattern,
  heterogeneous per-layer dims, sandwich norms, GeGLU/GELU, per-layer output
  scalars — machinery infr's gemma4 support already has, EXCEPT the dual FFN and
  the V=K reuse (new).
- **[prompt | canvas] regions**, split at `P = n_tokens − canvas_length`:
  1. input embeddings — prompt: `embed·√n_embd` (standard gemma); canvas:
     `rmsnorm_noscale(embed·√n_embd)` (weightless RMSNorm — infr has it as
     QkNorm-with-ones, the gemma4 V-norm trick);
  2. per-layer output scalar — prompt rows use the ENCODER scalar, canvas rows
     the DECODER scalar (two per-layer arrays in the GGUF);
  3. attention mask — prompt queries: causal over prompt only (SWA-clipped),
     NEVER see canvas; canvas queries: bidirectional over everything — global
     layers see all prompt + canvas, sliding layers the last `n_swa−1` prompt
     positions + all canvas.
- **Two-pass equivalence** (the key implementation fact, stated by the PR): a
  causal encoder prefill of the prompt + a bidirectional decoder denoise of the
  canvas (zero self-conditioning) reproduces the single no-cache forward. infr
  implements the two-pass form natively:
  - **Pass 1 (per block)**: standard causal prompt prefill through the existing
    gemma4 path, encoder scalars — KV cache rows `0..P` written once.
  - **Pass 2 (per denoise step)**: forward ONLY the C canvas rows with decoder
    scalars; `WriteKv` overwrites cache rows `P..P+C` each step;
    `Attention { rows: C, kv_len: P+C, mask: Canvas{..} }` — the one new seam
    piece. On Vulkan the canvas mask takes the bidirectional non-coopmat flash
    kernel (`attn_nc_fa_bidir`); the hd=512 global layers take its 32-row tiled
    build behind `radv-rdna3-canvas-attn-tile` (`attn_nc_fa.canvas_tile`), in
    [`kernel-tuning/attention.md`](../kernel-tuning/attention.md).
  - **Self-conditioning is ON by default for canvas models**
    (`diffusion-cli.cpp:273 diff_params.self_conditioning = true`; the cli
    enables it before context creation). Step 0 gates it to zero (`sc_use=0`,
    reproducing the zero-SC exactness forward); every later step feeds the
    PREVIOUS step's raw canvas logits:
    `soft = softmax(logits·temp_inv) @ embdᵀ · √n_embd`, then `sc_pre_norm` →
    GELU-gated MLP (gate/up/down, n_ff=2112, `gelu(gate)·up`) →
    `canvas += sc_sig` → the weightless rms-norm. Oracle parity REQUIRES this
    block (Phase 2/3). llama.cpp pre-dequantizes/transposes `tok_embd` to f16
    `[n_vocab, n_embd]` once for the soft-embed matmul.
- **Block diffusion decode**: canvas of `diffusion.canvas_length` (256) mask
  tokens (`tokenizer.ggml.mask_token_id`); N denoise steps unmask progressively
  (entropy-bound sampler from the PR's `common/sampling`); a finished block
  commits (its rows become prompt: already in the KV cache — the next block's P
  grows by C) and the loop advances. `-n` derives the block count:
  `blocks = ceil(n_predict / canvas_length)`.

A canvas step is a phase of its own, `Phase::Denoise`, in the precision report
and in the emulated reference's table: filed under the prefill or the per-token
decode, its batched kernels would read as a phase that mixes data types.

Vulkan and Metal build the canvas norm and the self-conditioning into the step's
graph (`emit_canvas_embed`), and the CPU computes both on the host. An emulated
reference has to run the graph the GPU ran, so it builds them into its graph too
(`GraphShape::canvas_in_graph`, `CpuBackend::with_canvas_in_graph`), reading the
previous step's logits from the ping pair as Vulkan does. It emulates what the
report files of the step, the projections and the attention; the softmax, the
norms and the activation functions run in f32.

On Vulkan the dense in-graph self-conditioning softmax is fused into its
`sc_embT` GEMM as one `Op::SoftmaxLinear` (`Backend::sc_softmax_linear`,
`native_gemm_fma_wide_f16_t64_sc`, `-DSC_SOFT`): `denoise_block` runs the
sampler's `Op::EbSample` at the temperature the next step conditions on (step
k's self-conditioning divisor is step k-1's sampler divisor), so the plan reads
that step's row `max` and `Z` from `EbBufs` and applies `exp(x·t − m) / z` to
the GEMM's activation as it is loaded — no `[rows, vocab]` probability matrix
and no `softmax_dyn` pass. The runner asks
`Backend::sc_softmax_linear(rows, vocab, ne)` and falls back to `Op::Softmax` +
`Op::Linear` where the answer is no (another route for the shape, a coopmat
device, Metal, or a plan without the reducer's statistics). The row statistics
belong to the step whose logits the ping pair holds, so a step that writes none
clears them and the next fused step is refused with a message naming the
statistics: a previous step that did not reduce (no `u`), one that reduced at
another sampler temperature, supplied logits, and seed logits (a full-length
`Kept` slice after a reset or a failed step — the fused path has no host-side
fallback for that, so such a block restarts from a self-conditioning-off step).
The measurements are in
[`plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md)'s
S4 entry. The LM-head `softcap` (`cap · tanh(x / cap)`) folds into the warp
GEMM's `-DSOFTCAP` epilogue (`crates/infr-core/src/fusion.rs`'s `softcap`
pattern, `kernels.vulkan.fuse_softcap` / `INFR_FUSE_SOFTCAP`) on the plain BM=64
n128 A_GLOBAL warp tile only; wide, `_direct`, split-K, BM=16/32, float weights
and the opt-in ternary formats keep the split op
([`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md), "Dense projections at
`m = 256`"). Metal keeps the split op for now
([diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md) S4).

### Session start on the device

`sc::device_session_start` runs the DiffusionGemma session start on the card
where the backend can: the in-graph SC path, dense (not sparse) SC, the table
resident on the device (`gpu_embed`) and
`Backend::embed_transpose(dtype, n_embd, vocab)` answering yes. Vulkan answers
yes for every `embed_gather` format: `embed_transpose.comp`
(`Recorder::embed_transpose`, `Backend::build_sc_embt`) dequantizes the resident
`token_embd` table and writes the transposed f16 `[n_embd, vocab]` `sc_embT` —
one workgroup per (64-token tile, 32-element sub-block), `float16_t(x)` for the
round-to-nearest-even cast (RADV's `packHalf2x16` truncates) — and the denoise
graph builds with `use_ids`, an `Op::EmbedGather` in its prologue over the same
table with scale √n_embd bound to a per-plan `[cc]` i32 ids buffer.
`canvas_inputs` then gathers nothing and the host f32 table and the 1.48 GB host
f16 build buffer are never allocated (26B `Q4_K_M`: `setup` 1.27/1.23 →
0.35/0.35 s, the build line 1.01 s → 0.131 s wall with the dispatch itself 7.49
ms). Every other path — the CPU's host SC, the sparse SC knob, the multi-GPU
Vulkan wrappers — keeps the host gather and the host transpose, which give the
same values; an emulated CPU reference pins the shape through
`GraphShape::embed_transpose` and runs the transpose through
`dequant::sc_embt_from_bytes`, so it builds the same canvas graph as the card.
Measurements and the kernel details are in
[`plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md)'s
S1 entry and
[`kernel-tuning/device-memory-submit.md`](../kernel-tuning/device-memory-submit.md#diffusiongemma-session-start-on-the-device-embed_transpose).
Metal does the same with `embed_transpose.metal`
([`plan/metal-diffusion-gemma-perf.md`](../plan/metal-diffusion-gemma-perf.md),
S6). On an M3 Max at `e863cd63f`
(`infr bench --dev metal unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`,
2027-01-02, [#224](https://github.com/kryptic-sh/infr/issues/224); one run with
`INFR_PROF_STAGES=1`, one with `INFR_PROF_OPS=1` and device counters) the weight
is built in 0.107 s and 0.113 s, against 1.085 to 1.118 s on the host before.
`setup` is 1.00 s with `INFR_PROF_STAGES=1`, against 2.16 to 2.57 s, and 0.95 s
with `INFR_PROF_OPS=1`, against 1.97 to 2.04 s. The build is one command buffer
over the whole table, and no command buffer timed out.

### The step loop on the device (Vulkan, experimental, off by default)

`diffusion.rs`'s `denoise_block` hands a block's whole entropy-bound loop to the
session where the session has one on its device
(`DiffusionSession::denoise_block_device`): `denoise_block_on_device` runs each
step as the denoise forward with the folded `Op::EbSample` plus
`Backend::canvas_step` (`dg_canvas_step.comp`), and the arithmetic the kernel
reproduces is `infr_core::eb_step`'s reference — the loop the host path runs
(`eb_step::canvas_step`) and the CPU backend's `canvas_step` is. The canvas
therefore never crosses the bus: the kernel writes the next step's token ids
into the slot the next step's `Op::EmbedGather` reads, and the host reads only
the step's `[STATE_WORDS]` state words and its argmax canvas (the block's output
and the renderer hook's view); the accepted mask is read only where a renderer
hook wants it, and nothing of the step's logits is read on this path. Step
`s + 1` is enqueued BEFORE the host reads step `s`'s stop flag; on a stop the
speculative step is discarded, its draws taken back from the snapshotted
generator (`Rng::restore`, so `DeviceBlockResult::rng_state` returns only the
executed steps' draws) and the ping slot and sampler statistics its forward
moved restored. The session gate is `runner::device_step_loop`: the experimental
knob `kernels.exp_device_step_loop` (`INFR_EXP_DEVICE_STEP_LOOP`, off by
default), the device session start above (canvas ids gathered in the graph from
the resident table), dense SC, and `Backend::device_canvas_step(cc)` — Vulkan
with `shaderFloat64` and a canvas within `infr_core::eb_step::MAX_ROWS` (256).
**It is off by default because it measured no gain:** ~0 on the full-schedule
bench (the host work it removes, ~0.1 ms/step, about equals the extra submit)
and a wasted speculative step on every block that stops early, which the real
model's ~7-step blocks do (−9.6% decode on the measured turn). Metal has no f64
and keeps the host loop, like the default Vulkan path; the multi-GPU Vulkan
wrappers do not forward the hook and keep it too. The kernel and the slot layout
are in
[`kernel-tuning/device-memory-submit.md`](../kernel-tuning/device-memory-submit.md#diffusiongemma-canvas-step-kernel-dg_canvas_step);
the measurements are in
[`plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md)'s
S9 entry. Verified by `the_device_step_loop_matches_the_host_loop_step_for_step`
and `the_vulkan_device_step_loop_matches_the_host_loop_step_for_step` (the same
run at one seed, step for step, from both loops),
`the_device_step_loop_returns_the_generator_state_of_the_executed_steps` and
`restoring_a_snapshot_discards_the_speculative_steps_draws` (the generator a
restored snapshot resumes) and by `dg_canvas_step_matches_the_reference`,
`dg_canvas_step_compares_the_whole_previous_argmax` and
`dg_canvas_step_holds_the_host_ordered_comparison_on_nan_and_inf` in
`infr-vulkan` (the kernel against the reference over 1 to 256 rows, ties, a NaN
or infinite row or bound, a negative fp-noise entropy and bounds on the sorted
prefix sums).

The 256-row LM head runs the Q6_K warp tile at `m = 256` and writes its f32
logits straight into the ping-pong slot: `padded_dst_direct` takes the direct
path for an Output whose rows are a whole 64-row pad, so the 268 MB copy out of
the padded temp is gone, and the warp tile's grid walks the M tiles in groups of
four so the canvas's four 64-row tiles share every weight block in L2.
Measurements in [`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md) ("Dense
projections at `m = 256`").

The self-conditioning soft-embed has an experimental sparse path behind
`kernels.exp_sparse_sc` (`INFR_EXP_SPARSE_SC`, off by default): the in-graph
`Op::ExpSparseSoft` keeps each canvas row's top-`EXP_SPARSE_SC_K` (64)
probabilities under the full-row softmax, gathers those embedding rows from a
row-major f16 copy of `token_embd` and sums `p_k · E_k`, replacing the dense
full-vocab softmax and `sc_embT` GEMM; the host CPU path's `diffusion_self_cond`
takes the same sparse branch. It is not what the reference computes: a row's
dropped probability mass times the largest embedding-row L2 norm bounds its
sparse soft-embed error, and the runner logs `dropped_max` and `bound` every
step the knob is on. The knob applies on every backend: Vulkan runs the
`exp_sparse_sc` shader, the CPU runs the reference arithmetic, and Metal runs
the host fallback (which decodes the f16 table to a cached f32 copy, ~2.9 GB for
the 26B model, so the working-set guard trips on a Mac). The measurements and
the bound are in
[`plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md).

**One ulp can flip a rounding in that reference.** The emulated canvas step
follows the card to f32 rounding until a difference of one ulp flips a coarser
rounding, f16 or int8, and as each step conditions on its own logits the gap
then grows. Measured on the card test's synthetic model
(`quantized_canvas_gguf`) against the Raphael's run (RADV), with random noise of
up to 1 ulp on each non-integer f32 result of the emulated run's ops, over 300
seeds: the first of the four steps stayed within 5e-7 of the largest logit, and
at the three after, 48, 65 and 65 runs ended more than 3.5e-4 from the card, by
up to 0.040, 0.21 and 0.54. With `self_cond_pre_norm.weight` stored `Q4_0` as
well, the run without noise already stands 2.1e-3 from the card at the fourth
step. Read op by op with nothing fed, that step's first gap is at the second
layer's attention output (3.5e-4), ahead of any int8 Linear that differs; Q and
KV are f16 there, so an f16 rounding is the likely first flip (inferred). No
known file stores that weight quantized: the published GGUF has it in F32, and
llama.cpp's quantizer skips 1-D and `_norm.weight` tensors.

So the card test of the emulated canvas step
(`an_emulated_canvas_step_writes_what_the_card_wrote_op_by_op`) feeds every op
what the card's read, and only prints the end-to-end distances.

The canvas step also takes the routing tap of the tolerance comparison
(`RouteTap`, on CPU and Vulkan): its positions are the canvas rows from 0, so
one step's selections force the same step of another run, and a selection of
another shape is refused. Vulkan takes a forced selection only with resident
experts: its paged MoE path refuses one. Metal has `Op::MoeRoute` and handles a
forced `expert_ids` selection on `Op::MoeFfn`, but a tapped canvas step has not
been run on Metal yet; that check is recorded in
[`metal-new-model-parity`](../backlog/metal-new-model-parity.md).

## FFN block wiring (exact, from `gemma4_build_ffn_moe`)

The GELU of both FFNs was read from the fork's source. It has not been compared
with a reference output.

On the post-attention residual `attn_out` (already includes the attn residual
add):

```
dense = post_ffw_norm_1( gelu_par_ffn( ffn_norm(attn_out) ) )         # gate/up/down 2112, GELU
router_in  = rmsnorm_noscale(attn_out) · (1/√n_embd) · ffn_gate_inp_s  # UNNORMED residual!
logits     = ffn_gate_inp @ router_in                                  # [128]
moe_in     = pre_ffw_norm_2(attn_out)
moe = post_ffw_norm_2( moe_ffn(moe_in, softmax-top8(logits), GELU,
                               gate_up_exps fused, down_exps·down_exps_s) )
out = post_ffw_norm(dense + moe) + attn_out                            # final sandwich + residual
```

Notes: `build_moe_ffn(..., norm_w=true, ...)` — top-8 softmax weights are
renormalized to sum 1; the per-expert `ffn_down_exps.scale[128]` multiplies each
expert's down output. Both parallel branches read `attn_out`.

## Seam extensions required (small!)

1. **`AttnMask::Canvas { prompt_len }`** (name TBD) on `Op::Attention`: rows are
   all canvas queries; every row's valid range is `[lo, P+C)` where `lo = 0` on
   global layers and `max(0, P−(n_swa−1))` on SWA layers — i.e. NOT per-row
   causal; uniform bidirectional reach per layer. Backends: CPU interpreter
   arm + Vulkan scalar/split paths (per-row `qpos1` becomes `kv_len` for every
   row; `lo` from the mask instead of the causal window). Flash/nonfa can gate
   off initially (canvas C=256 rows at kv P+C — the split path handles it; perf
   pass later).
2. Per-phase per-layer scalars: the graph is built per phase, so the prefill
   graph bakes encoder scalars and the denoise graph decoder scalars — no op
   changes, just Config carrying both arrays.
3. Denoise-step graph variant in the runner: canvas embedding norm + decoder
   scalars + the Canvas mask + logits over ALL C rows (the spec-decode
   `logits_rows`-style multi-row LM head already exists on Metal; Vulkan's
   lm_head GEMV takes rows — confirm).

## Decode loop (engine level, backend-agnostic)

```
tokens = chat_prompt
for block in 0..blocks:
    P = len(tokens); canvas = [mask_id; C]
    prefill(tokens[cached..])            # causal, encoder scalars (suffix diff as usual)
    for step in 0..steps:
        logits = denoise_forward(canvas) # C rows, decoder scalars, Canvas mask
        unmask most-confident positions per the entropy-bound schedule
        if all unmasked: break
    tokens += canvas                     # block commits; KV rows P..P+C already valid?
                                         # (confirm: the PR re-prefills committed blocks
                                         #  causally or reuses the denoise KV — check)
    stop on EOS inside the block
```

Resolved from the oracle source (`diffusion-cli.cpp` run_turn, ~line 413+):

- **Block commit = causal re-processing.** Committed canvas tokens append to
  `prefix`, and the next block's pass treats them as prompt — in infr terms the
  committed block gets a causal suffix prefill (encoder scalars) through the
  normal session machinery before the next canvas denoise. The whole
  `[prefix | canvas]` must fit one ubatch (the oracle errors otherwise).
- **`trim_canvas`** cuts the block at an end token or a repetition loop; a
  partial cut (< canvas_length) ends the turn. Blocks derive from `-n`:
  `ceil(n_predict / canvas_length)`.
- **Sampler: entropy-bound is the DEFAULT for canvas models**
  (`use_eb = canvas_length > 0 && eb_mode != 2`), parameters metadata-driven
  with these fallbacks:
  `diffusion.eb_max_steps=48, eb_t_min=0.4, eb_t_max=0.8, eb_entropy_bound=0.1, eb_stability_threshold=1, eb_confidence_threshold=0.005`
  (CLI-overridable). Phase 3 ports `diffusion_generate_entropy_bound` from the
  PR.

## Live denoise view (`infr run`)

`infr run --diffusion-visual` turns on a live canvas view while it denoises a
block — a small opt-in port of the oracle's `--diffusion-visual` UX (see
`examples/diffusion/diffusion-cli.cpp` in the fork), not a dependency on it. It
is CLI presentation only, so it is a plain clap flag rather than a `Config`
field; the `INFR_DIFFUSION_VISUAL` spelling still works as the flag's env
fallback. Only active on a TTY stdout (piped/redirected output is left alone);
`--diffusion-visual=force` bypasses the TTY check for scripted verification. The
flag and its variable take `1` or `force`; any other value is refused, and an
empty one is off. Per step it decodes the block's current canvas fresh (a
throwaway tokenizer, ≤ `canvas_length` tokens, no GPU work), prints
already-accepted runs as normal text and still-renoising positions (this sampler
has no literal mask token — see `crate::diffusion`'s module doc) as a dim `·`
placeholder, and redraws a fixed-size scratch region in place (cursor-up +
erase) so the terminal never scrolls mid-block. The region is erased right
before the finished reply prints, so the ordinary transcript stays clean; the
hook is a no-op with the flag unset (byte-identical decode loop, zero GPU cost).

```bash
infr run <dg-gguf> --diffusion-visual
```

(The flag takes an optional value, so it must follow the model argument — put it
first and clap consumes the model as its value.)

## Validation ladder

1. Metadata parse matches the GGUF dump (Phase 1).
2. Prompt prefill: CPU==Vulkan, finite logits (Phase 1).
3. Denoise step: CPU==Vulkan; qualitative single-step unmask sanity (Phase 2).
4. End-to-end vs `llama-diffusion-cli` on the same GGUF, greedy/fixed-seed —
   token-identical or documented-equivalent (Phase 3).
5. Perf: each denoise step is a C=256-row prefill-shaped forward — the shape
   infr's batched machinery is strongest at (Phase 4 bench + compare rows;
   `infr compare`/`--sweep` measure this against the fork's
   `llama-diffusion-cli` oracle — see "Comparing against the fork oracle" below
   — since mainline `llama-bench` has no diffusion mode at all).

## Benchmarking

Given none of `-p`, `-n` and `-d`, `infr bench` measures what a user gets: three
fixed chat prompts (`infr_llama::BenchPrompt`), each rendered through the
model's chat template, with a reply of at most 512 tokens that ends where the
model ends it (these runs alone do not take the `sampling.ignore_eos` a bench
otherwise sets). The lines, in order:

1. `coding`, a small coding task: the main figure.
2. `question`, a short question.
3. `document`, the start of `--workload text`'s built-in text followed by a
   question about it: 4,178 tokens in all by the Gemma 4 tokenizer
   (gemma-4-E2B-it).
4. The worst case: the near-empty prompt, `-p 0 -n 128`, on the repeated
   sentence with no template and end tokens ignored. Its entropy never settles,
   so the block runs to the step cap. It is the same work as that explicit run,
   so figures recorded that way compare.

The step count depends on the draw, so `-r N` (default 3) runs each prompt once
per seed 42, 43, 44 and so on, and a line gives the mean steps with their range.
The worst case runs `N` times at seed 42. Neither follows `sampling.seed`. The
model is loaded once, and one session sized for the longest prompt serves every
line. `--workload prompt:NAME` runs one prompt alone. A prompt's text is frozen:
a changed prompt is a new one, as old figures do not compare with it.

A line holds the prefill rate (`pp<prompt tokens>`), the end-to-end decode rate
(`gen<tokens kept, mean>`), the steps over all blocks and the in-step parallel
rate. `--json` prints one array with an object per line: `prompt`, `main`,
`n_prompt`, `n_gen`, `max_gen`, `avg_ts` (end-to-end), `pp_ts`, `parallel_ts`,
`steps`, `steps_min`, `steps_max`, `seeds`, `setup_secs`, `workload` and
`device`.

Every rate is the mean of the runs' rates, not total tokens over total time.
`setup` does not compare between lines: the first line pays for the pipelines,
buffers and device tables the later ones find built.

`n_prompt` (`pp<n>` in the text) is the prompt tokens the prefill rate times,
`max_gen` the reply limit (`-n`, or 512) and `n_gen` the tokens kept, averaged
over the runs. With `-d`, `n_prompt` counts only the timed tokens: the `-d`
tokens before them are prefilled off the clock and no field carries them.

With any of `-p`, `-n` or `-d`, whatever its value, the run is one line of that
shape on the repeated sentence (`[workload sentence]`), following
`sampling.seed` (42 unset). Its `--json` object has the same measurement fields
wherever it decodes, without `prompt` and `main`.

**Figures** of `infr bench` on `diffusiongemma-26B-A4B-it Q4_K_M` (`unsloth`),
RX 7900 XTX, Mesa RADV 26.3.3, 2027-01-02, `-r 3` (seeds 42 to 44), under
`gatr perf`, 1-minute load 10.8 at the start and 2.6 at the end. The build held
the bench of `84f8f10ad` and an MTP prefill change that has not landed. A second
run agreed within 1% on every rate.

| Line       | Prompt tokens | Prefill t/s | Tokens kept | End-to-end t/s | Steps (range) | In-step t/s |
| ---------- | ------------: | ----------: | ----------: | -------------: | ------------: | ----------: |
| coding     |            49 |       1,258 |         512 |          222.5 |  25.0 (23-26) |       2,773 |
| question   |            30 |         849 |         512 |          151.5 |  37.0 (33-41) |       2,781 |
| document   |         4,194 |       4,673 |         512 |          114.2 |  38.3 (32-42) |       2,156 |
| worst case |             1 |         142 |         128 |           30.6 |            48 |       2,936 |

The worst case reads the same as on a build from before the prompts (30.6 t/s on
both, two runs each, alternated).

`infr bench` builds the session's one-time DiffusionGemma state before it starts
the clock: after an untimed prefill at the timed prompt length,
`DiffusionGemmaSession::prepare` builds everything the first denoise step would
otherwise build lazily — the host f32 `token_embd` table (on every path but the
device session start of Vulkan and Metal, which never materializes it: see
"Session start on the device" above), the self-conditioning weights (`sc_embT`
on the in-graph path, the host self-cond MLP on CPU), both denoise plans where
the graph varies with self-conditioning, the ping-pong logits pair on the
in-graph SC backends, the entropy-bound sampler's buffers and the sampler op
folded into the denoise plans where the backend reduces on device — then resets
the session's KV slots (`reset`). The lazy builds inside the denoise step stay
as the fallback for `infr run`/`serve`, so generated output does not depend on
whether the session was prepared.

A reply of more than one canvas runs a second block: a causal prefill of the
committed canvas, then a denoise at the longer length. A chat-prompt line runs
both once, off the clock, so that no seed's run pays for building their
pipelines, and prepares at the prompt's length again before each run, as the
plan cache holds one length. The later blocks' prefill and plan builds are
inside the decode time, as in real use. A run with `-n` above one canvas does
not warm the second block.

The preparation is timed separately and printed as `setup <secs>` beside pp/gen
(`"setup_secs"` in `--json`, and in `infr compare`'s `dg-e2e` JSON and markdown
line). `pp_ts`, `gen_ts` (end-to-end) and `parallel_ts` (in-step parallel) all
exclude it, so `-r 1` does not understate gen tok/s by the one-time session
setup. `-n 0` (pp only) denoises nothing and reports `setup 0.00s`.

## Comparing against the fork oracle

`arch=diffusion-gemma` isn't merged into mainline llama.cpp, so `llama-bench`
can't run it — but the reference fork (the author's checkout of PR #24423)
builds `llama-diffusion-cli`, a real oracle for this arch. `infr compare` /
`infr compare --sweep` shell it out instead of bailing (the bail this doc used
to describe is gone).

**Binary resolution** (`ModelBench::llama_diffusion_cli_path`), in order:

1. `INFR_LLAMA_DIFFUSION_CLI` env var — explicit override.
2. `llama-diffusion-cli` on `PATH`.
3. The fork's own build directories: `build-vulkan/bin/llama-diffusion-cli`
   (GPU,
   `cmake -DGGML_VULKAN=ON -B build-vulkan && cmake --build build-vulkan --target llama-diffusion-cli`)
   or `build/bin/llama-diffusion-cli` (CPU-only) — picked by `-ngl 0` vs
   `-ngl >0`, matching every other arm.

**Caveat hit in practice**: mainline llama.cpp already ships its own generic
`llama-diffusion-cli` (LLaDA/Dream support), so tier 2 can resolve to a REAL
binary on `PATH` that still can't load `arch=diffusion-gemma` — it errors
`unknown model architecture: 'diffusion-gemma'` rather than failing to resolve.
`ModelBench::llama_diffusion` catches that specific failure signature on the
first rep and falls through to the fork build automatically (logging the
fallback), so a stock llama.cpp install on `PATH` doesn't silently break this
arm.

**Metric honesty**: DG is entropy-bound, so infr and the oracle run a DIFFERENT
NUMBER of denoise steps for the same `-n 256` request — end-to-end tok/s is NOT
apples-to-apples (whichever tool trims its canvas earlier looks faster for
free). The compare/sweep rows split accordingly:

- `dg-step` — per-step throughput (`canvas_length * steps / decode_secs`, infr's
  `DgBenchResult::parallel_ts` vs the oracle's own reported "in-step parallel N
  tok/s"). This is the real infr-vs-llama ratio and the only DG metric that
  feeds the sweep's ranked "BIGGEST GAPS" summary.
- `dg-e2e` — informational only: each side's own end-to-end tok/s with its own
  step count folded into the row text (e.g. `14.0t/s@48st` vs `46.8t/s@23st`),
  so the step-count mismatch is visible rather than hidden. infr's side also
  carries its one-time setup time (`setup <secs>`, `setup_secs` in JSON),
  excluded from every throughput figure — see "Benchmarking".

Example (Vulkan, `unsloth/diffusiongemma-26B-A4B-it-GGUF:Q4_K_M`; illustrative):

```
diffusiongemma-26B-A4B-it-Q4_K_M.gguf dg-step    |       674 |      1077 |      0.63x
diffusiongemma-26B-A4B-it-Q4_K_M.gguf dg-e2e     |   14.0t/s@48st (setup <secs>) |   46.8t/s@23st | informational (steps differ)
```

The `setup <secs>` fragment on infr's `dg-e2e` side is the one-time setup time,
excluded from the rate (see "Benchmarking").

## Metal implementation notes (Phase D)

`infr-metal` is `#![cfg(target_os = "macos")]`, so on Linux
`cargo clippy --target aarch64-apple-darwin` lints its Rust and nothing compiles
the `.metal` shaders; that takes a Metal device (CI's macOS job, or a Mac).

- **Canvas attention** (`AttnMask::Canvas`,
  `crates/infr-metal/shaders/attention.metal`): every one of Metal's existing
  attention tiers (the plain kernel, the split-KV `ATTNSPLIT_KERNEL` family, the
  flash/flash2 kernels, the vector-flash `attnvec_*` kernels) computes its
  per-row bound from `pos + row_index` plus an optional sliding-window `lo` —
  none can express "every row shares the SAME `[lo, kv_len)` regardless of its
  own position". Repurposing an existing kernel's dead field with a sentinel
  (the way the Vulkan `attn_partial.comp` canvas branch reuses its `rows`
  push-constant slot) risked a genuine non-canvas dispatch and a canvas dispatch
  both landing on the same nonzero sentinel value in the SAME kernel, so canvas
  gets its own dedicated `ATTNSPLIT_CANVAS_KERNEL` macro (4 instantiations:
  `attention_canvas_f32`/ `attention_canvas_f16kv` at NSG=8/MAXHD=256,
  `attention_canvas32_f32`/ `attention_canvas32_f16kv` at NSG=32/MAXHD=128) that
  never serves a non-canvas caller, so its repurposed `p.pos`/`p.kv_len` fields
  (fixed `hi`/`lo` instead of their ordinary meaning) can't collide with
  anything. `exec/attention.rs`'s `Op::Attention` arm forces every
  `AttnMask::Canvas` op straight to this kernel family (bypassing the
  flash/split/vec routing entirely), gated the same way the ordinary split
  kernels are (threadgroup-cap `fits()` checks, hd<=128 preferring the 32-wide
  variant). Q8_0 KV cache + canvas is explicitly rejected (`Error::Unsupported`)
  — Q8_0's attention family has no split-canvas sibling yet; every other KV
  dtype (native f16, or a block-quant that goes through the existing
  dequant-to-f16-scratch prepass) is covered. Wide f16 `head_dim = 256` launches
  (`policy::prefer_canvas_flash2`) take `attnflash2_canvas_f16kv_hd256` instead:
  the cooperative flash kernel's body with the bidirectional per-row range,
  ALiBi bias and sinks.
- **Self-conditioning** (`gpu_sc`, Phase B): enabled on Metal as well as Vulkan
  and run on the M3 Max (`#224`): `softmax_wide_f32` is a plain grid-stride loop
  over `(rows, dim)` with no shape restriction (handles the `[256, vocab]` shape
  unmodified), and `sc_embT`'s `DType::F16` weight runs Metal's native F16
  cooperative GEMM (`linear_f16_cmm_ks` for the deep-K `[256, vocab]` shape,
  `linear_f16_cmm` otherwise; `kernels.metal.f16_native` and `f16_cmm` are on by
  default). `weight_buf`'s f32 cache is the fallback only when
  `kernels.metal.f16_native` is switched off. The fused self-conditioning
  softmax (`Op::SoftmaxLinear`) is not ported — Metal keeps the split
  `Op::Softmax` + `Op::Linear`
  ([diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md)
  S4).
- **Batched MoE**: on the device since S4a's grouped `cmm_id` MoE
  (`exec/moe_grouped.rs`), which runs DG's fused `gate_up_exps` +
  `ffn_down_exps.scale`
  ([`metal-diffusion-gemma-perf`](../plan/metal-diffusion-gemma-perf.md)).

The kernel-level checks (MSL compile, the `attention_canvas_split*` parity
tests, `kernel_names`) run in the macOS CI job
(`cargo test -p infr-metal -- --include-ignored`). The real-model runs are the
M3 Max benches posted on `#224`; what they leave open (a Mac that only just
holds the model) is in
[`metal-dg-small-mac-untested`](../backlog/metal-dg-small-mac-untested.md).

## Oracle reference outputs (CPU, greedy `-s 42 --temp 0`, captured 2026-07-05)

```
$ llama-diffusion-cli -m <Q4_K_M> -p "What is the capital of France?" -n 64 -s 42 --temp 0
<|channel>thought
The user is asking for the capital of France.
    *   Country: France.
    *   Capital: Paris.
Provide the direct answer clearly.<channel|>The capital of France is Paris.
(10 EB steps, 1 block; 13.2 tok/s CPU, in-step parallel 132 tok/s)

$ llama-diffusion-cli -m <Q4_K_M> -p "Write a haiku about the moon." -n 64 -s 42 --temp 0
<|channel>thought
*   Topic: The moon.
    *   Format: Haiku (5-7-5 syllables).

    *   Night
(19 EB steps, 1 block; trim cut mid-thought at the 64-token budget)
```

Thinking channel markers: `<|channel>thought … <channel|>` (from the GGUF's own
chat template — the jinja renderer handles it like every other model).
