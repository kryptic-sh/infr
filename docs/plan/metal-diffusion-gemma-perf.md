# Metal DiffusionGemma performance optimization

Date: 2026-12-31 Tracking issue:
[#224](https://github.com/kryptic-sh/infr/issues/224) (follow-up to
[#215](https://github.com/kryptic-sh/infr/issues/215))

## Context & baseline

In [#215](https://github.com/kryptic-sh/infr/issues/215), Metal `head_dim = 512`
bidirectional and causal split-KV attention landed (`4026cdede`), unblocking
`unsloth/diffusiongemma-26B-A4B-it-GGUF` on Apple Silicon. Real M3 Max (96 GiB)
results on `bfc2e5a`:

- `pp512`: `216.9 t/s`
- `gen128` (`-p 0 -n 128`): `1.7 t/s` end-to-end (`48.0` steps, `165.4 t/s`
  in-step parallel; 1476 MB SC soft-embedding weight built in ~0.89s per rep)
- Interactive chat (`infr run --dev metal`): prefill 20 tok @ `42 tok/s`, decode
  407 tok @ `7.8 tok/s`

Code inspection shows four concrete gaps between Vulkan's DiffusionGemma path
and Metal's current path:

1. **No GPU-resident ping-pong self-conditioning (`ScMode::Uploaded`):**
   `sc_mode` in `crates/infr-llama/src/seam/runner/denoise.rs` routes `"metal"`
   to `ScMode::Uploaded` instead of `ScMode::Ping`, so every denoising step
   downloads `[canvas, vocab]` (`[128, 262144]` f32 = ~134 MB) to host,
   multiplies all elements by `temp_inv` on CPU, and re-uploads 134 MB back to
   GPU (~13 GB of host traffic across 48 steps) — even though Metal's
   `softmax_wide_f32` (`crates/infr-metal/src/exec/norm_rope.rs`) already
   supports `scale_buf`.
2. **CPU host `Op::EbSample`:** `crates/infr-metal/src/exec/sample.rs`
   (`eb_sample`) runs `infr_core::sampling::eb_sample_row` on the host, and
   Metal callers leave `req.u = None`, forcing a full `[canvas, vocab]` logits
   download and CPU reduction on every step instead of reducing on GPU into
   `[canvas]` outputs.
3. **1.48 GB F16 `sc_embT` weight handling and per-rep bench rebuild:**
   `sc_embT` (`[n_embd, vocab]` `DType::F16`, 1476 MB) should hit Metal's native
   F16 linear kernel (`cmm`/`hmm`/`linear_f16`) rather than dequant-caching to
   2.95 GB F32, and `crates/infr-cli/src/cmd/bench/diffusion.rs` currently
   recreates the session (rebuilding `sc_embt`) on every repetition.
4. **Canvas `head_dim = 512` attention is 1 query row per threadgroup:**
   `attention_canvas_hd512_{f32,f16kv}`
   (`crates/infr-metal/shaders/attention.metal`, `NSG = 8`) reads the full K/V
   context independently for every canvas query row. For a DiffusionGemma canvas
   (`M = 16..128` simultaneous query rows), tiling Q across 8–16 rows per
   threadgroup amortizes K/V bandwidth by ~8–16×.

## Slices

Each slice ships independently through coder + reviewer with parity tests.

### S0 — Real-hardware diagnostics on M3 Max ([#224](https://github.com/kryptic-sh/infr/issues/224))

- Ask testers with Apple Silicon (`#224`) to capture:
  1. Per-step stage timing (`sc` vs `build` vs `exec` vs `dl`):
     `INFR_PROF_STAGES=1 infr bench --dev metal unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`
  2. Per-op Metal GPU kernel timing:
     `INFR_PROF_OPS=1 INFR_PROF_METAL_DEVICE_TIME=counters infr bench --dev metal unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`
     (fallback: `INFR_PROF_METAL_DEVICE_TIME=flush`).
- **Does not block S1–S3**, which eliminate known host-round-trip and rebuild
  gaps directly visible in the code; S0 prioritizes S4's shader work.

### S1 — Metal GPU `Op::EbSample` kernel (`dg_eb_sample`) — **implemented**

- **Code:**
  - Add a 256-thread-per-row MSL compute kernel `dg_eb_sample` (mirroring
    `crates/infr-vulkan/shaders/dg_eb_sample.comp`):
    1. Pass 1: strided argmax over `z = logits[row, i] * temp_inv` with
       lowest-index tie-breaking.
    2. Pass 2: simdgroup-reduced `Z = sum(exp(z - m))` and
       `S = sum(exp(z - m) * (z - m))`, writing `entropy[row] = log(Z) - S / Z`.
    3. Pass 3: 256 contiguous vocab chunks in thread order for deterministic
       forward CDF inversion against `u[row] * Z`, writing `sampled_id[row]`.
  - Wire `crates/infr-metal/src/exec/sample.rs` (`eb_sample`) to dispatch
    `dg_eb_sample` on GPU (keeping host fallback only when the 256-thread
    threadgroup cap does not fit).
- **Verified by:** `eb_sample_matches_cpu` in
  `crates/infr-metal/tests/parity/resident_decode.rs`, `eb_sample_parity` in
  `crates/infr-llama/tests/seam_op_parity/eb_sample.rs`, and Linux
  `aarch64-apple-darwin` cross-clippy + Metal static MSL lints.

### S2 — GPU-resident ping-pong self-conditioning on Metal (`ScMode::Ping`) — **implemented**

- **Code:**
  - Switch `"metal"` in `sc_mode`
    (`crates/infr-llama/src/seam/runner/denoise.rs`) from `ScMode::Uploaded` to
    `ScMode::Ping` so `[canvas, vocab]` logits stay GPU-resident in `sc_ping`
    across steps and `Op::Softmax` reads `temp_inv` from `scale_buf`.
  - Enable GPU `EbPlan` (`req.u = Some(...)`) for Metal sessions in
    `crates/infr-llama/src/seam/model/diffusion_gemma.rs` /
    `crates/infr-llama/src/diffusion.rs` so only `[canvas]` argmax/entropy/id
    scalars are read back each step.
- **Verified by:** unit/synthetic parity tests confirming `ScMode::Ping` +
  `EbPlan` match CPU reference logits/tokens on Metal, and real-hardware
  `INFR_PROF_STAGES=1` showing `sc` and `dl` drop to ~0 ms.

### S3 — Native F16 `sc_embT` linear check & persistent bench session reuse _(implemented)_

- **Code:**
  - Audit `crates/infr-metal/src/exec/linear.rs` for
    `[M, 262144] × [262144, n_embd]` `DType::F16` weights (`sc_embT`) to verify
    it takes native F16 `cmm`/`hmm`/ `linear_f16` (no 2.95 GB F32 dequant cache
    copy) and add a kernel-name assertion test.
  - Reuse a single `DiffusionGemmaSession` (resetting KV between reps) in
    `crates/infr-cli/src/cmd/bench/diffusion.rs` so `sc_embt` (1.48 GB) is built
    once per `infr bench` invocation rather than once per rep.
- **Verified by:** `infr-metal` `linear` kernel-name unit test and `infr-cli`
  bench tests.

### S4 — Tiled `head_dim = 512` Metal canvas attention & canvas-M MoE/Linear tuning

- **Code (guided by S0 `INFR_PROF_OPS` profile):**
  - If `attention_canvas_hd512_f16kv` is a top GPU `exec` consumer, add a tiled
    Q×K `hd512` canvas attention kernel amortizing K/V loads across 8–16 canvas
    query rows per threadgroup.
  - Address any secondary `M = 16..128` MoE grouped GEMM (`moe_grouped.rs`) or
    linear tile bottlenecks surfaced by S0's per-op profile.
- **Verified by:** `crates/infr-metal/tests/parity/attention.rs` parity tests
  (within emulated tolerance) and before/after M3 Max `infr bench` numbers on
  `#224`.
