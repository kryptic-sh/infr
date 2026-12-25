# 49 — Vulkan kernel completeness (BitNet, sampling, MoE tails, RDNA4 matrix units)

**Status:** in progress (S1, S2, S3 done; 2026-12-25)

## Goal

Close the remaining Vulkan kernel completeness, accuracy, and hardware-tier gaps
that sit outside the shader-guidelines rollout
([Plan 48](48-shader-guidelines-rollout.md)): BitNet 8-bit activation rounding
across all backends, llama.cpp-compatible sampler ordering, on-device
full-vocabulary and penalized sampling, batched MoE expert GEMM tail handling
and work-splitter coverage, and RDNA4 matrix-unit (`i8cm_kq`, BF16, FP8)
evaluation and FP8 KV support.

Every slice preserves accuracy (bit-identical where promised, or within existing
tolerance rows on every model it touches), lands behind a tuning parameter when
it replaces a working GPU path, and records before/after A/B figures on the
target hardware.

## Gap matrix and dependencies

| Area                  | Open gap                                                                                 | Ordering / gate                                 | Slice |
| --------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------- | ----- |
| BitNet activation     | Float inputs instead of per-token 8-bit absmax rounding (`ActQuant`)                     | Independent; cross-backend (CPU, Vulkan, Metal) | S1    |
| Sampler ordering      | `temperature` applied before `top_p` (HF order instead of llama.cpp order)               | **Must precede S3**; breaking change            | S2    |
| GPU full-vocab sample | `top_k = 0`, penalties, and `min_p` fall back to host softmax + full logits download     | Depends on S2                                   | S3    |
| MoE expert GEMM tails | Unaligned `n_ff_exp` capped to small-m without `work_next`/`tag_gemm` or tail-tile guard | Independent; measure aligned-shape cost first   | S4    |
| RDNA4 matrix units    | `i8cm_kq` depth/Windows, BF16/FP8 on newer Mesa, FP8 tolerance emulation, FP8 KV cache   | Hardware-gated on RX 9060 XT (RADV + Windows)   | S5    |

## Ordered slices

### S1 — BitNet per-token 8-bit activation rounding (done)

Round the input of every BitNet ternary linear layer to 8 bits per token, scaled
by that token's largest absolute value (matching `ActQuant` in Hugging Face
`transformers` `integrations/bitnet.py`), across every backend so BitNet logits
match the published reference instead of drifting by 0.56–1.47 max logit
difference on float inputs.

- **Targets:**
  - `crates/infr-llama` lowering (emit per-token 8-bit activation rounding
    before BitNet ternary linears)
  - `crates/infr-cpu` (CPU reference & quantized execution path)
  - `crates/infr-vulkan` (Vulkan shader & recorder path)
  - `crates/infr-metal` (Metal shader & executor path, verified on CI)
  - `crates/infr-llama/tests/cpu_backend/bitnet.rs` and
    `crates/infr-llama/tests/fixtures/bitnet_b158_transformers.txt`
- **Verification:**
  - Reference logit parity against the published BitNet reference at 6, 64, and
    512 tokens (improving on the baseline cosine 0.99514 / 0.93350 / 0.99981 and
    max logit diff 0.90 / 1.47 / 0.56).
  - Cross-backend parity (CPU, Vulkan, Metal CI) within tolerance rows.
  - Decode and prefill speed A/B on BitNet to confirm rounding overhead.
- **Status:** done (closed `bitnet-input-rounding`).

### S2 — Sampler order: `top_p` before `temperature` (done)

Switch nucleus sampling so `top_p` cuts on raw probabilities and `temperature`
is applied last, matching llama.cpp (owner decision). Today `truncated_softmax`,
CPU `sample_token`, Vulkan `sample_topk.comp`, and Metal all apply `temperature`
first, which keeps fewer tokens below `temperature = 1.0`. **Must land before
S3** so full-vocabulary GPU sampling builds directly on the final order.

- **Targets:**
  - `crates/infr-core/src/sampling.rs` (`top_k_support`) and
    `crates/infr-llama/src/sampling.rs` (`truncated_softmax`)
  - `crates/infr-cpu/src/exec/sample.rs` and
    `crates/infr-cpu/src/exec/sample_tests.rs`
  - `crates/infr-vulkan/shaders/sample_topk.comp`,
    `crates/infr-vulkan/src/recorder/sample.rs`, and
    `crates/infr-vulkan/tests/sample_topk.rs`
  - `crates/infr-metal/src/exec/sample.rs`
  - `reference_full_sort` and all GPU sampling parity tests
  - `CHANGELOG.md` (`Breaking` entry noting the switch from Hugging Face
    `transformers` order and that `arch_sampling` defaults come from
    `generation_config` files)
- **Verification:**
  - Coordinated update across all four implementations in one change so no
    backend diverges.
  - Dedicated test case: logits `[2, 0, 0]`, `temperature = 0.6`, `top_p = 0.9`
    (raw probabilities `0.787`, `0.107`, `0.107`; all three tokens remain and
    token 0 is drawn with probability `0.933`).
  - Updated `reference_full_sort` and GPU parity suites pass; decode speed
    checked for regressions.
- **Status:** done (closed `sampler-top-p-before-temperature`).

### S3 — GPU full-vocab sampling (`top_k = 0`, penalties, `min_p`) (done)

Keep `top_k = 0` (Llama 3 default), `min_p`, and penalized decode requests on
the GPU sampling path (`Op::Sample`) so they can stay chained instead of paying
a submit, a full-vocabulary logits download, and a host softmax per token.
Depends on S2.

#### S3a — Full-vocabulary `top_p` in `Op::Sample` and host allocation cleanup (done)

- **Targets:**
  - `crates/infr-vulkan/shaders/sample_topk.comp` (stage 1 emits each
    workgroup's max and rescaled sum so the denominator covers the entire
    vocabulary; stage 2 falls back to host only when the kept top-k set does not
    reach `top_p`)
  - `crates/infr-vulkan/src/recorder/sample.rs`,
    `crates/infr-llama/src/seam/runner/setup.rs` (`gpu_sample`), and
    `crates/infr-llama/src/seam/runner/decode/chain.rs` (`can_chain`)
  - `crates/infr-llama/src/sampling/penalties.rs` (eliminate per-token `HashSet`
    allocation in `Penalties::apply`) and `crates/infr-llama/src/sampling.rs`
    (eliminate vocabulary-sized `Vec` allocation in the `k >= n` / full-vocab
    arm of `truncated_softmax`)
- **Verification:**
  - Parity tests against `reference_full_sort` for `top_k = 0`, boundary `top_p`
    cases, and fallback triggers.
  - Speed A/B: `infr run --temp 0.6 --top-p 0.9 --top-k 0` vs `--top-k 40` on a
    0.6B and an 8B model (closing the ~5–10% decode gap).
- **Status:** done.

#### S3b-1 — On-device `min_p` in `Op::Sample` (done)

- **Targets:**
  - `crates/infr-core/src/graph/op.rs` (`min_p` field on `Op::Sample`),
    `crates/infr-cpu/src/exec/sample.rs`,
    `crates/infr-vulkan/shaders/sample_topk.comp` &
    `crates/infr-vulkan/src/recorder/sample.rs`,
    `crates/infr-metal/shaders/elementwise_norms.metal` &
    `crates/infr-metal/src/exec/sample.rs`, and
    `crates/infr-llama/src/seam/runner/{setup,tail}.rs`
- **Verification:**
  - Parity tests against the host sampler for bounded `top_k`, full-vocabulary
    `top_k = 0` (`top_p = 1.0` and `top_p < 1.0`), overflow triggers on flat
    rows, and chained Vulkan decode
    (`chained_min_p_matches_single_step_vulkan`).
- **Status:** done.

#### S3b-2 — On-device penalties over a device history buffer (done)

- **Targets:**
  - `crates/infr-core/src/graph/op.rs` (`Op::Penalties`) and
    `crates/infr-core/src/backend/capabilities.rs` (`gpu_penalties`)
  - `crates/infr-vulkan/shaders/penalties.comp`,
    `crates/infr-vulkan/shaders/hist_log.comp`,
    `crates/infr-vulkan/src/recorder/sample.rs`, and
    `crates/infr-vulkan/src/adapter/replay.rs`
  - `crates/infr-cpu/src/exec/sample.rs` and
    `crates/infr-metal/src/exec/sample.rs`
  - `crates/infr-llama/src/seam/runner/` (device history buffer wired into
    single-step and chained decode, including overflow host fallback)
- **Verification:**
  - Exact parity with host `Penalties::apply` on representative
    repetition/frequency/presence penalty combinations.
  - Decode chaining confirmed active (`can_chain`) across greedy, stochastic,
    prefix-cache reuse, and candidate-overflow paths.
- **Status:** done (closed `gpu-sampling-full-vocab`).

### S4 — Batched MoE expert GEMM tail tiles & small-m work-splitter

Close the remaining safety, accuracy, and performance gaps left by the
`moe_expert_gemm_widths_ok` width gate for unaligned `n_ff_exp` MoE models.

- **Targets:**
  - `crates/infr-vulkan/src/recorder/linear_native.rs` and
    `crates/infr-vulkan/src/recorder/work_cut.rs` (wire `work_next`/`tag_gemm`
    on `linear_native_id_multi`, `linear_native_id_multi_at`, and
    `linear_native_id_multi_paged` so small-m chunks obey the work-bounded
    submit splitter instead of relying only on `MOE_SMALL_M_CHUNK_MAX_ROWS`)
  - `crates/infr-vulkan/shaders/native_gemm_mmq_*.comp` and
    `crates/infr-vulkan/src/recorder/matmul_experts.rs` (`matmul_mmq_experts*`
    host grid launch `n.div_ceil(bn)`) — conditional on aligned-shape A/B
    measurement
  - `crates/infr-vulkan/tests/moe_batched_ffn_widths.rs`
- **Verification:**
  - Confirm small-m recorders split submits under `work_cut` without watchdog
    risk.
  - Check synthetic `deepseek2` Q8_0 small-m RMS (`n_ff_exp = 32`, currently up
    to `9.5e-2` vs CPU) against CPU `reference()` mode to confirm whether the
    gap is CPU int8 activation rounding or a shader defect.
  - Before enabling tail-tile guards (`tilesN` rounded up, column index clamped
    to `n - 1` in staging loops, store skipped past `n`) across
    `native_gemm_mmq_*.comp`, benchmark aligned shapes to verify zero
    regression; only land tail-tile guards if aligned shapes hold steady.
- **Tracks:**
  [`moe-expert-gemm-tail-tiles`](../backlog/moe-expert-gemm-tail-tiles.md).

### S5 — RDNA4 matrix units (`i8cm_kq`, BF16, FP8)

Follow the owner's gated order for RX 9060 XT (RDNA4) matrix units: a correct
kernel stays behind its tuning parameter and is turned on only where it wins.
New opt-in kernels follow the one-writer rule in
[`nextgen-vulkan-capabilities`](../backlog/nextgen-vulkan-capabilities.md).

#### S5a — Int8 K-quant depth sweep, AMD Windows validation, and BF16/FP8 Mesa re-measurement

- **Targets:**
  - Tuning table rows in `crates/infr-vulkan` (`gemm_i8cm_kq.enabled`,
    `gemm.i8_coopmat_q8`, `amd-proprietary-rdna4-i8cm-kq-off`,
    `amd-proprietary-split-k`, `gemm_bf16cm.enabled`, `gemm_f8cm.enabled`)
  - `docs/kernel-tuning.md` and `docs/perf/playbook.md`
- **Verification:**
  - RADV RX 9060 XT: `pp512` at `d0`, `d8192`, and `d32768` plus deep tolerance
    check for `gemm_i8cm_kq.enabled`.
  - AMD Windows RX 9060 XT with
    `INFR_TUNE=gemm_i8cm_kq.enabled=true,gemm.i8_coopmat_q8=true`: record layout
    init line, run `i8cm_kq_matches_its_decomposition`,
    `i8cm_q8_0_matches_its_decomposition`, `i8cm_matches_resident`, tolerance
    gate, and alternated `pp2048`.
  - Newer Mesa: parity tests first, then re-measure BF16 and FP8 prefill against
    the F16-operand path; evaluate whether any of llama.cpp's RDNA4 tuning
    choices (`q_in_regs` pad above head dim 256, per-format coopmat exclusions,
    proprietary decode row counts) earn a tuning row with gate evidence.

#### S5b — FP8 emulation in the tolerance gate

- **Targets:**
  - CPU/emulation tolerance pipeline (`crates/infr-core` / `crates/infr-vulkan`
    tolerance gate) so FP8 kernels can be scored by their data type instead of
    being refused.
- **Verification:**
  - Tolerance gate accepts FP8 kernels and produces reproducible bounds
    consistent with Plan 23 (`docs/plan/23-tolerance-by-data-type.md`).

#### S5c — FP8 KV cache design and implementation (hardware-gated)

- **Targets:**
  - `DType` and `parse_kv_dtype` (`crates/infr-core`)
  - CPU reference KV store/read path (`crates/infr-cpu`)
  - Vulkan KV store and attention read shaders (`crates/infr-vulkan`)
- **Verification:**
  - Design note reviewed before implementation; accuracy parity against CPU
    reference and prefill/decode A/B at depth on RDNA4 hardware.
- **Tracks:** [`rdna4-matrix-units`](../backlog/rdna4-matrix-units.md),
  [`rdna4-unmeasured`](../backlog/rdna4-unmeasured.md).
