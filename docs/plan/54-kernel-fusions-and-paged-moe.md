# 54 — Vulkan kernel fusions, hd256 FlashAttention, and paged-MoE streaming

**Date:** 2026-12-25. **Status:** in progress (2026-12-25): S1 done
(`89a52ef78`); S2–S5 remaining. Follows plan 53.

## Goal

Land five Vulkan kernel and paged-MoE wins grounded in the audited shaders and
lowering paths: IQ4 pair LUTs, MoE `silu_mul` Q8 fusion, `hd256` coopmat
FlashAttention, whole-layer ReBAR prefill streaming, and an opt-in GPU-resident
paged-MoE decode hit handoff.

Follow the [kernel optimization loop](../perf/kernel-optimization-loop.md)
cadence:

1. Accuracy first: every change is bit-exact where promised or stays within the
   existing CPU-reference tolerance bounds in
   [`docs/testing/gpu-tolerance.md`](../testing/gpu-tolerance.md) without
   widening bounds.
2. Each slice lands through a coder + independent reviewer loop, verifying with
   **light gates** only: `cargo fmt --all -- --check`, scoped `cargo clippy`,
   targeted crate tests, and `INFR_TEST_TOKENS_UPDATE=1` snapshot refresh when
   shader tokens change. New kernel variants, tile geometries, and dispatch
   thresholds go through `crates/infr-vulkan/src/tuning/` rather than being
   hardcoded to one device class.
3. After all five slices land, run one **end-of-plan full gate** (workspace
   fmt/clippy/tests, feature-matrix clippy, intra-doc links, `cargo audit`,
   `cargo machete`, `no_local_file_citations`), the GPU seam tolerance suite
   serially on the target device with `INFR_TEST_REQUIRE_MODELS=1`, and **ABBA
   `infr compare --standard`** sweeps against the pre-plan baseline. Update the
   device page under `docs/perf/devices/` in place and record technical findings
   in the owning topic docs (deleting superseded rows and prose per
   [`docs/perf/README.md`](../perf/README.md)).

Per-slice work under
[`docs/perf/kernel-optimization-loop.md`](../perf/kernel-optimization-loop.md)
runs only the light gate plus targeted parity checks, and batches ABBA timing
(including `pp512@d16384` and `pp512@d32768` before/after against llama.cpp) at
the end-of-plan gate.

## Slices

### S1 — `IQ4_NL` / `IQ4_XS` 256-entry pair LUT in LDS — Done (2026-12-25, `89a52ef78`)

Replace the single-nibble `kv_iq4nl` loops in
`crates/infr-vulkan/shaders/native_gemm_mmq_iq4_nl.comp` and
`crates/infr-vulkan/shaders/native_gemm_mmq_iq4_xs.comp` with a 256-entry pair
LUT held in LDS (512–1,024 B; current LDS is only 4,864 B at `BM=64` / 3,712 B
at `BM=32`, so the table fits without reducing occupancy), and add the missing
`EXPERT_GRID` dead-row guard (`bool live = (wgRow + tr * TM) < rowEnd;`) to
`crates/infr-vulkan/shaders/native_gemm_mmq_iq4_nl.comp`.

- **Targets:**
  - `crates/infr-vulkan/shaders/native_gemm_mmq_iq4_nl.comp`
  - `crates/infr-vulkan/shaders/native_gemm_mmq_iq4_xs.comp`
  - `crates/infr-vulkan/shaders/kv_iq4nl.glsl` (shared pair-LUT helper if used
    by both shaders)
  - `crates/infr-vulkan/src/precision_tokens/` (refresh shader token snapshots
    with `INFR_TEST_TOKENS_UPDATE=1` if tokens change)
- **Verification:**
  - Bit-exact parity test against the single-nibble reference path for both
    `IQ4_NL` and `IQ4_XS`, including `EXPERT_GRID` dead rows.
  - Isolated layer ABBA timing on `Vulkan0` shows the pair-LUT win without an
    accuracy change; record results in the owning topic doc.
  - Light gates pass on touched crates.

### S2 — MoE `silu_mul` `-DQ8` activation-quantization fusion

The dense FFN lowering (`crates/infr-vulkan/src/adapter/lower/gated_act.rs`)
already fuses `silu_mul{,_fused}_q8` / `gelu_mul_fused_q8` for `m >= 1`, but the
batched MoE lowering (`crates/infr-vulkan/src/adapter/lower/moe/batched.rs`) and
`paged_batched_ffn` in `crates/infr-vulkan/src/adapter/paged_moe.rs` still write
f32 `ae` and run a separate `quant_q8` dispatch. Wire `-DQ8` fusion for all
non-`down_hi` batched MoE paths, including all `paged_batched_ffn` paths (which
never use `dha`). The fused path keeps the same preconditions as `gated_act.rs`
(`nff % 32 == 0` and the `u32` element count of `rows * nff`, checked with
overflow before casting); callers that do not meet them keep the unfused
`quant_q8` path.

- **Targets:**
  - `crates/infr-vulkan/src/adapter/lower/moe/batched.rs`
  - `crates/infr-vulkan/src/adapter/paged_moe.rs` (`paged_batched_ffn`)
  - `crates/infr-vulkan/src/adapter/lower/gated_act.rs` (shared fusion helper /
    parity contract)
  - `crates/infr-vulkan/src/recorder/` and shader build flags where the `-DQ8`
    variant is selected
- **Verification:**
  - Fused and unfused MoE outputs are bit-identical (same quantization order and
    values), with tests covering both standard batched and paged batched FFN
    paths.
  - Confirm the separate `quant_q8` dispatch is gone from the non-`down_hi`
    paths (readback / recorder dispatch assertions, not timing alone).
  - Light gates pass on touched crates and `INFR_TEST_TOKENS_UPDATE=1` refresh
    passes if shader tokens change.

### S3 — `hd256` coopmat FlashAttention specialization

`ATTN_FLASH_MAX_HD` (generated by `crates/infr-vulkan/build/codegen.rs` into
`shared_limits.glsl` / `shared_limits.rs`) and `flash_gate` in
`crates/infr-vulkan/src/adapter/lower/attention/route.rs` currently cap coopmat
FlashAttention at `hd == 128`. That forces `hd == 256` models and layers —
`qwen35`, `qwen35moe`, and the `hd=256` layers of `gemma3` and `gemma4` — onto
3-pass `Tier::Nonfa` (`attn_qk_warp` -> `attn_softmax` -> `attn_pv_warp`) or
`Tier::SplitK`. Add a dedicated `BM=16` `hd256` coopmat FlashAttention path
fitting in 32 KiB LDS (using PV fragment reuse / 128-wide passes), and admit it
through `flash_gate` at `hd == 256`. Do **not** lift `ATTN_FLASH_MAX_HD`
globally: that doubles `Os` in existing `hd=128` builds and breaks the 32 KiB
LDS budget. Give the `hd=256 BM=16` family its own build define / per-variant
`Os` bound so `hd=128` builds keep their existing shared-memory footprint.

- **Targets:**
  - `crates/infr-vulkan/build/codegen.rs` (`ATTN_FLASH_MAX_HD` stays at 128; add
    the `hd256` build define / per-variant `Os` bound)
  - `crates/infr-vulkan/build/shaders/attn.rs` (new `hd256 BM=16` variant build
    and compile flags)
  - `crates/infr-vulkan/shaders/attn_flash*.comp` and shared attention limits
    (`shared_limits.glsl` generation)
  - `crates/infr-vulkan/src/adapter/lower/attention/route.rs` (`flash_gate` for
    `hd == 256`)
  - `crates/infr-vulkan/src/adapter/choose.rs` (variant / tier choice)
  - `crates/infr-vulkan/src/recorder/attention_prefill.rs` and
    `crates/infr-vulkan/src/recorder/choose_prefill.rs` (pipeline selection and
    admission thresholds)
  - `crates/infr-vulkan/src/lib.rs` (any re-exported limits/constants)
  - `crates/infr-vulkan/src/tuning/` (admission thresholds / variant selection)
- **Verification:**
  - `hd256` FlashAttention matches the CPU reference / existing `Tier::Nonfa`
    path within tolerance bounds on `qwen35`, `gemma3`, and `gemma4` `hd=256`
    layers, without widening bounds. `gpu_seam_matches_cpu` / `gpu_tolerance.rs`
    already cover `qwen35-0.8b` and `gemma3-1b`; `qwen35moe` needs a live check
    or a gate case (`qwen4exp` is future-only until Plan 33 Stage C lands in
    tree).
  - Assert the recorder dispatches the `hd256` flash pipeline (pipeline/grid
    assertion, not merely matching output).
  - ABBA timing at shallow and `d16k`/`d32k` depths on the target device.
  - Light gates pass on touched crates and `INFR_TEST_TOKENS_UPDATE=1` refresh
    passes when shader tokens change.

### S4 — Paged MoE A/B whole-layer ReBAR prefill streaming

When `touch_all` holds in `stage_paged_experts`
(`crates/infr-vulkan/src/adapter/paged_moe.rs`), `stage_and_window`
(`crates/infr-vulkan/src/adapter/paged_stream.rs`) currently stages each expert
through the two-half `MoePagerSession::ring` with recorded ring->arena copies
and scan-resistant sweep + LUT bookkeeping before the layer's compute starts.
Add a whole-layer A/B double-buffered ReBAR streaming mode for `touch_all`
prefills: direct CPU writes into alternating A/B ReBAR layer buffers overlapped
with GPU execution of the previous layer, skipping per-expert LUT indirection
during whole-layer prefill, while preserving `ExpertBytes::Mmap` /
`ExpertBytes::Host` bounded-RAM behavior for models larger than host RAM.

- **Targets:**
  - `crates/infr-vulkan/src/adapter/paged_moe.rs` (`stage_paged_experts`,
    `execute_paged_moe`)
  - `crates/infr-vulkan/src/adapter/paged_stream.rs` (`stage_and_window`)
  - `crates/infr-vulkan/src/pager.rs` (`MoePagerSession`, `ExpertBytes`, ReBAR
    staging buffers)
  - `crates/infr-vulkan/src/pager/moe.rs` (paged-MoE placement / tape window)
  - `crates/infr-vulkan/src/recorder/matmul_experts.rs` (non-LUT whole-layer
    dispatch)
- **Verification:**
  - Whole-layer A/B prefill produces bit-identical output to the existing
    per-expert `touch_all` path across multi-layer sequences and across both
    ReBAR and mmap/host bounded-RAM modes.
  - Confirm the whole-layer path bypasses per-expert LUT lookups while A/B fills
    overlap GPU execution (recorder assertions / profiling).
  - ABBA timing on `Vulkan0` for prefill models at shallow and deep contexts.
  - Light gates pass on touched crates.

### S5 — Opt-in GPU-resident paged-MoE decode full-hit handoff

In `execute_paged_moe` (`crates/infr-vulkan/src/adapter/paged_moe.rs`), when any
unrouted expert in a layer is non-resident (`inline_ok == false`), decode
unconditionally runs `sync_stream` + `be_.download(ids_key)` even when all
`n_used` chosen experts are already resident. Add an opt-in GPU-side hit-check +
`Recorder::dispatch_indirect` conditional execution path backed by a
synchronized `lut_dev` (speculative full-forward / replayable decode gated on
`!any_miss`, falling back to `execute_static` on a miss).

Two constraints the design must satisfy:

- **State mutation on a miss.** A speculative full-forward that misses must not
  double-advance KV cache cells or recurrent state (DeltaNet/conv). Specify
  either per-layer conditional writes / deferred commit gated on `!any_miss`, or
  explicit KV/recurrent-state rollback before falling back to `execute_static`,
  and add a regression test proving miss fallback matches `execute_static`
  bit-for-bit (including KV and recurrent state after the step).
- **Frozen tape window.** Paged MoE kernels currently read the frozen per-layer
  `tape` window (`paged_moe.rs`). S5 must either read that same frozen tape
  window or add an explicit `lut_dev` sync on placement changes so the
  speculative hit-check and kernels see a consistent LUT.

- **Targets:**
  - `crates/infr-vulkan/src/adapter/paged_moe.rs` (`execute_paged_moe`,
    `stage_paged_experts`)
  - `crates/infr-vulkan/src/pager.rs` (`MoePagerSession`, `lut_dev`)
  - `crates/infr-vulkan/src/pager/moe.rs` (placement / frozen tape window)
  - `crates/infr-vulkan/src/recorder/` (`dispatch_indirect` conditional
    execution and replay tape support)
  - `crates/infr-vulkan/src/tuning/` (opt-in enablement / device row)
- **Verification:**
  - Full-hit decode matches the existing synchronous path bit-for-bit; a forced
    miss falls back to `execute_static` and produces the correct result, with KV
    cache and recurrent state matching `execute_static` bit-for-bit (no
    double-advance).
  - Recorder test asserts the indirect dispatch path is taken on a full hit and
    the fallback path on a miss.
  - ABBA decode timing on `Vulkan0` shows the removed sync/download win on a
    resident working set.
  - Light gates pass on touched crates.

## End-of-plan gate and measurement pass

Once S1–S5 are landed:

1. Run the full workspace gate exactly as `AGENTS.md` defines it (Linux job):
   `cargo fmt --all -- --check`,
   `cargo clippy --workspace --all-targets --locked -- -D warnings` (plus the
   `infr-llama/mutations` and `infr-cli --features profile` clippy passes),
   `cargo build --workspace --locked`, `cargo nextest run --workspace --locked`,
   `cargo test --doc --workspace --locked`, the intra-doc link check
   (`RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links" cargo doc --workspace --no-deps --locked --keep-going`),
   the planted-bug gate, `cargo audit`, `cargo machete`, and
   `no_local_file_citations`. Build the pre-plan baseline in a separate target
   directory from the new build per
   [`docs/perf/kernel-optimization-loop.md`](../perf/kernel-optimization-loop.md).
2. Run the GPU seam tolerance suite serially on the target device with
   `INFR_TEST_REQUIRE_MODELS=1`.
3. Run ABBA `infr compare --standard` against the pre-plan baseline, covering
   unchanged models as well as the affected `qwen35` / `qwen35moe` / `gemma3` /
   `gemma4` families at shallow and 16k/32k depth (`qwen4exp` once Plan 33 Stage
   C lands).
4. Update the owning device page under `docs/perf/devices/` in place and record
   findings in the relevant topic docs (`docs/kernel-tuning.md`,
   `docs/perf/vulkan-long-context.md`, `docs/internals/disk-streaming.md` where
   paged streaming changed), deleting superseded rows and prose.
5. Retire this plan once closed: move any leftovers to `docs/backlog/`, delete
   this file, and mark line 54 done without a link in
   [`docs/plan/README.md`](README.md).
