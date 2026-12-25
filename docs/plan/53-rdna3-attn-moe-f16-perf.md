# 53 — RDNA3 RADV attention, MoE, and F16 prefill performance wave

**Status:** in progress (2026-12-25): S1 implemented and verified on `Vulkan0`,
S2 and S3 landed (`46703b240`), S4a landed (`45d356503`); S4b and S5 open

## Goal

Close the remaining RX 7900 XTX (RADV) small-batch deep-context attention,
decode GQA grouping, MoE `small_m` (`pp2`–`pp8`), and F16/BF16 coopmat prefill
throughput gaps identified by the RDNA3 RADV shader/kernel audit, following
[the kernel optimization loop](../perf/kernel-optimization-loop.md):

1. Every slice keeps accuracy held (bit-identical where promised, or within
   existing CPU-reference tolerance bounds in
   [`docs/testing/gpu-tolerance.md`](../testing/gpu-tolerance.md) without
   widening bounds).
2. Intermediate slices pass through a coder + independent reviewer loop and
   light gates (`cargo fmt --all -- --check`, scoped `cargo clippy`, targeted
   crate tests, and `INFR_TEST_TOKENS_UPDATE=1` if shader tokens change).
3. After all 5 slices land, run one end-of-plan pass on `Vulkan0` (RX 7900 XTX
   RADV): full workspace gate, GPU seam tolerance suite
   (`INFR_TEST_REQUIRE_MODELS=1`), ABBA `infr compare` benchmarks, and updates
   to [`docs/perf/devices/rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md)
   and the owning topic docs ([`docs/kernel-tuning.md`](../kernel-tuning.md),
   [`docs/perf/vulkan-long-context.md`](../perf/vulkan-long-context.md),
   [`docs/perf/vulkan-decode.md`](../perf/vulkan-decode.md)).

## Gap matrix and dependencies

| Area                     | Open gap                                                                                                                                                                                                        | Target / tuning lever                                                                                                            | Slice |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ----- |
| Small-m flash admission  | `attn_flash.min_rows = 8` stranded `pp4@d32k` on `attn_partial` (`Qwen3-8B` 113 vs 252 t/s); `ub5@d32k` Int8 `kl_max 5.2263e-2` is superseded by `2.0305e-2` with the row (bound `4.0e-2`; default `2.7706e-2`) | Re-measure `ub2..=ub7` rule-(c) spread; add row `attn_flash.min_rows = 4`, `attn_flash.min_head_rows = 16`                       | S1    |
| High-GQA fold & `mrows`  | `flash_fold_plan` rejects `g = 8`, low `nkv` (ERNIE `nkv = 2, rows = 8` -> `2 * 32 < 96`); `attn_mrows.gqa_heads` is `1`                                                                                        | Step down `bm` or raise `fold_max_splits` in `flash_fold_plan`; RDNA3 row `attn_mrows.gqa_heads = 4`                             | S2    |
| Decode GQA LLC ladder    | `attn_split.decode_gqa_heads` stays fixed at `2` on RX 7900 XTX (`96 MiB` LLC) instead of stepping to `G = 4` at `d32k`                                                                                         | Device row enabling `"auto"` (`1@0;2@1;4@4`) for `attn_split.decode_gqa_heads` on RX 7900 XTX RADV                               | S3    |
| MoE `small_m` id-GEMV    | `native_gemv_id_multi_sg` is gated to `rows == 1`; `Q4_K` small-m runs f32 dequant tree GEMV (`pp2`–`pp8@d0` 0.63–0.79×)                                                                                        | Unlock `native_gemv_id_multi_sg` for `rows > 1`; add `native_mmv_id_multi.comp` + `quant_q8` on `xb`; re-sweep `moe.small_m`     | S4    |
| F16/BF16 coopmat prefill | `radv-rdna3-float-coopmat-off` leaves `ERNIE-4.5-0.3B-PT F16` `pp512@d0` at `0.650×` due to `lfm3-f16` `first` `1.2284e-4` excess                                                                               | Bisect `LFM3-1.7B-F16` p0 (`m = 12`) op/shape in `native_gemm_f16` / `native_gemm_warp_f16`, fix, re-enable `gemm.float_coopmat` | S5    |

## Ordered slices

### S1 — Fix `attn_flash_own.comp` (`GQA_FOLD`) `ub5@d32k` Int8 accuracy & lower flash admission

**Done (2026-12-25, implemented and verified on `Vulkan0`):**
`radv-rdna3-flash-few-rows` (discrete RADV RDNA3 only) sets
`attn_flash.min_rows = 4` and `attn_flash.min_head_rows = 16`;
`attention_prefill_flash_gqa_fold_matches_cpu` covers non-tile-aligned
`q_len = 5` with NaN/Inf Q-padding (`max_err <= 5.71e-5`, `max KL <= 6.44e-13`)
and passes, as do `gpu_deep_tolerance_qwen3` and `gpu_deep_tolerance_qwen35` at
`d16384`. Rule-(c) spread on `45d356503` + `radv-rdna3-flash-few-rows` (RX 7900
XTX RADV Mesa 26.3.3, release build, `INFR_TOL_REFCACHE=on`, `qwen3-0.6b`, `gpu`
Int8, `ub4..=ub7` + `default_ub`; `ub2`/`ub3` bit-identical since
`min_rows = 4`): `d16384` prefill worst row `kl_max = 1.3870e-2` (`ub4`),
`kl_mean = 8.1222e-4` vs default `kl_max = 1.5533e-2` (`ub6`),
`kl_mean = 8.0010e-4` (`ub7`), `default_ub` bit-identical (`7.8174e-5` /
`5.2953e-6`); `d32768` prefill worst row `kl_max = 2.0305e-2` (`ub5`, bound
`4.0e-2`), `kl_mean = 2.5586e-3` (`ub5`), `cos_min = 0.982251` vs default
`kl_max = 2.7706e-2` (`ub5`), `kl_mean = 2.7163e-3` (`ub5`, pre-existing over
the `2.4e-3` bound), `cos_min = 0.967624`, `default_ub` bit-identical
(`2.6244e-4` / `1.5085e-5`).

Diagnose why `qwen3-0.6b` at `d32k` `ub5` Int8 (`gpu`) hits `kl_max 5.2263e-2`
and `kl_mean 2.7402e-3` (against bounds `4.0e-2` and `2.4e-3`) when
`attn_flash.min_rows = 4` and `attn_flash.min_head_rows = 16` admit `ub5` into
GQA-folded flash, then land the RADV RDNA3 admission row.

- **Targets:**
  - `crates/infr-vulkan/shaders/attn_flash_own.comp` (audit `#ifdef GQA_FOLD`
    when `pc.q_len` is not a multiple of `BM / g`, checking `tok >= pc.q_len`
    clamping on Q staging into `Ps` and `po` / `pm` / `pl` stores, vs upstream
    int8 linear error interaction)
  - `crates/infr-vulkan/src/recorder/recorder_tests/attention_flash.rs` (unit /
    parity regression test covering non-tile-aligned `q_len` such as `5` under
    `GQA_FOLD`)
  - `crates/infr-vulkan/src/tuning/table.toml` and generated snapshots in
    `crates/infr-vulkan/src/tuning/snapshots/` (add RADV RDNA3 row setting
    `attn_flash.min_rows = 4` and `attn_flash.min_head_rows = 16`, lifting
    `Qwen3-8B pp4@d32k` from 113 → 252 t/s, +122%)
- **Verification:**
  - Regression test fails without the fix (if a shader defect is established)
    and passes after it; no shader fix was needed and the
    `attention_prefill_flash_gqa_fold_matches_cpu` coverage passes unchanged.
  - `measure_gpu_tolerance` (`INFR_TOL_REFCACHE=on`) on `qwen3-0.6b` over
    `ub2..=ub7` at `d16384` and `d32768` holds rule (c)
    (`docs/testing/gpu-tolerance.md`: within bound or no worse than the default
    route's worst); the pre-existing default-route `kl_mean` exceedance at
    `d32768` `ub5` is tracked in `docs/backlog/qwen3-deep-int8-kl-mean.md`.
  - Light gates pass on touched crates.

### S2 — Fix `flash_fold_plan` CU-fill for high-GQA (`g = 8`, low `nkv`) & enable `attn_mrows.gqa_heads = 4` on RDNA3

**Done (2026-12-25, `46703b240`):** `flash_fold_plan` steps `bm` down
(`64 -> 32 -> 16`) when `base_wg * max_splits < compute_units`, and
`radv-rdna3-mrows-gqa4` sets `attn_mrows.gqa_heads = 4` on discrete RADV RDNA3.

Prevent `flash_fold_plan` from rejecting flash attention on high-GQA / low-`nkv`
shapes when `bm = 64` leaves `base_wg * max_splits < compute_units`, and enable
4-head KV sharing in `attn_partial_mrows_c256` on RDNA3 RADV.

- **Targets:**
  - `crates/infr-vulkan/src/recorder/choose_prefill.rs` (`flash_fold_plan`: when
    `bm = 64` gives `base_wg * max_splits < compute_units`, e.g. ERNIE
    `nkv = 2, g = 8, rows = 8` → `2 * 32 = 64 < 96`, step down `bm` to `32` or
    `16` or raise `fold_max_splits` instead of returning `None`)
  - `crates/infr-vulkan/src/recorder/recorder_tests/attention_flash.rs` (unit
    tests for `flash_fold_plan` high-GQA / low-`nkv` shapes on `96` CUs)
  - `crates/infr-vulkan/src/tuning/table.toml` and `snapshots/` (add RADV RDNA3
    row setting `attn_mrows.gqa_heads = 4`, cutting KV traffic 4× when
    `pp8`–`pp16` falls to `attn_partial_mrows`)
- **Verification:**
  - Unit tests verify `flash_fold_plan` selects a valid `(bm, n_splits)` rather
    than `None` for `nkv = 2, g = 8, rows = 8, compute_units = 96`.
  - `attn_mrows` parity tests verify `attn_mrows.gqa_heads = 4` is bit-identical
    to `1` on `Vulkan0` (`attn_mrows_tests.rs` / `attention_split_kv.rs`).
  - Light gates pass on touched crates.

### S3 — Enable `"auto"` (`1@0;2@1;4@4`) for `attn_split.decode_gqa_heads` on RX 7900 XTX RADV

**Done (2026-12-25, `46703b240`):** `radv-rx7900xtx-decode-gqa-ladder` sets
`attn_split.decode_gqa_heads = "auto"` and
`attn_decode_gqa_heads_are_bit_identical` passes on `Vulkan0`.

Activate the LLC-scaled `attn_split.decode_gqa_heads` ladder on the RX 7900 XTX
(RADV), which already has `device.llc_bytes = 100663296` (96 MiB via
`radv-rx7900xtx-llc`).

- **Targets:**
  - `crates/infr-vulkan/src/tuning/table.toml` and
    `snapshots/rx7900xtx-radv.toml` (add `radv-rx7900xtx-decode-gqa-ladder`
    setting `attn_split.decode_gqa_heads = "auto"`, i.e. `1@0;2@1;4@4`, so
    `Qwen3-8B` and `Qwen3-30B-A3B` step up to `G = 4` / `attn_decode_g4_dynac`
    at `d32k` — cutting DRAM KV reads 2× vs `G = 2` without regressing small-KV
    shapes)
  - `crates/infr-vulkan/src/tuning/tests/match_keys/attn_split.rs` (update / add
    match-key coverage for `radv-rx7900xtx-decode-gqa-ladder`)
- **Verification:**
  - `attn_decode_gqa_heads_are_bit_identical` passes on `Vulkan0`.
  - Light gates pass on `infr-vulkan`.

### S4 — Multi-row MoE `small_m` id-GEMV upgrade (`pp2`–`pp8@d0`)

#### S4a — Subgroup id-GEMV for rows > 1 (done, `45d356503`)

**Done (2026-12-25, `45d356503`):** `native_gemv_id_multi_sg` is unlocked for
multi-row MoE small-m dispatches (`rows >= 1`), with `Split::WideGrid` work
splitting and GPU parity coverage for `Q6_K`, `Q5_K`, and `IQ3_S` at rows 1, 2,
4, 8.

#### S4b — Int8 `dp4a` multi-row id-GEMV and `moe.small_m` re-sweep (open)

Upgrade the small-batch MoE FFN path (`small_m_ffn`) for `rows > 1` so
`pp2`–`pp8` tokens share the subgroup id-GEMV and int8 `dp4a` multi-row id-GEMV
paths instead of saturating on the single-row f32 tree kernel.

- **Targets:**
  - `crates/infr-vulkan/src/recorder/linear_native.rs` (unlock
    `native_gemv_id_multi_sg` with `wave32`, `subgroupAdd`, `NR = 2 | 4` for
    `rows > 1` in `linear_native_id_multi_at` on `Q6_K` `ffn_down_exps`, `Q5_K`,
    and `IQ3_S`)
  - `crates/infr-vulkan/shaders/native_mmv_id_multi.comp`,
    `crates/infr-vulkan/build/shaders/moe.rs`,
    `crates/infr-vulkan/src/kernels/`, and
    `crates/infr-vulkan/src/adapter/lower/moe/small_m.rs` (add int8 `dp4a`
    multi-row id-GEMV with `quant_q8` run once per token on `xb` for `Q4_K`
    gate/up, keeping `prefill_is_f32_only` in
    `crates/infr-vulkan/src/adapter/linear_route/f32_prefill.rs` consistent with
    any int8 small-m path)
  - `crates/infr-vulkan/src/tuning/table.toml` and `snapshots/` (re-sweep
    `moe.small_m` crossover `4` vs `8` on `Qwen3-30B-A3B` after both kernel
    upgrades and record a device/arch row if `4` beats `8`)
  - `crates/infr-vulkan/src/precision_tokens/` (refresh token snapshots via
    `INFR_TEST_TOKENS_UPDATE=1`) and
    `crates/infr-vulkan/src/recorder/recorder_tests/moe.rs`
- **Verification:**
  - Per-kernel precision and multi-row MoE parity tests pass against the host
    reference and tolerance bounds (`gpu-tolerance.md`).
  - `gpu_seam_tolerance` MoE cases pass without widening bounds.
  - Light gates pass on touched crates.

### S5 — Isolate `lfm3-f16` coopmat `first` KL excess & restore F16/BF16 coopmat prefill on RDNA3

Find and fix the root cause of the `1.2284e-4` `first`-position KL excess on
`LFM3-1.7B-F16` prompt 0 (`m = 12`) under `native_gemm_f16` /
`native_gemm_warp_f16` (vs `3.8309e-7` under `native_gemm_fma_f16`), then
restore `gemm.float_coopmat = true` on RADV RDNA3.

- **Targets:**
  - `crates/infr-vulkan/shaders/native_gemm_f16.comp` and
    `crates/infr-vulkan/shaders/native_gemm_warp_f16.comp` (bisect which
    `LFM3-1.7B-F16` p0 `m = 12` op/shape triggers the `1.2284e-4` excess — e.g.
    `As`/`Bs` staging, zero-padding/bounds, `wf` unpack, or conversion/rounding
    — and fix the staging/tiling defect)
  - `crates/infr-vulkan/src/recorder/recorder_tests/matmul.rs` and
    `crates/infr-vulkan/src/kernel_precision/float_linear.rs` (add a regression
    test reproducing the failing shape/op before the fix)
  - `crates/infr-vulkan/src/tuning/table.toml`,
    `crates/infr-vulkan/src/tuning/snapshots/rx7900xtx-radv.toml`, and
    `crates/infr-vulkan/src/tuning/tests/` (remove
    `radv-rdna3-float-coopmat-off` to re-gate `gemm.float_coopmat = true` on
    RADV RDNA3, lifting `ERNIE-4.5-0.3B-PT F16 pp512@d0` from `0.650×` toward
    `~1.0×`)
- **Verification:**
  - Regression test fails without the fix and passes with it.
  - Full `gpu_seam_tolerance_lfm3` (`INFR_TOL_REFCACHE=on`) and
    `measure_gpu_tolerance` pass on `Vulkan0` with `gemm.float_coopmat = true`
    (all `lfm3-f16` shadow cells and greedy parity without widening bounds).
  - Light gates pass on touched crates.
- **Advances / closes (for RDNA3):**
  [`lfm3-f16-coopmat-prefill`](../backlog/lfm3-f16-coopmat-prefill.md) (check
  whether RDNA4 exhibits the same fixed defect before trimming or closing).

## End-of-plan gate and measurement pass (Step 4)

Once S1–S5 are all landed:

1. Run the full workspace gate (`cargo fmt --all -- --check`,
   `cargo clippy --workspace --all-targets --locked -- -D warnings`,
   `cargo test --workspace` / `nextest`, feature-matrix clippy, intra-doc links,
   `cargo audit`, `cargo machete`, and `no_local_file_citations`).
2. Run the GPU seam tolerance suite serially on `Vulkan0`
   (`INFR_DEV=Vulkan0 INFR_TEST_REQUIRE_MODELS=1`).
3. Run ABBA `infr compare` benchmarks against `llama.cpp` on `Vulkan0` (baseline
   pre-Plan-53 commit vs. final tree) covering `Qwen3-0.6B`, `Qwen3-1.7B`,
   `Qwen3-8B`, `Qwen3-30B-A3B`, `ERNIE-4.5-0.3B-PT F16`, and `LFM3-1.7B-F16`
   (shallow and `d16k`/`d32k`).
4. Update
   [`docs/perf/devices/rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md) in
   place and record technical findings in
   [`docs/kernel-tuning.md`](../kernel-tuning.md),
   [`docs/perf/vulkan-long-context.md`](../perf/vulkan-long-context.md), and
   [`docs/perf/vulkan-decode.md`](../perf/vulkan-decode.md).
5. Retire this plan once closed: move any leftovers to `docs/backlog/`, delete
   this file, and mark line `53` done without a link in
   [`docs/plan/README.md`](README.md).
