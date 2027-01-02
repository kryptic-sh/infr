# Gate configurations whose phases mix data types

2026-12-01.

[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S1's precision
report (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision
report") over every configuration the gate runs (`gate::runs_for`), from
`measure_precision` on all three gate prompts with four decode steps, short
prompts only (no deep case was inventoried). Per
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) a phase whose
Linears mix data types is a known defect: S5 lists these, S6 fails them. On a
switched card such a phase passes inside the strictest bound among its types
(S9), so only the cells that miss it are left to fix or to enter. Report only:
nothing here changed a bound or a verdict.

Measured on the Windows box, 2026-12-01: Vulkan0 RX 7900 XTX and Vulkan1 Raphael
iGPU, both on the AMD Windows driver. The per-configuration table is in
`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report".

The mixed phases, with the Linear kernels of each data type the report named:

- **Shipped int8 decode, both models, both devices**: f32 dequant GEMVs
  (`native_q4k_rm2_reg`, `native_q6k`; on gemma-3 also `native_q5_0`,
  `native_q8_0`) beside the int8 GEMVs (`native_mmv_mrow_*`). On 2026-12-01 the
  f32 ones were, per `8bef1c62`'s result, the `mmv_mw.min_elems` floor, 2 Mi
  elements then (such as Qwen3-0.6B's 1024 by 1024 K and V projections), and for
  gemma-3's Q8_0 also `mmv_mw.decode_int8` off (on since `dcf4d07a`,
  2026-12-05). `8bef1c62` (2026-12-17) set the floor to 0 and records the mix
  cleared on RDNA2 and RDNA3 RADV, with seam tolerance verified on Vulkan0 and
  Vulkan1; its four RADV decode entries (`gemma3-1b-gpu-decode-mixed`,
  `gemma3-1b-gpu-ub32-decode-mixed`, `qwen3-0.6b-gpu-decode-mixed-radv`,
  `qwen3-0.6b-gpu-ub32-decode-mixed-radv`) now match only `AmdRdna4` with
  coopmat, where the mix is the deliberate `radv-rdna4-q4k-decode-float` row.
  Open: the AMD Windows `*-decode-mixed-*-win` entries were recorded on
  2026-12-13 (`066da464`), before `8bef1c62`. On the RX 9060 XT the ones for
  ERNIE Q4, Gemma-3, LFM3 Q4 and Qwen3-0.6B, and LFM3 Q4's
  `gpu-prefill-mixed-f32-f16-i8` one, are removed, and on the Raphael iGPU ERNIE
  Q4's, Gemma-3's, Qwen3-0.6B's and LFM3 Q4's decode ones
  (`docs/testing/gpu-tolerance/shadow-sweeps.md`, "The stale AMD Windows
  entries"); which commit cleared them was not isolated (`8bef1c62` is the first
  candidate). LFM3 Q4's two `rdna2-win` prefill ones stay: prompts 1 and 2 still
  mix.
- **Prefill mixes with no entry on the RX 9060 XT under AMD Windows** (driver
  26.12.1; Qwen3-0.6B, ERNIE Q4 and LFM3 Q4 on `dbc3dd9a1`, Qwen3.5-0.8B and
  Qwen3-1.7B on a build of `66c3a807c` from before its rebase), logged
  `UNEXPECTED`, which is advisory under the default gate mode. F16-operand
  beside Int8/b32: Qwen3-0.6B `gpu` prompt 0 and `gpu-ub32` prompts 0 and 1;
  LFM3 Q4, Qwen3.5-0.8B and ERNIE Q4 `gpu` and `gpu-ub32` prompt 0. All three
  types: Qwen3.5-0.8B and ERNIE Q4 `gpu-ub32` prompt 1. F32 beside F16-operand:
  Qwen3-0.6B and Qwen3-1.7B `gpu-float-ub32` prompt 1; Qwen3.5-0.8B on every
  other prompt of `gpu`, `gpu-ub32`, `gpu-float`, `gpu-float-ub32` and
  `gpu-float-static`. Fix each or enter it as a known defect.
- **The same on the Raphael iGPU under AMD Windows** (`dbc3dd9a1`): ERNIE Q4
  `gpu-ub32` prompt 1 prefill mixes F32 `native_mrow_q6k` (the 3-row tail,
  [`mrow-tail-mixed-phase`](mrow-tail-mixed-phase.md)) with Int8/b32
  `native_gemm_mmq_*` and `native_mmv_mrow_*`. The cell was refused before the
  per-forward emulation and has no mixed-phase entry. Its first-position
  `kl_max` is undecided under the strict limit
  ([figures](../testing/gpu-tolerance/shadow-sweeps.md#the-stale-amd-windows-entries)).
  Qwen3.5-0.8B (the build that landed as `11c083cd8`) `gpu` and `gpu-ub32`
  prompts 1 and 2 prefill, logged `UNEXPECTED` with no entry, mix F32
  `native_q8_0` with Int8/b32 `native_gemm_mmq_*` (also `native_gemm_dp4a_*` on
  `gpu` prompt 2, `native_mmv_mrow_*` on `gpu-ub32` prompt 1).
- **Bonsai prefill on both AMD Windows cards** (`b9a3bdf67`, 26.12.1), cells
  logged `UNEXPECTED` for a mix:
  - RX 9060 XT, Ternary-Bonsai-2-2B `PTQ1_0`: `gpu` 0, `gpu-ub32` 0 and 1
    (`native_gemm_ptq1_0` F16-operand beside `native_mmv_mrow_ptq1_0_*`
    Int8/b32), `gpu-float-ub32` 1 (`native_ptq1_0` F32 beside the F16-operand
    GEMM).
  - RX 9060 XT, Bonsai-1.7B `Q1_0`: `gpu` 0 and `gpu-ub32` 0 and 1
    (`native_q1_0` F32 beside `native_mmv_mrow_q1_0_*` Int8/b32, and on
    `gpu-ub32` 1 `native_gemm_q1_0` F16-operand too); `gpu-float` and
    `gpu-float-ub32` on all three prompts (`native_q1_0` F32 beside
    `native_gemm_q1_0` F16-operand).
  - Raphael, `Q1_0`: `gpu` and `gpu-ub32` on all three prompts (`native_q1_0`
    F32 beside `native_mmv_mrow_q1_0_*` or `native_gemm_mmq_*q1_0*` Int8/b32).
    Lifting `mmv_mrow.max_out_f` does not remove it, and `infr bench` runs every
    Linear on the row kernels, so which one takes it in the gate is not known.
- **Qwen3-0.6B `gpu-ub32` prefill, both devices, and `gpu-float-ub32` prefill on
  the RX 7900 XTX**: the same f32 GEMVs (`native_q4k_rm2_reg`, `native_q6k`, and
  their `_res`/`_rm2` builds in the float run) beside the int8 or
  cooperative-matrix GEMMs, from the 1-row tail of a 32-row chunk. On RADV that
  tail is now the Int8 `mmv_mrow` in `gpu-ub32` (`8bef1c62`: `mmv_mrow.min_m` 2,
  `min_elems` 0) and an F32 GEMV in `gpu-float-ub32` (the note on the
  `*-gpu-float-ub32-tail-conflict*` entries), and `1f858fd2` (2026-12-20) re-ran
  both on the RX 7900 XTX and Raphael and retired their refusals there. The RX
  9060 XT rerun at `72848e70` retired Qwen3-0.6B's on RDNA4 RADV, and gate runs
  on 2026-12-24 (`main` at `70cb7b8e`) retired Qwen3-1.7B's there and both
  models' under the AMD Windows driver. Open: the other driver classes are
  tracked under [`precision-s2-gaps`](precision-s2-gaps.md) (the per-forward
  emulation bullet).
- **gemma-3-1b `gpu` and `gpu-ub32` prefill on the RX 7900 XTX**: the
  cooperative-matrix GEMMs for the Q5_0 and Q8_0 Linears
  (`native_gemm_warp_q5_0*`, `native_gemm_warp_q8_0*`, F16 operands) beside the
  int8 cooperative-matrix GEMMs for Q4_K and Q6_K (`native_gemm_i8cm_q4k_m`,
  `native_gemm_i8cm_q6k_m`). The Int8 row is held to a prefill whose q/k/v,
  gate/up and head Linears do not run int8 there.
- **Forced `gemv.kq_fma` on gemma-3-1b** (the test
  `gpu_seam_tolerance_precision_reports_a_mixed_decode`): decode
  `native_gemv_kq_fma_q4k*`/`_q6k*` and `native_q5_0`/`native_q8_0` (F32) beside
  `native_mmv_mrow_q5_0_o4_m4` (Int8) on both devices; on the RX 7900 XTX its
  prefill is the mixed one above.

By code reading only, to confirm on that device: `gemv.kq_fma` decode on a
device the tuning table gives it beside int8 kernels (the Xe1 and MX550 rows; a
device without an accelerated int8 dot runs every Linear on f32 since
`924ea8822`), and possibly the RDNA4 Windows int8 cooperative-matrix row. The RX
9060 XT RADV Q4_K float-decode row is measured:
`docs/testing/gpu-tolerance/shadow-sweeps.md`, "linux-9060xt: RX 9060 XT RADV
(2026-12-12)", "Mixed phases, by model". Not inventoried: the deep (16K) cases,
whose attention may take other kernels; routed-expert models (whose f32 router
was exempted by declaration in
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S5i on 2026-12-10;
on RX 7900 XTX, Qwen3-30B-A3B Q4_K_M shipped prefill still mixes `F16-operand`
dense projections with `Int8/b32-outlier` experts, while with `coopmat=false`
prefill reports `Int8` unmixed with `router F32`).
