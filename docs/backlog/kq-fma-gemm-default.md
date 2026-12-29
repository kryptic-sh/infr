# `gemm.kq_fma` stays off until it passes the float rows and the prefill is f32 throughout

2026-11-26.

**Kind:** open work; S4 of the closed low-capability Vulkan plan (last present
at `90540239`), the rest of which is [float-lineup](../plan/float-lineup.md). PR
112's fp32 K-quant prefill GEMM (`native_gemm_kq_fma`, chosen in
`nc_gemm_choice` through `kq_fma_plan`) is on `main` as the tuning parameter
`gemm.kq_fma`, off by default on every device (the owner's accuracy rule,
[`moe-switch-decisions-queued`](moe-switch-decisions-queued.md): a default-on
kernel that fails a row its alternative passes goes off).

Recorded in `docs/testing/gpu-tolerance/findings.md`, "Mixing f32 and int8
prefill Linears".

Open:

- **No device class has a measured row:** RX 580 (real GCN), Intel Arc without
  f16 cooperative matrices and the MX550 each need one, plus the speed A/B
  against the tier's other prefill kernels (the plain tile's A/B against the
  Kahan tile is in `docs/testing/gpu-tolerance/findings.md`, "The fp32 K-quant
  prefill GEMM in the float runs"). The XTX under `INFR_COOPMAT=0` is a
  stand-in, not a class.
- **[float-lineup](../plan/float-lineup.md) owns the default**
  (`docs/plan/float-lineup.md`, class (b), GCN). Also owed from the
  low-capability Vulkan plan's S4: a forced `pp512` against the int8 kernel on
  the RX 7900 XTX, and on the RX 580 (the reporter's card) a `pp512` against
  llama.cpp with a profile; the contributor's figures are in `CHANGELOG.md`.
- **To turn it on, the tier's prefill has to be f32 throughout.** Since
  [float-lineup](../plan/float-lineup.md)'s S3 (`60b4e837a`) the tile covers
  Q4_0, Q5_0, Q8_0, Q4_1, Q5_1 and IQ4_NL at an `in_f` that is a multiple of 32,
  and Q4_K and Q6_K at a multiple of 256, so gemma-3's `in_f = 1152` Q5_0 and
  Q8_0 Linears are covered. What `nc_gemm_choice` still sends elsewhere there is
  a format with no build ([float-lineup](../plan/float-lineup.md)'s S5) and the
  routed experts (S4). Then the run is in the Float class and the default can go
  on once the tile meets the float rows under the gate in force.
- **The full gate with `gemm.kq_fma` on has no recorded run for the current
  summation order** (sums of 32-element runs): the run had not finished when the
  figures in `docs/testing/gpu-tolerance/findings.md`, "The fp32 K-quant prefill
  GEMM in the float runs", were taken.
- **Not established why the mix is worse than all-int8.** The guess, untested:
  error cancellation between the int8 Linears that a partial switch to f32
  breaks. Ruled out by runs that did not move the figures: the activation memo,
  split-K, the kernel at gemma-3's shapes. All-int8 gemma-3 is itself at worst
  KL 0.31 at position 13 on this tier, an accuracy gap that belongs to
  [`moe-switch-decisions-queued`](moe-switch-decisions-queued.md) ("the
  remaining routing gap").
- **The default is outside the Int8 row's mean and cosine bounds** on gemma-3's
  `gpu` configuration under `INFR_NO_COOPMAT=1` (RX 7900 XTX, RADV, prompt 1,
  2026-12-03): mean KL 6.3767e-2 against 2.7e-2, cosine 0.684093 against 0.7106,
  with `gemm.kq_fma` on or off. Not looked into; the measurement is in
  `docs/testing/gpu-tolerance/findings.md`, "Mixing f32 and int8 prefill
  Linears", "Recorded 2026-12-03".
- **The plain tile's XTX figure is unreconciled** (`1.7e-3` on 2026-11-26
  against `2.56e-3` before
  [tolerance-by-data-type](../plan/tolerance-by-data-type.md) at prompt 1
  prefill; `docs/testing/gpu-tolerance/findings.md`, "The fp32 K-quant prefill
  GEMM in the float runs"). Under the AMD Windows driver the Kahan ("fixed")
  tile, which S10 removed, was further from the reference than the GEMV on the
  XTX at gemma-3 prompt 1 prefill (4.8e-4 against 3.0e-4, inside the row's
  1.8e-3), although per op it was closer than the GEMV on every `nc_gemm_parity`
  case on that card. Not looked into; the open question, for S1 of
  [float-lineup](../plan/float-lineup.md) before the tile goes on under Float,
  is whether the plain tile shows the same.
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
  open; S8's full float lineup would make the question moot.
- `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` skipped as a
  whole on the integrated GPU under `INFR_TUNE=gemv.kq_fma=true` ("ernie-21b-moe
  cannot run on this device") where the default run went through; not looked
  into.
- Not verified: the shared-memory check and the wide-grid fallback ran only on
  fixtures, `kq_fma_plan` tests and a synthetic `maxComputeWorkGroupCount[0]`
  (`TEST_KERNEL_LIMITS`).
