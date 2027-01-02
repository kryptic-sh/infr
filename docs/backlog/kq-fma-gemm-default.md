# The float lineup is on for cards without an accelerated int8 dot, with no tolerance gate there

2026-11-26, updated 2027-01-02.

**Kind:** accuracy checks owed on hardware we do not have, and questions left by
the fp32 K-quant prefill GEMM (`native_gemm_kq_fma`, `gemm.kq_fma`).

Since `924ea8822` a device without an accelerated packed int8 dot (GCN, Vega,
Polaris) runs `linear.lineup = float` and `gemm.kq_fma = true` by default, so
all its quantized Linears and experts run on f32. The speed on a Vega 7 is in
[`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md#gemmkq_fma). Every other card
keeps the tile off: beside int8 Linears it fails gemma-3's row
(`docs/testing/gpu-tolerance/findings.md`, "Mixing f32 and int8 prefill
Linears").

Open:

- **No tolerance gate has run with these defaults.** Owed: the gate under
  `kernels.vulkan.force_wave64` with `kernels.vulkan.i8_dot` off, gemma-3
  included, and the gate on a real card (the RX 580's owner is to be asked,
  [float-lineup](../plan/float-lineup.md), "The RX 580 run"). The tile's full
  gate has no recorded run for the current summation order (sums of 32-element
  runs) either.
- **Speed on an RX 580:** `pp512` against int8 and against llama.cpp, with a
  profile; part of the same request.
- **Cards with the dot that could still gain:** an Intel Arc without f16
  cooperative matrices and the MX550 have no A/B of a whole float lineup beyond
  [`mx550-float-forward`](mx550-float-forward.md). The discrete Xe1 has one
  (`docs/kernel-tuning/device-memory-submit.md`, `linear.lineup`) and stays on
  int8.
- **Why the mix is worse than all-int8 is not established.** The guess,
  untested: error cancellation between the int8 Linears that a partial switch to
  f32 breaks. Ruled out: the activation memo, split-K, the kernel at gemma-3's
  shapes. All-int8 gemma-3 is itself at worst KL 0.31 at position 13 on this
  tier, a gap that belongs to
  [`moe-switch-decisions-queued`](moe-switch-decisions-queued.md) ("the
  remaining routing gap").
- **gemma-3's `gpu` configuration under `INFR_NO_COOPMAT=1` is outside the Int8
  row's mean and cosine bounds** (RX 7900 XTX, RADV, prompt 1, 2026-12-03): mean
  KL 6.3767e-2 against 2.7e-2, cosine 0.684093 against 0.7106, with
  `gemm.kq_fma` on or off. Not looked into (findings.md, "Recorded 2026-12-03").
- **The plain tile's XTX figure is unreconciled** (`1.7e-3` on 2026-11-26
  against `2.56e-3` earlier at prompt 1 prefill; findings.md, "The fp32 K-quant
  prefill GEMM in the float runs"). Under the AMD Windows driver the removed
  Kahan tile was further from the reference than the GEMV there (4.8e-4 against
  3.0e-4, inside the row's 1.8e-3), though per op it was closer. Whether the
  plain tile shows the same is open.
- **`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` skipped whole
  on the integrated GPU** under `INFR_TUNE=gemv.kq_fma=true` ("ernie-21b-moe
  cannot run on this device") where the default run went through. Not looked
  into.
- **Not verified on a card:** the shared-memory check and the wide-grid fallback
  ran only on fixtures, `kq_fma_plan` tests and a synthetic
  `maxComputeWorkGroupCount[0]` (`TEST_KERNEL_LIMITS`).
