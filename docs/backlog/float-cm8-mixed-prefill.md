# `gemm.float_cm8` prefill mixes f32- and f16-operand Linears

2026-12-26.

With `gemm.float_cm8` on, a prefill sends its large float Linears to
`native_gemm_warp_f16_cm8_sg8` (f16 operands) and those under
`gemm.float_cm8_min_grid` to the fma GEMMs (f32 operands). The tolerance gate's
emulated check fails any phase whose Linears run in more than one class
(`PhaseMath::mixed`), whatever the measured distance. The emulation itself is
not the limit: it already rounds each Linear as its own kernel does.

Measured on an Arc A750 (Mesa ANV 26.3.3) at `cc5d5c24` with
`gpu_seam_tolerance_ernie_f16`: with the default floor of 64 the prefill is
reported `UNEXPECTED` mixed in seven of nine runs (`gpu` and `gpu-ub32` on the
36- and 185-token prompts, `gpu-float-static` on all three). With the floor at 0
one is left, `gpu-ub32` on 36 tokens, whose 4-row tail runs `native_mrow_f16`.
No emulated KL or top-1 bound was exceeded, and the gate passed: on this card
the table's rows decide and the emulated check is only logged. The parameter is
off by default and no table row sets it, so no default run is affected.

`linear.lineup` neither sets nor clears it (read in the code): that key picks
the activations of quantized Linears and MoE lowering, `gemm.float_cm8` the
kernel of F16 and BF16 Linears. So `linear.lineup=float` with
`gemm.float_cm8=true` still runs those Linears on f16 or bf16 operands.

**Open, before a table row turns the parameter on:** on a switched card a mixed
phase passes inside the strictest bound among its types
([tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9, whose rule is
not on `main` yet), here the F32 one. Score ERNIE-4.5-0.3B F16, and LFM3-1.7B
F16 if its gate shows the mix (not run), under that rule. Only if a phase misses
it:

- (a) Known defects in `tolerance/known_defects/defects.rs`, one per
  configuration and model. They excuse the mix only. `RunEnv` and
  `DeviceScope::Targeted` need the resolved `gemm.float_cm8`, as they have
  `gemm.float_coopmat`, or an entry is stale, and fails, where the parameter is
  off.
- (b) Judge f32 beside f16 operands by the wider bound of the two. That weakens
  the check for every device and reverses the owner's rule of 2026-12-22, the
  strictest bound, so it needs the owner's yes.

Dropping the floor is not enough, because of the tail above, and it costs speed
on small grids.
