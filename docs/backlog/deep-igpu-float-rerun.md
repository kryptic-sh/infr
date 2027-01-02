# Qwen3's deep float run on the 9950X3D's iGPU is not confirmed

2026-12-01, updated 2027-01-02.

On the Ryzen 9950X3D's RDNA2 iGPU under the AMD Windows driver
(`driver_version=0x800161`), the deep tolerance case's int8-free runs once
returned NaN or garbage logits from the first scored row.

gemma-3-1b's cause is found and fixed: that driver's `tanh` returns NaN for a
large argument
([known issue](../known-issues.md#amds-windows-driver-returns-nan-from-tanh-of-a-large-argument)),
and every shader takes `safe_tanh.glsl` now.

**Open: Qwen3-0.6B.** It uses SiLU, so `tanh` does not explain it. Its 16K
`gpu-float` run failed under the development version of the deep harness at
`f67c4ced` and was clean on `main` (KL 1.6e-4) at both submit budgets. The old
harness's whole-prompt logits read-back is a guess. The masked-V defect, index
limits and the submit cut were ruled out. On a Ryzen 5 7600's iGPU, another
chip, its float configurations pass at depth under driver 26.12.1.

To do: `gpu_deep_tolerance_qwen3` on mxaddict-pc's iGPU when it is booted into
Windows. If it passes, delete this.
