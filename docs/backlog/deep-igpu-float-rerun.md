# Qwen3's deep float run on the 9950X3D's iGPU is not confirmed

2026-12-01.

**Kind:** found by the deep-context tolerance check; gemma-3's cause fixed,
Qwen3's earlier failure not reproduced. On the Ryzen 9950X3D's RDNA2 iGPU under
the AMD Windows driver (`driver_version=0x800161`), the deep case's int8-free
runs returned NaN or garbage logits from the first scored row.

- **gemma-3-1b: found and fixed.** An op-level finiteness probe put the first
  NaN in layer 0's fused GeGLU (`gelu_mul_fused`) at position 74 of the first
  prefill chunk, from a finite gate value of 16.8: this driver's `tanh` returns
  NaN for a large argument (correct up to a gate of 12, NaN at 16.8, 30, 100 and
  −30; the RX 7900 XTX under the same driver family and RADV on the same chip
  return ±1). The NaN reached position 74's K/V, so every later row read it and
  the first scored row (16320) was already NaN; only the deep text produces such
  a gate value; Int8 runs passed because the down projection's quantizer turns
  NaN into 0; attention (`attn_nc_fa`) is not involved. Fixed by
  `safe_tanh.glsl` (every `tanh` call clamps its argument);
  `safe_tanh_saturates_like_tanh` fails on the iGPU without the clamp, and
  `gpu_deep_tolerance_gemma3` passes there with it (float runs at worst KL
  1.8e-5).
- **Qwen3-0.6B: not reproduced.** Its 16K `gpu-float` run on the iGPU fails
  under the development version of the deep harness at `f67c4ced` and is clean
  on `main` with and without the masked-V fix (KL 1.6e-4), at both submit
  budgets. Qwen3 uses SiLU, not GELU, so the `tanh` defect does not explain it;
  the old harness's whole-prompt logits read-back on the shared-memory iGPU is a
  guess. `gpu_deep_tolerance_qwen3` has not been run on the 9950X3D's iGPU on
  the current tree. On a Ryzen 5 7600's iGPU under driver 26.12.1 its float
  configurations pass at depth (the build that landed as `11c083cd8`), which is
  another chip.
- **Ruled out on the way:** a 12K–16K size or index limit (every index and
  buffer checked by arithmetic), `attn_nc_fa` itself (correct at every deep
  shape in isolation, gemma's sliding-window rings included), the submit work
  cut (Qwen3 is cut the same way and clean), and the masked-V defect.
