# CPU prefill blocking: what is left

2026-11-29.

Figures: `docs/perf/cpu.md`, "Decode-once per-row kernels, blocked" and "MoE
expert GEMMs: blocking and task order, measured".

- **Q8_0 decode-once at AVX-512:** `q8_0_decodes_once` still keeps decode-once
  off at AVX-512 because the old AVX-512 Q8_0 dot lost 2.8% and 1.9% in token
  blocks on the Ryzen 5 7600. The AVX-512 Q8_0 dot has since been rewritten
  (AVX-512 VNNI `vpdpbusd` + pure 512-bit BW, 4-token accumulation, parallel
  8-block reduction: pp512 356.2→705.0 t/s, pp2048 336.0→625.4 t/s on 9950X3D).
  Re-run the decode-once A/B on the 7600 to see whether `q8_0_decodes_once` can
  turn on at AVX-512; a threshold would see the chunk's rows, not the prompt's.
- **Formats that still decode per call:** Q5_K, Q2_K, Q3_K, the IQ and TQ
  formats, the other 32-element formats, the float dots, the AVX-512 Q4_K 8- and
  2-row tiles, the scalar tier, NEON. One at a time, each measured before its
  default turns on.
- **`vec_dot_q32_batch8`** serves the MoE experts, not dense prefill
  (gemma-3-1b's Q5_0). Not compared with the decode-once kernel.
- **Token spans** show no gain up to pp16384. A per-op profile of the Linears at
  depth would settle it.
- **MoE blocking at AVX2:** ahead in 22 of 24 rounds on the 7600. A per-tier
  default needs six rounds on real text and the current bench prompt first. The
  i7-1355U is not measured.
- **Largest-first order** lost about 3% on real text; why is unknown.
- **Cache detection:** the Intel Mac arm has only a fixture; the CPUID fallback
  was checked on the 9950X3D only.

Packed weights below AVX-512 are planned in
[cpu-packed-prefill](../plan/cpu-packed-prefill.md).
