# CPU prefill blocking: what is left

2026-11-29.

Figures: `docs/perf/cpu.md`, "Decode-once per-row kernels, blocked" and "MoE
expert GEMMs: blocking and task order, measured".

- **The AVX-512 Q8_0 dot is slow.** On the 9950X3D, Llama-3.2-1B Q8_0 is faster
  held to AVX2 (pp512 395.6 against 361.8 t/s, pp2048 334.6 against 307.5), with
  the same bits. In token blocks at AVX-512 it loses 2.8% and 1.9% on the Ryzen
  5 7600 and gains 0.9% and 3.5% on the 9950X3D, so `q8_0_decodes_once` keeps it
  off there. First suspects: the 256-to-512 lane inserts, and two dependent adds
  per pair. Needs an A/B on the 7600; a threshold would see the chunk's rows,
  not the prompt's.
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
