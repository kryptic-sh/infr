# The experimental sparse self-conditioning (`exp_sparse_sc`) needs an accuracy decision and a Metal kernel

2026-12-31.

**Tag:** accuracy · vulkan · DiffusionGemma

The experimental sparse DiffusionGemma self-conditioning landed behind
`kernels.exp_sparse_sc` (`INFR_EXP_SPARSE_SC`, off by default; no tuning-table
row selects it): `Op::ExpSparseSoft` replaces the dense full-vocab SC softmax +
`sc_embT` GEMM with a top-`EXP_SPARSE_SC_K` (64) row gather from a row-major f16
embedding table, and the runner logs `dropped_max` and
`bound = dropped_max · max embedding-row L2 norm` each step. On the RX 7900 XTX
the bench (`-p 0 -n 128 -r 1` on the 26B `Q4_K_M` GGUF) measures device total
4.54 → 3.53 s and gen128 28.6 → 36.6 t/s (`exp_sparse_sc` 2.0 ms/step against
`lin_vocab_in` 20.5 ms/step and `softmax_dyn` 1.9 ms/step).

Open:

- **Accuracy:** a greedy 64-token prompt run has bounds 0.0013–0.188 over its 6
  steps and produces the dense run's tokens, but the bench's random canvases are
  high-entropy on every row and reach `bound` 2.44 (dropped mass 0.373). The
  knob stays off until the owner decides whether that loss is acceptable or the
  dropped mass is estimated differently (a larger `K`, a per-row fallback to the
  dense path when the dropped mass exceeds a threshold). The knob-on tolerance
  gate on the synthetic model passes
  (`gpu_seam_tolerance_synthetic_diffusion_gemma_exp_sparse_sc`), but that
  fixture has `VOCAB = 64 == EXP_SPARSE_SC_K`, so the gate runs with
  `dropped == 0` and checks wiring, graph shape and kernel parity only — not the
  dropped-mass regime; the real-model bounds above are the accuracy evidence.
  The real 26B gate still fails on RADV for pre-existing reasons
  ([diffusion-tolerance-case](diffusion-tolerance-case.md)).
- **Metal:** the Metal backend runs the host reference fallback for
  `Op::ExpSparseSoft` (correct, slow, no MSL kernel) and is untested on an Apple
  GPU
  ([metal-diffusion-gemma-unvalidated](metal-diffusion-gemma-unvalidated.md));
  it reads the f16 table through `weight_buf`, which materialises it as a cached
  f32 copy (~2.9 GB for the 26B model), so the working-set guard trips on a Mac.
- **Tuning:** `K` is the fixed `EXP_SPARSE_SC_K`; the measurement and the op are
  recorded in
  [diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md#s10--exp-sparse-self-conditioning-off-by-default)
  and `docs/kernel-tuning/device-memory-submit.md`.
