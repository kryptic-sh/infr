# S7 LM head at m = 256: parked experiment on `hrdr/s7-lmhead-m256`

2026-12-31.

**Tag:** vulkan · DiffusionGemma · performance

Plan slice S7 (`docs/plan/diffusion-gemma-beyond-vulkan.md`) was mid-flight when
the session ended. The work in progress is pushed on `hrdr/s7-lmhead-m256`
(`ecb0e6c0f`, based on `f5adbbfdf`, so rebase onto `main` first):
`gemm_bench dense_m256_projection_bench` gained LM-head rows (Q6_K `k = 2816`,
`N = 262144`, plus narrower-N and wider-K variants and a Q4_K row), and
`native_gemm_warp.comp` carries an unverified Q6_K N-tile change. Nothing on
that branch was built, gated, measured or reviewed.

Open: finish the S7 measurement — the wider N tile and the int8 coopmat Q6_K
route for `m256 2816→262144` Q6_K (7.6 ms/step in the baseline), keep the f32
output written once into `sc_ping`, then record the numbers in the plan and
`docs/kernel-tuning/`, keep only what wins, and land the slice with its #224
update.
