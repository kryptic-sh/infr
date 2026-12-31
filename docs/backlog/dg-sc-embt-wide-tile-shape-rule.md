# A shape rule for the BN=128 FMA-wide tile

2026-12-31.

**Tag:** vulkan · perf · DiffusionGemma

`fma_wide_plan` takes the BN=128 wide float FMA tile only when its grid holds at
least `gemm_kq_fma.wide_fill_per_cu` workgroups per compute unit. On the RX 7900
XTX (RADV RDNA3, `gemm.float_coopmat = false`), DiffusionGemma's `sc_embT` shape
(`m = 256`, `k = 262144`, `n = 2816`) has 44 BN=128 tile workgroups against 96
CUs, so it takes BN=64. Setting `gemm_kq_fma.wide_fill_per_cu = 0` takes BN=128
and cuts the shape's GEMM (`lin_vocab_in` 946.9 → 838.4 ms, 20.1 → 17.8 ms per
SC call, whole-run device total 4.77 → 4.66 s in the S0-profile runs; 4-round
ABBA gen128 20.85 → 21.13 t/s, in-step parallel 1999.9 → 2029.4 t/s), because
the tile re-reads half as much f32 activation. The same setting regresses
small-m F16/F32 prefill on the card (`LFM3-1.7B-F16` pp64 2557 → 2439 t/s;
`gemma-4-E2B-it-Q4_K_M` pp128 8578 → 8338 t/s; `ERNIE-4.5-0.3B-F16` pp64 8224 →
7684 t/s), so no device row sets it and the default stays 1.

What it would take: a rule in `fma_wide_plan` that takes BN=128 where the f32 A
re-read dominates without regressing small-m prefill — for example when `m`
spans more than one BM=128 row tile — measured on DiffusionGemma and those
small-m models. `diffusion_gemma_sc_embt_routes_to_the_fma_wide_tile_on_radv`
pins the BN=64 default plan and the `wide_fill_per_cu = 0` BN=128 plan.
[diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md) S3.
