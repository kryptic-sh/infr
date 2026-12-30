# Expert parallel outputs 1 blank byte on Gemma-4 MoE

2026-12-30.

`ExpertParallelBackend` (`crates/infr-vulkan/src/ep.rs`, entry
`generate_moe_vulkan_ep`) produces empty text on Gemma-4 MoE even though loading
and expert splitting succeed cleanly and the run exits 0.

- **Evidence (#219, commit `b34efab`, 2× Arc A770, Linux 6.18 `xe`, Mesa 26.2.4
  ANV):** running `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL` with
  `expert_parallel = [0, 1]` split the 128 experts cleanly (64 experts/device:
  `rank 0: [0..64)`, `rank 1: [64..128)`), prefills at 89.1 tok/s and decodes
  128 tokens at 8.51 tok/s (`Exit 0`), yet stdout is 1 blank byte with both
  `ep_p2p = true` and `ep_p2p = false`. Single-GPU `Vulkan0` produces coherent
  text.
- **To do:** isolate where Gemma-4 MoE diverges under `ExpertParallelBackend`
  (dual-FFN cross-cut promotion in `lower_ep_graph`, `ep_band` scaling/remap in
  the MoE adapter, or the `AllReduce` combine) by comparing single-rank
  `expert_parallel = [0]` and two-rank logits against single-device `Vulkan0`,
  and add a real or synthetic regression test.
