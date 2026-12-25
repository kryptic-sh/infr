# Confirm `ernie-21b-moe` tolerance gate on RX 9060 XT after VRAM settle

2026-12-25.

`crates/infr-llama/src/seam/forced.rs` (`settle_vram`) now settles `vk.vram()`
before placement on every forced and greedy Vulkan run (`forced_run_vulkan`,
`forced_ctx_vulkan`, `greedy_tail_vulkan`).

- **To confirm:** run the tolerance gate on `ernie-21b-moe` on the RX 9060 XT
  (16 GiB) with `paging.stats` and verify that no later run falls back to paging
  experts or fails with a VRAM refusal (such as
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`).
