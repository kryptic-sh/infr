# What the score-scale input to the flash kernels left

2026-12-07.

The flash prefill kernels (`attn_flash`, `attn_flash_partial`,
`attn_flash_warp`, `attn_flash_own`, `attn_flash_sg`, `attn_flash_cm2`) take the
score scale as a push constant (`0.0` = their own `1/√hd`), so a YaRN file's
`gain/√hd` takes the flash route (`flash_geom` in
`crates/infr-vulkan/src/adapter/lower/attention/route.rs` no longer tests the
scale). Left:

- **`attn_flash_cm2` ran on no device here.** It reads the scale like the other
  builds, but needs `VK_NV_cooperative_matrix2`, which neither RADV GPU has, so
  `attention_prefill_flash_coopmat2_matches_cpu` skips here, and
  `attention_prefill_flash_takes_any_score_scale` has no coopmat2 route. Owed to
  a device with coopmat2.
- **`attn_flash_reg` keeps its fixed `1/√hd`.** `attention_prefill_flash_reg`
  has no production caller (tests only), so a scale input was not added; it
  needs one before anything routes a non-default scale to it.
- **gemma4's scale of 1.0 does not reach flash.** The flash tiers are
  `hd == 128`, and gemma4's head widths are 256 and 512, so removing the scale
  condition changes nothing for it; those take the non-flash coopmat tier
  (`attn_qk` → `attn_pv`, `hd % 64 == 0 && hd <= 512`). A flash kernel for `hd`
  256 / 512 is a separate kernel build, not a scale change. No gemma4 file is in
  the Hugging Face cache, so none was measured.
- **Not measured:** the Raphael iGPU (no f16 coopmat, so it never takes flash)
  and GPUs other than the RX 7900 XTX and RX 9060 XT. A YaRN prefill past depth
  32768 was not run.
