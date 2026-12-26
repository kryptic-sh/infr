# Recheck the RX 9060 XT's tuning rows under AMD Windows

2026-12-26, asked for by the owner.

**Tag:** vulkan · tuning · amd

The card's rows for this driver were measured before the shader refactor, before
driver 26.12.1 and before several defaults changed. Nothing of this has started.

1. **Rows that choose a kernel against the default:**
   `gemm_i8cm_kq.enabled=false` and `gemm.float_coopmat=false`.
2. **Values that only the RADV row of the same card sets:**
   `attn_flash.force_bm32`, `attn_flash.sg_rows`,
   `mmv_mw.decode_int8@q4_k=false`, `attn_split.decode_gqa_heads=2@0;4@4`, and
   `gemm.coopmat_fresh_acc`, which is an accuracy setting.
3. **Defaults that are new or changed since:** `git log` on
   `crates/infr-vulkan/src/tuning/families/` and `infr tune show`.
4. **Pairs of parameters**, only where their kernels meet in one route.

**Method:** show by a profile that the parameter changes the kernel in the cell,
then alternate the arms after a warm-up: `pp512` and `pp2048` at d0, `pp512` at
d16384 and d32768, `tg128` at d0, `tg64` at d16384, on Qwen3-0.6B, Qwen3-8B and
gemma-3-1b, plus the formats a parameter names. Depth outweighs shallow. The
accuracy tests of the touched family run before a value changes. First a list
per parameter (value now, best value, figures, verdict), then one slice with the
rows, `docs/kernel-tuning.md` and the device page.
