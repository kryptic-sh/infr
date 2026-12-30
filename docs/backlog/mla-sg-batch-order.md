# Running sums and promised orders a driver may still regroup

2026-12-24, updated on 2026-12-30.

**Tag:** vulkan · accuracy · amd

`mla_sg` now marks the two adds that take a batch of keys into its running sums
`precise`. What made that necessary, and the figures before and after it (on AMD
Windows 26.12.1 and RX 7900 XTX RADV Mesa 26.3.3), are in
[`findings.md`](../testing/gpu-tolerance/findings.md), "`mla_sg`'s running sums
on AMD's Windows 26.12.1".

**Owed for the fix:**

- Time `mla_sg` against the kernel before the fix at depth on the Windows driver
  (RX 7900 XTX RADV precision, `sum_order` and depth timing are verified in
  [`findings.md`](../testing/gpu-tolerance/findings.md); RADV on RDNA4 is still
  unrun).

**What the fix does not cover:**

- The order inside a batch, `acc` and `psum`, is the driver's.
- The `_sinks`, `_norope` and `_abs` `mla_sg` builds share `running_sum`
  (checked statically by
  `every_mla_sg_build_adds_into_its_running_sums_through_running_sum`) with no
  per-kernel case yet (`mla_sg_ff`, `mla_sg_bias` and `mla_sg_ff_bias` now run
  in `attn_mla_matches_its_emulation` and `mla_sg_adds_sv_and_l_in_one_order`).

**Reading the driver's machine code**, which is how the regrouping was found:
branch `windows-9060xt/attn-decode-errors-parked` (`1704e5597`) writes each
pipeline's code through `VK_AMD_shader_info` when `INFR_DUMP_ISA=<dir>` is set.
Turn the pipeline cache off for the run. The dump code is not on `main`.

**The same shape in other kernels**, read from the shaders, nothing run: an
inner sum added to a running one with nothing that pins the order. The rest of
the precision suite passed on 26.12.1, so only builds without a deep case are
open: `attn_nc_fa`'s `_pvfull`, one-head, `_g4`, `_r64` and hd512 builds, and
`attn_nc_fa_hd256_g2` past 512 keys (64 keys into `acc_o`, 8 partial sums into
`lrow`); `attn_flash` and `attn_flash_partial` (64 weights into `lrow`,
`FLASH_THREAD_ROW_SOFTMAX`); `attn_kv` past one `TILE`; the K-quant `_fa` GEMM
twins. The dequantizing GEMVs have it over a few steps only. Add a 4096-key case
for each attention build first. `native_gemm.comp`, `sample_topk.comp` and most
`native_gemm_mmq_*` files were only searched, not read.

**Promises of an order or bit identity that nothing pins:**

- Comments in `native_gemm_mmq_iq2_s.comp`, `attn_nc_fa.comp` (`GQA_G`,
  `ROWS64`), `attn_partial_mrows.comp` (`GQA_G`), `native_gemv_f32.comp`
  (`MROW`), `native_gemv_rm.comp` and `native_gemv_kq_fma_mrow.comp`.
- `precise` on an explicit `fma`, which puts no `NoContraction` on it
  ([shader guidelines](../internals/shader-guidelines.md), rule 6):
  `native_gemv_kq_warp.comp`, `native_gemv_kq_warp_mrow.comp` and
  `exp_native_gemv_kq_warp_i8.glsl`. Not checked: what those rely on it for, and
  whether any driver splits or regroups one.

Pin each order or say it is measured, per driver.

Known issue:
[`glslang` puts no `NoContraction` on an explicit `fma`](../known-issues.md#glslang-puts-no-nocontraction-on-an-explicit-fma).
