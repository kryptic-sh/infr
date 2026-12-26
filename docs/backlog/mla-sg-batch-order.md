# A driver may fold `mla_sg`'s batch of keys into its running sum

2026-12-24.

**Tag:** vulkan · accuracy · amd

`mla_sg` keeps two running sums over the keys: the weighted V in `sv` and the
weights in `l`. It adds `MLA_SG_KB` keys up in `acc` and `psum` first, which
keeps the rounding error of a long sum small. Nothing in `mla.comp` makes a
driver keep that order.

**Seen on the RX 9060 XT under AMD's Windows driver 26.12.1** (`attn_mla`, 1 row
over 4096 keys): the RMS error is 2.0779 u·Σ|t| against a floor of 0.3887, so
`attn_mla_matches_its_emulation` fails there. That is what the scalar `mla`
reads (2.0635), which adds key by key. Six runs gave the same figure, half of
them without the pipeline cache.

| Device, driver                          | `mla_sg`, RMS over u·Σ\|t\| |
| --------------------------------------- | --------------------------- |
| RX 9060 XT, Windows 26.11.2, 2026-12-23 | 0.3782                      |
| RX 9060 XT, Windows 26.12.1, 2026-12-24 | 2.0779                      |
| RX 9060 XT, RADV (Mesa 26.3.1)          | 0.3804                      |
| Raphael iGPU, Windows 26.12.1           | 0.3530                      |

The SPIR-V was byte-identical on both Windows drivers. The error is still under
a thousandth of the worst-case bound.

**Two experiments each fixed it**, with one of the two sums declared `precise`
and the other left as it is:

| `precise` on           | RX 9060 XT | Raphael |
| ---------------------- | ---------- | ------- |
| `acc` and the new `sv` | 0.3917     | 0.3898  |
| `psum` and the new `l` | 0.3917     | 0.3886  |

So the driver changes the additions of this loop, and on the RX 9060 XT pinning
either sum stops it for both. The driver's machine code shows which one it
changes: `l`. It regroups `l * alpha + psum`, so the batch goes into the running
sum key by key. `measure_attention_orders` cannot see that, since with Q zero
every weight is 1 and their sum is exact. Of the 269 kernel listings read,
`mla_sg` was the only one flagged.

To dump the machine code, use `windows-9060xt/attn-decode-errors-parked`
(`1704e5597`): `INFR_DUMP_ISA=<dir>` writes it for each pipeline through
`VK_AMD_shader_info`. Turn the pipeline cache off for the run.

The scalar `mla` has the same error by design (RMS 2.06 at 4,096 keys). It is
the default only on GPUs that run wave64 alone; `mla.sg_enabled=false` selects
it elsewhere.

**To do:**

- The fix, in every `mla_sg*` build: pin both sums, since a driver may change
  either. `precise` also forbids fusing the multiply and the add, so try an
  explicit `fma` under `precise` for `acc` first, and time both against today's
  kernel at depth, on this driver and under RADV.
- A test that sees the order of `l`: random scores over a V of ones, where
  `sv / l` is 1 to an ulp or two unless the two sums differ in order.
- **The same shape in other kernels**, read from the shaders, nothing run: an
  inner sum added to a running one with nothing that pins the order. The rest of
  the precision suite passes on 26.12.1, so only builds without a deep case are
  open: `attn_nc_fa`'s `_pvfull`, one-head, `_g4`, `_r64` and hd512 builds, and
  `attn_nc_fa_hd256_g2` past 512 keys (64 keys into `acc_o`, 8 partial sums into
  `lrow`); `attn_flash` and `attn_flash_partial` (64 weights into `lrow`,
  `FLASH_THREAD_ROW_SOFTMAX`); `attn_kv` past one `TILE`; `mla_sg_ff` and
  `mla_sg_bias`; the K-quant `_fa` GEMM twins. The dequantizing GEMVs have it
  over a few steps only. Add a 4096-key case for each attention build first.
  `native_gemm.comp`, `sample_topk.comp` and most `native_gemm_mmq_*` files were
  only searched, not read.
- **Comments that promise an order or bit identity nothing pins:**
  `native_gemm_mmq_iq2_s.comp`, `attn_decode.comp`, `attn_nc_fa.comp` (`GQA_G`,
  `ROWS64`), `attn_partial_mrows.comp` (`GQA_G`), `native_gemv_f32.comp`
  (`MROW`), `native_gemv_rm.comp` and `native_gemv_kq_fma_mrow.comp`. Pin the
  order or say it is measured, per driver.
