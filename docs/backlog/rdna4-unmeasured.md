# What nobody has measured on RDNA4

2026-11-29.

- **The int8 coopmat GEMMs under the AMD Windows driver.** The layout probe now
  knows gfx12's layout and each kernel has a `_gfx12` build. Only the `Q2_0`
  GEMM was measured under this driver
  ([`kernel-tuning.md`](../kernel-tuning.md), `gemm_i8cm_kq.enabled`); the other
  formats and the Q8_0 tier are not. `amd-proprietary-rdna4-i8cm-kq-off` keeps
  every format off. Needed on the RX 9060 XT with
  `INFR_TUNE=gemm_i8cm_kq.enabled=true,gemm.i8_coopmat_q8=true`: the init line
  naming the layout, the op parity tests (`i8cm_kq_matches_its_decomposition`,
  `i8cm_q8_0_matches_its_decomposition`, `i8cm_matches_resident`), the tolerance
  gate, and an alternated pp2048. Under RADV all of these ran
  (`docs/kernel-tuning.md`).
- **`amd-proprietary-split-k`** matches every AMD card under that driver and was
  measured on the RX 7900 XTX only.
- **An older driver without `VK_EXT_shader_float8`** makes an RDNA4 card count
  as `AmdRdna3`, so under AMD's proprietary driver it would get
  `amd-proprietary-i8cm-kq`. llama.cpp classifies it the same way. No such
  driver was tried. Whether that row stays is open
  ([`int8-prefill-third-gate`](int8-prefill-third-gate.md)).
- **llama.cpp's own RDNA4 choices**, none ported: the `q_in_regs` pad for flash
  attention above head dim 256; Q4_1, Q5_1, Q4_K and Q5_K kept off its int8
  coopmat matmul; its row counts for Q3_K, Q5_K and IQ4_XS decode under the
  proprietary driver; its strided raw-KV flash path turned off. Each would be a
  tuning row with gate evidence.
