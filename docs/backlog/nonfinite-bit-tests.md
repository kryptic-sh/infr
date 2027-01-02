# Other shaders that test for NaN/Inf

2026-12-14.

**Kind:** coverage gap, found while fixing `attn_nc_fa`'s masked-V NaN on the
MX550 (the NVIDIA driver gave a bit-pattern test for a non-finite sum a result
that never fired). Vulkan does not guarantee NaN and Inf survive without
`shaderSignedZeroInfNanPreserve`, so any shader that depends on observing one is
driver-dependent.

- `exact_div.glsl` compares the operand bits (`xa > EXACT_DIV_INF`) to route
  NaN, Inf and zero. `exact_div_routes_nonfinite_and_zero_operands_like_cpu`
  (`rope_angle_test.comp`) verifies all 289 combinations of quiet/signaling NaN,
  `+Inf`, `-Inf`, signed zeros, subnormals and finite values against the host on
  the RX 7900 XTX (`Vulkan0`, RADV). Its behaviour on the MX550 (`Vulkan1`) for
  non-finite operands, and non-finite inputs across the remaining shaders that
  include it (`quant_q8.comp`, `quant_q8_row.comp`, `quant_f8_row.comp`,
  `quant_kv.comp`, `quant_turbo.comp`, `store_q8.comp`, `native_mmv_mrow.comp`
  and `rope_angle.glsl` — `rope.comp`, `qk_norm_rope.comp`,
  `qk_norm_rope_interleaved.comp`, `mla.comp`), remain unverified. Check: run
  `exact_div_routes_nonfinite_and_zero_operands_like_cpu` and a non-finite input
  through each family on `Vulkan1` and compare with the host.
- Bit identity of `attn_nc_fa`'s finite output with the previous release is
  verified only on the Xe1 (Mesa ANV 26.3.1) and the MX550 (620.85.02), whose
  compilers fused the old `part += S * V`. glslang emits a separate multiply and
  add without `NoContraction`, so on a driver that did not fuse it the explicit
  `fma` can move a term by an ulp: unverified there, within tolerance expected.
