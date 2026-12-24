# Other shaders that test for NaN/Inf, and two masked-V tests that skip on both GPUs

2026-12-14.

**Kind:** coverage gap, found while fixing `attn_nc_fa`'s masked-V NaN on the
MX550 (the NVIDIA driver gave a bit-pattern test for a non-finite sum a result
that never fired). Vulkan does not guarantee NaN and Inf survive without
`shaderSignedZeroInfNanPreserve`, so any shader that depends on observing one is
driver-dependent.

- `exact_div.glsl` compares the operand bits (`xa > EXACT_DIV_INF`) to route
  NaN, Inf and zero. Its behaviour on the MX550 for non-finite operands is
  unverified (no test feeds it one there). It is included by `quant_q8.comp`,
  `quant_q8_row.comp`, `quant_f8_row.comp`, `quant_kv.comp`, `quant_turbo.comp`,
  `store_q8.comp`, `native_mmv_mrow.comp` and `rope_angle.glsl` (so `rope.comp`,
  `qk_norm_rope.comp`, `qk_norm_rope_interleaved.comp`, `mla.comp` and
  `rope_angle_test.comp`). Check: run a non-finite input through each family on
  Vulkan1 and compare with the host.
- `attn_partial_mrows.comp` still re-sums a row whose sum is not finite, tested
  on the exponent bits (`equal` form), so it is the one masked-V path that
  depends on seeing a NaN. `attn_kv_split_mrows_masked_nonfinite_v` passed on
  the MX550 with the batched kernel dispatched (it asserts
  `attn_partial_mrows_c256` ran), so the `equal` form worked on that driver;
  what is left open is only the dependence on observing a NaN. The known fix is
  `attn_nc_fa`'s: select 0 for a masked key's V in every block that holds one,
  and accumulate with an explicit `fma`.
- Bit identity of `attn_nc_fa`'s finite output with the previous release is
  verified only on the Xe1 (Mesa ANV 26.3.1) and the MX550 (620.85.02), whose
  compilers fused the old `part += S * V`. glslang emits a separate multiply and
  add without `NoContraction`, so on a driver that did not fuse it the explicit
  `fma` can move a term by an ulp: unverified there, within tolerance expected.
- `attention_prefill_flash_masked_nonfinite_v` and
  `attention_prefill_nonfa_masked_nonfinite_v` both print
  `skip: ... needs the 16x16x16 f16 cooperative matrix tier` on the MX550
  (Vulkan1) and the Xe1 (Vulkan0), so the coopmat flash and non-fa prefill
  kernels' masked-V handling is not exercised by any device here. It needs a
  device with that tier.
