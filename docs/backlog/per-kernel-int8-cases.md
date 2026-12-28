# Per-kernel int8 cases left

2026-12-09.

S5e's int8 cases (`kernel_precision/int8/cases.rs`) cover Q4_0, Q8_0, Q4_K and
Q6_K through the plain quantizer. The rows in `precision_table/table.rs` that
still carry a `reason` name what has no case (the `native_mmv_mrow` builds among
them that state an order are held bit for bit by
`int8_mmv_reproduces_its_order_bit_for_bit`, but not by the tolerance harness):

- Formats: the GEMV's Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q2_0, Q2_K, Q3_K and
  Q5_K arms; `mmq`'s other formats; the dp4a GEMM's Q5_K; the int8 coopmat
  GEMM's Q2_0, Q2_K, Q3_K, Q4_1, Q5_K and IQ4 builds. Their decomposition
  mirrors stay (`kq_gemm_tests.rs`, `mmv_mrow_legacy_formats.rs`,
  `mmv_mw_parity.rs`).
- Builds: the GEMV's 16-row (`_m16`), residual (`_res`), fused-quantizer
  (`_fuseq`) and non-packed Q4_K four-output builds (the one-row `_m1` builds
  have their cases), the expert GEMVs (`native_mmv_id_*`), `native_mmv_mw_*` and
  `native_mmv_q*`; `mmq`'s expert (`_xp`), two-code (`_lo`, including
  `native_gemm_mmq_q4_0_lo` and `native_gemm_mmq_iq4_xs_lo`), wide and
  bound-weight (`native_gemm_mmq_q4k`, `native_gemm_mmq_q6k`) builds; the dp4a
  `_lo` builds; the RDNA4 (`_gfx12`) int8 coopmat builds (a device taking them
  prints the family as skipped, and `i8cm_kq_matches_its_decomposition` keeps
  their decomposition for every format), the Q8_0 int8 coopmat kernel
  (`native_gemm_i8cm_q8_0`, `_streamed`) and its row-scale build (`_rowscale`,
  which needs a case through the row-scale quantizer).
- The fp8 path: the E4M3 coopmat GEMM (`native_gemm_f8cm_*`), its row quantizer
  (`quant_f8_row`) and the Q8_0-to-E4M3 weight repack (`repack_q8_to_f8`).
  Covering them takes an E4M3 emulation of the activations and the repacked
  weights, and an RDNA4 device (the GEMM is opt-in there, `gemm_f8cm.enabled`).
- Quantizers: `quantize_rows` refuses every descriptor but the plain 32-block
  f16 one, so the two-code (`Q8_TWO_CODE`), outlier (`Q8_OUTLIER`), row-scale
  and fused (`mmv_mw.fuse_quant`) quantizers have no case; their parity tests
  (`two_code_gemms_match_the_exact_dot`,
  `expert_gemm_hi_matches_its_decomposition`, `quant_q8_*`) keep their own
  bounds. The `quant_q8` row's case is S5h's `moe_quant` (codes and scales bit
  for bit, `sact` to its bound), and
  `quant_q8_block_sums_are_the_subgroup_adds_tree` holds its `sact` bit for bit,
  both on inputs that are not its fixed points.
- The accuracy workarounds [`accuracy-workarounds`](accuracy-workarounds.md)
  lists for S5e were not judged. `quant_q8.experts_hi` and `gemm.mmq_lo` need
  cases for the outlier and two-code quantizers first. `exact_div.glsl` needs a
  case whose activations are not the quantizer's fixed points. The Xe1
  `gemv.kq_fma` and int8-off rows need the Xe1 machine.
- Devices: verified on the RX 7900 XTX (`Vulkan0`) and the Raphael iGPU
  (`Vulkan1`, both RADV Mesa 26.3.1), Intel Xe1 (`Vulkan0`, Mesa ANV; 46 cases,
  int8 coopmat skipped), and NVIDIA MX550 (`Vulkan1`, proprietary 620.85.02; 46
  cases, int8 coopmat skipped); the int8 coopmat family ran on the XTX only.
  Owed: RDNA4. The GEMV's lane model holds for 32- or 64-wide subgroups only:
  the four-output build's 8-wide path (`part4`, when `gl_SubgroupSize < 16`) and
  the two-output build's sum of per-subgroup partials on subgroups narrower than
  32 add in other orders, which no class models.
- The int8 GEMMs' forms are unmeasured on every device
  (`measure_reduction_orders`' inputs cannot show a contraction).
- Not enumerated in `int8::candidates`: the lanes' tree (each floor of the
  tolerance harness keeps RADV's `Lanes`; `int8_order.rs` varies the tree), a
  product reassociated inside an explicit `fma` (`fma(I·s, dA, ·)` for
  `fma(I·dA, s, ·)`), and product reassociation combined with a contraction. The
  forms that are enumerated, and what each device measured, are in
  `docs/testing/gpu-tolerance.md`, "The int8 minimum term's form on each
  driver".

- The two-pass arm of `gemm.mmq_lo` (`native_gemm_mmq_q2_0` and the other
  formats without a `_lo` build, declaring `Q8_TWO_CODE`) has a tag test
  (`the_two_pass_mmq_declares_the_two_code_quantizer`) but no numeric case: the
  two-code quantizer has none (above). The fused two-code builds have no
  per-kernel case either: `quantize_rows` rejects `Q8_TWO_CODE`, so
  `native_gemm_mmq_q4_0_lo` and `native_gemm_mmq_iq4_xs_lo` are held by the
  exact-dot test's fixed limits (`two_code_gemms_match_the_exact_dot`) rather
  than a tolerance case.
- **Finding, not verified on a GPU:** the stored activation block sum `sA`
  (`sact`) is an f16, and a block whose sum is past 65504 in magnitude stores
  infinity, as `quant_q8.comp`'s own comment says (its `-DLO` notes) and the
  host quantizer `emulate::quantize` does (S5e's first measurement inputs hit
  it: two codes of 127 at a scale of 8192). The shaders that bind it (a grep for
  `sact`), for the formats with a minimum term (Q4_K, Q5_K, Q4_1 and Q5_1):
  `native_mmv_mrow`, `native_mmv_mw`, `native_mmv`, `native_mmv_id_q4_k`, the
  `mmq` builds of those formats and `native_gemm_mmq_wide`,
  `native_gemm_dp4a_kq` and `native_gemm_i8cm_kq` (through `kq_stage.glsl`).
  Q2_K's minimums take exact integer sums instead. The term is `m·sA`, so the
  output is infinite, or NaN where two infinities meet, and a zero minimum does
  not protect it: `0 · inf` is NaN. The symmetric formats' kernels take no
  minimum term and never read it, and the fused-quantizer GEMV
  (`native_mmv_mrow`'s `fuse_quant`) keeps `sa` in f32. Real activations reach
  it only with a block sum past 65504, a mean magnitude near 2047 over the 32
  elements. To confirm: a GPU case with one such block through
  `native_gemm_mmq_q4k_streamed`, with a zero and a nonzero minimum.
