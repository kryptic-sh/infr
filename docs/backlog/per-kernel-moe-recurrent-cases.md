# Per-kernel MoE and recurrent cases left

2026-12-09.

The cases are in `kernel_precision/{moe,moe_mmq,exl3,recurrent}.rs`, and the
kernels they cover are the rows of `precision_table/table.rs` that name one.
Left:

- **Group-limited routing's near-ties are not exercised.** The router's inputs
  are redrawn until no kept group's top-two sum overlaps a dropped group's and
  no group's second and third scores overlap, because the group choice is
  discrete and the check only handles near-ties in the final top-k. Holding the
  group choice to the reference across a near-tie needs the same
  either-side-passes rule applied to the group ranking.
- **No case yet, in [retire-exact-tests](../plan/retire-exact-tests.md) B9:**
  the paged expert GEMMs (`native_gemm_mmq_*_xpg*`), the small-m arm's expert
  GEMVs (`native_mmv_id*` or the paged float ones), `moe_shared_expert_add` and
  `deltanet_strided`.
- **No case yet, in no slice:** the resident float expert GEMVs (`native_id_*`),
  `add_scaled_id` (a weighted MoE expert accumulate), the bucket sort
  (`moe_bucket_*`), `moe_ep_band_remap`, the two-code and row-scale quantizers
  (`quant_q8_lo`, `quant_q8_row*`), and the chunked and sequence-split DeltaNet
  kernels (`deltanet_chunked`, `deltanet_prep`, `deltanet_gates*`,
  `deltanet_scan`, `deltanet_norm`, `deltanet_seq`).
- **The outlier inputs are invented.** The cases and the S10 measurements plant
  single activations of 100, 1500 and 10000 (`OUTLIER`, `OUTLIER_SWEEP` in
  `kernel_precision/moe/quantizers.rs`) at random lanes. Real massive
  activations sit in a few fixed channels of a model; a dump of one
  (Qwen3-30B-A3B's first rows, a Qwen3 EXL3 layer at position 0) is owed to the
  S10 evidence, so the offsets can be read on the activations that motivated
  each workaround.
- **DeltaNet's bound is loose at depth.** The per-step bound carries each state
  element's whole error into the next token's dot products, so it grows about
  twofold a token on these inputs where the real error does not; the cases stay
  at 1 to 4 tokens. A bound that tracks the recurrence's contraction (the decay
  and the `I − βkkᵀ` update are contractions) would let longer sequences be
  held. `conv1d_silu` and `deltanet` are not RMS-judged: a conforming `exp`
  moves their RMS past `RMS_MULTIPLE` times the floor
  (`the_recurrent_rms_is_judged_only_where_a_conforming_exp_stays_under_it`).
- **S10 owed:** `exact_div.glsl` in the quantizers now has a non-fixed-point
  case (`moe_quant`, codes and scales bit for bit) but was not judged: an edited
  copy with a native `/` would say whether the codes still match. The three MoE
  and EXL3 workarounds change a declared data type, so S5 cannot decide them
  ([`accuracy-workarounds`](accuracy-workarounds.md) says what evidence is
  owed).
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV), Intel Xe1
  (`Vulkan0`, Mesa ANV) and NVIDIA MX550 (`Vulkan1`, proprietary 620.85.02). The
  coopmat leg of `measure_exl3_prefill_coopmat` ran on the XTX only (no
  cooperative matrices on Raphael, Xe1 or MX550). Owed: RDNA4.
