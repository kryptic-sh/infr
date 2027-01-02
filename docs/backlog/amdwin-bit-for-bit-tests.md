# AMD's Windows compiler reorders sums that some bit-for-bit tests compare

2026-12-27.

**Tag:** tests · vulkan · [retire-exact-tests](../plan/retire-exact-tests.md)

AMD's Windows driver (26.12.1) rounds two builds of one formula differently, so
these ignored `infr-vulkan` tests fail there, without a wrong result being
shown. Run at `6301e30b5`; the first one again at `b3aa11c0e`, with the same
bits. A test in one of the two lists passes on the other card.

RX 9060 XT only:

- `moe_ffn_batched_fused_act_q8_matches_outlier_reference_bit_for_bit`: the
  layer's output with `silu_mul_q8` differs from the two-step path's in 636 of
  4096 values, by at most 3 ulp. It stops there, before `silu_mul_fused_q8` and
  `gelu_mul_fused_q8`.
- `mmv_row1_matches_mrow_row0_exact`: Q2_K, 2048 inputs, 8 verify rows: 27 of 66
  outputs differ. Q4_K and Q6_K passed before it, the formats after it were not
  compared.

Raphael iGPU only, each stopping on the outputs, before that case's Q8 codes:

- `attn_combine_q8_matches_separate_combine_and_quant_q8_bit_for_bit`: 75 of 256
  outputs, at most 53 ulp (3e-9 absolute), in its first case.
- `shortconv_q8_matches_shortconv_and_quant_q8_bit_for_bit`: 12 of 64, at most 7
  ulp, in its first case.
- `gelu_mul_q8_matches_gelu_mul_off_and_quant_q8_bit_for_bit`: 48 of 256, all of
  them zeros of the other sign, in its first case.
- `silu_mul_q8_matches_separate_activation_and_quant_q8_bit_for_bit`: every
  `silu_mul_fused_q8` case passed, codes included; then `gelu_mul_fused_q8`: 49
  of 256, again only the sign of zeros. `silu_mul_q8` was not reached.

Both cards, with the same figures: `kq_fma_gemm_matches_its_emulation` fails 76
cases, their RMS error 2.18 to 5.39 times the floor where 2 is allowed, no
output past 0.027 of its own bound; and
`a_planted_dropped_kq_fma_k_slice_exceeds_the_bound`, whose unplanted half is at
2.48. `gemm.kq_fma` is off by default on both cards.

Open:

- Give each fused twin a computed bound against a host reference, then retire
  its bit-for-bit test ([retire-exact-tests](../plan/retire-exact-tests.md)).
- Compare the Q8 codes of the cases that stopped early: how many move and by how
  many steps. More than one step is a defect, not rounding.
- Find out whether the `kq_fma` emulation needs this driver's sum order or the
  kernel is less accurate here.

That the compiler's reordering is the cause is inferred from the size of the
differences; no machine code was compared.
