# Xe1's cooperative-matrix accumulate: what is unmodelled

2026-12-27.

The rule and its evidence are in `docs/testing/gpu-tolerance/findings.md`, "The
Xe1 cooperative-matrix accumulate"; it is `Order::CoopmatXe1`. Open:

- **The 16x16x16 tiles**, which `coopmat_trust` lets only an integrated Xe1
  under Intel's Windows driver take, need a measurement of their own. Only the
  8x8x16 float GEMMs have a floor in this order.
- **Other cards and drivers.** It was fitted and tested on one Arc A750 under
  Mesa ANV. On another Xe1 with the 8x8x16 tile, run
  `the_xe1_matrix_unit_adds_in_the_modelled_order`: it says which set differs
  first.
- **Attention tiles.** Compare an attention tile's output bits with the rule
  before its floor (`qk_f32` and `floor_row` in
  `kernel_precision/attention/floor.rs`) uses it.
- **Not probed:** infinities, NaN and nonzero values under f32's least normal
  value. The model panics on such an operand, accumulator or result, and on such
  a one of the two sums a step ends with; it does not check a sum between two
  pairs.
