# The activation split's sparse dot is slow on the grid formats

2026-11-19.

For IQ1, IQ2 and IQ3 formats `kernels/hi.rs` expands a part's whole 256-element
block (`*_expand_row`) to use a few groups: 97 to 181 ns per part and weight
row, against about 6 for the K-quants. Fix: decode only the group a code sits
in, shared with `*_expand_row`, which touches the IQ batch kernels' hot path. No
grid-format model is in the bench set, so the whole-model cost is unknown.

Smaller, same code: `quant::split_off` sorts 256 indices per split block (a
2048-wide first-token row takes 6.9 µs against 1.3), and the o-major routes read
each part's weights in a pass of their own.
