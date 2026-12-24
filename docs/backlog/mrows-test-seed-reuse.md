# `noisy_inputs` seeds every case from the seed alone, so the pairwise test's cases are correlated

2026-12-14.

`noisy_inputs` (`crates/infr-vulkan/src/attn_mrows_tests.rs`) builds its `Rng`
from `seed` only. Every case on one seed reads shifted slices of one stream: the
rows=3 case reuses rows=2's Q and its K and V are offset by two positions, and a
32/8-head case at rows=2 gets the bytes of the 16/8-head case at rows=4.
`attn_partial_mrows_matches_per_row_route_on_noisy_inputs` pools the cases' z
scores as independent (their sum over the square root of their number), so its
pooled z has a wider null spread than it claims. The test is green with margin
(max |z| 2.80 in the 2026-12-14 run), so nothing is known to be wrong; the
pooled check is weaker than stated. Fixing it takes a per-case seed mixed from
the seed, shape, rows and depth, as `case_seed` in
`attn_flash_few_rows_tests.rs` does, passed from that test's call site, and a
rerun to see the pooled z move.
