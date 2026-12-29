# The shader scan cannot tell an f32 kernel from data movement

2026-12-09.

[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S5b's scan
(`shader_scan.rs`) reads only the matrix units (coopmat, cooperative vectors,
the bf16 dot, dp4a) from each stem's `glslc -E` output. A kernel whose
`precision_table/table.rs` row says `Fma`, `Scalar` or no unit scans the same,
so a row that calls an f32 multiply-add kernel data movement (or the reverse)
passes S5b. That matters because `unit_admits` lets an `Fma` row allow f32
descriptors while `Scalar` and none allow nothing, and `check_tag` accepts a
`None` descriptor on all three. S5d's per-kernel harness holds the f32 rows
numerically, and S5c's stored tokens see a narrow type appear; neither checks
that a "no unit" kernel really does no arithmetic. Options: classify
multiply-accumulate in the scan (a heuristic over `fma(`, `*` and `+=` in loops,
noisy), or leave it to the harness and the reviewer. Not decided.
