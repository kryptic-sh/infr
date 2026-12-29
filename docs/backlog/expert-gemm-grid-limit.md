# The batched-MoE expert GEMM grid is refused past the x limit, not split

2026-11-25.

The closed caps/refusals plan (S9) split the dense tiled GEMMs without matrix
units past the workgroup limit (`dispatch_wide`). The batched-MoE expert GEMMs
(`matmul_mmq_experts`, `matmul_mmq_experts_paged`) put the expert id on
`gl_WorkGroupID.y`, so that split cannot apply; their x count is refused by name
instead, against the limit the device reports
(`caps::KernelLimits::workgroup_count`, read by
`Recorder::expert_grid_x_or_refuse`; predicate `expert_grid_x`): the dispatch is
not recorded, the open command buffer is never submitted, and finishing the
recorder returns the error. Both RADV devices here report 4,294,967,295, so the
refusal can only fire on a device with a lower limit (Intel ANV reports the
spec's 65,535). The refusal has run on both GPUs here only against a limit
played smaller through `TEST_KERNEL_LIMITS`
(`expert_grid_refusal_follows_the_device_limit`, resident twin only); the paged
twin shares the check but no test drives it, and no real driver at the limit has
been seen to refuse.

Arithmetic, not measured: the x count is `ceil(rows/bm) * (n/bn)` with `rows`
the chunk's token count. At the default chunk (1024 rows) it needs `n` past
131,008 columns on 32-row tiles (262,080 on 64-row tiles), which no shipped
expert width approaches. A Llama 4 Scout-shaped expert up projection (`n` =
8192, `k` = 5120, 16 experts with one used: `bm` = 64 and `bn` = 64 by the tile
rules in `matmul_mmq_experts`) passes the spec's 65,535 above 32,704 rows, so
only a user-set `INFR_UBATCH` that large reaches it, and only on such a device.

To lift it: put the extra rows on `.z` (the expert stays on `.y`) in the
`EXPERT_GRID` arm of every `native_gemm_mmq_*` shader, rebuilding the x tile as
`gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x`, with a matching 3-D
split in both recorders; the work splitter's `Split::WideGrid` cuts only a grid
of under two dimensions, so it would need a rule for this one. Test it as S9's
`nc_gemm_split_grid_matches_unsplit` does, through `WIDE_SPLIT_AT`.
