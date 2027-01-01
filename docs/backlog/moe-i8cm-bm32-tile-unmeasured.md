# The int8 coopmat expert GEMM's `BM=32` tile is unmeasured on the RX 7900 XTX

2027-01-01.

`moe_mmq.bm32_max_avg_rows` keeps its default of 24 (the 2027-01-01 benches
recorded in `docs/kernel-tuning/moe.md`), and part of that decision rests on a
gap rather than on a measurement. On the RX 7900 XTX under RADV the `Q4_K` and
`Q6_K` expert GEMMs run the int8 coopmat `EXPERT_GRID` tier wherever the
`moe.coopmat_experts` snapshot row (`radv-rdna3-moe-coopmat-experts`) and the
`k`/`n` alignment of `native_gemm_i8cm_kq_xp_block_align` admit the stage.
`Recorder::matmul_i8cm_kq_experts` reads the same parameter, so a tuning row
lowering it there would move that tier from `BM=32` to `BM=64` at about 17 to 24
rows per expert, and nobody has timed either tile on that route.

The mmq benches in `crates/infr-vulkan/tests/gemm_bench.rs`
(`moe_expert_row_tile_bench`, `moe_expert_row_tile_bench_down`,
`moe_expert_row_tile_bench_real_skew`) drive `matmul_mmq_experts` only. Stages
that miss the int8 gate fall back to `matmul_mmq_experts_with`, where the mmq
loss those benches measured does apply.

To close it: bench the two int8 coopmat tiles against each other on that card
(`native_gemm_i8cm_q4k_xp32`/`_xp`, or `matmul_i8cm_kq_experts` with the probe
`n_used` forced both ways as the mmq benches do) at the real routing
distributions (`COUNTS_30B`, `COUNTS_36MOE`) and over the balanced sweep; then a
device row if `BM=64` pays there at those row counts, or the measured note that
it does not and 24 stays.
