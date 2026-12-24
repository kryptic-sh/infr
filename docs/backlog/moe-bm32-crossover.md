# `moe_mmq.bm32_max_avg_rows` needs its crossover measured again

2026-12-23.

The benches that placed the crossover between the 32- and 64-row expert tiles
(`moe_expert_grid_bound_bench`, `moe_expert_row_tile_bench_real_skew` in
`crates/infr-vulkan/tests/gemm_bench.rs`) passed the row width as the stride
between experts, so experts shared weights and a small, cached bank was read.
They pass the real stride now. Real model runs still support the small tile at
about 16 rows an expert (`docs/kernel-tuning.md`). Open: run both benches on the
RX 7900 XTX and an integrated GPU, compare the tiles between 16 and 32 rows, and
move the default of 24 if they say so.
