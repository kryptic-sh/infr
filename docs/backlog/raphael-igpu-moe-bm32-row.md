# A `raphael-igpu-radv` row raising `moe_mmq.bm32_max_avg_rows` needs a real model

2027-01-01.

On the 2-CU Raphael iGPU under RADV (`Vulkan1`) the mmq `BM=32` expert tile won
at every row count measured on 2027-01-01 (`docs/kernel-tuning/moe.md`),
including the one point past the default of 24: at about 33 rows per expert
`moe_expert_row_tile_bench` and `moe_expert_row_tile_bench_down` gave `gate_up`
299/299 us against 342/343 us and `down` 184/185 against 173/174, about 6% net
for `BM=32` with the gate/up stage carrying twice the down stage's FLOPs. The
default of 24 guards against a loss measured on the RX 7900 XTX; this part was
measured directly and `BM=32` won at every point measured.

What is open: that 33-row point is one synthetic 8-expert shape
(`SMALL_BALANCED`'s `integrated balanced high` case), and no real model has been
timed on this part. The `raphael-igpu-radv` snapshot carries
`moe_mmq.bm32_max_avg_rows` at the default.

To decide it: run a real MoE model whose pp512 routing sits near 33 rows per
expert (Qwen3-30B-A3B's 128-expert pool, or a 256-expert model at a deeper
chunk) on `Vulkan1` under `gatr perf`, interleaved, with
`INFR_TUNE=moe_mmq.bm32_max_avg_rows=24` against a raised value, then the
tolerance gate for the tile change; and only then a `raphael-igpu-radv` row
naming the parameter.
