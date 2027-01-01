# `moe_mmq.bm32_max_avg_rows = 0` still picks `BM=32` on the int8 coopmat route

2027-01-01.

The parameter's off switch is part of what it documents: `moe_mmq`'s
`bm32_max_avg_rows` entry in `crates/infr-vulkan/src/tuning/families/moe.rs`
says `0` disables the `BM=32` tile unqualified, while
`docs/kernel-tuning/moe.md` qualifies it to the mmq family and points here.
`moe_mmq_tile_choice` (`crates/infr-vulkan/src/recorder/choose_expert.rs`)
honours it with `moe_mmq_bm32_max_avg_rows > 0 && avg_rows <= ...`.

`Recorder::matmul_i8cm_kq_experts`
(`crates/infr-vulkan/src/recorder/matmul_experts.rs`) computes
`avg_rows <= tuning.moe_mmq_bm32_max_avg_rows` without the `> 0` guard, so with
the parameter set to `0` that route still selects `BM=32` whenever
`avg_rows == 0` — decode shapes where `rows * n_used < n_expert` and the integer
mean `moe_mmq_avg_rows` rounds down to zero. Every other `avg_rows` gives
`BM=64`, so the false documentation bites only in that band.

Pre-existing, found by review of the 2027-01-01 expert-tile slice and not
introduced by it. To fix: add the `> 0` test at that call site, or lift the
choice into one helper both routes call so a single rule covers the mmq and int8
coopmat routes, and test it with the parameter at `0` on a shape whose
`avg_rows` is `0`.
