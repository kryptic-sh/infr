# Measure `rmsnorm.fuse_q8_wide_min_rows` on the other cards

2026-12-27.

A norm row wider than `rmsnorm.fuse_q8_max_dim` is quantized in the norm's own
dispatch only from `rmsnorm.fuse_q8_wide_min_rows` rows on. Its default was
measured on the RX 7900 XTX under RADV alone (`docs/kernel-tuning.md`,
`rmsnorm.fuse_q8*`). Rows 17 to 31 and above 64 were not measured there either.

What it takes: on each other card, `infr bench <model> -n 0 -p <rows>`, one run
for each of 2, 4, 8, 16, 32 and 64, on a model with norm rows wider than the
width limit, `rmsnorm.fuse_q8` on against off, the arms alternated. Where a card
wins from another row count, give it a row in `table.toml`.
