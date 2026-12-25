# The wide Q8 rmsnorm fusion changes `y` bits below `rmsnorm.wide_min_dim`

2026-12-26. Open: with default tuning, `rmsnorm.fuse_q8` (default true) turns
`Op::RmsNorm` + `Op::QuantQ8` into `rmsnorm_q8`, which picks the wide
`rmsnorm_wide_q8` build for `rows == 1`, `dim > 256`, `dim % 4 == 0`
(`recorder/norm.rs`). Below `rmsnorm.wide_min_dim` (default 2048) the unfused
`rmsnorm` runs the narrow build, whose pass-1 sum is scalar, while the wide Q8
build sums vec4 chunks with `dot(v, v)`; the two differ in the last bits of
`y`, so turning the fusion on or off changes `y` bits below
`rmsnorm.wide_min_dim`. The adapter fuses one-row norms only up to
`rmsnorm.fuse_q8_max_dim` (default 1024), so by default the range is 288 to
1024; from there to 2047 it needs that limit raised, or a direct
`rec.rmsnorm_q8` call (as the 1536 probe did). The changelog's "bit-identical
to separate `rmsnorm` + `quant_q8`" holds only where the unfused route also
takes the wide build (`dim >= 2048`).

Measured on the Arc A750 (Mesa ANV 26.3.3), default tuning, fused
`rmsnorm_q8` against unfused `rmsnorm` + `quant_q8`, rows 1, with the
`rmsnorm_q8_parity` inputs: dim 512, 477 of 512 `y` elements differ, max abs
1.43e-6; dim 1536 (above the default `rmsnorm.fuse_q8_max_dim` 1024, reached by
a direct `rec.rmsnorm_q8` call), 1299 of 1536 differ, max abs 3.81e-6; `qa`,
`dact` and `sact` identical in both; dim 2048 and 4096 identical (the unfused
route takes `rmsnorm_wide` there). With the `add_rmsnorm_parity` inputs, dim 512
and 1024 matched and dim 1536 differed (1030 of 1536, max abs 2.38e-7).

What it would take: either gate the wide Q8 build on
`dim >= rmsnorm.wide_min_dim` so the fused and unfused routes use the same sum
order below it, or state the limit in the changelog and the shader header. The
parity tests pin `rmsnorm.wide_min_dim` to 1024 and compare against the wide
reference at dims >= 1024; `rmsnorm_q8_in_place_matches_out_of_place_bit_for_bit`
compares the wide build with itself at 288, 512, 768 and 1024.

Evidence: temporary probe test, 2026-12-26 (not committed);
`recorder/norm.rs`'s `rmsnorm_q8` wide gate; `rmsnorm.comp`'s pass-1 vec4 dot;
`rmsnorm.wide_min_dim` default 2048 and `rmsnorm.fuse_q8_max_dim` default 1024
(`tuning/families/norms.rs`).
