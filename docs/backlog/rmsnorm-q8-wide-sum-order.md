# The wide Q8 rmsnorm fusion changes `y` bits below `rmsnorm.wide_min_dim`

2026-12-26. Open: with default tuning, `rmsnorm.fuse_q8` turns `Op::RmsNorm` +
`Op::QuantQ8` into `rmsnorm_q8`, which picks the wide `rmsnorm_wide_q8` build
for `rows == 1`, `dim > 256`, `dim % 4 == 0` (`recorder/norm.rs`), while below
`rmsnorm.wide_min_dim` the unfused `rmsnorm` runs the narrow build. Pass 1 adds
the squares in another order in the two (scalar per thread in the narrow build,
`dot(v, v)` over vec4 chunks on four times the threads in the wide one), so
turning the fusion on or off changes the last bits of `y`. The adapter fuses
one-row norms only up to `rmsnorm.fuse_q8_max_dim`; `add_rmsnorm_q8` picks its
wide build the same way.

The `precise` on `tot / dim + eps` does not change this: it is the sum, not that
line. Over 64 seeds of `rmsnorm_q8_parity`'s inputs at dims 288, 512, 768 and
1024, default tuning, `rmsnorm_q8` against `rmsnorm` differed in `y` on the
MX550 (driver 620.85.02) on 12, 29, 32 and 28 seeds, at most 1.5e-5 absolute,
with the same element counts before and after `precise`.

Measured before `precise` on the Arc A750 (Mesa ANV 26.3.3): `rmsnorm_q8`
differed from `rmsnorm` at dim 512, and at 1536 through a direct
`rec.rmsnorm_q8` call above `rmsnorm.fuse_q8_max_dim`, and matched at 2048
and 4096. With the `add_rmsnorm_parity` inputs, 512 and 1024 matched and 1536
differed.

It can move a deep verdict: Qwen3-0.6B int8 at 16k on the Raphael iGPU
([`igpu-deep-int8-one-position`](igpu-deep-int8-one-position.md)).

What it would take, neither free and neither measured for speed:

- Gate the wide Q8 builds on `dim >= rmsnorm.wide_min_dim`, which gives up the
  wide fused build at the widths below it.
- Or give the narrow and wide builds one sum order, which changes the bits of
  every narrow-build norm, prefill included, or the loads of the wide build.
