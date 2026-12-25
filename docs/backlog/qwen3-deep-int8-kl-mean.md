# Qwen3-0.6B's `gpu` Int8 prefill is over the deep `kl_mean` bound at `d32768` `ub5`

2026-12-25.

On the RX 7900 XTX under RADV (Mesa 26.3.3)
(`45d356503 + radv-rdna3-flash-few-rows`), `qwen3-0.6b` (`gpu` Int8) prefill at
`d32768` `ub5` exceeds the `2.4e-3` deep `kl_mean` bound on both the default
route (`2.7163e-3`) and `radv-rdna3-flash-few-rows` (`2.5586e-3`, strictly
better than the default and passing rule (c)).

Evidence (`measure_gpu_tolerance`, `INFR_TOL_REFCACHE=on`): `d32768`
`default_ub` is `1.5085e-5`, and `d16384` `ub4..=ub7` `kl_mean` stays
`<= 8.1222e-4` (worst `8.1222e-4` on the row arm at `ub4`, `8.0010e-4` on
default at `ub7`). The `d32768` `ub5` excess is already present on the default
route, so the row narrows it but does not create it.

What it would take: find which kernel route or accumulation order at `d32768`
`ub5` lifts `kl_mean` past `2.4e-3` on RADV RDNA3 and close the gap.
