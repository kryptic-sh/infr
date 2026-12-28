# Should a quantized KV cache take the per-row `kl_max` floor?

2026-12-13.

The floor (docs/testing/gpu-tolerance/precision-and-op-tap.md, "The per-row
`kl_max` floor") covers the float classes and `Int8` on a float KV cache
(`ShadowClass::takes_order_floor`). `Kv8`, and `Int8` on a quantized KV cache,
take none: their codes flip on rounding boundaries, and no floor was measured on
them. `FP8` has no emulation yet.

No `KV8` cell has a known-defect entry: the last one,
`qwen3-0.6b-kv-q8-float-decode-kl-rdna3`, stopped firing on the RX 7900 XTX and
was removed (`docs/testing/gpu-tolerance/shadow-sweeps.md`, "Entries that did
not fire on `dbc3dd9a1`"). To settle it when a `KV8` cell fails again, measure
the spread of the emulated orders on that cell against what it needs to pass,
with a planted error still failing. If the spread is as wide as the failure it
would excuse, it cannot tell a defect from noise, and the answer is no floor.

A doubt to check with it: ERNIE-Q4's decode is recorded as mixed on the RX 9060
XT under RADV, so the planted ERNIE test may have no pure Int8 phase there and
`demonstrate_shadow`'s `int8 > 0` assertion could go red. Not run.
