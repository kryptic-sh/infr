# Two bounds assume round-to-nearest

2026-12-24.

**Tag:** vulkan · precision tests

`Bounded::mul` and `Bounded::add` allow half an ulp, but without a declared
rounding mode a conforming device may return either neighbour, up to twice that.
The `mul_vec`, `scale`, `add`, `add_bias`, `embed_gather_f16` and
`embed_gather_bf16` cases are exposed. No device was seen failing.

- **What it takes.** Derive those bounds for either neighbour, not a wider
  factor.
