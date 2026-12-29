# Metal has no tolerance rows or gate

2026-12-29.

**Tag:** metal · tests · tolerance

Metal has no rows in `TABLE`
(`crates/infr-llama/src/tolerance/table/table_rows.rs`) and no CI tolerance gate
yet: covered by [metal-parity-through-ci](../plan/metal-parity-through-ci.md)
(S2 whole-model arm for dense models, S8 precision report and shadow sweep on a
Mac, S9 `Op::MoeRoute`, and open question 1 on whether Metal gets its own rows
or uses Vulkan's `Float` and `KvQ8` rows).

- `measure_metal_tolerance` (`crates/infr-llama/tests/support/metal.rs`)
  measures the models of `INFR_TOL_MODELS` with an `f16` and a `q8_0` KV cache
  against the CPU reference with the same cache, skipping `q8_0` where the run
  kept `f16` and deep prompts without host memory:

  ```bash
  INFR_TOL_MODELS=qwen3-0.6b cargo nextest run -p infr-llama --release \
    --test gpu_tolerance --run-ignored all --no-capture \
    -E 'test(=metal::measure_metal_tolerance)'
  ```

- For routed-expert models, `Op::MoeRoute` is missing on Metal and refused by
  name until [metal-parity-through-ci](../plan/metal-parity-through-ci.md) S9.

- One Mac's `q8_0` figures are in
  [`docs/backends/metal.md`](../backends/metal.md#quantized-kv-caches-infr_kv_type_k--infr_kv_type_v).
