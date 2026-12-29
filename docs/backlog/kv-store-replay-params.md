# Quantized KV store kernels lack `-DUSE_PARAMS` replay and BDA parity

2026-12-30.

**Tag:** vulkan · kv · replay

Quantized KV write kernels (`quant_kv.comp` and `store_kv_dense.comp`) lack
`-DUSE_PARAMS` record-once decode replay and BDA parity (remaining from S10 of
the retired shader guidelines rollout).

- Add `-DUSE_PARAMS` parameter-buffer support and BDA address parity to
  `quant_kv.comp` and `store_kv_dense.comp` so quantized KV writes participate
  in record-once replay without falling back to static per-token recording.
- Verify output bit-identity against the static write paths across supported
  quantized KV formats.
