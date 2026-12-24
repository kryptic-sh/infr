# Metal shaders and tests: what the 2026-11-12 read left

2026-11-12.

- **Vulkan's `quant_kv.comp` breaks a ±max tie toward `vmax`** for Q4_0 and
  Q5_0. The CPU, Metal and ggml take the first element of largest magnitude.
  Rare in real activations.
- The MTP head's KV cache is not padded (`mtp/session.rs`), so its last rows
  take a slower exact kernel on Metal. MTP is parked.
- `kvquant_newest_key_is_attended` relies on a margin that was estimated, not
  measured, for the lossiest format.
- Not read by any pass: most of `infr-metal/tests/parity/`, and
  `tests/kernel_names.rs`.
