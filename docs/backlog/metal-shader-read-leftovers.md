# Metal shaders and tests: what the 2026-11-12 read left

2026-11-12, updated 2027-01-02.

- **Vulkan's `quant_kv.comp` breaks a ±max tie toward `vmax`** for Q4_0 and
  Q5_0. The CPU, Metal and ggml take the first element of largest magnitude.
  Rare in real activations.
- The MTP head's KV cache is not padded (`mtp/session.rs`), so its last rows
  take a slower exact kernel on Metal.
- `kvquant_newest_key_is_attended` relies on a margin that was estimated, not
  measured, for the lossiest format.
- Not read by any pass: most of `infr-metal/tests/parity/`, and
  `tests/kernel_names.rs`.
- **Three statements about the sign of zero are wrong** (from the review of
  #252; no result is affected). `docs/backends/metal.md` calls all six `DEC16`
  decoders bit-identical to `dequant_block`: for Q4_K and Q6_K that holds for
  the value only, since a negative super-scale can change the sign of a zero.
  The comments on `DEC16_Q4_0` and `DEC16_Q5_0` in `linear_decode.metal` leave
  out a `+0.0` scale with a code below the offset, where the older form gave
  `-0.0`. The comment in `crates/infr-metal/tests/parity/linear.rs` that allows
  `-0.0` against `+0.0` blames negative scales, where the decode matches the CPU
  bit for bit: drop the allowance if the test passes on a Mac without it.
- **`linear_q5k_moe`, `linear_q6k_cmm_id` and `linear_q5k_cmm_id_w` have no
  parity test of their own.** They appear in the routing and device-fact tests
  only, and their decoders are covered through other kernels. By test names,
  `linear_q5k_hmm` and the Q4_K and Q6_K `_rt` kernels seem to have none either.
