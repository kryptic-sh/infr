# What keeps an MTP verify batch off the decode step's bits

2026-12-14.

**Tag:** vulkan · mtp · correctness

MTP is parked (`infr_llama::mtp::mtp_enabled` returns false, as it did at
v0.7.0), so no shipped CLI or server build reaches this. Related entries: plan
39 S17 (MTP on Metal), and the bullet on MTP verify on a MoE model with
`mmv_mw.moe_float` in
[`moe-switch-decisions-queued`](moe-switch-decisions-queued.md), the same
decode/verify bit-identity class on the Linear side. When MTP is revisited, a
verify batch (`Graph::mtp_verify`) has to score its rows as the decode step
does. Keeping a batch below `SPLIT_K_END_ROWS` rows off flash, nc_fa and the
rows-batched tier (`flash_prefill_admits`, `nc_fa_admits`, `batched_attn_ok`) is
done, see `docs/models/mtp.md`, "How infr runs it". What is left:

- **Left as it was, by design:** a verify batch of `SPLIT_K_END_ROWS` rows or
  more (the MTP prime, one un-chunked verify over the whole prompt) still takes
  flash or non-FA, and differs from decode there. The decode floor serves only
  the rows `split_ok` takes, and non-FA's score scratch grows with the square of
  the prompt.
- **Gap, no end-to-end test:** `mtp_spec_matches_target_only_greedy`
  (`crates/infr-llama/tests/cpu_backend/mtp.rs`) never reaches 8192 keys, so it
  exercises none of those guards, and it already fails at shallow depth on int8
  decode noise (its own doc). Nothing runs MTP against plain greedy at depth.
- **Not fixed, can still break bit-identity** (reviewer's findings, not
  confirmed on a device): with a Q8 KV cache, decode reads Q8 natively while a
  verify batch dequantizes it to f16 first; and the chunk shape differs, since
  decode under replay uses `baked_min_chunk` with a live chunk while verify uses
  `static_chunk`.
- **MoE verify `rows > 1` now uses `native_mmv_id_multi`:** a resident Q4_K
  `Op::MoeFfn` verify batch takes the int8 multi-row id-GEMV when
  `caps.i8_dot && moe.int8_experts`, while decode (`rows == 1`) stays on the
  float id-GEMV, so that pair carries the decode/verify bit-identity gap.
