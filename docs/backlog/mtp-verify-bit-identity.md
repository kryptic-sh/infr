# What keeps an MTP verify batch off the decode step's bits

2026-12-14.

**Tag:** vulkan · mtp · correctness

MTP is now enabled (`infr_llama::mtp::mtp_enabled()` returns `true`), with
greedy identity preserved by tight-margin `m = 1` re-verification
(`run_m1_reverify`, `docs/models/mtp.md`). Related: the bullet on MTP verify on
a MoE model with `mmv_mw.moe_float` in
[`moe-switch-decisions-queued`](moe-switch-decisions-queued.md). Keeping a
verify batch below `SPLIT_K_END_ROWS` rows off flash, nc_fa and the rows-batched
tier (`flash_prefill_admits`, `nc_fa_admits`, `batched_attn_ok`) is done, see
`docs/models/mtp.md`, "How infr runs it". What is left for strict bit-identity
without `m = 1` re-verify:

- **Gap, no deep end-to-end test:** `mtp_spec_matches_target_only_greedy`
  (`crates/infr-llama/tests/cpu_backend/mtp.rs`) never reaches 8192 keys, so it
  exercises none of those guards. Nothing runs MTP against plain greedy at
  depth.
- **The prime's last row and short suffixes:** plain generation feeds the last
  prompt token, and a suffix too short to batch, through the decode replay plan
  where the backend has one, while the MTP prime reads `h` and so builds a
  static graph for each. Not compared on a device.
- **Not fixed, can still break bit-identity** (reviewer's findings, not
  confirmed on a device): with a Q8 KV cache, decode reads Q8 natively while a
  verify batch dequantizes it to f16 first; and the chunk shape differs, since
  decode under replay uses `baked_min_chunk` with a live chunk while verify uses
  `static_chunk`.
- **MoE verify `rows > 1` now uses `native_mmv_id_multi`:** a resident or paged
  `Op::MoeFfn` verify batch on a covered format takes the int8 multi-row id-GEMV
  when `caps.i8_dot && moe.int8_experts`, while decode (`rows == 1`) stays on
  the float id-GEMV, so that pair carries the decode/verify bit-identity gap.

[prompt-lookup-speculation](../plan/prompt-lookup-speculation.md) asks the same
question for its checks at depth.
