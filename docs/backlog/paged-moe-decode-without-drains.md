# Paged MoE decode: no queue drain per layer, and replay

2026-11-14.

When every expert fits, the pager is dropped and decode replays. While a pager
stays, two costs are left (RX 7900 XTX, `docs/internals/disk-streaming.md`):

- **ABBA sweep for `moe.paged_decode_handoff` before flipping the default.** The
  zero-drain speculative GPU-LUT handoff (`paged_handoff.rs`,
  `docs/kernel-tuning/moe.md`) is now implemented behind opt-in
  `moe.paged_decode_handoff = false` for dense F16/F32/BF16 and planar `Q8_0` KV
  snapshots (verified in
  `paged_moe_decode_handoff_full_hit_and_forced_miss_match_execute_static` and
  `paged_moe_decode_handoff_q8_0_kv_full_hit_and_forced_miss_match_execute_static`).
  Run `infr compare` ABBA under `gatr perf` across discrete/iGPU cards
  (alongside real-file `gpu_tolerance` on paged `gpt-oss-20b` and ABBA checks
  for opt-in `kv.inline_decode` and `attn_flash.dequant`) before flipping the
  default from `false`.
- **Re-recording each token when nothing moved**, 3 to 5% (176.8 and 177.9
  against 186.4 and 184.4 t/s). Needs a residency epoch on `MoePagerSession`
  like `DensePagerSession::placement_epoch`; the group touches must still run
  each token. Check first how often a session stays paged with all layers
  resident now that `retire_pager` exists: this may be worth nothing.
