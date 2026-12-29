# The cache-aware decode ladder's cells owed

2026-12-02.

**Kind:** measurements owed by other machines and a slow local cell, left by the
cache-aware decode grouping (the closed LLC-sizing work, "S2, as built";
`docs/perf/vulkan-decode.md`, "Cache-aware decode grouping").

`attn_split.decode_gqa_heads` defaults to `2` across all devices (promoted from
`auto` on 2026-12-05 after a bit-identical cross-tier win); `auto` selects the
built-in ladder `1@0;2@1;4@4` over a layer's K and V bytes against
`device.llc_bytes`, with the G=4 step at four caches (`DECODE_GQA_G4_AT_LLC`),
so testing `auto` on any device requires
`INFR_TUNE=attn_split.decode_gqa_heads=auto`. The RX 7900 XTX, RX 9060 XT RADV,
Intel Xe1 ANV, NVIDIA MX550 and the Raphael iGPU at depth 0 are measured (the
Xe1 and MX550 cells of 2026-12-10, which ship the `1@0;2@1` rows
`intel-xe-lp-anv-integrated-decode-gqa-ladder` and
`nvidia-mx550-decode-gqa-ladder`, are in `docs/perf/devices/xe1-anv.md` and
`docs/perf/devices/mx550.md`). Owed:

- **Raphael iGPU at d32768.** Not measured: one `-r 1` `auto` run did not finish
  inside 30 minutes on the Windows box. The depth-0 cells are level between 1
  and 2 (19.5 t/s for Qwen3-1.7B, 3.2–3.4 for Qwen3-8B across the run's spread),
  so the staircase's first step is right there; the deep cells are still
  unknown. Fixed G=2's d8192 profile there already shows the gain on Qwen3-8B
  (4.1 to 2.7 ms a layer; one d8192 run takes 14 minutes). A smaller model or a
  shorter `-n` would make it finish.
- **Ignored probe/bench tests record a decode attention without settling the
  figure.** `kernel_precision/attention/decode.rs` (both recorders),
  `attn_ktile_probe.rs`, `gemm_bench.rs` and `kv_q8_roundtrip.rs` call
  `attn_kv_split*` / `attn_live_prologue` without `let _ = be.llc();` first
  (read in the code: none of the four calls `llc()`; `decode.rs` on 2026-12-27,
  the others on 2026-12-13). Where a ladder value is in force with no kept
  figure or row (`INFR_TUNE=attn_split.decode_gqa_heads=auto`, or the built-in
  `"1@0;2@1"` rows on Intel Xe1 ANV and NVIDIA MX550, which have no
  `device.llc_bytes` row), the figure is settled, and so swept, inside the open
  recording, charging the sweep to it and skewing a timing probe; `decode.rs`
  and `gemm_bench.rs` pin fixed integer values so they bypass `be.llc()`
  regardless. The production path settles in `execute`/`execute_chain`
  (`settle_llc_for_decode` in `adapter/exec.rs`); the fix is to settle before
  recording, as `attn_split_host`, `kv_addr_parity` and `attn_dsplit_probe.rs`
  already do.
- **`execute_chain`'s ladder-band decline is untested.** The ignored GPU test
  `a_grouped_decode_tape_records_one_decision_per_op_and_re_records_across_a_band`
  covers the per-token `execute` re-record; the chain branch (`execute_chain`'s
  `stale_gqa` → `Ok(None)`) has no test, and the new test ran on the RX 7900 XTX
  only, not the Raphael.
- **The ladder as a shared mechanism.** `attn_nc_fa.gqa_heads` (still a fixed
  `Set(&[1, 2, 4])` default of 2, no ladder) is the named next adopter (prefill;
  the prefix length and layer dims are known before recording, and a prefill
  forward has no replay tape to re-record). Wiring it is the proof that the
  mechanism is generic, and then the decode chunk and the GEMM split-K picks can
  follow ([tunable-kernels](../plan/tunable-kernels.md) §3.7).
