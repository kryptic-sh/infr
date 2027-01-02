# Beat llama.cpp across remaining Xe1 & MX550 shapes

2026-12-06.

**Kind:** Vulkan kernel + tuning optimization campaign for Intel Xe1 iGPU
(`Vulkan0`, Mesa ANV 26.3.1) and NVIDIA GeForce MX550 (`Vulkan1`, driver
620.85.02), closing every remaining loss cell vs `llama.cpp`: the Lagging tables
of `docs/perf/devices/{xe1-anv,mx550}.md`. The MX550's older figures, against
`d8c5a344f`, are in `docs/perf/devices/mx550.md` at `357517f72`. The Raphael
RADV `min_head_rows` figures are in `docs/kernel-tuning/attention.md`
(`attn_nc_fa.min_head_rows`) and the S2a post-load fit measurements are in
`docs/kernel-tuning/device-memory-submit.md` (`memory.post_kv_reserve_mib`).

## Open

- **`attn_nc_fa.min_head_rows`, Raphael iGPU under the AMD Windows driver is not
  measured.** Under RADV it is; the generic default `24` is what Windows takes.
  Owed: the cells and command the rows
  `intel-xe-lp-anv-integrated-nc-fa-head-rows` and
  `nvidia-mx550-nc-fa-head-rows` record, with `min_head_rows={1,16,24,32}`, 3
  interleaved rounds under `gatr perf`. Add a row for that class if `24` loses.
- **Only one-KV-head shapes were measured** (`gemma-3-1b-it`). Models with 2 KV
  heads cross the default floor `24` at 12 rows and 3-head ones at 8 rows; none
  was benchmarked.
- **MX550 `load@4k` (now `pp4k@d0`) attention gap.** Last compared at -16%
  against `llama.cpp` (1,237 vs 1,479 t/s; `docs/perf/devices/mx550.md` at
  `357517f72`, Run 4). The 2026-12-28 sweep's cell is in the slow mode, so not
  compared: its fastest reps, infr / `llama.cpp`, read 1,377 / 1,408 (and
  `gemma-3-1b-it` `pp8k@d0` 1,876 / 1,601), a hint only. Left: a comparable
  `pp4k@d0` figure and, if the gap stays, the `attn_nc_fa_hd128_g2` op profile.
  Further options, each needing tolerance rows first: a subgroup variant of
  `attn_nc_fa`, and f16 math.
- **`attn_nc_fa.comp` levers `e3157fa9` did not ship** (the diagnosis is in
  `docs/kernel-tuning/attention.md`, `attn_nc_fa.rows`): `BN = 32` (about 22.4
  KB shared, 2 WGs/SM on the MX550, a figure from before `e3157fa9`, which cut
  the hd=128 BM=32 tile to 27,520 bytes; `BN` is still `64u` in
  `attn_nc_fa.comp`), 4–5 barriers per block instead of 15 (also a
  pre-`e3157fa9` figure), and higher `4×4`/`4×8` register blocking. Also the Xe1
  cell `gemma-3-1b-it` `load@16k`, which still loses (-7%,
  `docs/perf/devices/xe1-anv.md`).
- **The post-KV margin lost the ring's padding in S2a.** The re-clamp now has
  `POST_KV_DEVICE_RESERVE` alone; the gemma-4-31B `INFR_MAX_VRAM`-tight re-check
  on the RX 7900 XTX is owed before the reserve is resized
  ([`mx550-vram-reserves`](mx550-vram-reserves.md)).
- **Test mirrors outside the seam still add the whole upload ring:**
  `MOE_UPLOAD_STAGING` in `crates/infr-llama/tests/cpu_backend/main.rs`
  (`resident_run_need`), `OpenedRoom::staging` in
  `crates/infr-llama/tests/support/hostroom.rs` and the resident floor in
  `tests/support/placement_room.rs`. They overstate a run's need by the ring, so
  they skip or pick rooms conservatively.

## Slice 15 follow-ups (the decode row, `docs/perf/devices/mx550.md`, "LM head logits in device memory")

- **One-shot scopes price the decode row even where it is placed direct.**
  `PlacementPins::logits_direct` is set only on a session's own pins
  (`with_decode_logits_of`); `enter_backend_scope`, `PlacementPins::default()`
  scopes and the multi-device wrappers have no `VulkanBackend` to ask, so
  `logits_row_bytes` charges the row there. It errs safe, but two entry points
  can fit the same model differently on the RX 7900 XTX. Fix: carry the choice
  on the `Backend` (a trait method, or the capabilities) so every scope can read
  it.
- **The MTP head and MTP verify paths have no test** that their logits are the
  step's own: no MTP model was in the HF cache on the machine that wrote the
  change. Both read through `HostLogits::read`.
- **Per-call logits outputs still write host memory:** the MTP verify batch, the
  prefill logits tap and the MTP head (`HostLogits::direct`). A device buffer of
  that size is priced by no reserve; bounded device-side staging (a fixed number
  of rows per copy) would give them the decode row's speedup.
- **Multi-device backends keep the direct write:** a tensor, expert or pipeline
  parallel backend's buffers are not plain Vulkan buffers, so
  `infr_vulkan::mapped_device_local` returns `None` and the decode row writes
  host memory on ranks that are discrete Vulkan devices. The pipeline backend's
  `copy_buffer` does not copy across its devices, so the fix there needs the
  copy on the rank that holds the LM head.
- **The DiffusionGemma denoise LM head** still writes its CPU/Metal `Readback`
  `logits_buf` directly (on Vulkan it writes the `sc_ping` pair).
- **`lm_head` grid:** its 75,968 workgroups go out as a 65535×2 grid, leaving
  55,102 idle; an even split in `Recorder::wide_grid` is bit-identical and took
  `lin_vocab_out` from 2.37 to 2.2 ms (one profile, while the host write still
  dominated). Re-measure after the decode-row fix.

## Slice 16 — `attn_partial_mrows.comp` (`Xe1` -11% to -49% before 2026-12-28, when `Qwen3-0.6B` `@d4k` read 0.93x to 1.56x; `MX550` `@d4k` 0.64 to 0.97 where behind)

Evidence: `INFR_PROF_OPS=1` on `Xe1 Q17 pp4@8k`: `attn_partial_mrows_c256_bda`
is 67.6% of GPU time (4.4 ms/layer). `attn_mrows.gqa_heads` and
`attn_mrows.subgroup` are in `docs/kernel-tuning/attention.md`.

- `attn_mrows.gqa_heads` (default 1): the same A/B on other devices, the RX 7900
  XTX under RADV among them; d32768, which was not run; and `gqa_heads` 4 beyond
  the two cards measured.
- Why pp8@d8192 is flat on the Xe1 under `gqa_heads` when pp4 loses most of its
  rate. Whether pp8 takes this tier at all at that depth was not checked.
- `attn_partial` could share heads the same way, bit-identically. At the
  defaults (`attn_mrows.min_rows` 12, `attn_mrows.min_kv` 8192), rows 2-11 at
  depth, and every row count below 64 at shallow kv, take `attn_partial`; a
  device row that lowers `min_rows` to 4 leaves only rows 2-3 there. Decode is
  covered only where `attn_decode`'s `-DGQA_G` builds reach: hd 128 without a
  window (`attn_split.decode_gqa_heads`). Sharing in `attn_partial` would need
  its own parameter, `attn_split.gqa_heads`, over the f16 static hd=128 builds
  (bound and `_bda`). Lowering `attn_mrows.min_rows` so 2-3 rows take the shared
  mrows builds is not worth trying while sharing loses on the measured devices.

## Slice 17 — Bonsai short turns & MX550 `B17` decode (`Xe1 B17 pp2/pp4/pp8@d0` -11% to -33%, `MX550 B17 tg128` -0.6%)

`INFR_PROF_OPS=1` on `Xe1 B17 pp4@d0` and `pp8@d0`: 93.7%–94.0% of GPU time is
in `native_mmv_mrow_q2_0_o4`. Allow `native_mmv_q2_warp_mrow.comp` (built and
verified bit-exact) to serve ordinary `m = 2..8` `Q2_0` prefills under a tuning
gate; see also [`bonsai-gpu-speed`](bonsai-gpu-speed.md) (and
[`mx550-16-row-turns`](mx550-16-row-turns.md)). On the MX550, `B17` is
`tg128@d0` 0.994 (124 / 125 t/s), ahead at `tg64@d4k` and level at `tg256@d4k`
(2026-12-28).

## Slice 18 — Intel Xe1 `pp512` (`-10.5%` to `-33%`) and a full fresh re-sweep

Profile `native_gemm_mmq_wide.comp` `-DACT_LO`
([`gemma3-dp4a-int8-left`](gemma3-dp4a-int8-left.md)) on Intel Xe1 to close the
`pp512` gaps (`Qwen3-0.6B` 0.888x `Q4_K_M`, 0.825x `Q4_0` on 2026-12-28) without
compromising `gemma-3` accuracy; re-sweep the Xe1's other models and update its
page and `docs/perf/results.md`.

The attention part is planned in
[scalar-flash-attention](../plan/scalar-flash-attention.md).
