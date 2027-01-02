# Optimize the Vulkan and Metal kernels for every Bonsai format

2026-12-06.

Owner request.

**Kind:** GPU performance; queued after
[`bonsai-fork-parity`](bonsai-fork-parity.md). Covers the same formats as
[`bonsai-cpu-speed`](bonsai-cpu-speed.md), on every device we have: the RX 7900
XTX and the Raphael iGPU here (AMD Windows driver), plus Xe1 / MX550 / RDNA4
through the other sessions.

- **Open for `Q2_0`:** Raphael `Bonsai-1.7B` `pp2@8k` / `pp8@8k` / `tg`, testing
  the 1-warp `Q2_0` GEMV `706a435c` on Raphael, and Xe1 / MX550 short turns and
  `tg128@d0`
  ([`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md#slice-17--bonsai-short-turns--mx550-b17-decode-xe1-b17-pp2pp4pp8d0--11-to--33-mx550-b17-tg128--06),
  [`mx550-16-row-turns`](mx550-16-row-turns.md)).
- **Gaps on the RX 9060 XT (AMD Windows, `e154a719` against fork `ba8becb`,
  2026-12-22), biggest first; owner of the work: infr-windows-9060xt.**
  - The `PTQ1_0` and `Q1_0` figures here predate their int8 tiers
    (`docs/models/bonsai.md`), so re-measure them against the fork.
  - **`PTQ1_0` decode and short turns:** tg128 54.4 / 332 t/s (0.164), pp2 39.2
    / 492 (0.080), measured also before the run decode. With it, `pp512` is
    0.854 of the fork at d16k and 0.688 at d32k
    ([what infr gained](../perf/devices/rx9060xt-amdwin.md)).
  - **Prefill, `Q2_0` / `PQ2_0`:** 0.37 to 0.64 from pp512 up; warp builds and
    MX550 16-row turns are tracked in
    [`q2-warp-prefill-gemm`](q2-warp-prefill-gemm.md) and
    [`mx550-16-row-turns`](mx550-16-row-turns.md) (at d16k the plain tile is
    only 55% on 2-2B, so the warp tile alone cannot close that cell).
  - **`Q1_0`, everything:** pp512 616 / 9479 (0.065), pp2 13.0 / 520 (0.025),
    tg128 114 / 340 (0.334) on 1.7B, all measured before the run decode
    (`dqblk`). With it, `pp512@d16k` is 0.693 of the fork
    ([A/B](../perf/devices/rx9060xt-amdwin.md)).
  - **Order, after the re-measure:** measure the `Q2_0` / `PQ2_0` warp builds
    and give them a row ([`q2-warp-prefill-gemm`](q2-warp-prefill-gemm.md)),
    then the same for the `PTQ1_0`, `Q1_0` and `PQ1_0` warp builds, which exist
    since 2026-12-29 and are on by row for RDNA3 RADV only.
- **Gaps on the RX 7900 XTX (RADV)**, in the lagging table of
  `docs/perf/devices/rx7900xtx-radv.md`:
  - `native_gemm_warp` tiles (plus `_res` residual builds) landed 2026-12-29 for
    `Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0` and enabled for `Q2_0`/`PQ2_0` via
    `radv-rdna3-q2-warp`, lifting `pp512@d0` 2.19×–2.68× on RX 7900 XTX; re-run
    the full `rx7900xtx-radv` sweep to refresh the device page, and finish
    cross-hardware tolerance and `infr compare` ABBA sweeps for
    `Ternary-Bonsai-2.5-27B-GGUF` (plus `Xe1` / `MX550` ABBA benchmarks for the
    new `mmq_wide` formats).
  - **`Q2_0` and `PQ2_0` also** lag in long replies at 16k and 32k and in `pp2`
    to `pp8` at d0 (run 6); `tg128@d0` and `tg64@d4k` were lifted `+4.9%` to
    `+16.5%` across `Q2_0`/`PQ2_0`/`PTQ1_0`/`Q1_0` by `radv-rdna3-mmv-q2-warp`
    (`mmv_mw.q2_warp = "nr2"`) plus the `sum_a` unsigned-unpack and `-DK16`
    64-elem/lane `native_mmv_q2_warp` optimizations (2026-12-30, figures in
    `docs/perf/vulkan-decode.md`).
- **New formats:** each new format's first Vulkan / Metal kernel lands correct
  first (tolerance rows), then is tuned against the fork's Vulkan build, with
  any new shape or threshold exposed through `crates/infr-vulkan/src/tuning/`.
- **`PQ2_0` on an int8 cooperative-matrix GPU:** measured on RX 7900 XTX RADV
  (2026-12-30, ABBA `-p 512 -n 0 -r 3`): `native_gemm_i8cm_pq2_0_{l,m}` loses to
  `native_gemm_warp_pq2_0` on both `Ternary-Bonsai-2-2B-PQ2_0` (`14,628.7` vs
  `13,409.6 t/s`, `−8.3%`) and `Ternary-Bonsai-2.5-27B-PQ2_0` (`1,150.4` vs
  `1,000.4 t/s`, `−13.0%`), so `gemm_i8cm_kq.enabled` stays off on RDNA3 RADV;
  RX 9060 XT remains unmeasured.
- **Prioritized remaining GPU slices (audited 2026-12-10):**
  - **Slice B (`Q2_0`/`PQ2_0` short turns + 1-warp decode cleanup):** remaining
    open item after landing `sum_a` unsigned unpack (`nr2`, `+0.8%` to `+1.5%`)
    and 1-lane-per-64-elem `NW4` under `-DK16` (`k16_nr1`, `+1.9%` to `+3.1%`;
    full 64-elem under `nr2` regressed `−6.5%` on `2-2B-Q2_0` from VGPR
    pressure, recorded in `docs/perf/vulkan-decode.md`): per-dtype
    `m16_wide_out_f_max` (for MX550 `+9%`).
  - **The `Q1_0` / `PQ1_0` / `TQ1_0` / `PTQ1_0` int8 tiers** are built; `Int8`
    tolerance rows are not measured for them.
- Measure shallow and deep cells (16k and 32k) on Raphael under RADV, raw `t/s`
  beside every ratio.
