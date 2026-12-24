# Optimize the Vulkan and Metal kernels for every Bonsai format

2026-12-06.

Owner request.

**Kind:** GPU performance; queued after
[`bonsai-fork-parity`](bonsai-fork-parity.md). Covers the same formats as
[`bonsai-cpu-speed`](bonsai-cpu-speed.md), on every device we have: the RX 7900
XTX and the Raphael iGPU here (AMD Windows driver), plus Xe1 / MX550 / RDNA4
through the other sessions.

- **Open for `Q2_0`:** Raphael `Bonsai-1.7B` `pp2@8k` / `pp8@8k` / `tg`, and
  testing the 1-warp `Q2_0` GEMV `706a435c` on Raphael; and
  [`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md) Slice 17 (Bonsai short turns
  on Xe1, MX550 `tg128`, the remaining ~2%).
- **Gaps on the RX 9060 XT (AMD Windows, `e154a719` against fork `ba8becb`,
  2026-12-22), biggest first; owner of the work: infr-windows-9060xt.**
  - **`PTQ1_0` decode and short turns:** tg128 54.4 / 332 t/s (0.164), pp2 39.2
    / 492 (0.080), measured before the run decode: re-measure against the fork.
    With it, `pp512` is 0.854 of the fork at d16k and 0.688 at d32k
    ([what infr gained](../perf/devices/rx9060xt-amdwin.md)). It runs the float
    `native_ptq1_0`, 28 us a dispatch (profiled) where `Q2_0`'s int8 kernel
    takes 19. `Q1_0` runs the same way. Slice E below.
  - **Prefill, `Q2_0` / `PQ2_0`:** 0.37 to 0.64 from pp512 up. The plain
    `native_gemm_*` tile is 79% (2-2B) to 89% (1.7B) of pp512's device time;
    `native_gemm_warp.comp` has no Bonsai build. At d16k it is only 55% on 2-2B,
    so the warp tile alone cannot close that cell.
  - **`Q1_0`, everything:** pp512 616 / 9479 (0.065), pp2 13.0 / 520 (0.025),
    tg128 114 / 340 (0.334) on 1.7B, all measured before the run decode
    (`dqblk`): re-measure against the fork. With it, `pp512@d16k` is 0.693 of
    the fork ([A/B](../perf/devices/rx9060xt-amdwin.md)).
  - **Order:** Slice E for `PTQ1_0`; Slice E for `Q1_0` / `PQ1_0`; warp builds
    for `Q2_0` / `PQ2_0`; warp builds for `PTQ1_0`, then `Q1_0` / `PQ1_0`.
- **Gaps on the RX 7900 XTX (RADV, `6101a09f` against fork `ba8becb`,
  [`devices/rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md), run 6).**
  Its `PTQ1_0` and `Q1_0` figures predate the run decode. The same order as
  above fits:
  - **`PTQ1_0`:** 0.10 to 0.15 on pp2 to pp8 at d0, 0.29 to 0.36 on decode, 0.38
    to 0.62 on prefill from pp512 up.
  - **`Q1_0`:** 0.14 to 0.35 on pp2 to pp16 at d0, 0.40 on pp512 and tg128.
  - **Prefill of `Q2_0`, `PQ2_0` and `Q2_0_g64` at d0:** 0.46 to 0.50 on pp512.
    At depth the short turns are ahead of the fork (1.03 to 4.05).
- **`infr compare` prints no quant for `PTQ1_0` and `PQ2_0`:** the model name
  keeps the suffix and the `Quant` column reads `-`.
- **New formats:** each new format's first Vulkan / Metal kernel lands correct
  first (tolerance rows), then is tuned against the fork's Vulkan build, with
  any new shape or threshold exposed through `crates/infr-vulkan/src/tuning/`.
- **Slice A — `PQ2_0` full int8 `dp4a` Vulkan tier (DONE, 2026-12-10):**
  parameterized all 6 int8 shaders (`native_mmv_q2_warp`,
  `native_mmv_q2_warp_mrow`, `native_mmv_mrow`, `native_gemm_mmq_q2_0`,
  `native_gemm_mmq_wide`, `kq_stage.glsl` / `native_gemm_i8cm_kq`) on
  `-DQ2_0_QK=128u`, added all 29 `pq2_0` stems, added `DType::Pq2_0` to
  `MOE_MMQ_DTYPES` / `MOE_MMQ_PAGED_DTYPES` / `MMV_MW_DTYPES`
  (`mmv_mw.decode_int8@pq2_0 = true`), added `Int8` + `KvQ8` tolerance rows for
  `Ternary-Bonsai-2-2B-PQ2_0.gguf`, and verified parity, `kernel_precision`, and
  `gpu_seam_tolerance_bonsai2_pq2_0` on both Intel Xe1 (`Vulkan0`) and NVIDIA
  MX550 (`Vulkan1`). Measured under `gatr perf` (2026-12-10,
  `Ternary-Bonsai-2-2B-PQ2_0.gguf`, alternated int8 default vs
  `kernels.vulkan.i8_dot=false`, raw `t/s`, see `docs/perf/devices/xe1-anv.md`
  and `docs/perf/devices/mx550.md`):
  - Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV, `ubatch 256`): `pp512`
    `15.30 → 366.19` (`23.9×`), `pp2048` `16.30 → 376.13` (`23.1×`), `tg128`
    `8.43 → 28.32 t/s` (`3.36×`, `decode_int8@pq2_0=false` `8.53`).
  - NVIDIA MX550 (`Vulkan1`, driver 620.85.02, `ubatch 1024`): `pp512`
    `9.89 → 1156.46` (`116.9×`), `pp2048` `9.89 → 1104.53` (`111.7×`), `tg128`
    `7.12 → 111.11 t/s` (`15.6×`, `decode_int8@pq2_0=false` `7.06`, +3.1% over
    same-binary `Q2_0` `107.82 t/s`).
  - Remaining for `PQ2_0`: measure `native_gemm_i8cm_pq2_0_{l,m}` on an int8
    coopmat GPU (RX 7900 XTX / RX 9060 XT).
- **Prioritized remaining GPU slices (audited 2026-12-10):**
  - **Slice B (`Q2_0`/`PQ2_0` short turns + 1-warp decode cleanup):** remaining
    open items after reverting the conditional BDA load / `-DNO_SHARED` and
    `mmv_mrow.q2_warp_max_m` experiments (measurements in
    `docs/perf/playbook.md`, "Reverted `Q2_0`/`PQ2_0` decode and small-m prefill
    experiments"): per-dtype `m16_wide_out_f_max` (for MX550 `+9%`), and a full
    1-lane-per-64-elem block refactor of `native_mmv_q2_warp.comp` only if it
    avoids conditional loads (plus optional precomputed `sum_a` for `NR >= 2`).
  - **Slice C (64×64 `mmq_q2_0` SWAR):** vectorize 64×64
    `native_gemm_mmq_q2_0.comp` for `m = 17..64` (SWAR unpack replacing
    byte-at-a-time `rb()`).
  - **Slice D (`Bonsai-2`/`2.5` `qwen35` graph & recurrent ops):** fold
    `gdn_v_grouped` `[hd, nk, rep] -> [hd, rep, nk]` permutation into
    `hadamard.comp` (eliminating 2,304 `Op::CopyStrided` dispatches/fwd on
    `Ternary-Bonsai-2.5-27B`), add `HAD_S = {512, 1024}` builds (currently
    forces 16 KiB `HAD_S = 4096`) + `subgroupShuffleXor` inner stages (cut 9
    barriers → 4–5) + fused `hadamard_quant_q8` (-96 dispatches/token on
    `Bonsai-2-2B`), and add a 0-LDS 0-barrier single-warp register-resident
    `deltanet_decode` kernel for `rows == 1`.
  - **Slice E (`PTQ1_0` & `Q1_0`/`PQ1_0` int8 `dp4a` Vulkan tiers):** SWAR
    base-3 unpack (even/odd byte `u32 * 3u`) → `dp4a` for 4-byte-aligned
    `PTQ1_0` (`28 B/128 elems`) + `TQ1_0`, and 5-op SWAR sign unpack → `dp4a`
    for 1-bit `Q1_0`/`PQ1_0`, and measured `Int8` tolerance rows.
- **`PTQ1_0` (`docs/models/bonsai.md` S4, 2026-12-06) has the kernels `TQ1_0`
  has and no more:** the dense GEMV (`native_ptq1_0`), coopmat GEMM, the expert
  GEMVs and the embedding gather, all `native_decode.glsl`'s `TQ1_0` decode at
  `TQ1_0_QK = 128`, and on Metal `DEC16_TQ1_0_CODEC` at 128. No multi-row GEMV
  and no int8 tier exists for either format.
- **`Q1_0` and `PQ1_0` (`docs/models/bonsai.md` S5, 2026-12-06) have only the
  float decode:** the dense GEMV, coopmat GEMM, the expert GEMVs and the
  embedding gather from `native_decode.glsl`'s `FMT_Q1_0` at `Q1_0_QK` 128 and
  64, and Metal's `DEC16_Q1_0_CODEC`; no multi-row GEMV and no int8 tier (a
  sign-bit dp4a decode would be cheap).
- Measure shallow and deep cells (16k and 32k) on Raphael under RADV, raw `t/s`
  beside every ratio.
