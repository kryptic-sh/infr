# RX 9060 XT and Raphael iGPU on the AMD Windows driver: bring-up and ubench

Results from the windows-9060xt-infr session (2026-11-28 and 2026-11-29), the
only run of infr on the AMD proprietary Windows driver on RDNA4 so far. Raw logs
stayed on that box under `%LOCALAPPDATA%\infr-logs\`; the lines below are copied
from them. Everything here was measured at `d82a7611`, before RDNA4 had its own
architecture class, so it describes that build, not the current one.

## Setup

- Windows 11 Home 10.0.26200, Git Bash.
- Vulkan0: AMD Radeon RX 9060 XT, device ID 0x7590, AMD proprietary 26.11.2
  (LLPC), driverVersion 2.0.416, Vulkan 1.4.359, 15.9 GiB.
- Vulkan1: AMD Radeon(TM) Graphics (Raphael, RDNA2, 2 CUs), device ID 0x164e,
  AMD proprietary 26.11.2, driverVersion 2.0.353, 10.5 GiB.
- Toolchain: rustup stable-x86_64-pc-windows-msvc, Visual Studio 2022 Build
  Tools (C++ workload), Vulkan SDK 1.4.363.0 (`glslc` shaderc v2026.4, on `PATH`
  as `/c/VulkanSDK/1.4.363.0/Bin`), cargo-nextest 0.9.152.
- Every run below is at main `d82a7611`, release build. No `agent-lock` on this
  box; the owner allowed running without it because only this session used the
  machine. No other agent job ran during any measurement; desktop load was not
  recorded.
- `tune-show-Vulkan0.json` and `tune-show-Vulkan1.json` are
  `infr tune show --json` from that build, the material for an RDNA4-AMDWin
  fixture.

## `infr tune show`

The RX 9060 XT is classified `AmdRdna3` (match:
`vendor=amd arch=AmdRdna3 driver=AMD_PROPRIETARY integrated=false device_id=0x7590 cu=32 subgroup=32-64 driver_version=0x8001a0`).
It reports `VK_EXT_shader_float8` with `shaderFloat8 = true` and
`shaderFloat8CooperativeMatrix = true`, the RDNA4 signal llama.cpp uses. RDNA4
has been its own class, `AmdRdna4`, since "feat(vulkan): classify RDNA4 as its
own architecture", so the current build classifies this card differently.

The int8 coopmat layout probe refuses on this card:

```text
int8 coopmat REFUSED: accumulator element (1,0) read back as 129, expected 17 — this driver does not lay a 16x16 SINT32 accumulator fragment out as (2*i + (lane>>4), lane&15)
```

RADV (Mesa 25.3.5) refuses the same way, so the layout is the hardware's. The
readback on RADV fits the gfx12 layout exactly: element `i` of lane `L` is
`(8*(L>>4) + i, L&15)`. Rows matching the card: `amd-proprietary-split-k` and
`amd-proprietary-i8cm-kq` (inert here, since the probe refuses int8 coopmat).

The iGPU matches `amd-proprietary-split-k`, `amd-proprietary-i8cm-kq`,
`amd-proprietary-integrated-compute-queue` and
`amd-proprietary-rdna2-integrated-q4k-packed-meta`. Its f16 coopmat is refused,
as expected for this driver on RDNA2.

## Tolerance gate

`INFR_DEV=VulkanN cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
reference cache `on`, every small model in `MODELS` on disk (not `ernie-21b-moe`
or `qwen3-30b-moe`).

- Vulkan0: `Summary [ 776.251s] 14 tests run: 14 passed (5 slow), 13 skipped`.
- Vulkan1:
  `Summary [1439.121s] 14 tests run: 13 passed (4 slow), 1 failed, 13 skipped`.
  The failure is `gpu_seam_tolerance_gemma3`, the known
  B-GEMMA3-FLOAT-GREEDY-WIN-IGPU:
  `95 of 126 are the reference's above a 0.250-nat margin (6 near ties left out; widest miss at a 8.311-nat margin)`.
  It fails identically under `INFR_TOL_REFCACHE=verify`
  (`Summary [ 431.295s] 1 test run: 0 passed, 1 failed`).
- On both devices `gpu_seam_tolerance_moe` skips the whole test without
  `ernie-21b-moe`.

## Ubench

The list agreed with linux-9060xt-infr, so RADV and AMD proprietary numbers line
up on one card. Each test ran 3 times
(`cargo test -p infr-vulkan --release --locked --test <t> -- <flags>`, with
`INFR_DEV` set):

1. `BW_SCAN_MIB=2048 … --test bw_scan -- --ignored --nocapture`
2. `--test gemm_bench -- --include-ignored --nocapture --test-threads=1`
3. `--test decode_gemv_bw -- --ignored --nocapture`
4. `--test float_gemv_bw -- --ignored --nocapture`
5. `--test small_m_bench -- --include-ignored --nocapture --test-threads=1`
6. `--test kq_fma_gemv -- --include-ignored --nocapture --test-threads=1`
7. `--test mmv_q4k_meta -- --include-ignored --nocapture --test-threads=1`
8. `--test attn_ktile_probe` and `--test attn_dsplit_probe`, each
   `-- --include-ignored --nocapture --test-threads=1`
9. `INFR_PROF_OPS=1 infr bench Qwen3-1.7B-Q4_K_M.gguf -p 512 -n 0 -d D -r 1` and
   `-p 0 -n 32 -d D -r 1`, D = 8192 and 32768, one run each

Item 9 was run without `INFR_SEAM_NO_REPLAY=1`, so the decode (`tg32`) runs
carry no per-op profile: decode replays a tape without timestamps. The prefill
runs do carry one, summarised below.

Coverage:

- Vulkan0: items 1–9 complete.
- Vulkan1: items 1–2 and 4–9 complete, except `tg32 @ d32768`. The owner skipped
  that cell, because the iGPU's 32K numbers already show where its time goes,
  and its untimed 32K depth fill takes about 40 minutes there.
- `decode_gemv_bw` (item 3) ignored `INFR_DEV` in that build and always ran on
  the default device, the RX 9060 XT. So the three runs logged under Vulkan1 are
  RX 9060 XT runs, and there is no iGPU figure for item 3. It now opens the
  device `INFR_DEV` names and skips an integrated GPU, whose hang watchdog its
  one-submit rep loop runs past.

Each figure below is run 1, then the mean and range over the runs (n=3 unless
stated). The Q4_K `decode_gemv_bw` rows' "SG8 / tree" labels are not separate
kernels: in that bench every Q4_K column dispatches `native_q4k_rm2_reg`, so the
two figures are two samples of one kernel (backlog B-AMDWIN-Q4K-GEMV). Values
are taken from the first matching line of each run's log.

### RX 9060 XT (Vulkan0)

| Item | Figure                                                                   | Run 1         | Mean          | Range                     |
| ---- | ------------------------------------------------------------------------ | ------------- | ------------- | ------------------------- |
| 1    | `bw_scan` best, GB/s                                                     | 311.3         | 311.4         | 311.3–311.5               |
| 2    | `gemm_bench` MoE `avg~128` routing-default, TFLOP/s useful               | 22.71         | 22.61         | 22.44–22.71               |
| 2    | `gemm_bench` MoE `avg~256(pp8000)` routing-default, TFLOP/s useful (n=1) | 22.68         | 22.68         | –                         |
| 2    | `gemm_bench` `n128_ag gate_up` m=32 default, TFLOP/s                     | 13.00         | 13.43         | 13.00–13.69               |
| 3    | `decode_gemv_bw` Q4_K `q` in4096 out4096, SG8 / tree, GB/s               | 137 / 131     | 129.3 / 121.3 | 114–137 / 104–131         |
| 3    | `decode_gemv_bw` Q4_K `down-q4` in12288 out4096, SG8 / tree              | 97 / 88       | 95 / 86.7     | 93–97 / 85–88             |
| 3    | `decode_gemv_bw` Q4_K `gate+up` out24576, SG8 / tree                     | 198 / 180     | 198.3 / 182   | 194–203 / 180–184         |
| 3    | `decode_gemv_bw` Q6_K `down-q6`, SG8 / tree                              | 170 / 106     | 190.7 / 118.3 | 170–231 / 105–144         |
| 3    | `decode_gemv_bw` Q6_K `v-q6` out1024, SG8 / tree                         | 88 / 152      | 88 / 152.7    | 85–91 / 150–156           |
| 3    | `decode_gemv_bw` Q6_K `lm_head` out151936, SG8 / tree                    | 301 / 289     | 301 / 288.7   | 301–301 / 288–289         |
| 4    | `float_gemv_bw` `inp_gate` F32 `linear_f32`, GB/s                        | 398           | 391.3         | 382–398                   |
| 4    | `float_gemv_bw` `per_layer_model_proj` `linear_bf16`, GB/s               | 295           | 292.7         | 291–295                   |
| 5    | `small_m_bench` first m=2 line, mrow µs                                  | 122.8         | 101.1         | 90.0–122.8                |
| 6    | `kq_fma_gemv` `down q4` m=1, `quant_q8+mrow` GB/s                        | 256           | 269.7         | 256–277                   |
| 6    | `kq_fma_gemv` `down q4` m=8, int8-mrow / kq_fma-mrow GB/s                | 166.0 / 55.9  | 179.7 / 60.9  | 166.0–186.6 / 55.9–63.9   |
| 7    | `mmv_q4k_meta` Q4K 1024x8192, packed / scalar GB/s (first lines)         | 204.8 / 213.7 | 243.8 / 248.6 | 204.8–263.6 / 213.7–268.1 |
| 8    | `attn_ktile_probe` reference `mean_us` (n=2)                             | 63.7          | 63.8          | 63.7–63.8                 |
| 8    | `attn_ktile_probe` `w64` `mean_us` (n=2)                                 | 145.8         | 145.7         | 145.7–145.8               |
| 8    | `attn_dsplit_probe` first complete `mean_us` (n=2)                       | 63.1          | 63.3          | 63.1–63.5                 |

Item 9, Qwen3-1.7B Q4_K_M, ubatch 1024, kv f16, one run each:
`pp512 @ d8192: 4502.3 t/s`, `pp512 @ d32768: 1801.2 t/s`,
`tg32 @ d8192: 135.6 t/s`, `tg32 @ d32768: 59.4 t/s`.

Per-op profile of the timed pp512 (the exit `== per-op device report`):

- d8192, device total 108.8 ms: `attn_flash_warp_bm32` 55.1% (2.1 ms × 28),
  `native_gemm_warp_q4k_n128_ag` 25.3% (280.9 µs × 98),
  `native_gemm_warp_q6k_n128_ag` 4.7%, `silu_mul_fused` 3.5%.
- d32768, device total 279.6 ms: `attn_flash_warp_bm32` 81.8% (8.2 ms × 28),
  `native_gemm_warp_q4k_n128_ag` 9.8% (279.8 µs × 98),
  `native_gemm_warp_q6k_n128_ag` 1.8%, `attn_flash_combine` 1.6%.
- Only attention grows with depth: 2.1 to 8.2 ms per dispatch for 4x the depth.
  The GEMMs stay flat.

Which kernel each Q4_K decode site takes: `small_m_bench` lists the kernels a
backend has dispatched so far, and the list accumulates over the shapes it runs.
So only its first shape is attributable: `qkv` m=1 GEMV took
`native_q4k_rm2_reg` on both devices. The later sites (`o`, `gate+up`, `down`)
need a decode profile with `INFR_SEAM_NO_REPLAY=1`, which was not run.

The mid-size Q4_K decode GEMVs reach 30–45% of the measured DRAM peak, while the
large Q6_K head reaches it. This is the biggest gap the list shows on this card.

### Raphael iGPU (Vulkan1)

| Item | Figure                                                                       | Run 1      | Mean        | Range               |
| ---- | ---------------------------------------------------------------------------- | ---------- | ----------- | ------------------- |
| 1    | `bw_scan` best, GB/s                                                         | 42.1       | 40.2        | 35.4–43.1           |
| 2    | `gemm_bench` `down integrated balanced high` routing-default, TFLOP/s useful | 0.31       | 0.31        | 0.31–0.31           |
| 4    | `float_gemv_bw` `inp_gate` F32 `linear_f32`, GB/s                            | 53         | 47.3        | 35–54               |
| 4    | `float_gemv_bw` `per_layer_model_proj` `linear_bf16`, GB/s                   | 20         | 19          | 18–20               |
| 6    | `kq_fma_gemv` `down q4` m=1, `quant_q8+mrow` GB/s                            | 46         | 46.7        | 45–49               |
| 6    | `kq_fma_gemv` `down q4` m=8, int8-mrow / kq_fma-mrow GB/s                    | 13.9 / 3.2 | 13.87 / 3.2 | 13.8–13.9 / 3.2–3.2 |
| 7    | `mmv_q4k_meta` Q4K 1024x2048, packed GB/s (first packed line)                | 14.6       | 13.1        | 12.1–14.6           |
| 8    | `attn_ktile_probe` reference `mean_us`                                       | 138.4      | 95.7        | 72.8–138.4          |
| 8    | `attn_ktile_probe` `w64` `mean_us`                                           | 135.6      | 92.9        | 69.3–135.6          |
| 8    | `attn_dsplit_probe` first complete `mean_us`                                 | 162.6      | 105.3       | 73.3–162.6          |

`small_m_bench` on the iGPU reports 1–3 GB/s at 68–101 µs per m=1 GEMV. At those
sizes the time is dispatch latency, not bandwidth.

Item 9, Qwen3-1.7B Q4_K_M, ubatch 128, kv f16, one run each:
`pp512 @ d8192: 50.4 t/s`, `pp512 @ d32768: 13.5 t/s`, `tg32 @ d8192: 7.5 t/s`.
`tg32 @ d32768` was skipped.

Per-op profile of the timed pp512:

- d8192, device total 9.99 s: `attn_nc_fa_hd128` 78.7% (70.2 ms × 112),
  `native_gemm_dp4a_q4k` 16.3% (2.9 ms × 560), `native_gemm_dp4a_q6k` 2.9%.
- d32768, device total 37.6 s: `attn_nc_fa_hd128` 94.1% (316.3 ms × 112),
  `native_gemm_dp4a_q4k` 4.3% (2.9 ms × 560), `native_gemm_dp4a_q6k` 0.8%.
- Attention grows 4.5x for 4x the depth, and the GEMMs stay flat. The
  non-coopmat flash attention is the iGPU's whole long-context cost.
- The untimed 32K depth fill took about 41 minutes of wall time, against about
  21 minutes from the per-dispatch costs above over the fill's 256 chunks of 128
  rows. Explained since: the bench refills the depth on every rep, the discarded
  warm rep included, so `-r 1` ran two fills (backlog B-BENCH-DEPTH-REFILL).

## Open items

The follow-ups are in `docs/backlog.md`: B-AMDWIN-Q4K-GEMV (the Q4_K decode
GEMVs far below the card's bandwidth), B-BENCH-DEPTH-REFILL (the bench refills
the depth on every rep, which explains the 32K fill's wall time) and
B-RDNA4-I8CM-LAYOUT (the int8 coopmat GEMMs on gfx12's layout, which still owe
their check on this driver). The two `tune-show-*.json` files are the material
for an AMD-proprietary RDNA4 fixture, beside the RADV one.
