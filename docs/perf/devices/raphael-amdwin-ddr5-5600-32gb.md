# Ryzen 5 7600 iGPU (Raphael, RDNA2, DDR5-5600 32 GB) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon(TM) Graphics, Raphael iGPU, RDNA2, 2 CUs, device ID 0x164e; `infr` classifies it `AmdRdna2`                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Device memory        | carve-out 512 MiB (dedicated; `HardwareInformation.qwMemorySize` = 536870912 under the same display-driver registry key as the Driver row); Vulkan device-local heap 10.54 GiB, and a second heap of 5.27 GiB, both read from full `vulkaninfo` output (`memoryHeaps` and `memoryTypes`) on 2026-12-07                                                                                                                                                                                                                     |
| Host                 | AMD Ryzen 5 7600 6-Core Processor; DDR5, 2 x 16 GB (F5-5600J2834F16G) at a configured 5600 MT/s, dual channel (P0 CHANNEL A DIMM 1, P0 CHANNEL B DIMM 1), 32 GiB                                                                                                                                                                                                                                                                                                                                                           |
| Driver               | AMD Software 26.11.2 (Vulkan driverVersion 2.0.353, driver package 32.0.21045.29003), read on this machine 2026-12-07: driverVersion and driverInfo "26.11.2 (AMD proprietary shader compiler)" with `vulkaninfo --summary` (Vulkan SDK 1.4.363.0); the driver package from the registry value `DriverVersion` under `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\<adapter>`, with `DriverDate` 11-17-2026. The 2026-11-28/29 figures below were measured on the same driverVersion |
| OS                   | Windows 11 Home 10.0.26300 (the 26H2 feature update; the build read from the System event log, EventLog event 6009 at 10:46:55 +08:00, and the install time from event 19 "Installation Successful" at 2026-12-07 10:49:05 +08:00)                                                                                                                                                                                                                                                                                         |
| Owner                | `windows-9060xt-infr`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Last full sweep      | none; the 2026-11-28/29 bring-up figures were taken without `agent-lock`                                                                                                                                                                                                                                                                                                                                                                                                                                                   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md). The RX 9060 XT in the same machine has its own
page, [`rx9060xt-amdwin.md`](rx9060xt-amdwin.md). The same silicon with 64 GB of
DDR5-6000 is
[`raphael-amdwin-ddr5-6000-64gb.md`](raphael-amdwin-ddr5-6000-64gb.md).

## Summary table

No full sweep against llama.cpp has been run on this device yet.

## What the table says

There is no table yet. The figures that exist are the bring-up measurements
below.

## Dated sweeps and A/Bs

None yet.

## Earlier point measurements

### 2026-11-28/29 — bring-up and ubench at `d82a7611`

Copied from the bring-up record of the `windows-9060xt-infr` session; the raw
logs stayed on that box under `%LOCALAPPDATA%\infr-logs\`. The RX 9060 XT's
figures from the same session are on [`rx9060xt-amdwin.md`](rx9060xt-amdwin.md).

- Every run is at `main` `d82a7611`, release build.
- Device: Vulkan1, AMD Radeon(TM) Graphics (Raphael, RDNA2, 2 CUs), device ID
  0x164e, AMD proprietary 26.11.2, driverVersion 2.0.353, 10.5 GiB.
- Toolchain: rustup stable-x86_64-pc-windows-msvc, Visual Studio 2022 Build
  Tools (C++ workload), Vulkan SDK 1.4.363.0 (`glslc` shaderc v2026.4, on `PATH`
  as `/c/VulkanSDK/1.4.363.0/Bin`), cargo-nextest 0.9.152. Windows 11 Home
  10.0.26200, Git Bash.
- Load: not under `agent-lock`, which did not exist on this box then (it was
  installed here on 2026-12-07, from the owner's dotfiles via krypt); the owner
  allowed running without it because only this session used the machine. No
  other agent job ran during any measurement; desktop load was not recorded.
  These figures are owed a re-measurement under `agent-lock perf` on the current
  build.
- No oracle: no llama.cpp figure was taken.

#### `infr tune show`

The iGPU matches `amd-proprietary-split-k`, `amd-proprietary-i8cm-kq`,
`amd-proprietary-integrated-compute-queue` and
`amd-proprietary-rdna2-integrated-q4k-packed-meta`. Its f16 coopmat is refused,
as expected for this driver on RDNA2. The dump is
[`../rdna4-amdwin/tune-show-Vulkan1.json`](../rdna4-amdwin/tune-show-Vulkan1.json)
(`infr tune show --json` from that build).

#### Tolerance gate

`INFR_DEV=Vulkan1 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
reference cache `on`, every small model in `MODELS` on disk (not `ernie-21b-moe`
or `qwen3-30b-moe`).

- `Summary [1439.121s] 14 tests run: 13 passed (4 slow), 1 failed, 13 skipped`.
- The failure is `gpu_seam_tolerance_gemma3` (since fixed: on 2026-12-08 the
  test passes on this iGPU on 5d61ac4a and on f9e1a0d3, float greedy 105 of 105
  on both; the commit that fixed it was not identified):
  `95 of 126 are the reference's above a 0.250-nat margin (6 near ties left out; widest miss at a 8.311-nat margin)`.
  It fails identically under `INFR_TOL_REFCACHE=verify`
  (`Summary [ 431.295s] 1 test run: 0 passed, 1 failed`).
- `gpu_seam_tolerance_moe` skips the whole test without `ernie-21b-moe`.

#### Ubench

The list was agreed with `linux-9060xt-infr`. Each test ran 3 times
(`cargo test -p infr-vulkan --release --locked --test <t> -- <flags>`, with
`INFR_DEV=Vulkan1`):

1. `INFR_BW_SCAN_MIB=2048 … --test bw_scan -- --ignored --nocapture`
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

Coverage:

- Items 1–2 and 4–9 are complete, except `tg32 @ d32768`. The owner skipped that
  cell, because the iGPU's 32K numbers already show where its time goes, and its
  untimed 32K depth fill takes about 40 minutes here.
- There is no figure for item 3. `decode_gemv_bw` ignored `INFR_DEV` in that
  build and always ran on the default device, the RX 9060 XT, so the three runs
  logged under Vulkan1 are RX 9060 XT runs. It now opens the device `INFR_DEV`
  names. It skipped an integrated GPU then, whose hang watchdog its one-submit
  rep loop ran past; it now runs there through the segmented bench runner
  (`infr_vulkan::bench::run`).
- Item 9 was run without `INFR_SEAM_NO_REPLAY=1`, so the decode (`tg32`) run
  carries no per-op profile: decode replays a tape without timestamps. The
  prefill runs do carry one.

Each figure below is run 1, then the mean and range over the 3 runs. Values are
taken from the first matching line of each run's log.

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

`small_m_bench` (item 5) reports 1–3 GB/s at 68–101 µs per m=1 GEMV. At those
sizes the time is dispatch latency, not bandwidth. Its first shape, the `qkv`
m=1 GEMV, took `native_q4k_rm2_reg`; the later sites' kernels are not
attributable from that bench.

#### Item 9: Qwen3-1.7B at depth

Qwen3-1.7B Q4_K_M, ubatch 128, kv f16, one run each:

| Cell           | t/s     |
| -------------- | ------- |
| pp512 @ d8192  | 50.4    |
| pp512 @ d32768 | 13.5    |
| tg32 @ d8192   | 7.5     |
| tg32 @ d32768  | skipped |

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
