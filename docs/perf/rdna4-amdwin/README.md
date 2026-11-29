# RX 9060 XT and Raphael iGPU on the AMD Windows driver: bring-up and ubench

Parked results from the windows-9060xt-infr session, for the session that takes
over. Raw logs stayed on the box under `%LOCALAPPDATA%\infr-logs\`; the lines
below are copied from them.

## Setup

- Windows 11 Home 10.0.26200, Git Bash.
- Vulkan0: AMD Radeon RX 9060 XT, device ID 0x7590, AMD proprietary 26.11.2
  (LLPC), driverVersion 2.0.416, Vulkan 1.4.359, 15.9 GiB.
- Vulkan1: AMD Radeon(TM) Graphics (Raphael, RDNA2, 2 CUs), device ID 0x164e,
  AMD proprietary 26.11.2, driverVersion 2.0.353, 10.5 GiB.
- Toolchain: rustup stable-x86_64-pc-windows-msvc, Visual Studio 2022 Build
  Tools (C++ workload), Vulkan SDK 1.4.363.0 (`glslc` shaderc v2026.4, on
  `PATH` as `/c/VulkanSDK/1.4.363.0/Bin`), cargo-nextest 0.9.152.
- Every run below is at main `d82a7611`, release build. No `agent-lock` on this
  box; the owner allowed running without it because only this session used the
  machine. No other agent job ran during any measurement; desktop load was not
  recorded.
- `tune-show-Vulkan0.json` and `tune-show-Vulkan1.json` are `infr tune show
--json` from that build, the material for an RDNA4-AMDWin fixture.

## `infr tune show`

The RX 9060 XT is classified `AmdRdna3` (match:
`vendor=amd arch=AmdRdna3 driver=AMD_PROPRIETARY integrated=false device_id=0x7590 cu=32 subgroup=32-64 driver_version=0x8001a0`).
It reports `VK_EXT_shader_float8` with `shaderFloat8 = true` and
`shaderFloat8CooperativeMatrix = true`, the RDNA4 signal llama.cpp uses; the
arch fix is claimed as `rdna4-linux/arch-detect`.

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
reference cache `on`, every small model in `MODELS` on disk (not
`ernie-21b-moe` or `qwen3-30b-moe`).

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

Items 1–9 all finished on Vulkan0. On Vulkan1 everything finished except
`tg32 @ d32768`, which was stopped at the wrap-up (its untimed 32K prefill runs
at about 13 t/s on the iGPU).

The figures below come from run 1. Runs 2 and 3 are in the raw logs and were not
compared here.

### RX 9060 XT (Vulkan0)

- DRAM: `bw_scan` best `288 wgs: 311.5 GB/s`.
- Decode GEMV (`decode_gemv_bw`, GB/s, tree / best RM / best SG): Q4_K `q`
  in4096 out4096 132 / 136 / 137; `down-q4` in12288 out4096 88 / 90 / 97;
  `gate+up` out24576 180 / 183 / 198; Q6_K `lm_head` out151936 289 / 311 / 302;
  Q6_K `v-q6` out1024 152 / 153 / 119. The mid-size Q4_K GEMVs reach 30–45% of
  the measured DRAM peak, while the large Q6_K head reaches it. This is the
  biggest gap the list shows.
- `mmv_q4k_meta`: Q4K 1024x8192 266.9–272.9 effective weight GB/s; 1536x1024
  89.6–93.8 GB/s.
- `kq_fma_gemv`, `down q4 Q4K m=8`: int8-mrow 166.0, deq-mrow 25.0, kq_fma-mrow
  55.9 GB/s.
- `small_m_bench` m=1 GEMV 52–110 GB/s; m=2 mrow 115–149 GB/s.
- Prefill GEMM (`gemm_bench`, MoE expert GEMM, useful TFLOP/s):
  `avg~128 routing-default 22.71`, `avg~256(pp8000) routing-default 22.68`;
  the dense `n128_ag gate_up` at m=32: 13.0–13.2. The int8 coopmat tiers do not
  run on this card (the probe refuses), so these are the dp4a/mmq and f16
  coopmat tiers.
- End to end, Qwen3-1.7B Q4_K_M, ubatch 1024, kv f16:
  `pp512 @ d8192: 4502.3 t/s`, `pp512 @ d32768: 1801.2 t/s`,
  `tg32 @ d8192: 135.6 t/s`, `tg32 @ d32768: 59.4 t/s`. The per-op profile is
  in the raw `bench-*.log` files and was not summarised.

### Raphael iGPU (Vulkan1)

- DRAM: `bw_scan` best `576 wgs: 43.1 GB/s`.
- `mmv_q4k_meta`: Q4K 1024x2048 packed 14.4–14.6, scalar 12.1–12.7 effective
  weight GB/s.
- `kq_fma_gemv`, `down q4 Q4K m=8`: int8-mrow 13.9, deq-mrow 1.1, kq_fma-mrow
  3.2 GB/s.
- End to end, Qwen3-1.7B Q4_K_M, ubatch 128: `pp512 @ d8192: 50.4 t/s`,
  `pp512 @ d32768: 13.5 t/s`, `tg32 @ d8192: 7.5 t/s`.

## Next

1. Claimed: `rdna4-win/i8cm-layout`, not started; no code was written. Plan:
   - `coopmat_i8_layout.comp` writes the raw per-(lane, element) values.
   - `caps::check_i8_coopmat_layout` decodes each value to its true (row, col)
     and classifies the layout as RDNA3's interleaved one, gfx12's blocked one,
     or unknown (refused).
   - `native_gemm_i8cm_q8_0.comp` and `native_gemm_i8cm_kq.comp` take their
     epilogue row from the selected layout through a build variant or
     specialization constant, keeping the RDNA3 SPIR-V unchanged.
   - Tests: a gfx12 case in the existing `caps.rs` layout tests (its "alt"
     layout is exactly gfx12), the i8cm op parity tests on the 9060 XT, and
     the gate with `gemm_i8cm_kq` on.
   - It rebases onto `rdna4-linux/arch-detect`, which lands first in
     `caps.rs`. linux-9060xt-infr verifies it on RADV.
2. Compare these figures with linux-9060xt-infr's RADV run of the same list.
3. Look into the Q4_K decode GEMVs at 30–45% of DRAM peak on this card.
