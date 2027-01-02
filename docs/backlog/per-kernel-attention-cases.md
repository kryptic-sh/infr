# Per-kernel attention cases left

2026-12-09.

S5f's attention cases (`kernel_precision/attention/cases.rs`) cover `attn_kv`,
`attn_partial` and `attn_combine` (decode), `attn_partial_mrows_c256` and
`attn_partial_mrows_c256_sg16` with `attn_combine` (`attn_mrows`),
`attn_flash_own` and `attn_flash_warp` (their `_bm32` builds where shared memory
does not hold the 64-row tile) and `attn_flash_own_bm16_hd256` with
`attn_flash_combine` (prefill on a coopmat device), every `attn_flash_cm8` build
(on a device with the 8x8x16 tile), `attn_nc_fa_hd128_g2` and
`attn_nc_fa_hd256_g2`, `mla_sg` (with `mla_sg_ff`, `mla_sg_bias` and
`mla_sg_ff_bias`) and `mla`, and `attention` (`attn.comp`, reached only through
`Recorder::attention`), all over f16 K and V caches with no sinks, soft cap or
compressed segment (`mla_sg_ff`, `mla_sg_bias` and `mla_sg_ff_bias` exercise
YaRN frequency factors, key bias and nonzero `q_pe` rotation).
`attention/decode.rs` covers every `attn_decode` build, static and replayed, and
the `attn_partial_bda` and `_dynac_bda` builds (run on the RX 9060 XT and the
Raphael under AMD's Windows driver and under RADV, the RX 7900 XTX under RADV,
the Xe1 and the MX550; not on other cards). The rows in
`precision_table/table.rs` that name this item have no case:

- Sliding windows: every case is causal, `attn_flash_cm8`'s included, although
  its blocks lie on a fixed grid so that a windowed row can be emulated. Windows
  are held to an f64 reference in `recorder_tests/attention_cm8.rs` and to known
  answers in `attn_emu_tests.rs`; a case needs a window in `AttnCase`, the
  reference's block grid and the floor.
- The three-pass attention (`attn_qk*`, `attn_softmax`, `attn_pv*`,
  `attn_pv_reduce`), which serves a head-dim-256 prefill only where the flash
  build is refused: its scores are f32 and its probabilities f16, and its Q is
  scaled first (`ATTN_THREE_PASS`); `roundings` refuses the scaled Q, so the
  reference needs a pre-scaled Q first.
- Other builds: the decode replay of `attn_partial` (`attn_partial_dyn` and the
  `_dynac` builds; of those only `attn_partial_dynac` itself runs, behind
  `attn_live` and ahead of the replayed combines in `attention/combine.rs`,
  which judges the combine's output and not the partials), the other BDA builds,
  Q8, the other rows-batched (`_bda`, `_g2`, `_g4`, un-chunked),
  head-dim-general, sinks (but the replayed combines), bias and
  compressed-segment builds, the dsplit and ktile probes, the other `attn_nc_fa`
  builds, and the other flash builds (head-dim-128 bm16 tiles, the other bm32
  tiles, GQA fold, fused, register-O, subgroup-row, cm2, staged and BDA). The
  replay path keeps its own host mirror, `tests/attn_split_host.rs` (with its
  `host_attention`).
- The `_bm32` flash builds get an emulation case only where the 64-row tile does
  not fit. On 64 KiB devices they have none, although the row
  `radv-rdna4-flash-bm32` forces that tile on RDNA4 under RADV (where
  `radv-rdna4-flash-sg-rows` sends the hd-128 f16 prefill to `attn_flash_sg` by
  default). The RX 9060 XT under RADV can close it, with a case that pins
  `attn_flash.force_bm32=true`.
- Formats: dequant-in-flash and the inline-decode builds over Q4 and Q5 block
  caches, the KV dequantize prepasses, the KV quantizers (`quant_kv_*`,
  `quant_turbo_*`, `store_q8*`) and the f16, bf16 and f32 KV stores.
- MLA: scalar `mla_ff*` and `mla_bias*`, plus the `_sinks`, `_norope` and `_abs`
  builds (`mla_sg_ff`, `mla_sg_bias` and `mla_sg_ff_bias` now run in `cases.rs`
  with YaRN frequency factors, key bias and nonzero `q_pe` rotation). The
  non-`ff` MLA cases (`mla`, `mla_sg`, `mla_sg_bias`) still zero `q_pe`, so the
  rope half of their scores is not exercised; `mla.comp`'s `precise float ang`
  ([`accuracy-workarounds`](accuracy-workarounds.md)) is S5g's to judge, not
  this slice's. `mla_ref` in `infr-llama`'s `seam_op_parity/mla.rs` stays: it
  checks the CPU backend's mask and ring addressing, not GPU precision.
- `lightning_*` and `compress_*`: no case yet.
- The worst-case bound is blind to P faults. The worst-case score error is loose
  by about the square root of the dot length, and the perturbation it puts on a
  weight is about twice it, more than a whole f16 step on these inputs, so every
  key gets a step's flip allowance: a P fault up to about bf16 precision (a
  dropped rounding, P rounded against another block's max) fails only the RMS
  check (the planted dropped rounding at 7.46 times its floor, the wrong tile at
  7.00 times, on the XTX). A fault that moved only a few outputs this way would
  pass. A wrong tile moves fewer P where a row's running max settles: on the
  seeded inputs the planted wrong tile reads 3.82 times its floor, against 7.00
  times on `ramp_inputs` (64 rows over 512 keys, on the XTX), so the flash
  family runs each build on the ramp too.
- `measure_reduction_orders`' attention classes use Q zero, so every score is 0
  and every P exactly 1: they check the order of the adds, not the `exp`, the
  rescale or P's rounding. They compare only rows whose key count is a power of
  two, since only there is the normalisation exact; the rows between are not
  measured.
- The floor's `exp` is the host's, correctly rounded or nearly. The RX 7900 XTX
  and the Raphael iGPU land within 1.16 times their floors, but a driver whose
  `exp` sits near the Vulkan spec's `3 + 2·|x|` ulp (Intel's, NVIDIA's) could
  read over the 2 times `RMS_MULTIPLE` allows on the paths without a P rounding
  (decode, `attn_nc_fa`, `attn.comp`, MLA) while correct. Check that before
  reading a failure on Xe-LP or the MX550 as a kernel defect: measure the
  device's `exp` against the host's on the case's arguments.
- The reference does not call the CPU `AttnEmu` (crate-private to `infr-cpu`,
  f32, with no split boundaries; `infr-vulkan` does not depend on it): it
  follows the same descriptor. Both sides assert the same hand-worked two-block
  literal (`TWO_BLOCK_ROW` in
  `the_reference_rounds_p_against_each_blocks_running_max`, and
  `a_two_block_online_row_matches_the_hand_worked_answer` in `attn_emu.rs`), so
  the two drift apart only by going red. That pins the block-max rule, not every
  field of the descriptor.
- Accuracy workarounds: none in
  [`accuracy-workarounds`](accuracy-workarounds.md)'s table is an attention-path
  workaround these cases can judge. The inventory leaves "the flash kernels' and
  `attn_nc_fa`'s f32-versus-f16 choices" not swept; a sweep of those now has
  these cases to judge each against.
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV, Mesa 26.3.1),
  Intel Xe1 (`Vulkan0`, Mesa ANV), and NVIDIA MX550 (`Vulkan1`, proprietary
  620.85.02); the flash family and the wrong-tile fault ran on the XTX (no
  cooperative matrices on Raphael, Xe1 or MX550, printed as skipped). Both Xe1
  and MX550 ran `mla_sg` (all 5 `attn_mla` cases, 0 skipped; worst RMS 1.119x
  floor on Xe1, 1.137x on MX550). Owed: RDNA4 under RADV. The RX 9060 XT under
  AMD Windows ran the flash family and the wrong-tile fault on the `_bm32`
  builds only: its `maxComputeSharedMemorySize` is 32768 B. A device whose
  subgroup range does not include the width `mla_sg` pins
  (`kernels::mla_sg_tier`) prints the `mla_sg` cases and measurement class as
  skipped and still runs the scalar `mla` cases. The backend does not refuse
  such a device: a wave64-only one (or `kernels.vulkan.force_wave64`) runs with
  a range of 64 alone.
