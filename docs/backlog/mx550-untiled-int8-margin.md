# The `mmv_mrow.untiled_int8` row for the MX550 is held: one prefill cell goes from 28.9% to 92.4% of its bound

2026-12-21.

**Kind:** measurement (office-infr, MX550), then owner decision.

With `mmv_mrow.untiled_int8=true`, `gpu_seam_tolerance_qwen35` on the MX550
(NVIDIA 620.85.02) passes, but `gpu-ub32` prompt 2 prefill [Int8] `kl_max`
against the emulated reference is 9.2400e-3 against a bound of 1.0000e-2
(92.4%), where `false` had 3.8110e-3 against 1.3198e-2 (28.9%). One run per arm,
so the spread is unknown. Both the bound and `kl_max` moved: the bound is
`max(offset * 2.5, 1.0e-2)`, the `false` offset 5.2791e-3 gives 1.3198e-2, the
`true` offset 3.4861e-3 gives 8.715e-3, under the Int8 floor, so 1.0000e-2; and
`kl_max` rose 2.4 times. (The `false` arm's lifted row, position 155, raises
only that row's own bound.) The A/B (+1.8% to +7.0% prefill) is on the device
page; the accuracy record is in `docs/kernel-tuning.md` under
`mmv_mrow.untiled_int8`. All of these figures are from when the Q8_0 rows went
in chunks of 16; they now take the row-tile build `native_mmv_mrow_q8_0_m16_rt`
in one dispatch, which has not run on this card, so the cell and the A/B need a
new run with it.

- **Likely cause (untested):** GPU-order effects the emulation does not track:
  the int8 GEMV's lane layouts and, per
  [`int8-floor-lane-layouts`](int8-floor-lane-layouts.md), mainly the ops
  outside the int8 Linears (attention, norms), whose last bits flip int8 codes
  downstream. That evidence comes from the XTX and Raphael under RADV, not the
  MX550, and needs re-checking.
- **What would clear it:** repeat runs of the cell in both arms that show the
  spread, or [gpu-order-emulation](../plan/gpu-order-emulation.md)'s GPU-order
  emulation.
- **Decision:** whether to restore the `nvidia-mx550-mrow-untiled-int8` row
  (`mmv_mrow.untiled_int8 = true`, device `0x1f9f`) once one of those lands. The
  held row: id `nvidia-mx550-mrow-untiled-int8`,
  `match = { vendor = "nvidia", driver = "NVIDIA_PROPRIETARY", device_id = "0x1f9f" }`,
  param `mmv_mrow.untiled_int8 = true`.

**While the row is off,** every Qwen3.5-0.8B prefill on the card mixes data
types: `ssm_alpha` and `ssm_beta` run `native_q8_0` in f32 beside the int8
`native_gemm_mmq_*`, in `gpu` prompts 1 and 2 and `gpu-ub32` prompt 2. The gate
only logs it under `TableWithShadow`; the prefill-mixed `-mx550` entry covers
`gpu-ub32` alone. With the row on, none of the three warnings appeared. If the
row stays off, `gpu` needs an entry too.
