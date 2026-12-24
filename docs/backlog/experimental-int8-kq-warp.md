# Make the experimental int8 `kq_warp` GEMV worth turning on

2026-12-22.

`gemv.kq_warp_act = exp_int8` (the `exp_native_gemv_kq_warp_i8_*` and
`exp_native_gemv_kq_warp_mrow_i8_*` builds) is off everywhere and selected by no
row: it fails its accuracy checks and buys no decode speed on the Xe1 and the
MX550, where `kq_warp` is memory-bound. What it fails, by how much and on which
devices is in `docs/kernel-tuning.md`, `gemv.kq_warp_act`. The work: a control
first, then two directions.

- **First, a control: device or kernel.** The GPU already sits further from its
  own emulated int8 maths than the emulation does from f32 (`gemv.kq_warp_act`
  in `docs/kernel-tuning.md`); this tells the two causes apart. Compare against
  the existing int8 `native_mmv_mrow_*` at rows=1 on the same Linears. On the
  Intel Xe1, run `gpu_seam_tolerance_gemma3` with
  `INFR_TUNE=gemv.kq_warp=false,gemv.kq_fma=false`: the Xe1 row sets both
  `gemv.kq_warp` (`intel-xe-lp-anv-integrated-gemv-kq-warp`) and `gemv.kq_fma`
  (`intel-xe-lp-anv-integrated-gemv-kq-fma`) true, and the dispatch tries
  `kq_fma_gemv` right after `kq_warp_gemv`, so `kq_warp` alone off lands on the
  fp32 `native_gemv_kq_fma_*`. With both off (and
  `mmv_mw.decode_int8@q4_k`/`@q6_k` at their default true) attn_output and
  ffn_down take the existing rows=1 int8 GEMV. Compare its decode KL worst and
  mean with the `exp_int8` and `f32` arms. If the control also fails the row, it
  is int8 activations on this device; if it passes, the loss is in the `exp_`
  kernel itself (lane layout or accumulation order, how `dact` is applied, or
  the Q4_K min term).
- **(a) Accurate enough.** Find what makes the int8 activations accurate enough
  here: a finer activation scale granularity than the 32-wide `quant_q8` block,
  or keeping specific Linears (the ones that move gemma3-1b most) on f32. The
  bar is gemma3-1b inside its Xe1 TABLE row and the MX550 entry, with no other
  model moving past its row.
- **(b) Somewhere it pays.** Find where `kq_warp` is compute-bound, so int8 buys
  speed: a faster-DRAM device, or the batched multi-row verify GEMV. Measure the
  per-call time against the DRAM plateau first, as `docs/perf/vulkan-decode.md`
  does for the Xe1 and the MX550.
