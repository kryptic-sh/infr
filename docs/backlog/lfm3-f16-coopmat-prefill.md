# LFM3 first-position KL far past the emulated offset on F16-operand prefill

2026-12-12.

Found by the S7 shadow sweep on the RX 9060 XT (RADV, Mesa 26.3.1, `main` at
`c3367895`): on F16-operand (coopmat) prefill the GPU sits farther from the
reference than the emulation predicts at position 0, in the `first` phase only.
The figures are in `docs/testing/gpu-tolerance.md`, "Shadow sweeps by device",
subsection "linux-9060xt" (`lfm3-f16` prompt 0, `gpu`, `gpu-ub32`,
`gpu-float-static`, and `lfm3-q4` prompt 0, `gpu-float`, `gpu-float-ub32`,
`gpu-float-static`). The per-kernel cases and the `gemm.float_coopmat` A/B that
located it in the coopmat GEMMs are in `docs/kernel-tuning.md`
(`gemm.float_coopmat`; "The coopmat accumulate bias and the fresh accumulators,
measured").

**Also on RDNA3 (RX 7900 XTX, 2026-12-13).** The XTX shows the same
first-position excess on `lfm3-f16`, and `lfm3-q4` does not repeat it (figures
in the "linux-xtx" subsection of `docs/testing/gpu-tolerance.md`). On RDNA3 RADV
the float coopmat GEMMs are off by the row `radv-rdna3-float-coopmat-off`
(`docs/kernel-tuning.md`, `gemm.float_coopmat`); what still has no explanation
is why the F16 coopmat GEMM sits that far from the reference on either
architecture (item 2, below).

**Decision (owner, 2026-12-12): accuracy.** F16 and BF16 float GEMMs take the
fma GEMM by default on RDNA4 under RADV, on RDNA4 under the AMD Windows driver
and on RDNA3 under RADV (rows `radv-rdna4-float-coopmat-off`,
`amd-proprietary-rdna4-float-coopmat-off`, `radv-rdna3-float-coopmat-off`,
`crates/infr-vulkan/src/tuning/table.toml`; figures in `docs/kernel-tuning.md`
and the device pages). All speed and accuracy figures are from F16 models; BF16
takes the same route and is unmeasured. One-row decode is unchanged, but
multi-row float Linears (an MTP verify, `m` of 2 or more) take the fma GEMM too,
and decode throughput was not measured.

**What remains**, in the owner's order:

1. **K-quant coopmat switch (exists; measured in `docs/kernel-tuning.md`,
   `gemm.quant_coopmat`).** The tuning parameter `gemm.quant_coopmat` (default
   `true`, no row) sends quantized-weight prefill Linears to the non-coopmat
   tier when `false`, with attention and float weights unchanged
   (`gemm_route_caps` in `adapter/linear_route/nc_tier.rs`;
   `INFR_TUNE=gemm.quant_coopmat=false`, ignored GPU test
   `adapter::tests::gemm_dispatch::quant_coopmat_switch_flips_the_quant_gemm`,
   model `qwen3-1.7b-q6k` in `forced::MODELS`). Owner decision (2026-12-13):
   keep coopmat as the K-quant default and fix the bias in the kernel
   (`gemm.coopmat_fresh_acc`, `docs/kernel-tuning.md`). The known-defect scope
   carries `gemm.quant_coopmat` and `gemm.coopmat_fresh_acc` (`RunEnv`,
   `DeviceScope::Targeted`). The three `lfm3-q4` `gpu-float`, `gpu-float-ub32`
   and `gpu-float-static` prompt 0 first `kl_mean` `-nofa` entries (2.8232e-5
   over 2.0000e-5, emulated offset 4.5143e-6; they replaced the entries the
   `radv-rdna4-coopmat-fresh-acc` row closed) apply only with the row overridden
   off (`INFR_TUNE=gemm.coopmat_fresh_acc=false`) and `gemm.quant_coopmat` on;
   the replay check is
   `the_lfm3_q4_first_kl_mean_cells_follow_the_fresh_acc_setting`. The other
   K-quant entries are not scoped on `gemm.quant_coopmat`: a gate run with it
   off would report them stale, and `forced::settle` panics on a stale entry, so
   any default that turns it off needs that scoping first. A whole gate run with
   fresh accumulators off still fails the `qwen3-1.7b` `gpu-float` prompt 2
   first row (7.212e-6 over 7.0e-6): that is a correct failure of that
   configuration, which no known defect can excuse (a table-row miss comes from
   `Tolerance::violations`, and rows are keyed by table and class, not tuning),
   so an A/B of the switch goes through `measure_gpu_tolerance`.
2. **Win the speed back with the bias contained.** `gemm.coopmat_fresh_acc` is
   on by default only through the row `radv-rdna4-coopmat-fresh-acc` (RDNA4
   RADV, K-quants; `docs/kernel-tuning.md`, `gemm.coopmat_fresh_acc`; accuracy
   runs in `docs/testing/gpu-tolerance.md`, "The fresh-accumulator row on the RX
   9060 XT, accuracy runs").

   **LFM3-F16 under float coopmat stays open, unexplained.** RX 9060 XT RADV,
   `gemm.float_coopmat=true` (`fa312854`, arm B), LFM3-F16 prompt 0: first
   GPU-vs-f32 kl_max 1.38e-4, emulated-vs-f32 offset 1.68e-5 (GPU-vs-f32 8.2x
   the offset), GPU-vs-emulated 1.92e-4; prefill GPU-vs-f32 kl_max 2.8058e-5
   against an offset of 6.7531e-6 (4.2x). The GPU-vs-f32 figures are from
   `measure_gpu_tolerance` (`INFR_TOL_REFCACHE=on`), the emulated offsets and
   GPU-vs-emulated values from the shadow run of `gpu_seam_tolerance_lfm3`, both
   on `Vulkan0` with `INFR_TUNE=gemm.float_coopmat=true` at `fa312854`. F16
   weights are exact and the activations are declared F16 (`om::f16_operand`),
   and the per-kernel harness checks accumulation only. Hypotheses, none tested:
   K-order or tile-boundary effects at a 12-token prompt; the staging rounding
   mode (RTE against the emulation's); an undeclared conversion. With
   `gemm.coopmat_fresh_acc` on top (arm C) LFM3-F16 first stays 2.00e-4 against
   B's 1.91e-4 (`measure_gpu_tolerance` with
   `INFR_TUNE=gemm.float_coopmat=true,gemm.coopmat_fresh_acc=true`; kl_max, the
   maximum over the three prompts, which is the p1 cell, whereas the figures
   above are prompt 0 of arm B), so the excess is not the floor bias, and the RX
   7900 XTX (RDNA3) shows it too ("Also on RDNA3", above). The F16 and BF16
   cells need no row for this on RDNA4 RADV: `radv-rdna4-float-coopmat-off`
   keeps them on the fma GEMM.

   Still to do: flip `radv-rdna3-float-coopmat-off`,
   `radv-rdna4-float-coopmat-off` and `amd-proprietary-rdna4-float-coopmat-off`
   back (delete them) only when a coopmat variant lands within the fma path's
   accuracy class: the per-kernel harness error (`docs/kernel-tuning.md`) is
   still one-signed (means −0.79 to −1.00 against the fma GEMM's about 0), and
   the F16 excess just above is unexplained. Other formats (Q4_0, Q5_0, Q5_1,
   Q8_0, the i-quants) and the `_cm8` and `_bf16cm` tiles have no twin.
