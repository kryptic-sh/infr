# gemma-3's int8 rows on the non-coopmat dp4a tier: what the two-code fix leaves

2026-11-28.

**Kind:** findings, unfinished checks, a tuning candidate.

Localized and fixed on the Windows machine (the Ryzen integrated GPU, and the RX
7900 XTX with `INFR_NO_COOPMAT=1`, AMD proprietary driver 2.0.353):
`docs/internals/int8-activations.md`, "gemma-3 on the non-coopmat dp4a tier".
The prefill GEMM of that tier (`NcGemm::Mmq`) runs on two int8 codes per
activation when the Vulkan tuning parameter `gemm.mmq_lo` is on. It is off by
default on AMD: one code passed gemma-3's gate there at `infr tune check`'s
prompts. The 33-token prompt has since been shown to pass or fail by chance on
one code (the same doc, "How far one ulp moves the 33-token prompt"), and the
owner decided to keep one code there. What is left:

- **With two codes on Q5_0 and Q8_0 only, the card is further out than its
  emulation** (RADV Raphael, 2026-12-27, 24 files): the prefill leaves the row
  on 9 against 1, paired p = 0.0004 (the doc above, "How far one ulp moves the
  33-token prompt"). With one code everywhere the two do not differ (10 against
  7, p = 0.51). Either a kernel or the emulation is wrong in that mix. No
  shipped setting runs it. One file with two codes on one format at a time did
  not settle which format it is; next is the 24 files with Q5_0 alone, then Q8_0
  alone.
- **The dp4a K-quant tile off on the RX 7900 XTX without coopmat** (the AMD
  session, 2026-11-29, `a314dafc`, AMD Windows driver 2.0.353, `infr bench -r 3`
  pp512, 4 rounds flipped, load 0.1 to 9.7%): the figures are in
  `perf/devices/rx7900xtx-amdwin.md` and
  `perf/devices/raphael-amdwin-ddr5-6000-64gb.md`. gemma-3 passes either way
  with two codes. No row: no shipped default runs that path there. The Ryzen
  iGPU wants the tile on.
- **Intel Xe1 under ANV: the class row is swapped; MoE is unchecked there.**
  `intel-xe-lp-anv-integrated-mmq-lo` sets `gemm.mmq_lo = true` in place of the
  former `device.i8_dot = false` row, gated on the Raptor Lake-U iGPU on
  2026-11-28 (the row's source holds the runs). The routed experts' `_xp` GEMMs,
  which `gemm.mmq_lo` does not reach, run on one int8 code again on that class,
  and no MoE model was checked there: the smallest MoE the engine supports,
  ERNIE-4.5-21B-A3B Q4_K_M (about 13 GB), does not fit the gate laptop's 15 GiB
  of host memory. The owner chose to land the row with that gap open. To close
  it:
  `infr tune check --dev <Intel iGPU> unsloth/ERNIE-4.5-21B-A3B-PT-GGUF:Q4_K_M`
  on an Intel Xe1 machine with enough memory, or on a smaller MoE once one is
  supported.
- **The fused `Q4_0` and `IQ4_XS` two-code builds are unmeasured on integrated
  Xe1**, where `intel-xe-lp-anv-integrated-mmq-lo` turns them on by default
  (`native_gemm_mmq_q4_0_lo`, `native_gemm_mmq_iq4_xs_lo`; the timings taken, on
  the Arc A750 and the Raphael iGPU, are under `gemm.mmq_lo` in
  `docs/kernel-tuning.md`). Time Qwen3-0.6B `Q4_0` and `IQ4_XS` at `pp512@d0`,
  `pp2048@d0`, `pp512@d16k` and `pp512@d32k`, default tuning against
  `INFR_TUNE=gemm.mmq_lo@q4_0=false` (or `@iq4_xs=false`), and run
  `two_code_gemms_match_the_exact_dot` there.
- **The one-code investigation on the Raptor Lake-U iGPU, and llama.cpp's KLD
  there:** recorded in `docs/internals/int8-activations.md`, "gemma-3 on the
  non-coopmat dp4a tier".
- **The RX 7900 XTX without coopmat fails gemma-3's Int8 row on one code at
  `measure_gpu_tolerance`'s 33-token prompt** (prefill mean 5.97e-2 over
  2.7e-2), while `infr tune check` passed it in the localization runs (prefill
  mean 1.35e-2). The device runs coopmat at its defaults, so no row was added
  (the owner's call); a device class that runs this tier for real and sits that
  close to the bound would want the parameter.
- **The two-code tests skip where the int8 dot is off**:
  `two_code_gemms_match_the_exact_dot`,
  `two_code_quantizer_matches_the_plain_one_at_f16_range_edges`,
  `int8_kernels_keep_f16_subnormal_scales` and `two_code_linear.rs`'s
  `mmq_lo_runs_two_codes_through_the_adapter` need `caps.i8_dot`. The streamed
  tests in `streamed_nc_gemm.rs` skip on a coopmat device unless
  `INFR_COOPMAT=0`.
- **f16 subnormal scales are not the Intel cause.**
  `int8_kernels_keep_f16_subnormal_scales` passes on Intel (RPL-U, Mesa 26.3.1
  ANV, the Intel session's run of an earlier build of the test, worst error
  9.6e-8 of the term sum) as on both AMD devices. A driver that flushed them
  would still lose decode accuracy; the fix for one is a `DenormPreserve`
  (16-bit) declaration armed by a probe, as `arm_f16_rounding` arms
  round-to-nearest. Not built. `store_q8.comp` (the q8 KV cache) stores its
  block scales the same way.
- **The int8 decode GEMVs keep one code** (`mmv`, `mmv_mw`, `mrow`): with two
  codes in the prefill, gemma-3's decode means stay at 9e-5 to 1.5e-2, all of it
  theirs. Two codes there would read each weight twice per token; the option, if
  a device needs it, is a fused kernel that reads the weight once for both.
- **The routed experts' batched GEMMs keep one code** (the `_xp` tiles), as do
  the int8 coopmat K-quant GEMM and the coopmat tier's own Q4_K `mmq` arm.
- **Tuning candidate: `TILE_BKS=1` in the dp4a K-quant GEMM's two-code build**
  (`native_gemm_dp4a_{q4k,q5k,q6k}_lo`, one k block staged per step): a scratch
  build of the first two-code build ran Qwen3-1.7B pp512 faster with it on the
  7900 XTX without coopmat and slower on the integrated GPU, in single runs
  whose output was not recorded, so no figure is quoted. It wants a per-device
  tuning parameter and a proper A/B on the fixed build. Two codes on the
  32-element formats only was measured and dropped (ten times the distance); no
  way of skipping the second code per block was found that keeps a guarantee.
- **Not understood:** a scratch build that raised f16-subnormal block scales to
  the least normal value moved prompt 1's prefill rows, where a NaN-scale build
  shows no block with a subnormal scale, while a synthetic comparison found its
  other blocks bitwise unchanged.
- **`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` fails on the
  RX 7900 XTX** ("ernie-21b-moe: mmv_mw.moe_float (shipped on) changed the
  logits bits", [`ernie-moe-float-bits`](ernie-moe-float-bits.md)'s text), with
  `INFR_NO_COOPMAT=1` (on the first build, which ran two codes there by default)
  and at the defaults on `0642de45` plus the change. At the defaults the
  two-code path is not reached, so the change is not its cause there; without
  coopmat it was not run without the change.
- **`slo` in f32 cost the integrated GPU about 2.6% of Qwen3-1.7B pp512 with two
  codes on before `ef535e877`**
  (`fix(vulkan): store int8 block sums as integers`): 138.87 to 135.22 t/s under
  `agent-lock perf` (six rounds, total CPU load 1.5 to 9.1%), the f16 build
  based on `main` at `3cadb520` against the branch tip based on `2ce44bc1`, so
  `main`'s changes between the bases are not separated out. gemma-3-1b measured
  −0.3% and the 7900 XTX without coopmat −0.6%/+0.4% in a busier window. That
  earlier build's `slo` also held what the f16 block sum left of the block;
  since `ef535e877` it is the second codes' sum alone, an integer of at most
  32·127 in magnitude, so int16 alone would hold it, 2 bytes a block in place of
  4, and may win the 2.6% back: the lead is the read, the dp4a K-quant GEMM's
  staging of `slo` (`kq_stage.glsl`'s `pre_as2`), which Qwen3's Q4_K/Q6_K
  Linears go through. An idea, not tried or re-measured. The parameter is off by
  default, so no shipped default pays it.
- **A single NaN among finite values is not covered at the quantizer:** both AMD
  devices' subgroup max drops it, so `quant_q8`'s plain and `-DLO` builds alike
  give the block a finite scale (the NaN element's code is whatever the device's
  float-to-int conversion makes of it). An all-NaN block is covered by
  `two_code_quantizer_matches_the_plain_one_at_f16_range_edges`.
- **Not run:** Intel ANV with the fix, GCN.
