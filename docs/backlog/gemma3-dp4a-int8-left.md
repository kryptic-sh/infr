# gemma-3's int8 rows on the non-coopmat dp4a tier: what the two-code fix leaves

2026-11-28.

**Kind:** findings, unfinished checks, a tuning candidate.

Localized and fixed on the Windows machine (the Ryzen integrated GPU, and the RX
7900 XTX with `INFR_NO_COOPMAT=1`, AMD proprietary driver 2.0.353):
`docs/testing/gpu-tolerance.md`, "gemma-3 on the non-coopmat dp4a tier". The
prefill GEMM of that tier (`NcGemm::Mmq`) runs on two int8 codes per activation
when the Vulkan tuning parameter `gemm.mmq_lo` is on. It is off by default on
AMD: one code passed gemma-3's gate there at `infr tune check`'s prompts. The
33-token prompt has since been shown to pass or fail by chance on one code (the
same doc, "How far one ulp moves the 33-token prompt"). What is left:

- **Decision for the owner: gemma-3's 33-token prompt on the Raphael.** On one
  code 10 of 24 one-ulp variants of the file leave the Int8 row. Two codes on
  every format hold all 24 and cost 37% to 43% of pp512 on every model measured;
  two codes on some formats only do not hold it. The table is in the doc above.
  Either the card keeps one code and the cell is documented as unstable, or a
  tuning row turns two codes on for the card.
- **The emulated series is incomplete** (RADV Raphael, 2026-12-27): one code ran
  on 14 of the 24 seeds. With two codes on Q5_0 and Q8_0 only, the card's decode
  is outside on 22 of 24; whether the emulation of that arm is too is not known:
  it ran only on seeds picked as the card's worst. If the card is farther out
  than its emulation over all seeds, a kernel is at fault, not the scatter.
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
- **Discrete Xe1 (Arc A750) turns `gemm.mmq_lo` on for 16 formats**
  (`intel-xe1-discrete-gemm-mmq-lo`, 2026-12-26) and leaves Q2_0 and PQ2_0 on
  one code because both pass their gates on one code there and two codes cost
  speed. The row costs speed; its reason is accuracy: the deep Qwen3 test
  (`docs/testing/gpu-tolerance.md`, "Two int8 codes per activation"). `Q2_0`
  failed on `33035fed` and passes on `2da866610`, `54af6cea` between them, not
  isolated (`docs/backlog/mx550-bonsai2-decode-bound.md` has the figures).
- **The one-code investigation on the Raptor Lake-U iGPU, and llama.cpp's KLD
  there:** recorded in `docs/testing/gpu-tolerance.md`, "gemma-3 on the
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
- **`slo` in f32 costs the integrated GPU about 2.6% of Qwen3-1.7B pp512 with
  two codes on**: 138.87 to 135.22 t/s under `agent-lock perf` (six rounds,
  total CPU load 1.5 to 9.1%), the f16 build based on `main` at `3cadb520`
  against the branch tip based on `2ce44bc1`, so `main`'s changes between the
  bases are not separated out. gemma-3-1b measured −0.3% and the 7900 XTX
  without coopmat −0.6%/+0.4% in a busier window. Storing the integer part as
  int16 beside an f16 correction takes the same four bytes per block, so the
  lead is the read itself: the dp4a K-quant GEMM's staging of `slo`
  (`kq_stage.glsl`'s `pre_as2`), which Qwen3's Q4_K/Q6_K Linears go through. The
  parameter is off by default, so no shipped default pays it.
- **A single NaN among finite values is not covered at the quantizer:** both AMD
  devices' subgroup max drops it, so `quant_q8`'s plain and `-DLO` builds alike
  give the block a finite scale (the NaN element's code is whatever the device's
  float-to-int conversion makes of it). An all-NaN block is covered by
  `two_code_quantizer_matches_the_plain_one_at_f16_range_edges`.
- **Not run:** Intel ANV with the fix, GCN.
