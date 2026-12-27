# What the emulated attention reference leaves

2026-12-06.

**Kind:** deferred work and coverage gaps of plan 23 S3b (`infr_cpu::emulation`,
`CpuBackend::reference_emulating`, `SeamModel::forced_logits_emulated`).

- **Refused, not emulated.** `Emulation::from_report` refuses FP8 activations
  and weights (`Act::Fp8`, `Weight::Fp8`: no host E4M3 rounding yet), and a
  weight rounding declared on a routed-expert FFN's parts or a lone router
  (`MoeFfn`, `MoeRoute` with `Weight::F16` / `Bf16` not exact): the expert and
  router decode (`moe::expert_gemm_range`, `moe::router_logits`) has no hook for
  it. Each is refused loudly if one occurs.
- **The `ub32` tail-chunk entries.** The `*-tail-conflict-*` entries in
  `crates/infr-llama/src/tolerance/known_defects/defects.rs` cite this id for
  the device classes and models whose gate has not re-run since the per-forward
  emulation (`1f858fd2`, 2026-12-20). Each such run scores those cells and
  prunes the entries it reports stale. Gate runs on the RX 9060 XT, under Mesa
  RADV and under the AMD Windows driver (2026-12-24, `main` at `70cb7b8e`;
  Qwen3-0.6B's RADV ones earlier), have pruned that card's `rdna4` entries (the
  exl3 ones apart) and, with them, the two Qwen3 `gpu-float-ub32` `-amd-windows`
  entries. Those two named every AMD card with coopmat on that driver, though
  only the RX 9060 XT was run. On the Raphael iGPU under that driver, ERNIE
  Q4's, LFM3 Q4's and Qwen3-0.6B's `rdna2-win` ones are pruned (those cells are
  emulated on `dbc3dd9a1`). The owed runs are in
  [`precision-s2-gaps`](precision-s2-gaps.md) (its per-forward emulation
  bullet), and the exl3 prune steps are below and the others' in the doc comment
  of `the_qwen3_tail_conflict_entries_cover_their_classes`.
- **Attention gaps (S3c2).** `infr_cpu::attn_emu` emulates attention;
  `docs/testing/gpu-tolerance.md`, "The emulated reference", its "**Attention**
  (plan 23 S3c2, `infr_cpu::attn_emu`)" paragraph and "Attention over a whole
  model", say how and what the whole-model runs show. Left open:
  - **Refused at run time, not emulated, and not in that doc:** one cache
    serving as K and V that the table rounds two ways
    (`infr-cpu/src/exec/attention.rs`, "one cache serves as K and V"). No kernel
    declares it today; it refuses loudly if one does.
  - **The scratch is read from `Rounds::F16` under the attention op.** The
    emulation treats any `Rounds::F16` or `Rounds::KvDequantF16` filed under an
    attention op as the K/V scratch, so a future cast of Q inside an attention
    op would be misread as a K/V rounding; nothing does it today (by reading the
    adapter's `store_f16` callers, not by a test).
  - **Per op, on a real run's inputs, not measured.** S5f holds the kernels it
    covers ([`per-kernel-attention-cases`](per-kernel-attention-cases.md) lists
    the rest) to an f64 reference of the same descriptor on synthetic inputs
    (`crates/infr-vulkan/src/kernel_precision/attention/reference.rs`); the
    emulation itself is held to no GPU op's output.
  - **Not run:** the Raphael iGPU (`Vulkan1`) and any other device for the
    whole-model attention figures, the `attn_nc_fa` path (declared f32, no block
    width: its tiles are not emulated), split-K decode attention, a quantized KV
    cache, and a model with sliding-window layers under flash (gemma-3 ran the
    three-pass path; windowed layers took its window arm). The CPU model-level
    tests use the synthetic llama, whose head size of 64 makes the score scale a
    power of two, so `q_scaled` is flipped only by `infr_cpu::attn_emu`'s unit
    tests.
- **Stored-sum min term (S3c1): what is not run.** Held to the GPU with the
  plain quantizer by `int8_min_sum_parity` for Q4_K, Q5_K, Q4_1, Q5_1 and Q2_K:
  on the RX 7900 XTX under the AMD Windows driver (2026-12-07) for
  `native_mmv_mrow_*` and `native_gemm_i8cm_*` (not Q5_1 on the GEMM: its 64-row
  prefill took an f16 one), and at `45e1b02c` (2026-12-23, RADV) on the RX 9060
  XT (Mesa 26.3.1) for `native_mmv_mrow_*_m4` at m=1, no int8 GEMM there, and on
  a Raphael iGPU (Mesa 26.3.1) for `native_mmv_mrow_*_o4_m4*` at m=1 and
  `native_gemm_mmq_*` at m=64. Under Mesa 26.3.2 it compared the same kernels on
  another Raphael iGPU, and on an RX 7900 XTX `native_mmv_mrow_*_m4` at m=1, no
  int8 GEMM there. Plan 23 S5e's Q4_K cases also hold `native_mmv_mrow_*`,
  `native_gemm_i8cm_*`, `native_gemm_mmq_q4k_streamed` and
  `native_gemm_dp4a_q4k` (XTX and Raphael iGPU). Not run: the outlier and
  two-code quantizers' `hres` / `slo` terms in `Quantized::min_sum` (CPU known
  answers only), the fused-quant GEMV, `native_mmv`, `native_mmv_mw`,
  `native_gemm_mmq_wide`, the expert MMQ and id GEMVs, and a real routed-expert
  model (the MoE arm's correction is covered by the CPU unit test on a Q4_1
  synthetic FFN, paged expert banks not at all). Nothing catches a wrong
  `MinSum` declaration on the kernels that are not held per kernel.
- **What dominates the whole-model distance is not established.** The min term
  does not show over a whole model (`docs/testing/gpu-tolerance.md`, "The
  emulated reference", has the figures), although per op it cuts the distance
  eightfold. Measuring it per op along a real run (each op's GPU output against
  the emulation on the GPU's own inputs) would say.
- **What plan 23 S4 leaves (2026-12-08).** The CPU proving ground
  (`cpu_emulation.rs`, `docs/internals/cpu-activations.md`) asserts the
  whole-model distance on Q4_K and Q6_K only; the other formats flip a quantizer
  code that the synthetic model amplifies (same doc). Open: a tamer synthetic
  model (smaller logits) so every format can be asserted. The planted bugs are
  quantizers the reference mode ran, proxies, not edits to production: no fault
  hook in `infr-cpu` reaches an integration test, so a rounding-mode or
  f16-scale bug (which `ActSim` cannot express) and the outlier split are not
  planted; the synthetic model has no row the split fires on (a split-off
  quantizer is bit-identical to production's there), so the split is held by
  `infr_cpu::linear_tap`'s unit test alone. The stand-in for the table's bound
  uses four prompts of this one model, not a row built from device measurements.
  Everything else is the CPU's reference path, so attention, KV and MoE are held
  to the f32 reference in this test, not to an emulation of production (the MoE
  banks take the quantizer through the same table; no MoE case runs).
- **Forced routing: if a backend ever skips the router.** The refusal stands
  (`docs/testing/gpu-tolerance.md`, "The precision report", "Forced routing:
  refused"); if a backend ever skips the router on a forced selection, decide
  then whether that router is f32 or the op has no router part. No real
  routed-expert model has been emulated on a GPU run that the doc records (the
  shadow sweeps ran `synthetic-moe`; the CI tests use the synthetic MoE through
  uniform tables and a one-op graph).
- **A candidate quantizer now reaches the experts.** `cpu_act_quant`'s simulated
  schemes (`ActEmu::Candidate`) round a routed-expert FFN's router and expert
  inputs too, which `linear_tap::simulate` never did, so its Qwen3-30B-A3B
  figures will move. Not rerun.
- **Coverage.** CI (`tests/cpu_emulation.rs`) covers dense Linears on a Q8_0
  synthetic llama, the three `MoeFfn` parts on the f32 synthetic MoE, and a Q4_0
  KV store's source, all through uniform tables (`Emulation::uniform`,
  `uniform_by_part`), which answer every op and so bypass `check_graph` and the
  per-op keys. A table from a report is exercised in CI only by `infr-cpu`'s
  `emulation` unit tests, on a one-op `MoeFfn` graph (a missing part, a skipped
  weight rounding), and on a real model only by the ignored
  `gpu_emulated_reference`, which looks up every op of both phases but shows
  only a decode op's flip moving the output. A lone `MoeRoute` (`Part::Whole`)
  and bf16 activations were not exercised. The precision log's refiling of an
  absorbed `WriteKv` was run on a GPU only for `QkNormRope` (Qwen3); the
  `Op::Rope` path llama-style models take was not. The GPU checks
  (`gpu_emulated_reference`, `quant_kv_parity`) ran on the RX 7900 XTX (AMD
  Windows driver) only: Qwen3-0.6B Q4_K_M on the shipped configuration (int8
  Linears, fused gate/up and QKV) and `gpu-ub32`'s refusal; turbo KV stores were
  not held to their host quantizer.

**The exl3 `gpu-ub32` tail conflict** has one
`exl3-qwen3-gpu-ub32-tail-conflict-*` known-defect entry per f16 coopmat device
class, none for RDNA3 or RDNA4 RADV. When a class's
`gpu_seam_tolerance_exl3_qwen3` run reports its entry stale, delete the entry
and its row in
`the_exl3_tail_conflict_entries_cover_every_coopmat_class_but_rdna3_and_rdna4_radv`
(`known_defects/tests.rs`). The `rdna4-amd-windows` entry is also replayed by
`the_amd_windows_cells_are_all_accounted_for`, and a prune lowers the count in
`the_amd_windows_entries_stay_scoped_to_their_devices`. Confirmed on RDNA4 AMD
Windows; never seen on RDNA4 RADV; gone on RDNA3 RADV
([`gpu-tolerance.md`](../testing/gpu-tolerance.md), "The exl3 entry on the RX
7900 XTX"); the RDNA3 AMD Windows, NVIDIA, AMDVLK and NVK ones are unconfirmed
and stay until someone with that hardware runs exl3.
