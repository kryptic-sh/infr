# The work bound (`internals/dispatch.md`): what it leaves out, and what was not verified

2026-11-22.

**Tag:** vulkan · submit · watchdog · **Kind:** coverage gaps, decisions

`crate::work` estimates the GPU time of the heavy prefill dispatches and cuts by
it (`submit.budget_ms`). `internals/dispatch.md`, "S1 and S2, as built and
measured", has the measurements. What it does not do:

- **Kernels that carry no estimate count as free.** Only the kernels the
  recorder passes to `tag_gemm`/`tag_gemm_wide`, and the GEMVs and attention
  that call `work_next` directly (`linear_native_at`, `linear_kq_fma_mrow_nr`,
  `linear_kq_warp_mrow_nr`, `linear_mmv_q2_warp_mrow_mode_at`,
  `attention_prefill_nc_fa`), say what they cost, and only over more than one
  row; latent attention (`Recorder::mla`) at any row count
  (`internals/dispatch.md`, "The work model"). The GEMMs with no estimate are
  `matmul_proj_at`, `matmul_bf16cm`, the opt-in `matmul_i8cm_q8_0*` and
  `matmul_f8cm_q8_0*` tiers, and the batched MoE expert GEMM
  (`matmul_mmq_experts`, `matmul_mmq_experts_paged`). So are the multi-row GEMVs
  of the 2-to-16 row band (`native_mmv_mrow*`), every other attention kernel,
  convolutions, the DeltaNet and hyper kernels, MoE routing and scatter,
  gathers, norms and activations. None of the second group was heavy in the
  profiles of `internals/dispatch.md` section 0d; the untagged GEMMs were not
  profiled on a slow device. To add one: tag it where it is recorded, with its
  FLOPs and `work::Split` (`Flat` only if the shader does not read
  `gl_NumWorkGroups`, which `record_dispatch` checks against the SPIR-V), and
  add its kernel to `tests/work_split_parity.rs`.
- **Latent attention's prior was fitted on two AMD parts only.** The weights in
  `work::MlaWork` come from an RX 9060 XT and the 2-CU integrated GPU under
  RADV, at one set of head dimensions (GLM-4.7-Flash's). The synthetic
  default-settings test also ran without a reset on an MX550 and an Intel Xe1
  (`internals/dispatch.md`, "The work model"), but one row over a deep cache was
  not timed there. No `deepseek2`, `deepseek32` or `mistral4` model other than
  GLM-4.7-Flash was run, and they share `mla.comp`.
- **On the Xe1 the latent attention estimate is far too high:** that test cut 40
  layers into 159 submits of about 25 ms, against 10 submits for 32 layers on
  the MX550. The device reports no compute units, so 2 are assumed. What the
  extra submits cost was not measured.
- **A kernel's prefill and its one-row dispatches share one learned rate**, so a
  fast prefill lowers the estimate of a one-row dispatch of latent attention
  until that is timed (`internals/dispatch.md`, "The work model"). Proposed fix:
  a `Family::LatentRow`, with rates keyed by kernel name and family. First time
  one row over a deep cache on a slow NVIDIA card (the MX550 class): only its
  prefill was measured.
- **A batched MoE layer is one op with most of its work untagged.** One
  `Op::MoeFfn` records one tagged dispatch (the router GEMV) and expert GEMMs
  with no estimate. The RX 7900 XTX figures (151 ms estimated against 270 to 288
  ms of GPU time, Qwen3-30B-A3B at `-u 1024`) are in `internals/dispatch.md`,
  "S1 and S2, as built and measured"; no work was cut and nothing learned. Not
  run on a slow device.
- **Nothing refuses a kernel that cannot be cut.** If one is ever tagged and
  heavy, a refusal needs a GPU test that produces it.
- **A recording that cannot open submits keeps heavy dispatches whole.** A
  persistent recording (the decode replay tape) and every recording under an
  explicit `submit.initial_dispatches = 0` record a tagged dispatch as one. No
  decode recording measured here is heavy enough to matter; a batched decode
  over many sequences on a slow device is the case to look at.
- **The estimate follows timestamps around one dispatch, which other dispatches
  can overlap.** A dispatch that started while earlier work was still running
  can read short; the slowest of the last `work::TIMED_WINDOW` samples and the
  gain bound (`work::max_prior_gain`) limit the damage. Not shown: a kernel
  whose every dispatch overlaps a heavier one of another kernel (the probe and
  the barrier left out are in `internals/dispatch.md`, "S1 and S2, as built and
  measured").
- **The dispatch-cap loop still judges a forward the work bound already cut.**
  `observe_forward` divides a forward's whole GPU time by its dispatch count
  (`submit_cap_from_measurement`), heavy dispatches included. On the integrated
  GPU SmolLM3-3B `-u 2048` (802 dispatches, 27.4 to 27.6 s) and `-u 512` with
  `INFR_NO_I8DOT=1` (874 dispatches, 100.4 s) both put the cap on its floor of
  16, so the light dispatches are cut every 16 for the rest of the process: more
  submits than needed, no failure. Feeding the loop the forward's time less its
  estimated work, over its untagged dispatches only, would fix it; not done,
  because the estimate reads about twice the real time on this GPU, so the
  remainder would be negative. A paged forward's dispatch count is also short
  ([`paged-early-submit-left`](paged-early-submit-left.md)).
- **SmolLM3-3B `-u 2048 -p 2048` on the integrated GPU reads in two states,
  about 76 and about 89 t/s, and which one a run gets is not explained.** To
  separate the binaries on this workload the state has to be found first: memory
  bandwidth taken by another process is the first thing to rule out, since this
  GPU reads its weights from DRAM [I]. The readings are in
  `internals/dispatch.md`, "S1 and S2, as built and measured".
- **Explicit `submit.initial_dispatches = N` moves where the cap starts, not
  where it ends** (`docs/kernel-tuning/device-memory-submit.md`,
  `submit.initial_dispatches`). A DECISION for the owner: whether an explicit N
  should instead pin the cap, which would let a user raise it past what the
  measured loop allows, at their own risk now that the work bound holds the
  heavy dispatches. Not changed.
- **The RX 580's limit on the compute ring is not known.** The reasoning (PR
  106's compute-only queue family, amdgpu's `lockup_timeout`) is in
  `internals/dispatch.md`, "0e. The RX 580 on `main`, reported (2026-11-19)";
  the measurement is in
  [`rx580-pr-parameters-open`](rx580-pr-parameters-open.md). The budget still
  assumes 2 s. Asked on issue 94.
- **A 2 s submit on a fast discrete card was not run.** The 500 ms default
  assumes the RX 7900 XTX is reset at 2 s; the measured resets are the
  integrated GPU's and the reporter's RX 580.
- **Not covered by a test:**
  - `Recorder::rollover`'s `seed_barrier` on a cut dispatch's later submits:
    removing it left every parity test green on the RX 7900 XTX, whose queue
    runs submits in order (the same non-proof as in
    [`paged-early-submit-left`](paged-early-submit-left.md)). Kept because
    Vulkan requires it.
  - The dispatch count of the pipelined path, which was read off the debug line
    only (the blocking path is asserted in `tests/work_split_parity.rs`).
  - `Recorder::free_transient`'s wait for a cut dispatch's submitted buffers
    before it destroys the profiling query pool (a shutdown during a cut forward
    under `INFR_PROF_OPS`).
  - `INFR_PROF_OPS` across a cut dispatch, checked once by a run.
  - `work::ticks_between` across a wrapping timestamp counter has a unit test
    only; the per-op profile's own differences (`Recorder::report_timestamps`)
    still subtract over 64 bits.
- **The timed window's first-sample rule was not run on a GPU.** Host tests
  cover it; the cut counts and throughputs recorded in `internals/dispatch.md`
  are from the binary before it.
- **Not run:** GCN itself (the reporter's card); `INFR_FORCE_WAVE64` on the
  integrated GPU beyond the work-split parity tests; a model with a
  cooperative-matrix prefill on a device slow enough to cut it (the RX 7900 XTX
  cuts those kernels only under the tests' forced budget of 1 ms).
- **On a cap-0 (discrete) device the work bound is the only guard.** From the
  production dispatch review (2026-12-08, `main` at `cbc06bf3`; read, not run;
  the bench runner does not change it):
  - **An untagged dispatch is unbounded there.** Beyond the kernels above with
    no work estimate, `attention_prefill_nonfa` is untagged, and a whole
    `MoeFfn` or deltanet op is one indivisible unit for `segment_cut`. Proposed
    test (not written, expected to fail today): a forced-slow-prior prefill of
    an `Op::MoeFfn` graph, asserting a cut inside the op or work cuts greater
    than 0.
  - **A too-optimistic prior is never raised: a decision, not a defect.**
    `WorkModel::calibrate` (`work.rs`) lowers rates only, by design, and the
    ratchet arms only after the first forward past 1 s, so a kernel estimated
    under the timing threshold (budget/32) whose true time is far above its
    estimate is never timed and its rate never rises. Inferred, not measured;
    the `calibrate` early return was spot-checked. If the design changes, its
    test is a pure `WorkModel` unit test: a kernel estimated under the threshold
    whose true time is 10x the estimate, asserting after `calibrate` that the
    rate rises or the kernel gets timed (it fails against today's design).
