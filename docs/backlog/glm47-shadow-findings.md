# GLM-4.7-Flash fails its emulated comparison on the RX 9060 XT

2026-12-28.

**Tag:** tolerance · gate · latent attention · **Kind:** findings, cause open

The shadow verdicts of `gpu_seam_tolerance_glm47_flash` (`Q2_K`, RX 9060 XT,
Mesa RADV 26.3.1), which only advise today, say `FAIL` for the coopmat
configurations, on the model's own prompt (46 tokens) and, in an earlier run
that still emulated it, on prompt 0 (12 tokens). KL is inside its bound wherever
there is a verdict: every configuration on the model's own prompt, six of the
eight on prompt 0. The reasons are:

- **Mixed `Linear` data types in the prefill** (`gpu`, `gpu-ub32`, `gpu-float`,
  `gpu-float-ub32`, `gpu-float-static`; the `nocoopmat` ones pass): no longer a
  failure by itself. Those cells are judged at the strictest fixed limits of
  their types ([the mixed-phase rule](../testing/gpu-tolerance.md)) and have not
  been scored by it.
- **Routing, Int8 runs on prompt 0 only:** 11 of 1,327 selections differ over
  the emulated near tie of 7.8e-3, the widest at a reference margin of 1.87e-2,
  in layers 21 to 33. The Float runs have none, nor has any run on the model's
  own prompt. The cause is not known. The f32 row's near tie (3.0e-2) holds
  them, but it was set from these same runs.

Open: the cause of the routing misses; then a fix, or known-defect entries. Both
are needed before [`shadow-gate-switch-over`](shadow-gate-switch-over.md). The
case emulates only the prompt that `emulated_prompts_of` names, so once the f32
rows stop binding, its other prompts would be held to nothing: decide then
whether they are emulated too or dropped.
