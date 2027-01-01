# Q5_K has no `native_gemm_mmq_wide` tile: 18% of Qwen3.5-0.8B prefill on the Arc A770

2027-01-02.

**Tag:** vulkan · perf · Intel

`native_gemm_mmq_wide` (`gemm.mmq_wide`) covers `Q4_K`, `Q6_K`, `Q5_0`, `Q5_1`,
`Q8_0` and the `Q2_0`/`Q1_0` family; `Q5_K` has no wide build, so a `Q5_K` dense
`Linear` keeps the 64x64 `native_gemm_mmq_q5k` tile even where `gemm.mmq_wide`
is on (it is by default on discrete Xe1, `128x64`).

Issue #246 (`@netkid4ever`, Arc A770 16 GB, Mesa 26.2.4 ANV, `main` `8990958`,
`ubatch 1024`, `kv f16`, `-r 3`,
`--set kernels.vulkan.tuning.disable=intel-xe1-discrete-gemm-mmq-lo` to expose
the non-`_lo` kernels): on `Qwen3.5-0.8B-Q4_K_M` `pp2048` (`6433.0 t/s`, GPU
`862.4 ms`) `native_gemm_mmq_q5k` + `_res` is `156.5 ms` with `216` dispatches,
`18.1%` of the forward — the second-largest hotspot after `deltanet_seq`.

What it would take:

- A `Q5_K` arm in `crates/infr-vulkan/shaders/native_gemm_mmq_wide.comp` and its
  build set in `crates/infr-vulkan/build/shaders/gemm.rs` at `128x64`, with the
  `-DACT_LO` two-code build and the `_lo_joint` variant the other formats carry.
- Dispatch selection beside the other wide formats, and the format list in
  `docs/kernel-tuning/gemm.md` (`gemm.mmq_wide`) updated with it.
- Parity against the `native_gemm_mmq_q5k` path; the perf cell on the A770 is
  the reporter's to run (no A770 or A750 on the dev host).

Evidence: issue #246 table 1;

Related: `mmq_wide`'s `128x128` width is already known negative on discrete Xe1,
and the `64x64` `Q5_K` `mmq_lo`/`joint` builds already exist.
