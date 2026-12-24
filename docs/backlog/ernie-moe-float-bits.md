# ERNIE-21B's shipped decode differs from its forced-float run on the XTX

2026-12-02.

**Kind:** failing GPU test, pre-existing, not investigated.
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` fails on the RX
7900 XTX (AMD Windows driver, `INFR_TOL_REFCACHE=on`) with "ernie-21b-moe:
mmv_mw.moe_float (shipped on) changed the logits bits": the two runs build the
same kernels, and their logits differ. On `main` at `93f4ce23` it failed 6 of 6
runs; with plan 25 S1 applied it failed 2 of 3 and passed 1. Qwen3-0.6B passes
its half of the test.

- **Hypothesis, not shown:** run-to-run nondeterminism in that model's MoE
  decode (the one S1 pass says the two runs can match).
- **Alternatives:** a deterministic difference between the shipped and forced
  configurations that the kernel-name comparison cannot see (a tuning parameter
  or dispatch shape that changes no kernel name), which 6 of 6 failures on
  `main` fit better; or state one run leaves for the next in the same process (a
  cache, a pooled buffer's contents).
- **Next step:** run the ERNIE decode twice with the same configuration and diff
  the logits. Identical runs point at the configuration; differing ones at the
  op that is not deterministic.
