# Default-on kernels that fail accuracy go default off

2026-11-26.

**Kind:** audit owed, started with two parameters; the owner's instruction of
2026-11-26: "If there are other kernels that are default on now, that fail due
to accuracy we should also switch them to default off."

The tolerance gate passes 14 of 14 on the two GPUs here at their defaults, so
nothing default-on fails on the tiers we can run natively. The tiers we cannot
run natively take other kernels by default, and those have only been measured
when a pull request forced them:

- **The emulated-dot tier** (drivers that do not report the packed int8 dot as
  accelerated: Polaris, Vega, older Intel): since `924ea8822` every quantized
  Linear there runs on f32 (`linear.lineup = float`, `gemm.kq_fma` and
  `gemv.kq_fma` on). That lineup no longer mixes f32 with int8 Linears, where
  both parameters had failed or lost ground on gemma-3. But the tile with one
  running sum also missed gemma-3's `FloatNoCoopmat` row in pure-float runs
  (worst KL 4.01e-3 and 2.56e-3 against 1.8e-3), and today's 32-element order
  was measured on prompt 1 on the Raphael only (6.87e-4, inside). With the
  lineup as it is now only gemma-3 has run the gate. What is owed is in
  [`kq-fma-gemm-default`](kq-fma-gemm-default.md).
- **To do:** for every default that depends on a device fact (the tuning
  parameters in `tuning/families/` whose default is a rule, and every kernel
  tier chosen from capabilities: no f16 matrix units, no int8 dot at all,
  wave64-only, the integrated-GPU overrides), force that tier on the RX 7900 XTX
  and the integrated GPU where the hardware allows it and run the whole
  `gpu_seam_tolerance` gate. A parameter whose default-on value fails a row that
  its other value passes goes default off, with its figures in the changelog and
  here. One that stays inside its bound but sits further from the reference than
  its alternative is reported to the owner, not switched.
- **What forcing cannot show:** a driver's own code generation. A tier forced on
  RADV says what the kernels compute, not what a GCN card's driver does with
  them. Those rows need the hardware (the contributor has an RX 580).
- Which forcing knobs exist: `INFR_COOPMAT=0` (honoured by the test helpers
  since the PR #112 follow-up), `INFR_TUNE=<param>=<value>`, and the
  `kernels.vulkan.*` switches. A tier with no forcing knob is a gap to list.
