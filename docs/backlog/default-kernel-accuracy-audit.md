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
  accelerated: Polaris, Vega, older Intel): `gemm.kq_fma` (PR #112) failed
  gemma-3's row when forced and is now default off on every device (with no int8
  arm running, the compensated sum had fixed that float-row gap; S10 removed it,
  so the pre-plan-23 `FloatNoCoopmat` `TABLE` row reopens until S9 retires
  `TABLE`); `gemv.kq_fma` (PR #107, default on there) passes the whole gate
  forced but is further from the reference on gemma-3, inside its bound, so it
  stays on (the owner's rule: a kernel that passes its rows stays on). The
  figures are in [`kq-fma-gemm-default`](kq-fma-gemm-default.md).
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
