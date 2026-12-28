# Whether to emulate the RX 7900 XTX's negative-times-zero product

2026-12-13.

The XTX's cooperative matrices move a sum with a negative activation times a
zero weight one f32 step toward minus infinity
(`docs/testing/gpu-tolerance/findings.md`, "The RX 7900 XTX's
negative-times-zero product on the AMD Windows driver"). Under RADV the fitted
accumulate explains it (`coopmat_rdna3_step`, `Order::CoopmatRdna3`), per
kernel.

Open:

- Whether AMD's Windows driver follows the same rule. Not tested.
- Whether the whole-model emulation (`CpuBackend::reference_emulating`) should
  model it. Plan 38 S2 decides that with plan 23.
- Weights of -0, and whether this is the first-row gap on Bonsai.

The probe is `probe_wmma` on `xtx-win/coopmat-neg-zero-parked` (`9ca40627`);
plan 38 says when the branch may go.
