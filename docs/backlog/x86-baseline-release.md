# The released binaries' CPU baseline: checked in CI; floor decision open

2026-11-11.

**Tag:** release / CI · **Kind:** open decision

The released `x86_64-*` binaries are baseline builds, and every packaging step
(the `dist` legs and the `macos` job's x86_64 Apple one) checks it before
packaging (`.github/scripts/check-x86-baseline.sh`); the mechanism and the
disassembly evidence are in `docs/testing/ci-matrix.md`, "Things worth knowing
before editing it" and "The released binaries' CPU baseline".

**Decision, for the owner:** whether the baseline floor should be raised. The
options:

- Keep plain `x86-64`: runs on every x86-64 CPU. The f32 dots already recover
  their baseline cost through the runtime-dispatched FMA tier
  (`docs/internals/math.md`, "The f32 dots on baseline builds"); the other costs
  of a baseline build (no AVX2 autovectorisation of the scalar loops, `mul_add`
  outside `Dots`) are unmeasured, so no gain from v2 or v3 has been measured.
- `x86-64-v2` (SSE4.2, POPCNT): drops Intel before Nehalem and AMD before
  Bulldozer.
- `x86-64-v3` (AVX, AVX2, FMA, BMI1/2 and others): drops Intel before Haswell,
  AMD before Excavator, and AVX-less Pentium/Celeron/Atom parts, and would make
  the `Dots` FMA runtime dispatch unnecessary (a build with FMA compiles none).
