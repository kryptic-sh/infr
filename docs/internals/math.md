# `infr_core::math`: the same bits on every platform

`f32::exp`, `ln`, `ln_1p`, `tanh`, `powf`, `sin` and `cos` lower to the C
runtime, and the C runtimes disagree in the last bit: UCRT on Windows against
glibc on Linux, one glibc version against another, and so on. Every CPU output
computed through one of them inherits the disagreement, which is why some CPU
goldens used to carry one hash per operating system. `infr_core::math` replaces
them with functions that return the **correctly rounded** binary32 result — the
one nearest the exact mathematical value, ties to even — so there is exactly one
right answer, the same everywhere, and tests can take it from a multi-precision
library instead of from the code under test. The CPU bit-identity plan that
built it is closed; its record is
["The bit-identity phase's record"](#the-bit-identity-phases-record-2026-11-17)
below.

Every call site in the workspace uses it (slice S2, which changed every CPU
output once), and the lint `crates/infr-core/tests/no_platform_libm.rs` fails on
any platform math call in production code outside the module: there is no
allowlist.

## What it guarantees

| Function                                   | Correct rounding                                                                                 | Verified by                                              |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| `exp`, `ln`, `ln_1p`, `tanh`               | every binary32 input                                                                             | exhaustive test, all 2^32 inputs                         |
| `sin`, `cos`, `sin_cos`                    | every binary32 input                                                                             | exhaustive test, all 2^32 inputs                         |
| `powf`                                     | every input tested, not proven                                                                   | known answers, grid hash, review (below)                 |
| `ln_f64`                                   | deterministic binary64 (~100-bit double-double, not proven correctly rounded on all 2^64 inputs) | unit test across powers of 2, subnormals, and edge cases |
| `sigmoid`, `silu`, `gelu_tanh`, `softplus` | not correctly rounded: deterministic                                                             | the call sites' own expressions, see below               |
| the slice functions                        | equal to the scalar function                                                                     | exhaustive identity test, all 2^32 inputs                |

**Platforms.** The bits depend on nothing but IEEE 754 arithmetic, so they
should be the same everywhere. What has been run: Windows (MSVC) and Linux
(glibc, under WSL) on one AVX-512 Ryzen, each with `target-cpu=native` and with
a baseline `x86-64` build, all giving identical grid hashes. aarch64 runs in
CI's macOS job, where `grid_hashes` holds the same checked-in values.

**`powf`.** The fast path's error bound and the exact-result handling are argued
in `crates/infr-core/src/math/pow.rs`: `x^y` can be exactly a rounding boundary
(`11^7`, `66049^1.5`, `(2^-16)^9.375`), and those are detected with integer
arithmetic and rounded to even. What is NOT proven is that every inexact `x^y`
lies further than the accurate path's error (about `2^-90` relative) from a
boundary: there are 2^64 input pairs, so no exhaustive test, and the module
relies on no published worst-case bound. It is tested on the known-answer table
(mpmath, including RoPE's `theta^(-2p/d)` for the bases models use) and on the
grid, and review checked it against mpmath on the whole RoPE domain and on three
sets of 2^32 random pairs with no mismatch. Its production uses are RoPE's
frequencies (f32), which depend only on an op's shape so the caller can compute
them once rather than per element, and a pager workload shape, which is f64 and
has no counterpart here yet.

**The helpers** are the expressions the CPU backend's call sites write,
operation for operation, with the platform function replaced:
`sigmoid(x) = 1/(1 + exp(-x))`, `silu(x) = x/(1 + exp(-x))`, `gelu_tanh` as
`act_fn` writes it, `softplus(x) = max(x, 0) + ln_1p(exp(-|x|))` as the DeltaNet
scan writes it. Moving a call site onto one changes its bits only where the
platform function was wrong.

## Special values and NaN

**One NaN.** Every binary32 function, scalar and slice, returns exactly
`math::NAN` (`0x7fc00000`, the positive quiet NaN with no payload) — and
binary64 `ln_f64` returns `math::NAN_F64` (`0x7ff8_0000_0000_0000`) — whenever
its result is NaN: for any NaN input — quiet or signalling, any payload, either
sign — and for an invalid operation. The code selects it explicitly instead of
leaving it to the hardware, because x86 and AArch64 differ: x86 generates
`0xffc00000` for an invalid operation and propagates input payloads, AArch64's
default NaN is `0x7fc00000`. The grid hashes hash the real result bits, NaN
inputs of each kind included, so a NaN that slipped through would change them.

| Function    | Special results                                                                                                                                            |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exp`       | `exp(±0) = 1`; `+inf` from about 88.72 up and at `+inf`; `+0` from about -103.97 down and at `-inf`                                                        |
| `ln`        | `-inf` at `±0`, NaN for `x < 0` (`-inf` included), `+inf` at `+inf`, `+0` at 1                                                                             |
| `ln_f64`    | `-inf` at `±0`, `NAN_F64` for `x < 0` (`-inf` included) and any NaN, `+inf` at `+inf`, `+0` at 1                                                           |
| `ln_1p`     | `±0` at `±0`, `-inf` at -1, NaN below -1, `+inf` at `+inf`                                                                                                 |
| `tanh`      | `±0` at `±0`, `±1` beyond about 9.01 and at `±inf`                                                                                                         |
| `sin`       | `±0` at `±0`, NaN at `±inf`                                                                                                                                |
| `cos`       | 1 at `±0`, NaN at `±inf`                                                                                                                                   |
| `powf`      | C99 F.9.4.4: `x^±0 = 1` and `1^y = 1` for any `x`/`y` (NaN too); `±0`, `±inf` and `(-1)^±inf` per C99; a negative finite `x` with a non-integer `y` is NaN |
| `sigmoid`   | 1 at `+inf`, 0 at `-inf`                                                                                                                                   |
| `silu`      | `+inf` at `+inf`, `-0` at `-0`, **NaN at `-inf`**                                                                                                          |
| `gelu_tanh` | `+inf` at `+inf`, `-0` at `-0` and for large negative `x`, **NaN at `-inf`**                                                                               |
| `softplus`  | `+inf` at `+inf`, `+0` at `-inf`                                                                                                                           |

`silu(-inf)` and `gelu_tanh(-inf)` are NaN because the call sites' expressions
are: `x / (1 + e^-x)` is `-inf/inf` and `0.5 x (1 + tanh(...))` is `-inf * 0`
there (`helper_special_values` checks the helpers against those expressions on
the platform functions). The mathematical limits are 0 and `-0`. The helpers
keep today's NaN so the migration changes nothing but the platform's last bit;
whether an activation should map `-inf` to 0 is a separate decision (an `-inf`
activation input is already a broken forward). The owner kept NaN (2027-01-02):
an activation of `-inf` already means a broken forward, and returning the limit
would only hide it.

## Slices

`exp_slice` (in place), `exp_slice_to` (source to destination),
`exp_sub_slice(xs, m)` (`exp(x - m)` with the subtraction rounded to binary32
first, as a softmax over a row writes `(x - max).exp()`), `tanh_slice`,
`sigmoid_slice`, `silu_slice` and `gelu_tanh_slice`. Each runs, per element, the
same branch-free function the scalar version IS: only `+ - * /`, conversions,
comparisons used as selects and table lookups by integer index, no intrinsics
and no `std::simd`. So a slice equals its scalar function element for element on
every target, whatever the compiler vectorizes it into; the identity is tested
on all 2^32 inputs at every SIMD tier (below), and every CI system hashes the
slices' output on the grid. A call site whose expression is not one of these
forms (`(v * scale - max).exp()`, say) computes the argument into a buffer
first: the binary32 operations are the same, so the bits are too.

What makes them vectorize: no data-dependent control flow. Out-of-range inputs
are clamped before the arithmetic and the clamped ends produce the special
results by themselves (`e^89` rounds to `inf`, `e^-104` to 0, `tanh(9.1)` to 1);
only NaN is selected afterwards. An earlier version that selected `inf` and 0
after the fact compiled to a branch around the arithmetic and did not vectorize
at baseline at all. `ln`, `ln_1p`, `sin`/`cos` and `powf` have no slice form:
none is on a per-element hot path. RoPE's frequencies depend only on an op's
shape: `rope_freqs` computes them once per op and `rope_sin_cos` turns each
angle into its sine and cosine with one reduction, for every RoPE variant on the
CPU.

### Tiers, chosen at run time

The slice loops are compiled once per SIMD tier (`math::Tier`): `baseline` (the
build's own target: SSE2 for a baseline x86-64 build, NEON on aarch64), and on
x86-64 `avx2` and `avx512` (F, DQ, VL, BW), each the same loop inside a
`#[target_feature]` function (`src/math/slices.rs`). The first call picks the
widest tier the CPU has (`is_x86_feature_detected!`), so a binary built for
baseline x86-64 — the released binaries and CI — still runs four or eight
binary64 lanes where the CPU has them. FMA instructions may be available to the
compiler in the wide tiers (enabling `avx512f` implies the `fma` target feature,
and a `target-cpu=native` build has FMA in every tier). The bits do not depend
on that: Rust never contracts `a*b + c` into a fused operation without an
explicit `mul_add`, which this module never calls, and never reassociates
floating-point operations. The tiers are the same source performing the same
operations per element in the same order, so they give the same bits by
construction; the exhaustive tier-identity tests below would fail if a tier
contracted or reordered anything.

**Capping the tier.** The slices run at `infr_core::simd::active`'s tier, the
one every SIMD dispatch in the CPU backend asks too: the widest the CPU has,
under the ceiling `kernels.cpu.max_tier` (`INFR_CPU_MAX_TIER`: `scalar`, `avx2`,
`avx512`, `avx512vnni`, and on aarch64 `dotprod`). The slices have no VNNI form,
so `avx512vnni` runs their AVX-512 loops, and `scalar` and `dotprod` their
baseline ones. `STATE` in `crates/infr-core/src/simd.rs` packs both the active
tier and the `CAPPED_BIT` into one `AtomicU8` (`Release`/`Acquire`), so
`active()`, `allows()`, and `capped()` never observe a torn pair across a
concurrent `simd::set_max`. It is a process-wide debug switch: every CPU backend
applies its value when it is built (`simd::set_max`; unset means no ceiling), so
tests that mutate or assert on the ceiling hold
`infr_core::simd::SimdTierGuard::new()`, a re-entrant RAII mutex/condvar guard
that serializes concurrent ceiling tests across threads and restores `None` on
drop so CPU test binaries run in parallel without `--test-threads=1`. A ceiling
above what the CPU has runs the CPU's widest tier, and so does another
architecture's tier: every name loads on every architecture, and a foreign tier
ranks above all of this architecture's. A misspelt name is a configuration error
at load, from the file, `--set` or the environment alike. It changes only speed;
it exists so the narrow paths every aarch64 machine and every pre-AVX2 x86 CPU
runs can be measured and tested on a machine with wider ones. In a
`target-cpu=native` build `baseline` is the native code, so a baseline
measurement needs a baseline build (`RUSTFLAGS="-C target-cpu=x86-64"`).

**The two-lane path.** With two binary64 lanes and no gather, the loop the
compiler vectorized was slower than the C runtime's scalar `expf` (1.77 against
1.09 ns per element). Three things closed most of it, each checked to leave
every result bit unchanged (correct rounding makes that the natural check: any
correctly rounded variant has the same bits) by the exhaustive tests:

- `exp`'s binary64 value takes a 256-entry table and a degree-4 polynomial by
  Estrin's scheme instead of 64 entries and degree 6 by Horner (a shorter
  dependency chain), and builds `2^(k>>8) * T` by one integer addition to the
  table entry's bits (`exp.rs` has the error bound). The tables stay literals
  from the generator; two derived arrays are computed at compile time by exact
  bit arithmetic and one rounded division per entry.
- The baseline tier writes its loop in blocks of four elements, which the SLP
  vectorizer packs into two-lane vectors where the loop vectorizer judged the
  `exp` loop unprofitable and left it scalar (`NARROW` in `slices.rs`; two and
  eight were slower).
- `sigmoid`, `silu` and `gelu_tanh` take two passes per 64 elements, at every
  tier: the `exp`/`tanh` lanes into a buffer, then the binary32 division and
  products in a plain loop at twice the lanes the binary64 part has. The
  operations are the helpers' own (`sigmoid_finish` and the like), so the bits
  are the same; it was faster at every tier than one fused loop.
- Scalar `ln_1p` on a baseline build took 16.5 ns per call against 6.7 natively,
  on inputs that never reach its `x >= 2^24` branch; with that branch out of
  line (`ln_1p_big`) it takes 6.4. Presumably the compiler had been computing
  the branch's division speculatively.

The division in `sigmoid`/`silu` stays: the result must be the correctly rounded
binary32 quotient of `x` and `1 + e` (the call sites' own expression). A
reciprocal times `x` rounds twice and differs from it on some inputs; the
binary64 quotient rounded to binary32 is identical (double rounding is innocuous
for a binary32 division done in binary64) but a binary64 division has half the
lanes of a binary32 one (not measured here). No cheaper form with the same bits
was found; the two-pass loop instead runs the binary32 division four lanes wide.

## Identity across tiers, threads, row counts and architectures

The CPU bit-identity plan's S3 and S4 ("The bit-identity phase's record", below)
extend the guarantee from this module to the whole CPU backend. What is proven,
and how:

- **Every SIMD tier.** `kernels.cpu.max_tier` (`scalar`, `avx2`, `avx512`,
  `avx512vnni`, `dotprod`; `infr_core::simd`) caps every run-time dispatch in
  the CPU backend and the slices above.
  `crates/infr-cpu/src/kernels/tier_tests.rs` runs every quantized kernel family
  (one-row and batch, Q2_K to Q8_0, the IQ and ternary formats, the
  native-32-block family, MXFP4, NVFP4, Q4_K's 2- and 8-row tiles, the 8-row
  Q8_0/Q5_0 tile) through its dispatcher at each tier the host has and holds it
  to the scalar tier's bits, on inputs that reach the int8 extremes, both zero
  signs, subnormals and every code pattern, and checks which tier each
  dispatcher took. One family differed (AVX-512 Q8_0, fixed in S4; see the
  golden table below). The f32 dots (`dot`, `dot_n`, `dot_mn`, `dot_f16`,
  `dot_bf16`, `axpy`, `mul_add_into`, `dequant_dot_rows`) have one source that
  fixes the order of every `mul_add` and of the lane sum; on a build without FMA
  they run an FMA compilation of it (below), held to the scalar bits the same
  way and checked to be fused at every tier. The exceptions outside reference
  mode are `dot_f16` and `dot_bf16` from the `avx512` tier up (which sum 16
  lanes wide) and the five x86-64 cross-block vector-accumulated Bonsai `Q8x32`
  families (`Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`, `PQ1_0`), which are held to
  analytical `f32` summation bounds instead (`reference = true` stays
  bit-identical across every tier and architecture).
- **Every op, tier and thread count.** `crates/infr-cpu/tests/op_hashes.rs`:
  every `Op` variant, one checked-in hash per case at every tier and at 1, 2, 3,
  7, 33 and the machine's threads. The F16 and BF16 `Linear` and `MoeFfn` cases
  and the five Bonsai `Q8x32` `Linear` cases (`Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`,
  `PQ1_0`) run in reference mode, so this does not cover their non-reference
  vector-accumulated dots. The packed VNNI GEMMs and the MoE expert tiles are
  covered there (they have no scalar form of their own to compare with).
- **Every prefill chunk height** for the dense families
  (`crates/infr-llama/tests/support/row_identity.rs`): the same ids and the same
  bits in everything the last position and the decode steps write, at heights
  512, 7, 3 and 1, on Qwen3, gemma-3, Qwen3.5, LFM3, ERNIE-4.5 and SmolLM3 and
  on the synthetic LFM3 file in CI, and since one-row `Op::MoeFfn` takes int8
  activations (2026-11-18) on ERNIE-4.5-21B-A3B and Qwen3-30B-A3B (Windows and
  Linux).
- **Windows and Linux** reproduce all of the above with the same values. aarch64
  runs the scalar kernels and, for Q4_K, Q6_K and Q8_0, the NEON `dotprod`
  kernels (below); CI's macOS jobs run `tier_tests` and `op_hashes` at both
  tiers there.

**What "L2 proven" covers, exactly.** Run on one AVX-512 VNNI machine (Ryzen 9
9950X3D), Windows and Linux under WSL:

- every quantized kernel family's dispatcher at every x86 tier, both of its
  compilations, against the scalar kernel bit for bit (`tier_tests`, with the
  five x86-64 cross-block Bonsai `Q8x32` families held to an analytical `f32`
  summation tolerance);
- every `Op` variant at every tier and at 1, 2, 3, 7, 33 and 32 threads
  (`op_hashes`, its F16/BF16 `Linear`/`MoeFfn` cases and five Bonsai `Q8x32`
  `Linear` cases in reference mode), including every KV cache format the CPU
  backend implements (F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL,
  Turbo2/3/4) written and read back, and one shape past each pool size threshold
  (a decode `Op::Linear` whose rows per task range over `DECODE_ROWS_MIN..=MAX`,
  a decode attention over a deep f16 prefix read in place, a lightning indexer
  with several score tasks);
- prefill chunk heights 512, 7, 3 and 1 on six cached dense models, and in CI on
  the synthetic LFM3 with f32 weights and with Q4_K, Q5_0 and Q8_0 weights;
- `f32::mul_add` correctly rounded on native and baseline builds
  (`tests/mul_add_exact.rs`), which the f32 dots' identity across builds rests
  on, and the f32 dots' FMA tier equal to the C runtime's `fmaf` path and fused
  on a baseline build (`tier_tests`).

**By reading only:** that no parallel split reduces across tasks for shapes
larger than the suite's (the threshold cases cross each threshold once, not
every chunk count); that `Op::MoeFfn`'s expert tiles are identical across thread
counts at real model sizes (the suite's MoE cases are small); the packed VNNI
GEMMs against the per-row kernels on shapes other than the suite's. **Not
covered:** other x86 microarchitectures (the tiers are the same code on any of
them; a CPU whose `fmaf` or hardware FMA were incorrect would not be), and
aarch64, whose first runs are CI's macOS jobs.

**The architecture audit (L3).** Float `min`/`max` return either zero when given
`+0` and `-0`, and x86 and AArch64 lower them differently; NaN handling is
specified (the other operand). Every production use in the CPU backend and
`infr_core` was read:

| Site                                                                    | Can a zero sign reach an output bit?                                   |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| q4_1/q5_1 KV quantizers' block minimum (`kvquant.rs`)                   | **yes**: the stored `min`'s sign bit. Fixed: `min_max` keeps the first |
| softmax, attention, MLA, router, sinkhorn and `CompressPool` row maxima | no: the max only offsets `exp(x - max)`, and `exp(±0)` is 1            |
| lightning indexer `d.max(0.0)`                                          | no: the term is added to a sum that starts at `+0`                     |
| SwiGLU clamp `gate.min(limit)`, `up.clamp(-l, l)`                       | no: `limit` is never zero; `clamp` is comparisons                      |
| int8 quantizers' `max(abs(x))`                                          | no: `abs` makes every zero `+0`                                        |
| `softplus`, ReLU-like `if x > 0.0 { x } else { 0.0 }`                   | no: written as comparisons already                                     |

Also checked: float-to-int casts saturate (defined), `f64 as f32` rounds to
nearest, `sqrt`/`round`/`floor`/`ceil`/`trunc` are exact (where `round` is a C
runtime call, the result is still the exact one), integer accumulators wrap the
same everywhere, and the hashes never depend on `usize` width or byte order
(FNV-1a over little-endian bytes). Two more sites gave results that depended on
the standard library's unstable sort rather than on the input: `Op::Sample` and
the host sampler's top-k path ordered equal logits arbitrarily. Both now break
ties by token id.

**Speed: what the ceiling costs when it is not set.** The first version of the
switch asked the ceiling at every dispatch (`simd::allows`, one load and a
compare). On a `target-cpu=native` build that was a real cost: `origin/main`'s
`is_x86_feature_detected!` is a compile-time constant there, so its dispatchers
were bare calls to the widest kernel. gemma-3-1b's pp512 fell 3-8%
(`Linear m=511 1152x6912 Q5_0`: medians of 16 per-call times 11.81 ms on main,
12.38 with the check, 11.71 with the check put back to the constant). Hoisting
the check to once per op, or keeping the narrow tiers out of line, recovered
part of it, not all. What did: two compilations of the whole interpreter
(`CpuBackend::execute_with::<CAPPED>`), chosen once per graph from
`infr_core::simd::capped()`. With no ceiling the interpreter is `main`'s code
with every dispatch the constant; under a ceiling every dispatch asks it, on
every thread (`crate::simd` in `infr-cpu`).

Measured 2026-11-17 on Windows, `infr bench --dev cpu`, three binaries
interleaved per round (`main` = `origin/main`, `head` = the branch with the
per-dispatch check, `after5` = the branch as committed), eight rounds of three
reps each, per-round medians in t/s, native builds; no other build, test or GPU
job running (`tasklist`), desktop apps idle:

| Model, run           | `main`                                                         | `head`                                                         | `after5`                                                       |
| -------------------- | -------------------------------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------- |
| gemma-3-1b-it, pp512 | 545.6, 579.3, 568.2, 600.5, 575.3, 563.7, 564.5, 559.7         | 560.8, 559.0, 557.2, 583.2, 556.9, 538.5, 560.7, 544.0         | 558.0, 572.1, 593.5, 594.1, 549.5, 561.4, 550.8, 590.4         |
| gemma-3-1b-it, tg64  | 41.0, 41.1, 41.2, 39.2, 41.6, 40.4, 41.2, 41.4                 | 44.9, 45.1, 44.1, 46.2, 43.9, 42.6, 44.9, 46.1                 | 46.4, 46.5, 45.4, 46.3, 46.2, 45.3, 46.0, 46.6                 |
| Qwen3-1.7B, pp512    | 1112.7, 1106.5, 1102.6, 1098.2, 1110.1, 1114.1, 1114.2, 1110.6 | 1100.5, 1108.6, 1139.5, 1097.2, 1129.3, 1126.4, 1079.6, 1076.5 | 1142.1, 1142.2, 1099.1, 1052.8, 1131.6, 1126.9, 1115.1, 1112.8 |
| Qwen3-1.7B, tg64     | 55.8, 55.9, 57.4, 53.6, 56.6, 53.7, 54.3, 55.2                 | 54.3, 56.4, 56.4, 56.9, 56.0, 55.6, 50.5, 55.5                 | 55.0, 57.2, 57.3, 54.9, 57.8, 55.0, 54.2, 54.5                 |

Read the rounds in pairs (each round ran the three builds back to back), because
a criterion on middle values and ranges does not separate these builds: `head`'s
gemma-3-1b pp512 middle value sits inside `main`'s range too. Paired against
`main` on gemma-3-1b pp512, `head` is below in 7 of 8 rounds (the delta is in
`perf/cpu.md`); `after5` is below in 5 of 8, a mean difference of +1.6 t/s
(+0.3%), with middle values (the mean of the 4th and 5th of 8) 566.8 against
566.4. On Qwen3-1.7B pp512 `after5` is below in 2 of 8 (the delta is in
`perf/cpu.md`). So the fix shows no measurable cost at this protocol's
resolution, which is about ±2%; a smaller cost would not be seen. Decode is the
same on Qwen3 and faster on gemma in every round. That gemma decode gain is not
traced: it shows only on the native builds (the baseline pair below is level),
which points at code generation or layout under `target-cpu=native` and not at a
change in sampling or the KV quantizer, which would show on both. The baseline
builds (`-C target-cpu=x86-64`, where `main`'s check was a run-time load
already), main against after, same protocol:

| Model, run           | `mainbase`                                             | `afterbase`                                            |
| -------------------- | ------------------------------------------------------ | ------------------------------------------------------ |
| gemma-3-1b-it, pp512 | 387.2, 375.6, 374.5, 369.9, 379.0, 382.4, 370.6, 382.8 | 380.1, 374.4, 376.3, 367.7, 379.4, 371.3, 371.2, 369.7 |
| gemma-3-1b-it, tg64  | 40.4, 40.6, 42.1, 38.7, 40.9, 39.6, 41.6, 41.0         | 40.5, 42.0, 40.2, 40.8, 39.9, 41.3, 41.3, 39.5         |
| Qwen3-1.7B, pp512    | 330.3, 335.0, 335.8, 333.1, 329.6, 328.5, 317.7, 322.1 | 329.8, 327.0, 334.3, 331.1, 330.3, 327.9, 318.5, 321.4 |
| Qwen3-1.7B, tg64     | 47.3, 49.6, 50.9, 51.0, 49.7, 51.1, 49.2, 50.0         | 50.4, 46.7, 47.2, 50.4, 50.1, 51.0, 50.1, 46.7         |

Paired the same way, both lean toward `main` by less than the protocol resolves:
gemma-3-1b pp512 is below in 5 of 8 rounds (the delta is in `perf/cpu.md`),
middle values 372.9 against 377.3; Qwen3-1.7B pp512 is below in 6 of 8 (the
delta is in `perf/cpu.md`), middle values 328.9 against 329.9; decode level. So
a cost of about 1% on baseline builds is neither shown nor ruled out.

### aarch64: the `dotprod` tier

aarch64 has two tiers: `scalar` and `dotprod`, NEON with Armv8.2's dot-product
extension (`sdot`), which every Apple M-series core and recent Arm server cores
have. On macOS (`aarch64-apple-darwin`) `dotprod` is part of the target's
baseline features, so the uncapped dispatch is a compile-time constant there, as
on an x86-64 `target-cpu=native` build; on other aarch64 targets (Linux, and
iOS, whose target has only `neon`) it is the standard library's cached run-time
test. There is no separate `neon` tier because no kernel needs NEON without
`sdot`, and no `i8mm` tier: its intrinsics (`vusdotq_s32`, `vmmlaq_s32`) are not
stable Rust yet, and `sdot` already takes Q4_K's and Q6_K's unsigned codes as
signed bytes.

The NEON kernels (`crates/infr-cpu/src/kernels/neon.rs`) cover Q4_K, Q6_K and
Q8_0, one-row and batch; the Q4_K 2- and 8-row tiles run the batch kernel row by
row. Each turns the weight codes into signed bytes (Q4_K nibbles as they are,
Q6_K codes less 32, Q8_0 bytes as they are), takes each sub-block's integer dot
with `sdot`, and finishes with the scalar kernel's own integer and float lines,
so the bits are the scalar kernel's (each helper states its integer bound;
nothing wraps). The batch kernels decode the weight row once and dot four
activation rows per weight load. Every other family (Q2_K, Q3_K, Q5_K, IQ4_XS,
the grid and ternary formats, the native-32-block family, MXFP4, NVFP4) and the
f32 dots still run their scalar kernels on aarch64, and there is no packed GEMM
there (the packed layout is the VNNI kernels');
[`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md) lists them.

**Speed**, scalar against `dotprod` on one machine. CI prints both figures on
every run, each line with a fixed prefix to `grep` for: the kernels as `kbench:`
lines in the `macos` job (step "Kernel timings by SIMD tier"), the whole model
as `mbench:` lines in its "Whole-model CPU speed by SIMD tier" step (pushes to
`main` and manual runs only). Both only report: a slow run fails neither, and
the bench step never fails the workflow. On a Mac, from a checkout:

```sh
# The kernels, every tier in one process.
cargo test --release -p infr-cpu --lib kernels::bench -- --ignored --nocapture
# The whole model: the scalar kernels, then the NEON ones (no ceiling).
cargo build --release -p infr-cli
INFR_CPU_MAX_TIER=scalar ./target/release/infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev cpu -p 512 -n 0 -r 3
./target/release/infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev cpu -p 512 -n 0 -r 3
```

(and the same pair with `-p 0 -n 64` for decode; alternate the two runs a few
times rather than taking one of each.)

`kernel_speed_by_tier` times each kernel's dispatcher at every tier the CPU has
in one process: 256 weight rows of 2048 elements against one activation row
(one-row kernels) or a batch of 16 (batch kernels), nine interleaved rounds,
reporting each tier's median. For a batch kernel `ns/row` is per weight row and
activation row pair, so the two kinds' absolute figures are comparable.

Two runs so far, both on CI's `macos-15` (GitHub-hosted Apple Silicon) runner on
2026-11-19, release. The first at commit `a9bbc3ed`, the second at `bd599f6a`
(after the batch tiles' scale unpacking was hoisted out of the per-activation
loop). The per-kernel table is in `perf/cpu.md`.

Shared runners: the ratio within a run is the result; the nanoseconds are not
comparable across runs or machines. The two runs show why: they ran on different
runner sessions whose scalar baselines differ by 20 to 70%. Q6_K gains most
because its scalar one-row kernel decodes the 6-bit codes slowly, element by
element; Q8_0 gains little either way, its scalar kernel being a plain byte
product the compiler already vectorizes well. With baselines moving this much
from run to run, two runs cannot attribute those moves to the hoist: its own
effect is unresolved by this data
([`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md) records the
controlled comparison that would settle it).

**Whole model**, the bench job of the second run: `unsloth/Qwen3-0.6B-GGUF`
Q4_K_M, `infr bench --dev cpu`, release, three interleaved rounds of `-r 2`,
`scalar` = `INFR_CPU_MAX_TIER=scalar`, `uncapped` = the `dotprod` tier. The
table is in `perf/cpu.md`.

On a shared GitHub Apple Silicon runner, one model, three rounds, decode gains
most and prefill gains less. Decode runs the one-row kernels, where the ratios
are largest. Prefill gains less, presumably (an inference, not measured: no
per-op profile was taken) because aarch64 has no packed or tiled GEMM yet, so
its batch kernels are the weaker ones, and the families still scalar and the
work outside the int8 kernels take a larger share; pp512 on Qwen3-0.6B is low
next to x86, which also points at the GEMM as where prefill time still is.
[`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md) lists what is left.
The job took about 11 minutes, most of it the cold release build. A real Mac's
numbers are requested on issue 100, with the commands above.

## The f32 dots on baseline builds: the FMA tier (S6)

The f32 dots (`kernels::Dots`: `dot`, `dot_n`, `dot_mn`, `dot_f16`, `dot_bf16`,
the value sums `axpy` and `mul_add_into`, and `dequant_dot_rows`, the
f32-activation expert GEMM) are `mul_add` chains in one fixed order: 8 lanes,
lane `i % 8` taking element `i`, the lanes folded by `iter().sum()`, an `n % 8`
tail done serially. The exceptions outside reference mode are production
`dot_f16` and `dot_bf16` at the `avx512` tiers (16 lanes wide) and the five
x86-64 cross-block vector-accumulated Bonsai `Q8x32` kernels (`Q2_0`, `PQ2_0`,
`PTQ1_0`, `Q1_0`, `PQ1_0`), which sum in another order
([`perf/cpu.md`](../perf/cpu.md)). On a build whose target has FMA
(`target-cpu=native` here, and aarch64) `mul_add` is the instruction. On a
baseline x86-64 build (the released binaries and CI) it is a call to the C
runtime's `fmaf` per element: exact, so the bits are the same, but attention's
scores and value sums, reference mode, MLA's value sum and every f16/bf16/f32
weight ran several times slower than a native build on the same CPU.

**What changed.** Each dot's body is written out twice (`fma_twin!` in
`kernels/dots.rs`): once as the scalar function, once inside
`#[target_feature(enable = "avx2,fma,f16c")]`. Same operations in the same
order, all fused, so the same bits. Which one runs is chosen once per graph, not
per call: the interpreter resolves a `Dots` token at its start
(`Dots::resolve_with::<CAPPED>(reference)`, which checks the CPU's FMA flag on a
build without FMA and the AVX-512 tier on x86-64 outside reference mode and,
under a `kernels.cpu.max_tier` ceiling, asks the ceiling) and every op's loops
call its methods, a branch on a register. A kernel task that runs outside the
interpreter (the MoE expert GEMM, the lightning indexer) resolves its own. A
`Dots`' fields are private and only `resolve_with` (which `resolve` calls) sets
them, after checking the CPU, so the `unsafe` calls behind them cannot be
reached on a CPU without the features. A build with FMA compiles no FMA
dispatch: every f32 method is the scalar function there. On x86-64 the AVX-512F
field of the 16-wide f16 and bf16 dots is always there.

The first version tested three CPU features inside every call, in attention's
per-key and per-value loops and `Linear`'s per-row loop; the token removes that.

**Tier placement.** The FMA code belongs to the `avx2` tier: it runs at a
ceiling of `avx2` or above and not at `scalar`. Rather than adding FMA and F16C
to what the `avx2` tier requires (which would push a CPU that reports AVX2
without them, a VM that hides FMA say, down to the scalar kernels for every
family), the flag tests AVX2, FMA and F16C together: such a CPU keeps its AVX2
int8 kernels and runs the dots' scalar code. No shipped Intel or AMD CPU with
AVX2 lacks either.

**Why not wider.** The 8 accumulators fill one ymm register; a 16-lane AVX-512
form would be a different association and different bits, so there is none.

**f16 in both directions.** `dot_f16` widens each chunk of eight weights with
one `vcvtph2ps` on any build that has F16C, native included: `half`'s
per-element `to_f32` is not merged into one wide conversion by the compiler, and
the native f16 dot had been three times slower than the baseline FMA tier. The
f16 KV write (`Op::WriteKv` into an f16 cache) narrows eight values with one
`vcvtps2ph` (round to nearest even) instead of `half::f16::from_f32` per
element, which on a baseline build also tested for F16C per element. Both
conversions give `half`'s bits: the widening is exact, and the narrowing was
compared with `half`'s software conversion (`from_f32_const`, which never uses
F16C) on all 2^32 f32 inputs at every tier and uncapped, on Windows native and
baseline and WSL native and baseline: 21,474,836,480 conversions per run, every
result equal, NaNs included (the hardware quiets a signalling NaN and keeps the
top of the payload, as the software path does).

**Two codegen traps, measured.** Writing each body once as an
`#[inline(always)]` function behind both entry points made rustc inline the
whole body into every call site on the native build, and `Op::Attention`'s time
in a Qwen3-1.7B pp512 doubled (3.0 to 6.0 ms per call) while every other op
stayed level; the scalar functions keep the inlining attribute the dots always
had. And the bf16 dot indexed its weight bytes and activations one at a time,
with a bounds check each; reading them in eight-element chunks (same operations,
same bits) made it four times faster on both builds (below).

**Tests.** `kernels/tier_tests.rs` runs every dot (and the f16 narrowing) at
every tier this CPU has and uncapped, against the scalar tier's bits, on lengths
that leave every remainder of 8, with both zeros, subnormals, values that
cancel, and pairs where `a·b + c` rounded twice differs from the fused result;
it also asserts each dot returns the fused value on those pairs at every tier.
On a baseline build that holds the FMA code to the C runtime's `fmaf`. Planted:
an unfused lane loop in the FMA `dot` failed both tests at `avx2` and above; an
unfused `axpy`, and an unfused tail in `dot`, failed the fused test at every
tier. A bit flipped in the FMA `dot`'s result was seen by `op_hashes` in 23
cases (attention, every KV format, the f32 `Linear`s, reference mode, MLA) and
one in `dot_n`'s in 24 (attention, the KV formats, the MoE router), each at
`avx2`, `avx512` and `avx512vnni` (uncapped) and at 1, 2, 3, 7, 33 and 32
threads, never at `scalar`. No op hash and no golden changed.

**Speed of the dots** (`bench_float_dots` in `tier_tests.rs`, one thread, median
ns per element of 15 interleaved rounds, 2026-11-18, with the other agent's GPU
test spinning one core; "C runtime" is the scalar code on a baseline build,
which calls `fmaf` or tests for F16C per element; on the native build both
columns are the same code):

| Kernel, length                | baseline, C runtime | baseline, FMA tier | native |
| ----------------------------- | ------------------: | -----------------: | -----: |
| `dot`, 128                    |                1.07 |              0.252 |  0.243 |
| `dot_n::<4>`, 128             |                1.01 |             0.0620 | 0.0574 |
| `dot_f16`, 4096               |                2.00 |             0.0869 | 0.0837 |
| `dot_bf16`, 4096              |               0.959 |             0.0867 | 0.0839 |
| `axpy`, 128                   |                1.08 |              0.127 | 0.0355 |
| `dequant_dot_rows` Q4_K, 4096 |                1.09 |              0.179 |  0.115 |
| f16 KV narrowing, 4096        |                1.64 |             0.0867 | 0.0540 |

Before the token and the f16 changes (an earlier quiet window): the FMA tier's
lone `dot` cost 0.243 against the native 0.226 (7% more, from the three feature
tests per call; now 4%, the call the baseline caller cannot inline), the native
`dot_f16` 0.321 and `dot_bf16` 0.362, and the f16 narrowing on the native build
0.155 (the C-runtime column above is the baseline build before). The short
`axpy` and `dequant_dot_rows` still trail the native build: their FMA copies are
separate calls, and `dequant_dot_rows` decodes its spans in baseline code.

**What it buys a forward.** Per-op profile of one Qwen3-1.7B Q4_K_M pp512
(`INFR_PROF_OPS=1`, the last of two reps, 16 threads, three alternations, the
other agent's GPU test spinning one core): the `Attention` and `WriteKv` times
are in `perf/cpu.md`.

`infr bench --dev cpu` (three reps a run, tok/s), Windows, re-measured on a
quiet machine on 2026-11-19: no other build, test or model run, the process list
read before every round (only an idle, hung `cargo test` of another project was
present, at no CPU). "Before" is `f8b70055` (the parent of `65c99e45`, which
added the tier), "after" is `1b16e66b` (the tier and its follow-ups, before the
activation split; `docs/internals/cpu-activations.md` measures the split from
the same rounds). Release builds, native (`target-cpu=native`) and baseline
(`-C target-cpu=x86-64`); six binaries in each of twelve rounds, their order
reversed every other round:

| Model, run                | baseline before                                                                    | baseline after                                                                                 | native before                                                                                  | native after                                                                                   |
| ------------------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Qwen3-1.7B pp512          | 334.2, 333.2, 334.1, 334.2, 332.5, 333.7, 335.2, 331.7, 332.2, 333.6, 332.5, 334.8 | 1028.5, 1025.8, 1042.2, 1023.9, 1030.8, 1027.3, 1032.0, 1041.0, 1044.8, 1021.7, 1032.5, 1025.2 | 1141.6, 1105.5, 1152.5, 1140.3, 1114.8, 1136.4, 1112.8, 1151.6, 1113.2, 1112.2, 1100.2, 1160.6 | 1125.5, 1158.2, 1149.8, 1147.5, 1151.7, 1140.4, 1146.9, 1145.5, 1145.9, 1144.0, 1114.2, 1121.7 |
| gemma-3-1b-it pp512       | 369.3, 378.5, 380.2, 380.9, 383.2, 374.3, 378.4, 381.4, 380.5, 383.9, 381.9, 380.8 | 580.7, 590.1, 592.5, 592.7, 592.4, 578.8, 586.3, 581.6, 589.3, 588.4, 592.2, 587.8             | 591.8, 586.2, 595.9, 587.7, 583.9, 596.0, 592.1, 590.8, 601.5, 592.9, 597.8, 598.0             | 595.6, 596.6, 596.6, 590.9, 590.0, 596.6, 588.7, 597.5, 594.8, 590.9, 601.0, 601.7             |
| Qwen3-1.7B tg64           | 52.2, 52.1, 51.9, 52.2, 52.2, 52.2, 52.5, 52.3, 51.8, 52.7, 52.0, 51.9             | 53.7, 52.5, 52.6, 53.2, 53.6, 53.2, 52.7, 52.0, 52.2, 52.9, 52.6, 52.6                         | 57.5, 58.7, 58.0, 57.8, 57.6, 57.9, 58.1, 58.1, 58.1, 57.4, 58.0, 58.1                         | 57.8, 57.4, 57.2, 57.9, 57.0, 58.0, 57.4, 57.4, 57.8, 58.3, 57.6, 57.7                         |
| Qwen3-0.6B tg64 reference | 14.8, 15.0, 14.8, 14.9, 14.8, 14.8, 14.8, 14.8, 14.8, 14.8, 14.7, 14.9             | 28.3, 28.4, 28.3, 27.9, 28.2, 28.2, 28.2, 28.4, 28.2, 28.1, 27.8, 28.1                         | 26.0, 26.2, 26.3, 25.8, 26.1, 25.6, 25.8, 26.1, 25.9, 26.1, 25.9, 26.0                         | 25.9, 26.2, 26.2, 25.9, 26.2, 26.1, 25.7, 26.0, 26.1, 25.7, 25.8, 26.0                         |

**The noise.** The same native binary against a copy of itself, five paired
rounds of the same protocol: paired differences of -1.8 to +3.2% on single
rounds, medians -0.9% (Qwen3-1.7B pp512), +0.2% (gemma-3-1b pp512), +1.05%
(Qwen3-1.7B tg64), +0.2% (gemma-3-1b tg64), +0.4% (reference tg64). Here and
below, differences and medians are computed from the values as the table shows
them. So a median under about 1% is no measurable change here.

**The native build is level.** Paired after against before, median of the
twelve: Qwen3-1.7B pp512 +0.95% (after lower in 4 of 12), gemma-3-1b pp512 +0.5%
(3 of 12), Qwen3-1.7B tg64 -0.7% (8 of 12), reference tg64 -0.2% (6 of 12 lower,
2 tied).

**The baseline build** gains on Qwen3-1.7B prefill, gemma-3-1b prefill and
reference-mode decode (the deltas are in `perf/cpu.md`); production decode is
level (+1.25%). Against the native build of the same commit it is at 90% on
Qwen3-1.7B prefill (median paired -9.6%, 12 of 12), 99% on gemma-3-1b prefill
(-1.0%), 92% on Qwen3-1.7B decode (-8.4%) and 90% on gemma-3-1b decode (-9.7%);
what is left is outside the f32 dots
([`cpu-fma-tier-left`](../backlog/cpu-fma-tier-left.md)).

**Reference mode runs faster on the baseline build**, 8.1% (median paired, 12 of
12), and the native build was as slow before the tier (median 26.0 on both), so
the tier did not introduce it. The cause is the weight decode, not the dot: with
each reference-mode `Linear`'s two halves timed separately (a scratch build; the
per-op profile does not time that branch at all, it `continue`s past the timer),
the f32 dots take the same time on both builds and `bytes_to_f32` (the per-row
Q4_K and Q6_K dequantization to f32) takes 8 to 17% more on the native one:
summed over threads per decode call, the 1024x3072 Q4_K rows 2.0-2.1 ms native
against 1.8 ms baseline, the Q6_K output head 115-117 ms against 106-107 (four
rounds each, Qwen3-0.6B tg64).

## The determinism rule

Inside the module only binary64/binary32 `+ - * /`, `sqrt`, comparisons,
conversions, and integer and bit operations. No `mul_add`, no standard-library
or C-runtime math, no table computed at run time (two are derived at compile
time from generated ones, by the same operations), and no arithmetic that
depends on target features (the tiers above change how many elements run at
once, not what each one computes). IEEE 754 specifies each of those operations
exactly and Rust never contracts or reassociates them, so baseline x86-64,
AVX-512 and aarch64 builds give identical bits.

### What stays tolerance-based

The rule from the CPU bit-identity plan §4, item 6 (last present at `90540239`),
on which comparisons are not held to bit identity:

Comparisons with llama.cpp dumps, GPU against CPU, and comparisons of two CPU
paths that differ by design (production against reference, quantized KV against
f32).

## How it works

`infr_core::math`: `exp`, `ln`, `ln_1p`, `tanh`, `sin_cos`, `powf` for f32,
`ln_f64` for f64 (used by the logprobs normalizer; evaluates Tang's reduction in
double-double with `two_prod` to ~100 bits and rounds once to binary64, without
proving correct rounding over all 2^64 inputs), and thin `sigmoid`, `silu`,
`gelu_tanh`, `softplus` built on the f32 functions. Chosen over a pure-Rust libm
dependency (a new dependency, not correctly rounded, with arch-specific paths to
audit **[I]**) and over simple polynomials (accurate to a ULP or two, so test
expectations would encode the implementation). (From the CPU bit-identity plan
§2, last present at `90540239`; **[I]** is that plan's tag for inferred.)

CORE-MATH's design for binary32: evaluate in binary64 with a proven error bound;
when every real number within that bound rounds to the same binary32, that is
the answer; otherwise (rarely) evaluate in double-double, about 100 bits, and
round that. Double-double products use Dekker's splitting, not FMA.

For `exp` and `tanh` the check is not needed and is gone: the ignored test
`fast_path_alone_against_the_correctly_rounded_result` (in
`src/math/fast_path_tests.rs`) walks all 2^32 inputs and finds the binary64
value, rounded straight to binary32, equal to the double-double result on every
one, and it asserts that, so a change to the arithmetic that breaks it fails
there. For the others the check stays; over all 2^32 inputs:

| Function | Check fires on | Binary64 value alone wrong on |
| -------- | -------------: | ----------------------------: |
| `exp`    |              8 |                             0 |
| `tanh`   |             20 |                             0 |
| `ln`     |            100 |                             5 |
| `ln_1p`  |             74 |                            10 |
| `sin`    |            130 |                             2 |
| `cos`    |            140 |                             4 |

Each source file states its algorithm, its sources and its error bounds:

| File        | Functions               | Reduction                                                   |
| ----------- | ----------------------- | ----------------------------------------------------------- |
| `exp.rs`    | `exp`, `tanh`           | `x = k ln2/N + r`, table of `2^(j/N)`, `N` 256 (`exp`), 64  |
| `log.rs`    | `ln`, `ln_1p`, `ln_f64` | 128-entry reciprocal table on the significand               |
| `trig.rs`   | `sin`, `cos`            | Cody–Waite below `2^22`, Payne–Hanek (bits of `2/pi`) above |
| `pow.rs`    | `powf`                  | `exp(y ln x)` in double-double, exact cases by integers     |
| `dd.rs`     | double-double           | error-free transformations, rounding to binary32            |
| `tables.rs` | constants (generated)   |                                                             |

## Tests

All in `crates/infr-core/tests/math.rs`, except `measure_math_against_std`
(`tests/math_bench.rs`):

- `known_answers`: `tests/data/math_kat.txt`, generated by
  `scripts/gen_math_kat.py` with mpmath — special values, subnormals, range
  edges, a spread of inputs, RoPE angles for two model geometries, `powf` exact
  and midpoint cases, and per unary function the hardest inputs found (those
  whose exact result lies nearest a rounding boundary).
- `grid_hashes`: each function over a fixed grid (a spread over all bit patterns
  plus a dense range of the values the backend feeds it), the result bits hashed
  against one checked-in value. CI runs it on Linux, Windows and macOS; one
  value for all three is the cross-platform guarantee.
- `exhaustive_*` (ignored): every binary32 input against an independent
  reference in `tests/math_support/oracle.rs`, which has its own double-double
  arithmetic, its own constants (`ln 2` from a series, `pi` from its published
  hex digits) and different algorithms (no tables; the trigonometric reduction
  by big-integer division). It reports any result it cannot decide rather than
  guessing.
- `every_nan_result_is_the_one_nan`, `helper_special_values`: the NaN rule and
  the helpers' special values against the call sites' own expressions.
- `slices_equal_scalars` (a dense grid at awkward lengths and unaligned starts)
  and `exhaustive_slices_equal_scalars` (ignored, every binary32 input), each at
  every tier the CPU supports (and the active one): they find the supported
  tiers independently of the module, assert they ran each one, and print the
  tiers they skipped. `tier_switch` checks the names and that under each
  `kernels.cpu.max_tier` ceiling the slices run the narrower of it and the CPU's
  widest tier.
- `platform_libm_differences` (ignored): information only.
- `measure_math_against_std` (ignored, in `tests/math_bench.rs`): the speed of
  every public function, below.

Run them:

```sh
cargo test -p infr-core --release --test math                         # KAT, grid
cargo test -p infr-core --release --test math -- --ignored exhaustive  # minutes each
cargo test -p infr-core --release --test math -- --ignored --nocapture platform_libm
```

`measure_math_against_std` times every public function of `infr_core::math`
against what it replaced: std's `f32` function, or the expression the call sites
wrote before (`sigmoid`, `silu`, `gelu_tanh` and `softplus` each against their
old expression with std's `exp`, `tanh` and `ln_1p`; `rope_freqs` and
`rope_sin_cos` against the `powf`, `sin` and `cos` calls they replace). One case
per public function (a test fails when a function of `src/math/` has neither a
case nor an entry in `NOT_TIMED` with its reason), and each slice function once
per tier the CPU has, against a plain loop of the platform's function.
`rope_freqs`'s call is one row of `ROPE_DIM / 2` frequencies.

Before timing, each case runs both arms on its inputs and fails if any result is
more than a stated bound apart (`LIBM_ULPS` binary32 steps; `gelu_tanh` also
`GELU_ABS`, where its `1 + tanh` cancels), so a case wired to the wrong function
fails instead of being timed. The same check runs in the ordinary suite. The two
arms then alternate (A, B, A, B, ...) over the reps after a warm-up, with every
input and result through `black_box`; the output has the median, min and max ns
per call (per element for a slice function) of both arms and the ratio. A debug
build is refused. `INFR_MATH_BENCH_CPU_ELEMENTS` sets the inputs per case and
`INFR_MATH_BENCH_CPU_REPS` the timed reps of each arm.

The `sin_cos` baseline is two std calls on one argument, which LLVM may fuse
into one `sincosf` on glibc, so that ratio can be against the fused call. The
check's `LIBM_ULPS` bound is meant to cover the glibc and UCRT differences
recorded above; the check itself has been run on glibc so far, and not yet
against Apple's libm, where a failure of the check means the bound needs a look
rather than the module.

```sh
gatr perf --what "math vs std" --expires 30 -- \
  cargo nextest run -p infr-core --release --run-ignored all --no-capture \
    -E 'test(=measure_math_against_std)'
```

Build first under `gatr job`, then run the measurement as above. Record the CPU,
the OS and kernel, the build flags (the output lists the CPU features the build
was compiled for, which is how `target-cpu=native` shows: the repo's
`.cargo/config.toml` sets it on x86-64 Linux and Windows), the machine's load,
and both columns beside every ratio. On a Mac (or any aarch64 machine), where
nothing has been measured yet, run it as is: the build has no `target-cpu` flags
there, so `baseline` is the NEON path.

## On the GPU

The Vulkan shaders use the GLSL built-ins (`/`, `sqrt`, `inversesqrt`,
`roundEven`, `exp`, `exp2`, `ldexp`, `fma`, ...) as the driver gives them.
Vulkan holds several of them only to loose bounds (`/` 2.5 ulp, `inversesqrt` 2
ulp, `exp` and `exp2` 3 + 2|x| ulp) and drivers differ inside them, so the GPU
is not the CPU bit for bit; the tolerance gate
([tolerance-by-data-type](../plan/tolerance-by-data-type.md)) decides whether
the result is close enough. The loose bounds are used by drivers: the AMD
Windows driver's `tanh` on the Raphael iGPU returns NaN for a large argument,
which a gemma-3-1b GELU gate reached on real text
([`deep-igpu-float-rerun`](../backlog/deep-igpu-float-rerun.md)).

**A custom math library was built and removed.** It was a `math.glsl` of
correctly rounded functions (`math_two_prod`, `math_two_sum`, `math_div`,
`math_sqrt`, `math_rsqrt`, `math_round_even`, an exact NVFP4 `math_exp2`) held
to the CPU's. On 2026-12-08 the owner decided "if we pass the tolerance gates
with the native math version, then we keep it", and the library was removed
(`f9e1a0d3`). The tolerance gate and the quantizer and RoPE bit-exact tests
passed on every device listed in `f9e1a0d3`'s message except the RX 7900 XTX,
where `gpu_seam_tolerance_qwen3` fails (22 of 23) on a row whose failure
predates native math and is bit-identical with or without it
([`qwen3-ub32-prefill-rdna3`](../backlog/qwen3-ub32-prefill-rdna3.md)), so the
native version stays. NVFP4's `ldexp` decode parity tests passed on every device
and driver we have.

The removal (`f9e1a0d3`) deleted `math.glsl`, its probe kernel, its GPU tests,
its cost benchmark with the `INFR_MATH_BENCH_*` knobs, and the lint that banned
the loose built-ins; `math_two_prod` survives as `rope_two_prod` in
`rope_angle.glsl` and `math_div` as `exact_div` in `exact_div.glsl` (below).

### Where the GPU computes by another formula than the CPU

In these a kernel and the CPU reference differ in the formula, not only in a
summation order, so they cannot be bit-equal however the sums are modelled (read
in the code, 2026-12-26). Which side the emulation follows is decided in
[gpu-order-emulation](../plan/gpu-order-emulation.md), "Goal and acceptance".

- **The sigmoid gate.** `mul_sigmoid.comp` computes `a / (1.0 + exp(-g))`, with
  one rounding after the denominator. The CPU's `gated_act_row`
  (`infr-cpu/src/kernels.rs`) takes `math::sigmoid_slice`, whose
  `sigmoid_finish` (`infr-core/src/math.rs`) rounds `1.0 / (1.0 + e)`, and then
  multiplies by `a`.
- **DeltaNet's softplus.** The DeltaNet shaders (`deltanet.comp`,
  `deltanet_decode.comp`, `deltanet_gates.comp`, `deltanet_gates_seq.comp`,
  `deltanet_chunked.comp`, `deltanet_strided.comp`) compute
  `log(1.0 + exp(-abs(x)))`; the CPU's `math::softplus` uses `ln_1p`.
- **DeltaNet's normalization of `q` and `k`.** `deltanet_norm.comp`,
  `deltanet_prep.comp`, `deltanet_chunked.comp` and `deltanet_decode.comp` form
  a reciprocal and multiply by it (`deltanet_decode.comp` with `inversesqrt`,
  the others with `1.0 / sqrt(..)`). `deltanet.comp`, `deltanet_strided.comp`
  and the CPU's `deltanet_scan` (`infr-cpu/src/exec/recurrent.rs`) divide,
  `x / n * qscale`. `deltanet_decode.comp` serves a one-row decode at key head
  dim 128 where its shape and device limits admit it, so which formula decode
  takes depends on the route.

### What stays exact, and why

Known issue:
[AMD's Windows driver returns NaN from `tanh` of a large argument](../known-issues.md#amds-windows-driver-returns-nan-from-tanh-of-a-large-argument).

Two groups of operations are held to the CPU rather than to the driver: RoPE's
angle (the Dekker product of its reduction and the divide by the frequency
factor, held to f64 and to the CPU's quotient), and the quantizers' scale and
reciprocal divides (held to the host's codes and scales, bit for bit).
Everything else in the shaders takes the driver's built-in. What is left on the
GPU in a quantizer is the multiplies and adds, which Vulkan allows one ULP off
and every device tested rounds as the host does; the parity tests hold equality,
so a device that does not fails with the differing block printed.

- **`safe_tanh.glsl`** is `tanh` of an argument clamped to a limit, so a
  driver's NaN for a large argument never shows. Every GELU gate and the logit
  softcap take it. `shader_builtin_lint.rs` keeps two rules: no shader calls
  `tanh` outside `safe_tanh.glsl`, and no shader calls `dotPacked4x8AccSatEXT`.
  The GPU test `safe_tanh_saturates_like_tanh` holds that the clamp changes no
  result on a driver whose `tanh` is correct.
- **RoPE's sine and cosine** are custom (`rope_angle.glsl`): the `sin` and `cos`
  built-ins are allowed an absolute 2^-11, which is too loose for a position in
  the tens of thousands. `rope_angle_matches_f64` holds the sine and cosine to
  f64, and `exact_div` bit for bit to the CPU's quotient (the driver's `/` is
  held to Vulkan's 2.5 ulp for comparison; RADV's was measured 1.77 ulp away).
- **Known limit: the angle itself is f32.** The frequencies (`rope_freqs`'s
  table) and the product `pos * freq` are binary32, so against exact angles the
  error grows with the position. The CPU reference takes the same angles, so no
  comparison with it can show this. The figures are the L2 distance of the f16
  output from the exact-angle f64 result rounded to f16, over the norm of the
  unrounded result, so they leave out the f16 store's own rounding, about 2e-4
  relative. 64 rows from each start position, on the RX 9060 XT (RADV, Mesa
  26.3.1), with the same figures on the Raphael iGPU:

  | head / rope / theta |      0 |   2048 |   16384 |   32704 |
  | ------------------- | -----: | -----: | ------: | ------: |
  | 256 / 64 / 1e7      | 6.0e-6 | 1.7e-5 |  5.0e-5 |  7.9e-5 |
  | 128 / 128 / 1e6     | 1.1e-5 | 4.4e-5 | 1.37e-4 | 2.28e-4 |
  | 256 / 256 / 1e6     | 6.2e-6 | 4.1e-5 | 1.36e-4 | 2.33e-4 |

  Measured the same way against the f64 result at the shared f32 angle, the
  fused QK norm and rope's four f16 builds without frequency factors that write
  a bound buffer stay between 2e-6 and 1e-5 at every position, and
  `qk_norm_rope_builds_match_f64_at_the_shared_angle` holds each output of those
  builds to that result.

- **RoPE's divide is exact**, on evidence. The divide `ang / ff[p]` (YaRN and
  proportional rope) is `exact_div`. With the native `/` in `qk_norm_rope.comp`,
  Bonsai-1.7B Q1_0 `gpu-float-static` prompt 2 prefill missed the gate at
  position 101 (KL 8.1247e-6 against a bound of 7.1e-6; the exact divide gave
  3.5577e-6, and `exact_div` gives 3.5577e-6 again, RX 7900 XTX, RADV).
  Restoring only that shader's divide was enough; the reduction,
  `attn_flash_cm2`, the quantizers and the NVFP4 decode made no difference. The
  mechanism: YaRN divides each pair's angle `pos * freq` by `ff[p]`; RADV's `/`
  rounds some quotients one ulp differently, which at an angle near 100 rad
  rotates that pair by about 8e-6 rad, a shift the gate sees in the logits.
- **Quantizer scales and reciprocals are exact too** (`exact_div.glsl`, the
  correctly rounded divide). On the Windows box (Ryzen 5 7600 iGPU, AMD Windows
  driver 2.0.353), `gpu_seam_tolerance_gemma3`'s int8 decode failed with the
  native divide: mean KL 2.788e-2 against a 2.7e-2 bound, where the exact divide
  gives 1.07e-2. Bisected there to `quant_q8.comp` alone (replacing the exact
  divide with `/` in just that shader reproduced the failure to the last digit;
  RoPE was not involved). A further split showed the scale divide `amax / 127.0`
  alone passes and the reciprocals alone pass with half the KL, while the two
  together fail; on generic data the native divides gave the host's codes
  exactly, so the effect is data-dependent code flips at rounding ties on a
  fragile row. So every divide that sets a scale or its reciprocal in the int8
  and KV quantizers is `exact_div` (`quant_q8`, `quant_q8_row`, `store_q8`,
  `quant_kv` in every format including `iq4_nl`'s fit `sumqx / sumq2`,
  `quant_f8_row`, `quant_turbo`, and `native_mmv_mrow`'s fused quantizer),
  because the GPU codes must equal the host emulation bit for bit on every
  driver, which the gate's emulated CPU reference relies on
  (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The emulated
  reference"). `roundEven` stays native: it is exact by definition. The parity
  tests (`quant_kv_parity.rs`, `quant_emulation_parity.rs`,
  `quant_q8_matches_the_hosts_ties_to_even_exactly`) hold equality, with
  rounding ties of both kinds in the fixtures.
- **The NVFP4 scale decode** builds its power of two with `ldexp`, exact for an
  integer exponent, and multiplies by `0.125`, also exact.

### The built-ins against correctly rounded results

What `/`, `sqrt`, `inversesqrt`, `exp`, `log` and `tanh` through
`safe_tanh.glsl` return, against the correctly rounded result, over the
arguments the kernels reach. It decides whether the emulated reference can model
a built-in as correctly rounded, or as some other simple form. It is a test
(`infr-vulkan`'s `builtin_accuracy_tests`), ignored like every GPU test, and
changes no kernel. Run it on one device at a time, in release, with its output:

```text
INFR_DEV=Vulkan0 gatr job --what "built-in accuracy" -- \
  cargo nextest run -p infr-vulkan --release --lib --run-ignored all \
  -E 'test(builtin_accuracy)' --test-threads 1 --no-capture
```

The probe shader (`builtin_accuracy_tests/probe.comp`) is compiled by the test
with the flags `silu_mul` is built with, so no build of infr holds it. Every
measured expression and every GPU candidate is a pipeline of its own, so that
none changes how another compiles: two in one shader would share a product or a
quotient, and RADV does not fuse one that has two uses. A candidate that differs
from the measured expression only by the sign of a zero is counted apart and is
not dropped: it prints as equal in value on every input.

| Measured                   | Arguments                                                                            | Where they come from                                                                  |
| -------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- |
| `exp`                      | every binary32 but the NaNs                                                          | `exp(-g)` of SiLU and the gates takes any activation; the softmax's `exp(s - m)`      |
| `log`                      | every binary32 in [1, 2]                                                             | DeltaNet's `log(1.0 + exp(-abs(z)))`                                                  |
| `sqrt`, `inversesqrt`      | every positive finite binary32                                                       | the norms' and DeltaNet's sums of squares plus an epsilon                             |
| `safe_tanh`                | every binary32 in [-10, 10]                                                          | the clamp hands `tanh` nothing else                                                   |
| `x / d`, `d` fixed         | every mantissa of `x`, at four exponents and signs                                   | `float(dim)` of the norms at the models' widths, `softcap`'s caps                     |
| `1.0 / x`                  | the same numerators                                                                  | the softmax's and DeltaNet's reciprocals                                              |
| `a / b`, both free         | seeded samples: random, next to a midpoint, exact, near a power of two, 1 + e shapes | the sigmoid and softmax denominators, `q / norm`                                      |
| composites of one argument | every binary32 with a magnitude in [2^-12, 2^7)                                      | SiLU, sigmoid, softplus, the GELU gate, softcap                                       |
| composites of several      | seeded samples                                                                       | `mul_sigmoid`, the norm scale, DeltaNet's norms, `exp(x * scale - m)`, `1 / sqrt(hd)` |

For each, per device, it prints the driver and its version, the inputs run, the
share bit-equal to the correctly rounded result, the worst error in ulp, the
worst absolute error and the worst share of the bound, each with its input, the
share bit-equal among the inputs whose correctly rounded result is not exactly
0, ±1 or ±inf, the histogram of the signed ulp error, and which candidates equal
the GPU on every input: correctly rounded, `a * rcp(b)`, a square root as
`x * inversesqrt(x)`, `inversesqrt` rounded twice, `exp` as `exp2(x * log2(e))`,
`log` as `log2(x) * ln(2)` and three `exp` forms of `tanh`. The candidates are
guesses from arithmetic, not read from a compiler's lowering. A GPU candidate
keeps the built-in inside it apart, so that the driver cannot rewrite it into
the instruction under test, and one is no longer run once it has missed in both
the normal and the subnormal class. Inputs where the argument or the result is
subnormal are counted apart. A composite is also computed with every step kept
apart by a volatile round trip, so that a fold or a fused multiply-add shows as
a difference. Each bare built-in also runs as a scalar at every subgroup
position and as a `vec4` component; of the divisions only `x / float(640)` and
`1.0 / x` do, not `a / b` with both free nor the other divisors.

The norm scale's epsilon is the model's: the GGUF states it, and where it does
not, `infr-llama` takes 1e-5, or 1e-6 for qwen35. So it is measured with 1e-5 at
every width and with 1e-6 at 128, 256, 640, 1024 and 2560. DeltaNet's kernels
are pushed 1e-6.

It asserts that every input ran and was written, that a result planted one step
off is reported, and that a bare built-in stays within Vulkan's bound outside
the subnormals: `/` 2.5 ulp, `inversesqrt` 2 ulp, `exp` 3 + 2|x| ulp, `log`
2^-21 absolute on [1, 2], `sqrt` 6.5 ulp (inherited from `1.0 / inversesqrt`).
The `exp` figure grows without limit, so the test adds rules of its own for the
two ends of binary32. Where the exact value is `2^128` or more, +inf, the
largest finite value and a finite result the ulp figure reaches from the exact
value pass. A result from 0 to the smallest normal passes where the ulp figure
reaches below the smallest normal, since a driver may flush what it allows
there, and nothing else does where the correctly rounded value is 0. Vulkan
gives `tanh` no figure near zero, so its 2^-14 absolute limit is the test's own.
The composites' errors and every count of bit-equal results are printed, not
asserted: drivers differ.

The references are Rust's `/` and `sqrt` (IEEE 754), `infr_core::math`'s `exp`,
`ln` and `tanh`, and for `1 / sqrt(x)` the `f64` quotient rounded to binary32,
which a CPU test shows correct on every input
(`builtin_accuracy_tests/host.rs`).

Left out: `log` past 2 (`moe_topk`'s softplus gating, `attn_temp`,
`dg_eb_sample`); `exp2`, `roundEven`, `ldexp` and `fma`; arguments that are
uniform across a dispatch and could be computed on the scalar unit; pinned
subgroup widths (the probe runs at the width the driver picks); composites
outside the listed ranges; the multiply that follows a gate or a norm scale
(`* up`, `* w`); the softmax's `scale` and `m`, read from a buffer here where
the kernels have them as uniform values; DeltaNet's `qscale` at head widths
other than 128; the division by a root kept in shared memory
(`deltanet_prep.comp`, `deltanet_chunked.comp`), so that
`qscale / sqrt(s + eps)` as written is `deltanet_norm.comp`'s form alone; and
every built-in outside these kernels.

#### Results (2026-12-23, RADV, Mesa 26.3.1)

Run on the RX 9060 XT (RDNA4) and on the Raphael iGPU of a Ryzen 5 7600 (RDNA2).
The two sets of logs, with the device's name, the times and the job wrapper's
lines taken out, are line for line the same, so every total below holds for
both; the test does not compare the two devices' results with each other bit for
bit. The nine tests passed on each and took 170 s on the RX 9060 XT and 210 s on
the iGPU (the sum of their `finished in` times). The position builds logged a
subgroup of 64 on each; no other build logged one. The RX 7900 XTX (RDNA3) is
owed.

The bare built-ins, for normal arguments and results. "Bit-equal" is equal to
the correctly rounded result; "share" is the worst error over the bound the test
holds.

| Built-in      | Inputs run             | Normal        | Bit-equal        | Worst error            | Share  | Equals the GPU on every input run                         |
| ------------- | ---------------------- | ------------- | ---------------- | ---------------------- | ------ | --------------------------------------------------------- |
| `exp`         | 4,278,190,082          | 4,259,232,413 | 97.28% (1)       | 64.22 ulp              | 0.5901 | the driver's `exp2(x * log2(e))`                          |
| `log`         | 8,388,609              | 8,388,609     | 70.05%           | 1.81 ulp               | 0.1443 | the driver's `log2(x) * ln(2)`                            |
| `sqrt`        | 2,139,095,039          | 2,130,706,431 | 84.89%           | 0.92 ulp               | 0.1421 | none of those tried                                       |
| `inversesqrt` | 2,139,095,039          | 2,130,706,431 | 88.96%           | 0.86 ulp               | 0.4318 | none of those tried                                       |
| `safe_tanh`   | 2,185,232,386          | 2,168,455,170 | 2.04%            | 16,777,216 ulp (below) | 0.0031 | `(exp(x) - exp(-x)) / (exp(x) + exp(-x))` on [+0, 10] (2) |
| `x / d`       | 33,554,432 per divisor | all           | by divisor       | 1.47 ulp               | 0.5867 | `x *` the driver's `1.0 / d`, at all 33 divisors          |
| `1.0 / x`     | 33,554,432             | all           | 89.30%           | 0.88 ulp               | 0.3527 | none tried beside correct rounding                        |
| `a / b`       | 4,194,304 per class    | all           | 49.81% to 82.86% | 1.93 ulp               | 0.7726 | `a *` the driver's `1.0 / b`, in all six classes          |

(1) Over all normal inputs, those whose correctly rounded result is exactly 0,
±1 or ±infinity among them. The share without them is owed until the next run of
the test.

(2) The formula first differs at -0 and, among the subnormal inputs, at -1e-45,
both times by the zero's sign alone (the GPU returns -0), and [+0, 10] runs
first. It was not run past those inputs, so the negative arguments are owed
until the next run, as is the same formula with the argument's sign copied onto
its result.

`safe_tanh`'s ulp figure is a small argument: at 1.49e-8 the GPU returns 0. In
absolute terms its worst error over the normal inputs is 1.91e-7.

Where the argument or the result is subnormal, counted apart and held to no
bound:

| Built-in      | Inputs     | Bit-equal  | What the GPU returns at the worst input |
| ------------- | ---------- | ---------- | --------------------------------------- |
| `exp`         | 18,957,669 | 16,777,216 | 0 for a subnormal result (flushed)      |
| `sqrt`        | 8,388,608  | 1          | 0 for a subnormal argument (flushed)    |
| `inversesqrt` | 8,388,608  | 1          | +inf for a subnormal argument (flushed) |
| `safe_tanh`   | 16,777,216 | 0          | 0, at the smallest normal too           |

`exp2(x * log2(e))` equals `exp` there as well. No result depended on its
position: 0 scalar and 0 `vec4`-component results differed, over 64 rotations,
for `exp`, `sqrt`, `inversesqrt` and `safe_tanh` (2,006 values each), `log`
(1,003), and `x / float(640)` and `1.0 / x` (4,009 each), and each first scalar
result equals the main run's.

`x / d` by divisor (every mantissa of `x` in four binades):

| Divisor                                                                       | Bit-equal        | `x *` correctly rounded `1 / d` equals the GPU |
| ----------------------------------------------------------------------------- | ---------------- | ---------------------------------------------- |
| 64, 128, 256, 512, 1024, 2048, 4096, 8192                                     | 100% (exact)     | yes                                            |
| 80, 640, 1152, 1280, 2304, 2560, 2816, 4608, 5120, 5376, and the softcap 50   | 64.77% to 88.89% | yes                                            |
| 96, 192, 384, 768, 896, 960, 1536, 1792, 3072, 3584, 3840, 6144, 7168, and 30 | 25.00% to 26.79% | no                                             |

The whole expressions, against the same built-ins computed one step at a time,
and against the result with every step correctly rounded. The sampled ones ran
4,194,304 inputs (the attention scale 4,096), the others 318,767,104.

| Expression                                        | Equals one step at a time on every input | Bit-equal to correct rounding (normal) | Worst steps from it (normal) |
| ------------------------------------------------- | ---------------------------------------- | -------------------------------------- | ---------------------------- |
| SiLU, `x / (1.0 + exp(-x))`                       | yes                                      | 64.33%                                 | 61,778,902                   |
| sigmoid, `1.0 / (1.0 + exp(-x))`                  | yes                                      | 76.77%                                 | 64                           |
| `mul_sigmoid`, `a / (1.0 + exp(-g))`              | yes                                      | 63.05%                                 | 183,576,191                  |
| softcap, `cap * safe_tanh(x / cap)`, cap 30 only  | yes                                      | 10.76%                                 | 39,846                       |
| softplus, `max(x, 0.0) + log(1.0 + exp(-abs(x)))` | no                                       | 77.00%                                 | 8,388,607                    |
| GELU gate                                         | no                                       | 70.33%                                 | 1,758,075,260                |
| DeltaNet `1.0 / sqrt(s + eps)`                    | no                                       | 71.96%                                 | 2                            |
| DeltaNet `qscale / sqrt(s + eps)`                 | no                                       | 63.46%                                 | 2                            |
| DeltaNet `q / sqrt(s + eps) * qscale`             | no                                       | 69.18%                                 | 3                            |
| softmax `exp(x * scale - m)`                      | no                                       | 29.60%                                 | 511                          |
| attention scale, `1.0 / sqrt(float(hd))`          | no                                       | 75.15%                                 | 1                            |
| norm scale, 1e-5, widths that are powers of two   | yes                                      | 87.12% to 90.11%                       | 1                            |
| norm scale, 1e-5, every other width               | no                                       | 73.03% to 80.33%                       | 2                            |
| norm scale, 1e-6, widths 128, 256 and 1024        | yes                                      | 89.26% to 89.78%                       | 1                            |
| norm scale, 1e-6, widths 640 and 2560             | no                                       | 79.40% and 80.17%                      | 2                            |

The large step counts come from results near zero, where a step is tiny: SiLU
returns -0 where -1.03e-36 is correct, and the GELU gate 3.07e-7 where -1.54e-7
is. The worst absolute errors of those two are 1.9e-6 (SiLU) and 9.5e-7 (GELU
gate).

What this shows: none of these built-ins is correctly rounded over its domain
under this driver on either architecture, so the emulation cannot model one that
way. `exp`, `log` and a two-argument `/` are each another built-in (`exp2`,
`log2`, the reciprocal) and one multiply; for those three the primitive is what
is left to model. `safe_tanh` is a formula of the driver's `exp` and its `/` on
the non-negative arguments run, the negative ones being owed, so modelling it
needs the reciprocal modelled too, and `sqrt` and `inversesqrt` matched no
candidate. The driver's `exp2` is not a correctly rounded one: `exp` differs
from the correctly rounded `exp2` of `x * log2(e)`, with the product rounded and
with it kept in f64. Nor is its reciprocal: `a *` the correctly rounded `1 / b`
fails in general, in five of the six classes of sampled pairs (it held on every
pair only for a divisor near a power of two). Several whole expressions differ
from the same built-ins taken one step at a time, so modelling the built-ins
alone does not give those; whether the driver fuses or rewrites them is not
shown by this test.

### The angle reduction does not use `fma`

Vulkan lets `fma` round like a multiply then an add (its precision table
inherits that from `OpFMul` followed by `OpFAdd`), and Mesa RADV 26.3.1 runs
GLSL `fma()` unfused when its product has another use. Measured on the RX 7900
XTX: `fma(-k, c, x)` came out as the rounded product subtracted, checked against
binary32 arithmetic, so the product's rounding error was lost and the sine and
cosine missed their bound by about `k * 5e-8`. The mechanism, from Mesa's
source: `spirv_to_nir` maps `GLSLstd450Fma` to `ffma_weak`, `nir_opt_algebraic`
splits it into a multiply and an add, and the rule `~fadd(fneg(a), a) -> 0` then
folds the error term `fma(k, c, -(k * c))` to zero. Remedies, each verified:
`OpFmaKHR` (`VK_KHR_shader_fma`), `NoContraction` on the result, and the
`radv_force_exact_glsl_fma` drirc option. None is portable to every driver and
toolchain we ship to, so `rope_two_prod` (Veltkamp split and Dekker product
under `precise`) was chosen: it needs only add, subtract and multiply. An
upstream Mesa request was drafted and not filed (owner, 2026-12-08).

### RADV contracts a single-use multiply-add

The same Mesa rule that unfuses `fma()` also fuses a plain `x * id + 8.5` whose
product has no other use into one fused multiply-add, unless the result is
`precise` (`NoContraction`); it keeps the pair split when the product has
another use. Measured on the RX 7900 XTX with `quant_kv`'s `q4_0`: taking
`precise` off one `t0 = x[j] * id + 8.5` made
`the_gpu_kv_stores_match_the_host_quantizers` fail (Q4_0, f32 and f16 sources,
block 19: two codes one off the host's), and writing the same expression as an
explicit `precise fma()` failed it the same way. An explicit `fma(id, xj, -K)`
in `iq4_nl`'s `best_index`, whose product `xs` is used elsewhere, stayed split
and gave the host's bits. So the quantizers' `precise` temporaries are
load-bearing on RADV, not only on drivers that contract more.

**`precise` reaches further than the line it is on.** On a local that reads a
shared array it marks everything feeding that local `NoContraction`, the hot
loop included (0 to 44 marks in one GEMV, the output unchanged). Put the step
that needs it in a function of its own, and count the `NoContraction`
decorations of each build before and after. The reach can also change the order
in which a driver adds a `dot()` that feeds the `precise` value, not only rule
out an fma: with `rmsnorm.comp`'s mean `precise`, the Intel Xe1 (Mesa 26.3.1)
adds `rmsnorm_wide`'s `dot(v, v)` in order, where without it it adds it
reversed.

### What the removed library cost

The library's cost per call, as a multiple of the GLSL built-in it replaced,
from its own chained-call microbenchmark (524288 elements, 1024 chained calls
per dispatch, device time from GPU timestamps, 3 runs; the figures are the
lowest and highest run, or the one figure where the runs agreed to two
decimals). `math_two_prod` is against `a * b`, and `math_two_prod` and
`math_two_sum` also add their two halves, which the plain baseline does not, and
every chain pays the same operand re-derivation in both arms, so those ratios
understate the difference. `exp2` is left out because the device pages called
its ratio not comparable to the others, and so is `math_two_prod` against an
`fma` error term, which the same pages gave as a second baseline for it.

| Function          | RX 7900 XTX    | RX 9060 XT     | Ryzen 5 7600 iGPU | Intel Xe1      | MX550          |
| ----------------- | -------------- | -------------- | ----------------- | -------------- | -------------- |
| `math_div`        | 20.53 - 21.70x | 19.97 - 21.54x | 16.58x            | 13.22 - 13.32x | 19.25 - 19.26x |
| `math_sqrt`       | 19.98 - 20.74x | 19.39 - 19.81x | 18.40x            | 14.58 - 14.60x | 19.64x         |
| `math_rsqrt`      | 35.35 - 35.48x | 34.60 - 35.85x | 33.10 - 33.12x    | 24.58 - 24.71x | 35.17 - 35.22x |
| `math_round`      | 4.48 - 4.52x   | 4.46 - 4.49x   | 3.98x             | 2.85 - 2.88x   | 5.11 - 5.15x   |
| `math_round_even` | 3.28 - 3.41x   | 3.29 - 3.32x   | 3.50x             | 2.46x          | 3.90x          |
| `math_two_prod`   | 3.71 - 3.86x   | 3.92 - 3.99x   | 4.40x             | 2.86 - 2.88x   | 6.37 - 6.42x   |
| `math_two_sum`    | 2.28x          | 2.32 - 2.33x   | 2.20x             | 1.64 - 1.66x   | 2.45x          |

`math_div` in ns per call, library against built-in: RX 7900 XTX 0.00883 -
0.00936 against 0.00043 - 0.00045, RX 9060 XT 0.0255 against 0.0013, Ryzen 5
7600 iGPU 0.396 against 0.0239, Xe1 0.12349 - 0.12352 against 0.00927 - 0.00934,
MX550 0.05308 - 0.05311 against 0.00276.

Where each column comes from:

- RX 7900 XTX: Mesa RADV 26.3.1, `d9e509ba`, run 2026-12-08.
- RX 9060 XT and Ryzen 5 7600 iGPU: Mesa 26.3.1 RADV, kernel 7.3.7, `816ad00a`,
  `gatr perf`, run 2026-12-08 on the `linux-9060xt` machine. The iGPU's ratios
  are one figure each except `rsqrt` (three runs agreed to two decimals
  elsewhere).
- Intel Xe1 (RPL-U): Mesa ANV 26.3.1, and MX550: NVIDIA driver 620.85.02, both
  `63bc16f1`, run 2026-12-07.

The cost is the reason for the change: a divide, square root or reciprocal
square root cost 13 to 36 times the built-in on every device measured.

### The rope on the built-ins, measured

Recorded 2026-12-09, when
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S5g judged the
rope's workarounds:

`measure_rope_native_sincos` (`kernel_precision/elementwise/rope.rs`) runs
edited copies of `rope.comp` and `rope_ff` with the `sin`, `cos` and `/`
built-ins in place of the workaround, on pairs `(1, 0)` so each output is the
kernel's cosine or sine, over 256 positions from each range's start (64 pairs a
position, theta 10000, the `ff` builds' divisors 1 to 36), and compares them
with the sine and cosine of the CPU's f32 angle. Each variant is judged against
the spec's bound for its own formula, per angle: for a native `/`, the
quotient's 2.5 ulp plus the CPU quotient's half ulp, carried through sine and
cosine at most unchanged; for the built-in `sin` and `cos`, `2^-11` absolute on
`[-π, π]` and no bound at all outside it, so those angles are counted, not
judged; for `rope_sincos`, the `2^-22` (`ROPE_SINCOS_ABS`) that
`rope_angle_matches_f64` derives for it. Worst absolute error; the fraction of
the variant's own spec bound over the angles the spec bounds; and how many of
the 16384 angles the spec does not bound:

| Positions        | Built `rope` (`rope_sincos`, CPU angle) | Native `sin`/`cos`     | `rope_ff`, native `/` only | `rope_ff`, native `sin`/`cos` and `/` |
| ---------------- | --------------------------------------- | ---------------------- | -------------------------- | ------------------------------------- |
| 0 to 255         | 8.73e-8; 0.366; 0                       | 2.13e-5; 0.0005; 6183  | 3.81e-6; 0.326; 0          | 2.13e-5; 0.0010; 2096                 |
| 4096 to 4351     | 8.64e-8; 0.362; 0                       | 3.62e-4; 0.0005; 12962 | 6.10e-5; 0.333; 0          | 3.62e-4; 0.0008; 8448                 |
| 130942 to 131197 | 8.54e-8; 0.358; 0                       | 1.12e-2; none; 16384   | 1.95e-3; 0.333; 0          | 1.12e-2; 0.0007; 14080                |
| 16776961 to 2^24 | 9.25e-8; 0.388; 0                       | 0.994; none; 16384     | 0.249; 0.333; 0            | 0.994; none; 16384                    |

The built `rope_ff` matches the built `rope` (at most 0.388 of `2^-22`). The
figures were the same to every digit printed on `Vulkan0` (RX 7900 XTX) and
`Vulkan1` (Raphael iGPU), both RADV with Mesa 26.3.1, so they show what RADV's
compiler emits for the built-ins on RDNA2 and RDNA3, not Intel's or NVIDIA's,
which were not run.

**`rope_sincos` stays because the spec promises nothing for `sin` and `cos`
outside `[-π, π]`**, and that is where the angles are: from a few thousand
positions on, most of them, and at 131072 and beyond every angle of the plain
build. A rope on the built-ins cannot be held to any spec bound there, and on
RADV its error grows with the angle until, at the top of the range, the sine and
cosine are unrelated to the angle's (0.994). Inside `[-π, π]` the built-ins meet
the spec with room (at most 0.001 of `2^-11`). Measured against
`ROPE_SINCOS_ABS` instead, which is the workaround's own bound and not the
spec's, they are 89 times it at the start and 4.2e6 times it at `2^24`.

### Not covered

- **`dot` and `mix`:** a driver may order and contract their multiplies and
  adds.
- **The f16 conversions** (`packHalf2x16`, `unpackHalf2x16`, `float16_t` casts):
  the driver picks the rounding direction unless the module declares it.
  `spirv::with_rte_f16` declares round to nearest even, only on devices seen to
  truncate.
- **Float controls:** no shader declares `DenormPreserve`,
  `SignedZeroInfNanPreserve`, or `RoundingModeRTE` for f32.
- **Contraction:** arithmetic outside `precise` may be fused into an fma.
- **Metal** keeps its built-ins, except for RoPE, which has ports of `exact_div`
  and `rope_sincos` in `common.metal` and takes its frequencies from the host.

The transcendentals, norms and softmaxes were never made exact: an idea that was
not built.

## Regenerating the tables

```sh
python -m venv .venv && .venv/bin/pip install mpmath   # never the system Python
.venv/bin/python -I scripts/gen_math_kat.py tables
INFR_MATH_HARD_OUT=hard.txt cargo test -p infr-core --release --test math -- --ignored exhaustive
.venv/bin/python -I scripts/gen_math_kat.py kat --hard hard.txt
```

`tables` must reproduce `tables.rs` byte for byte; a difference means the script
or mpmath changed and has to be explained before it is committed. `kat` takes
candidate hard cases from the exhaustive run (`INFR_MATH_HARD_OUT`) and from its
own random scan, and mpmath decides which are hardest. Each expected value is
decided robustly: an exact rational result (only `powf` has them, such as
`11^7`) is rounded with integer arithmetic, and any other value is re-evaluated
at rising precision until it lies clearly on one side of every rounding boundary
(the script refuses rather than guess). Making it robust left the checked-in
table unchanged.

## What the migration changed in the CPU goldens

S2 re-blessed every cached CPU golden in `crates/infr-llama/tests/cpu_backend/`
once. Each case now has one hash, the same natively on Windows and under WSL.
Before, a case either had one hash or one per operating system ("Win / Linux"
below). Five of the 17 cases changed text on each system, every one at a near
tie, and each new text is still coherent.

| Test, case                                                                                 | Before (Win / Linux)                      | After                |
| ------------------------------------------------------------------------------------------ | ----------------------------------------- | -------------------- |
| `cpu_golden_qwen3` (Qwen3-0.6B), France                                                    | `0xfd63781ea3bfa785`                      | unchanged            |
| `cpu_golden_qwen3`, explain a computer                                                     | `0xec2b171ab4126f09 / 0xcf56ba8c4bb5c455` | `0xcf56ba8c4bb5c455` |
| `cpu_golden_qwen3`, ocean                                                                  | `0xfb31f388412112f1 / 0x29f45fb169b84b9a` | `0x92ef4b86905d27dc` |
| `cpu_golden_qwen3_quants` (now `cpu_golden_qwen3_quant_q4_k_m`), Q4_K_M (the cached quant) | `0xfd63781ea3bfa785`                      | unchanged            |
| `cpu_golden_gemma3` (gemma-3-1b), France                                                   | `0xe5a37ab078db3a2c`                      | unchanged            |
| `cpu_golden_gemma3`, knight                                                                | `0x5147de9a0ddfae50`                      | `0x4f1efdec82f477e5` |
| `cpu_golden_smollm3` (SmolLM3-3B), France                                                  | `0x8bfd779284f134df`                      | unchanged            |
| `cpu_golden_smollm3`, ocean                                                                | `0x44563169e114b778`                      | unchanged            |
| `cpu_golden_ernie4_5` (ERNIE-4.5-0.3B), France                                             | `0xfd644a0cebde4e73`                      | unchanged            |
| `cpu_golden_ernie4_5`, ocean                                                               | `0x1a643a859ae6ff58`                      | `0x055f6196af273214` |
| `cpu_golden_ernie4_5_moe` (ERNIE-4.5-21B-A3B), France                                      | `0x2bdcaa6640a6c155`                      | unchanged            |
| `cpu_golden_ernie4_5_moe`, count to twenty                                                 | `0x181422562a27a9dd`                      | unchanged            |
| `cpu_golden_qwen35` (Qwen3.5-0.8B), France                                                 | `0x542a9dd055c58884`                      | unchanged            |
| `cpu_golden_qwen35`, knight                                                                | `0xbe06c5580ea33d78`                      | unchanged            |
| `cpu_golden_lfm3` (LFM3-1.7B), France                                                      | `0x8d3a3dd9844d239f`                      | `0xcaeef40f04920074` |
| `cpu_golden_lfm3`, lighthouse keeper                                                       | `0x6e5098d3a5bec173`                      | unchanged            |
| `cpu_golden_qwen3moe` (Qwen3-30B-A3B), France                                              | `0xe1a4ed6cecc5eb14 / 0xbc4f22b22d3e3c1d` | `0xe1a4ed6cecc5eb14` |

Recorded 2026-11-17, when the S2 review ran: the reviewer compared the branch op
hash for op hash against a control (`origin/main` with every platform call
rewritten one for one to scalar `infr_core::math`) across seven model families
and the synthetic oracles.

The CPU bit-identity plan's S4 then changed one case once more: the AVX-512 Q8_0
kernels associated their block sums differently from the scalar and AVX2 ones
(see S4 in "The bit-identity phase's record", below), and making them compute
the scalar expression changed Qwen3.5-0.8B's output on AVX-512 machines, the
same natively on Windows and under WSL. Both texts stay coherent; each forks at
its first near tie:

| Test, case                  | Before               | After                |
| --------------------------- | -------------------- | -------------------- |
| `cpu_golden_qwen35`, France | `0x542a9dd055c58884` | `0x01829861302f0b8a` |
| `cpu_golden_qwen35`, knight | `0xbe06c5580ea33d78` | `0x0a0d2a6554ca9f21` |

France: "**Analyze the Request:** The user is asking for the capital of France."
became "**Analyze the Request:**\n \* Question: …"; knight: "**Topic:** A short
story about a brave knight." became "**Topic:** A brave knight.". The new knight
hash is the value a CI runner printed when the golden was dropped from CI as not
portable (`docs/testing/synthetic-models.md`). The France hash does not match
that run: France passed there with the old value, so a July runner and this code
disagree on it (much else has changed since, the math migration and RoPE among
it), and the Q8_0 association is not established as the July cause. The golden's
first Linux CI run after this change is the real test.

How the changed texts fork, for example: Qwen3-0.6B's ocean paragraph went from
"brainstorming the key elements … Maybe use words like" to "brainstorming key
elements … Maybe compare it to"; gemma's knight story keeps its opening line;
LFM3's answer opens "We need to answer the question:" where it opened "The user
asks:".

**A last-bit change moves the int8 path's logits a long way.** On Qwen3-0.6B,
RoPE values that changed only in the last bit moved decode logits by up to about
1.2 absolute (KL up to 6e-2). The Q8_0 summation fix did the same on
Qwen3.5-0.8B (2026-11-17): before either golden forks, the top logit already
differs by 0.07 to 0.79; France forks at step 13 with top-two margins 0.62 and
0.22, the knight story at step 31 with 0.034 and 0.099. The presumed cause, not
confirmed, is the int8 re-quantization of activations before each `Op::Linear`:
a last-bit change crosses a rounding boundary and becomes a whole int8 step. So
a GPU is scored against the CPU reference teacher-forced and by distribution
metrics, not by logit differences.

## Measured (2026-11-17, Ryzen 9 9950X3D, AVX-512)

**Exhaustive**, Windows, release build, 32 threads: for each function every one
of the 4,294,967,296 inputs correctly rounded, none wrong, none undecided, every
zero result with the reference's sign.

| Function | Time  |
| -------- | ----- |
| `exp`    | 76 s  |
| `ln`     | 72 s  |
| `ln_1p`  | 71 s  |
| `tanh`   | 78 s  |
| `sin`    | 559 s |
| `cos`    | 543 s |

(`sin`/`cos` are slow because the reference reduces by big-integer long
division.) After S2's changes to `exp`'s binary64 value and `ln_1p`'s branch,
`exp` and `ln_1p` were re-run: all 2^32 correctly rounded again (108.5 and 106.9
s, at a higher load), and the fast-path test still finds `exp`'s binary64 value
alone right on every input. The slice identity test found no element differing
from the scalar function on any of the 2^32 inputs, for every slice function at
every tier (baseline, AVX2, AVX-512), on Windows native and baseline builds and
under WSL (native and baseline builds, every tier).

**The grid hash**, now over the real result bits with NaN inputs of every kind
in the grid, and over the slices too, is the same on Windows (MSVC,
`target-cpu=native`, debug and release, and a baseline `x86-64` release build)
and on Linux under WSL (glibc 2.43, `target-cpu=native` and baseline, release).

**How far the platform libraries are from it** on the grid
(`platform_libm_differences`, measured before the grid gained its special
inputs); every difference is 1 ulp. These are the outputs that move when the
call sites migrate:

| Function | Windows (UCRT) | Linux (glibc 2.43) |
| -------- | -------------: | -----------------: |
| `exp`    |             10 |                 67 |
| `ln`     |            253 |                607 |
| `ln_1p`  |         13,212 |                  0 |
| `tanh`   |          2,938 |                  0 |
| `sin`    |            261 |              2,627 |
| `cos`    |            252 |              2,581 |
| `powf`   |             13 |                 11 |

out of 300,000 inputs per unary function and 200,000 `powf` pairs.

**Speed** (`measure_math_against_std`, then named `bench_against_std`, after
S2): one thread, release, median ns per call (or per element, for slices) over
interleaved rounds, against the C runtime's `f32` function (for slices: a plain
loop applying it in the call sites' expression). "Native" is a
`target-cpu=native` build, "base" a baseline `x86-64` build; the slice columns
are the tiers, and a base build at `avx512` is what a released binary runs on
this CPU. Windows CPU load 1-3% around the runs; WSL load average 0.00 at the
start.

Per call:

| Function (inputs)       | Win native | UCRT | Win base | UCRT | WSL native | glibc | WSL base | glibc |
| ----------------------- | ---------: | ---: | -------: | ---: | ---------: | ----: | -------: | ----: |
| `exp` (softmax, -20..0) |       2.34 | 1.40 |     2.62 | 1.38 |       2.39 |  1.13 |     2.77 |  1.15 |
| `ln` (1e-6..4)          |       6.14 | 1.78 |     5.80 | 1.79 |       6.24 |  1.39 |     6.15 |  1.32 |
| `ln_1p` (-0.9..4)       |       6.81 | 2.73 |     6.41 | 2.75 |       6.91 |  2.42 |     6.53 |  2.43 |
| `tanh` (-6..6)          |       4.53 | 4.86 |     4.93 | 4.88 |       4.52 |  2.79 |     5.06 |  2.79 |
| `sin` (RoPE angles)     |       7.67 | 3.49 |     8.03 | 3.47 |       7.66 |  2.12 |     7.66 |  2.19 |
| `cos` (RoPE angles)     |       7.69 | 3.46 |     8.29 | 3.33 |       7.59 |  2.26 |     7.96 |  2.37 |
| `silu` (-6..6)          |       3.30 | 2.22 |     4.37 | 2.23 |       3.33 |  1.71 |     4.38 |  1.92 |
| `powf` (RoPE `theta^e`) |      21.78 | 4.08 |    22.87 | 4.14 |      22.34 |  2.88 |    22.98 |  2.80 |

Per slice element, by tier:

| Slice             | Win base: UCRT | baseline | avx2 | avx512 | WSL base: glibc | baseline | avx2 | avx512 |
| ----------------- | -------------: | -------: | ---: | -----: | --------------: | -------: | ---: | -----: |
| `exp_slice`       |           1.10 |     1.13 | 0.77 |   0.62 |            1.05 |     1.17 | 0.80 |   0.64 |
| `exp_sub_slice`   |           1.10 |     1.20 | 0.83 |   0.65 |            1.06 |     1.26 | 0.87 |   0.67 |
| `tanh_slice`      |           4.25 |     2.38 | 1.28 |   0.87 |            2.32 |     2.48 | 1.33 |   0.90 |
| `sigmoid_slice`   |           1.15 |     1.43 | 0.91 |   0.70 |            1.17 |     1.50 | 0.94 |   0.73 |
| `silu_slice`      |           1.15 |     1.43 | 0.91 |   0.70 |            1.19 |     1.49 | 0.95 |   0.73 |
| `gelu_tanh_slice` |           4.74 |     2.63 | 1.41 |   0.97 |            3.50 |     2.76 | 1.47 |   1.13 |

In a native build every tier is the native code (the build's own features are
already wide; the columns differ only in loop shape): Windows `exp_slice`
0.63-0.65, `silu_slice` 0.70-0.73, `gelu_tanh_slice` 1.04-1.16 per element; WSL
0.65-0.67, 0.73-0.77, 1.03-1.11.

**The two-lane path against the C runtime.** How the tuning moved the baseline
tier (Windows, baseline build, ns per element; the C runtime's loop 1.09-1.11
for `exp`, 1.15-1.18 for `sigmoid`/`silu`; each row's bits identical to the row
above, by the exhaustive tests where the row was kept):

| Variant                                                                | `exp_slice` | `sigmoid_slice` | `gelu_tanh_slice` |
| ---------------------------------------------------------------------- | ----------: | --------------: | ----------------: |
| S1: 64 entries, degree 6 by Horner, `2^k` by a multiply                |        1.76 |            2.55 |              3.60 |
| 64 entries, degree 6 by Estrin, `2^k` built in the table's bits        |        1.48 |            2.17 |              3.65 |
| 256 entries, degree 4 by Estrin (the loop vectorizer leaves it scalar) |        2.20 |            1.94 |              3.58 |
| the same, blocks of 2 for the SLP vectorizer                           |        1.27 |            1.91 |              3.49 |
| the same, blocks of 4 (kept)                                           |        1.14 |            1.97 |              3.54 |
| blocks of 8                                                            |        2.22 |            1.98 |              3.62 |
| blocks of 4, helpers in two passes (kept)                              |        1.15 |            1.46 |              2.69 |

(Single runs at 1-5% load; the kept numbers are re-measured in the table above.)
So at baseline `exp` is at the C runtime's speed (1.13-1.17 against 1.05-1.10,
3-11% slower), and `sigmoid`/`silu` are 24-28% slower than the C runtime's loop,
which needs half the accuracy; `gelu_tanh` is faster than both C runtimes,
`tanh` faster than UCRT and 7% slower than glibc 2.43. The remaining gap is the
two-lane binary64 arithmetic that correct rounding needs (about twice the
polynomial work of `expf`'s) and the table lookups, which stay scalar without a
gather. On x86-64 this tier only runs on a CPU without AVX2; on aarch64 it is
the NEON path, not measured.

**What it costs a forward** (per-op profile, `INFR_PROF_OPS=1`, one pp512
forward of each warm rep, two per build, 16 threads, Windows at 1-3% load; the
same binaries interleaved; "forced" is the baseline build with the math slices
forced to their baseline tier, the no-wide-path case, by the switch
`kernels.cpu.max_tier` has since replaced), in ms:

| Model, build                | `GatedAct` before |       after | `QkNormRope` before |     after | forward before |         after |
| --------------------------- | ----------------: | ----------: | ------------------: | --------: | -------------: | ------------: |
| Qwen3-1.7B Q4_K_M, native   |       17.37-18.14 | 16.28-16.57 |           9.14-9.35 | 7.89-8.62 |    450.1-455.3 |   443.1-448.1 |
| Qwen3-1.7B, baseline build  |       17.90-18.73 | 15.23-15.94 |           8.96-9.43 | 8.53-8.88 |  1515.2-1558.2 | 1490.2-1569.5 |
| Qwen3-1.7B, forced baseline |       17.90-18.73 | 17.91-18.64 |           8.96-9.43 | 8.56-8.84 |  1515.2-1558.2 | 1498.6-1550.6 |
| gemma-3-1b Q4_K_M, native   |       46.52-47.77 | 18.53-18.99 |           7.05-7.17 | 3.95-4.15 |    844.8-866.6 |   831.5-846.8 |
| gemma-3-1b, baseline build  |       47.87-48.44 | 18.36-18.83 |           5.73-6.30 | 4.33-4.85 |  1352.7-1392.8 | 1311.5-1374.5 |
| gemma-3-1b, forced baseline |       47.87-48.44 | 25.25-25.35 |           5.73-6.30 | 4.29-4.59 |  1352.7-1392.8 | 1338.7-1366.0 |

`Attention` did not move measurably (Qwen3 80.8-85.9 ms native before and after;
its `exp` was about 5% of it). The baseline build is three times slower than
native for reasons outside this module (attention's dots and the other
autovectorized loops). Whole-prefill throughput on Qwen3-1.7B did not change
measurably: `infr bench` pp512, six interleaved rounds of three reps, gave
976-1143 t/s before and 1124-1159 after, and the S2 reviewer's nine interleaved
rounds gave 1075-1152 before and 960-1138 after. The reviewer measured
gemma-3-1b decode at 39.4-40.8 t/s before and 43.5-44.7 after, with its
`GatedAct` going from about 1.8 to 0.73 ms per call in prefill and from 52 to
11.7 µs in decode. (An earlier six-round tg128 run on gemma saw 37.9-39.4 before
and 37.2-39.4 after; it was a different window, so its figures do not compare
with the reviewer's.)

**Decode RoPE, and the RoPE frequency cache.** S2 first computed the RoPE
frequencies (one correctly rounded `powf` per pair, about 22 ns against the C
runtime's 4) once per op, which a one-row decode op never amortizes: per-call
`QkNormRope` time went up. The CPU backend now keeps one table per distinct
`(theta, rope_dim)` for its whole life (`CpuBackend::rope_freqs`), so decode
pays no `powf` at all. Per-call decode time (`INFR_PROF_OPS=1`,
`infr bench -p 0 -n 64 -r 2`, native builds, four interleaved rounds, no other
build or test process running; total CPU 33% on average including the bench's
own threads), in µs:

| Model, op                  | `origin/main` | S2 before the cache | with the cache |
| -------------------------- | ------------: | ------------------: | -------------: |
| gemma-3-1b, `QkNormRope`   |       4.0-4.1 |             5.6-5.7 |        2.3-2.4 |
| Qwen3-0.6B, `QkNormRope`   |           3.3 |             4.0-4.1 |            2.5 |
| Qwen3.5-0.8B, `QkNormRope` |       3.3-3.5 |             3.6-3.9 |        2.7-2.9 |
| Qwen3.5-0.8B, `DeltaNet`   |   112.9-117.5 |         121.3-124.8 |      40.3-41.4 |

`DeltaNet` was 5-10% slower per decode call on the S2 branch than on
`origin/main` (reproduced over 6 and 5 interleaved rounds at tg128). Moving the
three gate functions out of the per-head task changed nothing (128.7-133.7 µs
against 129.6-133.1 without the move, same rounds), so the gate math was not the
cause, and no codegen cause was found. The call was dominated by copying the
recurrent state, not by arithmetic: each head scanned a copy of its state and a
serial gather copied every head back, two copies of the whole state per call.
`deltanet_scan` now scans each head's state slice where it lies, the same
operations in the same order (its bit-identity test against the serial reference
passes), and a decode call takes about a third of the time. Qwen3.5-0.8B tg64
went from 56.2-56.9 t/s (`origin/main`) and 57.2-58.2 (S2 before) to 64.7-65.3.
gemma-3-1b tg64 in the same rounds: 35.5-36.6, 39.2-39.7 and 37.4-38.0; the last
build's `Linear m=1 1152x6912 Q5_0` took 280-282 µs per call against 249-259 in
the other two, a kernel no change here touches. The cause was not found; a
review saw nothing on the one-row Linear path in the changes between the builds.
Two guesses: code placement, or the RoPE cache removing one allocation per op,
which moves the address and alignment of the activation buffer (comparing that
address mod 64 and mod 4096 in the two builds would settle it). It moved gemma's
whole decode by about 5%, so a decode A/B on this machine can show a few percent
that belongs to neither side.

## Measured (2026-12-08, Ryzen 9 9950X3D, Linux)

Moved here on 2026-12-15 from `perf/devices/rx7900xtx-radv.md`, where it was
recorded as "2026-12-08: CPU math against std (`d9e509ba`)"; a CPU measurement
is not about the card.

Release build of `d9e509ba` (`main`), 3 runs under `gatr perf`. The 1-minute
load was 0.90 at the start and 0.90 at the end, and the script's marker before
every run read 0.90.

`infr_core::math` against std on this machine's CPU, an AMD Ryzen 9 9950X3D (16
cores, one thread), Linux 7.3.7, compiled-in features
`sse4.2 avx avx2 fma avx512f avx512dq avx512vl avx512bw`, slice tiers
`baseline`, `avx2` and `avx512`,
`cargo nextest run -p infr-core --release --locked --test math_bench --run-ignored all --no-capture -E 'test(=measure_math_against_std)'`,
with the test's default size (65536 inputs per case, 15 timed reps per arm after
one warm-up each, arms alternated), the check "all 36 cases agree with their
baselines" passing in every run. Each figure is the median ns per call (per
element for a slice function) of its run:

| Case                                            | `infr_core::math` ns (runs 1/2/3) | Baseline ns (runs 1/2/3) | Ratio (runs 1/2/3) |
| ----------------------------------------------- | --------------------------------- | ------------------------ | ------------------ |
| exp (softmax, -20..0)                           | 2.40 / 2.41 / 2.41                | 1.18 / 1.18 / 1.18       | 2.03 / 2.04 / 2.04 |
| ln (1e-6..4)                                    | 5.92 / 5.97 / 5.96                | 1.35 / 1.37 / 1.35       | 4.39 / 4.37 / 4.41 |
| ln_1p (-0.9..4)                                 | 6.70 / 6.70 / 6.74                | 2.38 / 2.39 / 2.39       | 2.82 / 2.81 / 2.82 |
| tanh (-6..6)                                    | 4.51 / 4.52 / 4.53                | 2.75 / 2.75 / 2.76       | 1.64 / 1.65 / 1.64 |
| sin (RoPE angles)                               | 7.38 / 7.36 / 7.41                | 2.04 / 2.14 / 2.05       | 3.62 / 3.44 / 3.61 |
| cos (RoPE angles)                               | 7.38 / 7.37 / 7.40                | 2.11 / 2.10 / 2.12       | 3.51 / 3.51 / 3.49 |
| sin_cos (RoPE angles; two calls)                | 7.53 / 7.50 / 7.58                | 3.73 / 3.73 / 3.75       | 2.02 / 2.01 / 2.02 |
| powf (RoPE theta^e)                             | 21.50 / 21.49 / 21.61             | 2.93 / 2.92 / 2.94       | 7.33 / 7.35 / 7.35 |
| powf (0.01..100 ^ -8..8)                        | 22.38 / 22.34 / 22.46             | 2.84 / 2.84 / 2.86       | 7.88 / 7.87 / 7.85 |
| sigmoid (-6..6)                                 | 3.15 / 3.15 / 3.17                | 1.50 / 1.49 / 1.51       | 2.11 / 2.11 / 2.10 |
| silu (-6..6)                                    | 3.26 / 3.25 / 3.28                | 1.54 / 1.54 / 1.55       | 2.12 / 2.11 / 2.12 |
| gelu_tanh (-6..6)                               | 6.59 / 6.57 / 6.63                | 4.16 / 4.19 / 4.23       | 1.59 / 1.57 / 1.57 |
| softplus (-20..20)                              | 10.49 / 10.46 / 10.58             | 3.70 / 3.69 / 3.72       | 2.84 / 2.84 / 2.84 |
| rope_sin_cos (pos, freq, divisor; two calls)    | 4.19 / 4.11 / 4.14                | 2.32 / 2.31 / 2.33       | 1.80 / 1.77 / 1.78 |
| rope_freqs (theta, rope_dim 128; per row of 64) | 1417.72 / 1413.44 / 1421.63       | 148.82 / 147.96 / 148.79 | 9.53 / 9.55 / 9.55 |
| exp_slice (-20..0) [baseline]                   | 0.64 / 0.64 / 0.64                | 0.99 / 0.98 / 0.98       | 0.65 / 0.65 / 0.65 |
| exp_slice_to (-20..0) [baseline]                | 0.65 / 0.65 / 0.65                | 1.01 / 1.00 / 1.01       | 0.65 / 0.65 / 0.65 |
| exp_sub_slice (-10..10, m = 3) [baseline]       | 0.70 / 0.69 / 0.69                | 1.09 / 1.09 / 1.09       | 0.64 / 0.63 / 0.64 |
| tanh_slice (-6..6) [baseline]                   | 0.90 / 0.90 / 0.90                | 2.27 / 2.26 / 2.27       | 0.40 / 0.40 / 0.40 |
| sigmoid_slice (-6..6) [baseline]                | 0.74 / 0.74 / 0.74                | 1.18 / 1.18 / 1.18       | 0.63 / 0.63 / 0.62 |
| silu_slice (-6..6) [baseline]                   | 0.75 / 0.75 / 0.75                | 1.19 / 1.18 / 1.19       | 0.63 / 0.63 / 0.63 |
| gelu_tanh_slice (-6..6) [baseline]              | 1.07 / 1.07 / 1.07                | 3.45 / 3.44 / 3.46       | 0.31 / 0.31 / 0.31 |
| exp_slice (-20..0) [avx2]                       | 0.64 / 0.64 / 0.64                | 1.01 / 1.00 / 1.01       | 0.64 / 0.64 / 0.64 |
| exp_slice_to (-20..0) [avx2]                    | 0.65 / 0.64 / 0.65                | 1.02 / 1.01 / 1.01       | 0.64 / 0.64 / 0.64 |
| exp_sub_slice (-10..10, m = 3) [avx2]           | 0.68 / 0.68 / 0.68                | 1.10 / 1.09 / 1.10       | 0.62 / 0.62 / 0.62 |
| tanh_slice (-6..6) [avx2]                       | 0.89 / 0.88 / 0.89                | 2.28 / 2.27 / 2.28       | 0.39 / 0.39 / 0.39 |
| sigmoid_slice (-6..6) [avx2]                    | 0.72 / 0.71 / 0.72                | 1.19 / 1.18 / 1.19       | 0.60 / 0.60 / 0.60 |
| silu_slice (-6..6) [avx2]                       | 0.72 / 0.71 / 0.72                | 1.19 / 1.18 / 1.20       | 0.60 / 0.60 / 0.60 |
| gelu_tanh_slice (-6..6) [avx2]                  | 1.10 / 1.09 / 1.10                | 3.46 / 3.43 / 3.45       | 0.32 / 0.32 / 0.32 |
| exp_slice (-20..0) [avx512]                     | 0.64 / 0.64 / 0.64                | 1.01 / 1.00 / 1.01       | 0.64 / 0.64 / 0.63 |
| exp_slice_to (-20..0) [avx512]                  | 0.65 / 0.65 / 0.65                | 1.02 / 1.01 / 1.02       | 0.64 / 0.64 / 0.64 |
| exp_sub_slice (-10..10, m = 3) [avx512]         | 0.68 / 0.68 / 0.68                | 1.10 / 1.10 / 1.10       | 0.62 / 0.62 / 0.62 |
| tanh_slice (-6..6) [avx512]                     | 0.90 / 0.89 / 0.90                | 2.28 / 2.27 / 2.29       | 0.39 / 0.39 / 0.39 |
| sigmoid_slice (-6..6) [avx512]                  | 0.72 / 0.71 / 0.72                | 1.19 / 1.18 / 1.19       | 0.60 / 0.60 / 0.60 |
| silu_slice (-6..6) [avx512]                     | 0.72 / 0.71 / 0.72                | 1.19 / 1.21 / 1.20       | 0.60 / 0.59 / 0.60 |
| gelu_tanh_slice (-6..6) [avx512]                | 1.10 / 1.09 / 1.10                | 3.46 / 3.43 / 3.47       | 0.32 / 0.32 / 0.32 |

## Measured (2026-12-08, Ryzen 5 7600, Linux)

Moved here on 2026-12-15 from `perf/devices/raphael-radv-ddr5-5600-32gb.md`,
where it was recorded as "2026-12-08: CPU math against std (`816ad00a`)"; a CPU
measurement is not about the card.

Release build of `816ad00a`, 3 runs under `gatr perf`, each run the last of a
round that first ran the GPU `math.glsl` benchmark on `Vulkan0`, then on
`Vulkan1`. Before every run the script waited for the 1-minute load below 1.0,
the RX 9060 XT junction below 50 C and the CPU Tctl below 60 C; that check ran
before the run, and in round 1 the cpu run built after the check, before its
timed test (one `Compiling` line, 5.86 s). Linux 7.3.7-arch1-1. All 3 runs
exited 0 and passed (`1 passed`).

Per-run 1-minute load, at the start and end of the run: round 1 0.97 and 1.69,
round 2 0.79 and 0.79, round 3 0.63 and 0.63. The round 1 end-load of 1.69 is
likely that run's own rebuild (the load average is not read inside the test).

`infr_core::math` against std on this machine's CPU, an AMD Ryzen 5 7600 (6
cores, one thread), Linux 7.3.7, compiled-in features
`sse4.2 avx avx2 fma avx512f avx512dq avx512vl avx512bw`, slice tiers
`baseline`, `avx2` and `avx512`,
`cargo nextest run -p infr-core --release --locked --run-ignored all --no-capture -E 'test(=measure_math_against_std)'`,
with the test's default size (65536 inputs per case, 15 timed reps per arm after
one warm-up each, arms alternated, one thread), the check "all 36 cases agree
with their baselines" passing in every run. Each figure is the median ns per
call (per element for a slice function) of its run; each cell lists runs 1/2/3.
Run 1's `infr_core::math` ns are 0.82 to 0.94 times run 2's across the rows
(3.13 against 3.79 ns for `exp`, whose baseline is 2.14 against 2.59 ns) while
the ratios agree; the cause is not found.

| Case                                            | `infr_core::math` ns (runs 1/2/3) | Baseline ns (runs 1/2/3) | Ratio (runs 1/2/3)    |
| ----------------------------------------------- | --------------------------------- | ------------------------ | --------------------- |
| exp (softmax, -20..0)                           | 3.13 / 3.79 / 3.79                | 2.14 / 2.59 / 2.61       | 1.46 / 1.46 / 1.45    |
| ln (1e-6..4)                                    | 7.15 / 8.69 / 8.69                | 2.14 / 2.60 / 2.61       | 3.34 / 3.35 / 3.33    |
| ln_1p (-0.9..4)                                 | 7.81 / 9.47 / 9.47                | 3.19 / 3.87 / 3.88       | 2.45 / 2.45 / 2.44    |
| tanh (-6..6)                                    | 5.71 / 6.69 / 6.66                | 4.01 / 4.67 / 4.68       | 1.43 / 1.43 / 1.42    |
| sin (RoPE angles)                               | 9.18 / 11.11 / 11.13              | 2.52 / 3.05 / 3.07       | 3.64 / 3.64 / 3.63    |
| cos (RoPE angles)                               | 9.20 / 11.15 / 11.17              | 2.85 / 3.42 / 3.43       | 3.23 / 3.26 / 3.26    |
| sin_cos (RoPE angles; two calls)                | 9.30 / 11.28 / 11.27              | 5.53 / 6.72 / 6.72       | 1.68 / 1.68 / 1.68    |
| powf (RoPE theta^e)                             | 32.85 / 38.26 / 38.29             | 3.93 / 4.58 / 4.57       | 8.37 / 8.35 / 8.37    |
| powf (0.01..100 ^ -8..8)                        | 33.92 / 39.49 / 39.50             | 3.97 / 4.64 / 4.63       | 8.55 / 8.52 / 8.54    |
| sigmoid (-6..6)                                 | 3.78 / 4.59 / 4.58                | 2.18 / 2.65 / 2.64       | 1.74 / 1.73 / 1.74    |
| silu (-6..6)                                    | 3.99 / 4.87 / 4.84                | 2.21 / 2.67 / 2.67       | 1.80 / 1.82 / 1.81    |
| gelu_tanh (-6..6)                               | 8.48 / 9.88 / 9.87                | 5.49 / 6.41 / 6.40       | 1.54 / 1.54 / 1.54    |
| softplus (-20..20)                              | 13.29 / 16.13 / 16.10             | 4.89 / 5.95 / 5.90       | 2.72 / 2.71 / 2.73    |
| rope_sin_cos (pos, freq, divisor; two calls)    | 5.15 / 6.27 / 6.24                | 3.00 / 3.65 / 3.63       | 1.72 / 1.72 / 1.72    |
| rope_freqs (theta, rope_dim 128; per row of 64) | 2090.67 / 2445.86 / 2444.88       | 203.09 / 236.60 / 236.54 | 10.29 / 10.34 / 10.34 |
| exp_slice (-20..0) [baseline]                   | 0.89 / 1.09 / 1.09                | 1.85 / 2.24 / 2.24       | 0.48 / 0.49 / 0.48    |
| exp_slice_to (-20..0) [baseline]                | 0.90 / 1.09 / 1.09                | 1.84 / 2.23 / 2.23       | 0.49 / 0.49 / 0.49    |
| exp_sub_slice (-10..10, m = 3) [baseline]       | 0.94 / 1.15 / 1.14                | 1.84 / 2.23 / 2.23       | 0.51 / 0.52 / 0.51    |
| tanh_slice (-6..6) [baseline]                   | 1.28 / 1.53 / 1.55                | 3.10 / 3.71 / 3.71       | 0.41 / 0.41 / 0.42    |
| sigmoid_slice (-6..6) [baseline]                | 1.12 / 1.31 / 1.30                | 1.91 / 2.23 / 2.23       | 0.59 / 0.59 / 0.58    |
| silu_slice (-6..6) [baseline]                   | 1.11 / 1.35 / 1.35                | 1.87 / 2.27 / 2.27       | 0.59 / 0.60 / 0.59    |
| gelu_tanh_slice (-6..6) [baseline]              | 1.77 / 2.07 / 2.06                | 4.53 / 5.28 / 5.28       | 0.39 / 0.39 / 0.39    |
| exp_slice (-20..0) [avx2]                       | 0.90 / 1.08 / 1.08                | 1.85 / 2.24 / 2.24       | 0.49 / 0.48 / 0.48    |
| exp_slice_to (-20..0) [avx2]                    | 0.90 / 1.09 / 1.08                | 1.84 / 2.23 / 2.23       | 0.49 / 0.49 / 0.49    |
| exp_sub_slice (-10..10, m = 3) [avx2]           | 0.94 / 1.14 / 1.14                | 1.84 / 2.23 / 2.23       | 0.51 / 0.51 / 0.51    |
| tanh_slice (-6..6) [avx2]                       | 1.21 / 1.48 / 1.45                | 3.06 / 3.71 / 3.71       | 0.39 / 0.40 / 0.39    |
| sigmoid_slice (-6..6) [avx2]                    | 1.06 / 1.23 / 1.22                | 1.91 / 2.23 / 2.23       | 0.55 / 0.55 / 0.55    |
| silu_slice (-6..6) [avx2]                       | 1.02 / 1.23 / 1.23                | 1.87 / 2.27 / 2.27       | 0.54 / 0.54 / 0.54    |
| gelu_tanh_slice (-6..6) [avx2]                  | 1.43 / 1.68 / 1.68                | 4.55 / 5.30 / 5.30       | 0.32 / 0.32 / 0.32    |
| exp_slice (-20..0) [avx512]                     | 0.93 / 1.08 / 1.08                | 1.92 / 2.24 / 2.24       | 0.48 / 0.48 / 0.48    |
| exp_slice_to (-20..0) [avx512]                  | 0.89 / 1.08 / 1.08                | 1.84 / 2.23 / 2.23       | 0.49 / 0.49 / 0.49    |
| exp_sub_slice (-10..10, m = 3) [avx512]         | 0.94 / 1.12 / 1.14                | 1.84 / 2.20 / 2.23       | 0.51 / 0.51 / 0.51    |
| tanh_slice (-6..6) [avx512]                     | 1.19 / 1.42 / 1.45                | 3.06 / 3.59 / 3.69       | 0.39 / 0.40 / 0.39    |
| sigmoid_slice (-6..6) [avx512]                  | 1.06 / 1.20 / 1.19                | 1.91 / 2.11 / 2.17       | 0.55 / 0.57 / 0.55    |
| silu_slice (-6..6) [avx512]                     | 1.02 / 1.18 / 1.18                | 1.87 / 2.12 / 2.18       | 0.54 / 0.56 / 0.54    |
| gelu_tanh_slice (-6..6) [avx512]                | 1.44 / 1.54 / 1.57                | 4.55 / 4.87 / 5.00       | 0.32 / 0.32 / 0.32    |

## The bit-identity phase's record (2026-11-17)

Recorded when the CPU bit-identity plan (last present at `90540239`) was closed:
the measurement that found the cause, the guarantee as it was staged, and the
evidence of each slice, as the plan wrote them. "S0" to "S6" and "L1" to "L3"
name that plan's slices and milestones; the sections above say what was built.
What the GPU half (G1 to G4) built is in `docs/testing/gpu-tolerance.md`; what
it left is in
[`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md) and
[`tolerance-rows-by-content`](../backlog/tolerance-rows-by-content.md).

### 0. The cause, measured

A standalone probe evaluated each math function the CPU path takes from the C
runtime on a few hundred thousand f32 inputs, natively on Windows (rustc
1.100.0, MSVC, UCRT) and under WSL Ubuntu 26.04 (rustc 1.99.0, glibc 2.43) on
the same Ryzen, at baseline and at `target-cpu=native` **[ran]**. Baseline and
native agree with each other on each system. Windows against Linux:

| Function                                   | Inputs differing | Max ULP |
| ------------------------------------------ | ---------------- | ------- |
| `f32::exp`                                 | 267 of 400k      | 1       |
| `f32::ln`                                  | 75 of 300k       | 1       |
| `f32::ln_1p`                               | 69,165 of 300k   | 1       |
| `f32::tanh`                                | 5,131 of 300k    | 1       |
| `f32::powf` (RoPE bases)                   | 153 of 203k      | 1       |
| `sin`/`cos` at Qwen3's RoPE angles         | 4,970 of 524k    | 1       |
| `f32::mul_add`, `f64::mul_add` (any build) | 0                | 0       |

So the recorded guess was right: the difference is the C runtime's math
functions, and it enters at layer 0 of every forward (RoPE `sin`/`cos`/`powf`),
then every attention softmax (`exp`), every SiLU or GELU, the MoE router and
DeltaNet. Greedy text forks at the first near-tie, which is why short goldens
agreed and long ones carried `per_os` hashes until S2.

Neither runtime is correctly rounded across the board; glibc 2.43's `tanhf` and
`log1pf` are **[ran]**, which means Linux output also depends on the glibc
VERSION (the released binary links the user's glibc), a plausible cause of the
runner-against-dev-box divergence `docs/testing/synthetic-models.md` records
**[I]**.

Nothing else was found that differs between operating systems **[read]**: thread
count never changes an arithmetic order (the pool only partitions outputs);
there is no fast-math, contraction, FTZ or DAZ; allocator state never reaches
results; the RNG is integer xorshift. `mul_add` is exact everywhere (hardware
FMA, or the C runtime's software `fma`, which the probe found identical) but is
a slow library call on the baseline x86 builds CI and the release ship.

### 3. The guarantee, as milestones

- **L1 — identical across operating systems.** The math module, every call site
  migrated, a lint against the platform library. One re-bless of the CPU
  goldens.
- **L2 — identical across SIMD tiers, CPUs and thread counts.** Holds by design,
  outside the production F16 and BF16 dots from `avx512` up (above); needs
  proof: a forced-tier switch (`kernels.cpu.max_tier`), op-level hashes at every
  tier the host supports and at several thread counts, a tier-against-scalar
  kernel test for every family, and row-count identity for the MoE layer and
  attention. Cheap unless a family fails, in which case its kernel is made to
  match the scalar expression. The prefill `Op::Linear`'s cache blocking is
  sized from each machine's caches and thread count (`kernels.cpu.prefill_*`,
  `crates/infr-cpu/src/prefill.rs`), so two machines run different schedules;
  their goldens agree only because every blocking gives the same bits, which
  `infr-cpu`'s `linear_prefill_is_bit_identical_under_every_blocking` holds on
  every route the host has: the packed AVX-512 VNNI GEMM only where the CPU has
  it, and the per-row routes everywhere (its `per_row_only` pin reaches them on
  a VNNI host and changes nothing elsewhere). **[ran]** The CPU goldens under a
  forced blocking (`INFR_CPU_PREFILL_ROWS=24`, `_TOKENS=5`, `_SPAN=13`), on a
  Ryzen 9 9950X3D under Windows at the commit "docs: measure the prefill span,
  note invariance": `cpu_golden_qwen3` (Qwen3-0.6B), `cpu_golden_gemma3`
  (gemma-3-1b) and `cpu_golden_qwen35` (Qwen3.5-0.8B), all `Q4_K_M`, and
  `cpu_golden_qwen3_quants` (now `cpu_golden_qwen3_quant_*`; the Qwen3-0.6B
  quants in the cache), `4 passed; 0 failed; 1 ignored`.
- **L3 — identical across architectures.** aarch64 runs the scalar kernels and
  `mul_add` is exact on both, so this should follow from L1 **[I]**; it needs
  the same hashes asserted on macOS arm64, an audit of `f32::max` at ±0, and a
  rule that any future NEON kernel matches scalar (a possible speed cost only
  then).

No part is expected to cost measurable speed; the one to measure is correctly
rounded `sin`/`cos` for RoPE at long context.

### 5. Slices

| #   | Slice                                                                                                                                                                                                                                                                                                                                         | Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S0  | **Done.** An env-gated per-op output hash in the CPU executor (`INFR_CPU_OP_HASH`), kept as a debug aid; the cross-OS bisect on the cached Qwen3-0.6B case whose `per_os` hashes differ                                                                                                                                                       | **[ran]** First difference: graph 0, op 5, layer 0's `QkNormRope`, its inputs identical on both systems; 470 of graph 0's 477 ops differ after it. Ops that are a SOURCE of difference (inputs equal, output not): `QkNormRope` (96), `GatedAct`/SiLU (37), `Attention`'s softmax (7); never Linear, RmsNorm, Add, WriteKv, EmbedGather or Argmax. First differing token in graph 41 (the second prompt)                                                                                                                                                                         |
| S1  | **Done.** `infr_core::math`, the known-answer table and its generator, the exhaustive test, the grid hash on every system, the lint with today's sites allowlisted; slice forms of `exp`, `tanh`, `sigmoid`, `silu`, `gelu_tanh`                                                                                                              | **[ran]** Every unary function correctly rounded on all 2^32 inputs; `powf` correctly rounded on every input tested (not proven); grid hashes identical on Windows (native, baseline) and WSL; slices identical to the scalars on all 2^32 inputs. Details and speed: [`docs/internals/math.md`](../internals/math.md)                                                                                                                                                                                                                                                           |
| S2  | **Done.** Every call site migrated (slice forms on the hot paths, one shared RoPE helper), the allowlist emptied and the lint made exceptionless, the CPU goldens re-blessed once, `per_os` deleted; with it S5: the slices dispatched at run time to baseline/AVX2/AVX-512 (`kernels.cpu.math_tier` forces one), and the two-lane path tuned | **[ran]** One hash per case, identical natively on Windows and under WSL, for every cached CPU golden (five of the 17 cached cases changed text on each system, against the checked-in hashes); the goldens identical with the math forced to each tier on a baseline build; every slice identical to its scalar function at every tier on all 2^32 inputs; llama.cpp distances unchanged (synthetic oracles, Qwen3-0.6B dump). Speed and the table of changes: [`docs/internals/math.md`](../internals/math.md)                                                                 |
| S3  | **Done.** The op-level hash suite (`crates/infr-cpu/tests/op_hashes.rs`) in the normal test job on all three systems; two goldens (Qwen3-0.6B, Qwen3.5-0.8B) after the `test` matrix suite on Windows and macOS, with `INFR_TEST_REQUIRE_MODELS` so a missing model fails; Qwen3.5-0.8B back in the Linux goldens job                         | **[ran]** 158 cases covering all 39 `Op` variants, every KV cache format and each pool size threshold, one hash each at every tier (scalar, AVX2, AVX-512, AVX-512 VNNI) and at 1, 2, 3, 7, 33 and 32 threads, the same on Windows and under WSL. **[U]** CI steps not run before the push: Windows and macOS goldens, macOS op hashes (the first aarch64 run; the macOS golden step is informational until it passes)                                                                                                                                                           |
| S4  | **Done.** `kernels.cpu.max_tier` (one ceiling for the kernels and the math slices, replacing `math_tier`); every kernel family against its scalar kernel at every tier; thread-count and row-count identity; the float `min`/`max` audit                                                                                                      | **[ran]** One family failed: AVX-512 Q8_0 (super-block activations) associated its block sums differently; fixed, which re-blessed Qwen3.5-0.8B (the new knight hash is the one a CI runner printed in July; the new France hash is not: unsettled until its first CI run). Every other family bit-identical at every tier. Six dense models bit-identical at chunk heights 512, 7, 3 and 1, Windows and WSL; MoE excluded by design                                                                                                                                             |
| S5  | **Done, in S2.** A vectorized `exp` (and `tanh`) identical to the scalar one                                                                                                                                                                                                                                                                  | see S2                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| S6  | **Done.** The f32 dots (`kernels::Dots`: `dot`, `dot_n`, `dot_mn`, `dot_f16`, `dot_bf16`, `axpy`, `mul_add_into`, `dequant_dot_rows`) run, on a build without FMA, an AVX2+FMA+F16C compilation of the same source, chosen once per graph under the `avx2` ceiling; the f16 dot and the f16 KV write convert eight values at a time           | **[ran]** Bits unchanged: `tier_tests` (each dot against scalar at every tier, and fused, with planted failures; the f16 narrowing against `half`'s software conversion on all 2^32 inputs), op hashes and goldens intact on Windows native and baseline and WSL. Baseline build: Qwen3-1.7B pp512 314-325 to 986-1027 tok/s (native 1036-1155), reference-mode decode 14.0-14.3 to 26.6-27.3 (one low run per build left out); native build level over eight paired rounds (one core busy with another agent's test). Details: [`docs/internals/math.md`](../internals/math.md) |

**What is left for L2 and L3.** L2 holds on the one AVX-512 machine every x86
tier was run on **[ran]**: every kernel family and the op suite at each tier,
thread counts 1 to 33, prefill chunk heights for six cached dense families. Its
listed exception was `Op::MoeFfn` across row counts; one row has taken the int8
expert kernels since 2026-11-18, and ERNIE-4.5-21B-A3B and Qwen3-30B-A3B are
bit-identical at the same heights on Windows and Linux **[ran]**. L3 **[ran, CI
2026-11-17]**: on `macos-15` (aarch64) the op suite, the math grid hashes and
`mul_add_exact` passed in the normal test job, and the goldens subset
(Qwen3-0.6B, Qwen3.5-0.8B) reproduced the same hashes as Linux and Windows; that
step is now required. Not run there: the other goldens, the exhaustive math
tests and the row-identity tests on real models. The `f32::min`/`max` audit
(`docs/internals/math.md`, "Identity across tiers, …") found one zero-sign site
reaching stored bits (fixed). `powf` is correctly rounded on every input tested,
not proven. S6 (FMA for the f32 dots on baseline builds) is done.
