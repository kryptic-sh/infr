# 24 — GPU math that behaves the same on every driver

**Status:** in progress: S1 (the `tanh` clamp) and S2 (the exact core, its
harness and the built-in lint) landed 2026-12-01, and S4 (quantizer determinism)
landed 2026-12-03 (owner, 2026-12-01: "we need to make them behave the same on
all hardware"). Its first slices feed plan 23, which assumes the GPU computes
the same functions everywhere; the order below says where.

## Why

The GPU kernels take their higher-level math from the driver's GLSL built-ins
(`exp`, `log`, `tanh`, `inversesqrt`, `/`, `round`, f16 conversions), whose
precision Vulkan leaves loose, and drivers use that slack. The AMD Windows
driver's `tanh` on the Raphael iGPU returns NaN for a large argument, which a
gemma-3-1b GELU gate reached on real text (B-DEEP-IGPU-FLOAT; a clamp,
`safe_tanh.glsl`, is the stopgap). The CPU already avoids its platform's math
library: plan 11 gave it correctly rounded functions of its own
(`crates/infr-core/src/math/`), and on the GPU only RoPE does the same
(`rope_angle.glsl`, held to f64 by `rope_angle_matches_f64`).

## What the review found (2026-12-01, read-only, origin/main at `6871ee47`)

- **NaN for real inputs:** only `tanh` (four call sites: the fused and strided
  GeGLU, the E2B gate, the softcap). Division of a value past 2^126 (SiLU and
  sigmoid at a gate below about −87) has no spec guarantee either; no NaN seen.
- **Errors large enough for the tolerance bounds:**
  - DeltaNet's softplus written `log(1 + exp(−|z|))`: `log` near 1 is held only
    to an absolute 2^-21, about 1% relative on a small result, compounding
    through the decay; the CPU uses `ln_1p`, a different formula. Matters for
    the hybrid models at depth.
  - The int8 quantizers' `round()`: the tie direction is the driver's, the CPU
    rounds half away from zero, and `amax / 127` and `1 / d` are held to 2.5
    ulp. GPU int8 codes can differ from the CPU's, which plan 23's int8
    simulation assumes they do not.
  - NVFP4's scale decode uses `exp2` (3 + 2|x| ulp even for an integer) and
    `/ 8.0`: a systematic error on a value that should be exact.
- **Bit differences only:** every softmax `exp` (attention, MoE routing,
  sampling), the norms' `sqrt` / `inversesqrt`, the attention-scale fallbacks,
  explicit `fma`, f16 narrowing on a device without round-to-nearest-even
  support, f16 subnormal flush.
- **Beyond the built-ins:** no shader declares float controls (subnormals may be
  flushed, `SignedZeroInfNanPreserve` absent); arithmetic outside `precise` may
  be contracted into an fma; subgroup and shared-memory reduction order varies
  by driver and wave size. Same bits everywhere needs these too.
- **Metal** turns fast math off, so its precise built-ins are used; one vendor,
  lower urgency. Its RoPE still uses built-ins (B-METAL-ROPE-BUILTINS).
- **A gap in plan 23:** its F32 class has no rounding to simulate, so a bound of
  "simulated distance × margin" is zero; it needs a floor, which this plan's
  remaining differences (reduction order, contraction) are what it absorbs.

## Design

One shared library, `crates/infr-vulkan/shaders/math.glsl`, whose functions are
ports of `infr_core::math`, f32 only (many GPUs lack f64), named after it:
`math_` and the CPU function's name (`math_ln`, `math_ln_1p`, not `log`):

- the exact core (S2, built): the error-free `math_two_prod` and `math_two_sum`,
  correctly rounded `math_div` and `math_sqrt`, and `math_rsqrt` written as the
  CPU's `1 / sqrt`. `math_two_prod` and `math_div` replace `rope_angle.glsl`'s
  two-product and long-division `rope_div` (the same bits on RoPE's domain);
  `rope_angle.glsl` now includes the library and keeps only RoPE's reduction and
  sine and cosine. The division and the root take a float estimate (a reciprocal
  or inverse-root seed and three Newton steps) and decide the result from the
  exact integer remainder, not a Dekker residual: a faithful root's residual
  `x - s * s` can need 25 bits, so it is not always exact in binary32, while the
  integer remainder modulo 2^32 always is. `docs/internals/math.md` has the
  details;
- `math_exp`, `math_expm1`, `math_tanh`, `math_ln_1p`, `math_ln`, and
  `math_sigmoid`, `math_silu`, `math_gelu_tanh`, `math_softplus` copying
  `infr_core::math`'s expressions operation for operation.

Each function is built from correctly rounded adds and multiplies under
`precise`, with no `fma` (Mesa folds even under `precise`), as `rope_angle.glsl`
is. Two accuracy levels are possible: deterministic (the same on every
conformant driver, within 1 to 2 ulp of the CPU, about 12 to 20 operations for
`exp`) and correctly rounded (the CPU's bits, double-float arithmetic plus a
slow path for hard cases, about 50 to 70 operations). The default is the level a
function's call sites can afford; hot paths are measured first.

Tests: `math_glsl_matches_cpu` (S2:
`crates/infr-vulkan/src/ops/math_glsl_tests.rs`) drives one probe kernel,
`math_test.comp`, with a mode per function, over a dense sweep and the special
values (±0, ±inf, NaN, subnormals, large arguments) and compares with the CPU
(`infr_core::math` for the functions later slices add);
`math_glsl_matches_cpu_on_every_input` is the 2^32 sweep. A lint,
`no_shader_calls_a_loose_builtin_outside_math_glsl`, bans the built-ins in every
shader, `math.glsl` included, beyond an allowlist of call counts that shrinks
slice by slice (81 entries, 148 calls, after S4, which removed the quantizers'
`round` and the NVFP4 decode's `exp2`; 87 and 157 at S2).
`math_corrections_stay_below_their_bound` holds the division's and root's
integer correction below its bound.

## Measuring the cost

`measure_math_glsl_against_the_builtins` (`ops/math_glsl_bench.rs`, kernel
`shaders/math_bench.comp`) times each public `math_*` function against the
built-in it replaces: `math_div` and `/`, `math_sqrt` and `sqrt`, `math_rsqrt`
and `inversesqrt`, `math_round` and `round`, `math_round_even` and `roundEven`,
`math_exp2` and `exp2`, `math_two_prod` and `a * b` (and again against `a * b`
plus an `fma` error term, the fused form a device with one would use),
`math_two_sum` and `a + b`. The internal helpers (`math_unpack`,
`math_round_pack`, the `*_traced` variants) are not timed. The two arms of a
function alternate after a warm-up each; the time is the command buffer's GPU
timestamp pair (`gpu_secs`, as the submit splitter reads it), or wall time where
the queue writes none. It prints the device and driver, then per function the
median, min and max device ns per call of both arms and their ratio. A K=1 run
of every chain is checked against the host first, so a chain wired to the wrong
function fails the test.

Each invocation runs a dependent chain: the state feeds the next call, and the
operand is re-derived every step from the operand's start and bits of the state
(`vary` in the shader: an exact XOR of the low mantissa bits), so neither the
call nor any work on the operand alone (the divisor's reciprocal, the split of a
factor) can be hoisted out of the loop. The exception is the `exp2` chains,
whose argument is rebuilt from the state each step already. The inputs come from
the ranges `inputs()` documents (random significands, since the correction steps
depend on them; `math_exp2` takes integer exponents only; the roundings include
exact ties). The values do not stay spread: most chains contract to a per-lane
attractor (division, the roots, the roundings, the two transforms), so after a
few steps each lane repeats nearly the same operands, and the correction
branches are uniform per lane, though they differ between lanes; only the low
bits of the operand keep moving. The `math_two_prod` and `math_two_sum` library
chains also add their two halves, which the plain `a * b` and `a + b` baselines
do not, so those two ratios include one add (the `fma` baseline adds both).
Every chain except `exp2` also pays the same operand re-derivation in both arms,
so those ratios understate the difference, and `exp2`'s ratio is not comparable
to the others. The figure is a per-call cost at full occupancy, not one call's
latency, and the test prints whether the times were device timestamps or the
wall-time fallback. It is `#[ignore]`d and GPU-only; run it on the device to
measure, one at a time:

```sh
INFR_DEV=Vulkan1 cargo nextest run -p infr-vulkan --release --run-ignored all \
  --no-capture -E 'test(=ops::math_glsl_bench::tests::measure_math_glsl_against_the_builtins)'
```

`INFR_MATH_BENCH_ELEMENTS`, `INFR_MATH_BENCH_ITERS` and `INFR_MATH_BENCH_REPS`
override the size (defaults: `DEFAULT_ELEMENTS`, `DEFAULT_ITERS` and
`DEFAULT_REPS` in the test). Record the device, the driver, the command with
these knobs, and for each function both ns/call columns beside the ratio (a
ratio alone cannot be re-read once the driver moves). Run it under `gatr perf`
where it is a measurement.

## Slices, in order

| #   | Slice                                                                                                                                                                                                                              | Note                                                                |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| S1  | The `safe_tanh` clamp lands (stopgap for the NaN)                                                                                                                                                                                  | done                                                                |
| S2  | `math.glsl` core (`math_two_prod`, `math_two_sum`, `math_div`, `math_sqrt`), the CPU-comparison harness and the built-in lint                                                                                                      | done                                                                |
| S3  | `math_exp`, `math_expm1`, `math_tanh`; GELU and the softcap switch over, `safe_tanh` retires                                                                                                                                       |                                                                     |
| S4  | Quantizer determinism: half-away-from-zero rounding, `math_div` for the scales, an exact NVFP4 `exp2`                                                                                                                              | done; before plan 23 S2 (its int8 simulation assumes it)            |
| S5  | `math_sigmoid`, `math_silu`, `math_softplus` (DeltaNet on the `ln_1p` form), the MoE gates, the gated norms                                                                                                                        |                                                                     |
| S6  | Norms and scales: `math_rsqrt`; attention scales always pushed from the host                                                                                                                                                       |                                                                     |
| S7  | The cheap softmaxes: `softmax.comp`, MoE routing, sampling                                                                                                                                                                         |                                                                     |
| S8  | The attention softmax `exp`, behind a tuning parameter (built-in, deterministic, correctly rounded), after prefill and decode measured                                                                                             | a correctly rounded `exp` may cost 20–40% of deep-prefill attention |
| S9  | Float controls (`RoundingModeRTE` for f32, which `math_two_prod`, `math_two_sum` and RoPE's reduction assume), contraction (`precise` coverage, the explicit `fma` sites, `dot`, `mix`), subnormal and NaN policy, reduction order | each its own slice                                                  |
| S10 | Metal: `math.metal`, folded into B-METAL-ROPE-BUILTINS                                                                                                                                                                             |                                                                     |

## Not in this plan

- Choosing each op's data type: plan 22. The tolerance bounds: plan 23.
