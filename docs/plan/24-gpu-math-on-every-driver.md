# 24 — GPU math that behaves the same on every driver

**Status:** in progress: S1 (the `tanh` clamp) landed 2026-12-01 (owner,
2026-12-01: "we need to make them behave the same on all hardware"). Its first
slices feed plan 23, which assumes the GPU computes the same functions
everywhere; the order below says where.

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

One shared library, `crates/infr-vulkan/shaders/gpu_math.glsl`, whose functions
are ports of `infr_core::math`, f32 only (many GPUs lack f64):

- the exact core: `gm_two_prod` and `gm_two_sum` (moved out of
  `rope_angle.glsl`, which then includes them), a correctly rounded `gm_div` and
  `gm_sqrt` (a reciprocal estimate with a Dekker residual correction), and
  `gm_rsqrt` written as the CPU's `1 / sqrt`;
- `gm_exp`, `gm_expm1`, `gm_tanh`, `gm_log1p`, `gm_log`, and `gm_sigmoid`,
  `gm_silu`, `gm_gelu_tanh`, `gm_softplus` copying `infr_core::math`'s
  expressions operation for operation.

Each function is built from correctly rounded adds and multiplies under
`precise`, with no `fma` (Mesa folds even under `precise`), as `rope_angle.glsl`
is. Two accuracy levels are possible: deterministic (the same on every
conformant driver, within 1 to 2 ulp of the CPU, about 12 to 20 operations for
`exp`) and correctly rounded (the CPU's bits, double-float arithmetic plus a
slow path for hard cases, about 50 to 70 operations). The default is the level a
function's call sites can afford; hot paths are measured first.

Tests: `gpu_math_matches_cpu`, beside `rope_angle_matches_f64`, drives one probe
kernel per function over a dense sweep and the special values (±0, ±inf, NaN,
large arguments) and compares with `infr_core::math`; an exhaustive 2^32 sweep
as a further-ignored test. A lint bans the built-ins in shaders outside
`gpu_math.glsl`, with an allowlist that shrinks slice by slice.

## Slices, in order

| #   | Slice                                                                                                                                  | Note                                                                |
| --- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| S1  | The `safe_tanh` clamp lands (stopgap for the NaN)                                                                                      | done                                                                |
| S2  | `gpu_math.glsl` core (`gm_two_prod`, `gm_two_sum`, `gm_div`, `gm_sqrt`), the CPU-comparison harness and the built-in lint              |                                                                     |
| S3  | `gm_exp`, `gm_expm1`, `gm_tanh`; GELU and the softcap switch over, `safe_tanh` retires                                                 |                                                                     |
| S4  | Quantizer determinism: half-away-from-zero rounding, `gm_div` for the scales, an exact NVFP4 `exp2`                                    | before plan 23 S2 (its int8 simulation assumes it)                  |
| S5  | `gm_sigmoid`, `gm_silu`, `gm_softplus` (DeltaNet on the `ln_1p` form), the MoE gates, the gated norms                                  |                                                                     |
| S6  | Norms and scales: `gm_rsqrt`; attention scales always pushed from the host                                                             |                                                                     |
| S7  | The cheap softmaxes: `softmax.comp`, MoE routing, sampling                                                                             |                                                                     |
| S8  | The attention softmax `exp`, behind a tuning parameter (built-in, deterministic, correctly rounded), after prefill and decode measured | a correctly rounded `exp` may cost 20–40% of deep-prefill attention |
| S9  | Float controls, contraction (`precise` coverage, the explicit `fma` sites), subnormal and NaN policy, reduction order                  | each its own slice                                                  |
| S10 | Metal: `gpu_math.metal`, folded into B-METAL-ROPE-BUILTINS                                                                             |                                                                     |

## Not in this plan

- Choosing each op's data type: plan 22. The tolerance bounds: plan 23.
