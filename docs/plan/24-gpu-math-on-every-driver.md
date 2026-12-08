# 24 — GPU math on every driver

**Status:** decided 2026-12-08, pending the tolerance gate: the custom GPU math
library is removed and the shaders use the hardware GLSL built-ins (owner,
2026-12-08: "if we pass the tolerance gates with the native math version, then
we keep it"). The `xtx/native-math` branch is that version. If the gates fail,
the library comes back from history (the commit before the removal) and this
plan returns to the one below.

## What was built, and why it is gone

Plan 24 began 2026-12-01 as "make the GPU math behave the same on every driver"
(owner: "we need to make them behave the same on all hardware"). The GLSL
built-ins' precision is loose in Vulkan, and drivers use the slack: the AMD
Windows driver's `tanh` on the Raphael iGPU returns NaN for a large argument,
which a gemma-3-1b GELU gate reached on real text (B-DEEP-IGPU-FLOAT). Slices S1
(the `tanh` clamp), S2 (`math.glsl`'s exact core: `math_two_prod`,
`math_two_sum`, correctly rounded `math_div`, `math_sqrt`, `math_rsqrt`, its CPU
comparison harness and a lint banning the loose built-ins) and S4 (quantizer
determinism: `math_round_even`, `math_div` for the scales, an exact NVFP4
`math_exp2`) landed. S3 and S5 to S10 (the transcendentals, norms, softmaxes,
float controls, Metal) were never started.

Removed on the owner's decision, with everything that only existed for it:

- `crates/infr-vulkan/shaders/math.glsl` and every call site: `math_div` became
  `/` (except RoPE's divisor, below), `math_round_even` `roundEven`,
  `math_rsqrt` `inversesqrt`; `math_exp2` became `ldexp` (exact for an integer
  exponent, which is all the NVFP4 scale decode feeds it); `math_two_prod` moved
  into `rope_angle.glsl` as `rope_two_prod`, the Dekker two-product its angle
  reduction needs (an `fma` error term is not usable, see below), and `math_div`
  into the shared include `exact_div.glsl` as `exact_div`, the correctly rounded
  divide that RoPE's angle by the frequency factor and `quant_q8.comp`'s scale
  and reciprocals take.
- The probe kernel `math_test.comp`, the GPU tests `math_glsl_matches_cpu`,
  `math_glsl_matches_cpu_on_every_input` and
  `math_corrections_stay_below_their_bound` (`ops/math_glsl_tests.rs`), the cost
  benchmark `math_bench.comp` with `measure_math_glsl_against_the_builtins`
  (`ops/math_glsl_bench.rs`), and its `INFR_MATH_BENCH_ELEMENTS`,
  `INFR_MATH_BENCH_ITERS` and `INFR_MATH_BENCH_REPS` knobs.
- The built-in lint `no_shader_calls_a_loose_builtin_outside_math_glsl` and its
  allowlist. `tests/shader_builtin_lint.rs` keeps two rules that still guard
  something: no shader calls `tanh` outside `safe_tanh.glsl`, and no shader
  calls `dotPacked4x8AccSatEXT`.

## What still binds

- **`safe_tanh.glsl` stays** (`tanh` of an argument clamped to a limit, so a
  driver's NaN for a large argument never shows). Every GELU gate and the logit
  softcap take it; the lint above keeps raw `tanh` out. The GPU test
  `safe_tanh_saturates_like_tanh` holds that the clamp changes no result on a
  driver whose `tanh` is correct.
- **RoPE's sine and cosine stay custom** (`rope_angle.glsl`): the `sin` and
  `cos` built-ins are allowed an absolute 2^-11, which is too loose for a
  position in the tens of thousands. `rope_angle_matches_f64` holds the sine and
  cosine to f64, and `exact_div` bit for bit to the CPU's quotient (the driver's
  `/` is held to Vulkan's 2.5 ulp for comparison; RADV's was measured 1.77 ulp
  away). **RoPE keeps the Dekker product and an exact divide**, the one place
  held to f64, on evidence: with the native `/` for `ang / ff[p]` in
  `qk_norm_rope.comp`, Bonsai-1.7B Q1_0 `gpu-float-static` prompt 2 prefill
  missed the gate at position 101 (KL 8.1247e-6 against a bound of 7.1e-6;
  main's exact divide gave 3.5577e-6, and `exact_div` gives 3.5577e-6 again, RX
  7900 XTX, RADV). Restoring only that shader's divide was enough; the
  reduction, `attn_flash_cm2`, the quantizers and the NVFP4 decode made no
  difference. The mechanism: YaRN divides each pair's angle `pos * freq` by
  `ff[p]`; RADV's `/` rounds some quotients one ulp differently, which at an
  angle near 100 rad rotates that pair by about 8e-6 rad, a shift the gate sees
  in the logits.
- **Quantizer scales and reciprocals are exact too** (`exact_div.glsl`). On the
  Windows box (Ryzen 5 7600 iGPU, AMD Windows driver 2.0.353),
  `gpu_seam_tolerance_gemma3`'s int8 decode failed with the native divide: mean
  KL 2.788e-2 against a 2.7e-2 bound, where main's exact divide gives 1.07e-2.
  Bisected there to `quant_q8.comp` alone (replacing `math_div` with `/` in just
  that shader reproduced the failure to the last digit; RoPE was not involved).
  A further split showed the scale divide `amax / 127.0` alone passes and the
  reciprocals alone pass with half the KL, while the two together fail; on
  generic data the native divides gave the host's codes exactly, so the effect
  is data-dependent code flips at rounding ties on a fragile row. The decision:
  every divide that sets a scale or its reciprocal in the int8 and KV quantizers
  is `exact_div` (`quant_q8`, `quant_q8_row`, `store_q8`, `quant_kv` in every
  format including `iq4_nl`'s fit `sumqx / sumq2`, `quant_f8_row`,
  `quant_turbo`, and `native_mmv_mrow`'s fused quantizer), because the GPU codes
  must equal the host emulation bit for bit on every driver, which plan 23's
  emulated gate relies on (S4). `roundEven` stays native: it is exact by
  definition.
- **What stays exact, and why.** Two groups of operations are held to the CPU
  rather than to the driver: RoPE's angle (the Dekker product of its reduction
  and the divide by the frequency factor, held to f64 and to the CPU's
  quotient), and the quantizers' scale and reciprocal divides (held to the
  host's codes and scales, bit for bit). Everything else in the shaders takes
  the driver's built-in. What is left on the GPU in a quantizer is the
  multiplies and adds, which Vulkan allows one ULP off and every device tested
  rounds as the host does; the parity tests hold equality, so a device that does
  not fails with the differing block printed.
- **The angle reduction does not use `fma`.** Vulkan lets `fma` round like a
  multiply then an add (its precision table inherits that from `OpFMul` followed
  by `OpFAdd`), and Mesa RADV 26.3.1 runs GLSL `fma()` unfused when its product
  has another use. Measured on the RX 7900 XTX: `fma(-k, c, x)` came out as the
  rounded product subtracted, checked against binary32 arithmetic, so the
  product's rounding error was lost and the sine and cosine missed their bound
  by about `k * 5e-8`. The mechanism, from Mesa's source: `spirv_to_nir` maps
  `GLSLstd450Fma` to `ffma_weak`, `nir_opt_algebraic` splits it into a multiply
  and an add, and the rule `~fadd(fneg(a), a) -> 0` then folds the error term
  `fma(k, c, -(k * c))` to zero. Remedies, each verified: `OpFmaKHR`
  (`VK_KHR_shader_fma`), `NoContraction` on the result, and the
  `radv_force_exact_glsl_fma` drirc option. None is portable to every driver and
  toolchain we ship to, so `rope_two_prod` (Veltkamp split and Dekker product
  under `precise`) was chosen: it needs only add, subtract and multiply. An
  upstream Mesa request was drafted and not filed (owner, 2026-12-08).
- **RADV fuses a single-use multiply-add, and keeps it split when the product
  has another use.** The same Mesa rule that unfuses `fma()` also fuses a plain
  `x * id + 8.5` whose product has no other use into one fused multiply-add,
  unless the result is `precise` (`NoContraction`). Measured on the RX 7900 XTX
  with `quant_kv`'s `q4_0`: taking `precise` off one `t0 = x[j] * id + 8.5` made
  `the_gpu_kv_stores_match_the_host_quantizers` fail (Q4_0, f32 and f16 sources,
  block 19: two codes one off the host's), and writing the same expression as an
  explicit `precise fma()` failed it the same way. An explicit `fma(id, xj, -K)`
  in `iq4_nl`'s `best_index`, whose product `xs` is used elsewhere, stayed split
  and gave the host's bits. So the quantizers' `precise` temporaries are
  load-bearing on RADV, not only on drivers that contract more.
- **Not covered, as before:** `dot`, `mix`, the f16 conversions, float controls
  and contraction (B-GPU-MATH-LEFT), and Metal (B-METAL-ROPE-BUILTINS).

## Decision gate

Run the tolerance gates (`docs/testing/gpu-tolerance.md`) on the native version
on each device. Pass: keep it, delete the "pending" wording in the changelog and
close this plan. Fail: say which rows moved and by how much, and decide between
a per-op library function (`math_div` for the scales is the likeliest) and
reverting.
