# Remove the old accuracy workarounds once each kernel has its own bound

2026-12-09.

Before [tolerance-by-data-type](../plan/tolerance-by-data-type.md), kernels were
judged against a pure f32 reference, and several picked up workarounds to pull
their output toward it: work computed twice or in higher precision, compensated
(Kahan) sums, forced f32 or f64 accumulators, duplicated reductions,
pre-scaling, and routing that sends a shape, format or device to a slower kernel
because the fast one failed a tolerance row (for example `exl3.prefill_coopmat`,
off by default since `18d0cdb9`). The owner expects they cost performance, and
[tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s per-kernel bounds
(each kernel held to a CPU emulation of its own declared precision) are the
better judge of whether any is needed.

**Owner's direction (2026-12-09): removal is the default.** For each workaround:
remove it when its kernel passes its own
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) bound without it
(the per-kernel case in `kernel_precision`, or the S7 whole-model shadow gate
for what no case reaches), and show the speed with an A/B under `gatr perf` at
shallow and deep cells. Keep one only where the kernel fails its own bound
without it, and record why there. A kernel whose output really is narrower than
its row declares is reclassified in `precision_table/table.rs`, not given a
wider bound.

The "own bound" rule judges arithmetic workarounds (a compensated sum, a forced
accumulator, a duplicated reduction), not ones that change a declared data type
(an outlier quantizer for the plain one, f32 activations for int8 or f16). A
kernel's own bound is taken over the operands as its descriptor rounds them, so
it excludes exactly the error such a workaround removes, and S7 cannot judge it
either: [tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s design
item 4 has a downgrade arrive with its own emulation. Those need the
f32-anchored offset within a data-type budget (S6), or today's tolerance row on
the model that motivated them, and an A/B.

[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S10 carries this
work. Each workaround is judged as soon as the sub-slice covering its kernel
lands, rather than all after S9. The inventory (a read-only sweep of the
shaders, `families.rs`, `table.toml` and the history, 2026-12-09; the tolerance
TABLE was not read row by row):

| Workaround                                                                                                                 | What it does                                                                                                     | Added for                                                                              | Speed cost known                                                                                                                         | Judged by                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exl3.prefill_coopmat` off                                                                                                 | EXL3 prefill avoids the f16-operand coopmat GEMM                                                                 | `18d0cdb9`: XTX first-token outlier past Qwen3's row                                   | `docs/kernel-tuning.md`, the `exl3.prefill_coopmat` paragraph: the fma route costs 0.72x of coopmat at pp512, 0.88x at d16384 on the XTX | S5h: **not decidable by S5** (a data-type change: f16 activations for f32). Both legs pass their own bounds (coopmat at most 0.0196 of it on the XTX), but that bound cannot see the activations' f16 rounding. The measured offsets are in `docs/testing/gpu-tolerance/findings.md`, "MoE, EXL3 and recurrent per-kernel cases", `exl3.prefill_coopmat`. Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's row on Qwen3 EXL3 at position 0 on the XTX, and an A/B                                                |
| `quant_q8.experts_hi` on everywhere (`quant_q8.comp -DHI`)                                                                 | Routed experts carry each block's largest activation exactly, a second remainder term (double computing)         | `a3e93df4`: Qwen3-30B-A3B first-row KL                                                 | prefill cost owed a re-measure; made ERNIE-21B's iGPU rows worse                                                                         | S5h: **not decidable by S5** (a data-type change: the outlier quantizer for the plain one). Both builds pass their own bounds. The measured offsets are in `docs/testing/gpu-tolerance/findings.md`, "MoE, EXL3 and recurrent per-kernel cases", `quant_q8.experts_hi`. The measured offsets argue for keeping it. Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's row on Qwen3-30B-A3B's first rows, and an A/B                                                                                                |
| `mmv_mw.moe_float` on everywhere                                                                                           | On MoE graphs, one-row Linears use f32 GEMVs, not int8                                                           | `a3e93df4`, router accuracy                                                            | ERNIE-21B decode, most on iGPUs; no figure                                                                                               | S5h: **not decidable by S5** (a data-type change: int8 activations for f32). The measured offsets are in `docs/testing/gpu-tolerance/findings.md`, "MoE, EXL3 and recurrent per-kernel cases", `mmv_mw.moe_float`. The f32 GEMV has no case ([`per-kernel-gemv-gemm-cases`](per-kernel-gemv-gemm-cases.md)). Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's rows on the models `a3e93df4` made it for (router accuracy), and an A/B; the router itself was decided in S5i (exempt by declaration when f32/f32) |
| `gemm.mmq_lo` (Xe1 row), `quant_lo.glsl`, `-DACT_LO`                                                                       | Two int8 codes per activation (residual code) and the second codes' block sum; reads each weight twice per token | `d0c9ab18` (after `fe3555b5`): gemma-3 int8 rows on Xe1                                | `slo` about 2.6% of iGPU pp512; 138.87 to 135.22 t/s on the 7600 iGPU                                                                    | S5e: likely a declared "two-code int8" class rather than removal                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `rope_angle.glsl` double-float angle (`rope_two_prod`, Dekker split, Cody-Waite sincos), `precise float ang` in `mla.comp` | GPU rope angle equals the CPU's bit for bit                                                                      | `8e0a650a` (ANV pow/sin/cos slack at position 131070), `f9e1a0d3`                      | about 2% Intel iGPU prefill                                                                                                              | S5g: **keep** `rope_sincos`; the rope's `exact_div` a candidate pending S7 and an A/B (below)                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `exact_div.glsl`, `f16_ceil`/`f16_read_ceil` in the quantizers                                                             | Correctly rounded scale and reciprocal so int8 and KV codes equal the host's                                     | `f9e1a0d3`: native `/` failed gemma-3 int8 decode on the 7600 iGPU (AMD Windows)       | small, not recorded                                                                                                                      | S5g: the rope's use a candidate pending S7 and an A/B (below); the quantizers' use needs S5e's non-fixed-point case                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `precise` and explicit `fma()` in `native_gemv_kq_warp`, `native_gemv_kq_fma` and their mrow builds                        | Stop reassociation and contraction                                                                               | reason not confirmed                                                                   | not recorded                                                                                                                             | S5d                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Xe1 `gemv.kq_fma` row; leftover int8-off and per-format `mmv_mw.decode_int8@<format>` rows                                 | Route decode off int8                                                                                            | Xe1 from `fe3555b5`'s int8 failure; others mostly speed (the MX550 row is a speed win) | per row                                                                                                                                  | S5e: audit each row's `evidence`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

**The rope verdict ([tolerance-by-data-type](../plan/tolerance-by-data-type.md)
S5g, 2026-12-09): keep `rope_sincos`; the rope's `exact_div` is a candidate for
removal, pending S7 and an A/B.**

The measurement and why `rope_sincos` stays: recorded in
`docs/internals/math.md`, "The rope on the built-ins, measured".

- **The rope's `exact_div` is kept today for bit-equality of the angle with the
  CPU's, not because a spec bound fails without it.** A native `/` lands within
  its spec bound in every range (0.333 of 3 ulp: one ulp off the CPU's angle,
  every time), so under S10's rule it is a candidate. What removing it would
  take: the rope family's reference would take the angle within 3 ulp rather
  than as the CPU's bits, an allowance that reaches 0.75 absolute on the sine
  and cosine at `2^24` (the measured 0.249 is inside it), so the per-kernel
  bound alone says little there; whether the models stay within the tolerance
  rows is S7's whole-model run, and whether it is worth anything is an A/B of
  its speed, which was never recorded. Both are owed before it goes.
- The same arithmetic in `mla.comp` was not run
  ([`per-kernel-elementwise-cases`](per-kernel-elementwise-cases.md)).

Not accuracy workarounds, so nothing to judge: `safe_tanh.glsl` (a driver NaN
bug), the standard two-pass softmax, layernorm and quantizer reductions,
`mla.comp`'s scalar tier and Metal's fast-math off (S5g may still look at it).
No `double` appears in any Vulkan shader. Not yet swept: the tolerance TABLE row
by row, `attn_nc_fa`'s and the flash kernels' f32-versus-f16 choices, and why
the GEMVs' `precise` was added.

**Decided by the owner:** the router's f32 is not an accuracy hack, since
llama.cpp's quantizer never quantizes `ffn_gate_inp.weight` and every GGUF ships
an f32 router. The hack is `mmv_mw.moe_float`.
