# Scale loud activation rows in the cooperative-matrix GEMMs

**Status:** in progress (2026-12-30) — S1–S4 done (`5e58f6ae6`, `7dde14264`,
`55c07e8fb`), all live Vulkan GPU verified; T0 real-model loudness check and S5
timing/default flip remain.

The Vulkan prefill's cooperative-matrix GEMMs take their activations as f16, so
an element past 65504 reads inf and the outputs NaN. The accumulator is f32
everywhere, so the operands are the only place this happens.

## Where

| Path          | Kernels                                                                          | Cast in                                                         | Taken when                              |
| ------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------- | --------------------------------------- |
| Pre-cast      | `native_gemm_warp_*_ag` and its tiles (IQ4_NL, IQ4_XS, Q2_K to Q6_K, Q4_0, Q8_0) | `store_f16.comp`, recorded by `native_warp_gemm` into `lin_a16` | `out_f` a multiple of 128, `in_f` of 64 |
| Staged warp   | Q5_0, Q5_1, BF16, F16 split-K, any format with `in_f` a multiple of 32 only      | the GEMM's staging loop                                         | as named                                |
| 64x64         | `native_gemm_*`, the other formats and shapes                                    | the GEMM's staging loop                                         | `out_f` a multiple of 64, `in_f` of 32  |
| Float weights | `native_gemm_f16`, `native_gemm_warp_f16`                                        | the GEMM's staging loop                                         | `gemm.float_coopmat`                    |
| Opt-in        | `gemm_warp.direct_a`, `gemm.cm8`, `gemv.coopvec`                                 | in the kernel                                                   | off by default                          |

Affected by default: quantized prefill on RDNA3 and RDNA4 (on RDNA3 under AMD's
Windows driver only what the int8 cooperative-matrix tiles don't take, and F16
and BF16 there). The Raphael, the Xe1 and the MX550 use no such GEMM. MoE
experts are int8 and covered by the block-sum fix.

Not covered here: a K or V of 65520 or more entering an f16 KV cache, a limit of
that format on every device.

## The design

One power of two per activation row, chosen where the cast already happens and
undone on the f32 output:

- `amax <= 65504`, or not finite: `e = 0`, so a normal row's operands keep their
  bits. Otherwise `e = floor(log2(amax)) - 14`, from the exponent bits; cast
  `x * 2^-e`, multiply the output row by `2^e`.
- The maximum comes from the pre-cast pass: one workgroup a row, as in
  `quant_f8_row.comp`, `subgroupMax`, then the cast. The FP8 GEMM's `srow`
  epilogue is the precedent for the output.
- Undone in `splitk_reduce` for split-K, in the read-back epilogue of the `_res`
  builds, and in a new epilogue of the plain builds that runs only where a
  lane's row is scaled. Rows past `m` read a scale of 1.
- Elements under `2^(e-14)` round as f16 subnormals. The loud element's own f16
  rounding is `2^28` times larger, so it dominates.

llama.cpp fixed the same defect on Metal this way, with one scale per tensor
(`0a8b29a6`, #26223). Its Vulkan `mul_mm.comp` still casts.

**Declined:**

- **A clamp:** 1e5 becomes 65504, so the largest term is a third too small and
  the output looks plausible, which hides the fault.
- **Detect and fall back:** it needs the same maximum, plus indirect dispatches
  and two recorded routes; the f32 route ran at 0.33 to 0.63 of the coopmat
  speed on the RX 9060 XT ([kernel tuning](../kernel-tuning.md)).
- **f32 operands:** RADV and ANV offer none. bf16 operands lose accuracy on
  every input.

## Slices

| Slice | What                                                                                                                                                                                                                    | Closes with                                                                                                                                                                                             |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| T0    | How loud real models get: `infr_cpu::linear_tap` on the CPU, the largest input of each Linear, above all `ffn_down` and the attention output, over a few texts; Gemma 3, gpt-oss-20b, Qwen3, Mistral 3                  | a table in the topic doc; it sets this plan's priority                                                                                                                                                  |
| S1    | One `store_f16` / `store_f16_row` (and `row_scale_f16`) for Linears that read the same input, via `MmvMemo` (`MemoScratch::F16` / `MemoScratch::Srow`)                                                                  | **Done (`7dde14264`, `55c07e8fb`):** dispatches deduplicated across sibling Linears, live Vulkan GPU verified, quiet bits unchanged                                                                     |
| S2    | The emulation: row-level power-of-two f16 rounding (`f16_row_scale_exp` / `round_f16_row_into`) in `infr-core/src/emulate.rs`, `Act::F16RowScaled` in `precision/descriptor.rs`, CPU emulation + Vulkan floor/reference | **Done (`5e58f6ae6`):** `1e5` rows emulate finitely while quiet rows remain bit-identical to plain f16                                                                                                  |
| S3    | The pre-cast path behind `gemm.act_scale` (`off` \| `row`, default `off`): `store_f16_row` (wave8..wave64 safe), `splitk_reduce_srow`, and `native_gemm_warp` `*_srow` epilogues                                        | **Done (`7dde14264`):** live Vulkan GPU verified — loud `1e5` rows stay finite across plain, `BM=32`, split-K, and fused residual paths while quiet rows remain bit-identical to `gemm.act_scale = off` |
| S4    | The staged paths, by max-only `row_scale_f16` (`store_f16.comp -DMAX_ONLY`) and `-DACT_SCALE` (`_srow` twins) across `native_gemm`, `native_gemm_warp`, `native_gemm_f16`, and `native_gemm_warp_f16`                   | **Done (`55c07e8fb`):** live Vulkan GPU verified across `Q4_1`, `Q5_0`, `Q5_1`, `BF16`, `F16`, `Q4_K` 64×64, and `Q8_0` `k32`-only shapes with bit-identical quiet rows                                 |
| S5    | `row` as the default, `takes_coopmat_gemm` and the backlog item's Vulkan part removed                                                                                                                                   | timings below                                                                                                                                                                                           |

**Timing before S5:** RX 7900 XTX and RX 9060 XT, both drivers: `Q4_K_M` 8B and
a small model at `pp512`, `pp2048`, a 17 to 32 token prompt, and `pp512` at 16k
and 32k; an F16 model on the RX 7900 XTX under Windows. If a card loses speed,
skip the pass where the input is an RMSNorm's output, which its weights bound.

## Not known

- Whether any supported model reaches it in a dense Linear. llama.cpp's commit
  reports about 1e5 at a Mistral Small 4 expert, which the block-sum fix covers.
- What the maximum costs at short prompts, where a workgroup a row fills a GPU
  poorly.
- Whether the plain builds can read back their own output inside a subgroup on
  every driver; the `_res` builds use a workgroup barrier.
