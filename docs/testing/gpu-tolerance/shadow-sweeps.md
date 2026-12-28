# GPU tolerance: shadow sweeps by device

Device shadow sweeps and bring-up gate runs by machine and driver. See
[`../gpu-tolerance.md`](../gpu-tolerance.md) for the gate overview, and
[`precision-and-op-tap.md`](precision-and-op-tap.md) for the precision report
and shadow bounds.

## Shadow sweeps by device

Recorded 2026-12-11 to 2026-12-13 as each machine ran
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S7's shadow
whole-model gate on its own devices: first the RX 7900 XTX and the Raphael iGPU
under RADV (the ranked list below), then each machine in turn.

Measured with `INFR_TOL_REFCACHE=on` under Mesa RADV `26.3.1-arch1.3` on
`Vulkan0` (AMD Radeon RX 7900 XTX, RADV NAVI31) and `Vulkan1` (AMD Ryzen 9
9950X3D iGPU, RADV RAPHAEL_MENDOCINO) across all 8 cached/synthetic gate models
(`bonsai-1.7b-q1_0`, `exl3-qwen3-0.6b-3.0bpw`, `gemma3-1b`, `qwen3-0.6b`,
`qwen3-1.7b`, `synthetic-f16`, `synthetic-f32`, `synthetic-moe`), using S7's
`SHADOW_KL_MULTIPLE = 2.5` and `SHADOW_FLOORS`
(`crates/infr-llama/src/tolerance/shadow/bounds.rs`). Every clean unmixed float
run (`F32` and `F16-operand`) passed on both GPUs (including `qwen3-0.6b`
`gpu-float-ub32` prompt 2 on `Vulkan0`, which still misses today's `TABLE` row
under [`qwen3-ub32-prefill-rdna3`](../../backlog/qwen3-ub32-prefill-rdna3.md) at
`8.7249e-5 > 8.5e-5` but passes S7 cleanly at `kl_max = 3.545e-5` vs
`bound = 1.026e-4`). Unmixed `qwen3-1.7b` `Int8` (`gpu`, `gpu-ub32`) and `KV8`
(`gpu-kv-q8-float`) and `bonsai-1.7b-q1_0` `F32` all passed on `Vulkan1`.

Every observed shadow failure and `NotEmulated` gap, ranked by severity (feeds
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S8's
known-defects list and follow-up kernel/emulation fixes):

1. **P1 (numeric top-1 disagreement) — `gemma3-1b` full-`Int8` prefill on
   `Vulkan1` (Raphael iGPU, `gpu` and `gpu-ub32`, prompt 2, 180 tokens):**
   - Measured: `prefill [Int8]` `top1 = 68/69` over `1.50`-nat near-tie margin
     with **1 disagreement at position 156 (`widest miss = 1.682 nats`)**,
     identical on `gpu` and `gpu-ub32`. KL itself is comfortably within bound
     (`kl_max = 7.6234e-1` vs `offset = 7.5282e-1` / `bound = 1.8821e0`,
     `0.41x`; `kl_mean = 6.8779e-2` vs `offset = 7.4261e-2` /
     `bound = 1.8565e-1`, `0.37x`).
   - Root cause: `gemma-3-1b`'s large activation outliers make plain 32-block
     int8 activation quantization (`native_gemm_mmq_*` / `dp4a`, which runs on
     no-coopmat devices like Raphael) extremely sensitive to summation-order
     code flips across layers. (`Vulkan0` did not hit this because its coopmat
     prefill runs `F16-operand` on prompts 1–2.) Needs either outlier-aware int8
     prefill (`experts_hi`-style) / float prefill policy
     ([precision-by-model](../../plan/precision-by-model.md)) or a tracked S8
     known-defect entry until fixed.

2. **P2 (numeric `kl_max` miss) — `qwen3-0.6b` `gpu-kv-q8-float` prompt 0 decode
   (`KV8`) on `Vulkan0` (RX 7900 XTX):**
   - Measured: `decode [KV8]` `kl_max = 6.0174e-3` at position 33 vs shadow
     bound `5.6855e-3` (`offset = 2.2742e-3`, `2.65×` offset, `+5.8%`;
     `kl_mean = 5.3192e-4` vs `bound = 1.0000e-3`, `top1 = 27/27`, unmixed).
     Prompts 1 and 2 on `Vulkan0`, all 3 prompts of `qwen3-1.7b`
     `gpu-kv-q8-float` on `Vulkan0`, and all 3 prompts of both models on
     `Vulkan1` pass (`Vulkan1` `qwen3-0.6b` p0 decode `kl_max = 1.7958e-3` vs
     `offset = 2.0649e-3` / `bound = 5.1622e-3`, `0.35x`).
   - Root cause: on `Vulkan0`, prefill computes in `F16-operand` (RDNA3 WMMA
     coopmat, whose accumulate rounding
     ([`coopmat-negative-zero-product`](../../backlog/coopmat-negative-zero-product.md),
     [The RDNA3 cooperative-matrix accumulate](findings.md#the-rdna3-cooperative-matrix-accumulate))
     is modelled per kernel, not whole-model) before quantizing K/V into `q8_0`;
     1-ulp prefill perturbations flip `q8_0` KV codes that amplify at decode
     position 33. Tracked for S8 / RDNA3 WMMA whole-model emulation evaluation.
     The entry was removed on 2026-12-27, when the cell stopped failing
     ([Entries that did not fire](#entries-that-did-not-fire-on-dbc3dd9a1-2026-12-27)).

3. **P2 (emulation coverage gap, `NotEmulated`) — `exl3-qwen3-0.6b-3.0bpw` on
   BOTH `Vulkan0` and `Vulkan1` (`gpu`, `gpu-ub32`, `gpu-float-static`, all 3
   prompts):**
   - Refusal:
     `the table refuses the run: cpu backend: the emulated GPU run filed no Linear at Prefill op 2 of graph 0b78df01b4bd5d0e: the CPU built another graph than the GPU ran`
     (plus on `Vulkan0` `gpu-ub32` p1, `1 conflicted op` before graph
     execution).
   - Root cause: Vulkan exposes `Capabilities::exl3 = Exl3Weights::Native`
     (emitting `Op::Hadamard` + packed EXL3 trellis ops), whereas
     `CpuBackend::reference_emulating` exposes `Exl3Weights::DenseF32` (dense
     dequantized `Op::Linear`, no `Op::Hadamard`), so their graph op indices
     diverge. Emulating EXL3 runs needs graph-shape parity (or an EXL3 emulation
     mode) before S9 switches EXL3 off `TABLE`.

4. **P3 (mixed prefill, new finding) — `bonsai-1.7b-q1_0` (`gpu`, `gpu-ub32`,
   `gpu-float-static`, all 3 prompts) on `Vulkan0` (RX 7900 XTX):**
   - Measured:
     `prefill [F16-operand]: mixed Linear data types (F32 F16-operand; kernels: native_q1_0=F32, native_gemm_q1_0=F16-operand)`
     (and `native_q1_0_res=F32` on `gpu-ub32` p1). Numeric KL is tiny
     (`kl_max <= 3.791e-6` vs `bound = 1.000e-4`, `0.04x`). On `Vulkan1` (no
     coopmat), all 3 configs are unmixed `F32` and PASS cleanly (`<= 1.280e-6`,
     `0.03x`).
   - Root cause: on coopmat devices, some `Q1_0` prefill projections dispatch
     `native_gemm_q1_0` (`F16-operand`) while others fall back to `native_q1_0`
     (`F32`). Feeds
     [`mixed-precision-phases`](../../backlog/mixed-precision-phases.md) and S8.

5. **P3 (known mixed shipped Int8 phases,
   [`mixed-precision-phases`](../../backlog/mixed-precision-phases.md)) —
   `gemma3-1b`, `qwen3-0.6b`, and `qwen3-1.7b` (`gpu` and `gpu-ub32`):**
   - `gemma3-1b` (`Vulkan0` & `Vulkan1`): `decode [Int8]` mixes `F32`
     (`native_q4k_rm2_reg`, `native_q5_0`, `native_q8_0`) + `Int8/b32`
     (`native_mmv_mrow_*`) on all 3 prompts; `Vulkan0` also mixes `prefill` p0
     (`F16-operand` `native_gemm_warp_*` + `Int8/b32`
     `native_mmv_mrow_q5_0_m16`). Numeric KL passes (`<= 0.59x` on `Vulkan0`,
     `<= 0.56x` on `Vulkan1`; note P1 above for `Vulkan1` p2 prefill top-1).
   - `qwen3-0.6b` (`Vulkan0` & `Vulkan1`): `decode [Int8]` mixes `F32`
     (`native_q4k_rm2_reg`, `native_q6k` on small projections under 2 Mi
     elements) + `Int8/b32` (`native_mmv_mrow_*`) on all emulated prompts.
     Numeric KL passes (`<= 0.66x` on `Vulkan0`, `<= 0.55x` on `Vulkan1`).
   - `qwen3-1.7b` (`Vulkan0` only): `prefill [Int8]` p0 mixes `F16-operand`
     (`native_gemm_warp_*`) + `Int8/b32` (`native_mmv_mrow_*_m16`); `decode` is
     unmixed `Int8` and passes (`0.52x`). On `Vulkan1`, all 3 prompts of both
     `gpu` and `gpu-ub32` are completely unmixed `Int8` and PASS!

6. **P4 (known `ub32` tail-chunk conflicts, `NotEmulated`,
   [`emulation-attention-gaps`](../../backlog/emulation-attention-gaps.md) /
   [`mixed-precision-phases`](../../backlog/mixed-precision-phases.md)):**
   - Prompt 1 (34 tokens: 33 prefilled as a 32-row chunk + 1-row tail chunk, the
     last token going to decode) hits conflicted ops sharing `(graph, op_index)`
     on `Vulkan0` (`qwen3-0.6b` `gpu-ub32` & `gpu-float-ub32` 169 ops;
     `qwen3-1.7b` `gpu-ub32` & `gpu-float-ub32` 169 ops; `synthetic-f16`
     `gpu-ub32` 13 ops; `exl3-qwen3-0.6b-3.0bpw` `gpu-ub32` 1 op) and on
     `Vulkan1` (`qwen3-0.6b` `gpu-ub32` 56 ops). Every `gpu-float-ub32` run on
     `Vulkan1` is conflict-free and passes.

### office-infr: Intel Xe1 ANV and NVIDIA MX550 (2026-12-11)

Run:
`INFR_DEV=VulkanN INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`
on the office laptop (i7-1355U), release at `5ba5a243`. Xe1 (`Vulkan0`, Mesa ANV
26.3.1): 26/26 tests passed, **74 PASS / 8 FAIL / 71 NOT_EMULATED**, 4392 s.
MX550 (`Vulkan1`, 620.85.02): 25/26 passed, **76 PASS / 6 FAIL / 71
NOT_EMULATED**, 3219 s; the one test failure is `gpu_seam_tolerance_bonsai2`
with the figures [The table](../gpu-tolerance.md#the-table) records for that
model's MX550 diagnosis (`gpu-ub32` prompt 2 decode KL 9.2740e-3 over 5.9e-3,
mean 3.6126e-4 over 3.4e-4), not a new finding.

New on these devices:

- **`gemma3-1b` `Int8` decode mixes F32 and Int8 on both, with a signature
  unlike RADV's** (P3 above): `native_gemv_kq_warp_q4k/q6k` (F32) +
  `native_mmv_mrow_q5_0_o4_m4`/`q8_0_o4_m4` (Int8), on `gpu` and `gpu-ub32`, all
  3 prompts, both devices. The MX550's numeric misses: p0 decode kl_max
  1.5125e-2 over 1.0e-2 (both configs); p1 has the mixed failure only; p2 first
  kl_max 8.7616e-1 over 7.1135e-1, mean 6.2322e-1 over 4.8146e-1, plus one top-1
  disagreement each in first (pos 0, 1.586 nats) and prefill (pos 156, 1.682
  nats). On the Xe1 the same mixing fails all 3 prompts, with the numeric miss
  only on p1 (decode kl_max 6.3592e-2 over 1.7367e-2, mean 9.6546e-3 over
  3.7666e-3). The first write of this section misattributed the p1 decode pair
  to the MX550: its own capture has p1 mixed-only, and the S8 entries follow the
  capture. Those entries landed (`gemma3-1b-gpu-int8-decode-mixed-xe1` with its
  `kl-max`/`kl-mean` twins, the `gpu-ub32` set, and the twelve `mx550` entries
  after them; the two Int8 first `kl_max` `mx550` ones were pruned later, under
  [`kv8-order-floor`](../../backlog/kv8-order-floor.md), and the two Xe1 decode
  `kl_max` ones were removed on 2026-12-26), scoped to a non-coopmat integrated
  Xe1 under ANV and to the MX550's device id.
- **`NotEmulated` (71 on each):** the same device-independent family as above —
  qwen35's `GraphShape`/`gated_rmsnorm` mismatch (43), EXL3's dense-vs-native
  graph indices (23), and `ub32` conflicted tails (5) — none matched by an S8
  entry on these devices. S9 cannot switch qwen35/EXL3 off `TABLE` here until
  the graph-shape parity lands
  ([`mx550-bonsai2-decode-bound`](../../backlog/mx550-bonsai2-decode-bound.md)
  for qwen35; item 3 above for EXL3). **Fixed (2026-12-19):**
  `GraphShape::gated_rmsnorm` now makes the emulated reference build the GPU's
  fused `Op::GatedRmsNorm` graph, and the qwen35 and Bonsai-2 `-graph-mismatch-`
  entries were removed (confirmation on a GPU pending).
- **`qwen35` `Int8` decode mixes F32 and Int8 on both (2026-12-20):**
  `gpu_seam_tolerance_qwen35` on `main` at `c6d83d49`, `INFR_TOL_REFCACHE=on`,
  Xe1 (`Vulkan0`, Mesa ANV 26.3.1) and MX550 (`Vulkan1`, NVIDIA 620.85.02). The
  table passes on both. The shadow reports decode as mixed: F32
  `native_gemv_kq_warp_q4k`/`q4k_res`/`q6k`/`q6k_res` beside Int8/b32
  `native_mmv_mrow_q5k_o4_m4`/`q8_0_o4_m4` and the residual `q5k_o4_m4_res`
  (Xe1) or `q5k_m4_res` (MX550), on `gpu` prompts 0 to 2 and `gpu-ub32` prompts
  0 and 2 (`gpu-ub32` prompt 1 is `NOT_EMULATED`). There is no KL, mean or top-1
  shadow miss on these cells. Held by the four
  `qwen35-0.8b-*-int8-decode-mixed-*` entries
  ([`qwen35-mixed-decode`](../../backlog/qwen35-mixed-decode.md)). A later run
  (2026-12-20, both devices, `INFR_TOL_REFCACHE=on`) on a tree of `1f858fd2`
  (per-forward emulation) plus the office entries and untiled-int8 commits
  (local commits with no sha), these entries among them, emulates `gpu-ub32`
  prompt 1, which then mixes in decode on both devices as well, and in prefill
  for `qwen3-0.6b`, `qwen3-1.7b`, `qwen35-0.8b` and `ernie-0.3b-q4`. The runner
  sends the last prompt token to decode, so the prompt prefills as a 32-row
  chunk and a tail chunk, one row for the Qwen models (34 tokens) and three for
  ERNIE (36). The tail's Q4_K/Q6_K Linears (Qwen) run F32
  `native_gemv_kq_warp_*` and one Q6_K Linear on ERNIE runs F32
  `native_mrow_q6k`, beside the int8 kernels; held by the
  `*-gpu-ub32-int8-prefill-mixed-*` entries (the ERNIE ones under
  [`mrow-tail-mixed-phase`](../../backlog/mrow-tail-mixed-phase.md)).

At capture time no `STALE:` or matched `known,` lines were logged on either
device: the RADV entries' scopes do not cover them. With the S8 entries above,
both devices log
`known, [`shadow-gate-findings`](../../backlog/shadow-gate-findings.md) for every `gemma3-1b`cell above and no`STALE:`.

#### int8 against f32 `kq_warp`, per prompt (2026-12-21)

`gemv.kq_warp_act=int8` (since renamed `exp_int8`) against `f32` (the default),
each scored against the f32 CPU reference on the office-infr machine, on a
pre-rename build whose kernel sources equal those of the commit that added the
`exp_native_gemv_kq_warp_*` kernels, apart from the `exp_` rename and
comment-only edits, `INFR_TOL_REFCACHE=on`. Each card ran
`gpu_seam_tolerance_ernie`, `_gemma3`, `_qwen3` and `_qwen35` once per arm.
Prefill was unchanged except the `gpu-ub32` prompt 1 tail chunk, so the prefill
rows that read 1.00× on all three metrics are left out. Each cell is int8 → f32,
with the int8-over-f32 factor in parentheses. `Vulkan0` is the Xe1 (Mesa ANV),
`Vulkan1` the MX550 (NVIDIA proprietary). The gemma3-1b rows are `gpu` decode,
without a factor.

**Xe1 (`Vulkan0`)**

| Model         | Config   | Prompt | Phase   | KL worst, int8 → f32             | KL mean, int8 → f32              | top-k cos worst, int8 → f32 |
| ------------- | -------- | ------ | ------- | -------------------------------- | -------------------------------- | --------------------------- |
| ernie-0.3b-q4 | gpu      | p0     | decode  | 1.168e-02 → 2.585e-03 (4.52×)    | 1.581e-03 → 4.789e-04 (3.30×)    | 0.995232 → 0.999300         |
| ernie-0.3b-q4 | gpu      | p1     | decode  | 4.131e-03 → 1.533e-05 (269.47×)  | 1.324e-03 → 2.108e-06 (628.18×)  | 0.995633 → 0.999984         |
| ernie-0.3b-q4 | gpu      | p2     | decode  | 7.750e-03 → 4.235e-05 (183.01×)  | 1.793e-03 → 2.660e-06 (673.96×)  | 0.994666 → 0.999991         |
| ernie-0.3b-q4 | gpu-ub32 | p0     | decode  | 1.168e-02 → 2.585e-03 (4.52×)    | 1.581e-03 → 4.789e-04 (3.30×)    | 0.995232 → 0.999300         |
| ernie-0.3b-q4 | gpu-ub32 | p1     | decode  | 7.967e-03 → 2.704e-05 (294.65×)  | 1.637e-03 → 5.529e-06 (296.13×)  | 0.991459 → 0.999988         |
| ernie-0.3b-q4 | gpu-ub32 | p2     | decode  | 5.293e-03 → 1.536e-05 (344.63×)  | 1.215e-03 → 1.575e-06 (771.18×)  | 0.998625 → 0.999996         |
| qwen3-0.6b    | gpu      | p0     | decode  | 6.264e-03 → 5.174e-04 (12.11×)   | 6.855e-04 → 1.819e-04 (3.77×)    | 0.996009 → 0.999701         |
| qwen3-0.6b    | gpu      | p1     | decode  | 2.466e-03 → 4.100e-06 (601.41×)  | 1.020e-03 → 7.829e-07 (1302.91×) | 0.998102 → 0.999997         |
| qwen3-0.6b    | gpu      | p2     | decode  | 6.475e-03 → 6.693e-06 (967.41×)  | 1.049e-03 → 1.299e-06 (807.58×)  | 0.995641 → 0.999994         |
| qwen3-0.6b    | gpu-ub32 | p0     | decode  | 6.264e-03 → 5.174e-04 (12.11×)   | 6.855e-04 → 1.819e-04 (3.77×)    | 0.996009 → 0.999701         |
| qwen3-0.6b    | gpu-ub32 | p1     | decode  | 3.151e-03 → 5.076e-06 (620.82×)  | 9.858e-04 → 5.703e-07 (1728.64×) | 0.997470 → 0.999996         |
| qwen3-0.6b    | gpu-ub32 | p1     | prefill | 8.663e-06 → 3.468e-06 (2.50×)    | 8.060e-07 → 5.269e-07 (1.53×)    | 0.999998 → 0.999998         |
| qwen3-0.6b    | gpu-ub32 | p2     | decode  | 1.223e-02 → 4.312e-06 (2836.28×) | 1.096e-03 → 1.025e-06 (1069.26×) | 0.991097 → 0.999999         |
| qwen35-0.8b   | gpu      | p0     | decode  | 1.136e-03 → 2.664e-04 (4.26×)    | 2.343e-04 → 5.961e-05 (3.93×)    | 0.998574 → 0.999742         |
| qwen35-0.8b   | gpu      | p1     | decode  | 9.536e-03 → 1.345e-03 (7.09×)    | 1.002e-03 → 2.574e-04 (3.89×)    | 0.998724 → 0.999115         |
| qwen35-0.8b   | gpu      | p2     | decode  | 1.556e-03 → 8.279e-04 (1.88×)    | 3.481e-04 → 1.132e-04 (3.08×)    | 0.998727 → 0.999307         |
| qwen35-0.8b   | gpu-ub32 | p0     | decode  | 1.136e-03 → 2.664e-04 (4.26×)    | 2.343e-04 → 5.961e-05 (3.93×)    | 0.998574 → 0.999742         |
| qwen35-0.8b   | gpu-ub32 | p1     | decode  | 4.213e-03 → 1.260e-03 (3.34×)    | 1.070e-03 → 2.134e-04 (5.02×)    | 0.996988 → 0.999680         |
| qwen35-0.8b   | gpu-ub32 | p1     | prefill | 1.130e-04 → 7.678e-05 (1.47×)    | 4.642e-06 → 3.473e-06 (1.34×)    | 0.999998 → 0.999998         |
| qwen35-0.8b   | gpu-ub32 | p2     | decode  | 3.291e-03 → 5.599e-04 (5.88×)    | 4.200e-04 → 1.088e-04 (3.86×)    | 0.996424 → 0.999661         |
| gemma3-1b     | gpu      | p0     | decode  | 6.724e-3 → 7.921e-3              | 3.683e-3 → 3.251e-3              | 0.997347 → 0.996393         |
| gemma3-1b     | gpu      | p1     | decode  | 3.614e-1 → 5.336e-2              | 4.157e-2 → 7.765e-3              | 0.654784 → 0.934205         |
| gemma3-1b     | gpu      | p2     | decode  | 1.492e-3 → 2.243e-3              | 1.951e-4 → 1.959e-4              | 0.999722 → 0.999390         |

**MX550 (`Vulkan1`)**

| Model         | Config   | Prompt | Phase  | KL worst, int8 → f32           | KL mean, int8 → f32           | top-k cos worst, int8 → f32 |
| ------------- | -------- | ------ | ------ | ------------------------------ | ----------------------------- | --------------------------- |
| ernie-0.3b-q4 | gpu      | p0     | decode | 1.076e-02 → 3.670e-03 (2.93×)  | 2.107e-03 → 6.138e-04 (3.43×) | 0.996652 → 0.998896         |
| ernie-0.3b-q4 | gpu      | p1     | decode | 8.646e-03 → 3.231e-03 (2.68×)  | 2.357e-03 → 9.368e-04 (2.52×) | 0.992609 → 0.997884         |
| ernie-0.3b-q4 | gpu      | p2     | decode | 5.451e-03 → 1.581e-03 (3.45×)  | 1.609e-03 → 3.677e-04 (4.38×) | 0.995004 → 0.999422         |
| ernie-0.3b-q4 | gpu-ub32 | p0     | decode | 1.076e-02 → 3.670e-03 (2.93×)  | 2.107e-03 → 6.138e-04 (3.43×) | 0.996652 → 0.998896         |
| ernie-0.3b-q4 | gpu-ub32 | p1     | decode | 3.517e-02 → 3.124e-03 (11.26×) | 3.161e-03 → 9.304e-04 (3.40×) | 0.967197 → 0.997979         |
| ernie-0.3b-q4 | gpu-ub32 | p2     | decode | 6.543e-03 → 2.238e-03 (2.92×)  | 1.677e-03 → 3.847e-04 (4.36×) | 0.995460 → 0.999303         |
| qwen3-0.6b    | gpu      | p0     | decode | 2.017e-03 → 7.489e-04 (2.69×)  | 4.830e-04 → 1.658e-04 (2.91×) | 0.998464 → 0.999490         |
| qwen3-0.6b    | gpu      | p1     | decode | 1.375e-02 → 1.112e-03 (12.36×) | 1.692e-03 → 2.872e-04 (5.89×) | 0.993650 → 0.999402         |
| qwen3-0.6b    | gpu      | p2     | decode | 7.508e-03 → 1.939e-03 (3.87×)  | 1.247e-03 → 5.039e-04 (2.47×) | 0.993166 → 0.998814         |
| qwen3-0.6b    | gpu-ub32 | p0     | decode | 2.017e-03 → 7.489e-04 (2.69×)  | 4.830e-04 → 1.658e-04 (2.91×) | 0.998464 → 0.999490         |
| qwen3-0.6b    | gpu-ub32 | p1     | decode | 2.321e-03 → 1.126e-03 (2.06×)  | 1.120e-03 → 2.905e-04 (3.86×) | 0.998325 → 0.999380         |
| qwen3-0.6b    | gpu-ub32 | p2     | decode | 1.363e-02 → 1.991e-03 (6.84×)  | 1.521e-03 → 5.444e-04 (2.79×) | 0.989989 → 0.997608         |
| qwen35-0.8b   | gpu      | p0     | decode | 1.576e-03 → 2.701e-04 (5.83×)  | 1.933e-04 → 4.836e-05 (4.00×) | 0.998198 → 0.999701         |
| qwen35-0.8b   | gpu      | p1     | decode | 4.738e-03 → 1.941e-03 (2.44×)  | 1.304e-03 → 4.439e-04 (2.94×) | 0.995875 → 0.998692         |
| qwen35-0.8b   | gpu      | p2     | decode | 1.477e-03 → 9.784e-04 (1.51×)  | 3.852e-04 → 2.234e-04 (1.72×) | 0.998828 → 0.999063         |
| qwen35-0.8b   | gpu-ub32 | p0     | decode | 1.576e-03 → 2.701e-04 (5.83×)  | 1.933e-04 → 4.836e-05 (4.00×) | 0.998198 → 0.999701         |
| qwen35-0.8b   | gpu-ub32 | p1     | decode | 3.952e-03 → 1.399e-03 (2.82×)  | 1.088e-03 → 4.064e-04 (2.68×) | 0.997070 → 0.999116         |
| qwen35-0.8b   | gpu-ub32 | p2     | decode | 3.888e-03 → 1.455e-03 (2.67×)  | 5.625e-04 → 2.603e-04 (2.16×) | 0.996769 → 0.998496         |
| gemma3-1b     | gpu      | p0     | decode | 2.973e-2 → 2.312e-2            | 2.275e-3 → 3.423e-3           | 0.985439 → 0.989099         |
| gemma3-1b     | gpu      | p1     | decode | 6.726e-2 → 8.697e-2            | 8.504e-3 → 1.083e-2           | 0.955629 → 0.966636         |
| gemma3-1b     | gpu      | p2     | decode | 3.478e-3 → 7.534e-3            | 6.659e-4 → 6.015e-4           | 0.999172 → 0.995531         |

### linux-9060xt: RX 9060 XT RADV (2026-12-12)

Run:
`INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`
on `main` at `c3367895`, `Vulkan0` = AMD Radeon RX 9060 XT (RDNA4, gfx1200,
`AmdRdna4`, f16 coopmat and i8 dot), Mesa RADV 26.3.1-arch1.3 (`MESA_RADV`),
kernel 7.3.7.
`Summary [1885.865s] 26 tests run: 24 passed (6 slow), 2 failed, 31 skipped`;
shadow verdicts **81 PASS / 53 FAIL / 22 NOT_EMULATED**. Skipped (not cached
here): `bonsai2-2b`, `bonsai2-2b-pq2_0`, `bonsai2-2b-ptq1_0`,
`exl3-qwen3-0.6b-3.0bpw`. Of the 75 non-PASS cells, 25 were matched by existing
S8 entries and 50 were not; the S8 entries below account for the 50 new ones (34
entries scoped to RDNA4 RADV), and `the_rx_9060_xt_cells_are_all_accounted_for`
replays all 75 non-PASS cells, the 25 already-matched ones included, against the
real table. **Since 2026-12-12** the `radv-rdna4-float-coopmat-off` tuning row
sends RDNA4 RADV's F16 and BF16 prefill to the fma GEMM, so the 9 `lfm3-f16`
entries (every config) are removed: 25 entries are scoped to RDNA4 RADV (45 with
the Bonsai-2 entries below) and the replay no longer carries the `lfm3-f16`
runs. The 75 and 50 above are the sweep as it ran, before the row. The row's
effect on those cells is measured in `docs/kernel-tuning/gemm.md`,
`gemm.float_coopmat`. The LFM3 Q4 cells the replay takes from the run of
2026-12-26 instead of the sweep: `gpu` prompt 0 prefill, now F16-operand and
Int8/b32; `gpu-ub32` prompt 0 prefill, not replayed because no entry matches it;
and `gpu-ub32` prompt 1 prefill, added.

**ERNIE, LFM3 and Qwen3.5 were run on the RX 7900 XTX and the Raphael iGPU on
2026-12-13** (below, "linux-xtx"). The entries here stay scoped to RDNA4 RADV,
so those runs log the same families as unmatched on the XTX and the iGPU; the
scope has not been widened. `qwen35-0.8b` is device-independent: its refusal
("the CPU built another graph than the GPU ran") is the same on the XTX, the
iGPU and windows-9060xt's AMD Windows sweeps.

New on this device, ranked (accuracy first):

- **Numeric misses on F16-operand (coopmat) prefill, first position
  ([`kernel-tuning/gemm.md`](../../kernel-tuning/gemm.md),
  `gemm.float_coopmat`).** `lfm3-f16` prompt 0, `gpu`, `gpu-ub32` and
  `gpu-float-static`: first kl_max 1.9181e-4 at pos 0 over 1.0000e-4 (emulated
  offset 1.6801e-5) and first kl_mean 1.0126e-4 over 2.3032e-5 (emulated offset
  9.2127e-6); `gpu-ub32` prompt 2 first kl_mean 3.4098e-5 over 3.1757e-5 (offset
  1.2703e-5). `lfm3-q4` prompt 0, `gpu-float`, `gpu-float-ub32` and
  `gpu-float-static`: first kl_mean 2.8232e-5 over 2.0000e-5 (offset 4.5143e-6;
  **fixed 2026-12-13** by the `radv-rdna4-coopmat-fresh-acc` row, their three
  known defects removed). Against the emulated offset the GPU sits about 11x
  farther at position 0 on `lfm3-f16` prompt 0 (1.9181e-4 against 1.6801e-5, and
  1.0126e-4 against 9.2127e-6), about 6x on `lfm3-q4` prompt 0 (2.8232e-5
  against 4.5143e-6) and about 2.7x on `lfm3-f16` `gpu-ub32` prompt 2 (3.4098e-5
  against 1.2703e-5): an unmodelled error in F16-operand prefill to investigate.

  **Coopmat masked.** `INFR_NO_COOPMAT=1`,
  `INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(=gpu_seam_tolerance_lfm3)'`
  at 45341d0b:

  - Summary: `Summary [ 317.038s] 1 test run: 1 passed (1 slow), 56 skipped`.
  - Every LFM3 float cell's shadow verdict is PASS. lfm3-f16 prompt 0 first
    kl_max is 3.8309e-7 with coopmat masked, against 1.9181e-4 with coopmat on
    (the shadow line, scored against the emulated reference; the like-for-like
    f32 distance is 1.379423e-4 → 3.830911e-7 below). The Int8 configs still
    fail on their mixed phases, and `lfm3-q4 gpu-ub32` (Int8) prompt 1 is
    NOT_EMULATED ("119 conflicted ops").

  **GPU distance to the plain f32 reference.** First phase, lfm3-f16 `gpu`,
  coopmat on → masked (confounded, because the global mask also changes
  attention):

  - p0: kl_max 1.379423e-4 → 3.830911e-7; kl_mean 7.308972e-5 → 2.315413e-7.
  - p1: kl_max 1.909852e-4 → 6.613001e-7.
  - p2: kl_max 5.319119e-5 → 1.627132e-7.
  - lfm3-q4 gpu-float-static p1 first: kl_max 3.273888e-4 → 2.389575e-6.

- **Mixed phases, by model:**
  - `ernie-0.3b-q4`, `qwen3-1.7b` and `lfm3-q4` `Int8` decode (`gpu`,
    `gpu-ub32`) mix F32 and Int8/b32: the `radv-rdna4-q4k-decode-float` tuning
    row (`crates/infr-vulkan/src/tuning/table.toml`,
    `mmv_mw.decode_int8@q4_k = false`) makes Q4_K decode F32
    (`native_q4k_rm2_reg`, `_res`), while Q6_K decode stays Int8
    (`native_mmv_mrow_q6k_m4`, `_m4_res`, `_o4_m4`); ernie and lfm3 also run
    some Q6_K decode as F32 (`native_q6k`). Every prompt on `gpu`; on `gpu-ub32`
    every prompt except prompt 1, which is a conflicted-ops refusal for
    `ernie-0.3b-q4`, `lfm3-q4` and `qwen3-1.7b` (below).
  - `lfm3-q4` prefill mixes F32 (`native_q4k`) with F16-operand coopmat GEMMs
    (`native_gemm_warp_q4k_*`, `native_gemm_warp_q6k_*`): on `Int8` `gpu` and
    `gpu-ub32` prompt 0 also with Int8/b32 `native_mmv_mrow_q4k_m16` and
    `native_mmv_mrow_q6k_m16`; on the three `gpu-float*` configs, every prompt.
  - `lfm3-f16` prefill mixes F32 `native_gemv_f16_anyk` with F16-operand
    `native_gemm_f16` and `native_gemm_warp_f16_sk` on `gpu`, `gpu-ub32` and
    `gpu-float-static`, every prompt.
- **`NotEmulated`:** `qwen35-0.8b` is refused on every config ("the emulated GPU
  run filed no Linear at Prefill op 2 of graph fe8b76e00a54f0fa: the CPU built
  another graph than the GPU ran"), a graph-shape parity gap like EXL3's. Beyond
  that, `gpu-ub32` prompt 1 hits conflicted ops from the short tail chunk on
  `ernie-0.3b-q4` (109 ops), `lfm3-q4` (119 ops) and `qwen35-0.8b` (127 ops,
  also on `gpu-float-ub32`). **Fixed (2026-12-19):** `GraphShape::gated_rmsnorm`
  now makes the emulated reference build the GPU's fused `Op::GatedRmsNorm`
  graph, and the qwen35 and Bonsai-2 `-graph-mismatch-` entries were removed
  (confirmation on a GPU pending).

The two non-shadow test failures of the run:

- **`gpu_seam_tolerance_qwen3_1_7b` misses its `TABLE` row**:
  `gpu-float prompt 2 first: mean KL 7.2124e-6 over 7.0000e-6`, and the same for
  `gpu-float-static`. Its shadow verdicts PASS. The row is not widened (rows
  never are; S9 retires `TABLE`). **Fixed (2026-12-13)** by the
  `radv-rdna4-coopmat-fresh-acc` tuning row: the cell reads 3.583064e-6 (worst
  6.473582e-6) with it, bit-identical misses at `53eac501`, `c3367895`,
  `21048df0` and `fa312854` before it (the row's `evidence` in
  `crates/infr-vulkan/src/tuning/table.toml`).
- **`gpu_seam_tolerance_precision_router_is_not_mixed` failed deterministically
  on this 16 GB card**: Qwen3-30B-A3B Q4_K_M was refused with "VRAM budget
  exceeded: 108.0 MiB requested + 15.58 GiB already in use (live driver
  budget) > 15.67 GiB budget"; a re-run alone gave the same in 1.05 s, so it was
  not the known drop-lag refusal. The test gated on `forced::device_for` (host
  room only) rather than the resident check. Fixed: it and every other
  `gpu_tolerance.rs` test that runs a resident forced Vulkan run now gate on
  `forced::resident_device_for` (`crates/infr-llama/tests/support/forced.rs`),
  so on a device without room for a resident run they skip with a printed
  `skip:` line. Re-run on the RX 9060 XT on 2026-12-12, the router test skipped
  with
  `skip: qwen3-30b-moe needs up to 19.23 GB of device memory; the device can still allocate 16.75 GB, on Vulkan0 (AMD Radeon RX 9060 XT (RADV GFX1200))`;
  the nextest summary was `1 test run: 1 passed, 56 skipped`. The planted-bug
  demonstrations' device gate changed too: on discrete cards they now also check
  the resident floor for 1x the model
  (`forced::resident_device_beside_copy_for`); the host room stays priced at 2x
  for the clean and planted copies open together. The planted demonstrations
  were not run on the GPU.

**Bonsai-2 2B on the RX 9060 XT (RDNA4 RADV), run at `fa312854`.** The three
GGUFs the sweep above skipped (`Q2_0`, `PQ2_0`, `PTQ1_0`) were cached and run
with default tuning and with `gemm.coopmat_fresh_acc=true`; both arms report the
same 45 unexpected shadow cells. All 45 are `NotEmulated`, now known defects
(`bonsai2-2b-<q2_0|pq2_0|ptq1_0>-<config>-graph-mismatch-rdna4` and
`...-tail-conflict-rdna4`, scoped to RDNA4 RADV like the `qwen35-0.8b` ones,
`the_rx_9060_xt_cells_are_all_accounted_for` replays them):

- **40 are the graph-shape parity gap**: "the emulated GPU run filed no Linear
  at Prefill op 4 of graph 1be9cadefa67d675: the CPU built another graph than
  the GPU ran", every prompt of every config except that `gpu-ub32` and
  `gpu-float-ub32` prompt 1 report the conflict below instead. Vulkan sets
  `Capabilities::gated_rmsnorm` true unconditionally
  (`crates/infr-vulkan/src/init/capabilities.rs`, except the TP wrapper in
  `tp.rs`) and emits `Op::GatedRmsNorm`; the CPU sets it false
  (`crates/infr-cpu/src/lib.rs`) and emits `Op::QkNorm` + `Op::GatedAct`, so it
  is device-independent. Evidence off this device: the `Q2_0` gate hit the op-4
  refusal on the MX550, and the office-infr sweep above counts the same
  `GraphShape`/`gated_rmsnorm` mismatch on Xe1 and the MX550 without a per-model
  breakdown (nothing is recorded for `PQ2_0` or `PTQ1_0` there). The entries
  stay per device, as the `qwen35-0.8b` ones do. The `qwen35-0.8b`
  graph-mismatch entries' matcher ("filed no Linear at Prefill op") does not pin
  the op; the Bonsai-2 ones pin "op 4", and the `qwen35` ones are a candidate
  for the same tightening. `Q2_0` and `PQ2_0` run `gpu`, `gpu-ub32`,
  `gpu-float`, `gpu-float-ub32`, `gpu-float-static` and `gpu-kv-q8-float`;
  `PTQ1_0` runs `gpu`, `gpu-ub32` and `gpu-float-static`. **Fixed
  (2026-12-19):** `GraphShape::gated_rmsnorm` now makes the emulated reference
  build the GPU's fused `Op::GatedRmsNorm` graph, and the qwen35 and Bonsai-2
  `-graph-mismatch-` entries were removed (confirmation on a GPU pending).
- **5 are the ub32 tail conflict**
  ([`emulation-attention-gaps`](../../backlog/emulation-attention-gaps.md)):
  "127 conflicted ops in one run" on `gpu-ub32` prompt 1 of all three models and
  `gpu-float-ub32` prompt 1 of `Q2_0` and `PQ2_0`, the tail-conflict class
  above. The cause was not investigated for these models; other devices are
  unverified, since the office-infr sweep's 5 ub32 conflicted tails are not
  broken down by model.

**Per-forward emulation rerun, Qwen3-0.6B (2026-12-22, RX 9060 XT, Mesa RADV
26.3.1, `72848e70`, `INFR_TOL_REFCACHE` `on`, the default).**
`gpu_seam_tolerance_qwen3` exceeds no bound and fails only on two stale entries,
`qwen3-0.6b-gpu-ub32-tail-conflict-rdna4` and
`qwen3-0.6b-gpu-float-ub32-tail-conflict-rdna4`, as does a build of `3df65581`
with test-only additions, from before the closed large-files-into-modules plan
split the Vulkan adapter into modules (`72848e70` is `main` after that split).
Both entries are removed, and `the_rx_9060_xt_cells_are_all_accounted_for` now
asserts that Qwen3-0.6B's two refusals are unexpected.

**Later gate runs on the RX 9060 XT: the other `ub32` tail-conflict entries.**
On 2026-12-24, release builds of `main` at `70cb7b8e`, runs under Mesa 26.3.1
RADV (Qwen3-1.7B, ERNIE-4.5-0.3B Q4_K_M, LFM3 Q4_K_M, Qwen3.5-0.8B and the
Bonsai-2 quantizations) and under the AMD Windows driver 26.12.1 (ERNIE, LFM3
Q4_K_M, both Qwen3 sizes and Qwen3.5) reported the `ub32` tail-conflict entries
for those models stale, the ones described above and in the sweeps below among
them. They are removed, and the replays of that card's cells require each
refusal to be unexpected. The two Qwen3 `-amd-windows` entries among them named
every AMD card with coopmat on that driver; only the RX 9060 XT was run. Under
RADV, phases still mix data types in many cells: prefill under `gpu` as well as
under the `ub32` and float configurations, and decode too (Qwen3.5 `gpu` and
`gpu-ub32` among them). Some cells match a mixed-phase entry and the others are
logged as `UNEXPECTED`, which is advisory under the default gate mode
([`rdna-mixed-phase-switch`](../../backlog/rdna-mixed-phase-switch.md)). LFM3 Q4
`gpu` prompt 0 prefill mixes F16-operand
(`native_gemm_warp_q6k_n128_ag_bm16_fa`) and Int8/b32
(`native_mmv_mrow_q4k_m16_packed_meta`, `native_mmv_mrow_q6k_m16`) on the RX
9060 XT under RADV (`25e1b4a2e`, 2026-12-26): against the emulated reference, KL
max 3.586e-3 and mean 1.790e-3, 7 of 7 top-1 above the margin. That is inside
the Int8 bound (1.224e-2 and 5.793e-3) and about 36 and 90 times outside the
F16-operand floor (1.0e-4 and 2.0e-5, the fixed floor, not a computed bound). No
F32 kernel runs there because `mmv_mrow.min_elems` defaults to 0, which gives
the small Q4_K Linears the int8 multi-row GEMV: at `70cb7b8e`, setting only
`mmv_mrow.min_elems=8388608` brings `native_q4k` back in a 12-token prefill,
while the previous `mmv_mrow.min_m` (3) and `mmv_mw.min_elems` (2097152) do not.
It is recorded as the known defect `lfm3-q4-gpu-prefill-mixed-f16-int8-rdna4`,
not as a pass. Under the AMD Windows driver the stale ERNIE Q4, Gemma-3, LFM3 Q4
and Qwen3-0.6B entries are removed (below). An exl3 run on RDNA4 RADV is owed
([`precision-s2-gaps`](../../backlog/precision-s2-gaps.md)).

**The exl3 entry on the RX 7900 XTX.** On 2026-12-27,
`gpu_seam_tolerance_exl3_qwen3` on the RX 7900 XTX (Mesa RADV 26.3.3,
`dbc3dd9a1`, `INFR_TOL_REFCACHE=on`, `turboderp/Qwen3-0.6B-exl3` branch
`3.0bpw`) stayed inside its rows and reported only
`exl3-qwen3-gpu-ub32-tail-conflict-rdna3-radv` stale, now removed: `gpu-ub32`
prompt 1's prefill keeps 281 ops by forward. The Raphael iGPU (RADV) passed the
same gate with nothing stale. The `exl3` graph-mismatch entries still match, so
the cell is still not emulated, for that reason.

**The exl3 entry on the RX 9060 XT under AMD Windows.** On 2026-12-28,
`gpu_seam_tolerance_exl3_qwen3` on the RX 9060 XT (AMD Windows driver 26.12.1,
the build that landed as `11c083cd8`, `INFR_TOL_REFCACHE=on`) stayed inside its
rows and failed only on the stale
`exl3-qwen3-gpu-ub32-tail-conflict-rdna4-amd-windows`, now removed.

#### The stale AMD Windows entries

**The rerun.** Unless a sentence says otherwise, the figures below come from one
rerun of the seam gates of Qwen3-0.6B, Gemma-3, LFM3 Q4 and ERNIE Q4 on both
cards: a release build of `dbc3dd9a1` with the table and test edits that remove
these entries (the `gemma3-1b-gpu-ub32-prefill-top1-rdna2-win` one was removed
afterwards, on the rerun's own report), AMD Windows driver 26.12.1, 2026-12-27,
one card at a time, `INFR_TOL_REFCACHE=on`, `INFR_TEST_REQUIRE_MODELS=all`.

**RX 9060 XT: Qwen3-0.6B, Gemma-3 and LFM3 Q4.** Earlier runs of
`gpu_seam_tolerance_qwen3`, `gpu_seam_tolerance_gemma3` and
`gpu_seam_tolerance_lfm3_q4` on the RX 9060 XT (`Vulkan0`) named the entries
below stale, and they are removed. All three gates passed on the rerun. In every
mixed decode cell the decode's Linears now run `Int8/b32` only. The figures are
the largest among the prompts the entry covered. In the decode rows, kl_max is
held to its row's limit, the larger of the shadow bound and the row's floor, and
kl_mean to its bound. The LFM3 Q4 prefill row is a mixed phase, so both its
figures are shown against the strict limit for mixed phases (described below);
the `gpu-ub32` prompt 0 prefill has the same figures.

| Entry (`…-rdna4-win`)                     | Prompts | Runs as now               | Largest kl_max (limit)                  | Largest kl_mean (bound)   |
| ----------------------------------------- | ------- | ------------------------- | --------------------------------------- | ------------------------- |
| `qwen3-0.6b-gpu-decode-mixed-f32-i8`      | 0, 1, 2 | decode `Int8/b32`         | `5.8499e-3` p2 pos 195 (`4.8351e-2`)    | `9.7911e-4` (`2.5385e-3`) |
| `qwen3-0.6b-gpu-ub32-decode-mixed-f32-i8` | 0, 2    | decode `Int8/b32`         | `1.4709e-2` p2 pos 195 (`2.3463e-2`)    | `1.2092e-3` (`2.1093e-3`) |
| `gemma3-1b-gpu-decode-mixed-f32-i8`       | 0, 1, 2 | decode `Int8/b32`         | `1.2858e-2` p1 pos 62 (`3.0909e-1`)     | `2.2926e-3` (`7.1117e-3`) |
| `gemma3-1b-gpu-ub32-decode-mixed-f32-i8`  | 0, 1, 2 | decode `Int8/b32`         | `1.2858e-2` p1 pos 62 (`3.0909e-1`)     | `2.2926e-3` (`7.1117e-3`) |
| `gemma3-1b-gpu-float-ub32-decode-kl-max`  | 2       | decode `F32`              | `6.9080e-5` p2 pos 179 (`2.1558e-4`)    | `4.1212e-6` (`2.0000e-5`) |
| `lfm3-q4-gpu-prefill-mixed-f32-f16-i8`    | 0       | `F16-operand`, `Int8/b32` | prefill `3.2228e-3` pos 6 (`8.2287e-3`) | `1.3165e-3` (`3.4833e-3`) |
| `lfm3-q4-gpu-decode-mixed-f32-i8`         | 0, 1, 2 | decode `Int8/b32`         | `3.0103e-3` p1 pos 63 (`1.0000e-2`)     | `8.2392e-4` (`2.0000e-3`) |
| `lfm3-q4-gpu-ub32-decode-mixed-f32-i8`    | 0, 2    | decode `Int8/b32`         | `2.5054e-3` p0 pos 24 (`1.0000e-2`)     | `5.3864e-4` (`2.0000e-3`) |

The Gemma-3 `kl_max` cell read `2.4197e-4` at that position when it was entered.
The LFM3 `gpu` prompt 0 prefill is not cleared: it lost its F32 `native_q4k` but
still mixes, so it is logged `UNEXPECTED`
([`mixed-precision-phases`](../../backlog/mixed-precision-phases.md), which
lists the other such cells of these runs). The commit that moved each result was
not isolated.

**RX 9060 XT: ERNIE Q4. Raphael iGPU: ERNIE Q4, Qwen3-0.6B and Gemma-3.**
Earlier runs of `gpu_seam_tolerance_ernie_q4` on the RX 9060 XT (`Vulkan0`), and
of it, `gpu_seam_tolerance_qwen3` and `gpu_seam_tolerance_gemma3` on the Raphael
iGPU (`Vulkan1`), named the entries below stale, and they are removed. Those
runs, on 2026-12-27, were built from `main` at `2d58193c3` plus the earlier
removals. The figures are from the rerun and read as in the table above. The
ERNIE Q4 gate on both cards and the Raphael's Qwen3-0.6B gate passed on it.

The Raphael's Gemma-3 gate did not: table rows are over their bounds on prompt 1
of `gpu` and `gpu-ub32` and on prompt 2 of `gpu`, which is open. The rerun also
logs `UNEXPECTED` on prompt 2's prefill of `gpu-float-ub32` and
`gpu-float-nocoopmat-ub32`: `kl_max` `1.2064e-4` at pos 115 over its row limit
`1.0666e-4` (shadow bound `6.3913e-5`). The earlier run had `7.5218e-5` there,
inside the limit. Those two lines are not part of the test failure, and their
cause has not been looked for.

| Entry                                                  | Prompts | Runs as now       | Largest kl_max (limit)               | Largest kl_mean (bound)   |
| ------------------------------------------------------ | ------- | ----------------- | ------------------------------------ | ------------------------- |
| `ernie-0.3b-q4-gpu-decode-mixed-f32-i8-rdna4-win`      | 0, 1, 2 | decode `Int8/b32` | `1.5542e-2` p0 pos 36 (`1.7472e-2`)  | `2.7277e-3` (`3.5868e-3`) |
| `ernie-0.3b-q4-gpu-ub32-decode-mixed-f32-i8-rdna4-win` | 0, 2    | decode `Int8/b32` | `1.5542e-2` p0 pos 36 (`1.7472e-2`)  | `2.7277e-3` (`3.5868e-3`) |
| `ernie-0.3b-q4-gpu-decode-mixed-f32-i8-rdna2-win`      | 0, 1, 2 | decode `Int8/b32` | `1.0851e-2` p1 pos 41 (`1.9870e-2`)  | `2.5071e-3` (`5.7041e-3`) |
| `ernie-0.3b-q4-gpu-ub32-decode-mixed-f32-i8-rdna2-win` | 0, 2    | decode `Int8/b32` | `9.0237e-3` p0 pos 36 (`1.7472e-2`)  | `1.8744e-3` (`3.5868e-3`) |
| `qwen3-0.6b-gpu-decode-mixed-f32-i8-rdna2-win`         | 0, 1, 2 | decode `Int8/b32` | `1.1686e-2` p0 pos 33 (`2.8744e-2`)  | `1.3762e-3` (`4.5286e-3`) |
| `qwen3-0.6b-gpu-ub32-decode-mixed-f32-i8-rdna2-win`    | 0, 2    | decode `Int8/b32` | `1.1686e-2` p0 pos 33 (`2.8744e-2`)  | `1.4833e-3` (`3.4663e-3`) |
| `gemma3-1b-gpu-first-kl-max-rdna2-win`                 | 0       | first `Int8/b32`  | `7.2983e-3` p0 pos 1 (`1.2146e-2`)   | `3.8468e-3` (`7.2357e-3`) |
| `gemma3-1b-gpu-ub32-first-kl-max-rdna2-win`            | 0       | first `Int8/b32`  | `7.2983e-3` p0 pos 1 (`1.2146e-2`)   | `3.8468e-3` (`7.2357e-3`) |
| `gemma3-1b-gpu-decode-mixed-f32-i8-rdna2-win`          | 0, 1, 2 | decode `Int8/b32` | `5.5784e-2` p2 pos 179 (`7.5392e-1`) | `7.0759e-3` (`4.4920e-2`) |
| `gemma3-1b-gpu-ub32-decode-mixed-f32-i8-rdna2-win`     | 0, 1, 2 | decode `Int8/b32` | `2.4265e-1` p2 pos 179 (`7.5392e-1`) | `1.5993e-2` (`4.4920e-2`) |

`gemma3-1b-gpu-prefill-top1-rdna2-win` and its `gpu-ub32` twin excused a top-1
miss, not a KL figure: position 156 of prompt 2's prefill, 1.682 nats against
the 1.50-nat margin. In the earlier run and in the rerun, `gpu` agreed at 69 of
69 positions above the margin, widest miss 0.465 nats. `gpu-ub32` agreed at 68
of 69, widest 1.682, in the earlier run and at 69 of 69, widest 0.571, in the
rerun. The cause was not isolated.

The two `-tail-conflict-rdna2-win` entries excused a refusal, not a figure:
`gpu-ub32` prompt 1 was not emulated, with 1 conflicted op for ERNIE Q4 (36
tokens) and 56 for Qwen3-0.6B (34 tokens). Both cells are emulated now, with 109
and 253 prefill ops kept by forward: the emulation works per forward
(`1f858fd2`,
[The precision report](precision-and-op-tap.md#the-precision-report)), where
kernels that differ between the prompt's chunks used to refuse the run. The
unmixed phases are inside their limits. ERNIE Q4's first and prefill phases mix
data types, so they are in the next table.

| Model      | Phase   | kl_max (limit)                   | kl_mean (bound)           |
| ---------- | ------- | -------------------------------- | ------------------------- |
| ERNIE Q4   | decode  | `6.1300e-3` pos 41 (`1.9870e-2`) | `2.5315e-3` (`5.7041e-3`) |
| Qwen3-0.6B | first   | `4.4685e-3` pos 0 (`8.5781e-2`)  | `3.9448e-3` (`4.6066e-2`) |
| Qwen3-0.6B | prefill | `3.9574e-3` pos 23 (`2.3191e-2`) | `1.0290e-3` (`3.5363e-3`) |
| Qwen3-0.6B | decode  | `1.7116e-2` pos 39 (`3.4142e-2`) | `1.8858e-3` (`4.5286e-3`) |

The ERNIE Q4 cell still fails on its math: its prefill mixes F32
`native_mrow_q6k` with Int8/b32 `native_gemm_mmq_*` and `native_mmv_mrow_*`, and
no entry covers that, so it is logged `UNEXPECTED`. The RX 9060 XT's ERNIE Q4
gate logs `UNEXPECTED` prefill mixes on `gpu` and `gpu-ub32` too
([`mixed-precision-phases`](../../backlog/mixed-precision-phases.md)).

The gate still holds these mixed phases to the Int8 class. The owner's rule of
2026-12-27 holds a mixed phase to the strictest fixed limit among its types, or
2.5 times the run's own emulated offset where that is larger.
`scripts/score-gate-log.py` computes that strict limit from the same logs, and
all figures are inside the class the gate uses today:

| Card, ERNIE Q4 cell                 | Types                      | Phase   | kl_max (strict limit)     | kl_mean (strict limit)    |
| ----------------------------------- | -------------------------- | ------- | ------------------------- | ------------------------- |
| Raphael, `gpu-ub32` p1              | F32, Int8/b32              | first   | `8.0884e-3` (`5.7377e-3`) | `4.0909e-3` (`5.1530e-3`) |
| Raphael, `gpu-ub32` p1              | F32, Int8/b32              | prefill | `9.4985e-3` (`2.8467e-2`) | `2.6291e-3` (`5.8632e-3`) |
| RX 9060 XT, `gpu` and `gpu-ub32` p0 | F16-operand, Int8/b32      | first   | `1.2144e-3` (`5.1423e-3`) | `6.1443e-4` (`4.7098e-3`) |
| RX 9060 XT, `gpu` and `gpu-ub32` p0 | F16-operand, Int8/b32      | prefill | `3.2994e-3` (`5.6110e-3`) | `1.5067e-3` (`2.8608e-3`) |
| RX 9060 XT, `gpu-ub32` p1           | F32, F16-operand, Int8/b32 | first   | `5.2509e-6` (`5.0000e-5`) | `2.8050e-6` (`2.0726e-5`) |
| RX 9060 XT, `gpu-ub32` p1           | F32, F16-operand, Int8/b32 | prefill | `4.6835e-3` (`8.5662e-3`) | `1.7651e-4` (`3.3027e-4`) |

Every figure is inside its strict limit but one: the Raphael's first-position
kl_max is over it and under that row's order floor (`8.3526e-3`), which the
script calls undecided.

**Raphael iGPU: LFM3 Q4.** An earlier run of `gpu_seam_tolerance_lfm3_q4` there,
built as the earlier runs above, named five entries stale. Two of them are the
prefill entries for `gpu` and `gpu-ub32`, named only because prompts 1 and 2
were refused in that run, so they stay. The other three are removed. The rerun's
gate passed, with all three prompts judged.

| Entry                                            | Prompts | Runs as now       | Largest kl_max (limit)               | Largest kl_mean (bound)   |
| ------------------------------------------------ | ------- | ----------------- | ------------------------------------ | ------------------------- |
| `lfm3-q4-gpu-decode-mixed-f32-i8-rdna2-win`      | 0, 1, 2 | decode `Int8/b32` | `4.7582e-3` p1 pos 60 (`1.0000e-2`)  | `1.7505e-3` (`2.8280e-3`) |
| `lfm3-q4-gpu-ub32-decode-mixed-f32-i8-rdna2-win` | 0, 2    | decode `Int8/b32` | `5.3237e-3` p2 pos 181 (`1.5855e-2`) | `7.0136e-4` (`2.0000e-3`) |

The third, `lfm3-q4-gpu-ub32-tail-conflict-rdna2-win`, excused a refusal:
`gpu-ub32` prompt 1 (35 tokens) was not emulated, with 12 conflicted ops. It is
emulated now, with 130 prefill ops kept by forward.

`lfm3-q4-gpu-prefill-mixed-f32-i8-rdna2-win` and its `gpu-ub32` twin stay:
prompts 1 and 2 of both cells still run `Int8 MIXED; linear F32 Int8/b32` in
prefill, and the gate matches both entries.

**Raphael iGPU: Qwen3-1.7B and Qwen3.5 (2026-12-28).**
`gpu_seam_tolerance_qwen3_1_7b` and `gpu_seam_tolerance_qwen35` on `Vulkan1`, a
release build of the change that landed as `11c083cd8` (built before its rebase,
four `infr-vulkan` files apart), AMD Windows driver 26.12.1,
`INFR_TOL_REFCACHE=on`, `INFR_TEST_REQUIRE_MODELS=all`. Each run failed only
through `forced::settle` naming one stale entry, and both entries are removed.
The gates have not been rerun with the entries gone.

- `qwen3-1.7b-gpu-ub32-decode-kl-max-rdna2-win` excused `gpu-ub32` prompt 2
  decode kl_max `1.6712e-2` over its `1.6536e-2` bound. The prompt's shadow now
  passes: against the emulated reference, decode kl_max is `5.7583e-3` at
  pos 199. The commit that moved it was not isolated.
- `qwen35-0.8b-gpu-ub32-tail-conflict-rdna2-win` excused a refusal: `gpu-ub32`
  prompt 1 (34 tokens) was not emulated, with 12 conflicted ops. It is emulated
  and scored now, with 181 prefill ops kept by forward. Its shadow still fails,
  on the prefill's mixed data types alone (F32 and `Int8/b32`), which the gate
  logs `UNEXPECTED`
  ([`mixed-precision-phases`](../../backlog/mixed-precision-phases.md)). Its
  decode passes (kl_max `2.5124e-3` at pos 52, bound `1.2002e-2`).

#### Entries that did not fire on `dbc3dd9a1` (2026-12-27)

The gates on these cards named seven entries stale on `dbc3dd9a1`, and they are
removed. Gemma-3's cells scatter under one-ulp changes of the file
([how far one ulp moves the prompt](../../internals/int8-activations.md#how-far-one-ulp-moves-the-33-token-prompt)),
so this says only that they do not fire on this tree, not that anything was
fixed: the removed Gemma-3 cells may come back. The RDNA2 entry was named by the
Raphael iGPUs of both Linux machines; each other entry rests on the gate of one
card.

- RX 7900 XTX (RADV, Mesa 26.3.3): `qwen3-0.6b-kv-q8-float-decode-kl-rdna3`.
  Prompt 0 `KV8` decode kl_max is 2.6617e-3 against its 5.6855e-3 bound.
- The Ryzen 9950X3D's integrated GPU (RADV, Mesa 26.3.3):
  `gemma3-1b-gpu-ub32-int8-prefill-top1-rdna2`. The widest prefill top-1 miss on
  prompt 2 is 0.465 nats, under the 1.50-nat near tie. Its `gpu` twin still
  fires, at position 156, 1.682 nats.
- Intel Xe1 (ANV, Mesa 26.3.1): `gemma3-1b-gpu-int8-decode-kl-mean-xe1` and its
  `gpu-ub32` twin. Prompt 1 decode kl_mean is 2.4576e-3 and kl_max 1.1737e-2; 72
  of 72 phases pass.
- MX550 (NVIDIA 620.85.02): `gemma3-1b-gpu-int8-decode-kl-max-mx550` and its
  `gpu-ub32` twin (prompt 0 decode kl_max 4.8085e-3 in both), and
  `gemma3-1b-gpu-ub32-int8-prefill-top1-mx550` (the widest miss is 0.465 nats on
  prompt 2). Its `gpu` twin still fires.

### linux-xtx: RX 7900 XTX and Raphael iGPU, ERNIE, LFM3 and Qwen3.5 (2026-12-13)

Run, one test per device in turn:
`INFR_DEV=VulkanN INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(=gpu_seam_tolerance_<model>)'`
on `main` at `8b9589ae`, Mesa RADV 26.3.1-arch1.3, `Vulkan0` = RX 7900 XTX
(RDNA3, float coopmat on by default), `Vulkan1` = Raphael iGPU. All six tests
passed, because the shadow is report-only. Nextest summary times:

| Test                        | `Vulkan0` (RX 7900 XTX) | `Vulkan1` (Raphael) |
| --------------------------- | ----------------------- | ------------------- |
| `gpu_seam_tolerance_ernie`  | 359.944s                | 383.316s            |
| `gpu_seam_tolerance_lfm3`   | 897.590s                | 995.935s            |
| `gpu_seam_tolerance_qwen35` | 43.540s                 | 135.217s            |

Every summary line reads `1 test run: 1 passed` (every run except the XTX's
Qwen3.5 also `(1 slow)`). Shadow verdicts per run, PASS / FAIL / NOT_EMULATED:
ERNIE 18 / 5 / 1 on both devices, LFM3 0 / 23 / 1 on `Vulkan0` and 18 / 5 / 1 on
`Vulkan1`, Qwen3.5 0 / 0 / 15 on both. No S8 entry covers the XTX or the iGPU
for these models, so the logs print every failure as `UNEXPECTED` (8, 41 and 15
lines on `Vulkan0`; 6, 11 and 15 on `Vulkan1`, in the order ERNIE, LFM3,
Qwen3.5). Nothing was widened or added to `KNOWN_DEFECTS`.

New on these devices, ranked (accuracy first):

- **Diagnosed (2026-12-13): ERNIE-Q4 decode `Int8` `kl_max` over its limit
  (`Vulkan0` only), since cleared.** `ernie-0.3b-q4` `gpu` and `gpu-ub32`,
  prompt 0 (12 tokens), decode `[Int8]`: kl_max 2.6301e-2 at pos 36 over its row
  limit 1.6860e-2 (emulated offset 6.7440e-3), identical on both configs. GPU
  against f32 is 1.0125e-2 and emulated against f32 6.7440e-3, so the emulation
  sits farther from the GPU than f32 does. The top-1 check passes (20/20, widest
  miss 0.662 nats against a near-tie margin of 1.50). Cause: int8 decode is
  chaotic under summation order. The emulated reference's spread across the six
  `SumOrder`s reaches 4.8e-2 (Blocked32 against Forward), against at most 6.6e-6
  for Float. No kernel bug: the `int8_mmv` case passes at 0.0892 of its bound.
  The phase is also mixed (F32 `native_q4k_rm2_reg`, `native_q6k`; Int8/b32
  `native_mmv_mrow_q4k_m4_res`, `native_mmv_mrow_q4k_o4_m4_packed_meta`,
  `native_mmv_mrow_q6k_m4_res`, `native_mmv_mrow_q6k_o4_m4`). The Raphael iGPU
  passes (prompt 0 decode kl_max 1.0047e-2 against a bound of 1.1888e-2); the
  AMD Windows 3.15e-2 was the same effect: the Int8 floor clears it
  ([`kv8-order-floor`](../../backlog/kv8-order-floor.md)). `ernie-0.3b-f16` is
  clean on both devices (all 9 cells PASS).
  - Entries: none remain. The two `kl_max` entries
    (`ernie-0.3b-q4-gpu-decode-kl-max-rdna3` and its `gpu-ub32` twin) went stale
    once the Int8 order floor
    ([`kv8-order-floor`](../../backlog/kv8-order-floor.md);
    `ShadowClass::takes_order_floor` gains Int8) cleared position 36. The two
    mixed-decode entries (`gpu`, `gpu-ub32`) and the `gpu-ub32` tail-conflict
    entry (prompt 1, 109 conflicted ops) were reported stale by the XTX gate run
    of 2026-12-19, and were pruned with the
    `the_ernie_q4_rdna3_entries_stay_scoped_to_rdna3_radv` test and the
    `RDNA3_RADV` scope they used.
- **Mixed phases, the RX 9060 XT's families, plus one on the iGPU.**
  `ernie-0.3b-q4` `Int8` decode (`gpu`, `gpu-ub32`) and `lfm3-q4` `Int8` decode
  mix F32 and Int8/b32 on both devices, as on the RX 9060 XT (above). `lfm3-q4`
  prefill mixes F32 `native_q4k` with F16-operand coopmat GEMMs on the XTX, as
  there; on the Raphael iGPU, which has no coopmat, it mixes F32 `native_q4k`
  with Int8/b32 `native_gemm_mmq_*_streamed` (and `native_gemm_dp4a_*` once),
  and on prompt 0 also with Int8/b32 `native_mmv_mrow_q4k_m16` and
  `native_mmv_mrow_q6k_m16`. `lfm3-f16` prefill mixes F32 `native_gemv_f16_anyk`
  with F16-operand `native_gemm_f16` and `native_gemm_warp_f16_sk` on the XTX
  only, as on the RX 9060 XT.
- **`NotEmulated`, same as the RX 9060 XT's.** `qwen35-0.8b` is refused on every
  config on both devices (the graph-shape gap, above). `gpu-ub32` prompt 1 hits
  conflicted ops from the short tail chunk: `ernie-0.3b-q4` 109 ops and
  `lfm3-q4` 119 ops on both devices, `qwen35-0.8b` 127 ops on the XTX (also
  `gpu-float-ub32`) and 12 ops on the iGPU (`gpu-ub32` only).
- **`lfm3-f16` first-position KL on the XTX
  ([`kernel-tuning/gemm.md`](../../kernel-tuning/gemm.md),
  `gemm.float_coopmat`).** The excess found on the RX 9060 XT appears on RDNA3
  too, so the symptom is not RDNA4-only; the cause inside the coopmat GEMMs is
  unexplained on both when this ran (resolved 2026-12-25: intrinsic to
  `Act::F16` activation narrowing). The `lfm3-q4` first-position miss does not
  reproduce on the XTX. The Raphael iGPU has none.

  Prompt 0 first kl_max is 1.7203e-4 at pos 0 over the 1.0000e-4 limit (about
  10.2x the emulated offset, against about 11x on the RX 9060 XT), and first
  kl_mean is 9.1058e-5 over 2.3032e-5; prompt 2 first kl_mean is 4.3115e-5 over
  3.1631e-5 (`gpu`, `gpu-float-static`) and 3.3222e-5 over 3.1757e-5
  (`gpu-ub32`). The prefill excess on prompt 0 is smaller (kl_max 2.3303e-5
  against an offset of 6.7531e-6, inside its bound). Prompt 1 decode is also
  over its limit: kl_max 2.5843e-4 at pos 43 over 2.0920e-4, where the GPU sits
  closer to f32 (5.1191e-5) than to the emulation (2.5843e-4; offset 8.3681e-5).
  The Raphael iGPU (`Vulkan1`, no coopmat) has no overrun: every `lfm3-f16` cell
  is inside its bounds, with GPU-vs-emulated kl_max at most 2.4585e-6
  (`gpu-ub32` prompt 2 decode). `gpu`, `lfm3-f16`, KL max, in order first,
  prefill, decode:

  | Prompt | Phase   | GPU vs f32 | Emulated offset | GPU vs emulated | GPU vs f32 / offset | GPU vs emulated / offset |
  | ------ | ------- | ---------- | --------------- | --------------- | ------------------- | ------------------------ |
  | p0     | first   | 1.2284e-4  | 1.6801e-5       | 1.7203e-4       | 7.3x                | 10.2x                    |
  | p0     | prefill | 1.1512e-5  | 6.7531e-6       | 2.3303e-5       | 1.7x                | 3.5x                     |
  | p0     | decode  | 2.9418e-6  | 1.2037e-6       | 5.6330e-6       | 2.4x                | 4.7x                     |
  | p1     | first   | 1.4898e-4  | 1.8629e-4       | 2.4267e-5       | 0.8x                | 0.1x                     |
  | p1     | prefill | 2.9820e-5  | 9.7053e-6       | 2.1849e-5       | 3.1x                | 2.3x                     |
  | p1     | decode  | 5.1191e-5  | 8.3681e-5       | 2.5843e-4       | 0.6x                | 3.1x                     |
  | p2     | first   | 2.1848e-5  | 2.3180e-5       | 7.9801e-5       | 0.9x                | 3.4x                     |
  | p2     | prefill | 1.5441e-5  | 5.9164e-6       | 2.0092e-5       | 2.6x                | 3.4x                     |
  | p2     | decode  | 1.3679e-5  | 8.7485e-6       | 1.2520e-5       | 1.6x                | 1.4x                     |

  On `lfm3-q4`, the RX 9060 XT's first-position miss does not reproduce on the
  XTX: `gpu-float`, `gpu-float-ub32` and `gpu-float-static` prompt 0 first
  kl_mean is 3.9621e-6 (offset 4.5143e-6, bound 2.0000e-5) and kl_max 6.1438e-6,
  both inside their bounds. Those runs fail only on the mixed prefill.

### windows-9060xt-infr: RX 9060 XT and Ryzen 5 7600 iGPU, AMD Windows (2026-12-12)

Run:
`INFR_DEV=VulkanN INFR_TOL_REFCACHE=on cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
release at `c3367895`, AMD Windows driver `26.11.2`. The counts are the runs'
per-prompt `shadow:` lines, counted with `grep`. RX 9060 XT (`Vulkan0`, RDNA4,
driverVersion `2.0.416`): 26/26 tests passed, **80 PASS / 54 FAIL / 22
NOT_EMULATED**, 2227.013 s. Ryzen 5 7600 iGPU (`Vulkan1`, Raphael, RDNA2,
driverVersion `2.0.353`): 26/26 passed, **112 PASS / 26 FAIL / 18
NOT_EMULATED**, 3570.422 s. Both logged 0 `STALE:` lines; `Vulkan0` logged 79
`UNEXPECTED:` lines and `Vulkan1` 51, before the entries below. The entries
scoped to `MESA_RADV` and to the office devices did not apply here. The 12
`known,` lines on `Vulkan0` came from older entries scoped to coopmat devices:
`bonsai-1.7b-q1_0-gpu-prefill-mixed`, `bonsai-1.7b-q1_0-gpu-ub32-prefill-mixed`
and `bonsai-1.7b-q1_0-gpu-float-static-prefill-mixed` (3 prompts each), and
`qwen3-0.6b-gpu-float-ub32-tail-conflict`,
`qwen3-1.7b-gpu-float-ub32-tail-conflict` and
`synthetic-f16-gpu-ub32-tail-conflict` (prompt 1 each); `Vulkan1` logged none.

The `RunEnv` strings these devices report, read from the code (the runs do not
print them): `arch` is `AmdRdna4` on the 9060 XT (`device_architecture` in
`crates/infr-vulkan/src/caps/arch.rs` checks `VK_EXT_shader_float8` first) and
`AmdRdna2` on Raphael (no float8, no mixed-signedness dot), `driver` is
`AMD_PROPRIETARY` (`tuning::driver_name`, the `DriverId` enumerant). Live f16
coopmat: yes on `Vulkan0` (`coopmat_trust` believes the proprietary driver on
RDNA3 and newer, and the `F16-operand` prefill kernels run in its sweep); no on
`Vulkan1` (the same function refuses coopmat on RDNA2 under this driver, and its
sweep holds no `F16-operand` kernel). The float configs turn `i8_dot` off, and
the `nocoopmat` ones the coopmat tier, so the entries' scopes follow the
configuration.

New on these devices, ranked:

1. **`gemma3-1b` clean F32 prefill, prompt 2, over its bound on `Vulkan0`
   (P5-shaped: the former Xe1 ub32 float-prefill miss, fixed on the Xe1 by the
   S9 order floor, `66199bc8`, which landed after this sweep).** Only the three
   `nocoopmat` configs miss (`7.3260e-5` on `gpu-float-nocoopmat` and `-static`,
   1.15x; `1.3496e-4` at pos 115 on `gpu-float-nocoopmat-ub32`, 2.11x), while
   the coopmat float configs pass prefill. After the S9 floor only the `ub32`
   one still fails there. The coopmat/`nocoopmat` split points at the F32 GEMM
   path under this driver as what under-emulates. Position 115 is the Xe1's too.
2. Closed; the number stays because other entries cite this list's items by
   number.
3. **`lfm3` first-token kl_mean on `Vulkan0`'s coopmat float runs.** `lfm3-q4`
   `gpu-float`, `gpu-float-ub32`, `gpu-float-static` prompt 0: `3.3415e-5` over
   `2.0000e-5` (1.67x); `lfm3-f16` `gpu`, `gpu-ub32`, `gpu-float-static`:
   `2.6760e-5` over `2.3032e-5` (1.16x). Every one of those runs also mixes F32
   and `F16-operand` in prefill (item 5). The `lfm3-f16` cells ran the float
   coopmat GEMMs (`native_gemm_f16`, `native_gemm_warp_f16_sk`), the path
   `gemm.float_coopmat` ([`kernel-tuning/gemm.md`](../../kernel-tuning/gemm.md))
   and [`rdna4-coopmat-accumulate`](../../backlog/rdna4-coopmat-accumulate.md)
   trace to RDNA4's one-signed WMMA accumulate under RADV; the Windows driver's
   RDNA4 shows the same bias (2026-12-13 A/B,
   `docs/perf/devices/rx9060xt-amdwin.md`). Those six entries
   (`lfm3-f16-*-rdna4-win`, the first-token `kl_mean` and the prefill mixing)
   are scoped `float_coopmat = Some(true)`; the row
   `amd-proprietary-rdna4-float-coopmat-off` now turns the setting off by
   default there, so they apply only to a run with `gemm.float_coopmat=true`
   forced and are not reported stale otherwise. The `lfm3-q4` cells ran K-quant
   coopmat GEMMs, which the setting does not touch, so their entries do not
   carry it.
4. **`gemma3-1b` `Int8` on `Vulkan1`:** prompt 2 prefill top-1 miss at pos 156,
   widest `1.682` nats over the 1.50-nat margin, `gpu` and `gpu-ub32` (the cell
   `gemma3-1b-gpu-int8-prefill-top1-rdna2` records under RADV on the same
   silicon, with the same position and figure); prompt 0 first-token kl_max
   `1.2392e-2` at pos 1 over `1.2146e-2` (1.02x), both configs. Two smaller
   misses: `gemma3-1b` `gpu-float-ub32` prompt 2 decode kl_max `2.4197e-4` at
   pos 179 over `2.1558e-4` (1.12x, `F16-operand`, `Vulkan0`), and `qwen3-1.7b`
   `gpu-ub32` prompt 2 decode kl_max `1.6712e-2` at pos 203 over `1.6536e-2`
   (1.01x, `Vulkan1`).
5. **Mixing, new signatures.** `ernie-0.3b-q4`, `lfm3-q4` and `qwen3-0.6b`
   `Int8` decode mix F32 `native_q4k_rm2_reg`/`native_q6k` with Int8/b32
   `native_mmv_mrow_*` on both devices, as `gemma3-1b` does (`gemma3-1b`'s also
   takes `native_q5_0`/`native_q8_0`); `lfm3` prefill mixes F32 `native_q4k`
   with `F16-operand` `native_gemm_warp_*` on `Vulkan0` (plus Int8/b32
   `native_mmv_mrow_*_m16` on prompt 0 of the quantized configs; `lfm3-f16`
   mixes `native_gemv_f16_anyk` with `native_gemm_f16`), and with Int8/b32
   `native_gemm_mmq_*` and `native_gemm_dp4a_*` on `Vulkan1` (`gpu` prompts 1
   and 2, `gpu-ub32` prompt 2). `gemma3-1b` and `qwen3-1.7b` prefill prompt 0
   mix `F16-operand` with Int8/b32 on `Vulkan0`, as under RADV coopmat.
6. **`ub32` tail-chunk conflicts**
   ([`emulation-attention-gaps`](../../backlog/emulation-attention-gaps.md)):
   `Vulkan0` prompt 1, `ernie-0.3b-q4` 109 ops, `lfm3-q4` 119, `qwen3-0.6b` 169,
   `qwen3-1.7b` 169; `Vulkan1`, `ernie-0.3b-q4` 1, `lfm3-q4` 12,
   `qwen3-0.6b` 56.

Entries landed: 67 `known_defects` entries scoped `Targeted` to
`AMD_PROPRIETARY` and the arch, `AmdRdna4` (43) and `AmdRdna2` (24, after the
four `Vulkan1` float prefill entries were removed), each with `coopmat`,
`i8_dot` and `float_coopmat` as the configuration ran: mixing under
[`mixed-precision-phases`](../../backlog/mixed-precision-phases.md) (22 and 10),
numeric under [`shadow-gate-findings`](../../backlog/shadow-gate-findings.md)
(10 and 5; the two `Vulkan0` `gemma3-1b` `gpu-float-nocoopmat` and `-static`
prefill ones were removed after the live re-run, the S9 floor (`66199bc8`)
clearing those cells), conflicts under
[`emulation-attention-gaps`](../../backlog/emulation-attention-gaps.md) (6
and 4) and the `qwen35-0.8b` graph mismatches (5 and 5). Mixed entries match the
exact math signature the run shows; `kl` ceilings sit 6.2% to 6.7% over the
measured figure (three significant digits), which each note records; the two
top-1 entries (`gemma3-1b-gpu-prefill-top1-rdna2-win` and its `gpu-ub32` twin,
both since removed as stale) followed the existing 1.8 ceiling (+7.0% over the
1.682-nat widest miss). `the_amd_windows_cells_are_all_accounted_for` replays
the cells of the two runs that the older entries did not cover (the 77 and 47
`UNEXPECTED:` cells that remain after the two floor-cleared `Vulkan0` cells and
the four `Vulkan1` `gemma3-1b` `gpu-float*` prompt 2 prefill cells were dropped;
not the 12 `known,` cells above, which the coopmat-scoped entries already
matched) through the table, with each run's environment derived from its
configuration by the shared `run_env_for`: no unexpected cell, no stale entry,
every AMD Windows entry exercised.
`the_amd_windows_entries_stay_scoped_to_their_devices` holds each entry off the
other AMD Windows device, the other `i8_dot` class, a run with
`gemm.float_coopmat` off, RADV (RDNA2, 3, 4), AMDVLK, RDNA3 under Windows, Xe1,
the MX550 and a generic env. The scopes are the `AmdRdna4` and `AmdRdna2`
buckets under this driver, so they hold every RDNA4 and RDNA2 part under it
(other RDNA4 cards, discrete RX 6000, other Raphael iGPUs), not only these two.
Some entries of both buckets have since been removed as stale, with their
replayed cells ([above](#the-stale-amd-windows-entries)).

**Live re-run:** the AMD Windows entries ran live on a tree carrying the port's
entries, including the two since-removed STALE ones, on top of the S9 order
floor (`66199bc8`): `Vulkan0` (RX 9060 XT)
`Summary [8133.857s] 26 tests run: 25 passed (6 slow), 1 failed, 34 skipped`, 89
`shadow: known`, 0 `UNEXPECTED:`, 2 `STALE:`
(`gemma3-1b-gpu-float-nocoopmat-prefill-kl-max-rdna4-win` and
`gemma3-1b-gpu-float-nocoopmat-static-prefill-kl-max-rdna4-win`, cleared by the
S9 floor and removed; the one failure was `gpu_seam_tolerance_gemma3` panicking
on them); `Vulkan1` (Ryzen 5 7600 iGPU)
`Summary [8226.111s] 26 tests run: 26 passed (7 slow), 34 skipped`, 51 `known`,
0 `UNEXPECTED:`, 0 `STALE:`. `Vulkan0`'s `gemma3` confirmation on the tree with
the two entries removed
(`cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only -E 'test(=gpu_seam_tolerance_gemma3)'`,
`INFR_TOL_REFCACHE=on`):
`Summary [1805.586s] 1 test run: 1 passed (1 slow), 59 skipped`, 10
`shadow: known`, 0 `UNEXPECTED:`, 0 `STALE:`.

**`qwen35-0.8b` is matched too**, with 13 more entries: per configuration the
"the CPU built another graph than the GPU ran" refusal (5 per device), plus the
`ub32` prompt 1 conflicts (127 ops on `Vulkan0` `gpu-ub32` and `gpu-float-ub32`,
12 on `Vulkan1` `gpu-ub32`). The office machine left its qwen35 cells unmatched,
but the RX 9060 XT RADV entries (`qwen35-0.8b-*-graph-mismatch-rdna4`) set the
precedent that the table takes them, one per configuration and device. Each
still describes a graph-shape parity gap no device causes. **Fixed
(2026-12-19):** `GraphShape::gated_rmsnorm` now makes the emulated reference
build the GPU's fused `Op::GatedRmsNorm` graph, and the qwen35 and Bonsai-2
`-graph-mismatch-` entries were removed (confirmation on a GPU pending).

**EXL3 (`exl3-qwen3-0.6b-3.0bpw`) was skipped by the sweep**
(`gpu_seam_tolerance_exl3_qwen3` ran 0.011 s there on `Vulkan0`, 0.019 s on
`Vulkan1`) and run alone at `0b914563` on both devices: 1/1 passed (`Vulkan0`
200.054 s, `Vulkan1` 229.661 s), 9 NOT_EMULATED cells each, all 9 logged
`known,` on both devices against the existing `exl3-qwen3-*` entries (graph
mismatch on `gpu`, `gpu-ub32` and `gpu-float-static`; on `Vulkan0` `gpu-ub32`
prompt 1 is the `tail-conflict` entry), 0 `UNEXPECTED:` and 0 `STALE:`. EXL3
needs no new entry.

**Cold-cache runs at `f71a9130` (2026-12-13).** The same command on `main` at
`f71a9130`, with an empty reference-cache generation, on drivers reported by
Windows as `32.0.32029.2010` (RX 9060 XT) and `32.0.21045.29003` (Ryzen 5 7600
iGPU). `Vulkan0`:
`Summary [8255.553s] 26 tests run: 26 passed (7 slow), 34 skipped`, **82 PASS /
52 FAIL / 22 NOT_EMULATED**, 89 `known,` (48
[`mixed-precision-phases`](../../backlog/mixed-precision-phases.md), 32
[`shadow-gate-findings`](../../backlog/shadow-gate-findings.md), 9
[`emulation-attention-gaps`](../../backlog/emulation-attention-gaps.md)), 0
`UNEXPECTED:`, 0 `STALE:`. `Vulkan1`:
`Summary [8050.843s] 26 tests run: 26 passed (7 slow), 34 skipped`, **112 PASS /
26 FAIL / 18 NOT_EMULATED**, 51 `known,` (24, 23 and 4 in the same order), 0
`UNEXPECTED:`, 0 `STALE:`. Every non-PASS cell on both devices is matched by an
entry, with none left unused. A warm `Vulkan0` rerun at the same tree with a
temporary comment in `known_defects/defects.rs` gave the same verdicts (82 / 52
/ 22, 89 `known,`, 0 `UNEXPECTED:`, 0 `STALE:`,
`Summary [8135.267s] … 26 passed`).

### windows-9060xt-infr: the 2026-11-28/29 bring-up gate runs

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` and
`perf/devices/raphael-amdwin-ddr5-5600-32gb.md` ("2026-11-28/29 — bring-up and
ubench at `d82a7611`"): every run at `main` `d82a7611`, release build, AMD
proprietary 26.11.2.

**RX 9060 XT (`Vulkan0`).**

`INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
reference cache `on`, every small model in `MODELS` on disk (not `ernie-21b-moe`
or `qwen3-30b-moe`).

- `Summary [ 776.251s] 14 tests run: 14 passed (5 slow), 13 skipped`.
- `gpu_seam_tolerance_moe` skips the whole test without `ernie-21b-moe`.

**Ryzen 5 7600 iGPU (`Vulkan1`).**

`INFR_DEV=Vulkan1 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
reference cache `on`, every small model in `MODELS` on disk (not `ernie-21b-moe`
or `qwen3-30b-moe`).

- `Summary [1439.121s] 14 tests run: 13 passed (4 slow), 1 failed, 13 skipped`.
- The failure is `gpu_seam_tolerance_gemma3` (since fixed: on 2026-12-08 the
  test passes on this iGPU on 5d61ac4a and on f9e1a0d3, float greedy 105 of 105
  on both; the commit that fixed it was not identified):
  `95 of 126 are the reference's above a 0.250-nat margin (6 near ties left out; widest miss at a 8.311-nat margin)`.
  It fails identically under `INFR_TOL_REFCACHE=verify`
  (`Summary [ 431.295s] 1 test run: 0 passed, 1 failed`).
- `gpu_seam_tolerance_moe` skips the whole test without `ernie-21b-moe`.

### The Intel Xe1 bring-up gate runs and the RoPE fix on the AMD GPUs (2026-11-27 to 2026-12-17)

**The device.** A laptop's Intel Raptor Lake-P UHD Graphics (`RPL-U`, PCI id
`0xa721`, Xe-LP), Mesa 26.3.1 ANV, Linux 7.2.14. `infr devices` lists it as
`Vulkan0` (integrated, 11.5 GiB device-local), with llvmpipe as `Vulkan1`.
Properties that differ from the AMD parts everything was tuned on: subgroup
range 8 to 32 (no 64), `maxComputeSharedMemorySize` 48 KiB, no cooperative
matrix, 4x8-bit packed integer dot products accelerated, 15 GiB of host memory
in all.

**The model-free GPU gate on `INFR_DEV=Vulkan0`.** This was the gate filter in
[Running it](../gpu-tolerance.md#running-it), restricted to the kernel parity
binaries, `seam_op_parity` and `test(gpu_synthetic)`, release build at
`2813f6e4`, run serially: 484 run, 475 passed, 9 failed. The failures fall into
four groups.

1. **RoPE missed the reference on Intel:** fixed in `8e0a650a` (every rotary
   shader takes its angle from `rope_angle.glsl`; `rope_angle_matches_f64`,
   `rope_matches_host` and `rope_freq_factors_match_ggml_at_long_positions` hold
   it).
2. **Three multi-device tests failed on llvmpipe instead of skipping:** fixed,
   since CPU devices take no `VulkanN` index (`listed_devices`).
3. **Two slow-device tests forced wave64, which Intel cannot pin:** fixed
   (`gpu_seam_first_forward_split_on_a_slow_device` and
   `gpu_seam_work_split_slow_class_forward_under_the_default_budget` now use
   `slow_class_support::slow_by` instead of `INFR_FORCE_WAVE64=1`; verified
   passing on Xe1 `Vulkan0`, 2026-12-17).
4. **The two pool-guard tests see room the filler should have taken.**
   `pool::gpu_tests::a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`
   reports 1160773632 B of room after `fill_to` left half a request, and
   `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` reports
   989855744 B. `limited` sets the limit from the live `VK_EXT_memory_budget`
   reading, and after a large allocation `alloc_room` is still about a gigabyte
   above what the test expects. Suspected, not shown: ANV's budget on a
   unified-memory device follows host memory (which other processes and swap
   move) or does not count a buffer before its pages are touched. Not
   investigated further.

**The RoPE fix on the two AMD GPUs (2026-11-27).** `3def4aec` (all four rotary
shaders take their angle from `rope_angle.glsl`), on the Windows box: RX 7900
XTX (`Vulkan0`) and Ryzen integrated GPU (`Vulkan1`), AMD Windows driver
2.0.353, release, serially, reference cache `on`.

- `infr-vulkan` lib ignored tests matching `rope`, `qk_norm`, `mla_`: 12 of 12
  on each GPU. `rope_angle_matches_f64` printed
  `rope_sincos over 3668172 angles: worst 1.079e-7 absolute (|x| >= pi/4), 1.19 ulp (|x| < pi/4)`
  on both. `seam_op_parity` matching `rope`: 2 of 2 on each (the
  `Rope+ff vulkan pos 131070` err/tol line was not captured).
- `gpu_seam_tolerance` gate: 13 of 14 on each GPU. Each failure is one that
  fails identically on `main` before the change: `Vulkan0`
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`
  ([`ernie-moe-float-bits`](../../backlog/ernie-moe-float-bits.md)), `Vulkan1`
  gemma-3's float greedy check, 95 of 126 tokens (since fixed).
- Speed, Qwen3-1.7B Q4_K_M, `3def4aec` against `72e8d84f`, 6 rounds alternating
  the two builds, two copies of each binary rotated, `infr bench -r 3`, total
  CPU load under 15%:

  | Device               | pp512, t/s           | tg128, t/s               |
  | -------------------- | -------------------- | ------------------------ |
  | RX 7900 XTX          | 11545.13 to 11334.35 | 453.43 to 440.48 (-2.9%) |
  | Ryzen integrated GPU | 230.51 to 225.49     | 27.15 to 27.11           |

  pp512 is 1.8% slower on the RX 7900 XTX (copies of one build 0.5% apart) and
  2.2% on the integrated GPU (copies 0.08% apart). tg128 on the integrated GPU
  moved less than its copies differ (0.6%). The RX 7900 XTX decode cost is owned
  by the Intel session's follow-up (the frequency table computed once on the
  host).

Everything else in that filter passed on the iGPU, including every float and
K-quant GEMV/GEMM parity binary, decode split-K attention, the logits tail,
`seam_op_parity` apart from the RoPE test, and the Intel `caps` unit tests.

**The model gate on the iGPU (2026-11-27).** This was the gate filter's model
half,
`test(gpu_seam) | test(gpu_prefill) | test(lfm3) | test(qwen35) | test(gemma) | test(paged) | test(deepseek) | test(dsv4) | test(mtp_head_cpu_vulkan_parity) | test(vram_limit_tests)`
without the `infr-vulkan` binaries and `seam_op_parity` already run above, on
`INFR_DEV=Vulkan0`, release, serially, reference cache `on`: 277 run, 273
passed, 4 failed. The tolerance cases for Qwen3, Qwen3.5, LFM3, ERNIE 0.3B and
the synthetic f16 model passed in every run.

- **The int8 runs miss on two models; the float runs pass.**
  `gpu_seam_tolerance_gemma3` fails `gpu` and `gpu-ub32` only: mean KL 0.062
  over 0.027 on the 33-token prompt; on the 180-token prompt, top-k cosine 0.60
  at position 114 under 0.71 and KL 0.65 at position 155 over 0.52. The greedy
  check passes. `gpu_seam_tolerance_synthetic_f32` fails the same two runs:
  prefill logit deviation 3.96e-3 at position 115 over 3.9e-3 (from the closed
  Intel iGPU work, S2b). The same symptom on the AMD iGPU is
  [`gemma3-dp4a-int8-left`](../../backlog/gemma3-dp4a-int8-left.md).
- **Narrowed down (2026-11-27): the dp4a kernels behind `i8_dot`, not an
  Intel-only cause.** Each probe was `infr tune check --dev Vulkan0` on
  gemma3-1b with `kernels.vulkan.dp4a_kq=false` (now `gemm.dp4a_kq=false`)
  added. Turning off `tune.gemv.kq_fma`, `tune.device.sg_pref=32` (the subgroup
  width), `mmq`, or `mmv_mw` with `mrow` left the 33-token prompt's prefill mean
  KL at 6.1968e-2 each time; decode moved at most from 5.94e-2 to 5.59e-2. With
  `kernels.vulkan.i8_dot=false` every configuration passes (prefill mean KL
  3.27e-5, decode 2.31e-5). `dp4a_kq=false` alone clears most of the long
  prompt's prefill miss. In the non-coopmat tier `i8_dot` alone gates
  `NcGemm::Mmq`, the dense dp4a mmq GEMM fed by the `quant_q8` prepass, plus the
  dp4a decode GEMV (`kernels.vulkan.mmv`) and `mrow`. So the defect is the dp4a
  tier's, shared with the AMD iGPU
  ([`gemma3-dp4a-int8-left`](../../backlog/gemma3-dp4a-int8-left.md)), and the
  Windows session owns the fix (the closed Intel iGPU work, S2b). Not yet split:
  the decode GEMV from the dense GEMM (`dp4a_kq=false` with `mmv=false`). On
  this class (integrated Xe1 under ANV: Xe-LP and Xe-LPG, measured on Xe-LP
  only) they defaulted off by the table row `intel-xe-lp-anv-integrated-i8-dot`
  (`device.i8_dot` false, by
  [`default-kernel-accuracy-audit`](../../backlog/default-kernel-accuracy-audit.md)'s
  rule). That row is now `intel-xe-lp-anv-integrated-mmq-lo`: the dot is back on
  and the prefill GEMMs run two int8 codes per activation (`gemm.mmq_lo`), gated
  here on 2026-11-28
  ([`gemma3-dp4a-int8-left`](../../backlog/gemma3-dp4a-int8-left.md)).

### windows-9060xt-infr: the flash prefill score-scale input, accuracy (2026-12-07)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` ("2026-12-07 —
flash prefill score-scale input"), which keeps the speed A/B of `8915c110`
against `47a42c3b`. Accuracy, on `Vulkan0`, both run on Windows 11 Home
10.0.26200 before the restart, while the 26H2 install was in progress:

- Flash op tests, at `main` `fbbf2f56` (which includes `7fca4085`, the
  `gqa_fold` test fix), under `agent-lock job`, about 10:18:16 to 10:20:21
  +08:00:
  `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --locked --lib flash -- --ignored --test-threads=1`
  gave
  `test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 535 filtered out; finished in 99.46s`.
  `attention_prefill_flash_takes_any_score_scale` is among the 12.
- `gpu_seam_tolerance_bonsai_q1_0`, at `main` `631b91d3`, reference cache mode
  `on`, about 10:07:45 to 10:17:12 +08:00:
  `Summary [ 264.407s] 1 test run: 1 passed (1 slow), 47 skipped`. The worst KL
  across all prompts and configurations is 3.023139e-6, on prompt 2 (180 tokens)
  prefill, in both `gpu` and `gpu-float-static` (Float). Greedy:
  `116 of 116 are the reference's above a 0.250-nat margin (13 near ties left out; widest miss at a 0.000-nat margin)`.

### windows-9060xt-infr: `gemm.float_coopmat`, accuracy (2026-12-13)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` ("2026-12-13:
`gemm.float_coopmat`, `true` against `false`"), which keeps that A/B's speed
table and its max-KL table. Accuracy command: `gpu_seam_tolerance_lfm3` and
`gpu_seam_tolerance_ernie` on `Vulkan0` with `INFR_TOL_REFCACHE=on`,
`INFR_TUNE=gemm.float_coopmat=true` then `false`.

Both arms: `2 tests run: 2 passed`, 0 UNEXPECTED, 0 STALE. `gpu-float-static`
was identical to `gpu` in every cell; `gpu-ub32` differed only on prompt 2 (LFM3
first 7.2762e-5 to 1.1104e-7, prefill 1.0417e-5 to 1.6993e-6, decode 4.3096e-6
to 3.1471e-6; ERNIE first 9.2089e-5 to 4.4615e-7, prefill 1.7634e-5 to
1.6154e-5, decode 7.1193e-6 to 8.4694e-6, another cell where OFF is worse). On
`gpu`, OFF is worse only in ERNIE decode prompts 0 to 2 and ERNIE prompt 2
prefill, all at the 1e-6 to 1e-5 level; decode is a one-row GEMV this setting
does not route, so those come from the different prefill KV history. ON's
first-token KL on LFM3 is 56x to 431x OFF's on `gpu` (655x on `gpu-ub32` prompt
2); that excess is the one-signed RDNA4 WMMA accumulate bias of "The RDNA4
cooperative-matrix accumulate" (below), here seen under the AMD Windows driver
too. The Q4_K_M models are unaffected: K-quant dtypes do not take this setting.

### Intel Arc A750 ANV: `attn_decode.g4_rowsplit` on ERNIE-Q4 (2026-12-28)

3-step `gpu_seam_tolerance_ernie_q4` on `Vulkan0` (Arc A750, Mesa 26.3.3 ANV) on
`844822807` (and repeated identically on `a7b684f38` over `49270596e`,
`48efb3414` over `4f3889917`, and `4529d60fa` over `ac4acce21` with default
discrete Xe1 tuning `attn_decode.g4_rowsplit = true` alone and
`attn_split.decode_gqa_heads = "2"`, against fresh `ac4acce21` CPU references)
compared against the baseline control
(`INFR_TUNE=attn_decode.g4_rowsplit=false,attn_split.decode_gqa_heads=2`) on
fresh post-`ef535e877` CPU references. Both arms pass the binding gate (`76/76`
Int8 greedy, `95/95` Float greedy) and both print the pre-existing `gpu-ub32`
prompt 1 prefill mixed-Linear `UNEXPECTED` line.

Across the 15 decode phases (control -> row split): 5 are identical (all five
prompt 0 configs), 8 are tighter (`p1 gpu-ub32` `7.8619e-3 -> 6.3502e-3`, `p1`
all three float configs `6.3723e-6 -> 4.9446e-6`, `p2 gpu`
`7.6442e-3 -> 5.1007e-3`, `p2 gpu-ub32` `6.9562e-3 -> 6.2127e-3`, `p2` `float`
and `float-static` `2.1962e-5 -> 2.0770e-5`), and 2 are worse:

- `gpu-float-ub32` prompt 2 decode `[F32]`: `kl_max` `2.2823e-5 -> 2.4181e-5`
  (`kl_mean` `1.8274e-6 -> 2.1463e-6`), still well inside its bounds
  (`1.0958e-4` and `1.0000e-5`, pass).
- `gpu` prompt 1 decode `[Int8]`: `kl_max` `6.6166e-3` (pass) -> `2.5306e-2` at
  position 60, over the advisory shadow bound `2.2115e-2` (`offset 8.8458e-3`;
  `kl_mean` `2.0203e-3 -> 3.1677e-3` within `3.7541e-3`, `top1 11/11`).

What the logs support for position 60 (tracked in
[`shadow-gate-findings`](../../backlog/shadow-gate-findings.md); no
`KNOWN_DEFECTS` entry and no bound widened):

- All three float runs of prompt 1 are ~10× inside their bound (`4.9446e-6` of
  `5.0000e-5`) and tighter than the control (`6.3723e-6`), so attention itself
  is not off.
- In `gpu-ub32`, CPU emulation alone moves position 60 by `2.0256e-2` between
  `LaneTree64` and `Blocked32` summing orders, showing high sensitivity under
  int8 at that position.
- Position 60 is a near tie (reference top-1 ranks second on GPU at a
  `0.019-nat` margin against f32).
- On `5aa099387` (before `ef535e877`), row split was already at `1.3163e-2` of
  `1.3829e-2` (95% of bound) there.

Int8 rounding flips after the different `P·V` summation order are the likely
cause, not established.
