# Int8 on prompts of up to 16 tokens costs Gemma-3 its first tokens' accuracy

2026-12-27.

**Tag:** vulkan · accuracy · int8

On an RX 9060 XT (RADV, Mesa 26.3.1) the first tokens of gemma-3-1b `Q4_K_M` on
the gate's 12-token prompt are 2.23e-2 (KL max) from the emulated int8
reference, against a computed limit of 6.36e-3
([tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9, the strictest
bound of a mixed phase). It is one of the two causes that keep the card off the
new gate ([`rdna-mixed-phase-switch`](rdna-mixed-phase-switch.md)).

The int8 multi-row GEMV (`native_mmv_mrow_*`, prefills of 2 to 16 rows) carries
it. Its size floor `mmv_mrow.min_elems` is 0 by default, on every card. Distance
to the f32 CPU reference, `measure_gpu_tolerance` at `25e1b4a2e`, KL max / mean:

| Setting                        | first             | prefill           | prefill top-1 |
| ------------------------------ | ----------------- | ----------------- | ------------- |
| A, `min_elems = 0` (shipped)   | 2.28e-2 / 1.17e-2 | 4.95e-2 / 9.64e-3 | 7 of 9        |
| B, `min_elems = 8388608`       | 1.07e-3 / 5.78e-4 | 2.64e-3 / 1.01e-3 | 9 of 9        |
| C, `mmv_mrow.enabled = false`  | 2.67e-6 / 1.46e-6 | 2.36e-5 / 5.10e-6 | 9 of 9        |
| the CPU's int8 path, for scale | 1.62e-2 / 8.52e-3 | 2.13e-2 / 6.90e-3 | 9 of 9        |

No int8 kernel is wrong. The op tap (`tests/gpu_op_tap.rs`), which runs each op
on the emulation with the GPU's own inputs, found every int8 Linear bit-equal to
it along this prompt and the 32 tokens after it: 156 in the prefill and 3776 in
the decode (Ternary-Bonsai-2-2B `Q2_0`: 126 and 4064). The other int8 kernels
are far off on the same tokens too (KL max / mean to the f32 reference, at
`c57c20e6b`, where the shipped setting gets one top-1 more than in the table
above):

| Int8 kernel                                | first             | prefill           | prefill top-1 |
| ------------------------------------------ | ----------------- | ----------------- | ------------- |
| multi-row GEMV, 11 rows at once (shipped)  | 2.28e-2 / 1.17e-2 | 4.95e-2 / 9.64e-3 | 8 of 9        |
| multi-row GEMV, `INFR_TOL_UBATCH=8`        | 3.42e-3 / 1.92e-3 | 5.03e-2 / 1.03e-2 | 7 of 9        |
| multi-row GEMV, `INFR_TOL_UBATCH=4`        | 3.45e-3 / 1.94e-3 | 5.01e-2 / 1.03e-2 | 7 of 9        |
| one row at a time, `INFR_TOL_UBATCH=1`     | 9.36e-3 / 4.80e-3 | 2.91e-2 / 5.42e-3 | 7 of 9        |
| `mmq` tile (no multi-row GEMV, no coopmat) | 9.59e-3 / 5.07e-3 | 7.53e-2 / 1.31e-2 | 6 of 9        |

So the figures are the price of int8 activations on a short prompt.

What B and C cost: `infr bench -p P -n 0 -d 0 -r 12`, Q4_K_M, mean of the last 8
reps, two runs an arm in the order A B C C B A, t/s; the 1-minute load was 10 at
the start and 6 at the end, so differences of a few percent are not reliable:

| Model      | Prompt | A      | B      | C      |
| ---------- | ------ | ------ | ------ | ------ |
| Gemma-3-1b | 4      | 667.1  | 636.9  | 471.9  |
| Gemma-3-1b | 8      | 1060.6 | 945.5  | 676.6  |
| Gemma-3-1b | 16     | 1482.5 | 1046.3 | 962.7  |
| Qwen3-0.6B | 4      | 966.8  | 836.0  | 842.3  |
| Qwen3-0.6B | 8      | 1628.4 | 1122.2 | 1128.3 |
| Qwen3-0.6B | 16     | 2121.3 | 1920.1 | 1928.1 |
| Qwen3-8B   | 4      | 199.6  | 190.6  | 101.5  |
| Qwen3-8B   | 8      | 317.1  | 291.7  | 148.2  |
| Qwen3-8B   | 16     | 403.9  | 392.5  | 387.4  |

What is open:

1. Which small input differences flip int8 codes here, which this prompt then
   seems to amplify (not shown: the flips were not counted). The largest
   difference of any other op in the tap's prefill is the QK norm and RoPE's,
   4.8e-5 relative RMS.
2. What llama.cpp's Vulkan build does on the same token ids, against its own CPU
   f32 logits.
3. Then a floor for `min_elems`: A, B and a value between that keeps int8 for
   the large tensors of an 8B model; prompts of 4, 8 and 16 tokens at depth 0,
   4096 and 16384, on every card. The default changes only with that table.
