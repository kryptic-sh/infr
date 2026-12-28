# Bonsai: the Prism fork's formats and `prism.hadamard`

Prism ML's Bonsai models (Ternary Bonsai 2 on `qwen35`, the older Ternary Bonsai
line, a 1-bit Bonsai line) ship in weight formats and a weight contract that
infr did not run when the work started. This page records what was built for
them and how it was checked. It was written on 2026-12-15 from phase 28 of the
plans (`docs/plan/28-bonsai-support.md`, last present at `90540239`), whose text
follows as the plan wrote it; "S1" to "S7" name that plan's slices. What is
still open is in the backlog:
[`bonsai-fork-parity`](../backlog/bonsai-fork-parity.md) (the rest of
`prism.hadamard`, the plan's S2c, among it),
[`bonsai-cpu-speed`](../backlog/bonsai-cpu-speed.md) and
[`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md) (speed), and the owner
decisions on the fork's optional extras (its S7). The `PQ2_0M` KV cache (its S6)
is [`plan/38-pq2_0m-kv-cache.md`](../plan/38-pq2_0m-kv-cache.md). The tolerance
rows are in [`testing/gpu-tolerance.md`](../testing/gpu-tolerance.md), "The
table", and format coverage per backend in
[`perf/kernels.md`](../perf/kernels.md).

The reference is the Prism ML fork at `ref/llama.cpp-bonsai` (branch `prism`,
`ba8becb`, a shallow clone), built on the Windows box for CPU
(`ref/llama.cpp-bonsai/build/bin/Release`) and Vulkan (outside the tree: the
fork's shader generator overruns Windows' 260-character path limit inside it).
What the fork adds was read from its source on 2026-12-06; S1 to S5 below ran
against real Bonsai 2 files.

## What the fork adds

As the plan kept it through S5. Its "infr has none of it" under `prism.hadamard`
predates S2a, which built the contract on `qwen35` (below).

- **Weight formats:** none left (S3 to S5 added them). Layouts are in the fork's
  `ggml/src/ggml-common.h`, dequants in `ggml/src/ggml-quants.c`.
- **A KV-cache format:** `PQ2_0M` (145; `m + q·d`, 128-element blocks, 36 B),
  selected with `-ctk/-ctv pq2_0m`.
- **The `prism.hadamard` weight contract,** which Bonsai 2 files depend on.
  - The weights are stored folded (`W·D·H`). The graph applies ±1 signs and a
    block-diagonal normalized Sylvester Hadamard (`block_size`, built at load,
    not stored) to each listed weight's input.
  - Version 2 stores `token_embd` latent and ties the output head to it.
    `gdn_v_grouped` permutes the `ssm_out` input from tiled to grouped order.
  - The keys are `prism.hadamard.*`. The code is in the fork's
    `src/llama-model.cpp` (`load_hparams_hadamard`) and `src/llama-graph.cpp`.
  - Upstream llama.cpp has the same code, so it is not fork-only, but infr has
    none of it.
- **A `qwen35` normalization difference:** the fork keeps one `ggml_l2_norm`
  over the joint q/k view (`src/models/qwen35.cpp`), where upstream moved to RMS
  plus a scale. Packed-model logits depend on which one runs.
- **Optional extras:**
  - MTP draft heads (`nextn.draft_head`) and the `dspark` / `dflash` drafters.
  - `--kv-mean-center` for q4_0 K caches.
  - `--reasoning-effort-allow/-fallback`, because Bonsai 2's template raises on
    `high`. `infr serve` has no fallback: it answers a level a template raises
    on with a `400` naming the levels it takes
    ([server](../server.md#reasoning-per-request)). The template in
    Ternary-Bonsai-2-2B's GGUF reads no `reasoning_effort` (read 2026-12-27).

The models: Ternary Bonsai 2 (2B, 4B, 9B, 27B) on `qwen35`, shipped as `PTQ1_0`
(ggml type id 143, group 128), `PQ2_0` (type id 142, group 128) and group-64
`Q2_0`; the older Ternary Bonsai line (`qwen3`, `Q2_0_g64`, already supported) —
the 1.7B and the 8B files were read here, while the 4B and the
`superkaiii/Ternary-Bonsai-4B-GGUF` `TQ2_0` repack were not; a 1-bit Bonsai line
on `Q1_0` (type id 41) / `PQ1_0` (type id 144) (inferred, not confirmed from the
fork's docs). `Q2_0` is 2.25 bpw, GGML type id 42, with native in-shader dequant
and dp4a mmq on the GPU (numbers in [`perf/results.md`](../perf/results.md)).
Model refs: Ternary-Bonsai 2 `prism-ml/Ternary-Bonsai-2-2B-gguf:Q2_0` / `:PQ2_0`
/ `:PTQ1_0`; Bonsai-1.7B `prism-ml/Bonsai-1.7B-gguf` (`qwen3`, YaRN rope scaling
applied).

## As built: S1 to S5 (2026-12-06 and 2026-12-07)

Each slice follows the model-port recipe: CPU reference first, compared with the
fork's logits on the same input, then Vulkan and Metal through the seam with a
tolerance row. A new format lands with a scalar oracle, SIMD tiers held
bit-identical to it, and a dequant test against the fork's dequant on real
blocks.

1. **S1 — refuse legacy `Q2_0` cleanly. Done.** `Gguf::open` checks tensor
   offsets against the computed sizes by gguf.cpp's rule
   (`check_tensor_layout`), and names the legacy group-128 layout and the
   `Q2_0_g64` file to use instead when it explains the mismatch. In the local
   model store, `Ternary-Bonsai-27B-Q2_0.gguf` is such a file and is now
   refused; every file that opened before still opens.
2. **S2a — `prism.hadamard` v1 and v2 on `qwen35`. Done.** `crate::hadamard`
   parses and checks the metadata; the seam's graph transforms each folded
   weight's input (signs, then the ±1 matrix as a dense `Op::Linear` over
   block-wide rows, as the fork does), regroups `ssm_out`'s value heads for
   `gdn_v_grouped`, and inverts the latent embedding after the lookup. No new
   op, so CPU, Vulkan and Metal ran it as they were (S2b replaced the dense
   matmul with `Op::Hadamard`). Ternary-Bonsai-2-2B `Q2_0` against the fork
   (`llama-debug --save-logits`, 13-token prompt): same top-5, probability
   cosine 0.999996 and max |Δlogit| 0.124 on the CPU, 0.999991 and 0.134 on
   Vulkan (RX 7900 XTX); with the transform off, 0/5 shared. The synthetic
   folded model (`qwen35_hadamard_folded_vulkan_matches_cpu`, grouped `ssm_out`,
   `INFR_DEV=Vulkan0`) is within 5.2e-4 of the CPU. Metal was not run. Red
   checks of `qwen35_hadamard_folded_matches_unfolded_on_cpu`, each made by hand
   on a temporary edit and reverted: skipping only the `ffn_down` transform
   missed by 4.16, dropping only the `gdn_v_grouped` regrouping by 4.65 (with 4
   value heads over 2 key heads), and reversing the regrouping by 4.90 (with 8
   over 2). No other single site was tried.
3. **S2b — the tolerance rows and the transform's cost. Done.**
   - `TABLE` has Float, Int8 and KvQ8 rows for `Ternary-Bonsai-2-2B-Q2_0.gguf`
     (`gpu_seam_tolerance_bonsai2`), measured on the RX 7900 XTX (at its
     defaults and with `INFR_NO_COOPMAT=1`) and the integrated RDNA2 GPU, with
     the transform as `Op::Hadamard`. The gate passes on the RX 7900 XTX with
     the reference cache `refresh` and on the iGPU with it `on`, and a planted
     sign flip in the GPU upload fails every configuration.
     `docs/testing/gpu-tolerance.md`, "The table", has the figures.
   - The gate's greedy check had refused a recurrent model's chained generation
     that ends on an end token (the step after it resumes from the
     prefill-boundary snapshot by design), so on the RX 7900 XTX it failed this
     model's gate (the `Q2_0` file here; S3 saw it on `PQ2_0` too). It now
     accepts exactly that resume, after a chained generation only
     (`only_a_chained_recurrent_stop_resumes_at_the_boundary`), and holds the
     tail row of the same generation run again with end tokens ignored to the
     per-token path's instead.
     `a_chained_generation_ended_by_an_end_token_resumes_at_the_boundary_vulkan`
     (synthetic qwen35, ignored, GPU) fails without the fix ("reused 7 of 10
     tokens and fed 3") and passes with it on the RX 7900 XTX; it skips on a
     device that does not chain.
   - The dense transform cost far more than the run-to-run spread, so it is now
     `Op::Hadamard`, the butterfly, on the CPU, Vulkan (`hadamard.comp`) and
     Metal (`hadamard_f32`), held to the dense product on the CPU
     (`hadamard_matches_the_dense_transform_on_cpu`) and to the CPU's bits on
     Vulkan (`hadamard_vulkan_is_the_cpu_bits`, both GPUs here). Metal's kernel
     was not compiled or run here; macOS CI builds it. Against the fork's logits
     (the 13-token dump) the model stays where the dense form had it: same
     top-5, probability cosine 0.9999966 and max |Δlogit| 0.127 on the CPU,
     0.9999993 and 0.126 on the RX 7900 XTX. The Int8 path moved closer to the
     CPU reference: its worst KL went from 1.7e-2 to 2.9e-3 over the three
     setups measured. RX 7900 XTX, AMD proprietary driver 2.0.353,
     `infr bench -r 3`, three rounds with the three builds alternated under
     `agent-lock perf`, medians; "skipped" is a build with the transform removed
     (wrong output, the cost floor):

     | Cell           | dense (t/s) | `Op::Hadamard` (t/s) | skipped (t/s) | op / dense | op / skipped |
     | -------------- | ----------: | -------------------: | ------------: | ---------: | -----------: |
     | pp512          |      6312.9 |              10387.4 |       10808.6 |       1.65 |         0.96 |
     | tg128          |       350.8 |                385.7 |         418.7 |       1.10 |         0.92 |
     | pp512 @ d16384 |      4836.2 |               6851.6 |        6893.4 |       1.42 |         0.99 |
     | tg128 @ d16384 |       277.7 |                295.6 |         314.1 |       1.06 |         0.94 |
4. **S3 — `PQ2_0`. Done.** `DType::Pq2_0` (ggml type id 142) runs on `Q2_0`'s
   code with the block size as a parameter: `dequant_block`, the CPU int8 kernel
   `vec_dot_q2_0_batch::<CAPPED, QK>` (VNNI and AVX2 bit-identical to the scalar
   oracle at both sizes, in `kernels::tier_tests` too), the Vulkan decode in
   `native_decode.glsl` at `Q2_0_QK = 128` (dense GEMV, multi-row GEMV, coopmat
   GEMM, the id / multi-slot / paged expert GEMVs and the embedding gather), and
   Metal's `DEC16_Q2_0_CODEC` (GEMV, row-tiled and cooperative GEMMs, embedding
   gather; compile- and run-checked by Metal CI only). It has `Q2_0`'s int8
   `dp4a` Vulkan tier since 2026-12-10 (`7af834405`, whose message records the
   gains over the float decode on the Xe1 and MX550; the six int8 shaders take
   `-DQ2_0_QK=128u`, and `mmv_mw.decode_int8@pq2_0` is on).
   `native_gemm_i8cm_pq2_0_{l,m}` has not been measured on an int8
   cooperative-matrix GPU
   ([`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md)).
   `pq2_0_real_blocks_match_the_prism_fork` holds ten blocks of
   Ternary-Bonsai-2-2B-PQ2_0 to the fork's own `to_float`, bit for bit. Against
   the fork's logits on a 13-token prompt (`llama-debug --save-logits`, "The
   quick brown fox jumps over the lazy dog because it wanted to"): same top-5 on
   both, probability cosine 0.99990 and max |Δlogit| 0.115 on the CPU (fork
   CPU), 0.99990 and 0.094 on Vulkan (RX 7900 XTX, fork Vulkan; 0.99995 and
   0.101 against the fork's CPU). The legacy `Q2_0` hint names the `PQ2_0` file
   as loadable. A Float tolerance row (`Ternary-Bonsai-2-2B-PQ2_0.gguf`,
   measured on both GPUs here; `Int8` and `KvQ8` rows came with the int8 tier)
   and `gpu_seam_tolerance_bonsai2_pq2_0`, which passes on both GPUs, its greedy
   check included (on the RX 7900 XTX once S2b's greedy-check fix landed).
5. **S4 — `PTQ1_0`. Done.** `DType::Ptq1_0` (ggml type id 143) runs on `TQ1_0`'s
   code with the block size as a parameter: `dequant_block`, the CPU row
   expansion `tq1_0_expand_row::<QK>`, the Vulkan decode in `native_decode.glsl`
   at `TQ1_0_QK = 128` (dense GEMV, coopmat GEMM, the id / multi-slot / paged
   expert GEMVs and the embedding gather; multi-row and int8 `dp4a` kernels for
   `TQ1_0` and `PTQ1_0` came later, `beb3626cb` and `9c6337076`), and Metal's
   `DEC16_TQ1_0_CODEC` (GEMV, row-tiled and cooperative GEMMs, embedding gather;
   compile- and run-checked by Metal CI only). The CPU dot is new,
   `vec_dot_ptq1_0_batch`, on the 32-element int8 activation as the fork pairs
   it with `Q8_0`; scalar only, as `TQ1_0`'s are.
   `ptq1_0_real_blocks_match_the_prism_fork` holds ten blocks of
   Ternary-Bonsai-2-2B-PTQ1_0 to the fork's own `to_float`, bit for bit; every
   quantized tensor of the file decodes (the fork's `to_float`) to the same f32
   bits as the `PQ2_0` file's, and every f32 tensor is byte-identical, since the
   checkpoint is ternary at group 128. Against the fork's logits on the S3
   prompt: the same top-5 ids on both, probability cosine 0.99959 and max
   |Δlogit| 0.097 on the CPU (fork CPU; top-1 differs there, a near tie: the top
   two ids are 0.02 apart in infr and 0.05 in the fork, in swapped order),
   0.99990 and 0.094 on Vulkan (RX 7900 XTX, fork Vulkan; 0.99971 and 0.071
   against the fork's CPU). A Float tolerance row
   (`Ternary-Bonsai-2-2B-PTQ1_0.gguf`, the `PQ2_0` row's values: the two files'
   weights are the same, and so were both GPUs' worst values; an `Int8` row
   followed on 2026-12-27) and `gpu_seam_tolerance_bonsai2_ptq1_0`, which passes
   on both GPUs, its greedy check included (on the RX 7900 XTX once S2b's
   greedy-check fix landed).
6. **S5 — `Q1_0` and `PQ1_0`. Done.** `DType::Q1_0` (ggml type id 41, one sign
   bit per weight on 128-element blocks, as upstream) and `DType::Pq1_0` (144,
   the same codec on 64-element blocks) share one code path with the block size
   as a parameter: `dequant_block`, the CPU kernel `vec_dot_q1_0_batch::<QK>` on
   the 32-element int8 activation (as the fork pairs both with `Q8_0`; scalar,
   its dot shared with `PTQ1_0`'s), the Vulkan decode `FMT_Q1_0` in
   `native_decode.glsl` at `Q1_0_QK` 128 and 64 (dense GEMV, coopmat GEMM, the
   id / multi-slot / paged expert GEMVs and the embedding gather; multi-row and
   int8 `dp4a` kernels came later, `80cec1c59` and `9c6337076`) and Metal's
   `DEC16_Q1_0_CODEC` (compile- and run-checked by Metal CI only).
   `q1_0_real_blocks_match_the_prism_fork` holds ten blocks of
   `prism-ml/Bonsai-1.7B-gguf`'s `Bonsai-1.7B-Q1_0.gguf` to the fork's
   `to_float`, bit for bit; **no real `PQ1_0` file was tested**:
   `pq1_0_synthetic_blocks_match_the_prism_fork` holds synthetic blocks to the
   fork's dequant, and it has no model or tolerance row. The model is `qwen3`
   with YaRN rope scaling (factor 4, original context 8192), which infr did not
   apply then ([`rope-scaling-left`](../backlog/rope-scaling-left.md); it now
   applies it): against the fork's logits on the S3 prompt, probability cosine
   0.99827 and max |Δlogit| 0.689 on the CPU (fork CPU), 0.99779 and 0.645 on
   Vulkan (RX 7900 XTX, fork Vulkan); against the fork run with
   `--rope-scaling none`, 0.99989 and 0.180 on the CPU, 0.99987 and 0.112 on
   Vulkan. Same top-5 ids everywhere. Its Float tolerance row holds the GPU to
   infr's own CPU (worst KL 3.543e-6, RX 7900 XTX; an `Int8` row followed on
   2026-12-27), so it does not cover the YaRN gap; the re-measure with YaRN
   applied was done 2026-12-07 and the row stands
   (`docs/testing/gpu-tolerance.md`).

### The run decode of `Q1_0` and the ternary formats (2026-12-22)

`native_decode.glsl` gives `Q1_0` / `PQ1_0`, `TQ1_0` / `PTQ1_0`, `TQ2_0` and
`MXFP4` a 32-element `dqblk`: the block's scale read once and the codes as whole
words, where they re-read the scale and a byte for every weight. The decoded
values are the same by construction. A kernel's sum over them is not `precise`,
and a driver may now factor the shared `d` out of it (an `NVFP4` run decode
moved the Raphael iGPU's output, likely for that reason, which is why that
format has none), so the kernels' outputs are a measurement. A hash of each
output of the dense, expert and paged GEMVs, the coopmat GEMM and the embedding
gather (`crates/infr-vulkan/tests/decode_output_dump.rs`), over synthetic banks
of the six formats and of `NVFP4`, was the same before and after for 66 of 66
cases on the RX 9060 XT and 66 of 66 on the Raphael iGPU (`27f4b123` against
that tree plus the decode), under AMD Windows 26.11.2. On the iGPU the GEMM
cases were forced on: they run the cooperative matrix kernels although infr
refuses that driver's f16 cooperative matrix there
([`../backends/igpu.md`](../backends/igpu.md)). The residual (`_res`) builds of
the dense GEMV were not compared.

Under RADV (2026-12-23, `0a37b7bd` against `4a09ec01`) it was also the same for
66 of 66 cases on the RX 7900 XTX and on a Raphael iGPU (Mesa 26.3.2), and on
the RX 9060 XT (Mesa 26.3.1), and
`run_decode_of_every_byte_matches_host_exactly` passes on all three. On the RX
9060 XT every phase of the `Q1_0` and `PTQ1_0` tolerance gates is within its
emulated bound, a mixed phase held against its strictest type (the record does
not say whether the figures that follow are of that type's floor or of a limit
computed from an offset): worst `kl_max` 10% of the bound for `Q1_0` and 23% for
`PTQ1_0`. The `PTQ1_0` run exits red on one stale known-defect entry, which
predates the change
([`emulation-attention-gaps`](../backlog/emulation-attention-gaps.md)).

Device time per dispatch before and after, `e179c15e` against that tree plus the
decode, `infr bench` under `INFR_PROF_OPS=1` (profiled, not a timing),
`Bonsai-1.7B` `Q1_0` and `Ternary-Bonsai-2-2B` `PTQ1_0`:

| Device       | Kernel (run)                 | Before  | After   |
| ------------ | ---------------------------- | ------- | ------- |
| RX 9060 XT   | `native_gemm_q1_0` (pp512)   | 7.4 ms  | 809 us  |
| RX 9060 XT   | `native_gemm_ptq1_0` (pp512) | 2.7 ms  | 698 us  |
| RX 9060 XT   | `native_q1_0` (tg128)        | 37.7 us | 17.1 us |
| RX 9060 XT   | `native_ptq1_0` (tg128)      | 111 us  | 27.8 us |
| Raphael iGPU | `native_q1_0` (pp512)        | 202 ms  | 98.0 ms |
| Raphael iGPU | `native_ptq1_0` (pp512)      | 422 ms  | 88.4 ms |

infr uses no cooperative matrix on the iGPU, so its prefill is the GEMV.

### What the transform still costs, and its kernels

The S2b table's `op / skipped` column is the transform's cost with
`Op::Hadamard` as first built: each folded input is one more dispatch (up to one
per `Site` per layer, plus the head's and the embedding's inverse). Fusing the
signs and butterfly into the op that writes the activation (the RMSNorm before
`attn_*` / `ffn_*`, the gated activation before `ffn_down`) would remove them;
it has not been tried. The kernels changed afterwards and the loss was not
re-measured here: `d85631f65` cut `hadamard.comp`'s shared array to 4 KiB,
`261a766f9` added the `-DQ8` builds that fuse the activation quantize into the
output store, and `6869bddd6` added the builds for blocks of 512 and 1024, gave
them `-DQ8`, and made the `gdn_v_grouped` regrouping one `Op::HadamardPerm`
instead of one `Op::CopyStrided` per key head per value head. Metal's
`hadamard_f32` still declares the `HADAMARD_MAX_BLOCK` threadgroup array (16
KiB) at every block.

### DeltaNet q/k normalization

The fork keeps `x / max(‖x‖, eps)` (`ggml_l2_norm`, `src/models/qwen35.cpp`);
infr and upstream compute `x / sqrt(‖x‖² + eps)`. On Ternary-Bonsai-2-2B (CPU,
the 13-token fork dump) swapping infr's CPU to the fork's form moved the top
logit by 0.013 and left the fork gap where it was (max |Δlogit| 0.124 to 0.131,
probability cosine 0.9999959 to 0.9999960). Matching it means a gated flag
through `Op::DeltaNet` on all three backends. Rule (orchestrator, 2026-12-24):
follow the reference if the difference shows in the output. Whether this
measurement counts as showing is not recorded, so it stays open in
[`bonsai-fork-parity`](../backlog/bonsai-fork-parity.md).

### The fork's KV rotation

llama.cpp, upstream and the fork, rotates Q and K after RoPE, V before the cache
write and the attention output after it, by an orthonormal Sylvester Hadamard
matrix (`build_attn` in `llama-graph.cpp`, with the rotation inputs `self_k_rot`
and `self_v_rot`). The fork's rule (`src/llama-kv-cache.cpp`, read 2026-12-13):
K is rotated (`attn_rot_k`) when rotation is not disabled
(`LLAMA_ATTN_ROT_DISABLE=1`, or `llama_model_set_attn_rot` setting
`model.attn_rot` false), `n_embd_head_k_all > 0`, `type_k` is quantized
(`ggml_is_quantized`) and `hparams.n_embd_head_k()` (layer `il = 0`'s width) is
a multiple of 64; V (`attn_rot_v`) likewise with `n_embd_head_v_all` and
`n_embd_head_v()`. `n_embd_head_k_all` is the head width shared by every layer
of that cache, or -1 when its layers differ, so a sliding-window model's two
caches each rotate at their own width (gemma4: 256 and 512). K's block is the
widest power of two dividing that width, from 64 up; V's is 64 (the widening is
commented out). The DeepSeek 3.2, V4, GLM-DSA and dots3 architectures also set
`attn_rot_k` when the full K head width equals the indexer head size.

So llama.cpp rotates the q8_0, q4_0, q4_1, q5_0, q5_1 and iq4_nl caches that
infr leaves unrotated
([`kv-hadamard-rotation`](../backlog/kv-hadamard-rotation.md)). The fork's CPU
build measured on 2026-12-06 (branch `xtx-win/s6-pq2_0m-kv-parked`; not re-run),
one 1258-token prompt, KL of the last row's next-token distribution from the
same build's f16 cache, both sides at the named type:

| KV   | Bonsai 2 2B, rot | Bonsai 2 2B, off | Qwen3.5-0.8B, rot | Qwen3.5-0.8B, off |
| ---- | ---------------: | ---------------: | ----------------: | ----------------: |
| q8_0 |          2.08e-6 |          1.49e-6 |           2.10e-4 |           1.89e-4 |
| q5_1 |          8.67e-6 |          5.57e-6 |           4.19e-4 |           1.92e-3 |
| q5_0 |          4.99e-6 |          3.87e-6 |           1.05e-3 |           6.42e-4 |
| q4_1 |          2.43e-5 |          1.13e-5 |           5.96e-4 |           2.69e-3 |
| q4_0 |          1.50e-5 |          3.90e-5 |           1.67e-3 |           1.78e-3 |

One row is too noisy to decide on: the differences go both ways and stay small,
unlike pq2_0m's (5.5e-4 against 2.4e-2 on Bonsai 2).

## Verification

- **Format slices:** a dequant test against blocks from a real file. The fork's
  `llama-quantize` and `test-quantize-fns` give reference values; there are no
  hash goldens.
- **Model slices:** the fork's logits on the same prompt, with the KL bound
  stated.
- **GPU paths:** a `gpu_tolerance` row on the XTX and the Raphael iGPU here.
  Metal is verified by CI.
- **Each format's first kernel is correct before it is fast.** Speed work
  follows in [`bonsai-cpu-speed`](../backlog/bonsai-cpu-speed.md) /
  [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md), measured against the
  fork's CPU and Vulkan builds.
