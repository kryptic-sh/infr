# 28 — Bonsai: everything the Prism fork runs

**Status:** in progress: S1, S2a, S2b, S3, S4, S5 and S6 done (S6's tolerance
rows wait on plan 23). Owner's priority, after `B-TUNABLE-KERNEL-SHAPES` (see
`../backlog.md`, "Priority queue"). Closes `B-BONSAI-FULL-SUPPORT`; the speed
work that follows is `B-BONSAI-CPU-OPT` and `B-BONSAI-GPU-OPT`.

The reference is the Prism ML fork at `ref/llama.cpp-bonsai` (branch `prism`,
`ba8becb`, a shallow clone), built on the Windows box for CPU
(`ref/llama.cpp-bonsai/build/bin/Release`) and Vulkan (outside the tree: the
fork's shader generator overruns Windows' 260-character path limit inside it).
What the fork adds was read from its source on 2026-12-06; nothing below has
been run against a real Bonsai 2 file yet.

## What the fork has that infr does not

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
    `high`.

The models: Ternary Bonsai 2 (2B, 4B, 9B, 27B) on `qwen35`, shipped as `PTQ1_0`,
`PQ2_0` and group-64 `Q2_0`; the older Ternary Bonsai line (`Q2_0_g64`, already
supported); a 1-bit Bonsai line on `Q1_0` / `PQ1_0` (inferred, not confirmed
from the fork's docs).

## Slices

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
     `docs/gpu-tolerance.md`, "The table", has the figures.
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

4. **S2c — the rest of `prism.hadamard`.** The arches beyond `qwen35` the fork
   allows, and folded expert and MTP weights; each refused today. What decode
   still loses to the floor above, and the DeltaNet q/k normalization decision,
   are in `B-BONSAI-FULL-SUPPORT`.
5. **S3 — `PQ2_0`. Done.** `DType::Pq2_0` (ggml type id 142) runs on `Q2_0`'s
   code with the block size as a parameter: `dequant_block`, the CPU int8 kernel
   `vec_dot_q2_0_batch::<CAP, QK>` (VNNI and AVX2 bit-identical to the scalar
   oracle at both sizes, in `kernels::tier_tests` too), the Vulkan decode in
   `native_decode.glsl` at `Q2_0_QK = 128` (dense GEMV, multi-row GEMV, coopmat
   GEMM, the id / multi-slot / paged expert GEMVs and the embedding gather), and
   Metal's `DEC16_Q2_0_CODEC` (GEMV, row-tiled and cooperative GEMMs, embedding
   gather; compile- and run-checked by Metal CI only). The int8 Vulkan tiers
   `Q2_0` has do not take it yet (`B-BONSAI-GPU-OPT`).
   `pq2_0_real_blocks_match_the_prism_fork` holds ten blocks of
   Ternary-Bonsai-2-2B-PQ2_0 to the fork's own `to_float`, bit for bit. Against
   the fork's logits on a 13-token prompt (`llama-debug --save-logits`, "The
   quick brown fox jumps over the lazy dog because it wanted to"): same top-5 on
   both, probability cosine 0.99990 and max |Δlogit| 0.115 on the CPU (fork
   CPU), 0.99990 and 0.094 on Vulkan (RX 7900 XTX, fork Vulkan; 0.99995 and
   0.101 against the fork's CPU). The legacy `Q2_0` hint names the `PQ2_0` file
   as loadable. A Float tolerance row (`Ternary-Bonsai-2-2B-PQ2_0.gguf`,
   measured on both GPUs here; no Int8 row, since no int8 tier takes the format)
   and `gpu_seam_tolerance_bonsai2_pq2_0`, which passes on both GPUs, its greedy
   check included (on the RX 7900 XTX once S2b's greedy-check fix landed).
6. **S4 — `PTQ1_0`. Done.** `DType::Ptq1_0` (ggml type id 143) runs on `TQ1_0`'s
   code with the block size as a parameter: `dequant_block`, the CPU row
   expansion `tq1_0_expand_row::<QK>`, the Vulkan decode in `native_decode.glsl`
   at `TQ1_0_QK = 128` (dense GEMV, coopmat GEMM, the id / multi-slot / paged
   expert GEMVs and the embedding gather; `TQ1_0` has no multi-row GEMV or int8
   tier, so neither has `PTQ1_0`), and Metal's `DEC16_TQ1_0_CODEC` (GEMV,
   row-tiled and cooperative GEMMs, embedding gather; compile- and run-checked
   by Metal CI only). The CPU dot is new, `vec_dot_ptq1_0_batch`, on the
   32-element int8 activation as the fork pairs it with `Q8_0`; scalar only, as
   `TQ1_0`'s are. `ptq1_0_real_blocks_match_the_prism_fork` holds ten blocks of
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
   weights are the same, and so were both GPUs' worst values) and
   `gpu_seam_tolerance_bonsai2_ptq1_0`, which passes on both GPUs, its greedy
   check included (on the RX 7900 XTX once S2b's greedy-check fix landed).
7. **S5 — `Q1_0` and `PQ1_0`. Done.** `DType::Q1_0` (ggml type id 41, one sign
   bit per weight on 128-element blocks, as upstream) and `DType::Pq1_0` (144,
   the same codec on 64-element blocks) share one code path with the block size
   as a parameter: `dequant_block`, the CPU kernel `vec_dot_q1_0_batch::<QK>` on
   the 32-element int8 activation (as the fork pairs both with `Q8_0`; scalar,
   its dot shared with `PTQ1_0`'s), the Vulkan decode `FMT_Q1_0` in
   `native_decode.glsl` at `Q1_0_QK` 128 and 64 (dense GEMV, coopmat GEMM, the
   id / multi-slot / paged expert GEMVs and the embedding gather; no multi-row
   GEMV or int8 tier) and Metal's `DEC16_Q1_0_CODEC` (compile- and run-checked
   by Metal CI only). `q1_0_real_blocks_match_the_prism_fork` holds ten blocks
   of `prism-ml/Bonsai-1.7B-gguf`'s `Bonsai-1.7B-Q1_0.gguf` to the fork's
   `to_float`, bit for bit; **no real `PQ1_0` file was tested**:
   `pq1_0_synthetic_blocks_match_the_prism_fork` holds synthetic blocks to the
   fork's dequant, and it has no model or tolerance row. The model is `qwen3`
   with YaRN rope scaling (factor 4, original context 8192), which infr did not
   apply then (`B-ROPE-SCALING`; it now refuses the file at load): against the
   fork's logits on the S3 prompt, probability cosine 0.99827 and max |Δlogit|
   0.689 on the CPU (fork CPU), 0.99779 and 0.645 on Vulkan (RX 7900 XTX, fork
   Vulkan); against the fork run with `--rope-scaling none`, 0.99989 and 0.180
   on the CPU, 0.99987 and 0.112 on Vulkan. Same top-5 ids everywhere. Its Float
   tolerance row holds the GPU to infr's own CPU (worst KL 3.543e-6, RX 7900
   XTX), so it does not cover the YaRN gap; `B-ROPE-SCALING`'s YaRN slice
   re-measures it.
8. **S6 — `PQ2_0M` KV cache. Done, but for its tolerance rows.**
   `DType::Pq2_0m`, `kv.type_k` / `kv.type_v` = `"pq2_0m"`, on the CPU
   (`kvquant`) and Vulkan (`quant_kv.comp` and the `dequant_kv_f16` prepass,
   under `FMT_PQ2_0M`); Metal and DeepSeek models refuse it.
   - **The codec is the fork's, bit for bit.** `quantize_row_pq2_0m_ref`
     (`roundf`, `d = (max - min) / 3`) and its `to_float` were run through the
     fork's `ggml-base.dll` with ctypes: `ggml_quantize_chunk(145, ..)` for the
     blocks, and `ggml_get_type_traits(145)->to_float` on each block with its
     codes set to 0, 1, 2 and 3 in turn for the levels. The inputs were
     synthetic blocks (halfway points, a tiny range, signed zeros) and rows 1000
     and 2000 of Qwen3-0.6B-Q8_0's `token_embd`; the outputs are pasted into
     `kvquant`'s unit test and `pq2_0m_matches_the_bonsai_fork_on_real_values`.
   - **The attention rotation.** The fork, like upstream llama.cpp, rotates
     every quantized KV side by an orthonormal Sylvester Hadamard matrix when
     the head width is a multiple of 64 (`attn_rot_k` / `attn_rot_v`,
     `llama-kv-cache.cpp`; `build_attn`, `llama-graph.cpp`). infr does it for a
     session that names pq2_0m (`infr_llama::seam::attn_rot`, one `Op::Hadamard`
     per site), per layer: the fork keeps a sliding-window model's window and
     full layers in two caches (`llama-kv-cache-iswa.cpp`) and rotates each at
     its own head width, gemma4's at 256 and 512, gating both on the first
     layer's width (`hparams.n_embd_head_k()`, `il = 0`). A turbo side beside a
     pq2_0m one is not rotated, TurboQuant having its own rotation and no
     reference here. Which layers rotate at which width is held by
     `pq2_0m_rotates_each_layer_at_its_own_head_width`, which reads the
     rotations off the graphs the CPU compiles for a synthetic gemma4 (two
     widths, KV-sharing layers, an untileable first or later width) over a
     chunked prefill and a decode step; it goes red with the rotation off, or on
     only the window or only the full layers.

     No end-to-end check on gemma-4-E2B `Q4_K_M` can tell those apart. KL of the
     next-token distribution from the fork's f16 row, infr on the CPU:

     | infr's rotation                  |      KL |
     | -------------------------------- | ------: |
     | on, every layer at its own width | 2.97e-3 |
     | off                              | 4.10e-3 |
     | window layers only (256)         | 2.73e-3 |
     | full layers only (512)           | 3.22e-3 |
     | the fork's pq2_0m, rotation on   | 5.00e-2 |
     | the fork's pq2_0m, rotation off  | 1.28e-2 |

     infr's rows all sit nearer the f16 row than either of the fork's, and
     infr's rotated row sits far from the fork's rotated one, so on this model
     infr cannot be held to the fork's pq2_0m row; why the fork's sits that far
     from its f16 row is not known. The model's test
     (`pq2_0m_kv_prefill_with_two_head_widths_stays_near_f16_on_{cpu,vulkan}`)
     holds infr's row no further from the f16 row than the nearer of the fork's
     two, plus four times infr's f16 distance from the fork. That catches a
     rotation that breaks attention (Q unrotated against a rotated K measured KL
     6.18), not a missing one. A rotated K stays f32 from the projection to the
     cache write (`QkNorm`, split-half `Rope`, the f32 transform), as the fork's
     does: written from the f16 scratch on Vulkan it sat 1.39e-3 from the fork
     on Ternary-Bonsai-2-2B instead of 5.87e-4. A rotated Q stays f32 the same
     way and is rounded to the f16 scratch once, after the transform, where the
     fused f16 `QkNormRope` store would round it before the transform and again
     after it. Fork CPU dumps of a 1258-token prompt (KL of the next-token
     distribution from the same build's f16 cache; `LLAMA_ATTN_ROT_DISABLE=1`
     for "off"):

     | Model                      | pq2_0m, rotation on | pq2_0m, off |
     | -------------------------- | ------------------: | ----------: |
     | Ternary-Bonsai-2-2B `Q2_0` |             5.52e-4 |     2.36e-2 |
     | Qwen3.5-0.8B `Q4_K_M`      |               0.201 |       1.046 |
     | Qwen3-0.6B `Q8_0`          |                9.48 |       20.76 |

     Qwen3-0.6B's output is garbled with a pq2_0m K cache either way, so the K
     side is tested on Ternary-Bonsai-2-2B (`cpu_kv_pq2_0m_coherent`, 88 of 89
     rows) and Qwen3-0.6B keeps the V side only (`B-PQ2_0M-QWEN3-K`).

   - **Against the fork** (`pq2_0m_kv_prefill_tracks_the_fork_on_{cpu,vulkan}`,
     the fork's dumps in `INFR_PQ2_0M_FORK_DUMPS`): infr's pq2_0m row may sit
     twice the fork's own f16-to-pq2_0m KL from the fork's pq2_0m row, plus four
     times infr's f16 distance from the fork. KL from the fork's row:

     | Model                      |     CPU | RX 7900 XTX | iGPU (RDNA2) | ceiling |
     | -------------------------- | ------: | ----------: | -----------: | ------: |
     | Ternary-Bonsai-2-2B `Q2_0` | 6.07e-4 |     5.87e-4 |      1.16e-4 | 1.11e-3 |
     | Qwen3.5-0.8B `Q4_K_M`      |   0.196 |       0.075 |        0.921 |   0.404 |

     With the rotation turned off in infr the CPU measures 1.84e-2 and 0.616.
     The test runs on Ternary-Bonsai-2-2B only (the owner, 2026-12-06): on
     Qwen3.5-0.8B the iGPU fails the ceiling while a last-bit change before the
     cache write moves the CPU's own row about as far (`B-PQ2_0M-BOUNDS`).

   - **Two backends at the same pq2_0m cache.** Op for op they agree:
     `pq2_0m_rotated_attention_vulkan_tracks_cpu` writes the CPU's V bytes on
     both GPUs, and K codes within a bound (K comes from each backend's own norm
     and RoPE: one block's `m` one f16 ulp apart, in 256256 elements), and
     attends within 1.1e-3 of the CPU, in one prefill, a chunked prefill and a
     one-row decode over a 1001-row cache. Whole models do not, since their
     inputs to the write differ in the last bits between backends: the KvPq2_0m
     tolerance runs put Vulkan's steady worst against the CPU at KL 0.428
     (Ternary-Bonsai-2-2B) and 1.057 (Qwen3.5-0.8B) on the RX 7900 XTX at its
     defaults, and at 8.5e-2 and 0.294 without its cooperative-matrix tier and
     on the iGPU (`B-PQ2_0M-BOUNDS`). The format's sensitivity makes those
     differences that large: scaling K and V by `1 + 2^-20` before the write
     moved the CPU's own last row by KL 4.6e-4 (Ternary-Bonsai-2-2B) and 0.375
     (Qwen3.5-0.8B) at pq2_0m, against 6.9e-7 and 1.5e-4 at f16. On Qwen3-0.6B
     with pq2_0m on V only, the same scaling gives the CPU against itself a
     worst logit cosine of 0.937 over `gpu_seam_kv_formats_track_cpu`'s
     prefixes, where Vulkan measures 0.934 (RX 7900 XTX) and 0.930 (iGPU)
     against the 0.93 floor, so the V-only check moved to Ternary-Bonsai-2-2B
     (`gpu_seam_kv_pq2_0m_v_tracks_cpu`, the 0.93 floor kept): 0.9991 on the RX
     7900 XTX and 0.9984 on the iGPU.
   - **Waits on plan 23:** KvPq2_0m's tolerance rows. The class and its
     `gpu-kv-pq2_0m-float` configuration exist with no rows; the owner decided
     on 2026-12-06 that plan 23 (per-op precision descriptors and an emulated
     CPU reference) comes before any work that measures against tolerance. What
     was measured toward the rows is in `B-PQ2_0M-BOUNDS`.
9. **S7, optional and each its own decision:** MTP draft head, K-cache
   mean-centering, and the reasoning-effort fallback in `infr serve`.

## Verification

- **Format slices:** a dequant test against blocks from a real file. The fork's
  `llama-quantize` and `test-quantize-fns` give reference values; there are no
  hash goldens.
- **Model slices:** the fork's logits on the same prompt, with the KL bound
  stated.
- **GPU paths:** a `gpu_tolerance` row on the XTX and the Raphael iGPU here.
  Metal is verified by CI.
- **Each format's first kernel is correct before it is fast.** Speed work
  follows in `B-BONSAI-CPU-OPT` / `B-BONSAI-GPU-OPT`, measured against the
  fork's CPU and Vulkan builds.
