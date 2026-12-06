# 28 — Bonsai: everything the Prism fork runs

**Status:** in progress: S1 and S2a done. Owner's priority, after
`B-TUNABLE-KERNEL-SHAPES` (see `../backlog.md`, "Priority queue"). Closes
`B-BONSAI-FULL-SUPPORT`; the speed work that follows is `B-BONSAI-CPU-OPT` and
`B-BONSAI-GPU-OPT`.

The reference is the Prism ML fork at `ref/llama.cpp-bonsai` (branch `prism`,
`ba8becb`, a shallow clone), built on the Windows box for CPU
(`ref/llama.cpp-bonsai/build/bin/Release`) and Vulkan (outside the tree: the
fork's shader generator overruns Windows' 260-character path limit inside it).
What the fork adds was read from its source on 2026-12-06; nothing below has
been run against a real Bonsai 2 file yet.

## What the fork has that infr does not

- **Weight formats:**
  - `Q1_0` (41, also upstream; 128 elements in 18 B, one sign bit each, `±d`).
  - `PQ2_0` (142; `Q2_0`'s codec on 128-element blocks, 34 B).
  - `PTQ1_0` (143; base-3 trits on 128-element blocks, 28 B, scale at the tail).
  - `PQ1_0` (144; `Q1_0`'s codec on 64-element blocks, 10 B, for input widths
    that are a multiple of 64 but not 128).
  - Layouts are in the fork's `ggml/src/ggml-common.h`, dequants in
    `ggml/src/ggml-quants.c`.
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
   op, so CPU, Vulkan and Metal run it as they are. Ternary-Bonsai-2-2B `Q2_0`
   against the fork (`llama-debug --save-logits`, 13-token prompt): same top-5,
   probability cosine 0.999996 and max |Δlogit| 0.124 on the CPU, 0.999991 and
   0.134 on Vulkan (RX 7900 XTX); with the transform off, 0/5 shared. The
   synthetic folded model (`qwen35_hadamard_folded_vulkan_matches_cpu`, grouped
   `ssm_out`, `INFR_DEV=Vulkan0`) is within 5.2e-4 of the CPU. Metal was not
   run. Red checks of `qwen35_hadamard_folded_matches_unfolded_on_cpu`, each
   made by hand on a temporary edit and reverted: skipping only the `ffn_down`
   transform missed by 4.16, dropping only the `gdn_v_grouped` regrouping by
   4.65 (with 4 value heads over 2 key heads), and reversing the regrouping by
   4.90 (with 8 over 2). No other single site was tried.
3. **S2b — what S2a left.**
   - A tolerance row for Ternary-Bonsai-2-2B (`measure_gpu_tolerance` on the XTX
     and the iGPU).
   - Measure the dense transform's cost against a fast-WHT op, and build the op
     if it costs.
   - Decide the DeltaNet q/k normalization (see `B-BONSAI-FULL-SUPPORT`).
   - The arches beyond `qwen35` the fork allows, and expert / MTP folds.
4. **S3 — `PQ2_0`.**
   - `Q2_0`'s codec at 128 elements, so it shares `Q2_0`'s kernels with a
     block-size parameter rather than a copy.
   - Needs the `DType`, the GGUF mapping, `dequant_block`, `decode_spec`, the
     CPU kernel, Vulkan and Metal, and the tolerance row.
   - Name the `PQ2_0` file in `LEGACY_Q2_0_HINT` too: until then it says that
     file is not readable yet.
5. **S4 — `PTQ1_0`.** `TQ1_0`'s trit packing on 128-element blocks, with the
   scale at offset 26.
6. **S5 — `Q1_0` and `PQ1_0`,** once a 1-bit Bonsai file to test with is found.
7. **S6 — `PQ2_0M` KV cache,** as a KV data type beside f16 / q8.
8. **S7, optional and each its own decision:** MTP draft head, K-cache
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
