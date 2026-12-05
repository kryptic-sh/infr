# 28 — Bonsai: everything the Prism fork runs

**Status:** planned 2026-12-06, not started. Owner's priority, after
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
- **Legacy group-128 `Q2_0` files under id 42:** the fork detects them from the
  tensor offsets (`ggml/src/gguf.cpp`) and refuses them with a hint. infr checks
  neither offsets nor contiguity, so such a file most likely loads and decodes
  as garbage, silently (read, not run).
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

1. **S1 — refuse legacy `Q2_0` cleanly.** Check in `infr-gguf` that tensor
   offsets match the computed sizes, as the fork does. A legacy group-128 file
   fails with a message naming the group-64 and `PQ2_0` files. Test: a synthetic
   legacy file is refused today (red), and accepted files are unchanged.
2. **S2 — `prism.hadamard` v1 and v2** on `qwen35` (and every arch the fork
   allows that infr has).
   - The sign and Hadamard transform go on each listed weight's input, along
     with `gdn_v_grouped` and the latent tied embedding.
   - Check the `qwen35` q/k normalization against the fork's in the same slice.
   - Verified on Ternary-Bonsai-2-2B's group-64 `Q2_0` file, whose format infr
     already runs, against the fork's logits.
3. **S3 — `PQ2_0`.**
   - `Q2_0`'s codec at 128 elements, so it shares `Q2_0`'s kernels with a
     block-size parameter rather than a copy.
   - Needs the `DType`, the GGUF mapping, `dequant_block`, `decode_spec`, the
     CPU kernel, Vulkan and Metal, and the tolerance row.
4. **S4 — `PTQ1_0`.** `TQ1_0`'s trit packing on 128-element blocks, with the
   scale at offset 26.
5. **S5 — `Q1_0` and `PQ1_0`,** once a 1-bit Bonsai file to test with is found.
6. **S6 — `PQ2_0M` KV cache,** as a KV data type beside f16 / q8.
7. **S7, optional and each its own decision:** MTP draft head, K-cache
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
