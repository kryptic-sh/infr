# Support everything the Prism llama.cpp fork supports for Bonsai

2026-12-06.

Owner request.

**Kind:** new formats and model support; queued after
[`tunable-shape-cells-behind`](tunable-shape-cells-behind.md) slice 3.
Reference: the fork at `ref/llama.cpp-bonsai` (branch `prism`, `ba8becb` on
2026-12-06), built for CPU (`build/`) and Vulkan (outside the tree; see
`docs/models/bonsai.md`). **What was built is `docs/models/bonsai.md`** (phase
28 of the plans, last present at `90540239`), which lists what the fork adds;
its slices S1 to S5 are done, S6 is plan 38, S7 is in
[`bonsai-fork-extras`](bonsai-fork-extras.md).

- **Formats infr does not recognise at all** (no `DType` in `infr_core::tensor`,
  no mapping in `infr-gguf`'s type table, read 2026-12-06): the KV-only `PQ2_0M`
  (145). A file in it is refused on load.
- **`prism.hadamard` beyond S2b** (`docs/models/bonsai.md`) (S2a and S2b run it
  on `qwen35`, with tolerance rows for Ternary-Bonsai-2-2B and the
  `Op::Hadamard` butterfly):
  - **Metal never ran it.** `hadamard_f32` (`elementwise_norms.metal`) was
    written beside the Vulkan kernel and not compiled or run on this Windows
    box; macOS CI compiles the library. No Metal run of a Bonsai 2 model, or of
    `Op::Hadamard` against the CPU, exists.
  - **Decode still loses 6-8% to the transform** on the RX 7900 XTX: tg128 385.7
    t/s with `Op::Hadamard` against 418.7 with the transform removed (wrong
    output), and 295.6 against 314.1 at depth 16384; prefill is within 1-4%
    (`docs/models/bonsai.md`, S2b, has the table). Each folded input is one more
    dispatch (up to one per `Site` per layer, plus the head's and the
    embedding's inverse). Fusing the signs and butterfly into the op that writes
    the activation (the RMSNorm before `attn_*`/`ffn_*`, the gated activation
    before `ffn_down`) would remove them; not tried.
  - **`Op::Hadamard`'s kernels reserve the widest block's shared memory at every
    block above 128.** `hadamard.comp` has a narrow build for blocks up to 128
    (EXL3's) that holds only 128 floats; every wider block, the Bonsai 2 files'
    512 among them, takes the build that declares a `HADAMARD_MAX_BLOCK` f32
    array (16 KiB, and a workgroup of it takes one block, so the array is sized
    for the widest block whatever the block is), where 512 needs 2 KiB.
    `hadamard_f32` (Metal) still declares that array at every block. A build or
    array sized per block (a specialization constant on Vulkan, a function
    constant on Metal) would let more workgroups share a compute unit, which may
    recover part of the decode loss above. Unmeasured.
  - **`gdn_v_grouped` regrouping is one `Op::CopyStrided` per key head per value
    head of a group** (`HadamardOps::forward_grouped`), so `nk·rep` ops per
    DeltaNet layer (48 on a 48-value-head, 16-key-head model). Not measured; a
    single permute op (or folding it into `Op::Hadamard` as an input
    permutation) is the fix if it shows.
  - **Refused, not wired:** every arch but `qwen35` (the fork also allows
    `llama`, `qwen3`, `qwen3moe`, `qwen35moe`, `qwen3next`, `gemma4`), folded
    expert weights (`*_exps`, `*_shexp`: `ffn_down_exps` reads an activation
    inside `Op::MoeFfn`), the MTP draft head, and the MTP head of a folded model
    (`load_mtp_head`).
  - **`gdn_v_grouped` with more than one value head per key head** is tested
    only on a synthetic model; no real file with it was run.
  - **DeltaNet q/k normalization: needs a decision.** The fork keeps
    `x / max(‖x‖, eps)` (`ggml_l2_norm`, `src/models/qwen35.cpp`); infr and
    upstream compute `x / sqrt(‖x‖² + eps)`. On Ternary-Bonsai-2-2B (CPU, the
    13-token fork dump) swapping infr's CPU to the fork's form moved the top
    logit by 0.013 and left the fork gap where it was (max |Δlogit| 0.124 →
    0.131, probability cosine 0.9999959 → 0.9999960). Matching it means a gated
    flag through `Op::DeltaNet` on all three backends for no measured gain; not
    done.
- **Each format needs:** the `DType` and GGUF mapping, `dequant_block`, its
  `decode_spec`, a CPU kernel (AVX-512 VNNI, AVX2, NEON, scalar oracle), Vulkan
  and Metal kernels, and a tolerance row on a real model compared with the
  fork's logits. Follow how `Q2_0` was wired in.
- **Beyond formats:** inventory every Bonsai-specific change the fork makes over
  upstream (architectures, GGUF metadata keys, tokenizer or chat-template
  handling, sampling) and support each one, or record here why not.
