# Support everything the Prism llama.cpp fork supports for Bonsai

2026-12-06.

Owner request.

**Kind:** new formats and model support; queued after
[`tunable-shape-cells-behind`](tunable-shape-cells-behind.md) slice 3.
Reference: the fork at `ref/llama.cpp-bonsai` (branch `prism`, `ba8becb` on
2026-12-06), built for CPU (`build/`) and Vulkan (outside the tree; see
`docs/models/bonsai.md`). **What was built is `docs/models/bonsai.md`** (phase
28 of the plans, last present at `90540239`), which lists what the fork adds;
its slices S1 to S5 are done, S6 is
[pq2_0m-kv-cache](../plan/pq2_0m-kv-cache.md), S7 is in
[`kv-hadamard-rotation`](kv-hadamard-rotation.md) and
[`bonsai-mtp-head`](bonsai-mtp-head.md).

- **Formats infr does not recognise at all** (no `DType` in `infr_core::tensor`,
  no mapping in `infr-gguf`'s type table): the KV-only `PQ2_0M` (145). A file in
  it is refused on load.
- **`prism.hadamard`** (`docs/models/bonsai.md`, S2a and S2b):
  - **Metal never ran it.** `hadamard_f32` (`elementwise_norms.metal`) has not
    been run; macOS CI compiles the library. No Metal run of a Bonsai 2 model,
    or of `Op::Hadamard` against the CPU, exists. It still declares the 16 KiB
    widest-block array at every block.
  - **Fusing the transform into the op that writes the activation** is not
    tried, and the decode loss it would win back (6 to 8% on the RX 7900 XTX
    when first built) has not been re-measured since the kernels changed
    (`docs/models/bonsai.md`, "What the transform still costs, and its
    kernels").
  - **Refused, not wired:** every arch but `qwen35` (the fork also allows
    `llama`, `qwen3`, `qwen3moe`, `qwen35moe`, `qwen3next`, `gemma4`), folded
    expert weights (`*_exps`, `*_shexp`: `ffn_down_exps` reads an activation
    inside `Op::MoeFfn`), the MTP draft head, and the MTP head of a folded model
    (`load_mtp_head`).
  - **`gdn_v_grouped` with more than one value head per key head** is tested
    only on a synthetic model; no real file with it was run.
- **DeltaNet q/k normalization:** follow the fork if the difference shows in the
  output (orchestrator, 2026-12-24). The one measurement, and why it is not
  settled, are in `docs/models/bonsai.md`, "DeltaNet q/k normalization".
- **Each format needs:** the `DType` and GGUF mapping, `dequant_block`, its
  `decode_spec`, a CPU kernel (AVX-512 VNNI, AVX2, NEON, scalar oracle), Vulkan
  and Metal kernels, and a tolerance row on a real model compared with the
  fork's logits. Follow how `Q2_0` was wired in.
- **Beyond formats:** inventory every Bonsai-specific change the fork makes over
  upstream (architectures, GGUF metadata keys, tokenizer or chat-template
  handling, sampling) and support each one, or record here why not.
