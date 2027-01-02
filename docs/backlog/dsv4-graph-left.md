# What the V4 graph slice still owes

2026-08-10.

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** nothing

Both layer tiers and the ratio-0 emit are done on the CPU
(`docs/models/deepseek-v4.md` § "The ratio-0 layer emit", "The compressed tiers
in the emit" and "Buffers and rewind"; `docs/models/deepseek-v4-prefill.md`;
`docs/models/deepseek-v4-oracle.md`). What is left:

- **The shipped V4-Flash file's numbers.** It runs on the CPU since 2026-11-16
  and generated coherent text for two prompts (§
  [`dsv4-real-file-on-cpu`](dsv4-real-file-on-cpu.md)), but no oracle has
  checked a number it computes: llama.cpp cannot load it on this machine. The
  comparison is [deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) S8.
- **The LID cache's width under the KV formats.** The compressed caches take the
  raw cache's format (`check_attention` demands one dtype across segments). No
  quantized KV format has been run on a V4 file (§ the rotation bullet below).
- **Vulkan compressed layers.** A `deepseek4` compressed layer on Vulkan is
  refused by name (`refuse_dsv4_compressed_on_gpu` /
  `gpu_synthetic_deepseek4_refuses_a_compressed_layer_on_vulkan`; Metal already
  implements compressed layers, but no test runs one there). Nothing in the
  `deepseek4` compressed tier has run on Vulkan, and no GPU-vs-CPU test of the
  whole tier exists. Batched prefill is the CPU's only
  (`docs/models/deepseek-v4-prefill.md`), and a multi-row ratio-0 V4 graph (the
  hyper-connection ops, `Op::GatherI32`, the sinks attention at `rows > 1`) has
  never run on Vulkan, so lifting it there needs a GPU-vs-CPU test of the
  chunked graph too. The V4 gate never consults `moe_batched_ok`, and the other
  backends' batched expert path needs `MOE_MMQ_DTYPES` banks, which the
  synthetic file's f32 banks are not (`docs/models/deepseek-v4-prefill.md`, §
  "Batched prefill"), so a GPU chunked-graph test on that file needs banks of
  such a dtype. [deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) S9.
- **Chunked and one-position prefill on the real file, not checked.** The
  difference on int8-path expert banks is recorded, not a defect
  (`docs/models/deepseek-v4-prefill.md`, § "Batched prefill", "Quantized expert
  banks"). The shipped V4-Flash file's routed banks are all Q2_K, which stays on
  f32 activations at any row count, so it should not reach that file's experts.
  Not checked on the real file itself: a long prompt there at `INFR_UBATCH=1`
  against the default (§ [`dsv4-real-file-on-cpu`](dsv4-real-file-on-cpu.md): a
  5-token prompt alone takes 16 s).
- **Quantized KV caches round differently from llama.cpp's.** At a quantized
  `type_k` with a head width divisible by 64 (q8_0, q4_0 on V4-Flash's 512),
  llama.cpp's `llama_kv_cache` rotates q, the raw row, the compressed row and
  the attention output by a Hadamard matrix (`attn_rot_k`); infr quantizes the
  unrotated rows. Exact at f16 (neither cache is rotated there), equal in exact
  arithmetic otherwise, but the quantization error differs. To measure: the
  `hca` oracle case at `INFR_KV_TYPE_K=q8_0` against llama.cpp at
  `--cache-type-k q8_0`, which needs a fixture head width divisible by 64 (the
  oracle fixture's is 48). Not attempted.
- **One sequence per session.** `build_dsv4_comp_plan` refuses a ubatch of
  several sequences (as the reference does for one stream) and ports none of the
  rollback (`n_rs_seq`) planes, so a V4 session cannot roll back a speculative
  draft; it re-prefills instead. Parallel serving forks one session per slot,
  which this covers. A multi-stream graph would need per-sequence ring and cache
  offsets and the per-sequence block padding.
- **The rings round-trip through the CPU interpreter's store every step.** A
  ring is an f32 Input mutated by `Op::Copy`, so the interpreter loads it whole
  and writes it back after each graph (`infr_core::exec::writes_back`): 512 KiB
  per HCA layer at V4-Flash's head width, both ways, per token. Not measured
  against the rest of a V4 decode step. A CSA layer has two rings (8 rows of
  1024 and of 256 f32 on V4-Flash, kv and score), a far smaller round trip.
- **Per-step inputs are allocated per step.** `upload_step_i32` allocates and
  uploads one small staging buffer per V4 compressor input per graph; a decode
  that kept them across steps would save the allocations. Not measured.
