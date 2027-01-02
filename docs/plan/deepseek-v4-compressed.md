# DeepSeek V4: the real file and the GPU backends, then performance

**Status:** S0 to S7 are done on the CPU, and Metal implements the compressed
layers with no whole-model check. S8 (the real file) and S9 (Vulkan) are not
started; the performance list is partly done.

What is left of `deepseek4`. Every V4 layer tier (ratio 0, 128 HCA, 4 CSA with
the lightning indexer) generates on the CPU backend under either routing, and
matches llama.cpp at `5676dfbe0` on synthetic files; batched and layer-major
prefill are built on the CPU. All of that, with what breaking it showed, is
`docs/models/deepseek-v4.md`, with `docs/models/deepseek-v4-oracle.md` and
`docs/models/deepseek-v4-prefill.md`; the measurements are in
`docs/perf/cpu.md`. This plan holds what is not built, in build order.
Statements marked **[U]** are unknown. Cite functions, not lines: the reference
files move.

## 1. Slices

Every slice leaves the ratio-0, hash, `deepseek2` and `deepseek32` tests
unchanged.

| #   | Slice                                                                                                                                                                                                                                            | Verification that can fail                                                                                  |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| S8  | Real-file CPU oracle against llama.cpp. Delivers: the shipped V4-Flash file's numbers checked, which no oracle has done yet ([`dsv4-graph-left`](../backlog/dsv4-graph-left.md), [`dsv4-real-file-on-cpu`](../backlog/dsv4-real-file-on-cpu.md)) | `cpu_prefill_matches_llama_debug_dump` on V4-Flash, one prompt under 100 tokens and one over 300 (HCA live) |
| S9  | The compressed layers on Vulkan (refused today), then the real file, which exceeds 24 GB and so needs the paged MoE path. Delivers: a V4 file with compressed layers on Vulkan                                                                   | synthetic GPU-vs-CPU of the whole tier and of the chunked graph; the real-file dump comparison on Vulkan    |

### S8: the real file against llama.cpp

File: `ggml-org/DeepSeek-V4-Flash-0731-GGUF` Q2_K_S, 98.6 GB (the one infr has
opened). Smaller published files exist (`unsloth` UD-IQ1_S 82.5 GB; a 60.8 GB
"Fractal" repack) whose tensor types infr may not load **[U]**. On 64 GB of RAM
infr reads it through its host weight arena, one routed expert at a time; the
decode and prefill timings are in `docs/perf/cpu.md` ("DeepSeek-V4-Flash
Q2_K_S").

**The Q2_K_S file does not load in llama.cpp on this box (2026-11-16).** Three
`llama-debug --save-logits -ngl 0` runs on the 98.6 GB file with 61.6 GB of RAM,
two of them with `--no-warmup`: the process working set reached 45 to 48 GB
within about 70 s, available memory fell under 1 GB, and none printed a loader
line or wrote a dump (one ran for an hour, one for over 20 minutes). The default
load mode maps the file and prefetches it. Not tried: `--load-mode none` and
`dio` (both read the weights into allocated memory, which cannot hold this
file), a larger page file, or a smaller file. S8 therefore needs a file that
fits in RAM (the 60.8 GB repack, if both engines load its tensor types) or
another machine; until then the real file is checked by infr alone. The 60.8 GB
"Fractal" repack is not an alternative: its repository ships patched llama.cpp
binaries, so stock llama.cpp presumably cannot read it (not tried).

The harness is `read_llama_debug_dump` and `prefill_matches_llama_debug_dump` in
`cpu_backend/llama_dump.rs` (`INFR_LLAMA_DUMP`, `INFR_LLAMA_DUMP_MODEL`,
`INFR_LLAMA_DUMP_GEN`); add a `_dsv4` wrapper as LFM3 has. The bisect tools are
in `docs/models/deepseek-v4-oracle.md` § "The synthetic llama.cpp oracle". The
`deepseek-v3` tokenizer question is closed (`deepseek_v4_tokenizes_as_llama_cpp`
holds twelve strings to `llama-tokenize`'s ids;
[`dsv4-real-file-on-cpu`](../backlog/dsv4-real-file-on-cpu.md)).

### S9: Vulkan

A compressed layer on Vulkan is refused by name in
`refuse_dsv4_compressed_on_gpu`
(`gpu_synthetic_deepseek4_refuses_a_compressed_layer_on_vulkan`). Metal admits
them (`Op::GatherI32`, `MAX_HD = 512` and `SqrtSoftplus` in `crates/infr-metal`)
and no test compares them with the CPU there, so the tier's test should run on
Metal too. `Op::GatherRows`, `Op::CompressPool`, `Op::EmbedGather` over an f32
APE table, the ring persisted by `Op::Copy` into an f32 Input and the
two-segment attention all exist on Vulkan, but no GPU-vs-CPU test of the whole
tier exists, and a multi-row ratio-0 V4 graph (hyper-connection ops,
`Op::GatherI32`, the sinks attention at `rows > 1`) has never run on Vulkan, so
batched prefill stays the CPU's. The paged MoE path takes hash routing and the
clamp since 2026-12-29 (`paged_moe_hash_routing_and_preact_clamp_parity`), and
`deepseek41`, which shares much of the graph, runs on Vulkan against the CPU
(`synthetic_deepseek41_vulkan_matches_cpu`). Lifting the refusal needs a
GPU-vs-CPU test of the tier and of the chunked graph first
([`dsv4-graph-left`](../backlog/dsv4-graph-left.md)).

## 2. Performance, after correctness

Measure against `llama-bench` (CPU and Vulkan builds) on the same file; accuracy
rules first (bit-identical output, or within the tolerance rows). In order:

1. The CPU attention: each KV row is read once per group of query heads since
   `a6e7851a7` (1.17 to 1.58 times on `dsv4_cpu_op_bench`). What is not measured
   is [`dsv4-cpu-attention-rereads`](../backlog/dsv4-cpu-attention-rereads.md).
2. The paged MoE path on the real file (S9), then
   [`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md).
3. The sinks and compressed attention tiers on Vulkan, gathering the CSA top-k
   at long context instead of masking: the scalar `-DCOMP` kernel attends every
   visible compressed key, so a CSA layer's cost grows with `n_visible` where
   the reference compacts to the top-k from position 2051 on
   ([`dsv4-attention-primitives`](../backlog/dsv4-attention-primitives.md);
   `docs/models/deepseek-v4.md`, "Where upstream's fused DeepSeek kernels
   live"). Test: the GPU-vs-CPU tier test of S9, then a depth sweep at 16384
   and 32768.
4. The indexer's cost per CSA layer on Vulkan (`docs/models/deepseek-v4.md`,
   "Where upstream's fused DeepSeek kernels live").
5. `CompressPool` and hyper-connection kernels
   ([`dsv4-compress-pool-op`](../backlog/dsv4-compress-pool-op.md),
   [`dsv4-hyperconnect-ops`](../backlog/dsv4-hyperconnect-ops.md)).
6. Decode replay for V4, measured first
   ([`dsv4-attention-primitives`](../backlog/dsv4-attention-primitives.md),
   [`dsv4-hash-moe-clamp`](../backlog/dsv4-hash-moe-clamp.md)).

`deepseek2` / V3: [latent-attention-prefill](latent-attention-prefill.md) has
the faster `Op::Mla` routes and their open points, and
[`deepseek-mla-occupancy-arm`](../backlog/deepseek-mla-occupancy-arm.md) the
decode arm;
[`cpu-decode-attention-depth`](../backlog/cpu-decode-attention-depth.md) on CPU
at depth. Do not reopen the activation-precision decision
(`docs/models/deepseek.md`, "Activation precision: int8 is not a DeepSeek
defect"). No `deepseek2` file is cached on the Windows box; V2-Lite has to be
converted first ([`deepseek-test-files`](../backlog/deepseek-test-files.md)).

`deepseek41` was not part of this phase and runs on CPU and Vulkan from
synthetic files; its real files (233 GB and up) are in
[`hot-models-real-file-checks`](../backlog/hot-models-real-file-checks.md).
