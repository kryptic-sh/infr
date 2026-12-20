# DeepSeek V4: prefill

This page holds the batched prefill and the layer-major prefill on the CPU for
DeepSeek V4; the reference is [deepseek-v4.md](deepseek-v4.md).

## Batched prefill (2026-11-16)

The CPU prefills a V4 prompt in chunks: every position but the last in graphs of
`INFR_UBATCH` rows (`crate::seam::ubatch_rows`, the height every model's batched
prefill uses, the default of the backend the session opened,
`PlacementPins::for_caps`), the last in the decode loop, as on every other
model. Two caps apply: no model's chunk is taller than the height its session's
sliding-window rings were sized for (below), and on a file with a CSA layer the
chunk shrinks as the context grows (`dsv4_emit::prefill_chunk_rows`, below).
Chunk boundaries need not align to blocks of either tier. `INFR_UBATCH=1` keeps
one position per graph, which is what the comparison tests use as the reference.
Decode stays one token per graph. The gate is `dsv4_emit::batched_prefill_ok`:
the CPU only, since a GPU backend refuses the compressed layers and a ratio-0 V4
graph of several rows has not run on one, and the CPU's `Op::MoeFfn` routes any
expert dtype at any row count (the other backends' batched expert path needs
`MOE_MMQ_DTYPES` banks, which the synthetic file's f32 banks are not). Since
2026-11-17 a prompt of several chunks prefills LAYER-MAJOR when the experts
stream from disk through the host arena (§ "Layer-major prefill on the CPU"
below); everywhere else the order is chunk-major as described here.

**Why a chunk's rows see exactly what one position per graph shows them.** The
emits were already written for any row count; the runner only fed one row.

- Compressed blocks: every compressor of the graph commits every block the chunk
  completes before the layer's attention runs, and the attention's segment shows
  row `t` only key `j < (pos + t + 1) / ratio` (`comp_visible`). A block
  completed by row `t` has index `(pos + t + 1) / ratio - 1`, so row `t` and
  every later row see it; an earlier row `u < t` sees at most
  `(pos + u + 1) / ratio` blocks, which excludes it. A block completed by a
  later row can therefore never be read, even though it is in the cache when the
  attention runs.
- Rings: the compressor's source is `[ring | this chunk's rows]`, so a block
  pools ring rows earlier graphs persisted and this chunk's own rows in one
  gather; the ring is written after the commit has read it, and when several of
  the chunk's rows land on one ring row the latest wins
  (`build_dsv4_comp_plan`'s persist dedup), which is what one position per graph
  leaves there.
- Indexer: `Op::LightningIndexer` scores each row over its own visible blocks
  only (`(pos + t + 1) / ratio`, the `block_ratio` S7 added) and keeps
  `top_k = min(n_visible_max, index_topk)` per row, filling a row that sees
  fewer blocks than that with indices past its visible count, which
  `Op::TopkMask` marks kept and the segment's own rule masks. A row that sees at
  most `top_k` blocks therefore keeps all of them, as one position per graph
  does with its own `min(visible, index_topk)`; a row that sees more keeps its
  own best `top_k`, the same count. The reference pads the width for the whole
  ubatch the same way (`build_lid_top_k`, `build_top_k_mask`). A row that sees
  no block yet in a chunk whose later rows do is scored over nothing and attends
  its raw window and the sink.
- Hash routing reads each row's own token id (`Op::GatherI32` over the chunk's
  ids). When the embedding is gathered on the host (a `token_embd` dtype with no
  gather kernel, such as the fixture's f32), the chunk uploads the ids into a
  buffer of their own (`PfChunk::ids`), since its main input then holds the
  embedded rows.
- The hyper-connection ops mix each row's streams alone; the model head runs on
  the last position only, in the decode loop.

**Verified** (`seam/dsv4_emit/tests/prefill.rs`), bit for bit, not to a
tolerance: on the four oracle layouts (`ratio0`, `hca`, `csa`, `mixed`, at four
streams and the oracle's indexer) and the canonical two-stream file, prompts of
70 and 300 tokens (and 520 with an HCA tier, 200 on `csa`, past where the top-k
drops blocks) prefilled at chunk heights 3, 37, 150 and the whole prompt give
the same last-position logits, the same kept blocks at every (position, layer)
row (`infr_cpu::indexer_tap`, which now numbers the ops so rows of one graph can
be told apart by layer), the same bytes in every compressed cache and ring, and
the same greedy decode after, with its logits and buffers, as one position per
graph; also with the embedding gathered in the graph (an f16 table) at
height 37. Every run also checks how it ran, through `infr_cpu::op_tap` (each
`Op::Attention`'s row count and each `Op::EmbedGather`'s table dtype): every
layer's attention at each expected graph height, and the f16 table gathered in
the graph exactly in the gathered case, so a run that fell back to one position
per graph, on any layout, cannot pass. Bit-exact because the CPU computes a row
the same way whatever the row count for every op this f32 file runs. One
position per graph through the batched prefill equals the decode loop fed one
turn per token. Session tests: an extending turn prefills only its suffix in
chunks, completing an HCA block from ring rows the turn before persisted; a turn
sharing nothing resets the rings; a prefill cancelled between chunks is not
reused, and the state the cancel leaves is asserted for each of the two
deliberately redundant guards (the session records no prompt while a turn runs;
`written_end` is raised before each chunk executes). The CPU's execute has no
abort check, so a cancel always lands between chunks; an execute that failed
part way would leave the same state.

**Quantized expert banks: chunked prefill is close, not equal.** `Op::MoeFfn` on
the CPU feeds a Q4_K, Q5_K, Q6_K or Q8_0 expert bank int8-quantized activations
once the op has two rows or more (`int8_ok = rows >= 2 && !reference`, then
`expert_acts_kind`), and f32 activations at one row; Q2_K, Q3_K and every other
bank dtype stay on f32 activations at any row count. So on a file with such
banks a chunked prefill and one position per graph differ by the int8 rounding
of the expert activations, which reaches everything downstream: the router of
the next layer, the indexer's scores (a selection at a near-tie can flip between
`INFR_UBATCH=1` and the default) and the logits. Every MoE model's CPU batched
prefill makes the same trade. `Op::Linear` is not part of it: it quantizes the
activations of a quantized weight at one row too, and its batched kernels equal
its one-row ones bit for bit on every weight dtype (below).
`quantized_banks_chunked_prefill_is_close_and_reference_is_exact` gives the
canonical file Q8_0 expert banks (`infr_testkit`'s new `Fill::Quant`) and pins
it at 300 tokens: chunked against one position per graph, max |logit diff|
1.71e-4 at the prompt's last position and 2.37e-4 at the first decoded one (held
at 1e-3), 87 of 594 indexer selections different (the canonical indexer's four
heads leave many near-ties), every chunk height bit-identical to every other
(each row is quantized alone); in reference mode (`kernels.cpu.reference`)
chunked and one-position prefill are bit-identical again, and its one-position
run equals the production one.

**The shipped file's dtypes** (`ggml-org/DeepSeek-V4-Flash-0731-GGUF` Q2_K_S,
read from the tensor-info header of its second shard, which holds every tensor;
the first holds metadata only): the routed expert banks are all Q2_K (43 each of
`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`), so they keep f32 activations
at every row count and the int8 trade above does not reach them; the shared
experts are Q8_0 (129), the routers BF16 (43; the three hash tables I32, the 40
`exp_probs_b` F32), attention 215 Q8_0 and 172 F32, the compressors 123 Q8_0
(the APE tables among them) and 41 F32, the indexers 105 Q8_0 and 21 F32, the
hyper-connections 86 Q8_0 and 172 F32, the norms F32, `token_embd` Q8_0,
`output` Q6_K, `output_hc_fn` Q8_0 and the other head tensors F32. Every Q8_0
tensor is an `Op::Linear` weight except `token_embd` and the APE tables, which
are gathered a row at a time and so cannot depend on the row count. Whether
chunked and one-position prefill are bit-identical on that file therefore rests
on Q8_0 `Op::Linear` (and the BF16 router GEMM inside `Op::MoeFfn`, which stays
on f32 activations).

**`Op::Linear` at several rows equals it at one, on every dtype (2026-11-17).**
`infr-cpu`'s `tests/linear_batch_identity.rs` runs every weight dtype (F32, F16,
BF16 and every GGUF quant infr loads) through one `Op::Linear` of R rows and R
of one row each, at R from 1 to 129 across the batched kernels' tile edges, at
widths of one block, of an odd block count off the 256 boundary and (for the
32-element formats) on it, at 1, 3, 15 and 16 outputs, with zero, one-spike,
all-negative, subnormal, wide-range and exact int8 rounding-tie rows, in the
production kernels and in reference mode: every value bit-identical, and every
one inside a bound derived from the int8 quantizer against an f64 reference.
`kernels::batch_tier_tests` checks each x86_64 tier pairing (scalar, AVX2,
AVX-512BW, VNNI) directly, so one machine covers what the others dispatch. Q5_0
was not identical: it took an f32-activation dot at one row and the int8 kernel
at several (2.6e-3 of the output's scale on ordinary rows); its one row now runs
the same int8 kernel, 2.2 to 8.8 times faster on the measured decode shapes and
slightly further from llama.cpp's logits (`docs/internals/cpu-activations.md`,
"Q5_0 at one row: int8 activations over f32"). On the synthetic file stored in
the shipped dtypes (every matmul above Q8_0, the head Q6_K, the routers BF16,
the banks Q2_K, widened so each row is whole blocks),
`shipped_dtypes_chunked_prefill_equals_one_position_per_graph` finds chunked
prefill at heights 3, 37 and the whole prompt bit-identical to one position per
graph over 200 tokens: logits, kept blocks, caches and rings, and the decode
after. Breaking a Q8_0 batch kernel's summation order, dropping its last weight
row, or rounding its activation ties to even turns that test red, as it does the
op-level one; the first two also turn `infr-cpu`'s older Q8_0 tests red, the tie
rounding only the new one (its tie rows), and an AVX2-only reorder only
`batch_tier_tests`.

**Memory per chunk.** A CSA layer's indexer scores every row of the chunk
against every block its last row sees, and its top-k mask is a bias of the same
shape: two `rows × (start + rows) / 4` f32 buffers per CSA layer per chunk. At a
fixed 1024-row chunk that is 64 MiB each at 64k context, 160 MiB at 160k and 1
GiB at 1M. `dsv4_emit::prefill_chunk_rows` shrinks the chunk until each fits
`DSV4_PREFILL_SCORE_BYTES` (64 MiB): on any V4 file with a CSA layer (V4-Flash
included; the bound depends only on the ratio) a chunk starting at 8k keeps 1024
rows, at 64k 1008, at 160k 408 and at 1M 63
(`prefill_chunk_rows_bound_the_csa_buffers` pins them, worked by hand). The CPU
executor now recycles both buffers from one CSA layer to the next within a chunk
(the indexer builds its scores in a buffer the executor's `Recycler` hands it,
and `Op::TopkMask` takes its output from the same pool) instead of mapping fresh
ones per layer. The attention's converted kept rows are at most
`min(blocks, rows × top_k)` rows of the head width in f32, twice the f16
compressed cache it reads at most (32 MiB at 64k on V4-Flash's 512-wide head, 80
MiB at 160k), not bounded further.

**The sliding-window ring caps every model's chunk.** A window layer's ring
holds `window + chunk` rows for the chunk height the session was made with
(`kv_rows_at`), but the prefill loop read `ubatch_rows` at call time, which
answers for the placement scope current then; a session made under a pinned
short chunk and extended outside that scope prefilled in taller chunks than its
ring holds, overwriting rows its own earlier rows still attend — on every model
with a window layer, before V4 too. The prefill chunk is now capped at the
session's own height when it has a window ring;
`prefill_chunk_never_outgrows_the_window_ring` (V4's window layers, a session
made at an 8-row pin and extended at the default height) is red without the cap.
The llama.cpp comparisons run on batched prefill and give the same numbers as
the one-position runs, to the last digit printed.

What breaking it on purpose showed (each alone, then reverted): a row seeing the
blocks of the chunk's last row, or only those of its first, turned the chunked
comparison, the extending-turn test, `split_prefill_equals_one_prefill`, the
selection test and the `csa`, `hca` and `mixed` oracle cases red; ring rows
persisted from the first row landing on them instead of the last turned the
plan's literal tests, both compressor definition tests, the split session test,
the chunked comparisons and the `mixed` oracle red; persisting before
compressing turned the compressor definition tests, the split session test and
the chunked comparisons red, but no oracle case (a prompt in one chunk never
reads a ring row it persisted); every row scoring the graph's widest visible
count turned the indexer definition test, the chunked comparisons, the split
session test, the selection test and the `csa` oracle red; hash routing by row
0's token and the hyper-connection pre-mix by row 0's weights turned every
chunked comparison and every oracle case red; binding the host-embedded rows as
the token ids failed every hash-routed run.

**Measured.** The batched prefill's timings, on the synthetic file and on one
V4-Flash routed-expert layer, are in [perf/cpu.md](../perf/cpu.md), "DeepSeek V4
prefill on the CPU". The gain on the synthetic file is almost all per-graph
fixed cost and predicts nothing about the real file; the MoE-layer bench is what
bears on it.

## Layer-major prefill on the CPU (2026-11-17)

**Why.** On V4-Flash a chunk of more than about 43 rows routes to most of every
layer's 256 experts, so a chunk-major prompt reads nearly all 90.9 GB of expert
banks once PER CHUNK through a 12 GB arena that keeps about 5 GB of them. The
fix is the order every streamed model already had on the GPU
(`internals/disk-streaming.md` §9): run every chunk of the prompt through layer
L before any chunk reaches L+1, so each layer's experts are read once for the
whole prompt.

**What it is.** The runner's existing layer-major walk (`spans` × `chunks` in
`generate_dense_backend`, one single-layer span graph per (layer, chunk)), now
also taken by V4 on the CPU:

- **The wide residual crosses spans.** A partial-span V4 build declares the
  widened `[rows, hc_mult * n_embd]` stream (`hcr[0]`, where it stands at every
  layer boundary) as a caller-owned Input, `DecodeHandles::hc_resid`; each chunk
  owns one (`PfChunk::wide`). The span that starts the stack widens `hidden`
  into it, every span advances it in place (the CPU writes a mutated f32 Input
  back), and no partial span runs the hyper-connection head. A whole-model build
  is unchanged: the stream stays graph scratch.
- **The compressed state needs nothing new.** Every piece of it — the raw window
  ring, both compressed caches, the rings, the indexer cache — belongs to one
  layer, and within a layer the chunks still run in ascending order, so each
  layer's state receives the same writes in the same order as chunk-major, and
  every op the same rows. A row's block visibility (`comp_visible`), the
  indexer's per-row top-k and the ring persists are per graph and unchanged.
- **When.** `seam::layer_major_prefill`'s automatic rule (on when the weights
  stream) now counts the CPU's host arena for V4 (`seam::host_layer_major`):
  when the run's own weights stream through an arena that cannot hold them and
  has slots (`Backend::host_streams`, asked about the model's bound buffers, not
  the backend), for a sole request (not one sharing the backend with others, as
  `infr serve --parallel` makes; nothing concurrent was measured), and when the
  prompt's FIRST chunk is at least `seam::HOST_LAYER_MAJOR_MIN_ROWS` rows (the
  measurements in `perf/cpu.md` are why). That first chunk's height comes from
  `dsv4_emit::prefill_chunk_rows` at the prefill's start position, so a prompt
  prefilled from position 0 at the default height qualifies at any length, and
  an extending turn starting deep in the context may not
  (`layer_major_gate_follows_the_first_chunk` pins the boundary).
  `layer_major_this_prompt` still runs it only for more than one chunk. Other
  families keep chunk-major on the host arena (none was checked bit for bit
  there); `paging.layer_major` forces either order on any family, as before
  (`INFR_LAYER_MAJOR=0` / `1`).
- **Bounded memory.** Layer-major holds every chunk's residual between layers:
  `seam::layer_major_row_bytes` per row, the four streams and the embedded input
  row in f32 plus id and position (81 928 bytes at V4-Flash's geometry). A
  prompt longer than `LAYER_MAJOR_CARRY_BYTES` (1 GiB) of that, 13 105 rows on
  V4-Flash, runs as consecutive SEGMENTS of whole chunks
  (`seam::layer_major_segments`), each layer-major, so the experts are read once
  per segment. `paging.layer_major_rows` (config only) sets the cap; other
  families carry the whole prompt as before. An automatic V4 arena too small for
  the weights gives the carry up (`seam::layer_major_carry_bytes`); a model that
  fits, or an explicit `paging.dram`, reserves nothing for it.
- **Residency hints.** A span graph carries `Graph::weight_reuse`: `Again` while
  more chunks of its layer follow, `Done` on the layer's last. On the CPU arena
  `Again`/`Done` insert what a graph pins at the hot end
  (`paged::expert_insert`, `paged::whole_insert`) — a cold-end insert, right for
  an ordinary chunk's sweep, would make a chunk's misses evict the experts the
  chunk before brought in — and after a `Done` graph every paged weight it read
  is demoted to the cold end (`HostPager::demote`, `Pager::demote`), so the next
  layer's misses take a finished layer before anything older — except, per bank,
  the experts the layer's last row routed to and then its most-routed ones, up
  to a share the pool has room for (`PagedWeights::done_keep_share`: its slots
  beyond one op's pins over its banks, at most `paged::DONE_KEEP_EXPERTS`; 8 on
  V4-Flash at 12 GB), which stay at the hot end for the decode that follows (its
  first token continues from that row). On the CPU two live generations never
  share a store (`SeamModel::with_cpu` opens a resident per concurrent
  generation), so the demotions cannot reach another session's working set
  today; a pinned block is never evicted whatever its place.

**Verified** (`seam/dsv4_emit/tests/prefill.rs`, bit for bit): on the five
layouts, at every prompt length of the chunked tests, layer-major in one segment
at chunk heights 3, 37 and the whole prompt (one chunk, still run as one span
per layer), in segments of two chunks (3 rows in 7, 37 in 80) and in segments
shorter than a chunk (150 in 40), with the embedding on the host and gathered in
the graph, equals one position per graph — logits, every row's kept blocks,
every compressed cache and ring, and the decode after — and every run's op tap
shows the layer-major order it names. An extending turn prefills its suffix
layer-major from the turn before's state; a non-extending turn resets the rings
(red without the reset); a cancel landing between layers 1 and 2 leaves layer
1's state advanced and layers 2 and 3's not (asserted), records no prompt,
raises `written_end` past the suffix and is not reused. With Q8_0 expert banks
layer-major equals chunk-major at the same height bit for bit (int8 activations
included), and in reference mode equals one position per graph. The llama.cpp
oracle cases now also prefill layer-major in chunks of 64, asserted bit-equal to
the chunk-major logits they score. Breaks that turned these red: widening the
stream in every span (every layer-major test and the paging test), sweep
(`Sweep`) hints in the layer-major walk (the paging test: 619 reads against a
bound of 504), the V4 host gate off (the paging test), both cancel guards off
(the cancel test).

**Reads and time.** The read counts and prefill times that decided the order
(synthetic counters, the real file at short and at two-chunk prompts, and why
short prompts were not faster) are in [perf/cpu.md](../perf/cpu.md), "DeepSeek
V4 prefill on the CPU". The outcome: layer-major reads each routed expert once
per prompt (once per segment past the carry cap), was not faster on prompts of
one or two small chunks, and is at least 12% faster (about 1.5 times by
estimate) on a prompt of two default-height chunks, so the order stays on for
chunks that tall.
