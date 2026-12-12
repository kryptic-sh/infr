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
slightly further from llama.cpp's logits (`docs/backlog.md` B201). On the
synthetic file stored in the shipped dtypes (every matmul above Q8_0, the head
Q6_K, the routers BF16, the banks Q2_K, widened so each row is whole blocks),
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

**Measured** (32 threads, Ryzen 9 9950X3D, CPU load about 1% before,
`crates/infr-llama/tests/dsv4_cpu_bench.rs`, two interleaved rounds, the same
binary with `INFR_UBATCH=1` and without): the synthetic canonical file
(`dsv4_cpu_fixture_bench`) prefills 64 / 256 / 512 tokens in 198.9 / 809.4 /
1589.1 ms and 192.5 / 824.4 / 1620.2 ms one position per graph, and in 19.0 /
22.7 / 27.9 ms and 17.6 / 21.8 / 27.5 ms batched (322 → 18 337 tokens/s at 512),
with the same logits digests. That gain is almost all per-graph fixed cost (a
build, a compile and an execute per position on a file whose weights are a few
megabytes); it predicts nothing about the real file (those prompts fit in one
chunk at the default height, so 512 or 1024 makes no difference to them). What
does is one V4-Flash routed-expert layer (`dsv4_cpu_moe_prefill_bench`, run with
`INFR_DSV4_MOE_BENCH=1`: `n_embd` 4096, 256 experts, 6 used, 2048 wide, Q2_K
banks held in RAM; two rounds): one row costs 5.73 / 5.70 ms, a chunk of 64 rows
2.81 / 2.82 ms per row, of 256 1.21 / 1.21, of 512 0.81 / 0.81 and of 1024, the
default height, 0.63 / 0.62, so 9.1 / 9.2 times less per position at the default
chunk. The one-row baseline repeats the same row, so its experts stay warm in
L3, which a real prompt's distinct tokens do not: the ratio is conservative. On
the real file the banks do not fit in RAM and stream from disk one routed expert
at a time, where a chunk reads each routed expert once for all the rows that
route to it instead of once per token; that saving was not measured on a long
prompt (a 5-token one prefills in 16.2 s with a 12 GB arena, § B-DSV4-REAL).

## Layer-major prefill on the CPU (2026-11-17)

**Why.** On V4-Flash a chunk of more than about 43 rows routes to most of every
layer's 256 experts, so a chunk-major prompt reads nearly all 90.9 GB of expert
banks once PER CHUNK through a 12 GB arena that keeps about 5 GB of them. The
fix is the order every streamed model already had on the GPU (plan 08): run
every chunk of the prompt through layer L before any chunk reaches L+1, so each
layer's experts are read once for the whole prompt.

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
  measurements below are why). That first chunk's height comes from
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

**Reads, synthetic** (counters, asserted): `infr_cpu`'s
`layer_major_chunks_read_each_routed_expert_once` (six layers, top-4 of 32,
eight 8-row chunks, a pool of one layer's experts) reads 546 blocks layer-major,
exactly the blocks routed to, against 889 with sweep hints and 2177 chunk-major;
`a_finished_layer_is_evicted_before_older_residents` reads 354 instead of 546 on
a second prefill with the demotions. Through the runner
(`dsv4_emit/tests/paging.rs`: the canonical layout with 32 experts of 32 KiB a
bank, 480 expert blocks, a 600-token prompt in three chunks of 256): 456 reads
with an arena holding every block, 502 layer-major with 120 slots (the prompt's
reads plus at most the decode step's 60 misses), 1293 chunk-major with the same
120 slots, and in chunks of 37 the automatic rule keeps chunk-major (5622
reads); the logits are bit-identical.
`the_last_rows_experts_survive_a_layer_major_prefill` (`infr_cpu`) replays the
prompt's last row alone after a layer-major prefill and reads nothing (red with
nothing kept).

**Reads and time, real file** (V4-Flash Q2_K_S, `--dev cpu`,
`INFR_DRAM_CACHE=12g` — 1904 expert slots of 2.75 MB, 5.24 GB, of 33 024 expert
blocks — `INFR_PAGER_STATS`, `INFR_PAGER_TRACE`; 2026-11-17, the box shared with
another session's GPU tests). Per-block read counts come from the pager trace,
whose expert pool records every pin; a layer-major prefill ends at the pool's
last demotion, so its reads are separable from the decode's. Before the first
run the expected volume was at most about 87 GB (130 rows of 6-of-256 routing,
if routing were uniform: about 244 experts a layer), about 83 s at the 1.05 GB/s
this drive gave in 2026-11-16's bench.

| run | prompt, chunks         | order       | expert reads in the prefill                 | prefill  |
| --- | ---------------------- | ----------- | ------------------------------------------- | -------- |
| 1   | 131 tok, 80 + 50       | layer-major | 16 881 (46.5 GB), 1 each                    | 104.3 s  |
| 2   | 69 tok, 32 + 32 + 4    | layer-major | 13 122 (36.1 GB), 1 each                    | 98.96 s  |
| 3   | 69 tok, 32 + 32 + 4    | chunk-major | 20 342 (56.0 GB) with the last token's pass | 91.59 s  |
| 4   | 69 tok, as 3, after it | layer-major | 13 122 (36.1 GB), 1 each                    | 114.89 s |

Run 1's prefill time is the sum of its span executes: the watchdog stopped it in
the decode (available memory reached the 12 GB floor), so its counters were not
printed; the trace up to then holds the whole prefill. Routing is far from
uniform: 131 tokens touch about 131 of 256 experts a layer. Before run 3, the
per-(layer, chunk) expert sets in run 2's trace, replayed chunk-major through a
model of the pool, predicted 19 983 prefill reads (24 741 for run 1's prompt:
68.1 GB, unrun); run 3 read 20 342 including the last prompt position's pass
(774 pins), so the model holds: 1.55 times run 2's reads.

**But it was not faster on these short prompts.** Chunk-major took 91.6 s
against 99.0 and 114.9 s layer-major. Per read (2.75 MB, four lanes),
chunk-major spent 13.7 ms of read time and layer-major 22.2 ms (run 4: 307.5 s
for 13 851 reads; run 3: 278.5 s for 20 342). The likely reason, not
established: reads are buffered, and chunk-major's second and third chunks
re-read blocks it read seconds before, which the OS file cache (about 27 GB of
standby between runs) still held, while every layer-major read is a block's
first. Its non-wait time was also higher, 16.0 s against 8.8 s (129 span graphs
against 3), not profiled. At the default chunk height (1024) the order only runs
for a prompt of more than one chunk, which runs 5 to 7 below measured. The first
decode-loop pass after runs 2 to 4's layer-major prefill missed 729 of its 774
expert pins (run 4), before the last-row experts were kept (below). Decode after
run 2's prefill: 6 tokens in 11.08 s.

**The decisive case: a prompt of two default-height chunks** (same setup, with
the last-row keep; a fixed 66-token English passage repeated 21 times and a
question, 1443 tokens, so chunks of 1024 and 418; `--max-new 4 --ctx 2048`;
`INFR_LAYER_MAJOR=0` for chunk-major). Predicted before each run: layer-major 20
000 to 32 000 expert reads (55 to 88 GB) and 190 to 280 s, from runs 1 and 2's
routed share and per-read wall time; chunk-major, from run 5's trace replayed
chunk-major, 39 314 prefill reads (108.2 GB) and about 280 to 310 s.

| run | order                | expert reads in the prefill | prefill             | min available |
| --- | -------------------- | --------------------------- | ------------------- | ------------- |
| 5   | layer-major          | 23 292 (64.1 GB), 1 each    | 206.83 s            | 20 295 MB     |
| 6   | chunk-major          | 24 524 when stopped         | over 235 s, stopped | 11 501 MB     |
| 7   | layer-major, after 6 | 23 292 (64.1 GB), 1 each    | 195.16 s            | 20 153 MB     |

Run 6's watchdog stopped it at 11.5 GB available, 235 s in, with its first chunk
done (209.5 s, more than either layer-major run's whole prefill) and 11 of the
second chunk's 43 layers; at the rate of those 11 the rest would have taken
about 75 s more, about 310 s in all, as predicted. So layer-major is at least
12% faster on a measured lower bound, about 1.5 times by the estimate: the order
stays on for chunks this tall. Read time against waiting: run 5 waited 113.2 s
of 214.9 (prefill and decode), run 7 100.5 s of 207.6; the rest, about 100 s, is
compute, mostly the 1443 rows' expert GEMMs (`INFR_PROF_OPS`: `Op::MoeFfn` 81%
of a 1024-row span's time, its wave of pins included). The first decode-loop
pass hit 470 of its 774 expert pins in both (304 misses, against 729 before the
keep). Decode: 4 tokens in 8.09 s (run 5) and 12.45 s (run 7).

**What the slowness of the short prompts was.** Not the span graphs: the
synthetic file prefills 512 tokens in 229.3 ms chunk-major and 230.8 ms
layer-major in 32-row chunks (16 graphs against 80, `dsv4_cpu_fixture_bench`,
release), so a span's build, compile and execute setup cost about nothing, and
nothing was changed there; the 16.0 s against 8.8 s of non-wait time in runs 4
and 3 stays unexplained (the box was shared). The file-cache explanation was
tested only indirectly: the pager now counts re-reads (`HostPagerStats::rereads`
and `reread_ns`, printed by `INFR_PAGER_STATS`), but the only re-reads in runs 5
and 7 are the decode's (1205, at 10.8 and 18.2 ms each against 15.8 and 13.5 ms
for first reads: no signal), and run 6 was stopped before printing. At the
default height chunk-major's second chunk took about 2.3 s a layer for about 300
reads (run 6's trace holds its first 7 layers: 2069 reads of 3339 pins), about 5
ms of wall time per read once a layer's compute (0.8 s at 418 rows) is taken
off, against layer-major's 4.6 ms of waiting per read: a sweep of most of the
experts does not fit the file cache, so its re-reads cost disk reads, which the
32-row chunks' sweeps (about 20 GB each) did not need to be. Inferred from those
timings, not measured per read.
