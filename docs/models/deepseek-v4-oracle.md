# DeepSeek V4: the llama.cpp oracle

This page holds what the llama.cpp oracle for DeepSeek V4 found and how it
works; the reference is [deepseek-v4.md](deepseek-v4.md).

## llama.cpp over the synthetic file (2026-11-16, slice S5a)

The ratio-0 tier is now checked against llama.cpp itself, in CI, with no
download: `crates/infr-llama/tests/synthetic_deepseek4_llama_cpp.rs` scores
infr's CPU prefill of a synthetic V4 file against `llama-debug --save-logits`
over the same file at prompts of 7 to 520 tokens. The largest gap is
1.5926361e-4, at 520 tokens (the `ratio0` fixture header records every length),
so the ratio-0 emit had no bug for this oracle to find. llama.cpp's data for
three compressed layouts (mixed, all ratio 4, all ratio 128) is checked in
beside it for slices S6 and S7, with per-tensor sums of the compressors, the
indexer and each layer for bisecting; only the all-ratio-4 case lets the
indexer's top-k drop blocks, and only to 131 tokens, because longer prompts
always held a top-k near-tie that f16 rounding of the keys can flip. Getting
llama.cpp to load the file took four fixture changes and one workaround for a
llama.cpp crash on any V4 file without a ratio-4 layer; "The synthetic llama.cpp
oracle" below lists them with the numbers, the indexer-precision note for S7 and
the regeneration command. The fixture builder is
`crates/infr-llama/tests/dsv4_fixture/mod.rs`, shared by both test binaries.

## Slice S7: what the oracle found, and what breaking it showed (2026-11-16)

**Built.** `seam/dsv4_emit.rs` and `seam/dsv4_emit/` (`dsv4_emit.rs` the rope,
the tiers and the one compressor emit both tiers share; `csa.rs` the CSA layer
and its indexer; `tests/` the stand-alone and session tests).
`Dsv4Tier::compress` is the HCA emit generalised: state rows `coff · width`
wide, the overlapping window gathered by two `Op::GatherRows` (previous reads
into slots `[0, 4)` from columns `[0, width)`, current reads into `[4, 8)` from
`[width, 2·width)`, real blocks only, so the plan's dummy entries are cut from
each half), `CompressPool` at window 8, the norm, the rope of the row's last
`rope_dim` dims at any row width (`Dsv4Rope::with_head_dim`), one `WriteKv`, the
persist. A CSA layer runs it for its own cache and for the LID cache off one
plan, then the indexer (`deepseek-v4.md`, "What a compressed layer computes")
and `TopkMask` into the segment's bias. `Dsv4Tiers` declares both tiers per
graph; the runner calls `Dsv4Tiers::emit` at the HCA call site and lost its CSA
refusal. An indexer key narrower than `rope_dim` is refused by name at load
(`Config::from_gguf`), not by the emit. `kv_turbo_align_ok` holds TurboQuant to
every compressed row.

**Oracle, first run: `mixed` matched, `csa` missed by 3.4e-3 at 131 tokens**
(2.97e-5 / 1.39e-5 / 4.42e-4 / 3.39e-3 at 7 / 30 / 70 / 131). **Bisect:** the
per-position selections (llama-debug's printed `lid_top_k` at `-ub 1` against a
temporary dump of infr's indexer) differed at 9 of 432 rows where the top-k
drops blocks; the earliest ones all had the kept and dropped scores exactly 0
(every head's dot negative, so the ReLU zeroes the score). That tie is broken by
`std::partial_sort`'s order in llama.cpp and toward the lower index in infr.
Forcing infr to llama.cpp's choice at those tie rows only made all 432
selections agree and the logits match (1.97e-5 at 70, 2.83e-5 at 131). The
robustness check cannot see such a tie: noise on the weights leaves a negative
dot negative. **Fixed in the oracle, not in infr:** `csa` now has 16 indexer
heads (`BITING_INDEXER_HEADS`; four heads zero a block's score one time in
sixteen, sixteen heads one time in 65536; the real file has 64), which changed
its GGUF, so its data was regenerated. With prompt salt 0 the new file sat on a
near-tie at 131 tokens; salts 1 to 4 too (at 70 or 131), salt 5 moved by 6.4e-5
under the noise, salt 6 by exactly 0 at every biting point. `ratio0`, `hca` and
`mixed` data did not change; `mixed` and `csa` gained `# infr CPU` lines, and
the regenerator in compare mode reproduced every file.

| case    | 7 tokens  | 30        | 70        | 131       | 300       | 520       |
| ------- | --------- | --------- | --------- | --------- | --------- | --------- |
| `csa`   | 7.9513e-5 | 5.1737e-5 | 6.9797e-5 | 4.2856e-5 | —         | —         |
| `mixed` | 2.6226e-6 | 3.0220e-5 | 6.2346e-5 | 8.4937e-5 | 4.1604e-5 | 9.3460e-5 |

Max |logit diff| against llama.cpp; probability cosine at least 0.9999999997
(`csa`) and 0.9999999993 (`mixed`); top-1 agrees at every length. Both are held
at 2e-3 in CI.

**Selection agreement and the Hadamard rotation.** On the new `csa` run (131
tokens, one token per step, 4 layers), the top-k drops blocks at 432 rows. infr
and llama.cpp keep the same blocks at 430; the other 2 (layer 3, positions 111
and 122) are near-ties in infr's scores (kept-versus-dropped margins 1.17e-4 and
1.84e-4, relative 3.7e-4 and 4.1e-4, the scale of f16 rounding), and no exact
zero is near any boundary. A temporary Hadamard rotation of the LID rows and the
indexer queries in infr (the reference's `ggml_gen_hadamard`, 128 × 128) made
all 432 agree, with those two margins 1.9e-5 and 3.6e-5 the other way: so
skipping the rotation does change selections on this fixture, at f16-scale
near-ties. Neither reaches the stored logits (a last-layer selection at an
earlier position feeds nothing the last position reads), which is why the noise
check at 131 tokens moved nothing. The emit keeps the plan's unrotated keys;
porting the rotation is a decision recorded in the backlog
([`dsv4-oracle-gaps`](../backlog/dsv4-oracle-gaps.md)). infr's next smallest
margin is 1.2e-3.

**From-definition checks** (`seam/dsv4_emit/tests/`, none of them llama.cpp):

- `csa_compressor_rows_match_their_definition_in_any_graphs`: one CSA layer's
  two compressors (`head_dim` 16, LID 24, rope 8), 120 positions token by token
  and in graphs of 10, 23 and 87 tokens; every committed row of both caches
  against an f64 host computation (rows 0 and 1 included), row 0 untouched after
  position 2 and written after position 3, and equal rings across the runs.
- `csa_indexer_selects_by_its_definition_in_any_graphs`: the same run at `top_k`
  3; every row's top-k bias against the definition's selection over the stored
  LID rows, rows of one graph seeing different block counts; 111 of 117 rows
  (token by token) and 114 of 120 (in graphs) are held to it, the rest skipped
  as near-ties (relative margin under 1e-4), 105 dropping blocks.
- `hca_compressor_rows_match_their_definition_in_any_graphs`: S6's, now through
  the shared harness.
- Session tests over a two-layer file (`[4, 0]` or `[128, 0]`): perturbing
  `attn_compressor_kv` is bit-inert below the first block and moves the logits
  from the token that completes it (both tiers; a uniform scale moved nothing at
  4 tokens, because the pooled row is RMS-normed, so the test perturbs each
  value); redrawing every indexer tensor is bit-inert up to 23 tokens and moves
  the logits from 24 on (`top_k` 5); `top_k` 512 equals all-zero indexer tensors
  bit for bit to 60 tokens; a turn split mid-block (CSA at 10 tokens, HCA
  at 150) equals one prefill; a 6-token prompt after a 40-token one resets the
  rings to a fresh session's bytes; a non-extending turn re-prefills.

**Breaks** (each applied alone, then reverted). "oracle" is the `csa` and
`mixed` comparisons (`hca` where shared code moved it); "rows" the compressor
definition tests; "selects" the indexer definition test; session tests by
subject.

| break                                                   | caught by                                                                                        |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| previous/current reads swapped (gather `idx_off`)       | rows; oracle (`csa` 3.2 at 7 tokens, `mixed` 0.32)                                               |
| channel halves swapped (gather `src_col`)               | rows; oracle (`csa` 3.2, `mixed` 0.32)                                                           |
| window slot order swapped (gather `dst_row_off`)        | nothing: `CompressPool` is a per-channel softmax over the slots, invariant under their order     |
| sentinel score 0 instead of `-inf`                      | rows; oracle (`csa` 2.09 at 7, `mixed` 5.5e-2)                                                   |
| sentinel value 1 instead of 0                           | nothing: a `-inf` score weighs the slot exactly 0, whatever its value                            |
| APE added after persisting                              | rows (both tiers); oracle (`csa` 0.73 at 7, `hca` from 131)                                      |
| persist before compress                                 | rows (both tiers) only: one token per graph never reads the ring row it persists over            |
| commit after attention                                  | compressor-inert, reset and rewind sessions; oracle (`csa` 0.41 at 7, `hca` from 131)            |
| block roped at its last position                        | rows (both tiers); oracle (`csa` 3.0 at 7)                                                       |
| plain rope on the indexer query                         | selects; oracle (`csa` from 30 tokens: 0.25, 3.8, 1.9)                                           |
| indexer weight scale 1 instead of `1/sqrt(width·heads)` | nothing: a positive uniform factor keeps the order (`Op::LightningIndexer`'s doc)                |
| `block_ratio` 1 in the indexer                          | selects only: in a one-token graph `len` is that row's visible count, so nothing else can see it |
| top-k mask not applied (`bias: None`)                   | selects; indexer-inert session; oracle (`csa` from 30: 1.57, 1.96, 3.16)                         |
| `top_k` not clamped to the visible count                | every CSA test (the indexer asserts `top_k <= kv_len`)                                           |
| segment reads the LID cache                             | both inert sessions, zeroed-indexer, reset, rewind; oracle                                       |

The three breaks nothing catches are each equivalent to the correct code by
construction, so no test could catch them. `block_ratio` 1 and persisting before
compressing are visible only in graphs of several tokens, which the runner never
builds for V4 today; the stand-alone tests are what holds them.

**Not done here:** the real file's oracle comparison
([deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) S8; the file has
since run on the CPU, but no oracle has checked a number it computes:
[`dsv4-real-file-on-cpu`](../backlog/dsv4-real-file-on-cpu.md)). The one-layer
`hc_mult = 1` compressed-tier fixtures and from-definition prefill + decode
checks were added later in `synthetic_deepseek4_hc1_*_matches_definition`
(`crates/infr-llama/tests/synthetic_deepseek2/deepseek4_hc1.rs`). Batched V4
prefill came later (`deepseek-v4-prefill.md`, "Batched prefill").

**Follow-up in the same slice (review).** Selection agreement is now a CI test,
`synthetic_dsv4_indexer_keeps_what_llama_cpp_keeps`: the regenerator stores
llama.cpp's kept blocks at every row of the one-token-per-step run
(`..._top_k.txt`, read off the `lid_top_k` values llama-debug prints), and the
test reads infr's through `infr_cpu::indexer_tap`. The regenerator fails on any
row whose last kept and first dropped score, in infr's scores, tie or sit within
1e-3 relative, unless the row is listed in `NEAR_TIES` with its measured margin
(llama-debug prints only six values of a score row, so llama.cpp's own gaps
cannot be read). Listed: `csa` positions 111 and 122, layer 3, at 3.70e-4 and
4.10e-4. The compressed caches default to f16 on the CPU, and
`compressed_caches_default_to_f16_on_the_cpu` holds it. The reviewer's two CPU
performance findings were fixed next (`deepseek-v4.md`, "Compressed layers on
the CPU"; the numbers are in `perf/cpu.md`, "DeepSeek V4 CSA layer on the CPU").

Breaks for the follow-up (each alone, reverted): one row's selection forced to
the sixth-best block (position 100, layer 3, the last layer, which no stored
logit reads) turned only the selection test red, every logit comparison still
green; the guard, run on the first `csa` file (4 heads, salt 0), named its nine
exact ties and the 2.45e-4 near-tie; ties broken toward the higher index turned
only `seam_op_parity`'s `lightning_indexer_parity` and
`lightning_indexer_block_ratio_parity` red (the oracle data hold no tie, by the
guard's design); auto-q8 honoured on the CPU (a rung since removed) turned
`compressed_caches_default_to_f16_on_the_cpu` red.

### Before the first block (notes for S6 and S7)

`build_attention_impl` still has a raw-only branch (`build_raw_attention`) for a
compressed layer, taken when the tier's compressed mask (`kq_mask`) is null.
`dsv4_build_comp_inputs` creates that mask only when the plan's `n_kv > 0`, and
`dsv4_build_comp_plan` ends with `n_kv = max(PAD(n_kv, 256), 256)`, so at this
pin the branch is unreachable for any ubatch with tokens: the compressed half
always runs, all `-inf` until a block completes (`deepseek-v4.md`, "The
compressed-KV state machine", boundary condition 2). The two statements agree;
the fallback is dead code, not the reference's behaviour. Numerically an
all-masked compressed half adds nothing, so infr's emit is free to skip it:

- **HCA:** when `n_visible_max` is 0, pass `comp: None` (a `len` 0 segment
  computes the same bits on CPU, `attention_comp_segment_*`, but there is
  nothing to bind it to).
- **CSA:** when `n_visible_max` is 0, skip `Op::LightningIndexer` and
  `Op::TopkMask` as well as the segment: both ops refuse `kv_len` or `top_k` 0
  on every backend (`lightning_indexer_and_topk_mask_refuse_zero_keys`), since a
  zero-length score or mask tensor has nothing to select. Otherwise
  `kv_len = len = n_visible_max` and `top_k = min(len, index_topk)`, which is at
  least 1.
- Rows inside a ubatch with no visible block while others have some are the
  segment's ordinary case (tested); their max is finite through the raw keys.

Prefill one-batch against token-by-token equality is the best single test of the
plan, state and sentinel logic; it arrived with batched V4 prefill
(`deepseek-v4-prefill.md`, "Batched prefill"), and holds bit for bit.

## The HCA tier: what breaking it showed (2026-11-16)

**Oracle result: infr's CPU matches llama.cpp on `hca` with no bisect needed.**
The maximum |logit diff| from 7 to 520 tokens is listed under "Batched prefill"
below (the batched run prints the same figures to the last digit printed);
probability cosine is at least 0.9999999999031617 and top-1 agrees at every
length. `synthetic_dsv4_hca_cpu_matches_llama_cpp` holds it at 2e-3 in CI, and
the regenerator in compare mode reproduced every fixture. The sums file was not
needed.

**Breaks** (each applied alone, then reverted). "oracle" is the test above;
"definition" is `hca_compressor_rows_match_their_definition_in_any_graphs` (one
HCA compressor's ops, 300 positions token by token and in graphs of 100, 50 and
150 tokens, against a host computation of each block row); "inert", "split",
"reset" and "rewind" are the session tests in `seam/dsv4_emit/tests/session.rs`,
which also assert how many positions each turn took from the session (an
extending turn its whole previous prompt, a non-extending one none), since a
turn that re-prefilled from 0 ends on the same logits. What the session tests
check:

- "inert": perturbing `attn_compressor_kv` leaves positions 0..126 bit-identical
  and moves 127 on (the first block completes at position 127);
- "split" (`split_prefill_equals_one_prefill`): a run split at 150 of 270 tokens
  on HCA (10 of 50 on CSA) equals the unsplit run.

| break                                              | caught by                                                         |
| -------------------------------------------------- | ----------------------------------------------------------------- |
| plain rope on the query                            | oracle (1.51 at 7 tokens, 4.58 at 520)                            |
| plain rope on the compressed rows                  | definition; oracle from 300 tokens only (0.109, 1.02)             |
| APE added after persisting                         | definition; oracle from 131 (2.0e-2 to 7.9e-2)                    |
| persist before compress                            | definition only                                                   |
| commit after attention                             | inert, rewind; oracle from 131 (4.0e-3 to 6.7e-3)                 |
| `(pos+1)/ratio` as `pos/ratio` (plan)              | inert; oracle from 131 (4.2e-3 to 6.6e-3)                         |
| block roped at its last position                   | definition; oracle from 131 (0.162 to 0.402)                      |
| rings not zeroed on reset                          | reset (byte comparison of the rings; no logit moves)              |
| V4 treated as rewindable                           | reset, rewind                                                     |
| extending turn re-prefilled from 0 (reuse arm off) | inert, split (the turn's `GenStats::n_cached`; logits stay equal) |
| non-extending turn rewound without a reset         | reset (rings), rewind (`n_cached`)                                |

Two of these are blind spots of the oracle, both by construction. A rope at
position 0 is the identity, so a wrong rope on compressed rows shows only from
block 1 (position 255 on). And with one token per graph, every ring row a block
reads was written at least one step earlier and is not the row this step
persists over, so persisting first changes nothing; only a graph of several
tokens can show it, which is why the definition test runs some. Unzeroed rings
move no logit either: every ring row a turn reads was written since the reset by
the sequence it belongs to ([deepseek-v4.md](deepseek-v4.md), "Buffers and
rewind"). "reset" therefore compares the rings themselves with a fresh
session's.

## Batched prefill: oracle numbers and what breaking it showed (2026-11-16)

**Oracle numbers, batched.** The oracle tests run batched and print the same max
|logit diff| as the one-position runs, to the last digit printed: `ratio0`
3.4570694e-6 / 5.376339e-5 / 2.771616e-5 / 8.420646e-5 / 4.518032e-5 /
1.5926361e-4, `hca` 1.847744e-6 / 5.2452087e-6 / 1.9788742e-5 / 3.838539e-5 /
2.0742416e-5 / 4.49121e-5, `mixed` 2.6226044e-6 / 3.0219555e-5 / 6.234646e-5 /
8.493662e-5 / 4.1604042e-5 / 9.346008e-5 (7 to 520 tokens), `csa` 7.9512596e-5 /
5.173683e-5 / 6.979704e-5 / 4.285574e-5 (7 to 131). The selection test holds
too, its tap rows now told apart by an op ordinal (`IndexerRow::op`) since a
graph holds many positions. Before the change, a one-off digest of each layout's
logits, selections, buffers and decode under the old per-token prefill matched
the new `ubatch = 1` run exactly.

**Breaks** (each alone, reverted). "chunked" is the chunk-height comparison and
the extending-turn test; "split" `split_prefill_equals_one_prefill`; "rows" and
"selects" the compressor and indexer definition tests; "oracle" the cases named;
"selection" `synthetic_dsv4_indexer_keeps_what_llama_cpp_keeps`.

| break                                                      | caught by                                                      |
| ---------------------------------------------------------- | -------------------------------------------------------------- |
| a row sees the blocks of the graph's last row              | chunked, split, selection; oracle `csa`, `hca`, `mixed`        |
| a row sees only the blocks of the graph's first row        | chunked, split, selection; oracle `csa`, `hca`, `mixed`        |
| a ring row keeps the first row landing on it, not the last | the plan's literal tests, rows, chunked, split; oracle `mixed` |
| persist before compress                                    | rows, chunked, split; no oracle case                           |
| every indexer row eligible up to the graph's widest count  | selects, chunked, split, selection; oracle `csa`               |
| hash routing by row 0's token id                           | chunked, split, selection; every oracle case                   |
| hyper-connection pre-mix by row 0's weights                | chunked, split, selection; every oracle case                   |
| host-embedded rows bound as the token ids                  | every hash-routed run (an id past the table)                   |

Persist-before-compress is still invisible to the oracle: a prompt in one chunk
never reads a ring row it persisted, so only graphs that start mid-prompt show
it, which the chunked tests have.

The breaks above were joined by (each alone, reverted): no ring cap (the ring
test), each cancel guard alone (its own assertion in the cancel test), the V4
gate off (every layout's chunked test, by its graph heights), no in-graph gather
(the gathered-embedding case), no memory bound (the bound test), no int8
activations (the quantized-bank test, which requires a difference).
`infr_cpu::op_tap` shows every chunked run's graph heights and its in-graph
embedding gather, so a run on any layout that fell back to one position per
graph fails.

**Left on one position per graph:** every GPU backend (a ratio-0 V4 file on
Vulkan; the compressed tiers are refused there), decode, and a suffix of at most
two positions (as on every model).

## The synthetic llama.cpp oracle (2026-11-16)

llama.cpp at the pin runs V4 on the CPU; `llama-debug` is built under `build/`
and `build-vulkan/`. The harness for a real file is `read_llama_debug_dump` and
`prefill_matches_llama_debug_dump` in `cpu_backend/llama_dump.rs`
(`INFR_LLAMA_DUMP`, `INFR_LLAMA_DUMP_MODEL`, `INFR_LLAMA_DUMP_GEN`); add a
`_dsv4` wrapper as LFM3 has. For bisecting, `llama-debug --verbose` prints sums
of `hca_state_compress`, `csa_state_compress`, `lid_top_k` and `attn_csa_lid`.
The shipped file does not load in llama.cpp on the 64 GB machine
([deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) S8 has the
attempts), so the synthetic file is the oracle.

**llama.cpp on the synthetic V4 file (slice S5a).**
`crates/infr-llama/tests/synthetic_deepseek4_llama_cpp.rs` builds four cases
from `dsv4_fixture`'s `dsv4_model` and checks in what llama.cpp computes for
them. All four are at `hc_mult = 4`, with an indexer key width of 128, hash
routing on the first layers, and YaRN keys (below):

| case     | `compress_ratios`               | indexer `top_k` | prompt lengths           |
| -------- | ------------------------------- | --------------- | ------------------------ |
| `ratio0` | `[0,0,0,0,0]` + null tail       | 512             | 7, 30, 70, 131, 300, 520 |
| `mixed`  | `[0,4,128,4,0]`                 | 512             | 7, 30, 70, 131, 300, 520 |
| `csa`    | `[4,4,4,4]`                     | 5               | 7, 30, 70, 131           |
| `hca`    | `[128,128,128,128]` + null tail | 512             | 7, 30, 70, 131, 300, 520 |

`tests/fixtures/synthetic_dsv4_<case>_llama_cpp.txt` holds the last-position
logits at each length (each prompt a prefix of one id sequence per case; 4.9 to
8.9 KB a file). For the three compressed cases, `..._llama_cpp_sums.txt` (52 to
66 KB) holds per-tensor sums at positions 3, 4, 22, 23, 127, 128 and the last of
a run fed one token per ubatch, 300 tokens long (131 for `csa`). Each header
names the llama.cpp build, the commands, the GGUF's byte length and FNV-1a
digest, and generated measurements: the logit range per length, the indexer
robustness per length, and for `ratio0` infr's own scores against the data.
`synthetic_dsv4_llama_cpp_fixtures_match_their_gguf` fails, naming the command
below, when the builder writes other bytes.

The regenerator compares by default and writes only into a directory
`INFR_LLAMA_FIXTURE_OUT` names, so the GPU gate (`--run-ignored all`) never
rewrites the tree, with or without `INFR_LLAMA_DEBUG`; the LFM3 regenerator now
works the same way (`infr_testkit::llama_cpp::write_or_compare_fixture`).
Without `INFR_LLAMA_DEBUG` both return at once rather than fail: the gate runs
every ignored test on machines with no llama.cpp build, and the checks that must
run everywhere are the non-ignored ones. Run twice, the regenerator reproduced
every file:

```text
INFR_LLAMA_DEBUG=ref/llama.cpp/build/bin/Release/llama-debug.exe \
INFR_LLAMA_FIXTURE_OUT=crates/infr-llama/tests/fixtures \
  cargo test -p infr-llama --test synthetic_deepseek4_llama_cpp -- --ignored \
  synthetic_dsv4_regenerate_llama_cpp_fixtures
```

`synthetic_dsv4_write_oracle_ggufs` (`INFR_DSV4_GGUF_DIR`) writes both sides'
files for bisecting by hand with `llama-eval-callback` or `llama-debug`.

What llama.cpp at `5676dfbe0` demanded of the fixture, each a way the old
fixture differed from the real file:

1. `attention.value_length` (the real file has 512, its `key_length`):
   `build_attention_impl` asserts the two are equal, and the default is
   `n_embd / n_head`. infr reads no V width; added to the fixture.
2. `hyper_connection.count = 4` (the real value): `build_hc_mixes` asserts
   `hc == 4`. The canonical fixture keeps 2 for infr's own tests.
3. An indexer key width of at least 64 (the real file has 128): the LID cache
   forces a Hadamard rotation whose matrices exist only from 64 up, so 24 died
   in `llama_kv_cache::init_rotation` with "invalid unordered_map key". The
   oracle files use 128; the canonical fixture keeps 24, which no other
   canonical dimension equals (128 would equal its `hc_dim`), now through a
   per-dims `Dsv4Dims::indexer`.
4. **At least one ratio-4 layer.** Without one the LID cache has no layers, and
   `llama_kv_cache`'s constructor doubles `n_rot_k` from 64 until the `u32`
   wraps to 0, then takes a remainder by it: exit `0xC0000094` (integer division
   by zero) with no message. So no all-ratio-0 or all-HCA V4 file loads in
   llama.cpp at this pin; the real file has CSA layers and is unaffected. Worked
   around with a NULL tail layer: ratio 4 in llama.cpp's file, ratio 0 in
   infr's, `attn_output_b` all zero in both, so that layer's attention adds
   exactly zero on either side.
5. A vocabulary llama.cpp can type a prompt in: the printable ASCII characters
   from `!`, no merges, so a prompt string reads back as exactly its ids, and
   `add_bos_token = false`, as the real file declares. Prompts skip `"`, `\` and
   the EOS id.

Items 1 and 5 changed the canonical fixture. A one-off bit comparison (ratio-0
logits at two prompts, old metadata against new) showed no ratio-0 number moved:
infr reads none of those keys on that path.

**Indexer near-ties, and why `csa` stops at 131 tokens.** Where the top-k drops
blocks, a row whose k-th and (k+1)-th scores nearly tie flips its selection
under rounding, and a stored point that flips under rounding cannot judge S7.
The regenerator measures it by perturbation at every such point: ±1e-3 relative
noise on `indexer.attn_q_b` and `indexer_compressor_kv` (about twice the f16
rounding of the keys), three draws; a kept selection moves the logits by exactly
0, since the scores only choose blocks, and the bound is 1e-4. It fails the run
on a near-tie, and also unless ±0.5 noise moves the logits by more than 1e-2, so
the indexer stays load-bearing. With `top_k` 5 the near-ties are unavoidable on
long prompts: 4 CSA layers × hundreds of rows × a selection among dozens of
blocks. Measured with llama.cpp: none of 40 prompt sequences held at 300 tokens
(moves 1.3e-4 to 1.2e-1) and none of 30 at 520 (9.0e-4 to 7.1e-2), and the first
`mixed` sequence failed at 70 tokens (7.3e-3) when it used `top_k` 5. So only
`csa` lets the top-k bite, and only to 131 tokens; there the noise moves nothing
at 30, 70 and 131 tokens while ±0.5 moves 8.8e-2, 6.1e-1 and 6.5e-1. The other
cases use the real file's `top_k` 512, which keeps every visible block (the
reference keeps `min(width, top_k)` with the width padded to at least 256), so
they can go to 520 tokens with nothing to tie.

**Indexer precision, the question S7 had to answer.** llama.cpp scores the
indexer on keys rotated by an orthonormal Walsh-Hadamard matrix
(`ggml_gen_hadamard`, H² = I) and then stored as f16 in `kv_lid`, against a
query rotated by the same matrix. infr's plan (`deepseek-v4.md`, "Contracts the
emit keeps") stores unrotated keys as f16 and skips the query rotation. In exact
arithmetic the two give the same scores; in f16 they do not, because rounding
`Hk` and rounding `k` make different per-element errors of up to 2^-11 relative.
That is below the ±1e-3 noise every stored biting point was checked against, so
at those points the selections should agree **[I]** and the logits should meet
the ratio-0 bound (2e-3); llama.cpp's own one-token-per-ubatch run differs from
its batched run by at most 3.2e-4 over all cases and lengths, which is the scale
of what remains. A gap of order 1e-1 at a biting point and not elsewhere means a
flipped selection: compare `lid_top_k` in the sums file. S7 did not add biting
points beyond what the regenerator's robustness check accepts, and ported no
rotation (the outcome is in "Slice S7" above).

**Ratio-0 result: infr's CPU matches llama.cpp; no infr bug found.** From the
`ratio0` header, max |logit diff| at 7 / 30 / 70 / 131 / 300 / 520 tokens:
3.4570694e-6 / 5.376339e-5 / 2.771616e-5 / 8.420646e-5 / 4.518032e-5 /
1.5926361e-4; probability cosine at least 0.9999999980694658; top-1 agrees at
every length. The logits span -2.9464645 to 2.3770182 at 7 tokens and -4.006359
to 2.3026319 at 520 (`# logits at ... span` lines), so nothing is saturated.
This is the first time the ratio-0 emit has been compared with llama.cpp on any
file: hash and bias routing, four-stream hyper-connections, sinks, the grouped
output projection, the de-rope, the sliding window past 64 tokens, and ratio-0
layers ignoring the YaRN keys. `synthetic_dsv4_ratio0_cpu_matches_llama_cpp`
holds it at 2e-3 in CI. Shown to fail: a window one token too wide gives
2.0916581e-1 / 2.2315145e-1 / 1.2815297e-1 / 1.021879 from 70 tokens on (7 and
30 unchanged, inside the window); dropped sinks give 3.8182247e-1 / 1.7681241e-1
/ 7.642567e-2 / 5.416107e-2 / 5.1752746e-2 / 7.2669625e-2 at every length, with
top-1 flipping at 30 and 70. Probability cosine stays at or above
0.9320889705648777 and 0.9901684623372332 under those breaks, so max |diff| is
what is asserted.

**YaRN.** The oracle files declare type `yarn`, factor 16 and an original
context of 512, not the real file's 65536. With the fixture's 16-dim rope at
compress base 40000, 65536 leaves five of the eight pairs unscaled (divisors 1,
1, 1, 1, 1, 1.4545456, 2.666667, 16), so the rotation only differs from an
unscaled one slowly with position; 512 gives 1, 1.3061224, 1.882353, 3.368421,
16, 16, 16, 16 (`synthetic_dsv4_oracle_yarn_ramp_varies` prints and checks
this). Max |logit diff| that `--rope-scaling none` causes in llama.cpp, per
length:

| case     | original context 65536 (7 / 30 / 70 / 131 / 300 / 520)    | 512 (the files now)                                    |
| -------- | --------------------------------------------------------- | ------------------------------------------------------ |
| `ratio0` | 0 at every length                                         | 0 at every length                                      |
| `mixed`  | 9.11e-4 / 3.94e-3 / 9.02e-3 / 7.58e-3 / 1.64e-2 / 4.50e-2 | 7.48e-2 / 3.02e-1 / 4.79e-1 / 4.63e-1 / 6.01e-1 / 1.34 |
| `csa`    | 2.01e-3 / 3.44e-2 / 1.46e-2 / 8.55e-1 (to 131)            | 4.50e-1 / 1.73 / 1.16 / 2.67 (to 131)                  |
| `hca`    | 2.30e-3 / 3.22e-2 / 1.82e-2 / 1.65e-2 / 1.62e-2 / 3.33e-2 | 5.82e-1 / 2.29 / 1.02 / 2.46 / 3.24 / 3.83             |

At 65536 the effect at 7 tokens was 9.11e-4 to 2.30e-3, about the 2e-3 bound, so
only the longer prompts could have caught a YaRN error; at 512 it is at least
7.48e-2 at every length. (The 8.55e-1 for `csa` at 131 includes the indexer
choosing other blocks under the other rope.) `ratio0` moving by exactly 0
confirms that llama.cpp leaves ratio-0 layers unscaled.

Every case is scored in CI since S7
(`synthetic_dsv4_<case>_cpu_matches_llama_cpp`); "Slice S7" above has the `csa`
case's changed indexer and prompt.

The sums files keep every intermediate `build_overlap_compressed_kv_from_state`
and `build_hca_compressed_kv_from_state` name with `cb` (`csa_state_compress`,
`lid_state_compress` and its `_rot`, `hca_state_compress`: the gathered previous
and current windows, the pooled row, the normed row, the roped row), then
`lid_top_k`, `attn_csa_lid`, `attn_hca`, `attn_raw`, `attn_out` and `ffn_out`
per layer, and `result_norm`; the four names this section gave for bisecting are
the ones this commit prints. `# position: p` heads each position (the logits
files use `# tokens:` for a prompt's ids, a different line). A bisect must allow
for four things, each also said in the file headers: at `-ub 1` the reference
runs every compressor on every step, a real commit or the dummy one
(`deepseek-v4.md`, boundary conditions 2 to 4); `lid_top_k` is a sum of indices,
meaningful only once more than `top_k` blocks are visible; sums are printed
`%f`, six absolute decimals, so compare with an absolute tolerance; and
`result_norm` has no rows (sum 0) except at the last position. In `hca` the null
tail's `csa_*`/`lid_*` tensors and its zero `attn_out` exist only on llama.cpp's
side. `synthetic_dsv4_llama_cpp_sums_files_parse` reads the checked-in files in
CI and writes them back, and `synthetic_dsv4_sums_log_splits_into_positions`
runs the log parser on a hand-written log, so neither can rot.
