# Vulkan decode attention: the split-K chunk floor

> **Since this was written** the floor is the tuning parameter
> `attn_split.decode_min_chunk` (`infr tune show`): 16 on a discrete device in
> the slow class, which is the card measured below, and 64 on every other
> device. Two statements below were wrong and are corrected where they stand:
> the floor decides the chunk of every span under 32 times its value, so 16
> changes decode up to 2047 keys of context, not 511. What 16 does on an RX 7900
> XTX and on a Ryzen integrated GPU is in `docs/kernel-tuning.md`
> ("`attn_split.decode_min_chunk` and `gemv.kq_fma`, forced") and
> `docs/perf/devices/rx7900xtx-amdwin.md` and
> `docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md`; the open decision on the
> XTX's floor is
> [`rx580-pr-parameters-open`](../backlog/rx580-pr-parameters-open.md).

## The lever

Decode attention is split-K: each `(row, head)`'s key range is cut into chunks,
one workgroup per chunk, then `attn_combine` merges the partials. The chunk is
`max(span/32, floor)`, where the floor is the policy's `min_chunk` — and the
glue that lets a record-once tape serve every depth: the chunk is baked from the
cache _capacity_, and each token re-derives it from the live `kv_len`.

That floor was 64 keys for every row count. At `rows == 1` it is wrong: kv below
512 is a couple of chunks, so the split pass launched `nh * 2` workgroups — 16
on an 8-head model — and each one walked a 64-key serial chain. On Polaris a
decode attention dispatch then cost ~45 us at kv 81 _and_ at kv 529, i.e. the
cost was independent of how much work it had.

## Change

Decode rows use a floor of 16 (`crate::attn_chunk::static_chunk`) instead of
`ATTN_SPLIT`'s 64: 110-ish keys is now ~7 chunks/head instead of 2. `span/32`
takes over at 512 keys where it used to at 2048, so decode is byte-identical
only from 2048 keys up; between 512 and 2047 the chunk is `span/32`, 16 to 63
keys, where it was 64. The combine's shared `wexp[1024]` cap still bounds the
count.

The floor had to move out of the shaders too. `attn_live.comp`,
`attn_decode.comp` and `attn_partial.comp`'s SELF_CHUNK arms spelled the floor
as a literal `64u` inside `max(pc.chunk, min(max(span/32, 64u), 512u))`, which
would have overridden any host-side floor. They now take it from the baked push
constant (`max(pc.chunk, min(max(span/32, 1u), 512u))`), which is what the host
already bakes. The outer `max` has to stay: past `512 * ATTN_MAX_CHUNKS` rows
the baked chunk exceeds 512, and the scratch is sized from it, so clamping the
chunk to 512 there would dispatch more chunks than `n_chunks` allows for.

## Result

Measured on an RX 580 (RADV POLARIS10), `gemma-4-E4B-it-qat-UD-Q4_K_XL`, decode
24 tokens at depth, ctx 8192, three processes each, empty config:

| depth | before (tok/s) | after (tok/s) |
| ----: | -------------: | ------------: |
|    16 |          39.24 |         45.74 |
|    64 |          44.18 |         45.28 |
|   128 |          43.90 |         44.83 |
|   512 |          43.09 |         43.50 |
|  2048 |          40.73 |         41.45 |

Per-op, static path (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`), attention only:

| depth |                            before |                                    after |
| ----: | --------------------------------: | ---------------------------------------: |
|    16 | scalar `attn_kv_bda`, 112 us x 42 | 12.8 us x 35 + 15.2 us x 7 + 5.4 us x 42 |
|    64 |        42.9 us x 35 + 51.8 us x 7 |               14.5 us x 35 + 16.9 us x 7 |
|   128 |        43.5 us x 35 + 52.6 us x 7 |               14.6 us x 35 + 17.7 us x 7 |
|   512 |        42.0 us x 35 + 52.9 us x 7 |               17.3 us x 35 + 23.3 us x 7 |

The static path's attention drops ~3x, and at depth 16 it also stops falling
back to the scalar kernel: decode there goes 39.24 -> 45.74 tok/s (+16.6%).
Shallow kv is where the old floor hurt most, because below 64 keys the split
path did not qualify at all. From 2048 keys up nothing changes.

Correctness: `attn_decode_parity` (since replaced by
`attn_decode_builds_match_their_emulation`) still passed bitwise
(`f32::to_bits`, no tolerance) on both legs — static push-constant and
record-once replay — across its 8 shapes x 12 configs, including single-key
chunks and a ring past its wrap.

## Reproduce

```sh
M=/path/to/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
for d in 16 64 128 512 2048; do
  infr bench "$M" -p 0 -n 24 -d $d -r 1 --ctx 8192 --dev Vulkan0 \
    --config <empty.toml> --json
done
```

## What this did not fix

Per dispatch, decode attention is still ~14 us for kv < 200 — far more than the
bytes justify. The kernel's cost is flat in `kv` up to ~512 and only then starts
to track work, so the next lever there is per-dispatch fixed cost, not
parallelism. Everything below looks fine and was ruled out: workgroup count (16
vs 80 workgroups changed nothing), chunk size alone (tested at 64), and the
combine (5–10 us, tracked by its own label).
