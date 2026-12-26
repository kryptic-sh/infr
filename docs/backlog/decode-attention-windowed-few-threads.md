# The windowed head-256 decode attention may leave the A750 idle

2026-12-26.

On an Arc A750 (Mesa 26.3.3 ANV) gemma-3-1b spends more of its decode in the
windowed layers' `attn_decode_hd256_swa_dynac` than in any other attention
kernel: 58.7 and 58.2 us a dispatch at depth 4096, 41 ms of 275 ms device time
over 32 tokens (commit `8c92028a` on the contributor's fork of pull request 194,
not in this repository, 2026-12-26, `INFR_PROF_OPS=1` with `INFR_SEAM_REPLAY=0`,
order off, short, short, off). A window is 512 keys and
`attn_split.decode_min_chunk` is 64, so a dispatch is 8 chunks for each of 4
heads: 32 workgroups on 28 Xe-cores, far fewer threads than the card runs.

**Hypothesis, not tested:** the dispatch waits on memory rather than computes. A
build that has one key in flight instead of two is 1.46 times slower there, and
1.02 times in the global layers, which have more keys to spread (same profile;
`docs/kernel-tuning.md`, `attn_decode.short_pipeline`).

**To try, no kernel needed:** `attn_split.decode_min_chunk` at 32 and 16 against
64 on gemma-3-1b, `tg64` at depths 0, 4096 and 16384, alternated, with a profile
that keeps the windowed and global kernels apart. The combine pass merges more
partials, so the global layers and Qwen3 have to be timed as well. A different
chunk moves the last bits of the output: a row needs the tolerance gate, not a
bit-identity test.
