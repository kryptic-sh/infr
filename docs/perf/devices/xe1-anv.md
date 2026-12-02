# Intel Xe1 (RPL-U iGPU) — Mesa ANV

Performance figures recorded on this device. No full sweep has been run here
yet, so this file carries the individual measurements that exist: kernel and
tuning A/Bs, depth-shaped runs, and the rows copied out of the backlog where the
figure was first recorded. Each entry names its metric, the model or shape, the
driver version and the date, and keeps the raw number beside any ratio
(AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Measurements

### Baseline against llama.cpp

2026-11-28; Mesa ANV, version not stated in the source. llama.cpp `9fa7a33cb`
(`ref/llama.cpp`, Vulkan backend, `-ngl 99`) against infr `53d15f19`, all three
models Q4_K_M, `-r 3`, alternated over two rounds in a quiet window at load
average 0.08 to 1.19; `llama-bench -p 512 -n 0` and `-p 0 -n 128`, and the same
flags to `infr bench --dev Vulkan0 --json`. "infr i8" is one more round of infr
with `INFR_TUNE=device.i8_dot=true` (load under 1).

| model, test         | llama.cpp     | infr        | infr i8 |
| ------------------- | ------------- | ----------- | ------- |
| Qwen3-1.7B pp512    | 523.24/519.89 | 13.14/13.15 | 148.33  |
| Qwen3-1.7B tg128    | 15.73/15.74   | 10.25/10.27 | 16.65   |
| Llama-3.2-1B pp512  | 741.42/746.40 | 22.31/22.37 | 212.12  |
| Llama-3.2-1B tg128  | 20.82/21.61   | 14.23/14.34 | 20.96   |
| gemma-3-1b-it pp512 | 768.79/776.74 | 15.83/15.85 | 345.20  |
| gemma-3-1b-it tg128 | 20.02/20.11   | 9.09/9.08   | 16.82   |

### K-quant prefill off the dp4a tile

`intel-xe-lp-anv-integrated-no-dp4a-kq`, 2026-11-29; Mesa ANV, version not
stated in the source. pp512 on two codes:

- Qwen3-1.7B: 306.73/306.43 t/s.
- Llama-3.2-1B: 442.48/442.10 t/s.
- gemma-3-1b: 371.42/370.79 t/s.

### gemma-3 decode gain from the RoPE table

2026-11-28; Mesa ANV, version not stated in the source.
`--set kernels.vulkan.tune.device.i8_dot=true`, quiet machine, builds
alternated. gemma-3-1b-it Q4_K_M tg128 went from 15.2 to 18.2 t/s
(`infr bench -p 0 -n 128 -r 3`, two rounds each); the build before the RoPE work
ran at 15.0. Exec time per token went from 65.4 to 54.3 ms. In prefill,
`qk_norm_rope` went from about 20 µs to 8 µs a dispatch.

### Replay against static decode at depth

2026-12-02; Mesa 26.3.1 ANV. Qwen3-0.6B Q4_K_M tg64, f16 KV, three alternated
rounds under `agent-lock perf`: the static split at `c34d1e8c`
(`INFR_SEAM_NO_REPLAY=1`) against the replayed default at `440c828e`.

- End to end: d16384 8.1/8.2/7.6 against 7.3/7.4/7.3 t/s; d32768 3.8/4.4/4.4
  against 3.5/3.5/3.5; d4096 18.8/19.2/19.0 against 19.8/19.3/19.2.
- Per op (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`, both binaries, one run):
  d32768 pass 1 is 7.2 ms a call as `attn_decode` and 9.0 ms as
  `attn_decode_dynac`; the combine is 58 against 59 µs.
- Isolated, one backend and one input, 28 layers' caches at Qwen3-0.6B's shape
  (16 query heads, 8 KV heads, hd 128), the two call paths alternated, µs a
  call, static against replay: d32768 7564/7655/7770 against 9751/9810/9740
  (+28%), d16384 3572/3476/3479 against 3727/3644/3704, d4096 792/772/786
  against 790/795/825. With `attn_split.decode_gqa_heads` 2 the gap is gone
  (d32768 6538/6400/6380 against 6374/6450/6430).

### `gemv.kq_fma` decode A/B

Measured 2026-11-27; Mesa ANV, version not stated in the source. With the
`device.i8_dot` row on, `-r 3`, alternated, load under 1.6:

- Qwen3-1.7B Q4_K_M tg128: 10.18/10.20 → 19.14/19.18 t/s.
- gemma-3-1b tg128: 9.13/9.12 → 9.58/9.59 t/s.

### `attn_nc_fa.gqa_heads` prefill A/B

2026-11-30; Mesa ANV 26.3.1.
`infr bench <gguf> --dev D -p 512 -n 0 -d DEPTH -r REPS`,
`INFR_TUNE=attn_nc_fa.gqa_heads=G`, G = 1 and 2 in three rounds ordered 1 2 / 2
1 / 1 2; 128-row prefill chunks; pp reps 3 / 2 / 1 at d0 / d8192 / d32768.
Qwen3-1.7B (16/8 heads) pp512: d0 296.8 → 287.4 (−3.2%), d8192 114.1 → 115.1
(+0.9%), d32768 34.1 → 34.5 (+1.1%); tg64 d0 and d8192 +0.0% and +0.3%.
