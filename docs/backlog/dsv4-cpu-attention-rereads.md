# DeepSeek V4 on the CPU: the attention reads the kept rows once per head

2026-11-16.

**Plan:** 09, § 2 item 1. Figures: docs/perf/cpu.md, "DeepSeek V4 compressed
layers" and the section after it.

- **Main cost.** `Op::Attention` runs one task per head, so V4's 64 heads each
  stream the same 512 converted rows (1 MiB of f32) twice. Group the heads that
  share a KV head into one task, load each kept row once and dot it with every
  head's query. The per-head arithmetic does not change, so
  `attention_blocks_match_one_pair_per_task_bitwise` and the two-segment
  concatenation test stay bit for bit. Every model uses this dispatch, so
  measure across models.
- **Quantized compressed caches convert a prefix.** At f16 and f32 only the kept
  rows are converted; at any other format `attn_kv::comp_rows` dequantizes up to
  the last kept row, most of the cache at 64k. Needs a per-row dequant for every
  KV format, TurboQuant's rotated blocks included.
- **V3.2's prefill has no bound on its score buffer.** It is `rows x keys` f32
  with one key per token: 320 MiB for 512 rows at 160k. V4 shrinks its chunk
  (`dsv4_emit::prefill_chunk_rows`); V3.2 does not, and was never run here.
- **Not measured:** a V4 chunk of several rows at V4-Flash's geometry
  (`dsv4_cpu_op_bench` times one decode row); the best chunk height for a long
  prompt on the real file; the per-token copy of the compressor rings;
  `dot_mn`'s 16 live accumulators on AVX2-only x86 and on NEON.
