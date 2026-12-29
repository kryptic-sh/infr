# The shipped DeepSeek V4-Flash file on the CPU: unchecked numbers, slow decode

2026-08-13.

`ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S` (98.6 GB) runs on a 64 GB machine
since 2026-11-16 (docs/perf/cpu.md, "DeepSeek-V4-Flash Q2_K_S").

**Not established: any number it computes.** The evidence is two coherent
replies. llama.cpp cannot load the file on that machine. The synthetic oracle
does not cover the quantized weights, the 64-head indexer past 2051 tokens, or
top-k selection at long context. The comparison is
[deepseek-v4-compressed](../plan/deepseek-v4-compressed.md), S8.

Speed, ranked:

1. **Decode waits on expert reads** (12 GB cache). Not built: overlapping the
   next pin wave with compute, or prefetching from the previous token's routing;
   unbuffered reads.
2. **Compute, about 0.31 s a token,** was never profiled per op on this file.
3. **A cold prefill reads every whole weight once** before the experts.
4. **Buffered reads grow the system file cache** beyond the budget
   (docs/internals/disk-streaming.md, `auto_arena_bytes`). Unbuffered reads
   (`FILE_FLAG_NO_BUFFERING`, sector-aligned) would stop it and the double
   caching.
