# DeepSeek V4 on the CPU: remaining attention and prefill work

2026-11-16.

**Plan:** 09, § 2 item 1. Figures: docs/perf/cpu.md, "DeepSeek V4 compressed
layers" and the section after it.

- **Not measured:** a V4 chunk of several rows at V4-Flash's geometry
  (`dsv4_cpu_op_bench` times one decode row); the best chunk height for a long
  prompt on the real file; the per-token copy of the compressor rings;
  `dot_mn`'s 16 live accumulators on AVX2-only x86 and on NEON.
