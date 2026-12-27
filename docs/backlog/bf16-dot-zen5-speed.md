# The BF16 dot's speed is unmeasured on Zen 5 and at depth

2026-12-27.

Open, with the AVX-512F dot and `unsloth/Qwen3-0.6B-GGUF:BF16`:

- `pp512` and `tg128` on the 9950X3D, against `kernels.cpu.reference=true` and
  llama.cpp. The old figure in [`perf/cpu.md`](../perf/cpu.md) was the removed
  `vdpbf16ps` kernel's.
- `pp512@d16384` and `pp512@d32768`, on any machine: none has them.

The numbers go in the same page.
