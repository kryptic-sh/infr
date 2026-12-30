# Speed up the CPU path for every Bonsai format

2026-12-06, updated 2026-12-30.

Owner request.

Ternary-Bonsai-1.7B `Q2_0` on a Ryzen 9 9950X3D baseline (2026-12-06) ran at
about 0.64× of llama.cpp in prefill and 0.36× in decode, falling to 0.16× at
d16384 (`docs/perf/cpu.md`, "Ternary-Bonsai-1.7B Q2_0 against llama.cpp").
Queued after [`bonsai-fork-parity`](bonsai-fork-parity.md).

Landed: zero-alloc register unpack for `Q2_0` (`1705b41a9`), the 256-bit
`avxvnni` (`vpdpbusd`) dispatch tier plus AVX2 / AVX-VNNI register-unpack
kernels for `TQ2_0`, `TQ1_0`, `PTQ1_0`, `Q1_0`, and `PQ1_0` (`7092ebc89`), NEON
kernels across all ternary/Bonsai formats (`3cb209d67`), and x86_64 cross-block
vector accumulators + 4-token batch tiling for `Q2_0`, `PQ2_0`, `PTQ1_0`,
`Q1_0`, and `PQ1_0` (plus 4-token tiling for `TQ2_0` / `TQ1_0`; +60–109% `pp512`
and +4–6% `tg128` on Ryzen 9 9950X3D, recorded in `docs/perf/cpu.md`).

Remaining:

1. **Optional repacked layout & fork benchmarks:** evaluate a repacked weight
   layout if host measurements show decode is not memory-bandwidth-bound, and
   record x86_64 / host aarch64 before/after benchmarks against the Bonsai
   llama.cpp fork (`pp512`, `tg128`, `d16384`, `d32768`) in `docs/perf/cpu.md`.
