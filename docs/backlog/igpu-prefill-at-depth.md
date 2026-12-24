# The AMD iGPU trails llama.cpp on prefill at depth

2026-11-10.

Under RADV the Raphael iGPU is level with llama.cpp on shallow prefill and ahead
on decode, but behind at depth: Qwen3-0.6B Q4_K_M reads 61 against 79 t/s at
pp512@d16k and 64 against 92 at pp4@d4k
(`docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`). RDNA2 has no cooperative
matrix, so prefill runs on the dp4a and f16-warp kernels.

To do:

- Profile pp512 at 16k and 32k and attack the largest op. The `@d32k` cells are
  owed.
- Measure a prefill chunk above 128 rows on 2 CUs (`submit.ubatch_rows`).
  `integrated_ubatch_rows` says GPU time is nearly flat in the row count and
  that splitting the submit is the watchdog fix, so 128 probably costs
  throughput.
- Re-audit how much room the unified-memory placement (`4771cda`) leaves; the
  campaign asked for it and it was not done.
- Check whether the default context still falls to `MIN_SESSION_CTX` on models
  that have room. Seen in the survey, not re-checked since.

Never let a timeout kill `infr` mid-submit on the iGPU
(`docs/backends/igpu.md`).
