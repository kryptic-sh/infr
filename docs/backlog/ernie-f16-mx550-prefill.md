# ERNIE-4.5-0.3B-PT F16 prefill trails llama.cpp on the MX550

2026-12-28.

**Kind:** Vulkan performance gap, not diagnosed. The 2026-12-28 sweep
(`docs/perf/devices/mx550.md`, Run 5) has these cells, infr / `llama.cpp`, with
steady reps:

- `pp16@d4k` 0.503 (345 / 685 t/s);
- `pp16@d0` 0.554;
- `pp8@d4k` 0.638;
- `pp512@d0` 0.709;
- `pp512@d4k` 0.845;
- `pp8@d0` 0.799;
- `pp4@d4k` 0.866.

The page's Lagging table has the rest.

**Next:**

1. On `pp512@d16384` alone, which has infr-only slow reps
   ([diagnosis](../internals/dispatch.md#the-mx550s-slow-mode-under-sustained-prefill-2026-12-01-to-2026-12-28)):
   `submit.early_dispatches=0` against the default, and a much larger
   `submit.budget_ms`, with a profile of that cell.
2. A per-op profile of `pp16` and `pp512`, and which kernel and row route each
   takes (multi-row f16 GEMV or GEMM).

The tolerance bounds stay as they are.
