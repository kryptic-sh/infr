# What `/status` and `/metrics` do not report

2026-10-29.

- **Device, context and memory are `null`** for every model served through
  `SeamGenerator` (CPU, Metal, DiffusionGemma): they sit behind the lock a
  generation holds. Capture device and context at construction, and read memory
  without the lock: `infr_plat::mem::available()` for the CPU, the working-set
  budget for Metal.
- **No latency histograms.** Time to first token and total time exist per
  request (`ReqRecord`), but only totals are exported.
- **Counters are not per model** under `infr multi`: `ServeStats` is shared.
- **`infr_prompt_tokens_total` counts newly prefilled tokens only.** There is no
  counter for total or cached prompt tokens, though `ChatOutcome` has both.
- **A failed request's partial tokens** are in the periodic log line but not in
  the counters.
- **Not verified** with a real Prometheus scrape or `promtool check metrics`.
