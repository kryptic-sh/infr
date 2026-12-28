# What `/status` and `/metrics` do not report

2026-10-29.

- **Not checked on hardware:** the Metal and DiffusionGemma-on-Vulkan figures of
  `SeamGenerator::status`.
- **Counters are not per model** under `infr multi`: `ServeStats` is shared.
- **Not verified** with a real Prometheus scrape or `promtool check metrics`.
