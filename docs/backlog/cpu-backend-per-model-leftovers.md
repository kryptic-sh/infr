# What keeping one CPU backend per model left

2026-11-14.

A `SeamModel` keeps its CPU backend, paged store and weights between generations
(`seam::CpuResident`).

- **Not measured, repack cache:** its gain on models with a fused
  `ffn_gate_up_exps` (gemma-4 26B-A4B, DiffusionGemma). It now lives as long as
  the model, up to `kernels.cpu.repack_mib`, and never evicts.
- **Not measured, DiffusionGemma's Q6_K `lm_head`:** it is packed again on every
  denoise step since the session pack cache (about 740 MB) was removed. If that
  costs speed, bring the pack back per backend, bounded like the repack cache.
- **The spin pool is rebuilt per generation**, because a kept one prefilled
  about 10% slower (`docs/perf/cpu.md`). Cause unknown; finding it would save
  the thread start on every request.
- **An idle model keeps its memory:** the paged arena, rewritten weights and
  dequantized norms. Whether to page and the arena's size are decided once, at
  the first CPU generation. Only dropping the model frees it. A method that
  empties the slot would be small; nothing outside tests needs it yet.
- A generation that starts while another holds the backend opens its own and
  drops it afterwards. `infr serve` does not reach this.
- **`paging.stats` counts are cumulative** since the model's first CPU
  generation, not per request.
- **Some paths still build a backend per call:** `generate_cpu_reference` (the
  oracle path), the CPU MTP path (`mtp::backends`), the `verify_dense_cpu`
  family, and the overflow generation (with its own paged arena if `paging.dram`
  asks for one).
