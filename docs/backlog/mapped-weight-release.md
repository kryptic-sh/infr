# Releasing mapped weights on the discrete GPU: commit charge and what is not released

2026-11-15.

**Tag:** vulkan · memory · **Blocked on:** nothing

- **Commit charge is still about the model's size.** `Private Bytes` of the
  serve processes in `docs/setup.md`, "Windows memory accounting", was 1.9 GB
  (Qwen3-1.7B), 2.7 GB (SmolLM3) and 4.1 GB (LFM3 F16) with a private working
  set of about 0.24 GB in each, with or without the release (same section), so
  it is committed but not resident: most likely the driver's commit for the
  device-local weight allocations. It does not lower available memory, but it
  counts against the commit limit, which is what
  [`windows-leftovers`](windows-leftovers.md)'s `os error 1455` (paging file too
  small) runs out of. Not investigated further.
- **Not released:** weights the loader rewrites (`WBytes::Owned`: the qwen2 q/k
  permute, the conv and MLA dequants, BitNet) leave their source pages resident;
  the multi-GPU binders (pipeline, tensor and expert parallel) and MTP's weight
  set do not release; a unified-memory device does not either, where the mapped
  pages are part of `UNIFIED_RESIDENT_FACTOR` and releasing them was not
  measured. macOS and the BSDs answer `Unsupported` (macOS's `MADV_DONTNEED` is
  a priority hint whose effect nothing here can observe).
- **Linux is only CI-verified** (`infr-plat`'s and `infr-gguf`'s unit tests:
  `madvise(MADV_DONTNEED)` and `/proc/self/pagemap`); no model has been run
  there with the release. Linux's `MemAvailable` already counts part of the page
  cache, mapped pages included, so the gain there may be smaller than on
  Windows; not measured.

- **Left from the review of the release (2026-11-16), none a wrong result:**
  `vulkan_moe_binder` builds a `PageReleaser`, and so spawns and joins a thread,
  on every call, including every Diffusion-Gemma denoise step and prefill, where
  it releases nothing (start the thread on the first release instead);
  `release_mapped_pages` warns once per weight on an error, which can be
  hundreds of identical lines per load (warn once per binder); every fresh
  binder releases again, so a CPU resident on the same model re-faults the file
  after each one-shot GPU call, and a re-upload after a state reset reads from
  standby or disk; a tied `token_embd.weight` read by the host gather is
  released and then faulted back whole once.
