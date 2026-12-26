# Loose ends of the shared `VkInstance`

2026-11-30.

**Kind:** review findings outside the shared-instance change; not fixed.

- The comment on `unsafe impl Send/Sync for VulkanShared` says the handles are
  safe "when accessed through our Mutexes"; the instance (`SharedVk`) is now
  shared with no mutex, so the comment no longer says why the impls are sound.
- With one instance for the process, whether a GPU that appears after it was
  created gets listed depends on the loader re-enumerating physical devices on
  that instance. Not checked on any driver.
- `many_backends_keep_their_device`
  (`crates/infr-vulkan/tests/many_backends.rs`) matches the device by name, not
  UUID, so two identical GPUs would pass as one.
- On RADV (Raphael iGPU, Mesa 25.3.5) the shared instance makes a small usage
  lag after a backend is dropped show up more often. RADV lagging this process's
  frees predates it ([`pooled-block-charge-left`](pooled-block-charge-left.md);
  [`anv-uma-budget-guard`](anv-uma-budget-guard.md), "Back-to-back opens"), but
  linux-9060xt-infr's probe (2026-11-30) saw the dropped backend's 52 MiB still
  counted at the next backend's first reading in 4 of 5 runs with the shared
  instance, gone 100 ms later, against one 4 MiB blip in 5 runs on `main`. That
  broke `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`, whose
  `fill_to` now settles the room it sizes on (`infr_testkit::settle::settled`).
  With it, the test passed 11 of 11 isolated runs there, and the settle saw a
  first reading 64 to 70 MiB below the settled room in 9 of them
  (linux-9060xt-infr, 2026-11-30). The library does not settle: settling the
  budget once in `VulkanBackend::new_with` after a backend of the same device
  was dropped would cover every caller, where
  [`tolerance-gate-vram-settle`](tolerance-gate-vram-settle.md)'s options cover
  only `tolerance::gate`; or leave it, since it fails toward less room.

Known issue:
[RADV's memory usage figure lags a process's own frees](../known-issues.md#radvs-memory-usage-figure-lags-a-processs-own-frees).
