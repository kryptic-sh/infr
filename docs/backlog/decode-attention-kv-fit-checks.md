# KV fit: paths nobody has run

2026-08-02, cut down 2027-01-02.

- **Metal and the CPU keep the estimate.** Both return `None` from
  `Backend::memory`, so the fit before the load is all they have: no re-clamp
  against measured room, and nobody has run the fit math on an Apple device.
  Metal reads `recommendedMaxWorkingSetSize` already (`infr-metal`'s `lib.rs`)
  and could implement `DeviceMemory::alloc_room` from it.
- **`infr serve --parallel N` with an automatic context** divides the fit by N
  (`SeamModel::vulkan_slot_ctx`). No run has put that together with a window the
  post-load re-clamp shrank; the one recorded run had two 40,960-token slots on
  Qwen3-1.7B, where nothing was cut.
- **The re-clamp never raises the prefill chunk on an integrated GPU**
  (`repin_ubatch_lower`), because a taller chunk can pass the watchdog. That was
  reasoned, not measured (`docs/backends/igpu.md`).
