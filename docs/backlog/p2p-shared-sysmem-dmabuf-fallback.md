# Shared system-memory `dma-buf` fallback between VRAM P2P and host-bounce

2026-12-30.

When `VulkanBackend::p2p_export` / `VulkanBackend::p2p_import`
(`crates/infr-vulkan/src/p2p.rs`) exports a `DEVICE_LOCAL` VRAM buffer as a
`dma-buf` on Linux `xe` + Mesa ANV, the importing device rejects all memory
types with `ERROR_INVALID_EXTERNAL_HANDLE`
([`anv-dmabuf-p2p-import-rejected`](anv-dmabuf-p2p-import-rejected.md)), so
multi-GPU transports fall back to full CPU host-bounce
(`device A -> host download -> host upload -> device B`).

- **What is open:** evaluate and prototype an intermediate fallback tier that
  exports a shared system-memory (`HOST_VISIBLE`, non-`DEVICE_LOCAL`) `dma-buf`
  buffer when `DEVICE_LOCAL` VRAM `dma-buf` import is rejected. Both GPUs would
  DMA directly to/from the same pinned system-RAM pages over PCIe without a CPU
  `memcpy` or extra staging buffer round-trip.
- **What it would take:**
  - Add an optional export path in `crates/infr-vulkan/src/p2p.rs` that
    allocates a `HOST_VISIBLE | HOST_COHERENT` (non-`DEVICE_LOCAL`) external
    buffer and exports it as `P2pHandleType::DmaBuf`, then probes `p2p_import`
    on the peer device.
  - Benchmark `tp_allreduce` (`P2pHostFence`) and `pipeline` handoff latency
    against the existing host-bounce baseline on 2× Arc A770 (`xe` + Mesa ANV)
    to verify whether eliminating the CPU copy improves real throughput.
  - Surface the tier in `infr doctor` (`crates/infr-cli/src/cmd/doctor.rs`) if
    shipped.
