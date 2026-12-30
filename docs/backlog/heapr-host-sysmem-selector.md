# Delegate P2P host-sysmem memory-type selection to `heapr-vulkan`

Date: 2026-12-31

## What is open

`crates/infr-vulkan/src/p2p.rs` allocates external-memory `dma-buf` export and
import buffers (`Backing::External`) directly with `vkAllocateMemory` because
Vulkan requires dedicated non-pooled `VkDeviceMemory` allocations chained with
`VkExportMemoryAllocateInfo` / `VkImportMemoryFdInfoKHR`. That allocation and fd
lifecycle belongs in `p2p.rs`, not in `heapr::Heap`.

However, `select_export_memory_type` (`P2pPlacement::HostSysmem`, introduced in
`752a39786`) duplicates Vulkan memory-type selection outside `heapr-vulkan`
because `heapr_vulkan::Location` (`GpuOnly`, `CpuToGpu`, `GpuToCpu`) has no
selector for host-visible, host-coherent system RAM that excludes `DEVICE_LOCAL`
(e.g. ReBAR VRAM on discrete GPUs). As a result, `select_export_memory_type`
also misses `heapr-vulkan`'s `is_feature_gated` filter (`PROTECTED`,
`DEVICE_COHERENT_AMD`, `TILE_MEMORY_QCOM`).

## What it would take

1. In `kryptic-sh/heapr` (`heapr-vulkan`), add a memory-type selector for
   non-`DEVICE_LOCAL` host-visible + host-coherent system RAM (either a new
   `Location` variant or a helper alongside `memory_type_for`) that applies
   `is_feature_gated` and falls back to any host-visible + host-coherent type on
   UMA devices.
2. Bump `heapr-vulkan` in `infr` and replace the hand-rolled loop in
   `select_export_memory_type` (`crates/infr-vulkan/src/p2p.rs`) with the
   `heapr-vulkan` selector.
