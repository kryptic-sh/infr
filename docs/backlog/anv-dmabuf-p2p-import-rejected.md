# Mesa ANV (`xe` KMD) rejects cross-device dma-buf `p2p_import` on memory type 0

2026-12-30.

`VulkanBackend::p2p_import` (`crates/infr-vulkan/src/p2p.rs`) queries
`vkGetMemoryFdPropertiesKHR` for `P2pHandleType::DmaBuf` and intersects with
`req.memory_type_bits`. Originally it tried only one memory type index
(`export.mem_type`, which on identical discrete cards is type 0 `DEVICE_LOCAL`)
and fell back to host RAM without trying other allowed memory type bits or
remembering the refusal.

Commit `ec19043bb` landed `import_memory_type_candidates`
(`crates/infr-vulkan/src/p2p.rs`) iterating `vkGetMemoryFdPropertiesKHR`
`memoryTypeBits` (`fd_props.memory_type_bits & req.memory_type_bits`, preferring
`export.mem_type` / device-local first when allowed, then remaining compatible
types such as host-visible) and `AllReduceCache`
(`crates/infr-vulkan/src/tp_allreduce.rs`) latching `p2p_enabled = false` on
host fallback. This item stays open awaiting 2× Arc A770 re-test confirmation
on issue `#219`.

- **Evidence (#219, commit `b34efab`, 2× Arc A770, Linux 6.18 `xe`, Mesa 26.2.4
  ANV):**
  `p2p_import allocate_memory (import DmaBuf fd): ERROR_INVALID_EXTERNAL_HANDLE`
  on memory type 0 (`p2p import rank1->rank0 rejected`), forcing host-bounce
  across the identical-driver pair.
- **To do:** re-test on 2× Arc A770 (`xe` KMD + Mesa ANV, `#219`) with
  `p2p_external_memory_probe` and TP/EP runs to confirm whether
  `import_memory_type_candidates` succeeds on a non-0 memory type for cross-GPU
  dma-buf or still falls back to host RAM, and cache pair refusals in
  `PipelineBackend` as well if it still re-probes after a refusal.
