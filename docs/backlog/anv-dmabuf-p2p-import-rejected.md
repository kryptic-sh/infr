# Mesa ANV (`xe` KMD) rejects cross-device dma-buf `p2p_import` on memory type 0

2026-12-30.

`VulkanBackend::p2p_import` (`crates/infr-vulkan/src/p2p.rs`) queries
`vkGetMemoryFdPropertiesKHR` for `P2pHandleType::DmaBuf`, intersects with
`req.memory_type_bits`, then tries only one memory type index — preferring
`export.mem_type`, which on identical discrete cards is type 0 (`DEVICE_LOCAL`).
On a rejection it falls back to host RAM for that transport without trying other
allowed memory type bits or remembering the refusal.

- **Evidence (#219, commit `b34efab`, 2× Arc A770, Linux 6.18 `xe`, Mesa 26.2.4
  ANV):**
  `p2p_import allocate_memory (import DmaBuf fd): ERROR_INVALID_EXTERNAL_HANDLE`
  on memory type 0 (`p2p import rank1->rank0 rejected`), forcing host-bounce
  across the identical-driver pair.
- **To do:** try remaining compatible memory type bits from
  `vkGetMemoryFdPropertiesKHR`
  (`fd_props.memory_type_bits & req.memory_type_bits`) when `allocate_memory`
  rejects `export.mem_type`, check with `p2p_external_memory_probe` whether
  ANV/`xe` accepts a non-0 type for cross-GPU dma-buf, and cache pair refusals
  so `AllReduce` / `PipelineBackend` do not re-probe after a refusal.
