# Mesa ANV (`xe` KMD) rejects cross-device dma-buf `p2p_import` on memory type 0

2026-12-30.

`VulkanBackend::p2p_import` (`crates/infr-vulkan/src/p2p.rs`) queries
`vkGetMemoryFdPropertiesKHR` for `P2pHandleType::DmaBuf` and intersects with
`req.memory_type_bits`. Originally it tried only `export.mem_type` (type 0
`DEVICE_LOCAL` on identical discrete cards). Commit `ec19043bb` added
`import_memory_type_candidates` to try all allowed memory types and latched
`AllReduceCache` (`crates/infr-vulkan/src/tp_allreduce.rs`) to host fallback on
rejection; `PipelineBackend` (`crates/infr-vulkan/src/pipeline.rs`) also latches
P2P off per session via `P2pLatch` so rejected pairs warn once instead of
re-probing on every plan/shape.

Re-testing on `994ec6e` (`netkid4ever`, `#219`) confirmed this is an upstream
Mesa ANV `xe` driver limitation requiring host-bounce for now: `p2p_import`
tried every allowed memory type and Mesa ANV rejected all of them.

- **Evidence (#219, commit `b34efab`, 2× Arc A770, Linux 6.18 `xe`, Mesa 26.2.4
  ANV):**
  `p2p_import allocate_memory (import DmaBuf fd): ERROR_INVALID_EXTERNAL_HANDLE`
  on memory type 0 (`p2p import rank1->rank0 rejected`).
- **Evidence (#219, commit `994ec6e`, `netkid4ever`, 2× Arc A770, Linux 6.18
  `xe`, Mesa `26.2.4-1ubuntu1~26.04.1` ANV):** `p2p_import` tried all 3 allowed
  memory types (`[0, 1, 2]`, `allowed=0x7`) and Mesa ANV rejected all three with
  `ERROR_INVALID_EXTERNAL_HANDLE`, confirming cross-device dma-buf import is
  unsupported in this ANV/`xe` stack and host-bounce fallback is required for
  now.
- **To do:** re-test on 2× Arc A770 when a newer Mesa ANV or Linux `xe` KMD
  release claims cross-device dma-buf import support (`#219`); keep host-bounce
  fallback until upstream supports it.
