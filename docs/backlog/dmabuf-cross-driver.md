# Dma-buf sharing across Vulkan drivers: what is left

2026-11-30.

`p2p_import` refuses an export from a device on another driver; the fault and
its repro are in
[Sharing a dma-buf between ANV and the NVIDIA driver fails](../known-issues.md#sharing-a-dma-buf-between-anv-and-the-nvidia-driver-fails).

- **Report it upstream** (owner, 2027-01-02): run the repro again on current
  drivers first, on the laptop with the Intel Xe1 and the MX550, one direction
  per process. If it still fails, report it, to each driver's own tracker.
- **Same-driver pairs** are allowed to share memory, and are verified only where
  the multi-GPU tests have run on them. The check is owed for the others; on 2×
  Arc A770 under Mesa ANV 26.2.4 (`xe`), sharing VRAM is refused and system
  memory is shared instead
  ([`anv-dmabuf-p2p-import-rejected`](anv-dmabuf-p2p-import-rejected.md)).
- **Lifting the refusal** for a mixed pair needs both directions moving verified
  bytes across repeated copies, in separate processes, through
  `p2p_external_memory_probe`. Then an allow-list keyed on the two driver ids
  (and a minimum version, if a fix lands in one) replaces same-driver only.
