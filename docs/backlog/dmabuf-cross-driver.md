# Dma-buf sharing across Vulkan drivers is refused; evidence for an upstream report

2026-11-30.

**Kind:** driver interop defect, worked around; not reported upstream.
`p2p_import` (`crates/infr-vulkan/src/p2p.rs`, `import_same_driver`) refuses an
export from a device on another Vulkan driver, so every multi-GPU transport
stages through host RAM on a mixed pair. Seen on the Linux laptop (Intel(R)
Graphics (RPL-U), Xe-LP, on Mesa ANV 26.3.1-arch1.3; NVIDIA GeForce MX550 on the
proprietary driver 620.73.04; kernel 7.3.6-arch1-1), with a 1 MiB dma-buf
export, a `p2p_import` on the other device (which succeeds, as does
`vkGetMemoryFdPropertiesKHR`), then a `copy_buffer` from the import, each
direction in its own process:

- **NVIDIA VRAM exported, ANV imports:** the copy loses the Intel device. ANV
  prints "intel: the execbuf ioctl keeps returning ENOMEM" and dumps the batch's
  BO list, the imported BO among them; the kernel log shows nothing.
- **ANV memory exported, NVIDIA imports:** no error, but the bytes read back
  wrong: 498265 of 1048576 differ, and the wrong ones read as zero.

The repro is `p2p_external_memory_probe`
(`crates/infr-vulkan/tests/interconnect_probe.rs`) with the refusal disabled. It
runs both directions in one process, so the second reports the Intel device
already lost; the per-direction results above came from a throwaway test that
ran one direction per process. Before the refusal,
`ep_matches_single_device_synthetic` lost the device the same way; with it, the
test passes there on the host-bounce transport, and `p2p_external_memory_probe`
asserts that every run on a mixed pair ends in the refusal at import.

What would let us lift it for a pair: both directions moving verified bytes
across repeated copies, in separate processes, on a named driver pair and
version, through `p2p_external_memory_probe`. Then an allow-list keyed on the
two driver ids (and a minimum version, if a fix lands in one) in place of
same-driver only. Same-driver pairs are still allowed to share memory, and are
verified only where the multi-GPU tests have run on them.
