# Opening a backend takes a tenth of a 2 GB card

2026-11-30.

**Kind:** gap, measured, not attributed. Ranked above most small-card work, for
the standing goal of running any model on any hardware. On the NVIDIA MX550
(TU117, a 2 GiB card whose driver reports a 2.24 GiB device-local heap, driver
620.73.04, `INFR_DEV=Vulkan1`) opening one `VulkanBackend` raises the driver's
in-use figure from 352 MiB at idle (which matches `nvidia-smi`) to 557 MiB
before anything loads: about 205 MiB (the owner's scratch probe on 2026-11-30).
The GPU tests' settled readings with one reader backend open read 584712192
bytes (557.6 MiB) in every run of this slice. What the 205 MiB is has not been
looked at: the staging ring, scratch buffers, query pools and the pipeline cache
are the candidates. It matters twice on a small card: it comes out of every
run's room, and any test or tool that holds a second backend (a reader, a probe)
pays it again. The GPU tests now read a run's room on a backend opened for the
reading (`hostroom::opened_room`), so the cost is priced, not removed. What
would settle it: `vram()` before and after each allocation
`VulkanBackend::new_with` makes, on the MX550 and on a large card.
