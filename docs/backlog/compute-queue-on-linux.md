# The compute-only queue on Linux: what to measure; display detection declined

2026-11-22.

**Tag:** vulkan · submit · tuning · linux · **Kind:** measurement to run,
decision

infr submits on a COMPUTE-only queue family by default where a device has one
(tuning parameter `queue.family`, default `auto`;
`VulkanBackend::pick_queue_family`). The reason is a responsive desktop: the
compositor renders on the universal family's ring, and a long forward on that
ring stalls its frames. The measurements, the recipe for repeating them and the
owner's decision against display detection are recorded in
`docs/kernel-tuning/device-memory-submit.md`, `queue.family`.

**Still not measured:** desktop responsiveness under either family, on Linux and
on Windows (no frame-time statistic was taken while a forward ran; the 4.2%
decode cost on Windows was never shown to buy a more responsive desktop), and on
Linux any GPU but the RX 7900 XTX and the Raphael iGPU. The transfer-queue
candidate is [`transfer-queue`](transfer-queue.md).

**A confound in the Windows table, not controlled.** Which GPU drove the desktop
during those runs was not recorded. The owner's reading is that the integrated
GPU showed no cost because it was not driving any display, while the RX 7900
XTX, which was, showed 4.2%. If that is right, the tuning row that sets
`queue.family = auto` for AMD integrated GPUs on the proprietary driver rests on
a measurement of an integrated GPU with no display attached. To settle it on
Windows: repeat the A/B with the monitor on the integrated GPU's output, and
again with the RX 7900 XTX driving nothing.

**`lockup_timeout` per ring on other drivers and kernels:** read only on the
amdgpu of the Linux box with the RX 7900 XTX and the Raphael iGPU (kernels
7.3.5, 7.3.6; one 2000 ms default covers every ring). Record the compute ring's
value elsewhere (`docs/kernel-tuning/device-memory-submit.md`, `queue.family`).
Two passages still say amdgpu gives compute rings a longer timeout, against that
reading: `docs/internals/dispatch.md` (the work bound's 2 s assumption) and
`docs/kernel-tuning/device-memory-submit.md` (`queue.family`). Reconcile them
with the module's documentation and the measured 2000 ms default.

**Left to do, code, not started:** the integrated-GPU rule. By rule an
integrated GPU still defaults to `graphics` (the contributor's reason: under
RADV the compute ring's hang budget measured tighter on one), with a table row
setting `auto` for the AMD proprietary driver. The owner's decision
(`docs/kernel-tuning/device-memory-submit.md`) reads as `auto` everywhere a
usable compute-only family exists. Before changing the rule (`queue.family`'s
default in `tuning/families/queue.rs`, the snapshots and
`queue_family_follows_the_device_facts`), check the contributor's hang-budget
finding on an integrated GPU under RADV, since the work bound assumes 2 s.
