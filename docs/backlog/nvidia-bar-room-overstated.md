# On the MX550 a freed device-local block raises the guard's room about three times its size

2026-12-16.

**Tag:** vulkan · memory · nvidia

office-infr, diagnosing the closed plan 36 S4b's MX550 spill regression: freeing
one 4 MiB empty device-local block moved heap 0's usage by -4 MiB and heap 2's
(the 246 MiB `DEVICE_LOCAL | HOST_VISIBLE` BAR heap) usage by -4 MiB and budget
by +4 MiB. The guard sums the device-local heaps, so its room rose by about 12
MiB. The fix in `15b45dfe` makes the KV pricing and the placement read the same
figure after the release, so they agree, but both still read that sum, and
`DeviceMemory::alloc_room` overstates the room on this driver by the BAR heap's
movement. Not measured beyond that one case. To act on it: decide whether the
guard should count the BAR heap's budget at all on NVIDIA. The same small BAR
heap contention also caused the retired `pool::differential_tests` to fall back
on the second allocator, and linux-9060xt saw it end S4b's settle wait early on
the MX550 (harmless there).

Known issue:
[Two frees on the NVIDIA MX550 moved the room about three times their size](../known-issues.md#two-frees-on-the-nvidia-mx550-moved-the-room-about-three-times-their-size).
