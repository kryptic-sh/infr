# One KV buffer of placement granularity, unmeasured on large-buffer devices

2026-12-12.

**Tag:** vulkan · perf · **Blocked on:** an RX 7900 XTX machine (not measurable
on office-infr)

`kv_stays_in_vram` holds one buffer's commitment free past the spill reserve, so
a device that commits more than a buffer's price cannot eat it
([`mx550-vram-reserves`](mx550-vram-reserves.md)). On the MX550 a KV buffer is
small; on the RX 7900 XTX and the iGPUs it is tens of MiB, so the rule costs up
to one whole KV buffer of device placement per cache and moves that much
attention traffic to PCIe per token. Nothing was measured on those devices, and
the MX550's measured overshoot is about 426 kB (416 KiB) per buffer, so a whole
buffer is a large margin.

Not measurable on office-infr: the Xe1 is unified memory, where `kv.overflow`
does nothing, and the MX550's buffers are small enough that the margin is
uninteresting there — the item needs the XTX (or another discrete card with
large KV buffers).

What would settle it: the `kv.overflow` `tg` cells at depth on the XTX,
alternated against a build where the rule is a fixed small slack, with both
tools' raw t/s; if the buffer-sized rule loses, price the overshoot as a
constant instead.
