# A run started right after another paged its experts

2026-11-25.

**Kind:** shipped 2026-12-02, with the items below still open — the former plan
14 (closed 2026-12-08) shipped the bounded start-up re-read
(`settle_vram_reading`), the placement label, promotion at safe points, and the
pager drop that restores decode replay. The mechanism the code comments cite
(the stale `heapBudget - heapUsage` read, the cost of paging, the declined
options) is in `docs/internals/disk-streaming.md`, §3.8 "Placement".

Left, none measured or built:

- What "held by others" reads on an idle RX 7900 XTX and on the integrated GPU;
  a driver that holds back a constant share would arm the wait on every paged
  start there.
- Whether the context clamp before the load (`kv_fit_ctx`, `vulkan_slot_ctx`) is
  also hit by the stale read (`docs/internals/disk-streaming.md`, §3.8), and
  whether the dense-streaming automatic tier, which has the same single read,
  should reuse `settle_vram_reading`.
- Whether every static execute waits before returning, and how the MTP trunk's
  backend is scoped (matters only if promotion ever runs inside a long call).
- **Open:** whether the host tier should be dropped with the pager under an
  explicit `INFR_DRAM_CACHE`. Releasing the tier's pages to the OS needs
  [kv-disk-store](../plan/kv-disk-store.md) R3 (a shrinkable arena) first, or
  drop the tier with a log line until then.
