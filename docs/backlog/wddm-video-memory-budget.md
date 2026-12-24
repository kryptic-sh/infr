# Read the WDDM video-memory budget from DXGI

2026-12-13.

**Decided by the owner (2026-12-13):** replace the fixed
`memory.wddm_budget_pct` with a budget read from DXGI
(`IDXGIAdapter3::QueryVideoMemoryInfo`), with `SetVideoMemoryReservation` and
the budget-change notification, the adapter matched by LUID.

The probe ran on both AMD Windows devices (`docs/perf/vulkan-uma-memory.md`,
"The WDDM video-memory budget probe"). Left, on windows-9060xt: one fill with a
reservation held, to see whether it stops the budget contracting, then the plan.
On the RX 9060 XT `heapBudget` equalled DXGI's figure, so the plan puts to the
owner whether DXGI is needed beyond the notification. Until then
`memory.wddm_budget_pct` stays in effect; NVIDIA and Intel are in
[`wddm-cap-nvidia-intel`](wddm-cap-nvidia-intel.md).
