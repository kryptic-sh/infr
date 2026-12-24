# The Windows VRAM budget is unmeasured on NVIDIA and Intel

2026-12-08.

`memory.wddm_budget_pct` (`crates/infr-vulkan/src/tuning/families/memory.rs`)
holds a Windows discrete device's memory budget at 85% of each device-local heap
by default, for every driver. Only AMD has rows: the RX 7900 XTX contracted from
about 97% to about 85% (commit `14c49034`), and the RX 9060 XT kept about 92.5%
(`amd-proprietary-rdna4-wddm-budget-90`). Nobody has measured whether the NVIDIA
or Intel Windows driver's `heapBudget` contracts, so an MX550 (2 GiB) may lose
about 300 MiB it could use. To finish: run `INFR_PROF_VRAM=1` with
`INFR_TUNE=memory.wddm_budget_pct=100` on office-infr's MX550 and Xe1 under
Windows, read how `heapBudget` moves from idle to a loaded long run, and add a
row per driver only where it holds above 85%. Rows cannot key on the OS
([`mx550-rows-on-windows`](mx550-rows-on-windows.md)), which is harmless here
since the parameter is read only on Windows. Needs hardware we do not have on
Windows.
