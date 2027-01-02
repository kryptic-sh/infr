# Large staged uploads land wrong on one Raphael iGPU under AMD Windows

2026-12-01 (updated 2026-12-25).

**Verification owed on Windows.** Data corruption on small-BAR staging; trigger
removed by the memory-path upload work (`docs/internals/vulkan-memory.md`).

On mxaddict-pc's Raphael iGPU under the AMD Windows driver, a 40 MiB
`Backend::upload` came back wrong in 19 to 20 of 40 round trips: a 2 MiB block
lands 64 KiB or 1.6 MiB further on. The stored data is wrong, not the readback.
It followed staging placed in the separate 256 MiB device-local host-visible
heap; staging from system RAM gave 0 of 40. All of this is in
`docs/perf/vulkan-uma-memory.md`, "Raphael iGPU, AMD Windows driver".

Memory-path upload selection (`memory.upload = auto | direct | staged`) now pins
`Staging` and `StagingRing` to host-visible system RAM whenever a
non-device-local system staging type exists and never places staging in a
`small_bar_window` heap.

**Owed:** run `staged_40_mib_upload_round_trip_is_bit_identical` on
mxaddict-pc's Raphael iGPU under the AMD Windows driver to confirm 0/40
corruptions, then delete this item.

Known issue:
[Staged uploads land wrong under AMD Windows on one Raphael iGPU](../known-issues.md#staged-uploads-land-wrong-under-amd-windows-on-one-raphael-igpu).

The Ryzen 5 7600's Raphael under the same driver can't stand in: it has no
separate 256 MiB heap, and had 0 of 160 bad.

The heapr migration counts as done without this check (owner, 2027-01-02).
