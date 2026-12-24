# Large staged uploads land wrong on one Raphael iGPU under AMD Windows

2026-12-01.

**Waiting on the owner** for the fix. Data corruption, cause not proven.

On mxaddict-pc's Raphael iGPU under the AMD Windows driver, a 40 MiB
`Backend::upload` came back wrong in 19 to 20 of 40 round trips: a 2 MiB block
lands 64 KiB or 1.6 MiB further on. The stored data is wrong, not the readback.
`attn_decode_parity` fails there when its GPU tests run in parallel. Weight
loads use the same kind of staging; no corruption was shown there.

It follows the staging memory: device-local host-visible memory from a separate
256 MiB heap. Staging from system RAM gave 0 of 40. Not seen on the RX 7900 XTX,
under RADV, or on the Raphael of the RX 9060 XT box, which has no such heap; and
the placement probe did not reproduce it. All of this is in
`docs/perf/vulkan-uma-memory.md`, "Raphael iGPU, AMD Windows driver".

Options:

- (a) On integrated devices, stage uploads from system RAM, which is the same
  DRAM. The 40 MiB round trip is the test, red today on that machine.
- (b) Find the cause first, with a minimal reproduction for AMD. The placement
  work in plan 25 may remove staging on this driver anyway.

No recommendation is on record.

**Owed whichever is chosen:** the same 40 iterations on that machine, before and
after heapr (the closed plan 36 S2). heapr picks the same preferred memory type,
so the defect is expected to remain; that is not measured.
