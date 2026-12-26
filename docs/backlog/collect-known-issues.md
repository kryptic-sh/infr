# Add each machine's driver and tool faults to `docs/known-issues.md`

2026-12-27.

[`known-issues.md`](../known-issues.md) holds the faults that the tree recorded.
It was written by reading the tree, not by running anything, so a fault that
only a machine's own notes or memory hold is missing, and no version in it was
checked again.

Left, each with the versions seen:

- **RADV on the RX 9060 XT:** the faults of that driver and of the tools on its
  machines.
- **AMD Windows:** the driver, Windows itself and the tools there.
- **ANV and NVIDIA on the laptop:** both drivers, and whether each entry that
  names them still happens.

Candidates left out, to add or drop once somebody knows more:

- A pipeline cache blob that hung the GPU on every launch
  (`infr_core::kernel_cache`): whether the driver or our shader was at fault is
  not recorded.
- RADV runs cooperative-matrix SPIR-V with the feature bit off
  (`adapter/lower/attention/route.rs`): permissive, for invalid use.
- RADV's device-local heap on an iGPU is not enforced
  ([`backends/igpu.md`](../backends/igpu.md)): surprising, perhaps not a fault.
- `%Z` in `strftime` on a non-English Windows: read in the UCRT's source, never
  seen ([item](strftime-zone-name-windows.md)).
- rustc rejects `#[inline(always)]` beside `#[target_feature]`
  (rust-lang/rust#145574): a language restriction.
