# Add each machine's driver and tool faults to `docs/known-issues.md`

2026-12-27.

[`known-issues.md`](../known-issues.md) holds the faults that the tree recorded.
It was written by reading the tree, with little run again, so a fault that only
a machine's own notes or memory hold is missing, and most versions in it were
not checked again.

Left, each with the versions seen:

- **RADV on the RX 9060 XT:** run the two checks that its entries say were not
  repeated under Mesa 26.3.1: how long the memory usage figure lags a free, and
  whether an int8 cooperative matrix of `SINT8` x `UINT8` still hangs.
- **AMD Windows:** the driver, Windows itself and the tools there.
- **ANV and NVIDIA on the laptop:** run again, on the current driver versions
  and after the release, the entries not retried lately: the f16 round trip,
  ANV's late free figure, its read-only import and the dma-buf sharing; and on
  NVIDIA the 21 instances, the MX550's slow mode, its heap budgets and the hang
  at exit.
- **Workarounds in the code** for ANV and NVIDIA faults that do not name their
  entries yet, as the rule asks: `staging/pricing.rs`, `wait_for_reclaim` and
  `matmul_f32`'s null-handle check.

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
