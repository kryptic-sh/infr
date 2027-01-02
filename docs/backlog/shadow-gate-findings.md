# Shadow-gate findings: the entries and runs still owed

2026-12-11.

The findings are in `docs/testing/gpu-tolerance/shadow-sweeps.md`, "Shadow
sweeps by device". The `KNOWN_DEFECTS` entries that cite this item excuse them
until they are fixed or go stale.

Owed:

- **Entries for the RX 7900 XTX and the Raphael iGPU under RADV.** The runs of
  2026-12-13 printed LFM3-Q4 and Qwen3.5 on both, and ERNIE-Q4 on the iGPU, as
  `UNEXPECTED` (mixed phases and `NotEmulated`; subsection "linux-xtx"), and
  `defects.rs` has no entry for them. The emulation has since changed to work
  per forward, so rerun those cells before entering them. The XTX's ERNIE-Q4
  needs none.
- **The RX 7900 XTX under AMD Windows** has had no shadow run.
- **What the RX 9060 XT (RADV) gate run of 2026-12-24 (`70cb7b8e`) left open.**
  Its `UNEXPECTED` lines: mixed phases
  ([tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9), and Gemma-3
  `gpu` and `gpu-ub32` prompt 0 first-position `kl_max` and `kl_mean` over their
  bounds.
- **Intel Arc A750 (Mesa 26.3.3 ANV) ERNIE-Q4 `gpu` prompt 1 decode under
  `attn_decode.g4_rowsplit` (2026-12-28).** Enabling row-split 4-head decode on
  discrete Xe1 moves `gpu` prompt 1 decode `[Int8]` `kl_max` from `6.6166e-3`
  (pass) to `2.5306e-2` at position 60, over the advisory shadow bound
  `2.2115e-2` (`kl_mean 2.0203e-3 -> 3.1677e-3 <= 3.7541e-3`, binding table rows
  and `76/76` Int8 greedy pass; recorded in
  `docs/testing/gpu-tolerance/shadow-sweeps.md`, "Intel Arc A750 ANV:
  `attn_decode.g4_rowsplit` on ERNIE-Q4"). No `KNOWN_DEFECTS` entry yet; must be
  settled before the shadow gate becomes binding.
