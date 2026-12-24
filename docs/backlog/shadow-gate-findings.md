# Shadow-gate findings: the entries and runs still owed

2026-12-11.

The findings are in `docs/testing/gpu-tolerance.md`, "Shadow sweeps by device".
The `KNOWN_DEFECTS` entries that cite this item excuse them until they are fixed
or go stale.

Owed:

- **Entries for the RX 7900 XTX and the Raphael iGPU under RADV.** The runs of
  2026-12-13 printed LFM3-Q4 and Qwen3.5 on both, and ERNIE-Q4 on the iGPU, as
  `UNEXPECTED` (mixed phases and `NotEmulated`; subsection "linux-xtx"), and
  `defects.rs` has no entry for them. The emulation has since changed to work
  per forward, so rerun those cells before entering them. The XTX's ERNIE-Q4
  needs none.
- **The RDNA4 notes.** The ERNIE, LFM3-Q4 and Qwen3.5 RDNA4 entries say the
  model "has never been run on another device". That is false since those runs:
  say what the other devices showed.
- **The RX 7900 XTX under AMD Windows** has had no shadow run.
- The RX 9060 XT (RADV) rerun with these entries is part of the one in
  [`precision-s2-gaps`](precision-s2-gaps.md). Expect 0 `UNEXPECTED` and 0
  `STALE` lines.
