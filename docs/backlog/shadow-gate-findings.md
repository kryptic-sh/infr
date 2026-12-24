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
- **The RX 7900 XTX under AMD Windows** has had no shadow run.
- **What the RX 9060 XT (RADV) gate run of 2026-12-24 (`70cb7b8e`) left open.**
  Its `UNEXPECTED` lines: mixed phases
  ([`rdna-mixed-phase-switch`](rdna-mixed-phase-switch.md)), and Gemma-3 `gpu`
  and `gpu-ub32` prompt 0 first-position `kl_max` and `kl_mean` over their
  bounds. And the stale entry below.
- **`lfm3-q4-gpu-prefill-mixed-3way-rdna4` is stale** on the RX 9060 XT (RADV)
  at `70cb7b8e` and at `f9f6138c`, so `gpu_seam_tolerance_lfm3_q4` fails there
  until this is resolved. Prompt 0's prefill now mixes F16-operand and Int8/b32
  only: the F32 `native_q4k` the entry names is gone. `8bef1c62` is the likely
  cause, not proven. It takes confirming that (run the prompt with the old
  `mmv_mrow` thresholds and see the F32 kernel return), then replacing the entry
  with one for what the run mixes now, or removing it.
- **`gemma3-1b-gpu-float-ub32-decode-kl-max-rdna4-win` is stale** on the RX 9060
  XT under AMD Windows (driver 26.12.1) at `70cb7b8e` and at `f9f6138c`, cause
  unknown, so the Gemma-3 gate fails there until it is resolved.
