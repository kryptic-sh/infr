# Make the shadow gate binding on the remaining devices

2026-12-13.

The shadow gate binds only on the devices in
`tolerance::switch_over::SWITCHED_DEVICES` (an integrated Intel Xe1 under ANV
and the NVIDIA MX550, both without 16x16x16 f16 cooperative matrices). On every
other device an `UNEXPECTED` line is logged and the run stays green, so a cell
the `TABLE` row allows, or a known-defect entry with too low a ceiling or too
narrow a scope, goes unseen there.

Open, each a sweep of the device at default tuning (cells from forced overrides,
such as `gemm.float_coopmat=true` on RADV, do not count), its `UNEXPECTED` cells
fixed or entered as known defects, and then its `SWITCHED_DEVICES` entry:

- RDNA2 and RDNA3 under RADV (Raphael, RX 7900 XTX): also waiting on
  [`int8-floor-lane-layouts`](int8-floor-lane-layouts.md),
  [`rdna-mixed-phase-switch`](rdna-mixed-phase-switch.md) and their unentered
  cells ([`shadow-gate-findings`](shadow-gate-findings.md)).
- RDNA4 under RADV (RX 9060 XT): the full rerun
  [`shadow-gate-findings`](shadow-gate-findings.md) owes.
- AMD Windows (RX 9060 XT, Raphael, RX 7900 XTX): a sweep on the current tree;
  the XTX has no shadow run there.
- Every other card, Arc Alchemist and the other pre-Turing NVIDIA cards
  included, and every other architecture and driver: no sweep.

On the two switched devices, `bonsai-1.7b-q1_0`, `exl3-qwen3-0.6b-3.0bpw`,
`lfm3-q4` and `lfm3-f16` have not been audited at default tuning, so their gate
can fail there on a cell nobody entered. Audit them and fix or enter what they
report.

Known limit to carry into each switch: the bound is `SHADOW_KL_MULTIPLE` x the
emulated offset, so a bias smaller than the emulation's own offset at a prompt
passes there (`docs/plan/23-tolerance-by-data-type.md`, S9).
