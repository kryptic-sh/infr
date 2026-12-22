# Switch the remaining devices to the shadow gate

2026-12-13.

The shadow gate replaces the rows only on the devices in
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

On the two switched devices, `gpu_seam_tolerance_bonsai_q1_0`,
`gpu_seam_tolerance_exl3_qwen3` and `gpu_seam_tolerance_lfm3` have not been
audited at default tuning (their models were not cached), so their gate can fail
there on a cell nobody entered. `gpu_seam_tolerance_exl3_qwen3` fails on both
switched cards until the EXL3 graph mismatch is fixed: the
`exl3-qwen3-*-graph-mismatch` entries account for every prompt's refusal, and a
run with no prompt emulated and scored fails all the same. The deep cases
(`gpu_deep_tolerance_*`) have no shadow sweep there either, and check no known
defects: a deep defect needs a depth-scoped entry, which the table cannot
express yet, and the `gpu` mixed decode of gemma-3-1b and Qwen3.5-0.8B is
expected to fail their deep tests if the same kernels run at depth. The
`gpu_planted_*` and `gpu_seam_tolerance_goes_red_on_a_scaled_weight` tests are
owed a run on both, to show the shadow gate catches what the rows did.

Before `TABLE` can be deleted, the greedy check's token rule needs a near-tie
margin of its own: it binds on every device and still reads the row's.

Known limit to carry into each switch: the bound is `SHADOW_KL_MULTIPLE` x the
emulated offset, so a bias smaller than the emulation's own offset at a prompt
passes there (`docs/plan/23-tolerance-by-data-type.md`, S9).
