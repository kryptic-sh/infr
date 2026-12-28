# Switch devices to the shadow gate

2026-12-13.

The shadow gate replaces the rows only on the devices in
`tolerance::switch_over::SWITCHED_DEVICES`, which lists none yet. On every other
device an `UNEXPECTED` line is logged and the run stays green, so a cell the
`TABLE` row allows, or a known-defect entry with too low a ceiling or too narrow
a scope, goes unseen there.

Open, each a sweep of the device at default tuning (cells from forced overrides,
such as `gemm.float_coopmat=true` on RADV, do not count), its `UNEXPECTED` cells
fixed or entered as known defects, and then its `SWITCHED_DEVICES` entry:

- An integrated Xe1 under ANV and the MX550, their keys ready in
  `CANDIDATE_DEVICES`: moving them over is the change that switches them.
- RDNA2 and RDNA3 under RADV (Raphael, RX 7900 XTX): also waiting on
  [`int8-floor-lane-layouts`](int8-floor-lane-layouts.md) and their unentered
  cells ([`shadow-gate-findings`](shadow-gate-findings.md)). Both need a rerun
  now that a mixed phase is scored
  ([the mixed-phase rule](../testing/gpu-tolerance.md)), with Gemma-3 and the
  MoE models scored on the XTX.
- RDNA4 under RADV (RX 9060 XT): the full rerun
  [`shadow-gate-findings`](shadow-gate-findings.md) owes.
- AMD Windows (RX 9060 XT, Raphael, RX 7900 XTX): a sweep on the current tree;
  the XTX has no shadow run there.
- Every other card, Arc Alchemist and the other pre-Turing NVIDIA cards
  included, and every other architecture and driver: no sweep.

On the two candidate cards (Xe1, MX550) some cases still have no verdict at
default tuning ([`xe1-unscored-cases`](xe1-unscored-cases.md),
[`small-card-test-coverage`](small-card-test-coverage.md)), so once switched
their gate can fail there on a cell nobody entered. Audit them and fix or enter
what they report. `gpu_seam_tolerance_exl3_qwen3` owes a run on both candidate
cards (Xe1, MX550), then on the RX 7900 XTX. Once a card is switched, a run
there with no prompt emulated and scored fails; on the XTX read the shadow
verdicts, which are only logged there. The deep cases (`gpu_deep_tolerance_*`)
have no shadow sweep on the candidate cards, and check no known defects: a deep
defect needs a depth-scoped entry, which the table cannot express yet. The
`gpu_planted_*` and `gpu_seam_tolerance_goes_red_on_a_scaled_weight` tests are
owed a run on both, to show the shadow gate catches what the rows did.

Before `TABLE` can be deleted, the greedy check's token rule needs a near-tie
margin of its own: it binds on every device and still reads the row's.

Known limit to carry into each switch: the bound is `SHADOW_KL_MULTIPLE` x the
emulated offset, so a bias smaller than the emulation's own offset at a prompt
passes there (`docs/plan/23-tolerance-by-data-type.md`, S9).
