# Make UNEXPECTED shadow verdicts binding in `forced::settle`

2026-12-13.

**Tag:** tolerance · gate ·
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9 · **Assigned:**
office-infr · **Blocked on:** every machine's default-tuning sweep having its
`UNEXPECTED` cells fixed or entered as known defects (cells from forced
overrides, such as `gemm.float_coopmat=true` on RADV, do not count)

Under `GateMode::TableWithShadow` the shadow verdicts are advisory:
`forced::settle` (`crates/infr-llama/tests/support/forced.rs`) fails on harness,
bound and stale known-defect failures only, and an `UNEXPECTED` line is logged,
not failed. So a cell the `TABLE` row itself allows leaves the run green: the
office-infr S7 sweeps printed `UNEXPECTED:` cells while nextest reported the
test `ok`, and a known-defect entry with too low a ceiling or too narrow a scope
is invisible (a too-wide scope is caught only when that device runs the gate).
The replay and scope tests in `tolerance::known_defects::tests` cover the
office-infr entries; the gap remains for every other `(model, config)` an entry
does not cover. The switch-over makes the unexpected shadow failures fail the
test.

Work: fail `settle` on `gate::Verdict::unexpected_shadow_failures` (it exists
already and is not read by `settle`), and carry them into the run outcome so
`infr tune check` sees them too (`gate::evaluate_with` adds them to `failures`
only under `GateMode::Emulated`); add a test that an `UNEXPECTED` verdict fails
the test (and that a matched known defect does not); update
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9,
`docs/testing/gpu-tolerance/precision-and-op-tap.md` (the `TableWithShadow`
paragraph and the known-defects section) and the CHANGELOG. Do it once the
blocker holds, or the first run on a machine goes red on cells nobody entered.

Known limit to carry into it: the bound is `SHADOW_KL_MULTIPLE` x the emulated
offset, so a bias smaller than the emulation's own offset at a prompt passes
there (LFM3-F16 prompts 1 and 2 `first` on the RX 9060 XT: prompt 1's offset
`1.8629e-4` lifts the bound to `4.6573e-4`, while prompt 0 fails). The floor
does not change this, and it does not hide the bias where the offset is small
(`docs/plan/tolerance-by-data-type.md`, S9).
