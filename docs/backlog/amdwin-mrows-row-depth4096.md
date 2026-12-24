# The AMD Windows mrows row fails rule (c) at depth 4096: drop it or narrow it

2026-12-14.

The candidate for the RX 9060 XT under AMD Windows is `attn_mrows.min_rows = 3`
with `attn_mrows.min_kv = 4096`. The owner's rule (c) judges it on a spread of
chunk heights 2 to 7 and the default (`docs/testing/gpu-tolerance.md`, "Gating a
route change at depth").

**It fails already.** The d4096 half of the spread is complete, and the row adds
an exceedance the default does not have: Int8 (`gpu`) decode logit deviation is
over its 2.9e-2 bound at heights 4, 5 and 6 (worst 3.2461e-2), where the
default's worst over the spread is 2.5582e-2. The five d16384 runs still owed
(height 5 with the row; 6 and 7, both arms) cannot change that. Figures: same
doc, "The AMD Windows mrows row, the spread".

**To decide (orchestrator):**

- (a) drop the row;
- (b) propose `min_rows = 3` alone. With `min_kv` at its default of 8192 no
  chunk of the d4096 case takes the tier. It needs its own spread at d16384 and
  d32768 on one build: the runs on record had `min_kv = 4096`, which also
  changes the chunks between 4096 and 8192. In those runs the row was no worse
  than the default at d16384 at every height run (2, 3, 4 and the default).

Recommendation (not an answer): (b), since the d16384 runs so far show no
exceedance the default does not have.

The raw output is on `windows-9060xt/ub-spread-parked` (`d085d12e`,
`parked/ub-spread/`), beside that day's gate runs. Once the decision is made,
the branch's deletion is the owner's to approve.
