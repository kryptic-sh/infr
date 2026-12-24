# No tolerance row exercises an 8–23-row prefill at depth

2026-12-03.

**Kind:** coverage gap, not a defect; opened while landing the flash-tier row
floor.

`infr tune check` and the deep gate both feed prompts whose prefill is one wide
batch, so the shape the flash-tier change moves (8–23 query rows over a cache
already thousands of tokens deep) — and `14430f2a`'s 8-row `attn_partial_mrows`
admission below the flash floor — are scored by neither. `infr tune check` on
Qwen3-0.6B and -1.7B is byte-identical with `attn_flash.min_rows` at 8 and at 24
— evidence the change does not move what the rows cover, and equally evidence
that they do not cover it. Qwen3-8B Q6_K has no row at all (`infr tune check`
refuses it), so its depth cells rest on the deep gate only.

**To close:** a tolerance row measured on a suffix prefill at depth (or a
`tune check` case with one), then the row's own planted-bug run. Until then a
change to this tier is held only by its perf numbers and a unit test of the
predicate.
