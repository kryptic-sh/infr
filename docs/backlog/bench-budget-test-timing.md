# A bench test fails on a GPU time 1% over its budget

2026-12-28.

**Tag:** vulkan · tests

`bench::tests::a_tiny_budget_splits_a_run_into_segments_inside_it`
(`infr-vulkan`, ignored) runs 1000 buffer fills under `submit.budget_ms = 1` and
asserts that no segment's measured GPU time is over the budget plus one op. On
the RX 9060 XT under AMD's Windows driver 26.12.1 it failed in the full ignored
suite, with a segment of 1.0195 ms where 1.0066 ms is allowed, and alone in 4 of
6 runs, at `2a3a5a905`. It passed there on 2026-12-27 and passes on the Raphael
iGPU.

The splitter closes a segment by an estimate of the op's time, so the measured
time can only be as close as that estimate, and the slack, one op of about 7 µs,
is 0.7% of the budget. The assertion measures the card's clock and load, not our
code.

**Proposed:** assert the split that was planned, not the time it took. The host
already holds the arithmetic with exact times
(`no_segment_exceeds_the_budget_and_no_op_is_lost` in `infr-core`'s
`backend/bench.rs`), so the GPU test keeps what only a device shows: the budget
was read, there is more than one segment, every op was dispatched, and the
measured times are not zero. For the length it can check the plan, that no
segment holds more ops than the report's own estimate (`op_ns`) fits into the
budget; the report would have to carry each segment's op count. Dropping the
wall-time assertion weakens a test, so that is the owner's call.
