# A download test fails on a machine under heavy load

2026-12-22.

**Tag:** hub · test

`pull::tests::the_last_file_of_a_set_takes_the_whole_budget` failed once on
mxaddict-pc after 20.2 s, at a 1-minute load above 30; its waits are bounded by
`testhttp::GATE_DEADLINE` (20 s of wall clock). The panic message was not kept,
so which wait ran out is not known. The next full run passed, and so did 30
repeats alone. Likely fix: bound its waits by the download standing still, as
`a_slow_first_file_still_hands_over_its_connections` does.
