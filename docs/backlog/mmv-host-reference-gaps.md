# Small errors the Q2_K/Q3_K host test misses

2026-12-23.

**Tag:** vulkan · tests · **Kind:** accepted for now (owner, 2026-12-23), to
close later

`mmv_mw_q2k_q3k_match_host_reference` scores an error against the sum of the
terms' sizes (bound `Q23_HOST_BOUND` = 1.5e-7). Dividing by the result, as it
used to, saw some errors this misses. From a CPU replay of the test's data:

- **One sub-block's scale off:** the old form saw a relative error between about
  5e-7 and 2e-5 earlier, on roughly two thirds of Q2_K's sub-blocks at width
  2048 and a third of Q3_K's at 6144; for most Q3_K sub-blocks the new one is
  the earlier. The new one sees every gain above 6e-5, and a scale rounded to
  f16 once too often costs up to 4.9e-4.
- **A one-unit integer slip in one single row:** missed at 28 to 29 of about
  1.57 million places on Q2_K 2048x6145, and 4 of about 786,000 on Q3_K
  6144x2048. A slip in every row, as a shader bug makes, is always caught (at
  least 3 times the bound).

**To do:** find a check that sees both without failing on a correct card;
dividing by the result fails Q2_K 2048x6145 with no mistake planted. Ideas, none
tried: compare the integer sums exactly, apart from the float scales; or choose
inputs whose outputs do not cancel. Plant both kinds and see them go red.
