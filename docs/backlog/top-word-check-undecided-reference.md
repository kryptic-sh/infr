# The top-word check where the reference itself is undecided

2026-12-22.

Waiting on the owner. Gemma-3-1b's mixed decode on the MX550 misses the emulated
reference's top word at five rows, by up to 0.976 nats against a 0.25 margin. At
four of them the GPU picks the plain CPU's word and the emulated run differs;
the emulated runs, which differ only in summation order, also disagree with each
other at all five. On the Xe1 it misses one row, by 0.567 nats, where two
emulated runs also leave the reference's word; whether summation order is why
the GPU does is not known.

- **(a)** Keep the check and list such cells as known defects per card.
- **(b)** Give a mixed decode after an Int8 prefill the wider 1.50 margin, which
  loosens every row.
- **(c)** Skip a miss only at rows where the emulated runs disagree on the top
  word by more than the margin. It needs one of two rules: measured by the
  reference run's own lead it skips all six rows; by the dissenting run's lead
  it does not skip the Xe1's (0.093 and 0.148 nats), and the MX550's are not
  worked out.

Recommendation (not an answer): (a) now, and (c) once the count of rows it would
skip is known and a planted fault still fails.
