# The top-word check where the reference itself is undecided

2026-12-22, decided by the owner 2027-01-02.

Gemma-3-1b's mixed decode on the MX550 misses the emulated reference's top word
at five rows, by up to 0.976 nats against a 0.25 margin. At four of them the GPU
picks the plain CPU's word and the emulated run differs; the emulated runs,
which differ only in summation order, also disagree with each other at all five.
On the Xe1 it misses one row, by 0.567 nats, where two emulated runs also leave
the reference's word; whether summation order is why the GPU does is not known.

**Decided:** keep the check as it is for every model, and list these cells as
known defects of the two cards.

**Maybe later:** skip a miss only at rows where the emulated runs disagree on
the top word by more than the margin. First count the rows it would skip, and
show that a planted fault still fails. It needs one of two rules: by the
reference run's own lead it skips all six rows; by the dissenting run's lead it
does not skip the Xe1's (0.093 and 0.148 nats), and the MX550's are not worked
out.

**Declined:** giving a mixed decode after an Int8 prefill the wider 1.50 margin,
which loosens every row.
