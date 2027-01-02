# Two `native_mmv_mw` tests still divide by the result

2026-12-23.

**Tag:** vulkan · tests · **Kind:** open, the owner agreed to the changed metric
on 2027-01-02

`mmv_mw_q5k_match_host_reference` and `mmv_mw_matches_native_mmv`
(`mmv_mw_parity.rs`) divide the error by the output, past an absolute floor: the
same weakness on cancelling outputs. **To do:** score them against the sum of
the terms' sizes, as the Q2_K/Q3_K test does (`mmv_mw_matches_native_mmv`'s
reference is another GPU kernel, so that one first needs a host replay of the
Q4_K and Q6_K terms, which the file does not have). Also, the Q5_K section's
header comment says Q2_K needs no min term, which is false (`unpack_q2k` and the
shader's Q2_K arm both subtract one); correct it with that work.
