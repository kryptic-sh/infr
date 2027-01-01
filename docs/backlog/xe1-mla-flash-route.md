# On discrete Xe1 `mla.route = flash` is 6× to 13× faster than the default; the `tune check` failures block a row

2027-01-02.

**Kind:** unverified routing · **Waits for:** the two `tune check` failures
below and a run on a discrete Xe1 card

`mla.route` defaults to `single`. On an Arc A770 (Mesa 26.2.4 ANV, GLM-4.7-Flash
`Q3_K_XL`, `mmq_lo` off) `flash` beat `single` by 13.6× at `pp512`
(`43.28 → 589.43 t/s`), 6.66× at `pp2048` (`79.92 → 532.64`) and 4.87× at
`tg64_d2048` (`1.37 → 6.67`); the profiled attention kernel went from `mla_sg`
51,170 ms to `attn_nc_fa_hd576_512_g2` 3,779 ms (`#208`, @netkid4ever).
`three_step` sits between them (9.4× `pp512`).

`infr tune check` with `mla.route = flash` (GLM-4.7-Flash `Q2_K`, `8990958`)
passes `gpu` and `gpu-ub32` (Int8) and fails the overall verdict on:

- `gpu-float`: `logit_dev_max` `0.001133` prefill / `9.267e-4` decode against
  `≤ 9.200e-4`;
- `gpu-float-nocoopmat`: `kl_max` `1.56e-5` against `1.80e-6`, and 2 route
  misses;
- the greedy decode replay check reporting "never reached a chained submit at
  `spec.decode_chain = 8`" / "made 0 decode recordings" on both `gpu` and
  `gpu-float` — which reads as the harness rather than the route, since it hit
  the default arm too, but is unexplained.

What it would take: explain the two float-path overshoots (the int8 gates
already pass) and the missing decode recordings, rerun the gates on Xe1, and
then add a discrete-Xe1 row setting `mla.route = flash` if they come back clean.

**Option:** the row could cover `three_step` if the float gates only pass there;
it is still 9.4× on `pp512` and 2.65× on `pp2048`.

Related: `#208`; `docs/kernel-tuning/attention.md`.
