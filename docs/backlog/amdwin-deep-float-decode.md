# On AMD Windows the default route's float decode is over its deep bound at small chunk heights

2026-12-14.

Qwen3-0.6B `gpu-float` at depth 16384 on the RX 9060 XT (AMD Windows 26.11.2),
no tuning. Decode against the Float row of `DEEP_TABLE` (KL 2.0e-4, cosine
0.9998), from the default arm of the spread in
`docs/testing/gpu-tolerance/yarn-and-depth.md`, "The AMD Windows mrows row, the
spread":

- over at height 2 (KL 2.0716e-4, cosine 0.999795) and height 4 (2.6575e-4,
  0.999735), both worst at position 16461;
- inside at 3, 5 and the default height; 6 and 7 were not run. At d4096 every
  height is inside.

It is deterministic: height 4 reads the same on `3dee7434` and `caa5c9be`. The
shipped gate does not see it, since `deep_runs_for` runs the default height and
32 only. On the same card under RADV the default route is inside at heights 3 to
7 (worst 1.00e-4); 2 was not run there.

It matters because a user who sets `device.ubatch` to 2 or 4 gets decode at 16k
past the bound of the fitted deep rows. Whether it is also outside a computed
limit (`INFR_TOL_DEEP_EMULATE=1`) was not measured (the deep gate takes no chunk
height under 16 yet), and decides whether this is a defect.

**Cause not known.** One-row decode never takes the rows-batched tier, so the
height reaches decode only through the K/V the prefill wrote; summation order in
the small-chunk prefill is a guess. One position carries both misses, as in
`attn_flash.fresh_acc`'s record, so a second prompt would show whether this is
that position or the route.

**Next:** the same heights on another prompt; then a per-op comparison of the
prefill K/V at height 4 with the CPU reference, to find the first layer that
moves.
