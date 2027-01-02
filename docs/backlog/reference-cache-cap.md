# Land the parked reference cache change and size its cap from the working set

2026-12-13.

With the order floor the cache's working set is at least 54.43 GB over two GPUs,
against `Limits::DEFAULT.size_cap` of 16 GB, so a warm run gets no hit from an
earlier one (`docs/testing/gpu-tolerance/reference-cache.md`, "The reference
cache").

Direction (owner, 2026-12-13): store only what the checks read, kept exact;
never evict the current generation mid-run; then size the cap from the measured
working set of a two-GPU machine, with margin.

**Parked:** `windows-9060xt/refcache-floor-entries` (`c19810f7`), reviewed with
nothing open and its full gate green on 2026-12-14. It stores the order floor as
one entry (each pair's per-row KL as exact f64 bits, tag `INFRFLR1`,
`Oracle::order_pair_kls`) and stops cleanup rule 3 from evicting the current
generation. Left:

1. Rebase onto `main` once
   [tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s S9 and its
   `TABLE` slice are in, since they edit the same files. Its `tolerance/gate.rs`
   changes now belong in `tolerance/gate/reference.rs`. Rerun the full gate.
2. Measure a cold and a warm gate on both devices, set `size_cap` from the
   working set, and record the figure in the doc.
