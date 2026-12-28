# The reference cache overflows its cap, and a bound edit empties it

2026-12-13.

**The cap.** With the order floor the working set is at least 54.43 GB over two
GPUs, against `Limits::DEFAULT.size_cap` of 16 GB, so a warm run gets no hit
from an earlier one (`docs/testing/gpu-tolerance.md`, "The reference cache").

Direction (owner, 2026-12-13): store only what the checks read, kept exact;
never evict the current generation mid-run; then size the cap from the measured
working set of a two-GPU machine, with margin.

**Parked:** `windows-9060xt/refcache-floor-entries` (`c19810f7`), reviewed with
nothing open and its full gate green on 2026-12-14. It stores the order floor as
one entry (each pair's per-row KL as exact f64 bits, tag `INFRFLR1`,
`Oracle::order_pair_kls`) and stops cleanup rule 3 from evicting the current
generation. Left:

1. Rebase onto `main` once plan 23's S9 and its `TABLE` slice are in, since they
   edit the same files. Its `tolerance/gate.rs` changes now belong in
   `tolerance/gate/reference.rs`. Rerun the full gate.
2. Measure a cold and a warm gate on both devices, set `size_cap` from the
   working set, and record the figure in the doc.

**The fingerprint** (`oracle/fingerprint.rs`, `EXCLUDED`):

- `table.rs` is in the hash, so editing a bound opens a cold generation.
  `FIRST_ROWS` and `MIN_TOP1_SCORED` are why: files that build queries import
  them. Moved to a file of their own, the rows could be excluded. A limit never
  enters a reference: `TABLE` and `DEEP_TABLE` are read to judge a run
  (`gate/evaluate.rs`, `greedy.rs`), to choose the configurations and check the
  file (`gate/runs.rs`, `infr tune check`) and to validate the known defects.
  But an edited limit alone leaves the next run cold, and a cold gate of
  GLM-4.7-Flash computes about 5,041 s of CPU references (2026-12-28, Ryzen 5
  7600). For the work on computed limits: with the emulated reference deciding,
  fewer rows are edited, but each edit still costs this until the rows leave the
  hash.
- `shadow.rs` and `shadow/` may be able to leave it too: they pick which orders
  are computed (`ShadowClass::report_takes_order_floor`), and each order is in
  its entry's key. Someone has to read it end to end first. `metrics.rs` and
  `metrics/` have not been read for this.
