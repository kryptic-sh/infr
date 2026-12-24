# The CPU spin pool's counters share a cache line

2026-11-08.

`Shared` in `infr-cpu/src/pool.rs` puts `seq`, which idle workers spin on,
beside `cursor` and `done`, which every task claim and check-in writes, so each
claim invalidates every spinner's copy. Put `seq` and the write-hot counters in
separate `#[repr(align(128))]` wrappers. Scheduling and output do not change.
Estimated 1 to 3% of CPU decode on many cores; not measured. Check with
`perf c2c` and `infr bench --dev cpu`.
