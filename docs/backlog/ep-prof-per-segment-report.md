# `prof.ops=true` prints a `[prof:vulkan]` table per EP segment and blocks on each one

2027-01-02.

**Tag:** vulkan · profiling · expert-parallel

`Recorder::report_timestamps` (`crates/infr-vulkan/src/recorder/submit.rs`)
builds a fresh `infr_core::prof::OpProf` and calls `flush()` for every finished
segment; `flush()` (`crates/infr-core/src/prof.rs`) prints the whole table and
feeds the exit aggregate. Under expert parallelism the graph is split at each
all-reduce boundary (`crates/infr-vulkan/src/ep.rs`), so a decode step is many
submits. On a 2× Arc A770 `expert_parallel` world, `tg64` with
`--set prof.ops=true` produced 56,121 stderr lines and fell 23.00 → 4.82 tok/s
(−79%); `pp512` 971.56 → 403.98 (−58%) (#245, @netkid4ever).

Two costs: the per-segment flush and print (the stderr flood), and the blocking
timestamp readback `prof_ops` forces on every segment — `finish_nowait` degrades
to `finish_timed` under `prof_ops`, and that is most of the slowdown.

What it would take: accumulate the per-op rows across segments into one
per-backend collector and print that table once at the end of the run (the exit
table `gpu_add` feeds already exists), keeping the per-segment readback only
where a report is actually produced.

## Options

- **Print once at exit** (smallest): rows fold into a process-wide `OpProf`
  keyed by backend and print from the exit path.
- **Print at the end of a bench phase**: the bench resets the collector between
  phases, better for multi-phase runs.

Related: #245.
