# A mixed `compare --sweep` overwrites the last child's `prof.out`

2026-11-30.

**Kind:** defect, found by reading in review; not fixed, not reproduced (no
diffusion-gemma model was run). `infr compare` measures ordinary models through
`infr bench` children, which inherit `INFR_*` and the `--set` flags, so each
writes its own exit report to the same `prof.out`. `runs_a_model` in `infr-cli`
leaves `compare` unarmed for that reason, but `ModelBench::dg_infr` arms the
parent under `prof.ops` for its in-process diffusion-gemma run. In a `--sweep`
that mixes a diffusion-gemma model with ordinary ones, the parent is therefore
armed while children also write, and its `report()` at exit (`write_json` opens
the path with `File::create`) replaces the last child's profile with the
parent's. Mostly not new: before the exit-report arming, a parent with any timed
rows (the diffusion-gemma run's) already wrote the JSON over the children's.
Options: give each sweep child its own `prof.out` path (for example the
configured path with the model's short name added, passed through
`--set prof.out=…` in `bench_command`), or document that a mixed sweep's
`prof.out` holds the parent's report and profile the ordinary models in a
separate run.
