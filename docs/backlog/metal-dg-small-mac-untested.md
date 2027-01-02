# DiffusionGemma on a Mac that only just holds the 26B is untested

2026-11-10, last updated 2027-01-02.

The 26B `Q4_K_M` file has run on Metal since 2026-12-30: @roehnan ran
`infr run --dev metal` and repeated `infr bench --dev metal` runs on an M3 Max
(96 GiB), posted in #224. The latest, at `63cba91`, gave `pp1` 53.5 t/s,
`gen128` 5.5 t/s (48 steps), in-step parallel 528.3 t/s, setup 2.30 s and a
device total of 26.4 s over 60,803 dispatches. The denoise path, `dg_eb_sample`,
the grouped `cmm_id` MoE and the canvas attention kernels are all exercised on a
real Apple GPU by those runs.

What they do not cover is a Mac that only just holds the model: the smallest
tested has 96 GiB of unified memory, and whether one at the low end of the 26B's
footprint runs it or refuses through the working-set guard is untested.

To close it: one `infr run --dev metal <gguf>` and
`infr bench --dev metal <gguf> -p 128 -n 256` on a Mac whose unified memory only
just holds the 26B, reporting which happened — a run or the working-set refusal.

Related: #224, [`diffusion-gemma.md`](../models/diffusion-gemma.md).
