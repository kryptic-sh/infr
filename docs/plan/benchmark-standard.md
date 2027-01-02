# One benchmark standard for every device page

**Status:** approved by the owner (2026-12-14). Done: S1 (`80b9b612`), the depth
fill of `infr bench` (S2), self-describing runs (`e366a8952`), and the standard
cells on the pages of the RX 7900 XTX and the RX 9060 XT under RADV, the M3 Pro
and the Arc A770. Left: the rest of S2, S3, and S4 on the other cards. Source:
an audit of `docs/perf/devices/`.

## Goal

One standard set of benchmark shapes that every device page in
`docs/perf/devices/` carries, produced by one command, so cards and snapshots
compare directly against llama.cpp on coding-agent workloads.

## Models

Required, all `Q4_K_M` from `unsloth/Qwen3-*-GGUF`:

- Qwen3 0.6B.
- Qwen3 1.7B.
- Qwen3 8B, on discrete GPUs: its 16k cells on cards of 12 GiB or more (marginal
  and unmeasured on 8 GiB), its 32k cells on 12 GiB or more, optional below.
  Arithmetic, not a measurement: the `Q4_K_M` weights are 5,027,784,512 bytes
  (4.68 GiB) and f16 KV is 147,456 bytes per token (36 layers x 8 KV heads x 128
  x 2 x 2). The largest required 16k cell, `pp4k@d16k`, is 20,480 tokens: 2.81
  GiB of KV, 7.49 GiB with the weights. The optional `pg8192,512@d16k` is 25,088
  tokens: 3.45 GiB of KV, 8.13 GiB with the weights, so it cannot fit an 8 GiB
  card. `pp4k@d32k` is 36,864 tokens: 5.06 GiB of KV, 9.74 GiB with the weights.
  All before activations.

F16 case: ERNIE-4.5-0.3B-PT F16 (`unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`). Its
native context is 131072, so it hosts the optional 64k cells.

Optional: Qwen3-30B-A3B `Q4_K_M`, resident only. Beside it,
`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` (`qwen35moe`, 24 GiB+ resident) covers
the hybrid DeltaNet + `hd=256` GQA + 256-expert MoE path and gives an
apples-to-apples comparison on 24 GiB cards.

Owner decisions (2026-12-14):

- The 8B quant is `Q4_K_M` everywhere; the XTX pages keep their `Q6_K` rows as
  other-model rows (latest figure only).
- ERNIE is the F16 model.

Owner decisions (2026-12-15), on the device-page template:

- A `Run` column keyed to a `Runs` list under the table (date, infr sha,
  llama.cpp build, reps, load, each tool's ubatch).
- The summary table holds every model tested on the card, latest figure only per
  (model, quant, shape); the page is kept fresh, and what the table supersedes
  is deleted (`docs/perf/README.md`, "Device pages").
- Ratio precision is the source's own; `0.000` only for a ratio computed from
  the tools' unrounded t/s, stated in the entry (`docs/perf/README.md`).

## Shapes

`k` means x1024. D is 16k and 32k; 64k is optional, on the F16 model.

| Agent workload   | Cell                                                | Reason                                                                                        |
| ---------------- | --------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| shallow baseline | `pp512@d0`, `tg128@d0`, `pp2`/`pp4`/`pp8`/`pp16@d0` | the llama-bench default shapes and the short-batch rows                                       |
| continuity       | `tg64@d4k`, `pp4@d4k`                               | keeps the cells the existing pages already record                                             |
| first prompt     | `pp8k@d0`, `pp16k@d0`, `pp32k@d0`                   | loading a repository into an empty context                                                    |
| tool-result turn | `pp512@dD`, `pp4k@dD`                               | a tool's output appended to a deep context                                                    |
| short turn       | `pp2`/`pp4`/`pp8`/`pp16@dD`                         | a short user message or a speculative-decoding verify batch at depth                          |
| code reply       | `tg256@dD`                                          | decode at depth                                                                               |
| full turn        | `pg2048,256@dD`                                     | a tool result and its reply, end to end                                                       |
| optional         | `pg8192,512@d16k`                                   | a large turn; dropped at 32k because 32768 + 8704 exceeds Qwen3's 40960-token trained context |

Not covered, and why:

- Short tool-call generation: approximately covered by `tg256@dD` (per-token t/s
  at depth; a short reply's first-step overhead is not separated).
- Prefix-cache reuse: the benches have no prefix-cache path, so measuring it
  needs an `infr serve` against `llama-server` request harness with identical
  requests; neither exists today.
- Concurrent slots: infr has no batched bench, and llama-bench has none
  (`llama-batched-bench` exists).

What a run feeds the model on MoE models, MTP and DiffusionGemma is
[real-text-benches](real-text-benches.md). Dense models keep random ids.

## Method

- At least `-r 3` counted reps after each tool's warm-up rep, and after the
  leading reps
  [the warm-up rule](../perf/benchmarking.md#the-warm-up-before-a-figure) leaves
  out.
- Two rounds per cell, ABBA.
- One `gatr perf` window per device.
- The 1-minute load is below 1 at each start, and recorded per cell.
- Record the infr sha, llama.cpp's `build_commit` and build type, the driver and
  kernel, f16 KV with `-fa auto`, and each tool's ubatch. These go in the page's
  `Runs` entry with the date, the exact command, the arm order, the reps and the
  load or `gatr perf` window; the per-cell spread and load of
  `infr compare --standard`'s detail table are folded into the entry as ranges
  (`docs/perf/README.md`).
- Q8 KV (`q8_0`) is an opt-in secondary arm, recorded in the `Runs` entry's
  detail table; keeping opt-in Q8 numbers there leaves the summary table's
  `(model, quant, shape)` key unambiguous for the primary f16 arm.
- `pp512@d0` can measure clock ramping on RADV RDNA4
  (`docs/perf/benchmarking.md`).

## Table layout

Every page uses
`Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama | Run`; `Run`
keys a row to the `Runs` list under the table (date, infr sha, llama.cpp
`build_commit` and build type, driver, exact command, arm order, reps, load or
`gatr perf` window, each tool's ubatch). `infr compare` prints `Run` filled with
`1`, which is renumbered when the output is pasted onto a page.

- t/s to 1 decimal below 100, otherwise integers.
- The ratio at the source's own precision: `0.000` only for a ratio computed
  from the tools' unrounded t/s, never recomputed from rounded t/s.
- Canonical shape names `pp<P>@d<D>`, `tg<G>@d<D>` and `pg<P>,<G>@d<D>`, always
  with `@d`, and D in k when it divides by 1024.

Old names to the canonical ones, as a rule:

- `X@Nk` becomes `X@dNk`.
- `load@Nk` becomes `ppNk@d0`.
- `turn pgP,G@Nk` becomes `pgP,G@dNk`.
- `@dNNNN` becomes `@dNk` when it divides by 1024.

Examples: `load@16k` becomes `pp16k@d0`; `tg64@d4096` becomes `tg64@d4k`.

## Optional per device

64k cells; MoE where not resident; the 8B under 12 GiB; the 1.7B where it does
not fit resident; 32k on the iGPUs when memory or the watchdog forbids it.

The MX550 (`docs/perf/devices/mx550.md`) cannot run Qwen3 1.7B at any depth, and
its 0.6B f16 KV does not fit at 16k in either tool, so the 16k and 32k cells
have no llama.cpp comparison. `pp8k@d0` does run for 0.6B in both tools
(2026-12-28), in the card's slow mode, so it is not compared. An infr-only
KV-spill figure is optional and labelled as such. An unrunnable cell is recorded
as such, never dropped silently.

## Slices

**S1, tooling.** Done (`80b9b612`): `infr compare --standard`,
`docs/perf/benchmarking.md`.

**S2, fill once per depth.**

- `infr bench` fill-once-per-depth landed (done): for append-only KV models
  (`Config::can_truncate_to_depth`), `bench_vulkan`, `bench_cpu`, and
  `cmd_bench_metal` fill `depth` once per run (before the shape-warm rep on
  Vulkan/CPU and before the rep loop on Metal) and truncate the KV cache back to
  `depth` between reps instead of refilling on every rep.
- Remaining in S2: `infr bench` taking several cells at one `-d` (multi-cell
  sharing one fill), so that `--standard` stops starting infr once per cell (a
  0.6B model takes about 11 minutes at the default depths, much of it loading
  and filling the same context), and one `llama-bench` process per (model,
  depth) so its in-process state cache applies (check the restore actually
  hits).
- Expected: about 25 to 35 minutes per device, against about 1 hour today (both
  estimates). The only timed run on a page is the 9060 XT RADV page's `pp512`
  d16k/d32k window (about 9 minutes, `docs/perf/devices/rx9060xt-radv.md` at
  `56a4c56ba`, "Times are +08:00"); it covers two depths of one shape, so it
  backs neither estimate directly.

**S3, docs.** The standard itself, once S1 has updated the label and default
references:

- The standard goes into `docs/perf/benchmarking.md` (fix its 8B `Q6_K` model
  list), the "Performance claims" section of
  `docs/contributing/workflow-and-delivery.md`, and `docs/perf/results.md`.
- `results.md`'s column definitions spell depths `@d16384` and `@d32768`, where
  the standard uses `@d16k` and `@d32k`, and must match.

**S4, measurement.** Each machine runs the standard set on its cards and
rewrites its device page's summary table, which holds every model tested on the
card (`docs/perf/README.md`), deleting what it supersedes:

- mxaddict-pc: Raphael RADV 64 GB.
- linux-9060xt: Raphael RADV 32 GB.
- windows-9060xt: 9060 XT AMD Windows (`pp512@dD`, `pp4k@dD` and `pp8k@d0`),
  Raphael AMD Windows 32 GB. One model at a time, between slices
  (`docs/perf/README.md`, "One model at a time"):
  - The RX 9060 XT: `Qwen3-0.6B` and `Qwen3-8B` `Q4_K_M` are done (2027-01-02).
    `Qwen3-1.7B` `Q4_K_M` and `Qwen3-8B` `Q6_K` date from 2026-12-14 and
    2026-12-08, on an older driver than 26.12.1, and are due; so is ERNIE F16,
    which the page lacks.
  - The Raphael owes Qwen3-0.6B's 8- and 16-row and `pp512` cells at 16k and
    32k, and every depth cell of Qwen3-1.7B and Qwen3-8B Q6_K
    (`docs/perf/devices/raphael-amdwin-ddr5-5600-32gb.md` marks them). Part of
    the 0.6B's took about 5 hours, so plan a narrower run first; the 8B at 32k
    may not be worth it.
- office-infr: Xe1, MX550.
- the Arc A750's contributor: everything but `pp512`.

The XTX and Raphael AMD Windows pages (the 64 GB machine) need a Windows boot of
this machine, so they stay open.

## Known gaps found by the audit

- The AMD Windows pages have no `pp512@d16k` or `pp512@d32k` row against
  llama.cpp, except for Qwen3-0.6B and 8B on the RX 9060 XT; the MX550 and 64 GB
  Raphael RADV pages have no `@d32k` one, and the 32 GB Raphael RADV page no
  `@d16k` one (checked again 2027-01-02).
- Several pages have `-r 1` rows (each machine checks its own).
- Mixed trees in one table: Xe1, MX550.
- Turn `pg8192,512@32k` exceeds Qwen3's trained window on all four dGPU pages.
- `results.md` column definitions spell depths `@d16384` and `@d32768`, where
  the standard uses `@d16k` and `@d32k`.
