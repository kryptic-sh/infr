# Performance

Everything about how fast infr is, how it got that way, and how to measure it
yourself. Start here rather than in the root README — that only carries the
headline.

## What is where

- **[results.md](results.md)** — the index: what a row means, how to rebuild the
  oracle and rerun a sweep, and one summary per device. The full tables are in
  **[devices/](devices/)**, one file per device with the same columns, each row
  carrying infr t/s, oracle t/s and the ratio. Regenerate the device file after
  a perf campaign and update its summary line here.
- **[benchmarking.md](benchmarking.md)** — how to produce those numbers:
  `infr bench` / `infr compare --sweep` / `--standard` flag-for-flag against
  `llama-bench`, per-op GPU profiling with `INFR_PROF_OPS`, shape-itemised
  buckets, and the CPU-side `samply` loop.
- **[playbook.md](playbook.md)** — the optimization method: measure → profile →
  one lever at a time, the bottleneck taxonomy, and a long tail of dead ends
  recorded so they are not re-tried. Read before starting a perf slice.
- **[kernel-optimization-loop.md](kernel-optimization-loop.md)** — the
  continuous batch optimization workflow: audit shaders, kernels, and runtime
  code → write a batch plan → land slices with light gates → run the full
  workspace gate, GPU parity, ABBA benchmarks, and per-device doc refresh →
  repeat.
- **[vulkan-long-context.md](vulkan-long-context.md)** — prefill at depth (d8192
  to d65536) against llama.cpp on an RX 9060 XT under RADV, with per-op profiles
  at d32768: what grows with depth, the flash prefill's limits, the three fixes
  of 2026-12-03, the AMD Windows driver at depth on the RX 9060 XT and the Ryzen
  5 7600 iGPU (short-turn attention kernels at 32k, the bring-up profiles), and
  the open multi-vendor routing and prefill-tile gaps (Intel Arc, NVIDIA).
- **[vulkan-decode.md](vulkan-decode.md)** — the decode half: grouped decode
  attention across the four GPUs, the cache-aware ladder that picks when to
  group, the split-K decode attention chunk floor
  (`attn_split.decode_min_chunk`), declined decode-attention probes, and the AMD
  Windows bring-up microbenchmarks (2026-11-28/29) on the RX 9060 XT and the
  Ryzen 5 7600 iGPU.
- **[kernels.md](kernels.md)** — cross-backend fast-kernel coverage: which
  weight-quant formats have a native kernel on CPU / Vulkan / Metal, and each
  backend's decode strategy.
- **[vulkan-q4k-packed-meta.md](vulkan-q4k-packed-meta.md)** — the Q4_K decode
  GEMV's packed 16-byte header load: what it buys on an AMD integrated GPU,
  where it is on by default, and why decode on a discrete card gains nothing
  from it.
- **[vulkan-uma-memory.md](vulkan-uma-memory.md)** — memory placement
  (device-local or system memory) and upload mode (direct or staged) on the
  Raphael iGPU and the RX 7900 XTX under the AMD Windows driver, and a Raphael
  iGPU and the RX 9060 XT under RADV: read bandwidth and decode GEMV time per
  placement, upload throughput, Resizable BAR, and what each would need as a
  selectable path ([vulkan-memory.md](../internals/vulkan-memory.md)); and the
  WDDM video-memory budget probe on the RX 9060 XT and the Ryzen 5 7600 iGPU
  under the AMD Windows driver.
- **[devices/](devices/)** — one page per machine's GPU; every page is in the
  table under "Device pages" below and in the Devices table of
  [results.md](results.md). `rdna4-amdwin/` is not a page: it holds raw data
  files (the `infr tune show` JSON for the RX 9060 XT on the AMD Windows driver)
  that runs link to.
- **[cpu.md](cpu.md)** — the CPU backend's perf notes: the two-regime model
  (decode DRAM-bound, prefill cache-bound) and the native int8-quant landing
  history. Open CPU items are under
  [CPU in the backlog](../backlog/README.md#cpu).

## Device pages

Every page in [devices/](devices/) is written the same way, so a reader can find
the same fact in the same place on any of them.

**Ownership.** A page describes one machine's hardware, and only a session
running on that machine edits it: it is the only one that can measure, and the
only one that knows the facts in the header. A session that finds a stale figure
on another machine's page records it in the backlog (`docs/backlog/`) instead.
Each session updates the pages it owns after each slice that can change speed
("After a slice", below). The owners:

| page                                  | machine                              |
| ------------------------------------- | ------------------------------------ |
| `rx7900xtx-radv.md`                   | the 9950X3D PC, Linux                |
| `rx7900xtx-amdwin.md`                 | the 9950X3D PC, Windows install      |
| `raphael-radv-ddr5-6000-64gb.md`      | the 9950X3D PC, Linux                |
| `raphael-amdwin-ddr5-6000-64gb.md`    | the 9950X3D PC, Windows install      |
| `raphael-radv-ddr5-5600-32gb.md`      | `linux-9060xt-infr` (Ryzen 5 7600)   |
| `raphael-amdwin-ddr5-5600-32gb.md`    | `windows-9060xt-infr` (Ryzen 5 7600) |
| `rx9060xt-radv.md`                    | `linux-9060xt-infr`                  |
| `rx9060xt-amdwin.md`, `rdna4-amdwin/` | `windows-9060xt-infr`                |
| `mx550.md`, `xe1-anv.md`              | `office-infr`                        |
| `arc-a750-anv.md`                     | the Arc A750 box                     |
| `arc-a770-anv.md`                     | the Arc A770 box (`netkid4ever`)     |
| `apple-m3-pro-metal.md`               | the Apple M3 Pro MacBook             |

**File name.** `<gpu>-<driver>.md` (`rx7900xtx-radv.md`, `xe1-anv.md`) for a
discrete card or an integrated GPU that exists on one machine. The Raphael iGPU
(2 CUs, RDNA2) is the same silicon on several machines with different memory,
and memory sets its speed, so its name carries the memory:
`raphael-<driver>-<memory type>-<configured speed>-<total size>.md`
(`raphael-radv-ddr5-6000-64gb.md`). The speed is the configured one in MT/s, not
the sticks' rating. A hostname is appended only when two machines still collide
on the whole name: `raphael-<driver>-<memory>-<speed>-<size>-<hostname>.md`.

**Header table.** The title is `# <GPU> (<architecture>, <memory>) — <driver>`,
and a table of these rows follows, each filled in or written "not recorded":

| row                  | content                                                                                                        |
| -------------------- | -------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | name, architecture, CU count                                                                                   |
| Device memory        | VRAM size, or for an iGPU the carve-out and the device-local heap size Vulkan reports                          |
| Host                 | CPU; memory type, configured speed, size and channel count                                                     |
| Driver               | name and version, with how it was read (`vulkaninfo`, `infr devices`)                                          |
| OS                   | distribution and kernel, or Windows build                                                                      |
| Owner                | the machine, as in the table above                                                                             |
| Last full sweep      | dates and `infr` shas, oldest to newest over the page's models, and the oracle (`llama-bench` build and flags) |

A field the repo's own records do not state is "not recorded"; it is never
guessed. A figure measured before a field changed (a driver update, a memory
swap) names the value it was measured on in its own entry.

**Summary tables and `Runs` list.** Immediately after the header table, a device
page holds **two disjoint current summary tables** covering every tested
`(Model, Quant, Shape)` with **no duplicates**: every cell appears in exactly
one table, with its latest figure only per cell, comparing `infr` against
`llama.cpp`, the Bonsai fork, or any other compared inference engine. Both use
[benchmark-standard](../plan/benchmark-standard.md)'s canonical shape names and
columns (`Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama` — or
the compared engine's column when comparing against another engine) plus a final
`Run` column keyed to a short `Runs` provenance list:

- **Top table — `## Lagging (infr/llama < 1.0)`** (or
  `## Lagging (infr/oracle < 1.0)` when comparing against multiple engines):
  cells where `infr` is slower than the compared engine.
- **Bottom table — `## Winning (infr/llama >= 1.0)`** (or
  `## Winning (infr/oracle >= 1.0)`): cells where `infr` matches or beats the
  compared engine.

The comparison column is always a **ratio** (`infr/llama`, or `infr/oracle` when
comparing against multiple engines) to 2–3 decimals matching `infr compare` —
never a signed percentage (`+%` / `-%`). Both tables hold **only measured cells
with numeric ratios**: never put `not run` / `-` / OOM / context-cap rows into
either table. Record unrun cells as a concise `Not run:` sub-bullet under the
corresponding `Run` entry in `### Runs`, naming the model, shapes and reason
(e.g. context window or VRAM limit).

A cell that `infr compare` calls not comparable for slow reps
([the rule](benchmarking.md#the-warm-up-before-a-figure)) has no ratio, so it
goes in neither table: record it under its run as a `Not comparable:`
sub-bullet, naming the model, the shape, and both tools' fastest and slowest
rep. In the details table the slowest is the low end of a tool's `min-max`, and
the fastest is the `(fastest …)` beside a marked side and the high end of the
other's, whose `min-max` covers counted reps only; `--format json` has every
`fastest_t_s`.

Under the two tables, `### Runs` is a concise **bullet-only** provenance list
containing **only** the runs referenced by the two tables. Every `infr compare`
mode emits its Markdown output directly in this layout (`Run` filled with `1`)
followed by a `### Runs` block built from its run record, mapping:

- **Header bullet:** UTC date and `start_utc–end_utc` window with compare mode
  (`single`, `sweep`, or `standard`).
- **`infr`:** `infr.sha` (`INFR_BUILD_SHA` + `-dirty`), crate version, and
  backend KV types/ubatch/threads (`settings` + per-model provenance).
- **`llama.cpp`:** `llama-bench` binary name, `build_commit`, `build_number`,
  detected git fork URL (redacted; noting checkout divergence when `checkout` !=
  `build_commit`), `--llama-build-type`, and `llama.cpp` KV types/ubatch.
- **`Device`:** the resolved `infr bench` device (`backend`, `name`, `index`,
  `vendor`, `driver_name`, `driver_version`) beside `llama-bench`'s own
  `gpu_info`, `backends`, and `cpu_info`.
- **`Host`:** OS/kernel, CPU model, RAM, and optional `--host-label` (hostname
  is never recorded).
- **`Command`:** redacted CLI invocation (`~` for home, `repo:quant` or filename
  for models, filename for binaries, secret `--set` values stripped).
- **`Arm order` & `Settings`:** arm alternation, `-r` reps and rounds, flags,
  config path, tuning report hash and match key, redacted `--set` and
  `INFR_TUNE` overrides, and `--standard` spread/warm-up rules.
- **`gatr perf` & `Load`:** lock `what` and run start–end window (when
  `GATR_PERF_ID` matches `gatr status --json`), and start/end plus per-cell
  1-minute load range.
- **`Rep pauses (ms)` & `Models`:** per-cell `--rep-pause-ms` restores and each
  model's trained context.

Fields the record could not determine print `not recorded`; paste the block onto
the device page, renumber `Run 1` to the next run number, fill in any
`not recorded` fields known locally (or leave them as `not recorded`), and add
concise `Not run:` / `Not comparable:` sub-bullets where cells did not produce
ratios. Per-run per-cell spread/load sub-tables are explicitly not kept; the
load range (min–max / start–end) is folded into the run's bullet.

`infr compare`'s figures leave out each run's warm-up reps
([the rule](benchmarking.md#the-warm-up-before-a-figure)). A figure recorded
before the rule includes them, so do not read a short cell's change across it as
a change in either tool.

The required models and shapes come first, in the order of the canonical shapes
in `docs/perf/benchmarking.md` (until moved into `docs/perf/benchmarking.md`,
[benchmark-standard](../plan/benchmark-standard.md) holds them), and carry both
ends of the context range (`@16k` and `@32k`). Other models follow with whatever
shapes they were measured at. A cell that could not be run is never a table row
— it is a `Not run:` sub-bullet under its `Run` entry, with the shape and the
reason (`context`, `memory`, `time`, OOM); only measured cells with numeric
ratios appear in the two tables. A page with no sweep yet says so in one line
here and has no table.

Ratios keep each source's own precision. `0.000` is only for a ratio computed
from the tools' unrounded t/s, and those t/s go in the entry; a three-decimal
ratio is never recomputed from rounded integer t/s.

**Perf data only — latest state, no history.** A device page holds **only** the
latest information: the device specs/details header table, the two disjoint
current summary tables, and the bullet-only `Runs` provenance list for the runs
referenced by those tables — nothing else.

- **No history of old perf and no dated A/B sections.** `git log -p -- <page>`
  is the history.
- **No prose.** Readers get wins and losses from the table, and cross-device
  reading lives in [results.md](results.md). Lever A/Bs, analysis, diagnosis,
  profiles, hypotheses, history and methodology go to the topic doc that owns
  them (`docs/kernel-tuning.md`, `docs/perf/vulkan-*.md`,
  `docs/testing/gpu-tolerance.md`, `docs/perf/benchmarking.md`), linked in one
  line where needed, never written on the device page.

**Freshness.** The page is kept current, not accumulated.

- When a newer figure supersedes a summary row, replace it in place and delete
  any `Runs` entry no longer referenced by the summary tables.
- Never keep older snapshots, "Earlier point measurements" sections, or dated
  A/B sections on a device page.
- If something still cites an older entry being removed (a `table.toml` evidence
  string, `docs/kernel-tuning.md`, another doc, a plan or the backlog), repoint
  each citation to `<path>` at `<sha>`, where `<sha>` is a commit that still has
  the entry (the `HEAD` you start from), in the same commit as the removal. Find
  citers with `grep -rn '<page file name>' docs crates AGENTS.md README.md`
  (`table.toml` evidence strings are the most common citers). A `table.toml`
  edit is a change under `crates/`, so the code gate applies. A citer on another
  machine's page is recorded in the backlog for its owner, and the entry stays
  until that owner repoints it.
- `git log -p -- <page>` is the history.
- A measurement that is not about the card (a CPU math table, say) moves to the
  doc that owns its topic.

**One model at a time.** A sweep covers one model file and every standard shape:

1. Build first. Then `infr compare --standard <model>` for that one file, under
   a `gatr perf` of its own: both tools run in the same session, which the depth
   cells need ([benchmarking](benchmarking.md)).
2. Compare it cell by cell with the page's figures, and stop to diagnose a loss
   before the next model.
3. Put its cells on the page, delete what they supersede, and commit. The model
   gets a `Runs` entry of its own with date, sha, oracle build, driver, command,
   reps and load. Every sweep ends this way (owner, 2027-01-02). A card without
   a page gets one from its first sweep, with its line in the table of owners
   above and in `results.md`.
4. Then the next model, only among those a change touches since their last
   sweep, and models new to the card. The others keep their figures.

So a page can hold models measured at different commits, and the `Run` column
says which. Models are compared with each other only through their ratios; when
the oracle's build changes, the `Runs` entries tell the two apart. The card's
line in `results.md` follows in the same commit.

**After a slice** (owner, 2026-12-27). The page follows each slice that can
change speed, not only the sweeps, so that it stays current:

1. Once the slice has landed, measure infr at that commit on the cells the slice
   touches, plus `pp512@d16k` and `pp512@d32k`, with the command, reps and
   settings the page's figure was taken with. At depth, pass the reference run's
   restore time as `--rep-pause-ms`
   ([depth cells](benchmarking.md#depth-cells-start-from-an-idle-card)); without
   it a warm infr is divided by a cold llama.cpp. A reference taken without the
   pause has no such value: measure both tools on that cell.
2. Do not run the compared engine again. Its recorded `t/s` is a fixed
   reference: the new ratio is the new infr `t/s` over the recorded one, to two
   decimals where either `t/s` is a rounded integer. A cell with no reference
   yet gets both tools measured.
3. Replace the infr `t/s`, the ratio and the run in the cell's row, and move the
   row to the other table when it crosses 1.0. Slower results are recorded too.
4. Add one `Runs` entry for the slice: date, infr sha, driver, command, reps and
   load, and the `--rep-pause-ms` of its depth cells. The `Run` column reads
   `19, ref 11`: infr from Run 19, the compared engine from Run 11. An entry
   stays as long as a row names it, either way.
5. Commit the page on its own right after the slice, since it names the slice's
   sha.

**When a measurement shows that a page is out of date,** refresh its cells from
what `main` does by default right away, and again when the fix lands (owner,
2027-01-02). A figure taken with settings that are not the default never goes in
the tables.

A full sweep measures both tools and renews the references. If the driver, the
memory or the tool's settings have changed since the reference was taken, say so
in the `Runs` entry: the ratio then includes that change until the next sweep.

**How a measurement is recorded.** Every entry states:

- the date, the `infr` sha (or both shas of an A/B), and the oracle build, or
  the run its figure comes from;
- the exact command line, with `--config` and the env knobs set, and the model
  and quant;
- the rounds (`-r`), whether the arms were alternated (A, B, A, B) or ran in
  blocks, and the spread between rounds;
- the load: taken under `gatr perf`, or the CPU load read beside it;
- the raw `t/s` of both sides and the ratio, never the ratio alone.

An A/B of one lever (recorded in the owning topic doc, such as
`docs/kernel-tuning.md`, not on a device page) follows the same rules, with the
two values of the parameter in place of the two tools.

## Reading the numbers

Two things bite people:

**Ratios are against a moving target.** Every ratio is `infr ÷ llama.cpp` on
matched flags, so it shifts when _either_ side changes. A row that drops between
two snapshots may mean upstream got faster, not that infr got slower — the
`Runs` list in the device file under [devices/](devices/) names the
`llama-bench` build each figure used, and comparing across different oracles is
invalid. Between sweeps the recorded llama.cpp figure is a fixed reference
("After a slice", above), so there a ratio moves only with infr.

**To ask "did WE regress?", compare infr against infr.** Build the older commit
and A/B it on the same GPU, alternating order with cooldowns between runs. The
ratio table cannot answer that question and should not be used to try; see
[playbook.md](playbook.md) for the protocol and the measurement traps
(`pp4@d4096` in particular is ordering-sensitive, and a shape-itemised profile
is the only way to confirm the timed window holds the work you think it does).
