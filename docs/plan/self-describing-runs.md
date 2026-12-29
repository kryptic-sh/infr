# Self-describing benchmark runs

**Status:** planned 2026-12-21 at the owner's request; decisions D1 to D7 taken
by the owner the same day (below). Not started. **Sequencing (D6):** after
[benchmark-standard](benchmark-standard.md)'s S2 and before its S3 and S4, so
every device page [benchmark-standard](benchmark-standard.md) refreshes is
filled from the run record. Open to an outside contributor (pull request #144 is
pointed here).

## Why

A benchmark figure is only useful with the run that produced it:
`docs/perf/README.md`, [benchmark-standard](benchmark-standard.md)'s Method and
AGENTS.md ("Performance claims") ask every `Runs` entry for the date, the infr
sha, llama.cpp's `build_commit` and build type (and the fork, when it is not
upstream), the driver, the exact command, the arm order, the reps, the load or
`gatr perf` window, and each tool's ubatch. What `infr compare` reports today
(`crates/infr-cli/src/compare.rs`, `compare/sweep.rs`, `compare/standard.rs`):

- **`--standard`, text:** a header line with the infr sha (with `-dirty`, from
  `INFR_BUILD_SHA`), the device as given, the reps, "rounds per cell in ABBA
  order" and the `llama-bench` path; the Markdown table; a footer line per model
  with its trained context, both tools' ubatch and KV types, llama.cpp's
  `build_commit` and build number, and the load range.
- **`--standard --json`:** the same as top-level `infr_sha`, `device`, `reps`,
  `rounds` and `llama_bench`, the per-model provenance, and the load per cell.
  The `--json` flag exists only with `--standard`.
- **Single-model and `--sweep`:** text only; no sha, no device (not even the
  `--dev` given), no llama.cpp build; the sweep prints a bare table header, the
  single-model mode only `model / reps / ubatch`.
- **Nowhere:** the date and time, the resolved device name, vendor, driver and
  driver version (`infr tune show` reads them; `infr devices` does not), the
  host, the full command line, llama.cpp's build type or fork, the `gatr perf`
  window.
- **Keeping a run's output** takes a shell redirect, which leaves a partial file
  when the run is interrupted. `scripts/perf-sweep.sh` wraps the sweep to build
  the CLI, pick `MTL0` on macOS and name such a file.

So a `Runs` entry is assembled by hand, and an archived output says little about
itself once moved.

## Goal and acceptance

Every `infr compare` mode (single-model, `--sweep`, `--standard`) prints the
same run record, in both of its output formats, and can write its output to a
file:

- **The default output is the device-page layout (D3), in Markdown:** first a
  pasteable block (the summary table with its `Run` column filled with a run
  key; the `Runs` entry for that key as a Markdown list in
  `docs/perf/README.md`'s shape, built from the run record; and, for
  `--standard`, the per-cell detail table under it), then any sections a device
  page does not hold (S5). [benchmark-standard](benchmark-standard.md)'s Table
  layout says `compare` prints no `Run` column; S3 changes that sentence with
  the code. Pasting the block onto a page still means renumbering the run key
  and deleting the rows it supersedes, as `docs/perf/README.md` says.
- **`--format md|json`**, default `md`, replaces `compare`'s `--json` and picks
  the format of stdout and of the file. JSON carries the record as a top-level
  `run` object and the same rows structurally.
- **`--out-dir <dir>` (D1), optional and the only way to get a file:** without
  it the run writes no file, as today. With it, the run also writes its output,
  in the picked format, to `<dir>/<utc>-<sha>[-dirty]-<device>.<md|json>`, and
  prints the path on stderr; stdout is unchanged.
- **Accepted when:** each mode's pasteable block has the device-page table and
  `Runs` shapes (a test parses both), every `Runs` field `docs/perf/README.md`
  asks for is in the record or printed as `not recorded`, and
  `scripts/perf-sweep.sh` is gone.

### The run record

Built once per run, closed when it ends:

- **infr:** build sha with its dirty flag, crate version.
- **When:** UTC start and end, in a basic format with no `:` (file-name safe on
  Windows), for example `20261221T081500Z`. `infr-plat`'s `localtime` formats
  local time only; S2 adds a UTC arm (`gmtime_r` / `gmtime_s`) beside it.
- **The command line**, redacted (D4, below).
- **The device (D5):** what the `infr bench --json` child actually ran on:
  index, name, vendor, backend (Vulkan, Metal, CPU), driver name and driver
  version. Beside it, llama-bench's own `gpu_info`, `backends` and `cpu_info`
  from its JSON, so a run where the two tools picked different devices shows it.
- **The host:** OS and kernel version, CPU model, RAM size, and a label only
  when `--host-label <name>` is given (D2). The hostname is never recorded.
- **llama.cpp (D7):** the `llama-bench` binary by file name; `build_commit` and
  build number from its JSON; the fork, read from the binary's git checkout when
  it sits in one (the binary found on `PATH` first when given by name; `git` run
  headless on Windows; the remote URL redacted of any credentials), else
  `not recorded`, with `build_commit` staying the truth and a checkout commit
  that differs from it shown as such; the build type from
  `--llama-build-type <type>`, else `not recorded`. Never guessed.
- **The `gatr perf` window (D7):** when `GATR_PERF_ID` is set and equals
  `perf.record.id` in `gatr status --json`, the run holds the lock: record the
  lock's `what` and, as the window, the run's own start to its own end (the lock
  is held for all of it; gatr's `expires` moves on `perf-extend`, so it is not
  used to date the start); never the record's `host`, `cwd` or `command`.
  Otherwise `not recorded`.
- **Settings:** reps, rounds and arm order, the ubatch and thread flags, the
  config file's path (redacted), the tuning report's hash and match key (as
  `infr tune show` prints them), and the `--set` and `INFR_TUNE` overrides in
  effect (redacted).
- **Load:** the 1-minute load at the run's start and end, besides the per-cell
  load already recorded. On a platform with no load average (Windows) it prints
  `not recorded`.

### Redaction (D4)

Applied to the command line, every path and every override value, in both
formats and in the file:

- the home directory becomes `~`;
- a model is recorded as `repo:quant` (or its file name when it was given as a
  path outside the Hugging Face cache);
- a binary (`llama-bench`) by its file name;
- an override of a secret key is recorded by key with its value left out. A
  `SECRET_KEYS` list in `config::manifest`, checked against the config schema
  (`Config::all_paths()`, `crates/infr-core/src/config/load.rs`) rather than
  `KEYS` (which holds only keys with an `INFR_*` variable), names them;
  `serve.api_keys` is the first, and any key holding a credential is added to it
  with the key. A test fails on a secret key missing from the schema.

## Slices, in build order

Each slice's code is CLI-side except where it names `infr-plat` or `infr bench`.
No new dependency: UTC comes from S2's `infr-plat` arm; anything else that seems
to need a crate goes to an issue first (AGENTS.md "Before opening a pull
request").

### S1 — The device from the bench child

`infr bench --json` adds the device it ran on (the fields above) to its row, on
Vulkan, Metal and CPU. `Added` in the changelog.

**Verified by:** `crates/infr-cli/tests/bench_json_stdout.rs` extended to the
device fields (CPU, on a synthetic GGUF); a new ignored Vulkan test of the same
row, run on the XTX; a macOS-only, non-ignored Metal test in `infr-cli` that the
`macos` job's `cargo nextest run --workspace` picks up.

### S2 — The host and load readers in `infr-plat`

UTC formatting, OS and kernel version, CPU model and the 1-minute load move into
or join `infr-plat` (which already reads RAM, `mem::total`), each with its
Linux, macOS and Windows arm, or an explicit `None` that prints `not recorded`.
The load reader in `compare/cells.rs` (`load_1min`) moves here.

**Verified by:** each reader tested on the platform CI runs it on, and the
`None` arm shown to print `not recorded`.

### S3 — The run record and output writer in `--standard`

A `RunInfo` and a writer every row goes through (today rows are bare
`println!`), so stdout and a file get identical bytes. The run loop takes the
bench results through a trait or closure, so the tests drive a whole run without
spawning children, on a model from `infr_testkit::gguf::SyntheticModel` (as
`bench_json_stdout.rs` does) for `ModelBench::new` and `trained_context`. The
run loop also takes an injected stop check (the shutdown latch in production):
`infr_core::shutdown` has no reset, so a test must not set it. The same slice
changes [benchmark-standard](benchmark-standard.md)'s Table layout sentence that
`compare` prints no `Run` column. `--standard`'s `md` output becomes the
device-page layout; its JSON moves the top-level fields under `run`. Redaction
(D4) and `SECRET_KEYS` land here.

`Breaking`: the JSON's top-level fields move under `run`; the text output's
layout changes.

**Verified by:** tests through the writer, with stubbed bench and llama-bench
results, asserting every record field in both formats, the redaction (a home
path, a model path, a secret `--set`), and that the `md` output parses as the
device-page table; each shown to fail with a field or a redaction removed.

### S4 — `--format` and `--out-dir` for `--standard`

`--format md|json` replaces `--json` (`Breaking`; no alias before 1.0). Every
place naming `compare … --json` changes with it: `docs/perf/benchmarking.md`,
AGENTS.md "Common commands", the `json` argument's doc in `cli.rs`, and
`standard.rs`'s module doc, `emit` doc and `StandardOpts`. `compare` is then the
only command with `--format` while `bench`, `tune show` and `tune check` keep
`--json`; that difference is noted in `docs/perf/benchmarking.md`.

`--out-dir`:

- **Which runs write a file.** A run that completes writes it, including one
  whose cells recorded `error:` or `not run:` rows (that is its result). A run
  that is interrupted or exits with an error writes none.
- **Interruption.** Today compare does not poll `infr_core::shutdown`'s latch:
  the first Ctrl-C kills the children and every remaining cell records `error:`.
  This slice checks it (through S3's stop check) between cells, stops, removes
  the temporary file, and exits 130.
- **The write.** The output goes to a temporary file in the target directory,
  named from the start time and process id
  (`.infr-compare-<utc>-<pid>.partial`), so a hard kill's leftover is
  recognisable and no name depends on a device not yet known; synced and closed
  before it is renamed (Windows refuses to rename an open file). The rename
  never replaces: a new `infr-plat` helper beside `persist::commit_file` (which
  does replace) renames without replacement on each OS (`renameat2` with
  `RENAME_NOREPLACE` on Linux, falling back to a hard link and unlink where the
  filesystem refuses it; `renamex_np` with `RENAME_EXCL` on macOS; `MoveFileExW`
  without `MOVEFILE_REPLACE_EXISTING` on Windows) and makes the rename durable
  as `commit_file` does (a directory sync, or `MOVEFILE_WRITE_THROUGH`). When
  the name is taken it retries with `-2`, `-3` and on; when the filesystem
  refuses every no-replace mechanism it fails loudly and keeps the `.partial`.
  It retries briefly on Windows' `ERROR_ACCESS_DENIED` (antivirus and the
  indexer), as the tests' `retry_denied` does.
- **The file name.** Chosen at the rename: `<device>` is the resolved device
  name, or the `--dev` given when no infr cell reported one, sanitized to
  letters, digits, `-` and `_`.

**Verified by:** tests of the file name and sanitizing; of the file matching
stdout byte for byte; of no file and no `.partial` after an interrupted run (the
injected stop check set mid-run); of a run with `error:` rows still writing; and
of the no-replace rename under a name clash, on Linux, macOS and Windows in CI.
Each shown to fail with its guard removed.

### S5 — Single-model and `--sweep`

Both modes get the record, the device-page `md` layout, `--format` and
`--out-dir`, through S3's writer. They have no JSON today, so this slice designs
it: the sweep's gap matrix and its biggest-gaps ranking, and the single-model
mode's sections (context load, reply, the MTP arm with its speedups, short turn,
turn, and DiffusionGemma's rows), each with raw t/s for both tools. `Added` for
their JSON. In `md`, the pasteable block holds the rows a device page keeps; the
ranking, the MTP speedups and DiffusionGemma's informational line follow it.
These modes run each tool once, not ABBA, and record no per-cell spread, so
their `Runs` entry says so and there is no detail table.

**Verified by:** S3's and S4's tests extended to both modes.

### S6 — Remove `scripts/perf-sweep.sh`

`infr compare --sweep --out-dir target/perf` replaces it. Its build step and the
macOS `MTL0` choice become a line each in `docs/perf/benchmarking.md`. Delete
the script and every mention a grep finds, pointing them at the command.

### S7 — The docs use the record

`docs/perf/README.md` says a `Runs` entry comes from the run record, which field
is which, and that `not recorded` fields are filled by hand or left as such.
`docs/perf/benchmarking.md` and AGENTS.md "Common commands" document `--format`,
`--out-dir`, `--host-label` and `--llama-build-type`, `benchmarking.md` with an
example each.

## Decisions, taken by the owner 2026-12-21

- **D1:** `--out-dir` is a flag only, no config key: stdout is the normal use,
  and a file is written only when asked for.
- **D2:** the hostname is never recorded; a label only when `--host-label` is
  given.
- **D3:** the default output is Markdown in the device-page layout, the `Run`
  column filled.
- **D4:** redaction as above: `~` for the home directory, models as
  `repo:quant`, binaries by file name, values of keys marked secret left out.
- **D5:** the device comes from the `infr bench --json` child that ran on it,
  with llama-bench's own device fields beside it.
- **D6:** this plan lands after [benchmark-standard](benchmark-standard.md)'s S2
  and before its S3 and S4.
- **D7:** the fork and the `gatr perf` window are detected, the build type is a
  flag, and anything unknown prints `not recorded`.

## Not in this plan

- `infr bench`'s output beyond S1's device fields, and its `--json` flag.
- Collecting archives anywhere: files stay where `--out-dir` puts them.
- Any change to [benchmark-standard](benchmark-standard.md)'s shapes, cells or
  method; its table layout changes only by the filled `Run` column (S3).
