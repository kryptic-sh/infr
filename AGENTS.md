# Repository instructions

## Shell and local tests

- Use Git Bash on Windows when available. Do not use PowerShell.
- Keep Windows builds and tests native to Windows; do not substitute WSL for
  Windows verification.
- Run all local tests and their subprocesses headlessly, without visible console
  windows. Use hidden or no-window process creation when a runner needs it.
- Both GPUs on the Windows box may be used: the integrated GPU and the RX 7900
  XTX. Pick the device with `INFR_DEV` after checking `infr devices`, say which
  one a result came from, and run GPU workloads serially.
- Prefer cached small models. Downloading a model to test with is allowed while
  disk space lasts; check the free space and the file size first.
- Use model files only from official or reputable sources: the model's own
  publisher, `ggml-org`, `unsloth`, `lmstudio-community`, `mlx-community`; and
  `turboderp`'s own repos, for EXL3 models only (the format's author; no listed
  source publishes EXL3). Never an individual's re-upload, merge or fine-tune,
  to keep malware out. Never load pickle files (`.bin`, `.pt`, `.pth`, `.ckpt`)
  or run code a model repo ships.

## How the docs are organized

`docs/README.md` indexes every doc, maps the folders, and its "How these docs
are organized" section states the rules; read it before moving or adding a doc.

- `docs/backlog.md` is open work only. Delete an item when it ships or is
  closed.
- Facts, measurements, decisions and declined ideas go in the doc that owns the
  topic, not in the backlog or a plan.
- A plan is deleted when it ships: leftovers to the backlog, what it established
  to the owning doc.
- A page under `docs/perf/devices/` is edited only by the machine it describes.
- A move changes no wording and lands apart from content edits.
- **Never cite a file that is not in the repo:** no log, script, capture or
  directory under `~/.cache`, `~/infr-logs`, `/tmp`, a scratchpad or anywhere
  else on one machine, in a doc, a code comment, a tuning row or a commit
  message. Such files are not persistent, and nobody else can open them. Put
  what it showed in the doc: the figures, the command, the commit, the device
  and driver. A script others need to repeat the result is committed. Allowed: a
  path infr or another tool uses, where the text explains that behaviour (the
  Hugging Face cache, the reference cache, `target/release/infr` in a command),
  and a public upstream source, named by its repository.
  `crates/infr-core/tests/no_local_file_citations.rs` fails on such a citation;
  each exemption there states its reason.

### The backlog is open work only

- **An entry holds only what is still open:** the work, what it would take, the
  evidence in a line or two (a test name, a sha, the figure itself), and the
  decision it waits on, with the options. A decision waiting on the owner is
  open work; one already made is not.
- **No lab notebook.** Measurement tables, run logs, diagnosis narratives,
  history and decisions already made go to the doc that owns the topic
  (`docs/kernel-tuning.md`, `docs/testing/gpu-tolerance.md`, a device page,
  `docs/models/…`), linked from the entry in one line.
- **Delete, never annotate.** A slice that ships or closes an item deletes its
  entry in the same commit. A partly done item is cut down to what is left. No
  "done", "fixed", "closed" or "landed" text stays behind: `git log` is the
  history.
- **Declined ideas** go to the owning doc's record of what was tried, not to the
  backlog.
- **Re-verify before carrying an entry forward.** Whoever touches an entry
  checks its claims against the tree and deletes what no longer holds.
- **Prune as you go, without being asked.** When the backlog has grown well past
  what one read can take in, the orchestrator runs a pruning pass: a reader
  proposes delete, move or trim for each entry, a writer applies it, and a
  reviewer checks that nothing open was lost. Moves and wording edits land in
  separate commits.

### Device pages are perf data only

- **Read `docs/perf/README.md` before editing anything under `docs/perf/`:** it
  holds the full layout and the recording rules.
- A page under `docs/perf/devices/` holds the header table, one summary table
  (every model tested on the card, latest figure per model, quant and shape,
  with a `Run` column and a `Runs` list of date, sha, llama.cpp build, driver,
  command, arm order, reps, load and each tool's ubatch) and dated A/Bs (Setup,
  one raw-t/s table, a one-line Verdict).
- No prose there. Analysis, diagnosis, profiles, history and methodology go to
  the topic doc, linked in one line.
- Freshness: when a newer figure supersedes an entry, delete the entry. If
  something cites it, repoint the citation to `<path>` at `<sha>` first.
  `git log` is the history.

## Common commands

`infr <cmd> --help` is the flag reference; `docs/config.md` maps each flag to
its config key and `INFR_*` variable. `--set <config.path>=V` (repeatable) works
on every command. Run GPU commands one at a time.

- `infr devices`: lists the Vulkan GPUs with their index. Pick one with
  `--dev Vulkan1` or `INFR_DEV=Vulkan1`; unset means the first discrete GPU. Say
  which device a result came from.
- `infr pull <org/repo>[:<quant>]`: downloads into the HF cache
  (`~/.cache/huggingface/hub`), quant default `Q4_K_M`. Known sources only (see
  above); compare the blob's `sha256sum` with its file name before trusting it.
- `infr run <model> "<message>"`: one reply and exit; without the message it
  opens a REPL. Auto-pulls. `--max-new`, `--temp 0 --seed N` for repeatable
  output, `--no-think` for `<think>` models.
- `infr serve <model> [--addr 127.0.0.1:8080] [-n <slots>] [--ctx <tokens>]`:
  the OpenAI-compatible server. `-n` divides the context window by the slot
  count. Routes and request fields are in `docs/server.md`.
- `infr bench <model> -p 512 -n 0` (prefill) or `-p 0 -n 128` (decode), with
  `-d <depth>`, `-r <reps>`, `--ctx`, `--pg P,G`, `--json`. The default workload
  is random ids, as `llama-bench` feeds, so figures compare; `--workload text`
  is the opt-in real-text mode. A short run can measure clock ramping, so use
  pp2048 and more reps (`docs/perf/benchmarking.md`).
- `infr compare <model> --ctx 16384,32768 --gen 256 --turn 2048,256`: infr
  against llama.cpp at depth (these are the defaults; `--ctx` is the depth list,
  16384 prints as `16k`). `--sweep <models...>` prints the gap matrix over
  `pp512@d0`, `tg128@d0`, `tg64@d<--sweep-depth>` and `pp4@d<--sweep-depth>`.
  `--standard <models...>` runs plan 40's standard set (`docs/plan/40-*`): every
  cell twice per tool in ABBA order, `-r` reps each, as a
  `Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama` markdown table
  (`--json` for one JSON object), with an unrunnable cell listed as
  `not run: context` or `not run: memory`. It shells out to `llama-bench` (on
  `PATH`, or `--llama-bench <path>`; build it from `ref/llama.cpp` with Vulkan),
  same device and `-ngl` for both. For Prism ML Bonsai models, always pass
  `--llama-bench` pointing to a `llama-bench` built from the Bonsai fork
  (`ref/llama.cpp-bonsai`, https://github.com/PrismML-Eng/llama.cpp) rather than
  upstream `ref/llama.cpp`, because the fork carries better overall Bonsai
  support, and record the fork and commit in the run's provenance. `--dev`
  defaults to `Vulkan0` here, unlike `run` and `devices` (first discrete GPU).
  `--turn P,G` is one shape per flag; repeat it for several (`--turn 8192,512`
  adds the large turn). Record both tools' `t/s`.
- Per-op profiler: `INFR_PROF_OPS=1` prints per-kernel device time at exit
  (`INFR_PROF_OP_SHAPES=1` itemizes by shape). Decode replays an untimed
  recording, so add `INFR_SEAM_NO_REPLAY=1` for decode op times.
  `INFR_PROF_STAGES=1` prints host-side stage timing; `INFR_PROF_VRAM=1` logs
  VRAM checkpoints, each costing a budget query and a mutex, with the live
  `VkDeviceMemory` count (P2P and UMA-probe imports included) on every
  checkpoint line and a
  `vram forward N on <dev>: live memory objects BEFORE -> AFTER, opened K, empty kept X MiB`
  line per forward, taken around the backend's `execute` call only (each count
  takes the pool lock to sum its block counters): K is the blocks the pool made
  in the call (blocks destroyed = K - (AFTER - BEFORE), when nothing outside the
  pool, P2P or UMA-probe imports, changed in it), X the bytes of the
  device-local empty blocks it holds after it. Profiling slows the run: never
  quote its `t/s`.
- `infr tune show [--dev Vulkan0]`: the tuning rows the device matched and every
  parameter's value with where it came from. For an A/B, change one parameter
  and alternate the arms: `--set kernels.vulkan.tune.<family>.<param>=V` or
  `INFR_TUNE=<family>.<param>=V`.
- Tolerance gate: the `gpu_seam_tolerance_*` tests, serially on one device:
  `INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance)'`.
  The numbers come from `-E 'test(=measure_gpu_tolerance)'` instead; without a
  filter the run takes every ignored test, `gpu_planted_*` included.
  `INFR_TOL_REFCACHE` picks the CPU-reference cache mode. See
  `docs/testing/gpu-tolerance.md`.
- Wrap heavy runs in `gatr job` and timings in `gatr perf` (the global rules say
  how).

## Branch and delivery

- Finished work lands on `main`, and only the orchestrating session pushes
  there. Every other session pushes its slice to its own branch
  (`<machine>/<slice>`, see Naming), sends the orchestrator the branch and sha,
  and goes on with its next slice; it opens no pull request and does not push to
  a branch it has handed over. The orchestrator reads it, rebases it and lands
  it. A session working alone is its own orchestrator.
- Pull the latest changes before continuing each slice of work, preserving local
  changes when integrating upstream work.
- Keep the docs up to date in the same commit as the change, whether it lands on
  `main` directly or through a pull request. Every doc that describes what
  changed is updated: `README.md`, `docs/config.md`, `infr.example.toml`,
  `docs/kernel-tuning.md`, `docs/server.md`, `docs/perf/`,
  `docs/testing/gpu-tolerance.md`, the plans under `docs/plan/`, and code doc
  comments. A doc that no longer matches the code is a defect, the same as a
  failing test; grep the docs for the names a change touches before committing.
  The list in "Changelog and docs, in the same pull request" below applies to
  direct commits too.
- Run what CI's `linux` job runs before pushing: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets --locked -- -D warnings` (plus the
  same with `--features infr-llama/mutations`, and
  `cargo clippy -p infr-cli --all-targets --locked --features profile -- -D warnings`),
  `cargo build --workspace --locked`, `cargo nextest run --workspace --locked`,
  `cargo test --doc --workspace --locked`,
  `RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links" cargo doc --workspace --no-deps --locked --keep-going`,
  `cargo nextest run -p infr-llama --locked --features mutations --test gpu_tolerance -E 'test(planted_bugs_fail_the_gate_on_the_cpu) | test(/^planted::shadow::tests::/)'`,
  `cargo audit` and `cargo machete`. The doc check fails on a public item's doc
  linking to a private one.
- CI updates to the latest stable Rust (the `kryptic-sh/actions/rust-setup` step
  syncs the channel `rust-toolchain.toml` names) before running checks; run
  `rustup check` locally so your clippy pass is not behind CI's lints.
- CI also runs `cargo machete` (unused dependencies), as a step of the `linux`
  job (one job per OS: `linux`, `windows`, `macos`, built on
  `kryptic-sh/actions/rust-checks`). A dependency used only through a macro's
  expansion goes under `[package.metadata.cargo-machete] ignored` with a comment
  saying where.
- Apple (`aarch64-apple-darwin`, covering the pure-Rust crates including
  `infr-metal` — matching `.github/workflows/ci.yml`'s `metal-check` job) and
  Windows (`x86_64-pc-windows-msvc`) `cfg` arms can be clippy-checked from Linux
  via
  `cargo clippy -p infr-plat -p infr-prof -p infr-prof-rt -p infr-core -p infr-gguf -p infr-cpu -p infr-vulkan -p infr-metal -p infr-testkit --all-targets --locked --target <triple> -- -D warnings`.
  This catches `cfg`-gated drift before pushing; crates pulling C/C++
  dependencies (`ring`, `onig_sys`) stay covered by the native CI jobs.
- Watch CI for the pushed commit, inspect its jobs, and resolve failures before
  considering the slice complete. Poll CI with `gh run view`, not `gh run watch`
  (which blocks and burns API quota on repeated polling). A successful push
  alone is not verification. A push cancels the run before it, so let a run
  finish before pushing the next slice when its verdict is still owed.
- macOS CI blocks a release, not a slice. On a push to `main`, a macOS job that
  fails or never gets a runner does not hold the slice back unless the change is
  macOS- or Metal-specific; do not wait for it or rerun it. On a `v*` tag every
  macOS job must pass before anything is published. Likewise a `CI verdict` that
  is red or pending only because of the `macos` job (a failure or no runner)
  does not hold a slice that is not macOS- or Metal-specific; it still blocks a
  release.

## How work is run

- The main agent orchestrates. Each slice goes through a coder agent, then a
  separate reviewer agent that reads the diff without being told what to
  conclude; the orchestrator re-checks both reports against the tree before
  committing.
- Between review rounds the coder runs a light gate:
  `cargo fmt --all -- --check`, clippy, and the tests of the crates the change
  touches. The full gate above (what CI runs) runs once, on the final tree,
  before the slice is pushed.
- Keep incremental builds on, and reuse one checkout per stream of work, reset
  to `origin/main` between slices, rather than a fresh worktree per slice: a
  cold build costs minutes and tens of gigabytes. A target that a full disk or a
  crash corrupted gets one `cargo clean`.
- While sub-agents are working, the orchestrator plans what comes next rather
  than waiting: plans under `docs/plan/`, findings in `docs/backlog.md`.
- Refactor first (owner, 2026-12-23). Before starting work in an area of the
  code with a pending refactor (a slice in `docs/plan/`, or a file past the
  limits in "File size" that the work would change), do the refactor first, land
  it, and write the change on the new layout, so that the testing is not done
  twice. Work already under way there is parked and rebased onto the refactor.
  Long test runs whose evidence the refactor would make stale (the tolerance
  gate's cached references, deep runs) start after it. The refactor stays a move
  or a behaviour-preserving cut in commits of its own, as "File size" says.
- When the backlog's actionable items run out, have a reviewer read a part of
  the codebase no earlier pass covered and record what it finds in the backlog.
- Work across machines. Several sessions on different machines work on infr at
  once; one orchestrating session decides what each works on, and no two
  overlap. A slice goes to the machine that has the hardware its evidence comes
  from (diagnosis, measurement, verification), not to whoever wrote the code;
  machine-agnostic work is assigned by the orchestrator. A check on another
  machine's hardware is one request, not a diagnosis by message round trips.
  Device pages under `docs/perf/devices/` are owned by the machine they
  describe, and tuning rows by the driver they name; a row matching every driver
  needs the orchestrator's OK. Shared code is sequenced between sessions, never
  edited by two at once.
- Releases. The orchestrating session decides when to cut one: after big
  progress (a large perf win, a new model family or format, a fix users want),
  once it has safely landed. Nothing is pushed to `main` from the cut until the
  release run is confirmed published. The GitHub release body is the version's
  `CHANGELOG.md` section, extracted by `publish-github-release`; the heading
  must match the tag's version without the leading `v` (so `v0.7.0-rc1` needs
  `## [0.7.0-rc1]`), and a tag whose section is missing, empty, or duplicated
  fails the release.
- Models and disk. Test models from the sources listed above may be downloaded
  without asking while the disk has room: check the free space and the file
  size, run big downloads under `gatr job`, and `sha256sum` the blob against its
  name. Keep the disk in check: delete scratch build directories, finished
  worktrees, and models that a grep of the docs, tests and tolerance rows shows
  nothing names (no gate, device-page benchmark or work in flight), each by
  explicit name, and report what was freed.
- Building two commits for an A/B: export each with
  `git archive <sha> | tar -x -C <dir>` outside the checkout, so the working
  tree is untouched. If both share one `CARGO_TARGET_DIR`, run
  `find <dir>/crates -type f -exec touch {} +` before building each:
  `git archive` stamps files with the commit time, older than the other tree's
  build output, so cargo silently reuses the other commit's artifacts (a build
  of one commit failed to compile against the other's `infr-vulkan` this way).
  Check that the two binaries differ (`cmp`).

## Where a memory goes

The owner's rules (2026-12-22), by what the fact depends on:

- **This project, any machine:** here in `AGENTS.md`, as a short rule; the
  longer explanation goes in the doc that owns the topic. A lesson goes in the
  next section. A session sends it to the orchestrator, which adds it.
- **This project and one machine:** that machine's own memory for this project.
  A fact about a card or driver that shapes how kernels are written, tested or
  tuned is not private to a machine: it goes in the docs.
- **One machine, any project:** that machine's global memory, where the harness
  has one, never a shared rules file deployed from the dotfiles. Name the
  machine in it, since such a folder can be copied to another one.

A fact that mixes these is split. Open work goes to `docs/backlog.md`. A memory
never holds a secret, finished work, or what the repo or `git log` already says.

## Lessons learned

Each of these cost one of our sessions a wrong result or lost hours. They hold
on any machine; what is true of one card or driver is in the doc that owns it. A
session that learns another sends it to the orchestrator, which adds it here.

**Is the result real?**

- Fluent output does not show that the model math is right, and neither does the
  CPU and the GPU agreeing: a defect in the shared graph is in both. Compare
  logits with llama.cpp's on the same token ids, at several prompt lengths, and
  run a model known to be good through the same harness.
- A skipped test passes. Set `INFR_TEST_REQUIRE_MODELS=1` on GPU runs, where the
  models should be there, and leave it unset for the full CPU gate, as CI does.
  Search the log for `skip` before counting a pass as coverage: a driver that
  cannot pin a subgroup width skips that width's tests, planted mistakes
  included.
- Print a command's exit code before filtering its output. A `grep` for results
  hides a failed build, and a pipe returns the last command's status, so
  `if pgrep … | cut …` is always true. A summary script that truncates can cut
  off the one line that mattered. Two filtered logs compared with `diff` are
  "identical" when both runs failed: check each side's exit code first.
- To show that each fix has a test, undo one fix at a time and rerun its test.
  Compare a hash of the tree before and after, so no undo is left behind.
- For a rule over several inputs (flag, config, device), have the reviewer run
  the whole table on the old and the new build. When the brief dictates the fix,
  ask the reviewer to attack that too.
- A filter that matches nothing measures nothing. `INFR_TOL_MODELS` takes the
  model key (`bonsai2-2b`), not the test's suffix (`bonsai2`); check that the
  log holds measurements.
- Compare how many tests a filter selected with how many you expect. A test
  behind a cargo feature (`gpu_planted_*` needs `--features mutations`) vanishes
  from the run without a word.
- A test of summation order or contraction needs inputs whose products and sums
  round. On exact inputs every order gives the same bits, and the test passes on
  the wrong one. Reading the shader does not settle it either: the driver may
  contract any multiply-add that is not `precise`.
- Check the probe before reporting the bug it found. A kernel test sizes ids,
  `x` and `y` for every row and slot: a short buffer reads out of range and can
  reset the driver, which looks like a kernel bug.
- When no test catches a planted mistake, first check that the code can change a
  result at all. If it cannot, remove it instead of writing a test for it.
- A test that only counts failures passes on the wrong failure. Assert the
  message.
- Bit-identical output on one driver says nothing about another.
- A GPU failure that does not follow the code can be persisted driver state: try
  a run without the pipeline cache (`docs/config.md`), and keep a copy of the
  cache file before deleting it.

**Builds and scripts**

- One target directory per worktree or exported tree. Trees that share one reuse
  each other's artifacts, and a build that succeeds may then test the wrong
  code. Rerun a result that came from a shared one.
- Copy a binary you will time out of `target/` under its own name; the next
  build replaces it.
- Before a full gate, check the free disk space: a cold one needs tens of
  gigabytes.
- `gatr job` registers a job; it does not wait for other jobs. On a small
  machine, start one only when `gatr status` lists none running.
- A shader that builds here can fail in CI, whose `glslc` is older. Keep a
  global `const` in GLSL to plain literals: one set from `uintBitsToFloat(...)`
  built locally and failed there.
- Stopping a script can leave the build or the GPU run it started going, even
  after the `gatr` lock is free. Look for its child processes, and end them by
  PID, before starting the next job or switching the tree's commit.
- Bash reads a script while it runs: write a new one, never edit the one that is
  running. After a detached launch, check within seconds that its log grows.

**CI and handing work over**

- A push to a work branch starts no CI; only `main`, tags and pull requests do.
  Start it with `gh workflow run ci.yml --ref <branch>`. No newer run cancels a
  dispatched one, so cancel your own outdated runs.
- All sessions share one GitHub API limit. Look at a run once, 20 to 30 minutes
  after it started, instead of polling it.
- A job's log can be read only once the whole run has finished.
- Read a sha from `git rev-parse` after the push, then send it. Cite only pushed
  commits: a rebase changes the id and the citation goes dead.
- Record the tree id the gate ran on (`git rev-parse HEAD^{tree}`) and compare
  it before pushing, above all after a rebase or a squash.
- `gh run list --branch main` lists every workflow's runs. Add
  `--workflow ci.yml`, or another one's green run looks like CI's.
- A macOS job that was cancelled with no steps never got a runner. Read the
  check run's annotations before looking for a bug.
- Prettier versions disagree on the same file: run `npx --yes prettier@3.10.3`.
- Give a sub-agent the exact tool paths and known limits in its brief, or each
  fresh one finds them out again.
- A question goes up the chain: a sub-agent asks its session, a session asks the
  orchestrator, and the orchestrator asks the owner. Nobody waits with a
  blocking prompt; open work goes on, with the best proper solution available.
  These always wait for the owner: widening a bound or weakening a test,
  deleting work or branches, a force-push outside our own branches, a new
  dependency, and posting on GitHub.

**The tolerance gate**

- Keep the CPU quiet while it runs. Its watchdog (`GATE_TIMEOUT`) can end a run
  on a loaded machine without a verdict.
- Read the log, not just the exit code: on a card that has not switched to the
  emulated gate, an `UNEXPECTED` shadow verdict is only logged.
- Change the files that are in the reference cache's fingerprint before a sweep,
  not after it, or every CPU reference is computed twice.

**Timings**

- Show by the kernel log or a profile that the changed kernel runs in the cell
  you are about to time.
- A short cell at `-r 3` can measure the clocks climbing. Print the reps; if
  they still rise, run 20 and average the last 10. Alternate both tools and warm
  both up: one that always runs last, or without a warm-up, gives a false ratio.
- `infr bench` with `-n` above 0 reports only the decode, whatever `-p` says.
  Time a prompt with `-n 0`, and check the row counts in the log before calling
  a several-row kernel tested.
- Compare the driver's machine code first where it can be dumped: identical code
  needs no timing.
- After a warm-up run, time both orders (A, B, B, A). The first run on a cool
  card is the fastest, so the build that always goes second looks slower.
- Measure before designing. Our guesses at what makes a kernel slow have been
  wrong more often than right.
- A regression is diagnosed before it is reverted: keep the version that showed
  it until you know where the time went.
- gatr starts every waiting job at once when a perf lock frees, so GPU profiles
  queued as separate jobs overlap. Run them one after another in one script, or
  under `gatr perf`.
- `gatr perf` runs back to back let one waiting job in per gap, so another
  agent's checks can starve. Hold the later runs on a flag file until those are
  done.
- A brief for an agent that works beside a timing says: nothing heavy outside
  `gatr`, and no searches outside the repo.

## What to work on

- **The order (owner, 2026-12-22):** what blocks other work, then accuracy, then
  the biggest speed gaps, then smaller gains, then cleanup. New model support
  comes last, after all of these. A free machine takes the highest item it can
  do. The target is to beat llama.cpp on every supported model and on every
  machine's hardware, shallow and at 16k and 32k depth, with accuracy held.
  `docs/backlog.md` (`B-HANDOFF`) has the current queue.
- Accuracy comes first. A performance change is accepted when its output stays
  within the accuracy bounds: unchanged (shown by a bit-identity check), or held
  to the CPU reference within the tolerance harness's rows on every model and
  configuration it touches. Moving closer to the reference is not required, but
  the change states what moved and by how much, and it never widens a bound to
  fit. Fast and wrong, past a bound, is not an option.
- Performance comes next, ahead of everything else in improvement work. Where
  accuracy costs speed, take the accuracy, then look for a way to win the speed
  back without giving it up. An accuracy gap that exists today is a defect to
  investigate and close, not a cost that was accepted.
- Depth outweighs shallow work. A performance change that makes shallow prefill
  or decode (short prompts, small KV depth) slower is acceptable when it makes
  long or deep prefill and decode (long prompts, deep KV) faster: coding agents
  run at depth, and that is where speed matters most. Take wins where they are:
  a change that matches at depth (within the run-to-run spread) and is faster
  shallow is accepted too. Measure both ends, state the trade-off in the change,
  and keep the accuracy rule above.
- Keep a correct kernel even when it is not faster on the devices we have. A
  kernel that passes its accuracy checks (bit identity, or the tolerance rows)
  lands behind its tuning parameter, off by default where it does not win, so
  users on hardware we do not have can try it and report back. Record what was
  measured and on which devices in the parameter's docs; the backlog holds only
  what is still open. A kernel is removed only once the hardware it could serve
  is well covered and it is known for a fact to be of no use there.
- Keep an experimental kernel we plan to revisit or keep developing, even when
  it fails its accuracy checks today. It is marked experimental by name (see
  Naming), lands off by default behind its tuning parameter, and no row in
  `table.toml` may select it: a user reaches it only by choosing it explicitly.
  Its parameter's docs say it is experimental, what it fails and by how much, on
  which devices; a backlog entry names the planned work and what it would
  change. When that work is dropped, the kernel is removed with its entry. When
  it passes its checks, it loses the prefix and becomes an ordinary kernel under
  the rule above.
- Make kernel shapes and tiers tunable per hardware. Every new GPU kernel
  variant, tile geometry, split-K / chunking policy, or dispatch threshold must
  be exposed through `crates/infr-vulkan/src/tuning/` (`families.rs` +
  `table.toml` + `.toml` fixture snapshots + `docs/config.md`,
  `docs/kernel-tuning.md` and `infr.example.toml`) rather than hardcoded to one
  device class. Keep safe defaults for untested GPUs and enable
  hardware-specific shapes via device or class rows in `table.toml` once
  verified and measured on that hardware.
- Promote cross-tier tuning wins to defaults. When a tuning parameter is
  measured as a win on both slow GPUs (such as integrated GPUs or entry-level
  discrete cards) and fast discrete GPUs (such as the RX 7900 XTX), it scales
  across hardware classes and should have its default flipped in
  `crates/infr-vulkan/src/tuning/families.rs` rather than staying opt-in per
  device. Remove now-redundant opt-in rows from `table.toml` and keep explicit
  overrides only for hardware where the parameter was measured to lose or must
  stay off.
- Only hardware-accelerated compute and math features belong in `Capabilities`.
  Mark a Vulkan compute or math feature (`i8_dot`, `f16`, `bf16`, `f8`,
  cooperative matrix, etc.) as available in `Capabilities` only when the driver
  reports it as hardware-accelerated — never treat a software-emulated driver
  extension (such as `VK_KHR_shader_integer_dot_product` when
  `integerDotProduct4x8BitPackedSignedAccelerated` is false) as available,
  because emulated paths are slower than native float.
- Speed is not given up for cleaner or more convenient code (owner, 2026-12-22).
  A converted or refactored hot path becomes the default only once it is shown
  no slower than what it replaces, on each driver.
- Which subgroup width a card and driver runs is decided by measurement: the
  hardware's own width by default, and a `table.toml` row where another native
  width is faster. Never an emulated width.
- When a GPU built-in (`exp`, `tanh`) is a source of error, report its per-op
  error, its share of the gap and what a precise version costs. The owner
  chooses between modelling it in the emulation and changing the kernel.
- Do not shy away from a large refactor when it is worth it for correctness, for
  performance, or for both. Say what it buys, and verify it: a test that can
  fail for correctness, a measurement for performance.
- New model families and planned features are in scope, in the order above.
  Support recent models people will actually run; an older or less useful family
  gets support only when it is genuinely little work. The reference for a port
  is the llama.cpp checkout at `ref/llama.cpp` (gitignored: clone
  https://github.com/ggml-org/llama.cpp there), and for Prism ML Bonsai models
  (ternary/1-bit formats, `Q2_0`/`PQ2_0`/`PTQ1_0`, Bonsai 2/2.5) the fork at
  `ref/llama.cpp-bonsai` (gitignored: clone
  https://github.com/PrismML-Eng/llama.cpp there). Performance comparisons for
  Bonsai models must always use `llama-bench` built from `ref/llama.cpp-bonsai`
  as the baseline — never upstream `ref/llama.cpp` — because the fork carries
  better overall Bonsai support, and every run record names the fork and commit.
  For what llama.cpp does not cover, the references sit beside it in the same
  gitignored `ref/` directory, each a shallow clone of the upstream repository:
  `ref/transformers` (https://github.com/huggingface/transformers: Hugging Face
  safetensors directories, configs, tokenizers, FP8 / GPTQ / AWQ),
  `ref/diffusers` (https://github.com/huggingface/diffusers: image generation
  pipelines, FLUX.2), `ref/mlx` and `ref/mlx-lm`
  (https://github.com/ml-explore/mlx, https://github.com/ml-explore/mlx-lm: MLX
  quantized formats), `ref/exllamav3`
  (https://github.com/turboderp-org/exllamav3: EXL3) and
  `ref/stable-diffusion.cpp` (https://github.com/leejet/stable-diffusion.cpp:
  FLUX GGUF layouts). Plans 29 to 31 say which slice uses which. `ref/.venv` is
  the Python environment that runs them as oracles;
  `docs/testing/reference-implementations.md` says how to recreate it.
- A reference is used only under a licence compatible with infr's MIT licence:
  MIT, BSD or Apache-2.0, checked before it is cloned and recorded in the
  README's Acknowledgments. Reading a reference and writing our own code is the
  norm. Code transcribed from an Apache-2.0 source (`transformers`, `diffusers`)
  keeps its copyright and licence notice where it lands, as that licence
  requires. A GPL or unlicensed source is not used as a reference.
- Streaming is a standing goal: disk to DRAM to VRAM, so that any model size
  runs on any hardware. That includes the cache eviction logic in every tier,
  which should be as fast as it can be made.
- `infr bench`'s default workload stays llama-bench compatible:
  `rand() % n_vocab` ids for prefill, the depth fill and decode, as llama-bench
  does, so numbers compare directly. Real text in and the model's own decoded
  tokens out is an opt-in mode.

- No backward compatibility before 1.0. A change may rename or remove a config
  key, `INFR_*` variable, CLI flag, tuning parameter, public API or file format
  outright: do not keep the old name as an alias, a deprecated path or a
  fallback. Remove it, update every caller, test and doc that used it, and list
  the change under `Breaking` in `CHANGELOG.md`.

## Naming

Name new things the way the code around them already is; these are the
conventions in use.

- **Rust:** rustfmt and clippy's: `snake_case` functions and modules,
  `CamelCase` types, `SCREAMING_SNAKE_CASE` constants.
- **Tests:** a sentence stating the property checked, so a failure reads as the
  broken claim: `attention_prefill_nc_fa_matches_cpu`,
  `a_short_per_layer_table_is_refused`.
- **Shaders:** a kernel is `<op>.comp`, a shared include `<topic>.glsl`. A
  kernel name is the op followed by its variant suffixes
  (`native_gemm_warp_bf16`, `attn_flash_warp_bm32`, `attn_nc_fa_hd128_g2`,
  `_bda`, `_pvfull`). Use `attn_` (not `attention_`) for attention kernels, and
  keep quant suffixes consistent within a family (preferring the canonical
  lowercase dtype spelling like `q4_k`, `q2_0`). GLSL has no namespaces, so
  every helper function carries its domain as a prefix (`rope_sincos`).
- **Experimental kernels:** the kernel name, and the tuning value that selects
  it, start with `exp_` (`exp_native_gemv_kq_warp_i8_q4k`,
  `gemv.kq_warp_act = "exp_int8"`), so a log, a profile or a config shows at a
  glance that an experimental kernel ran. A switch whose only effect is to turn
  an experimental kernel on is named `exp_` itself (`gemv.exp_foo = true`), so
  the tuning tests that refuse `exp_` values and parameters cover it too.
- **Settings:** a tuning parameter is `family.param` (`gemm.kq_fma`,
  `attn_nc_fa.gqa_heads`), with `@format` for a per-format value
  (`mmv_mw.decode_int8@q4_k`); a config key is a dotted path
  (`kernels.cpu.packed_tile`); an environment variable is `INFR_` plus upper
  snake case (`INFR_DEV`).
- **Environment variables, no exceptions:** every variable the project reads
  starts with `INFR_`, including a test knob, a probe, a bench script, a build
  script and a one-off experiment (`INFR_UMA_PROBE_MIB`, not `UMA_PROBE_MIB`). A
  temporary variable is still a name someone types and greps for. Only variables
  another tool owns keep their own names (`CARGO_*`, `OUT_DIR`, `RUSTC`, `HOME`,
  `XDG_*`, `HF_HOME`, `HF_TOKEN`, `RAYON_NUM_THREADS`, `CI`). A runtime knob is
  read through the config layer (`config/env.rs`, listed in `config::manifest`'s
  `KEYS`); a test or probe knob read straight from the environment is listed in
  `NOT_MIGRATED` with its reason and in the env-read guard's `FIXTURE_KEYS`
  (`config/tests.rs`). Never route around those guards with an unprefixed name
  or a name kept in a constant. Before committing, grep the change for
  `env::var`, `env_usize`, `env!` and `option_env!` and check every name it
  adds.
- **Docs:** a backlog entry's id is `B-UPPER-KEBAB` with its date in the
  heading; a plan is `docs/plan/NN-kebab-name.md`, numbered in build order and
  listed in `docs/plan/00-index.md`.
- **Branches and commits:** a session that hands work over pushes
  `<machine-or-vendor>/<slice>` (`rdna4-linux/…`, `intel/…`, `nvidia/…`);
  commits follow Conventional Commits, as below.

## File size

A file holds one responsibility. Size is the signal to look for a second one;
the seam, not the line count, decides where to split.
`docs/plan/43-large-file-splits.md` is the current plan for the files already
past these limits.

- **Count production and test lines apart.** An inline `#[cfg(test)] mod` often
  doubles a file, so judge the production code on its own.
- **Production code:** comfortable under about 500 lines; fine up to about 1,000
  if it is one responsibility; split it past about 1,500, or as soon as a second
  responsibility can be named. Past about 2,000 lines it almost always holds
  several modules.
- **Tests:** an inline test module that outgrows its file moves out, declared
  with `#[cfg(test)] #[path = "…"] mod tests;` so no test path changes: the
  moved module keeps its existing name (`mod tests`, or `mod logits_tests` and
  so on). A module with a directory keeps them in `<module>/<module>_tests.rs`
  (`adapter/adapter_tests.rs`); one without a directory in a sibling
  `<module>_tests.rs` (`seam/logits_tests.rs`); a crate root's go to
  `src/lib_tests.rs` or `src/main_tests.rs`. A crate-level test-only module
  (`kq_gemm_tests.rs`) is a plain `#[cfg(test)] mod`. A test file past about
  3,000 lines is split by feature area into a directory of modules, with its
  shared harness in a module of its own.
- **Functions:** a long function is split at its steps, whatever the size of its
  file. A match over `Op` with arms that share state gets a context struct
  first.
- **Shaders:** variants of one kernel share one body, built with defines
  (`-DINT8`), never as copied files: copies drift, and a fix lands in one and
  not the other. An experimental variant does too, with its own `exp_` names and
  its own `.glsl` include for what only it uses. A change aimed at one variant
  shows that every other build of that body compiles to the same SPIR-V, or
  passes that build's accuracy checks. A body is split only once a reader cannot
  follow one build through its `#ifdef`s, with the shared code moved into a
  `<topic>.glsl` include, not duplicated.
- **New code lands in the module it belongs to.** A change that would push a
  file past these limits, or add a new responsibility to it, puts the new code
  in a module of its own; a reviewer sends it back like any other nit.
- **Splitting existing code is a move.** Use the seams the code already has,
  keep the public surface (re-export from the old path), widen visibility only
  to `pub(super)` or `pub(crate)`, and change no behaviour in the same commit. A
  move can still change behaviour, so a review checks these by name:
  - **Profiler sites.** `infr_prof::instrument` names a site by
    `module_path!()`, so a moved function's name changes, and an `impl` block
    carrying `#[cfg_attr(feature = "profile", infr_prof::instrument)]` that is
    split across modules loses instrumentation unless each new block carries the
    attribute. Update the `docs/perf/` text that names a moved site.
  - **Source scanners.** Tests that read source files by path must still see
    what they saw before, and the commit shows it: `recorder_source_files`
    (`infr-vulkan/src/precision_tests.rs`, which reads `recorder.rs` and the
    top-level `recorder/*.rs` files, skips `_tests` stems, and fails on a method
    head its `method_head` parser does not read), the raw-end allowlist in
    `infr-vulkan/src/lib_tests/staging.rs`, `no_platform_libm` and
    `no_bare_print` (`infr-core/tests/`, the latter with its per-file report and
    harness lists), and the config env and key scans
    (`infr-core/src/config/tests.rs`).
  - **Test inventory.** A forgotten `mod x;` drops tests with a green gate.
    Compare `cargo nextest list --workspace --run-ignored all` before and after:
    the same tests by name, unless the move renames paths on purpose, in which
    case list the renames and update every exact-name filter (`ci.yml`'s
    `test(=…)`).
  - **The diff.**
    `git diff --color-moved=dimmed-zebra --color-moved-ws=allow-indentation-change`
    shows only moved lines, `mod`, `use` and visibility lines, new `impl`
    headers for a split block and copied profiler attributes. A moved test
    module loses one indent level: dedent the old block mechanically, run
    rustfmt on both sides, and the two must be identical.

## Before opening a pull request

Outside contributions come as pull requests against `main`. Each of these was
missed in a pull request we then had to correct by hand:

**Shape**

- One change per pull request, based on current `main`. A stacked pull request
  names the one it is stacked on.
- Tick every box in the pull request template's checklist. An item that does not
  apply is ticked too, with "N/A" and the reason after it, so the list reads
  complete and an unticked box always means work still owed.
- Describe behaviour as it is on `main`, not on a fork: check every claim about
  which kernel or path a device takes against this tree.
- A new dependency is agreed in an issue first and lands as an optional cargo
  feature. `Cargo.lock` changes only by what the manifest change requires.
- New model work goes through the seam, so it runs on CPU, Vulkan and Metal and
  has a CPU reference. A separate forward pass beside the backends is not taken.

**Commits**

- Conventional Commits: `type(scope): subject`, at most 72 characters, then a
  blank line and a body wrapped at 72 columns that says what changed and why.

**Changelog and docs, in the same pull request**

- A `CHANGELOG.md` entry under `[Unreleased]`, in the matching section, naming
  the key, flag or behaviour that changed.
- A changed public API is a `Breaking` entry: a new enum variant, a new public
  struct field, a changed signature.
- A new config key updates `docs/config.md` and `infr.example.toml`; a new
  server route or request field updates `docs/server.md`; a new tuning parameter
  updates `docs/kernel-tuning.md`.
- Markdown goes through `npx prettier@3.10.3 --write`.

**Tests**

- A performance change shows that its output did not change, or stays within the
  tolerance rows on every model and configuration it touches, and states which
  checks moved away from the CPU reference and by how much. See "What to work
  on".
- A fix comes with a test that fails without it, and the test exercises the line
  that changed. Say in the pull request that you saw it fail.
- GPU tests are `#[ignore]`d and CI has no GPU, so a green run says nothing
  about a shader or kernel change. Say which ignored tests you ran and on which
  device.
- GPU tests use tolerance testing, not hash goldens. A new test of what a GPU
  kernel or a GPU run of a model produces compares it with a reference within a
  stated bound: the tolerance harness
  (`crates/infr-llama/tests/gpu_tolerance.rs`, scored against the CPU reference)
  for a model, a host reference for a single op. Do not add a GPU test that pins
  a stored hash, digest or byte-exact golden value, and do not add or re-bless a
  golden file: GPUs and drivers legitimately differ in the last bits, so such a
  test fails on hardware that is right. Comparing two kernels bit for bit inside
  one test, on the same device and input, is fine, and is how "this change keeps
  the output identical" is shown.
- The tolerance gate keeps its CPU reference in an on-disk cache
  (`INFR_TOL_REFCACHE`: `on` by default, `off`, `verify`, `refresh`, `clear`;
  off when `CI` is set). Say which mode a reported run used; `verify` recomputes
  every reference and fails on a stored entry that differs. See
  `docs/testing/gpu-tolerance.md`, "The reference cache".
- Model math is compared with a reference: llama.cpp's embeddings or logits on
  the same input. Output that reads well is not evidence.
- A server feature has a test against a real small model, not only the stub
  generator.
- A test that claims a kernel or route ran asserts the dispatched pipeline or
  grid (the recorder can capture them), never "the outputs differ from the other
  route". Two routes can legitimately produce identical bits on some hardware;
  the `gqa_fold` test failed on a 32-CU card for that reason.

**Code**

- Fix every site with the same defect: grep for the pattern before opening the
  pull request.
- Reuse the shared path instead of copying it. A copied handler loses the error
  mapping and cancellation the original has.
- Comments say why. Measurements and history go in the pull request's
  description and the changelog, never in code or shader comments.
- `stdout` is strictly program output — generated text and machine-readable
  output such as `infr bench --json` and `infr tune show`. Logs, progress,
  banners and diagnostics go to `stderr`, never `stdout`.

**Performance claims**

- State the device, the driver, the exact command and the number of runs, with
  the two builds alternated. Say which kernels and device classes the change
  reaches, and which you could not measure.
- Run a measurement under `gatr perf`, which drains the registered jobs itself;
  on top of that, start only once the 1-minute load is below 1. Builds and model
  pulls leave load decaying for minutes, and shallow cells (d0) are the most
  sensitive. Drop a warm-up rep or run `-r 3`, and say which.
- **Record the raw tokens per second beside every ratio.** A ratio is relative
  to whichever oracle build, driver and tree ran that day, so once any of them
  moves the ratio can no longer be re-read, re-derived or compared across
  snapshots — only the absolute figures survive. Every recorded result carries
  both tools' `t/s` next to the ratio (a column each, in the same table), and
  names which tool each column is. `infr compare` prints both; do not drop the
  absolute columns when copying its output into `docs/perf/`, a plan or the
  backlog.
- **Record both ends of the context range.** A sweep covers short prompts AND
  long context: the `pp512`/`tg128` cells, and decode and prefill cells at
  **depth 16384 and 32768**, not only at 4096. The project competes on
  coding-agent workloads — long context with replies at depth — so a table that
  only shows shallow numbers cannot say whether a change helps or hurts where it
  matters, and a shallow win that costs deep throughput is not a win.
  `infr compare`'s single-model mode runs context loads and replies at the
  `--ctx` depths, 16k and 32k by default; use it (or `infr bench -d` for a
  single cell), and record each depth's raw `t/s` with its ratio like every
  other column.
- **Every perf slice reports `pp512@d16384` and `pp512@d32768`** before and
  after, on its device, at `-r 3`, with llama.cpp's `t/s` and the ratio, even
  when it targets something else (owner, 2026-12-14): that is an agent's turn
  deep in a session. A cell the machine has no room for is listed as not run.
- **Re-run the full hardware sweep periodically (every 3–5 stacked perf
  changes).** Individual slices verify their own A/B cells to isolate one lever
  at a time, but stacked changes interact across models, depths, and memory
  tiers. Once 3–5 perf changes have landed on a device, run a fresh full
  hardware sweep (`infr compare --standard`, which carries the 16k/32k deep
  cells) and update the device's summary table in `docs/perf/devices/`, deleting
  what it supersedes, and `docs/perf/results.md`.

## Reviewing outside pull requests

- Review every outside pull request with a fresh independent reviewer.
- Anything marked should-fix counts as a blocker.
- With no blockers: ACK, merge, fix any nits ourselves, and thank the
  contributor.
- Otherwise: post the blockers and nits together in one review so the
  contributor sees everything at once.
