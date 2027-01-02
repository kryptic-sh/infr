# Workflow, delivery, and pull requests

Detailed project workflow for branches, CI, gates, multi-machine orchestration,
doc/backlog ownership, pull requests, and performance verification. Always-on
invariants live in [`AGENTS.md`](../../AGENTS.md).

## Docs and backlog organization

[`docs/README.md`](../README.md) indexes every doc, maps the folders, and its
"How these docs are organized" section states the rules; read it before moving
or adding a doc.

- infr's own: the backlog (`docs/backlog/`) is open work only. Facts,
  measurements, decisions and declined ideas go in the doc that owns the topic,
  not in the backlog or a plan.
- **Keep `README.md` and docs up to date in the same change:** whenever a change
  alters user-visible capabilities, behavior, commands, supported models or
  formats, architecture support, or removes an old path/workaround, update
  `README.md`, `docs/plan/README.md`, the owning plan/topic doc (e.g.
  `docs/hardware-features.md`, `docs/kernel-tuning/`, `docs/config.md`), and any
  `docs/backlog/` item whose premise changed in that same commit — never defer
  doc sync to a later pass. Reviewers treat stale plan rows, backlog premises,
  or topic docs left behind by a change as a nit.
- **Project webpage (`kryptic.sh/projects/infr`):** lives in
  `https://github.com/kryptic-sh/kryptic-sh.github.io` at `content/infr.html`.
  Update it after major feature/model additions or end-of-wave benchmark
  refreshes.
- A page under `docs/perf/devices/` is edited only by the machine it describes.
- **Never cite a file that is not in the repo** reaches further here: see
  [`AGENTS.md`](../../AGENTS.md#how-the-docs-are-organized). It covers docs,
  code comments, tuning rows and commit messages, and any directory on one
  machine. Put the figures, the command, the commit, the device and driver in
  the doc. A script others need to repeat the result is committed. A path infr
  or another tool uses is allowed where the text explains that behaviour (the
  Hugging Face cache, the reference cache, `target/release/infr` in a command),
  and a public upstream source is named by its repository.
  `crates/infr-core/tests/no_local_file_citations.rs` fails on such a citation;
  each exemption there states its reason.

### Backlog

infr's own, beside the organisation's "Backlog and plans" rules:

- The docs that own what a backlog entry must not hold:
  [`docs/kernel-tuning.md`](../kernel-tuning.md) and `docs/kernel-tuning/` (what
  was measured per tuning parameter),
  [`docs/testing/gpu-tolerance.md`](../testing/gpu-tolerance.md) and
  `docs/testing/gpu-tolerance/` (accuracy bounds and their evidence), a card's
  page under `docs/perf/devices/`, `docs/perf/` for method and results,
  `docs/models/` per model family, `docs/internals/` for shared machinery.
  [`docs/README.md`](../README.md) indexes them all.
- A declined idea goes to the owning doc's record of what was tried.
- Prune without being asked.

### Device pages are perf data only

Read [`docs/perf/README.md`](../perf/README.md) before editing anything under
`docs/perf/`: it holds the full layout and recording rules (device header table,
the two disjoint `Lagging` / `Winning` ratio summary tables with no unrun rows,
the `### Runs` provenance list, no history or dated A/B prose, and freshness
repointing).

## Branch and delivery

- Finished work lands on `main`, and only the orchestrating session pushes
  there. Every other session pushes its slice to its own branch
  (`<machine>/<slice>`, see [Naming](engineering-rules.md#naming)), sends the
  orchestrator the branch and sha, and goes on with its next slice; it opens no
  pull request and does not push to a branch it has handed over. The
  orchestrator reads it, rebases it and lands it. A session working alone is its
  own orchestrator.
- Push a slice to its branch as soon as its review is clean, before its gate,
  and unfinished work whenever you pause: a machine can go off at any time, and
  its disk goes with it. An unfixed security gap is the exception (Backlog and
  plans).
- Pull the latest changes before continuing each slice of work, preserving local
  changes when integrating upstream work.
- **Only the orchestrator edits `CHANGELOG.md`, on `main`, as a change lands**
  (owner, 2026-12-28). Entries written on branches conflicted at every rebase,
  and some slid into a released section without a conflict. This replaces the
  organisation's rule of an entry in the same change.
  - A branch or pull request never touches the file. Its author writes the
    finished entry, with its section (`Added`, `Fixed`, `Breaking`, …), in the
    pull request's description or in the message that hands the branch over, or
    says there that it needs none. An entry on `main` that the change makes
    wrong is named with its new text.
  - The orchestrator puts the entries under `[Unreleased]` in a commit of its
    own (`docs(changelog): …`), the last one of the same push, so that `main` is
    never without them. No text, no landing: it asks for it.
  - Before the push, the released sections are compared with the last tag's file
    and must be unchanged.
- Keep the docs up to date: on `main` directly or through a pull request, check
  `README.md`, `docs/config.md`, `infr.example.toml`, `docs/kernel-tuning.md`,
  `docs/hardware-features.md`, `docs/server.md`, `docs/perf/`,
  `docs/testing/gpu-tolerance.md` (and `docs/testing/gpu-tolerance/`), the plans
  under `docs/plan/`, and code doc comments. A doc that no longer matches the
  code is a defect, the same as a failing test; grep the docs for the names a
  change touches before committing. The list in "Changelog text and docs, in the
  same pull request" below applies to direct commits too.
- The CPU part of the full gate ("How work is run" below says when it is due) is
  what CI's `linux` job runs: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets --locked -- -D warnings` (plus the
  same with `--features infr-llama/mutations`, and
  `cargo clippy -p infr-cli --all-targets --locked --features profile -- -D warnings`),
  `cargo build --workspace --locked`, `cargo nextest run --workspace --locked`,
  `cargo test --doc --workspace --locked`,
  `RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links" cargo doc --workspace --no-deps --locked --keep-going`,
  `cargo nextest run -p infr-llama --locked --features mutations --test gpu_tolerance -E 'test(planted_bugs_fail_the_gate_on_the_cpu) | test(=planted::an_exact_miss_fails_once_the_gate_catches_it) | test(/^planted::shadow::tests::/)'`,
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
- Apple (`aarch64-apple-darwin`) and Windows (`x86_64-pc-windows-msvc`,
  `x86_64-pc-windows-gnu`) `cfg` arms can be clippy-checked across the whole
  workspace from Linux via
  `cargo clippy --workspace --all-targets --locked --target <triple> -- -D warnings`
  (matching `.github/workflows/ci.yml`'s `metal-check` job; pure-Rust
  `rustls-graviola` replaced `ring`, so all workspace crates cross-lint without
  a macOS SDK or Windows C++ toolchain). This catches `cfg`-gated drift before
  pushing; linking and tests stay covered by the native CI jobs.
- Watch CI for the pushed commit, inspect its jobs, and resolve failures before
  another slice lands. Poll CI with `gh run view`, not `gh run watch` (which
  blocks and burns API quota on repeated polling). A successful push alone is
  not verification. A push cancels the run before it, so the next slice of a
  batch need not wait for it, but the batch's last commit needs a finished run.
- macOS CI blocks a release, not a slice. On a push to `main`, a macOS job that
  fails or never gets a runner does not hold the slice back unless the change is
  macOS- or Metal-specific; do not wait for it or rerun it. On a `v*` tag every
  macOS job must pass before anything is published. Likewise a `CI verdict` that
  is red or pending only because of the `macos` job (a failure or no runner)
  does not hold a slice that is not macOS- or Metal-specific; it still blocks a
  release.

## How work is run

- infr's own, on the coder and reviewer: the main agent orchestrates, each slice
  goes through a coder agent and then a separate reviewer agent that reads the
  diff without being told what to conclude, and the orchestrator re-checks both
  reports against the tree before committing.
- Slices land in batches of at most about 10. Each passes the light gate before
  it lands, and the full gate runs once, on the batch's last commit.
  - Light gate: `cargo fmt --all -- --check`, workspace clippy, the tests of the
    crates the slice touches, of those that depend on them
    (`cargo nextest run --workspace --locked -E 'rdeps(<crate>)'`) and of
    `infr-core`, whose tests scan the whole tree's sources, the doc-link check
    and `cargo machete`. A change to `cfg`-gated code adds that platform's
    clippy (see "Branch and delivery").
  - A change that can alter results (a kernel, a fusion, planning, math, memory
    layout) also passes the ignored GPU tests that name the changed kernel or
    route, on one card, before it lands. No two of these on the same path
    without a full gate between.
  - Full gate: CI on that commit, plus what CI cannot run: the ignored kernel
    tests on every card and the tolerance gate.
  - [`docs/backlog/work-queue.md`](../backlog/work-queue.md) names an open batch
    and the last commit with a green full gate. No release from `main` while one
    is open.
- [`docs/perf/kernel-optimization-loop.md`](../perf/kernel-optimization-loop.md):
  before starting a kernel, shader, or host/runtime performance optimization
  wave (audit → batch plan → light-gated slices → end-of-plan full gate, GPU
  parity, ABBA benchmarks, and per-device doc refresh → repeat).
- Keep incremental builds on, and reuse one checkout per stream of work, reset
  to `origin/main` between slices, rather than a fresh worktree per slice: a
  cold build costs minutes and tens of gigabytes. A target that a full disk or a
  crash corrupted gets one `cargo clean`.
- While sub-agents are working, the orchestrator plans what comes next rather
  than waiting: plans under `docs/plan/`, findings in `docs/backlog/`.
- Refactor first (owner, 2026-12-23). infr's own, beyond the planned refactors:
  a file past the limits in "File size" that the work would change is also
  refactored first, and that refactor lands before the change is written. Work
  already under way there is parked and rebased onto the refactor. Long test
  runs whose evidence the refactor would make stale (the tolerance gate's cached
  references, deep runs) start after it.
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
- Models and disk. Test models from the sources listed in
  [`commands-and-tests.md`](commands-and-tests.md#shell-and-local-tests) may be
  downloaded without asking while the disk has room: check the free space and
  the file size, run big downloads under `gatr job`, and `sha256sum` the blob
  against its name. Keep the disk in check: delete scratch build directories,
  finished worktrees, and models that a grep of the docs, tests and tolerance
  rows shows nothing names (no gate, device-page benchmark or work in flight),
  each by explicit name, and report what was freed. Where no listed source has a
  GGUF, convert the publisher's own files; once the tests pass on the converted
  file, delete the originals and any unquantized GGUF made on the way, unless a
  test loads them directly.
- Building two commits for an A/B: export each with
  `git archive <sha> | tar -x -C <dir>` outside the checkout, so the working
  tree is untouched. If both share one `CARGO_TARGET_DIR`, run
  `find <dir>/crates -type f -exec touch {} +` before building each:
  `git archive` stamps files with the commit time, older than the other tree's
  build output, so cargo silently reuses the other commit's artifacts (a build
  of one commit failed to compile against the other's `infr-vulkan` this way).
  Check that the two binaries differ (`cmp`)
  ([known issue](../known-issues.md#cargo-reuses-a-stale-build-of-sources-with-older-file-times)).

## Agent orchestration and workload

The owner's rules (2026-12-27). The orchestrating session:

1. **Shares work fairly** among all infr sessions that are working, its own
   machine included.
2. **Weighs it by compute:** what each machine's cores, memory, disk and GPU
   carry.
3. **Matches it to the task:** a Windows fix to the Windows machine, an Intel
   fix to the Intel one, a unified-memory fix to one with an integrated GPU, and
   so on.
4. **Keeps every queue filled** past the current slice, so that a session that
   finishes goes straight on, and checks this at each landing and each report.

Every session, the orchestrator's too:

5. **Finds its own sweet spot:** enough agents to saturate the machine's
   compute, not so many that everything slows down. It adds one while cores,
   memory, disk and GPU have room, and runs one fewer when builds queue in
   `gatr`, memory runs short or the disk is the bottleneck (on Linux,
   `some avg60` in `/proc/pressure/io` and `/proc/pressure/memory`). Reading,
   reviewing and writing cost little: when builds are the limit, that work goes
   on.

The hosts, their cards and the live queues are in
[`docs/backlog/work-queue.md`](../backlog/work-queue.md).

## Where a memory goes

The owner's rules (2026-12-22), by what the fact depends on:

- **This project, any machine:** in `AGENTS.md` as a short rule, or in the
  owning `docs/` file; a lesson goes in
  [`lessons-learned.md`](lessons-learned.md). A session sends it to the
  orchestrator, which adds it.
- **This project and one machine:** that machine's own memory for this project.
  A fact about a card or driver that shapes how kernels are written, tested or
  tuned is not private to a machine: it goes in the docs.
- **One machine, any project:** that machine's global memory, where the harness
  has one, never a shared rules file deployed from the dotfiles. Name the
  machine in it, since such a folder can be copied to another one.

A fact that mixes these is split. Open work goes to `docs/backlog/`. A memory
never holds a secret, finished work, or what the repo or `git log` already says.

## Before opening a pull request

Outside contributions come as pull requests against `main`. Each of these was
missed in a pull request we then had to correct by hand:

**Shape**

- Base it on current `main`. A stacked pull request names the one it is stacked
  on. Size, structure and what to report are under "Pull requests" in the
  organisation rules.
- Tick every box in the pull request template's checklist. An item that does not
  apply is ticked too, with "N/A" and the reason after it, so the list reads
  complete and an unticked box always means work still owed.
- Describe behaviour as it is on `main`, not on a fork: check every claim about
  which kernel or path a device takes against this tree.
- A new dependency is agreed in an issue first and lands as an optional cargo
  feature. `Cargo.lock` changes only by what the manifest change requires.
- New model work goes through the seam, so it runs on CPU, Vulkan and Metal and
  has a CPU reference. A separate forward pass beside the backends is not taken.

**Changelog text and docs, in the same pull request**

- Don't edit `CHANGELOG.md`: put the entry in the description, under "Changelog
  entry", and we add it when the change lands ("Branch and delivery").
- infr counts a new enum variant, a new public struct field and a changed
  signature as a changed public API, so each is a `Breaking` entry.
- A new config key updates `docs/config.md` and `infr.example.toml`; a new
  server route or request field updates `docs/server.md`; a new tuning parameter
  updates `docs/kernel-tuning.md` / `docs/kernel-tuning/`.
- Markdown goes through `npx prettier@3.10.3 --write`.

**Tests**

- A performance change shows that its output did not change, or passes the three
  accuracy gates on every model family and configuration it touches, and states
  what moved and by how much. See
  [`engineering-rules.md`](engineering-rules.md#what-to-work-on).
- A fix's test exercises the line that changed. Say in the pull request that you
  saw it fail.
- GPU tests are `#[ignore]`d and CI has no GPU, so a green run says nothing
  about a shader or kernel change. Say which ignored tests you ran, on which
  device and at which commit.
- GPU tests use tolerance testing, not hash goldens. A new test of what a GPU
  kernel or a GPU run of a model produces compares it with a reference within a
  stated bound: the tolerance harness
  (`crates/infr-llama/tests/gpu_tolerance.rs`, scored against the CPU reference)
  for a model, a host reference for one op. Do not add a GPU test that pins a
  stored hash, digest or byte-exact golden value, and do not add or re-bless a
  golden file: GPUs and drivers legitimately differ in the last bits, so such a
  test fails on hardware that is right. Comparing two kernels bit for bit, on
  the same device and input, is fine as evidence that a change keeps the output
  identical; it does not stay as the test of a kernel's accuracy (next bullet).
- **A new tolerance test uses computed limits from the start (owner,
  2027-01-02),** so that nothing is added that has to be migrated later. A new
  model or configuration is a `Case` with `emulated_only: true`, held to the
  bounds of its emulated CPU reference; a new kernel test computes its bound
  from the emulated or f64 reference. No new row goes into `TABLE` or
  `DEEP_TABLE`, and no limit is set by hand. Where the emulation cannot score a
  path yet, extend it in the same change or before it; a cause that is known but
  not fixed is a known defect, not a wider limit. An old row goes when a slice
  moves its case ([engineering rules](engineering-rules.md#what-to-work-on)) or
  its card is switched ([computed-limits](../plan/computed-limits.md)).
- **Old bit-for-bit tests are retired as soon as a tolerance test covers them
  (owner, 2026-12-27); don't ask per test.** This holds for kernel against
  kernel, kernel against the CPU's bits, and model text or token ids. Covered
  means the same builds, shapes and formats, scored against the emulated or f64
  reference with a computed bound, and seen to fail on a planted mistake. Until
  then the old test stays as strict as it is; missing coverage is written, not
  waited for. The change that adds the coverage removes the old test and names
  the covering one. Exactness stays where it does not depend on a driver's
  rounding: copied bytes, integer codes, index maths, padding workgroups that
  write nothing, one pipeline run twice; and in the tests that fit the emulated
  reference to a card's own order (`int8_mmv_reproduces_its_order_bit_for_bit`),
  since the computed bounds rest on it.
- The tolerance gate keeps its CPU reference in an on-disk cache
  (`INFR_TOL_REFCACHE`: `on` by default, `off`, `verify`, `refresh`, `clear`;
  off when `CI` is set). Say which mode a reported run used; `verify` recomputes
  every reference and fails on a stored entry that differs. See
  [`docs/testing/gpu-tolerance/reference-cache.md`](../testing/gpu-tolerance/reference-cache.md),
  "The reference cache".
- Model math is compared with a reference: llama.cpp's embeddings or logits on
  the same input. Output that reads well is not evidence.
- A server feature has a test against a real small model, not only the stub
  generator.
- A test that claims a kernel or route ran asserts the dispatched pipeline or
  grid (the recorder can capture them), never "the outputs differ from the other
  route". Two routes can legitimately produce identical bits on some hardware;
  the `gqa_fold` test failed on a 32-CU card for that reason.

**Code**

- Reuse the shared path instead of copying it. A copied handler loses the error
  mapping and cancellation the original has.
- infr's own: measurements and history also go in the pull request's
  description, never in code or shader comments.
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
- **Record the speed after each slice, on the device page** (owner, 2026-12-27).
  A slice that can change speed (a kernel, fusion, tuning value, the recorder,
  placement, the runtime around them) is measured once it has landed, on the
  cards of the machine that did it: the models and shapes it touches, plus the
  two deep cells above. The new infr `t/s` replaces the old one in that card's
  page under `docs/perf/devices/`, for each model, quant and shape measured,
  slower ones too, in a docs commit right after the slice.
  - **Only infr is measured again.** The compared engine's `t/s` stays as
    recorded, and the ratio becomes the new infr figure over it. The cell moves
    between Lagging and Winning when it crosses 1.0. How the `Run` column names
    both runs: [`docs/perf/README.md`](../perf/README.md), "After a slice".
  - A cell that got more than about 3% slower, and more than its reps spread, is
    diagnosed, not just recorded. A paused depth cell is compared within one
    session, or by its ratio
    ([`docs/perf/benchmarking.md`](../perf/benchmarking.md), "What a pause does
    to the RX 9060 XT's clock").
  - Another machine that measures the slice records its own cards. A slice that
    cannot change speed (docs, tests) records nothing.
- **A sweep is one model file with every standard shape** (owner, 2026-12-28):
  `infr compare --standard <model>`, both tools in one session, under a
  `gatr perf` of its own. Its cells go on the card's page as soon as it is
  through, before the next model starts, so that a disturbance costs one model
  and other jobs get in between. A page may hold models measured at different
  commits; each model's run names its own
  ([`docs/perf/README.md`](../perf/README.md), "One model at a time").
- **Sweep what changed, not everything (after every 3–5 stacked perf changes).**
  Individual slices verify their own A/B cells to isolate one lever at a time,
  but stacked changes interact across models, depths, and memory tiers. Once 3–5
  perf changes have landed on a device, sweep the models they touch, one by one,
  and update the device's summary tables in `docs/perf/devices/`, deleting what
  each sweep supersedes, and the card's line in `docs/perf/results.md`. A model
  no change touches is not swept again (owner, 2026-12-28); a new model gets its
  first sweep when it lands. A sweep measures the compared engine again too,
  which renews the figures the slices in between are held against.
- **Diff every sweep cell-by-cell against the prior recorded run.** Do not judge
  a sweep by `infr/oracle >= 1.0` alone: compare early cells (`pp2`–`pp16`,
  `tg128`, `pp512`) against the previous run's `infr t/s` on
  `docs/perf/devices/<card>.md`, and stop to bisect immediately if any shape
  regresses by more than ~3% before sweeping the next model. A uniform drop
  confined to short non-replayed shapes (`pp2`–`pp16`) while `tg128` and
  `pp512+` stay flat signals constant per-forward host overhead in
  `execute_static` (such as `O(N^2)` `op.io()` allocations in `plan_fusions`).
- **Check fused producers with `INFR_PROF_OPS=1` after widening any fusion.**
  Whenever a change adds or widens a fusion (e.g. prefill `Linear+Add` or
  `Add+RmsNorm`), check `linear_q8_consumer_for` and verify with
  `INFR_PROF_OPS=1` that fused `-DQ8` activation producers (`silu_mul_fused_q8`,
  `rmsnorm_q8`, etc.) still fire and `quant_q8` dispatch counts did not
  increase.

## Reviewing outside pull requests

infr's own, beside the organisation's "Pull requests" rules (owner, 2026-12-26
and 2026-12-27):

- Only the orchestrating session reviews, answers and merges pull requests. The
  other sessions send it what they notice.
- It checks for new pull requests, new pushes and replies every 30 minutes,
  reviews and comments. A failing CI job is a blocker. A new dependency, a large
  feature or one against a plan, and any security problem go to the owner first.
- The review gives a verdict on size and on fit: a clear miss is a blocker, a
  small one a nit.
- We fix the nits ourselves unless the contributor offers to. Blockers and nits
  go into one comment, so that the contributor sees everything at once.
- A squash names the reviewed head (`gh pr merge --squash --match-head-commit`).
- We have no Mac. Where GitHub gives a pull request no macOS runner,
  `digitaloten`'s test run on their own Mac counts as its macOS check (owner,
  2026-12-27): of the pull request's head, or that head merged with `main`, with
  the commands, the totals and the commit posted there. A release still needs
  the macOS job itself.
