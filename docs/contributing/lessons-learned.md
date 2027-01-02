# Lessons learned

Each of these cost one of our sessions a wrong result or lost hours. They hold
on any machine; what is true of one card or driver is in the doc that owns it. A
session that learns another sends it to the orchestrator, which adds it here.

## Is the result real?

- Fluent output does not show that the model math is right, and neither does the
  CPU and the GPU agreeing: a defect in the shared graph is in both. Compare
  logits with llama.cpp's on the same token ids, at several prompt lengths, and
  run a model known to be good through the same harness.
- A skipped test passes. Set `INFR_TEST_REQUIRE_MODELS` on GPU runs, where the
  models should be there: `1` fails a test whose required model is missing,
  `all` one whose optional model (looked up through `test_hub_gguf_optional`, or
  a quant-golden row not marked required) is missing too. Leave it unset for the
  full CPU gate, as CI does. Search the log for `skip` before counting a pass as
  coverage: a driver that cannot pin a subgroup width skips that width's tests,
  planted mistakes included. nextest hides a passing test's output, so a GPU run
  needs `--success-output immediate` or `--no-capture` for the skip lines to be
  seen.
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
- A figure belongs to the tree that was built, not to the one you meant to
  build. Print `git rev-parse HEAD HEAD^{tree}` and the number of changed files
  into the log's first lines, and copy the sha from there. Five gates were
  credited to a commit whose fixes the build did not have, because its subjects
  matched.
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
- A switch that the program under test does not read changes nothing, without a
  word. The tolerance harness takes the device and the GPU knobs from the
  environment and no other `INFR_*` setting, so an A/B by such a setting gave
  the same figures twice. It now names the settings it leaves out; still compare
  the kernel lists of the two arms first.
- Bit-identical output on one driver says nothing about another. Neither does a
  timing assertion that holds: one passed 6 of 6 runs on one card and 2 of 6 on
  the next.
- A GPU failure that does not follow the code can be persisted driver state: try
  a run without the pipeline cache ([`docs/config.md`](../config.md)), and keep
  a copy of the cache file before deleting it.

## Builds and scripts

- One target directory per worktree or exported tree. Trees that share one reuse
  each other's artifacts, and a build that succeeds may then test the wrong
  code. Rerun a result that came from a shared one.
- Copy a binary you will time out of `target/` under its own name; the next
  build replaces it.
- Don't `cargo clean` a tree while its nextest archive is still in use: a test
  that compiles shaders needs the includes in the build's `OUT_DIR`, and fails
  in a way that looks like a regression.
- Before a full gate, check the free disk space: a cold one needs tens of
  gigabytes.
- gatr limits jobs by number and CPU, not by disk. Several cold builds that link
  at once can keep an SSD fully busy and slow every job: check
  `/proc/pressure/io` (Linux) before starting another build.
- A shader that builds here can fail in CI, whose `glslc` is older. Keep a
  global `const` in GLSL to plain literals: one set from `uintBitsToFloat(...)`
  built locally and failed there
  ([known issue](../known-issues.md#an-older-glslc-rejects-uintbitstofloat-in-a-global-const)).
- A planted GPU mistake that removes barriers or lets a kernel read out of range
  can hang the card, and the machine with it: `INFR_BARRIER=0` and a reviewer's
  mutants reset an RX 7900 XTX until the PC had to be rebooted. Plant on the CPU
  side where that shows the same thing. Otherwise use a card that drives no
  screen, one plant at a time, and stop at the first device loss or ring
  timeout.
- Stopping a script can leave the build or the GPU run it started going, even
  after the `gatr` lock is free. Look for its child processes, and end them by
  PID, before starting the next job or switching the tree's commit.
- Bash reads a script while it runs: write a new one, never edit the one that is
  running. After a detached launch, check within seconds that its log grows.

## CI and handing work over

- A push to a work branch starts no CI; only `main`, tags and pull requests do.
  Start it with `gh workflow run ci.yml --ref <branch>`. No newer run cancels a
  dispatched one, so cancel your own outdated runs.
- A change about sockets, signals, processes, files or paths runs CI on its
  branch before it lands, for the systems the machine at hand is not. A server
  test that relied on a blocked socket was green on Linux and turned `main` red:
  Windows accepts a 32 MiB write whole.
- After a rebase with conflicts, search every commit for conflict marks
  (`git grep -lE '^(<<<<<<< |>>>>>>> )' <sha>`): no gate reads the changelog.
- All sessions share one GitHub API limit. Look at a run once, 20 to 30 minutes
  after it started, instead of polling it.
- A finished job's log can be read while the run goes on:
  `gh api --allow-escape-sequences repos/<owner>/<repo>/actions/jobs/<id>/logs`.
- Read a sha from `git rev-parse` after the push, then send it. Cite only pushed
  commits: a rebase changes the id and the citation goes dead.
- Record the tree id the gate ran on (`git rev-parse HEAD^{tree}`) and compare
  it before pushing, above all after a rebase or a squash.
- `gh run list --branch main` lists every workflow's runs. Add
  `--workflow ci.yml`, or another one's green run looks like CI's.
- A macOS job that was cancelled with no steps never got a runner. Read the
  check run's annotations before looking for a bug
  ([known issue](../known-issues.md#a-github-macos-job-never-gets-a-runner)).
- Prettier versions disagree on the same file: run `npx --yes prettier@3.10.3`
  ([known issue](../known-issues.md#prettier-versions-disagree-on-the-same-file)).
- Give a sub-agent the exact tool paths and known limits in its brief, or each
  fresh one finds them out again.
- A question goes up the chain: a sub-agent asks its session, a session asks the
  orchestrator, and the orchestrator asks the owner. Nobody waits with a
  blocking prompt; open work goes on, with the best proper solution available.
  These always wait for the owner: widening a bound or weakening a test,
  deleting work or branches, a force-push outside our own branches, a new
  dependency, and posting on GitHub.

## The tolerance gate

- Keep the CPU quiet while it runs. Its watchdog (`GATE_TIMEOUT`) can end a run
  on a loaded machine without a verdict.
- Read the log, not just the exit code: on a card that has not switched to the
  emulated gate, an `UNEXPECTED` shadow verdict is only logged.
- Change the files that are in the reference cache's fingerprint before a sweep,
  not after it, or every CPU reference is computed twice.

## Timings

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
- A per-op profile can count the end of one dispatch under the next. Compare the
  compiler's statistics or end-to-end runs before blaming a kernel: on an RX
  9060 XT under RADV a norm seemed to go from 1.2 to 3.0 us while its machine
  code had not got slower, and the GEMV before it seemed to gain as much. That
  the time had moved from one to the other is inferred.
- A setting that wins on one card or driver is worth trying on its neighbours at
  once. Compare the rows in `table.toml` by architecture and driver for gaps:
  `attn_flash.sg_rows` was missing on one of four, and cost it 20 to 50% on long
  prompts.
- A regression is diagnosed before it is reverted: keep the version that showed
  it until you know where the time went.
- When a perf lock frees, gatr starts waiting jobs side by side up to its
  limits. A GPU profile needs `--gpu`, or it overlaps another one; one whose
  figures matter runs under `gatr perf`.
- `gatr perf` runs back to back let one waiting job in per gap, so another
  agent's checks can starve. Hold the later runs on a flag file until those are
  done.
- A brief for an agent that works beside a timing says: nothing heavy outside
  `gatr`, and no searches outside the repo.
