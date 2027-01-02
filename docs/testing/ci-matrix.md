# CI platform matrix

What CI runs on each platform, why the single-platform jobs stay
single-platform, and the traps to know before editing `.github/workflows/`.

## The matrix

Known issue:
[Ubuntu 24.04's `glslc` cannot compile the shaders](../known-issues.md#ubuntu-2404s-glslc-cannot-compile-the-shaders),
[A package-feed outage fails the `glslc` install, and the run](../known-issues.md#a-package-feed-outage-fails-the-glslc-install-and-the-run),
[A GitHub macOS job never gets a runner](../known-issues.md#a-github-macos-job-never-gets-a-runner).

Each OS has one job per ABI, built on `kryptic-sh/actions/rust-checks`: `linux`
(`ubuntu-26.04`), `windows` (`windows-2025`, MSVC), `windows-gnu`
(`windows-2025`, `x86_64-pc-windows-gnu` / MinGW) and `macos` (`macos-15`). The
action sets up the toolchain, the cache and nextest, then runs each generic
check as a step of its own, each even when an earlier one failed, and fails at
its end naming every failed check; the job's own steps follow it, gated on its
`setup-ok` output (`!cancelled() && steps.checks.outputs.setup-ok == 'true'`),
so a broken setup is reported once. One job per OS/ABI, rather than a job per
check, keeps the number of concurrent jobs and the runner starts, checkouts and
toolchain installs down, and one platform's failure never hides another's.

| Job           | `rust-checks` runs                                                                                        | Steps after it                                                                                                    |
| ------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `linux`       | fmt, doc (intra-doc links), audit, machete, clippy and two clippy feature sets, build, nextest, doc tests | the planted-bug CPU demonstration                                                                                 |
| `windows`     | clippy, build, nextest, doc tests                                                                         | the two CPU goldens and three `/v1/completions` real-model tests                                                  |
| `windows-gnu` | clippy, build, nextest, doc tests (`stable-x86_64-pc-windows-gnu`, `msvcrt.dll`)                          | none (CPU goldens stay on `windows`)                                                                              |
| `macos`       | clippy, build, nextest, doc tests                                                                         | Metal parity suite, Metal doc tests, two CPU goldens and three completions tests, kbench, dist dry run, CPU bench |

The two clippy feature sets (`infr-llama/mutations`, and `profile` on
`infr-cli`) are Linux only: the code is the same on every platform. The `macos`
job runs clippy, the workspace tests and the Metal suite on a single runner, so
macOS pays one runner start, checkout, toolchain and cache restore instead of
several. It also runs `kernels::bench` (`kbench:`, scalar against NEON),
packages the Apple release target (see below) and, on pushes to `main` and
manual runs, runs the informational CPU bench (`mbench:`, `infr bench`, scalar
against NEON) on the aarch64 packaging step's binary. The job's single
rust-cache entry is saved from `main` only, and the packaging builds go to a
target directory outside `target/`, so the entry holds no packaging artifacts
(it does hold `target/release` from the kernel-timings step's release test
build).

Linux and Windows runners need `glslc`: `infr-vulkan/build/glslc.rs` shells out
to it once per compute shader and has no prebuilt-SPIR-V fallback, so it is a
hard build requirement on those platforms rather than a Vulkan-runtime concern.
macOS builds CPU and Metal only (`infr-vulkan` is compiled out for
`target_os = "macos"`), so it needs no `glslc`. Ubuntu 24.04's shaderc 2023.8 is
known not to compile the shaders (#93). The versions CI installs are not pinned;
a run on 2026-11-16 got shaderc 2026.1 from `ubuntu-26.04`'s apt and 2026.4 from
the Windows Vulkan SDK, both of which build every shader. The build script
compiles a few of the shaders most likely to trip an old `glslc` before the
rest, and any failed compile stops the build with one message naming the shader,
the `glslc` and its version. The per-platform recipe (apt on Linux, and the
Vulkan SDK on Windows, whose installer leaves its `Bin` directory off `PATH`)
lives in `.github/actions/install-glslc`, which ends by running
`glslc --version` — an install step that silently no-ops would otherwise surface
minutes later as a build script error on whichever job reached `infr-vulkan`
first.

The action retries each install, and caches the result under a key that carries
the runner image version: a warm run installs with no package feed at all, and a
cold run with the feed down falls back to the newest older entry. A package-feed
outage otherwise fails the Linux and Windows jobs of a run, and through the
build jobs skips a release.

## Single-platform jobs, and why

- **`cpu-goldens`** asserts exact-token FNV hashes against real models in
  release (`gemma-3-1b-it`, `Qwen3-0.6B`, and `Qwen3.5-0.8B`, ~1.7 GB total),
  together with six real-model `infr-cli` serve/template tests and
  `infr-llama --lib` under `INFR_TEST_REQUIRE_MODELS=1`. Before
  [`infr_core::math`](../internals/math.md) established cross-platform CPU
  bit-identity, commit `273f8d4` noted `cpu_golden_qwen35` was not portable
  across x86 microarchitectures; today all three goldens run on Linux while
  `windows` and `macos` run the two smaller representative goldens (`Qwen3-0.6B`
  and `Qwen3.5-0.8B`, ~0.9 GB) plus three `/v1/completions` tests using their
  debug build (`infr-cpu` compiles at `opt-level = 3` in dev). Keeping the full
  three-model release suite as one Linux job avoids duplicating the larger cache
  and cold release build on Windows and macOS;
  [synthetic-models.md](synthetic-models.md) covers fast, model-free logit
  tolerance checks in the main workspace suite.
- **`macos`** runs, among its steps, the Metal parity suite, which needs a real
  Metal device and `--include-ignored`. `tests/pcache.rs`'s `--nocapture` output
  is the only place the cold-vs-warm pipeline-cache measurement is recorded for
  each completed run, so it is load-bearing rather than debug noise, and
  `tests/device_facts.rs` prints what the runner's Metal device allows (its
  families, memory and every pipeline's thread cap). The bandwidth probes
  (`gemv_bw`, `deltanet_bw`, `moe_bw`, `dispatch_overhead`) are evidence, not
  checks, and are not in this job's test list.
- **`metal.yml`** is a dispatch-only workflow for Metal work, not part of a pull
  request's checks. It runs the `macos` job's Metal steps for `infr-metal`
  alone, with a test-name `filter`, the list of test targets (`tests`), the
  bandwidth probes (`probes`), extra environment (`env`) and an optional clippy
  run, and writes the device facts, the pipeline caps and every `not exercised`
  line to the step summary. Its default `tests` list is not the `macos` job's:
  it drops `pcache`, `pcache_blob` and the doc tests. It fails when its filtered
  run passed no test (a filter matching nothing; the probes' passes are counted
  apart and do not rescue it), and a filtered run also fails on any
  `not exercised` line. Its job id is `macos` so it restores the rust-cache
  entry `main` saves, and it saves none of its own. GitHub offers a dispatch
  only for a workflow on the default branch:
  `gh workflow run metal.yml --ref <branch> -f filter=<name>`. See
  [metal-parity-through-ci](../plan/metal-parity-through-ci.md).
- **`windows-smoke`** pulls a model and runs one CPU generation on the Windows
  runner. The `windows` job already compiles and unit-tests there, so this
  exists for the part unit tests cannot reach: the cache location, a real ranged
  download, the blob link, and a GGUF open, on an actual Windows filesystem. It
  is the only place `link_blob`'s hard-link fallback runs — a GitHub runner's
  account has no `SeCreateSymbolicLinkPrivilege`, so `symlink_file` is refused
  there — and only on a cache miss, because it restores `~/.cache/huggingface`
  (read-only, via `actions/cache/restore`) from the `windows` job's `main`-saved
  golden-models entry (`hf-goldens-os-qwen3-06b_qwen35-08b-q4km-v2-Windows`) so
  Windows keeps one `Qwen3-0.6B` cache copy instead of two, and on a hit
  `link_blob` never runs. On the Windows dev box with Developer Mode the
  `symlink_file` arm runs (the snapshot entry `infr pull` made on 2026-09-23 was
  a symlink); `infr-hub` warns once per process when the link is not a symlink.
  Windows-only, though the other legs cover less of this path than that
  suggests: `cpu-goldens` fetches its models with `hf download` and then opens
  them from the cache, so on Linux only the cache layout and the GGUF open are
  exercised, not infr's own downloader; and the `macos` job downloads only the
  two CPU-golden models, never the model a Metal test loads.
- **`metal-check`** cross-lints the entire workspace from the Linux runner
  across `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, and
  `x86_64-pc-windows-gnu`. Replacing `ring` (and its C/assembly `cc` build) with
  pure-Rust `rustls-graviola` means every workspace crate — including
  `infr-hub`, `infr-llama`, and `infr-cli` — cross-lints on Linux without a
  macOS SDK or Windows C++ toolchain (`install-glslc` provides `glslc` for
  `infr-vulkan` on the two Windows targets). Keeping this job is about latency,
  not coverage: a `cfg`-gated or arch-conditional problem fails here on Linux
  before spending macOS or Windows runner minutes.
- **`linux-arm-check`** runs `cargo-zigbuild check` over the whole workspace,
  all targets, for `aarch64-unknown-linux-gnu`, on pull requests and pushes to
  `main` (not tags). `dist` is the only other job that compiles that target, and
  it skips pull requests. The `Vec<*const i8>` fixed by 74d8b6a5 type-checks
  where `c_char` is `i8` (x86_64, aarch64 macOS) and not where it is `u8`
  (aarch64 Linux); the packaging job on `main` found it, and a user reported it
  independently in issue #93. On a push `dist` does compile the target, but only
  `cargo zigbuild --release -p infr-cli --bin infr`: this job adds the tests,
  benches and examples, `debug_assertions` code, and `infr-testkit`, the one
  workspace crate outside `infr-cli`'s dependency graph. Running on `main` also
  gives pull requests a cache to start from. It uses `dist`'s toolchain, zig
  against glibc 2.28, because the build script of `ring` compiles C/assembly for
  the target even under `check`. It is not in the release `needs`, since it is
  skipped on tags. Only `main` saves its Rust cache (`save-if`), and its Zig
  cache is off: `check` links nothing, and `setup-zig` otherwise saves a ~15 MB
  entry per run (`dist` also sets `use-cache: false` on `setup-zig` for the same
  reason). It runs `check`, not `clippy`. Nothing is lost while no `cfg` in
  `crates/` combines aarch64 with Linux or with not-macOS: the same code is
  linted on x86_64 Linux and aarch64 macOS. A change that adds such a `cfg`
  switches this job to `cargo-zigbuild clippy`, or the new arm is linted
  nowhere.

## Pull-request job selection

`changes` runs `scripts/ci-scope.sh` first on every non-closed run (`push`,
`pull_request`, `workflow_dispatch`), logs the selected and skipped jobs with
reasons to the job summary, and emits per-job booleans plus `allow-skipped` for
`ci-verdict`:

- **Non-PR runs** (`push` to `main` and `v*` tags, `workflow_dispatch`) select
  every applicable job so release and dry-run packaging coverage is unaffected
  (`docs-check` skips because `linux` already runs all doc-reading tests;
  `linux-arm-check` skips on tags where `dist` builds
  `aarch64-unknown-linux-gnu`).
- **Global, build, or CI changes** (`.github/`, `Cargo.lock`, any `Cargo.toml`,
  `rust-toolchain.toml`, `deny.toml`, `.cargo/`, `.config/`, `scripts/`, or any
  unrecognized file) select all PR check jobs (`dist` stays skipped on PRs).
- **Docs-only changes** (`docs/`, `README.md`, `AGENTS.md`, `CHANGELOG.md`, and
  `*.md` outside `crates/`) run only `docs-check`
  (`cargo metadata --no-deps --locked` and `no_local_file_citations`, plus
  `tolerance::known_defects::tests` when `docs/backlog/` changes), skipping the
  OS build, test, and golden jobs.
- **`crates/infr-vulkan/`-only changes** run `linux`, `windows`, `windows-gnu`,
  `build`, and `linux-arm-check`, skipping `macos` and `metal-check`
  (`infr-vulkan` is compiled out on macOS) as well as CPU real-model jobs
  (`cpu-goldens`, `windows-smoke`).
- **`crates/infr-metal/`-only changes** run `linux`, `windows`, `windows-gnu`,
  `build`, `metal-check`, `linux-arm-check`, and `macos`, skipping `cpu-goldens`
  and `windows-smoke`.
- **Shared crates** (`infr-core`, `infr-gguf`, `infr-cpu`, `infr-chat`,
  `infr-hub`, `infr-plat`, `infr-llama`, `infr-server`, `infr-cli`, `infr-prof`,
  `infr-prof-rt`, `infr-testkit`) select all PR check jobs.

## Release targets on pull requests

Packaging runs on every push that is not a pull request, and on manual runs, on
purpose: off a tag it is a dry run that proves every target still packages
before a tag is cut, and only the publish jobs are gated on tags (the archives
are uploaded on `v*` tags). The Linux and Windows targets are `dist`'s matrix;
the Apple target is a step of the `macos` job, which builds and packs it through
the same `.github/actions/dist-package` action and uploads the archive on tags.
On a pull request each target is compiled by something else, or by nothing.
`x86_64-apple-darwin` is not a release target: the last release with an Intel
macOS archive is v0.9.1.

| Target                      | Compiled on a pull request by                                                 |
| --------------------------- | ----------------------------------------------------------------------------- |
| `x86_64-unknown-linux-gnu`  | `linux`, `build` (release)                                                    |
| `aarch64-unknown-linux-gnu` | `linux-arm-check` (check only, no link)                                       |
| `x86_64-pc-windows-msvc`    | `windows`, `windows-smoke` (release); `metal-check` cross-lints the workspace |
| `aarch64-apple-darwin`      | the `macos` job on `macos-15`; `metal-check` cross-lints the workspace        |

What only a push exercises: a release-profile build for aarch64 Linux and the
macOS target, `CARGO_PROFILE_RELEASE_STRIP=debuginfo`, the glibc 2.28 link
through zig, the macOS deployment floors (`MACOSX_DEPLOYMENT_TARGET`), linking
the aarch64 Linux binary, and the archives themselves (each target's `Package`
dry run). The CPU baseline is not on that list: every CI job, pull request or
not, builds for the baseline CPU, because the toolchain action's `RUSTFLAGS`
replaces `.cargo/config.toml`'s `target-cpu=native` (see below).

## Things worth knowing before editing it

- **`target-cpu=native` is keyed on the Linux and Windows-MSVC triples** in
  `.cargo/config.toml`, not set under `[build]`. A `[build] rustflags` reaches
  cross-target builds, where it names the host's CPU and the cross compiler
  rejects it — `cargo check --target aarch64-apple-darwin` then buries real
  diagnostics under `'znver5' is not a recognized processor for this target`. Do
  not add an arm for a triple that is also a cross target, for the same reason:
  a `[target.<triple>]` table applies whenever that triple is the build target,
  whatever the host.
- **Those tables do not apply on the runners.** The
  `kryptic-sh/actions/rust-setup` and `rust-checks` steps set
  `rustflags: -D warnings` explicitly (the default is empty, and then no
  `RUSTFLAGS` is exported at all; the miri job, whose action has no such input,
  sets `RUSTFLAGS` in its `env`), and an environment `RUSTFLAGS` replaces
  `[target.*] rustflags` wholesale. So CI builds, tests and packages a
  baseline-CPU binary, and `target-cpu=native` is a local-build setting only. A
  new job's `rust-setup` or `rust-checks` step must keep
  `rustflags: -D warnings`, or that job silently builds with
  `target-cpu=native`. `.github/actions/dist-package` also sets `RUSTFLAGS`
  (`-D warnings`) on both its build steps, zigbuild and native. In it, every
  `x86_64-*` target verifies the compiled binary before packaging via
  `Check x86_64 baseline CPU` (`.github/scripts/check-x86-baseline.sh`), which
  streams `llvm-tools`'s `llvm-objdump` over the binary and fails if legacy-SSE
  move count is zero or VEX/EVEX moves exceed 25% of legacy-SSE moves
  ([why](#the-released-binaries-cpu-baseline)).
- **The `windows` job builds `x86_64-pc-windows-msvc`, and `windows-gnu` builds
  `x86_64-pc-windows-gnu`.** `windows-gnu` exports
  `RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-gnu` in its job `env` alongside
  `rust-checks`'s `toolchain` input so `cargo` overrides `rust-toolchain.toml`'s
  bare `channel = "stable"` (which otherwise selects MSVC on the Windows
  runner). With `ring` replaced by pure-Rust `rustls-graviola`, all workspace
  crates cross-lint directly on both `x86_64-pc-windows-msvc` and
  `x86_64-pc-windows-gnu` from Linux (`metal-check`). A local cross-lint is
  still a fast pre-check (no linking or tests) and not a substitute for the
  native runners.
- **`dist`'s only matrix value is `target`, and its name is the static
  `Package, dry run on main and release on tags`.** GitHub names each leg
  `Package, dry run on main and release on tags (<target>)` from that. A name
  built from `${{ matrix.target }}` shows up unexpanded on pull requests, where
  the job-level `if` skips the job before its matrix exists, and every extra
  matrix key would join the suffix; so the runner and the zigbuild triple are
  derived from the triple in the job's `runs-on` and `env`, and the archive
  format in `.github/actions/dist-package`, instead. The comment above the
  matrix lists everything a new target must be added to; a target missing from
  the `runs-on` table fails the run before a runner starts, and the job's first
  step, `Check per-target settings`, fails on an unknown target family or a
  runner of the wrong OS.
- **Every action is pinned to a commit**, with its exact version tag in a
  trailing comment (`@<sha> # vX.Y.Z`): the release jobs hold a
  `contents: write` token and the AUR, Homebrew, Scoop and crates.io
  credentials, so a re-pointed upstream tag must not reach them. Dependabot
  (`.github/dependabot.yml`, GitHub Actions only) proposes a new major each
  Monday, for the workflows and for the composite actions under
  `.github/actions/`, which it scans only because `directories` lists them;
  minors and patches are bumped by hand, re-resolving the tag's commit with
  `gh api`. The `kryptic-sh/actions` steps are pinned to v0.9.0
  (`crates-publish` to v0.11.1). The `aur-bin` shared action
  (`kryptic-sh/actions/aur-bin`) pins its own `mirror.gcr.io` Arch image by
  digest and runs `pacman -Sy archlinux-keyring` followed by `pacman -Su` inside
  `docker run` before generating `.SRCINFO`.
- **`rust-toolchain.toml` names `stable`, and the jobs follow it.** Every
  toolchain step except `windows-gnu` is `kryptic-sh/actions/rust-setup` or
  `rust-checks` with no `toolchain` input, so it installs what the file names
  (`stable`, with its `clippy` and `rustfmt`) and syncs that channel to the
  latest release before anything is built, so a runner's older preinstalled
  stable is not the one tested. `windows-gnu` is the exception: it passes
  `toolchain: stable-x86_64-pc-windows-gnu` (alongside `RUSTUP_TOOLCHAIN` in
  `env`) so the Windows runner selects the GNU host toolchain instead of MSVC.
  `rust-setup` takes `targets` and `components` for the rest, so no job runs
  `rustup update` or `rustup target add` by hand; the `llvm-tools` component of
  the `dist` job is still added with `rustup`, because it is added later in the
  job. Every `rust-setup` call passes `cache: false` (rust-cache is a step of
  its own, with `save-if: ${{ github.ref == 'refs/heads/main' }}` — or `"false"`
  on `docs-check` — and the job's key), while `rust-checks` caches itself with
  `cache-on-failure: 'false'` and
  `save-if: ${{ github.ref == 'refs/heads/main' }}`. Saving only from `main`
  keeps branch runs from filling GitHub's 10 GB repository cache limit with
  entries `main` cannot read (at the cost of a cold build on branches when
  `main` has no matching entry). Both keep the action's `build-warnings: deny`,
  which sets `CARGO_BUILD_WARNINGS=deny` as the previous toolchain action did,
  so a cargo warning fails the job beside `-D warnings`. The miri job in
  `cron.yml` uses the `miri` action, which installs nightly and names it as
  `cargo +nightly`, so the file does not reach it. The `deny` job has no
  toolchain step and runs the runner's stable through the file.
- **Checks and what runs them.** The `linux` job's `rust-checks` runs `audit`
  (`cargo audit`) and `machete` (`cargo machete`) at the actions' default
  versions, and `cron.yml`'s `deny` runs `kryptic-sh/actions/cargo-deny` at the
  action's default version too; `rust-checks`' own `deny` is off in `ci.yml`.
  All install a prebuilt binary. A dependency that only a macro's expansion
  names (`infr-prof-rt`, through `#[infr_prof::instrument]`) is listed under
  `[package.metadata.cargo-machete]` in its manifest with the reason.
- **`ci-verdict` is the run's one verdict.** It needs `changes`, `docs-check`,
  and every check job of `ci.yml` (`linux`, `windows`, `windows-gnu`,
  `cpu-goldens`, `build`, `metal-check`, `linux-arm-check`, `macos`,
  `windows-smoke`, and `dist`), runs `if: !cancelled()` (and not on a pull
  request's `closed` event, where every check job and `ci-verdict` itself are
  skipped), and calls `kryptic-sh/actions/ci-verdict` with
  `allow-skipped: ${{ needs.changes.outputs.allow-skipped }}`. Only jobs that
  `changes` intentionally omitted (`docs-check` on code/non-PR runs, `dist` on
  pull requests, `linux-arm-check` on tags, and unaffected jobs on scoped pull
  requests) are allowed to be skipped; if `changes` itself fails, `ci-verdict`
  fails both on `changes` and on the unallowed downstream skips. The publish
  jobs are not in `needs`, and a new check job is added to `changes`,
  `scripts/ci-scope.sh`, and `ci-verdict`'s `needs`. It is not a required status
  check on `main` (owner, 2027-01-02): work is pushed there directly, after a
  green run on a work branch, and a required check would refuse the push.
- **What a newer run cancels.** In `ci.yml` each pull request has one
  concurrency group with `cancel-in-progress: true`, and `pull_request` listens
  to `[opened, synchronize, reopened, closed]`. A newer push to a PR cancels its
  older queued or running run, and merging or closing the PR cancels any
  still-running or queued run while skipping every job (no runner allocated).
  Pushes to `main` share one group with `cancel-in-progress: true`, so a newer
  push cancels the older queued or running run and only the newest commit gets a
  verdict; a release's bump commit needs its own, and `AGENTS.md`'s "Releases"
  rule keeps pushes off `main` until the release is published. Don't re-run an
  older `main` run: it rejoins the shared group and cancels the newest commit's
  run. A `v*` tag push and a manual `workflow_dispatch` run, on `main` too, get
  a group of their own (the run id) with `cancel-in-progress: false`, so no
  newer run cancels them, running or waiting. A shared group would not do: by
  default GitHub keeps one waiting run per group, and a newer one cancels it.
  `cron.yml` (scheduled and manual runs) and `metal.yml` (manual only) give each
  run a group of its own too.
- **Runner cost.** Windows and macOS bill at higher multipliers than Linux. If a
  job ever needs trimming, Windows and macOS are the expensive ones; the
  Linux-only checks are cheap to keep.
- **Watching CI from a machine without a GitHub login (owner, 2026-12-08).** No
  login is needed on the RX 9060 XT boxes. `gh` has no anonymous mode even for a
  public repository, and the unauthenticated API allows 60 requests an hour,
  which `gh run watch` exceeds. The secondary sessions send the orchestrator the
  sha they pushed, and the orchestrator watches its CI run.

## Temp files on Windows

Known issue:
[Creating a temp file on a Windows runner is denied](../known-issues.md#creating-a-temp-file-on-a-windows-runner-is-denied).

Recorded 2026-11-17 to 2026-12-06, as Windows test runs failed to create temp
files:

`tempfile::NamedTempFile::new()` (and `tempdir()`) in the shared temp root
failed on the `cargo test (windows-2025)` runner with `PermissionDenied`,
"Access is denied" (os error 5), before infr code ran: `infr-gguf`'s
`write_temp_gguf`, in `tests::zero_alignment_errors` (2026-11-30, `967f3e72`)
and `a_tensor_at_the_wrong_offset_is_refused` (2026-12-06, `959c43f4`), and a
local failure of `tests::unquantised_numel_is_never_rejected` (2026-11-17, no
message captured) may have been the same. Something on the host (antivirus, the
indexer) holding the fresh path fits; `tempfile` 3.27 tries a fresh name only
after `AlreadyExists` or `AddrInUse`, never after `PermissionDenied`. Every
`tempfile` constructor call in the tests (`NamedTempFile::new`, `tempdir`) now
goes through `infr_plat::test_support::retry_denied` (the `test-support`
feature), which retries a denial with a doubling wait (`DENIED_ATTEMPTS`,
`DENIED_BACKOFF`).

Most code that builds a path under `std::env::temp_dir()` by hand is not wrapped
(`git grep 'env::temp_dir()' crates`). None has been seen to fail; wrap one if
it does. The failure was never reproduced, so a green run says little. If it
returns, it comes after the last attempt, so the denial outlasts the backoff,
and the next step is a directory per test binary.

## The released binaries' CPU baseline

Recorded 2026-11-11 and 2026-11-12, when the v0.2.0 release assets were
disassembled:

`.cargo/config.toml` sets `-C target-cpu=native` for `x86_64-unknown-linux-gnu`
and `x86_64-pc-windows-msvc`, and until 2026-11-12 the `dist` job in
`.github/workflows/ci.yml` built those triples with no flags of its own. Read
alone, that said the release archives are compiled for whatever CPU the runner
had, and would `SIGILL` on an older one.

They are not. Disassembling the v0.2.0 release assets shows a baseline build:
legacy-SSE moves outnumber VEX ones 168838 to 4877 in the Linux binary and
193129 to 6653 in the Windows one, which a `native` build on an AVX2 runner
would invert. The AVX2/AVX-512 code present is the runtime-dispatched kernels.

**The floor stays plain `x86-64`** (owner, 2027-01-02), so a release runs on
every x86-64 CPU. The heavy kernels choose their instructions at run time, and
what the rest of a baseline build costs (scalar loops without AVX2, `mul_add`
outside `Dots`) is unmeasured, so there is no gain on record to weigh against
the CPUs a higher floor drops: Intel before Nehalem and AMD before Bulldozer for
`x86-64-v2`; Intel before Haswell, AMD before Excavator and the AVX-less
Pentium, Celeron and Atom parts for `x86-64-v3`.
