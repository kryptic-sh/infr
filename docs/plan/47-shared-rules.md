# Phase 47: all of infr under the shared rules

**Status:** approved by the owner 2026-12-23, edition 2024 included, all in one
landing with the first refactor batch, before the test round.

**Goal:** no code left that breaks the kryptic-sh organisation rules
(https://github.com/kryptic-sh/template, `AGENTS.md`), and those rules in this
repository's `AGENTS.md`.

Everything is collected on `refactor/landing`, by rebase, without merge commits.

## Steps

- **S1 The rules.** The organisation block goes into `AGENTS.md` between its
  markers, kept in step by the template's sync script; infr's own copies of the
  same rules go, and what holds only here stays.
- **S2 Settings and names** (`Breaking`, no old name kept). A boolean setting
  states the positive (`kernels.vulkan.no_replay`, `no_vram_guard`,
  `no_attn_hd_spec`, `no_moe_sm_pool`, `debug.no_barrier`, `sampling.no_think`),
  its variable follows, and so do the `INFR_*_NO_*` variables of settings that
  are positive already. `tuning.disable` stays: it is a list of row ids, not a
  boolean. A ceiling is `max_*` (`kernels.vulkan.vram_limit`,
  `serve.max_tokens_cap`), and a bare number names its unit. Constants named
  `_CAP` or `_LIMIT`, the CPU kernels' `CAP` parameter, modules named `misc` or
  `util`, and tests named `test_…` get names that say what they are.
- **S3 Lints.** The eight shared clippy lints are declared in
  `[workspace.lints.clippy]`; a crate takes `lints.workspace = true` in the
  commit that makes it clean.
- **S4 Silenced warnings.** Each `#[allow]` goes, or becomes an `#[expect]` with
  a reason on the smallest item (`#[allow]` with a reason only where the lint
  fires in some builds and not in others). The crate-wide `dead_code` of
  `infr-vulkan` goes, and so does the dead code it hides, except a kernel the
  "What to work on" rules in `AGENTS.md` keep.
- **S5 Errors.** `infr-gguf` and `infr-llama` return typed errors. An `unwrap`,
  `expect` or panicking index on anything from input, a file, the network or the
  OS becomes an error; one that guards an invariant is an `expect` that says why
  it cannot fail.
- **S6 `unsafe`.** Every block has a `SAFETY` comment that holds, and every
  `unsafe fn` a `# Safety` section. A block whose conditions nothing enforces is
  fixed, not described.
- **S7 One module file style:** `x.rs`, not `x/mod.rs`, except shared helpers
  under `tests/`.
- **S8 Long functions.** Each function over 250 lines is read and cut at steps
  with few inputs and one result; one that has no such cut stays whole, and its
  doc comment says why.
- **S9 Large files.** Production files of 1,000 to 1,500 lines are read for a
  second responsibility and split where one can be named. Lookup tables,
  declarative lists and an enum that must stay whole are exempt.
- **S10 Edition 2024** (`B-EDITION-2024`), across the workspace, once S2 to S9
  are in.
- **S11 The sweep.** Every backlog entry and every plan is checked against the
  tree: what is fixed is deleted, a finished plan is closed and its index line
  marked done, this one included. The backlog takes the organisation's new
  layout in the same pass, range by range and split between the machines:
  `docs/backlog/README.md` is the list (title and link), an item that stays is
  trimmed into `docs/backlog/<kebab-name>.md`, and `docs/plan/README.md`
  replaces `00-index.md`. What must stay but is not open work goes to its topic
  doc. Paths and ids cited elsewhere are updated by script.

S1 and S2 come first, since they touch every crate. S8 and S9 may start beside
them.

## Who owns which crates in S3 to S9

| Machine               | Crates                                                                                                                     |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| mxaddict-pc           | `infr-vulkan`, and S1, S2, S10, S11                                                                                        |
| windows-9060xt        | `infr-llama`                                                                                                               |
| linux-9060xt          | `infr-cpu`, `infr-core`, `infr-gguf`                                                                                       |
| linux-intel-xe1-mx550 | `infr-metal`, `infr-server`, `infr-hub`, `infr-chat`, `infr-cli`, `infr-plat`, `infr-prof`, `infr-prof-rt`, `infr-testkit` |

A change that reaches into another machine's crate (a changed signature, a
renamed error) is agreed with its owner first, or lands with the callers updated
in the same commit.

## How each piece is checked

- A coder and a separate reviewer, until there are no blockers and no nits.
- A move, a cut, a rename and a fix are commits of their own.
- A move is compared line by line, a cut by putting the pieces back.
- A hot path's compiled code is compared before and after; a kernel whose code
  changes is named for the speed round.
- Every `.spv` stays byte-identical in every step.
- A fix has a test seen red first, and runs only its own tests.
- CI is green on Linux, Windows and macOS for the final tree before it lands.

## Not part of this

Removing the old accuracy workarounds (`B-ACCURACY-HACKS-AFTER-PLAN-23`): it
changes results, so it has its own gates.
