# Phase 47: all of infr under the shared rules

**Status:** approved by the owner 2026-12-23, edition 2024 included; in
progress. The rules are in `AGENTS.md` (S1), the settings and names follow them
(S2) and there is no `mod.rs` outside tests (S7). What is below is left.

**Goal:** no code left that breaks the kryptic-sh organisation rules
(https://github.com/kryptic-sh/template, `AGENTS.md`), and those rules in this
repository's `AGENTS.md`.

## Steps

- **S3 Lints.** `infr-llama` still has an empty `[lints]`; it takes
  `lints.workspace = true` in the commit that makes it clean.
- **S4 Silenced warnings.** Each `#[allow]` left in `infr-llama` goes, or
  becomes an `#[expect]` with a reason on the smallest item.
- **S5 Errors.** `infr-gguf` returns typed errors; `infr-llama` is still on
  `anyhow`. An `unwrap`, `expect` or panicking index on anything from input, a
  file, the network or the OS becomes an error; one that guards an invariant is
  an `expect` that says why it cannot fail.
- **S6 `unsafe`.** Every block has a `SAFETY` comment that holds, and every
  `unsafe fn` a `# Safety` section. A block whose conditions nothing enforces is
  fixed, not described. `infr-vulkan`'s `SAFETY` and `# Safety` comments are
  done; what remains in `infr-vulkan` is the open buffer-lifetime design
  ([`recorder-buffer-borrows`](../backlog/recorder-buffer-borrows.md)), where
  no type yet keeps a buffer that a recorder has recorded alive until the GPU
  is done with the recording (or, for a replayed recording, until its last
  replay is).
- **S8 Long functions.** Each production function over 250 lines is read and cut
  at steps with few inputs and one result; one that has no such cut stays whole,
  and its doc comment says why (test functions are not S8's subject).
  `infr-vulkan`'s production functions are done.
- **S9 Large files.** Production files of 1,000 to 1,500 lines are read for a
  second responsibility and split where one can be named. Lookup tables,
  declarative lists and an enum that must stay whole are exempt. `infr-vulkan`
  is done.
- **S10 Edition 2024** across the workspace, once S2 to S9 are in.
- **S11 The sweep.** Every plan is checked against the tree: what is finished is
  closed and its index line marked done, this one included.

S8 and S9 may start beside the rest.

## Who owns which crates in S3 to S9

| Machine               | Crates                                                                                                                     |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| mxaddict-pc           | `infr-vulkan`, and S10, S11                                                                                                |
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

Removing the old accuracy workarounds
([`accuracy-workarounds`](../backlog/accuracy-workarounds.md)): it changes
results, so it has its own gates.
