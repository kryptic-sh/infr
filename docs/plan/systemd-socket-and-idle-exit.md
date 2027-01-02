# systemd socket activation and idle exit: finish #182 and #183

2027-01-02. **Status:** in progress — the two PRs' commits are carried on branch
`mxaddict-pc/socket-activation-idle-exit` (with S2 as its `a4b389614`); S1 and
S2 are done and reviewed 0/0, S3 is half done on the parked branch
`mxaddict-pc/socket-idle-s3-wip` (`143fce399`, uncompiled — see
`docs/backlog/socket-idle-s3-parked.md`), and S4 lands and retires this plan.

## Why

Two stacked external PRs from `@korewaChino` (`KessokuNet/infr`) add what a
third-party integration and a systemd user need from `infr serve`:

- **#182 — serve a systemd-inherited socket.** `infr serve` and `infr multi`
  accept one Linux systemd-inherited listener (TCP or a filesystem Unix socket,
  from `LISTEN_FDS`/`LISTEN_PID`, optional `LISTEN_PIDFDID`), plus systemd units
  in `pkg/systemd/` (`infr.service`/`.socket`, `infr@.service`/`.socket`),
  `docs/systemd.md`, and the `Host`-policy rules for a keyless inherited
  listener (loopback policy kept for a filesystem UDS, abstract sockets
  refused).
- **#183 — exit after an idle interval.** `serve.idle_exit_secs`
  (`INFR_SERVE_IDLE_EXIT_SECS`, default `0`) stops accepting once that many
  seconds pass with no request in flight and no generation running; in-flight
  work finishes through the ordinary stop path, new requests get `503`. `0`
  never exits for idle.

Both sat with `CHANGES_REQUESTED` since 2026-12-27/28 and main moved well past
their base (the Anthropic Messages API, refusals through `error::response_for`,
the `runner.rs` split into `runner/{admission,stream,unary}.rs`, `ReqCtx` built
only in `admit.rs`, `drain.rs`, `FailureKind::ShuttingDown`, the axum 0.8 bump
merged as #181). The owner asked (2027-01-02) to carry the commits onto main,
finish the work through the usual coder→reviewer loop, and close #182/#183 as
superseded rather than wait on the contributor.

## Credit

The four carried commits keep `@korewaChino`'s authorship and messages
(`Cappy Ishihara <cappy@cappuchino.xyz>`): `4ea929544`, `4bedba221` (#182) and
`37f00a965`, `c8e7d245c` (#183). Every follow-up commit this plan's slices
author carries
`Co-authored-by: korewaChino <38139192+korewaChino@users.noreply.github.com>`.

## Slices

**S1 — carry onto main (done).** The four commits cherry-picked after the merged
axum bump onto `origin/main`, conflicts resolved with main's code and the PRs'
behaviour (keep `check_serve_config`, `is_loopback` and the `Host` rules; pass
`check_serve_config` the inherited listener's address; the lease attaches where
`admit.rs` builds `ReqCtx` and the `503` uses `FailureKind::ShuttingDown`;
`libc` stays out of `infr-server`; lockfile regenerated). Review: 1 blocker —
the carried `CHANGELOG.md` hunks sat under the released `0.11.0` — fixed by
dropping the CHANGELOG changes from the carried commits entirely; the entries
are added under `[Unreleased]` at landing (S4). The five nits are folded into S2
and S3 below.

**S2 — socket activation cleanup (#182 review blockers and nits).** Done in
`a4b389614`, reviewed 0/0.

1. `crates/infr-plat/src/socket.rs`: take the test-only `dup2` helper out of the
   public API — a `cfg(target_os = "linux")` helper under `test_support` that
   starts a child with a listener on fd 3, with its `// SAFETY:` comment;
   `infr-plat` must keep compiling on Windows (`std::os::unix` behind a cfg).
   `uds_tests.rs`'s local `dup2` no-ops when the listener already is fd 3, where
   `TcpListener::bind`'s `FD_CLOEXEC` then survives the exec and fd 3 is lost:
   clear `FD_CLOEXEC` in that case.
2. Keep `libc` out of `infr-server` (manifest and `Cargo.lock`);
   `cargo metadata --no-deps --locked` and a `--locked` build stay green.
3. `crates/infr-server/src/uds_tests.rs`: gate `ChildGuard`,
   `socket_activate_bin`, `socket_activate` and `wait_for_note` to Linux (or
   move the tests into a Linux-only module) so macOS clippy sees no dead code;
   `socket_activate_bin` returns `Option`, skips with a printed line when
   `systemd-socket-activate` is absent.
4. Remove the parts the review proved removable with every test green — the
   `check_pidfd_identity` call and the abstract-socket check in `serve_unix`
   (`duplicate_listener` refuses an abstract socket on every path) — and cover
   what stays with tests that fail without it: a valid `LISTEN_PIDFDID` that is
   not this process gives `Ok(None)` (`sd_listen_fds(3)`, typed syscall
   arguments); off Linux, `LISTEN_PID` naming this process is an error. The
   foreign-`LISTEN_PID` → `Ok(None)` branch stays: the S2 review confirmed
   against `sd-daemon.c` that a foreign pid means "no listener", and removing it
   would let a child of an activated process import an arbitrary fd 3.
5. `cmd_serve`: import the inherited listener before `resolve` and before
   `start_template_worker`, as `cmd_multi` does; pass `check_serve_config` the
   inherited listener's address in both `cmd_serve` and `cmd_multi` before the
   model loads, with tests (keyless inherited listener keeps the loopback `Host`
   policy, a filesystem UDS has no `getpeername`, an abstract socket is
   refused).
6. `activated_listener` takes fd 3 over instead of leaving it open beside its
   duplicate, guarding against a second call.
7. Units and docs: `infr@.service` drops the `-` in `EnvironmentFile=-`;
   `docs/systemd.md` notes `SocketGroup=` cannot work for the `%t` paths
   (normally 0700); a comment that `LISTEN_*` stays in the environment on
   purpose; a line in the README's "Serving"; prettier 3.10.3 over
   `docs/systemd.md`, `docs/config.md`, `docs/internals/infr-plat.md`.
   `docs/systemd.md` also claims `*.localhost` passes the loopback `Host`
   policy, which `host.rs` refuses unless `serve.allowed_hosts` lists it (only
   `localhost`, `127.0.0.1` and `[::1]` pass) — fix the sentence.
   `NonBlocking=yes` sits in `[Service]` in `pkg/systemd/infr.service` and
   `infr@.service`, where systemd ignores it, while `docs/systemd.md` correctly
   says it is a `[Socket]` directive: move it to the socket units' `[Socket]`
   section.

**S3 — idle exit cleanup (#183 review blocker and nits).** Half done on the
parked branch `mxaddict-pc/socket-idle-s3-wip` (`143fce399`, uncompiled): items
3 (the `lock()` helper and the dropped duplicate clock), 5 and part of 2 are
written, S3.2 was already complete in the carry; the tests, the
`prepare_bounded` comment and the S3.4 docs are left — see
`docs/backlog/socket-idle-s3-parked.md`.

1. Tests that fail without the wiring (today most of it can be removed and all
   `infr-server` tests stay green): a real-listener test where a request
   outlasts the interval; hang-ups on both routes (streamed and unary) and one
   during preparation; a time limit on the test that would hang forever if
   `notify_one` is missing. Prove each red by removing the middleware or lease.
2. Wire the lease where main builds `ReqCtx` (`admit.rs`) and keep
   `idle::track`/`TrackedBody`; the `503` goes through `error::response_for`
   with `FailureKind::ShuttingDown`.
3. `start_serving()` sets a clock `Activity::default()` already set — keep one;
   one `lock()` helper instead of the repeated
   `unwrap_or_else(PoisonError::into_inner)`; `prepare_bounded`'s comment says
   the clone matters after a hang-up.
4. Docs: `docs/server.md` and `docs/config.md` say `/health`, `/metrics` and
   `/status` count as activity (a frequent probe keeps the server up) and
   mention the `503`; `manifest.rs` and the changelog say what the key is, not
   what it is not; prettier. `http-body` as a direct `infr-server` dependency
   and `tokio/test-util` (dev, paused-clock tests) are owner-approved.
5. `crates/infr-server/src/idle.rs` inserts a `Guard` clone into the request's
   extensions that nothing reads (the lease is taken in `admit.rs`) — drop it.
6. `runner_tests.rs` asserts `activity.busy() == 1` right after a blocking task
   starts while `LoopGen` re-polls every 2 ms, so dropping the future can reach
   `0` first — make the check deterministic (release flag) or drop the assert
   and keep the bounded loop.

**S4 — land and close the plan.** Light gate per slice; full gate on the final
tree; one `CHANGELOG.md` entry per feature under `[Unreleased]`; push the
branch, rebase onto main and fast-forward; close #182 and #183 as superseded
with a comment crediting `@korewaChino`; delete the branch and worktree. When
the last slice lands, retire this plan: delete this file, mark its
`docs/plan/README.md` row done without the link, move anything still open to
`docs/backlog/` (each with its README line), and let the topic docs own the
facts (`docs/systemd.md` for activation and the units, `docs/server.md` and
`docs/config.md` for idle exit and its 503).

The two entries the carried commits wrote (dropped from the branch because they
sat under `0.11.0`; add them under `[Unreleased]` → `### Added` at landing):

- **Idle exit for `infr serve`.** `serve.idle_exit_secs`
  (`INFR_SERVE_IDLE_EXIT_SECS`, default `0`) exits the process after that many
  seconds with no request in flight and no generation still running. It does not
  set the process shutdown latch, so a request already running finishes. A model
  load and every request, `/health` probes included, count as activity;
  `infr launch` ignores the key.
- **Linux systemd socket activation.** `infr_plat::socket::activated_listener`
  imports one inherited TCP or filesystem Unix listener (`LISTEN_PID` /
  `LISTEN_FDS` / `LISTEN_PIDFDID`). `infr serve` and `infr multi` pass it to
  `serve_activated` / `serve_multi_activated` / `serve_manager_activated`;
  `serve`, `serve_multi` and `serve_manager` still bind `--addr` and do not read
  those variables. A keyless Unix listener keeps the loopback `Host` policy.
  Abstract Unix sockets are refused. Off Linux, a `LISTEN_PID` that names this
  process is an error. User units live in `pkg/systemd`; see `docs/systemd.md`.

## Verification

Light gate per slice: `cargo fmt --all -- --check`, clippy on the touched crates
(`infr-plat`, `infr-server`, `infr-cli`, `infr-core`), `cargo nextest run` those
crates (`uds_tests`, `idle` tests included),
`cargo nextest run -p infr-core --locked --test no_local_file_citations` and the
backlog-list test when docs change, rustdoc with
`-D rustdoc::broken_intra_doc_links`. Full gate on the final tree (the project's
CI command list). Windows/macOS cfg paths stay CI's to confirm; no GPU work is
involved.
