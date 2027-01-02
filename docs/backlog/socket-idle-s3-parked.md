# Socket activation and idle exit: S3 half-done on a parked branch

2027-01-02.

The carried #182/#183 work is on `mxaddict-pc/socket-activation-idle-exit`
(pushed): four commits by `Cappy Ishihara` plus
`a4b389614 fix(serve): clear the #182 review findings` (S2). S1 and S2 are
reviewed 0/0. `docs/plan/ systemd-socket-and-idle-exit.md` on `main` is the
plan, with the remaining slices, the dropped CHANGELOG entry text (S4) and the
verification list.

**Parked WIP:** branch `mxaddict-pc/socket-idle-s3-wip`, one commit
`143fce399 refactor(server): park the S3 idle-exit cleanup half-done` on top of
`a4b389614`. It holds the `lock()` helper in `idle.rs`, the duplicate clock
dropped (no `start_serving`), the unread `extensions` guard insert removed, and
the matching `lib.rs` call dropped. **Nothing was compiled or tested** — cherry-
pick or continue from that commit only after re-checking it builds.

**Left:** the S3.1 tests (a real-listener request outlasting the interval,
unary/streamed/preparation hang-ups with bounded timeouts, S3.6's deterministic
`runner_tests.rs`), S3.4 docs (`/health`, `/metrics`, `/status` count as
activity, the `503`), the `prepare_bounded` comment, then a reviewer, S4's
landing (push the branch, rebase onto main, fast-forward, CHANGELOG entries from
the plan, delete plan + retire its `docs/plan/README.md` row). Every commit we
author carries
`Co-authored-by: korewaChino <38139192+korewaChino@users.noreply.github.com>`.
