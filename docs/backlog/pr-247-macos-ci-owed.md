# PR #247: macOS CI job cancelled twice, verdict still owed

2027-01-02.

`digitaloten`'s PR #247
(`perf(metal): cache srow and fuse it into rmsnorm/gatedactfused`, head
`6890477c9`) is reviewed 0 blockers with 7 nits listed in comment 8292396695.
Its CI run `53190364465` passes every job except the macOS one, which has been
**cancelled mid-run twice** (annotation "The operation was canceled", log stops
inside `gpu_tolerance`). The PR is a Metal change, so that job is the one that
has to pass.

**Left:** check whether the macOS job passes (the rerun of the last attempt was
running at wrap-up; `gh run rerun 53190364465 --failed` otherwise, or a fresh
push from the contributor). On green: dismiss the stale `CHANGES_REQUESTED`
review 6573396112, `gh pr merge 247 --rebase`, add the PR body's changelog
entries on main (`Co-authored-by: digitaloten`), post the thanks + nits comment,
then delete the local branch and worktree if made.
