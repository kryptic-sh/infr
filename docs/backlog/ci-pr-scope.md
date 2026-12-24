# Run only the CI jobs a pull request needs

2026-11-28.

**Asked for by the owner; not started.** `.github/workflows/ci.yml` runs every
job on every pull request; its conditions look at tags and event types, never at
paths.

A first job lists the changed files against the base (`git diff --name-only`)
and maps them to jobs, which read its output in their `if:`:

- `.github/`, `Cargo.lock`, any `Cargo.toml` or the toolchain pin selects
  everything.
- A changed crate also selects the crates that depend on it (`cargo metadata`).
- A change to docs only needs the tests that read docs, not a full build. Find
  them first: several tests check files under `docs/`.

Keep: pushes to `main`, tags and scheduled runs run everything, so the publish
jobs are not affected. A skipped job says why in the summary. `ci-verdict` is
the one job to require, and has to accept a job skipped by selection without
accepting one skipped by a failure.

**The owner's call only if it is wanted:** a path-filter action such as
`dorny/paths-filter`, a new dependency, in place of the script. The script needs
none.
