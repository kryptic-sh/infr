# The publish job lists its crates by hand

2026-12-18.

`publish-crates` in `.github/workflows/ci.yml` passes an explicit `crates:`
list, because `infr-metal` has a versioned dev-dependency on `infr-cpu`, which
cargo keeps in the published manifest, and `crates-publish` does not order by
it: v0.9.0 put `infr-metal` first. The action (checked at v0.8.0 and on its main
branch) leaves dev-dependencies out on purpose, since a member and its test
helper often depend on each other that way.

A new crate must be added to the list by hand, in order.

What it would take: make infr's internal dev-dependencies path-only (no
version), which cargo strips on publish as it does for `infr-testkit`, then drop
the list. The ones with a version today are on `infr-cpu` and `infr-core`
(`infr-metal`), `infr-plat` (several crates) and `infr-hub` (`infr-llama`).
Check with `cargo package` that the packed manifests hold none of them.
