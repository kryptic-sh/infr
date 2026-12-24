# `cargo clippy -p infr-core` warned that `infr-prof` is unused

2026-11-13.

cargo 1.100's `unused_dependencies` reported the optional `infr-prof` dependency
of `infr-core` with `-p infr-core`, but not with `--workspace`. It is used only
behind the `profile` feature. The warning does not fail `-D warnings`. Re-run
it; if it is still there, find which feature selection triggers it.
