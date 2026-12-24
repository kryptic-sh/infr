# Build `tokenizers` without the C regex engine

2026-11-21.

`tokenizers` is down to one C dependency, `onig` (its feature in the root
`Cargo.toml`). Drop it only if every vocabulary fixture keeps its pass count
with the replacement. It would also remove one of the two C libraries that stop
the Apple check of `infr-llama` from Linux (`docs/testing/ci-matrix.md`); `ring`
stays.
