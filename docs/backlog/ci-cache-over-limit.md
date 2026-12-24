# The Actions cache is over its limit

2026-11-17.

10.44 GB in 29 entries on 2026-12-24, against GitHub's default of 10 GB, so
entries evict each other. Nothing fails. More than half the entries belong to
work branches (`refactor/landing`, `intel/vk-init`), which `main` cannot read.
Levers, each for the orchestrating session:

- **`save-if` on `main`** for the remaining `Swatinem/rust-cache` steps in
  `ci.yml` (two have it) and, if it takes one, for `rust-checks`. Cost: branch
  runs start cold when `main` has no matching entry.
- **One Qwen3-0.6B entry for Windows:** the golden step and the smoke job each
  keep a copy (385 MB for the smoke job's).
- **`use-cache: false` for `setup-zig` in `dist`:** it saves a new entry, now
  about 15 MB, on every run. Costs link time in the release job, not measured.
