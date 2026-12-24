# `infr tune check` downloads a model before it can refuse it

2026-11-23.

`infr tune check org/repo:QUANT` fetches an uncached model before saying there
is no row for it. Paths, cached models and explicit `.gguf` selectors are
refused first (`name_without_fetching` in `crates/infr-cli/src/tune_check.rs`).
Fix: a public `infr-hub` call that returns the file `pick_gguf` would choose
from the listing alone.

Also open: the command has not been run on Windows, and plan 10 section 3.5
gives the name `check` to a different, per-family command.
