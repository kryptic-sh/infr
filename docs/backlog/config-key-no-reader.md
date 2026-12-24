# No test fails when nothing reads a key's `Config` field

2026-12-24.

`env_layer_reads_every_key` shows that each `config::manifest::KEYS` variable
reaches the `PartialConfig`, and `manifest_paths_are_real_config_paths` that its
path is a field. Neither asks whether any code reads that field from the
resolved `Config`, so a setting whose last reader is removed still parses, loads
and does nothing, without a warning. `manifest_matches_the_tree` does not help:
the literal stays in the env layer.

**To do:** a check that each field behind a key is read outside `infr-core`'s
config layer, or a type that makes an unread field a compile error.
