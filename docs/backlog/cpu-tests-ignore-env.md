# Two test binaries drop `INFR_*` settings without a word

2026-12-28.

**Tag:** tests

`env_cfg` in `crates/infr-llama/tests/cpu_backend/main.rs` and in
`crates/infr-llama/tests/synthetic_deepseek2/main.rs` build their config from
some of the environment's settings and ignore the rest, as the tolerance harness
did until it began to name what it leaves out (`note_settings_left_out`,
`crates/infr-llama/tests/support/forced.rs`). An A/B by such a setting gives the
same figures twice. Read, not run.

**Left:** one helper in `infr-testkit` that prints the line, with a label and
the paths the caller takes itself, over `env_settings_left_out`; the harness and
both binaries call it. `cpu_backend` also takes `debug.cpu_op_hash`,
`kernels.cpu.max_tier` and the `kernels.cpu.prefill_*` settings, which must not
be named; `synthetic_deepseek2` takes no rope setting, so those must.
