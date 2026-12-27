# The tolerance harness drops most `INFR_*` settings without a word

2026-12-28.

**Tag:** tests · vulkan · tolerance

The tolerance harness builds its config with `forced::env_cfg`
(`crates/infr-llama/tests/support/forced.rs`): `env_device_config`
(`crates/infr-testkit/src/gpu_env.rs`), which takes the device (`INFR_DEV`) and
the GPU knobs `honour_env` lists, plus the environment's `rope.*` settings.
Every other `INFR_*` setting that is configuration is ignored, and nothing says
so. A run with `INFR_FUSE_ADD=0` printed the same figures as one without it, and
read as if the fusion made no difference.

**Left:** at the start of a run, name the `INFR_*` settings in the environment
that the config does not take. Variables the tests read themselves (`INFR_TOL_*`
and the others in `NOT_MIGRATED`, `crates/infr-core/src/config/manifest.rs`) are
not ignored and must not be named. A test that fails when the line is missing.
