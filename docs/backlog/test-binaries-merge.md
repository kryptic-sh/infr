# Each integration test file links its own copy of the crate

2026-12-23.

Every file in `crates/infr-vulkan/tests/` is a test program of its own, with the
crate and all its shaders linked in, and `infr-llama` does the same. A change to
the crate writes all of them again, which kept the disk of a PC in use at 100%.
Owner's go on 2026-12-23, after the test round of the refactor, so that names do
not change while its results are compared. To do: gather the files into a few
programs by area (`tests/<area>/main.rs` with the files as modules), keep every
test function's name, and update what selects tests by program or path: `--test`
arguments in `AGENTS.md`, `ci.yml`, `metal.yml`, the docs and the scripts, and
the exact-name filters. nextest runs each test in its own process, so tests that
set process-wide state stay apart there; check them for `cargo test`. Measure
the bytes in `target/` and the time of a rebuild before and after.
