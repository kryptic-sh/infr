# Skips for a missing capability are hidden from a plain test run

2026-12-29.

A test that returns early for what the device, CPU or host lacks writes its
`skip:` or `SKIPPED` line with `eprintln!` or `println!`, which libtest
captures, so a plain `cargo test` or `nextest run` shows a pass and nothing
else. Most are in the GPU tests of `infr-vulkan` and `infr-llama`, some in
`infr-cpu`, `infr-plat`, `infr-core`, `infr-chat` and `infr-metal`. To find
them, search for `skip` without regard to case, in the print macros and in the
local `say!` macro of `infr-vulkan`'s `kernel_precision.rs`, which prints
through `println!` for the `kernel_precision` tests.

What it would take: write them through `infr_testkit::note_skip`, adding the
dev-dependency where a crate has none (`infr-plat` sits below `infr-testkit`).
The skips for a missing model, file or variable already do.
