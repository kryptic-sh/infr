# Byte-range precision log matching and `arena_runtime.rs` split

2026-12-30.

**Parked branch:** `origin/rdna4-linux/precision-log-ranges` (`65527d502`, 2
commits: `aa397074e`, `65527d502`).

Moves the Vulkan arena runtime out of `exec.rs` into
`crates/infr-vulkan/src/adapter/arena_runtime.rs` and
`crates/infr-vulkan/src/adapter/arena_deaths.rs`, and adds
`crates/infr-vulkan/src/precision_spans.rs` so the precision log matches
dispatches and hazards by byte range instead of whole-buffer handle.

**What is left:** rebase `rdna4-linux/precision-log-ranges` onto current `main`,
complete independent review, and run the CPU and Vulkan precision/tolerance
gates (`precision_spans` and `precision_log` tests).
