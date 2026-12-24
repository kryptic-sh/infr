# Compile only the shaders whose inputs changed

2026-12-06.

**Kind:** deferred; issue #101 (closed 2026-12-06) asked for it, and its author
is publishing their `spv-hoard` tool as a separate crate rather than a pull
request, so we build it ourselves if we take it up.

Today `crates/infr-vulkan/build/main.rs` reruns on any change under `shaders/`
and recompiles every variant with `glslc` (in parallel across cargo's jobs, no
per-shader cache), so one shader edit, a fresh checkout or `cargo clean` pays
for the whole set. A content-addressed cache inside the build is the shape
agreed in #101, with three requirements from its review:

- a key wide enough (or the inputs stored and compared on a hit) that a
  collision cannot silently return the wrong SPIR-V;
- the include list taken from `glslc -MD`, not by scanning for `#include`;
- an unreadable input fails the build rather than hashing as a constant.

Open: where the cache lives so CI can keep it between runs.
