# Measure what the MSL front end costs a real launch

2026-12-12.

**Blocked on** a Mac. Pipeline states are cached (`src/pcache.rs`), but the MSL
source is compiled to a library again on every launch, and an `MTLLibrary`
cannot be saved. The remedy would be a `.metallib` built ahead and shipped in
the release, worth it only if the front end dominates a warm start. The one
table read so far is from CI's virtual device with three kernels and does not
settle it (`docs/backends/metal.md`, "Shader compilation and the on-disk
pipeline cache"). `tests/pcache.rs` prints the same table on any Mac.
