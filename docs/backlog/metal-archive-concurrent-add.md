# Metal pipeline archive adds and saves can overlap across backends

2026-12-31.

`ArchiveCache::pipeline` (`crates/infr-metal/src/pcache.rs`) calls
`addComputePipelineFunctionsWithDescriptor_error` holding only that archive's
own `state` mutex, and the process-wide `SERIALIZE` mutex wraps only
`serializeToURL:`. Two `ArchiveCache`s in one process — for example two
`MetalBackend`s in a parity test running in parallel — can therefore add to, and
serialize, their separate archives at the same time.

- **Seen in a test, not in production:** on the paravirtual `macos-15-arm64` CI
  runner (runs 52867992712 and 52732617304), 1–2 of the 8 threads in
  `archives_serialized_from_several_threads_are_all_written` had seen their
  archive serialize with
  `Err("The binary archive contains no items eligible to be serialized")` after
  `addComputePipelineFunctionsWithDescriptor_error` returned `Ok`, while the
  other threads saved all their archives. That test shared one `MTLLibrary` and
  added the same `MTLFunction` to several archives concurrently; each
  `Pipelines::build` compiles its own `MTLLibrary`, so production never shares a
  function across archives. The test now builds its archives on one thread and
  only serializes concurrently.
- **Consequence in production:** best-effort. A failed save marks that archive
  `broken`, logs a warning, and the run continues uncached; no wrong result is
  observed.

What it would take: decide whether to hold the process-wide lock around the
`add` (and the pipeline creation that passes `binaryArchives`) as well as
`serializeToURL:`, then check on macOS CI / Apple Silicon that two backends
building and saving together leave a usable archive. The narrow case above was
not reproduced through `ArchiveCache`; confirm one before changing production.
