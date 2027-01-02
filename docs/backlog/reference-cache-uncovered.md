# What the CPU-reference cache does not cover yet

2026-11-26.

- **`infr tune check` never uses it:** it calls `gate::check`, which passes no
  cache, so it computes the CPU reference every time.
- **Not checked on Windows:** a rename over a file being read, symlinks, the
  lock.
- **Not measured:** the memory and time of the second model load that the
  separate reference costs on a large model.

The quiet-window measurement of the cache off, cold and warm is T0 of
[serve-model-manager](../plan/serve-model-manager.md).

Code the reference runs that the fingerprint does not hash is
[`reference-cache-vulkan-residue`](reference-cache-vulkan-residue.md).
