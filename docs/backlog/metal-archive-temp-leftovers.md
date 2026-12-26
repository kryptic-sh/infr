# A crash while saving Metal pipelines leaves `<UUID>.metallib` files

2026-12-26.

`serializeToURL:` writes a file of its own, `<UUID>.metallib`, next to the
target, in infr's cache directory. A process that dies during the call leaves it
there. `sweep_stale_temps` (`crates/infr-metal/src/pcache.rs`) removes only
names that start with `<stem>.archive-`, so no later launch deletes it.

**Evidence:** Apple M3 Pro, macOS 26.7.1. A parity run that crashed while saving
left 5 to 8 such files in a fresh cache directory (two runs looked at), one of
them empty and the rest 0.4 to 0.6 MB; two runs that ended normally left none.

**What it would take:** let the sweep also remove `<UUID>.metallib` files older
than `TEMP_TTL`, matching the whole UUID shape so that no other file is touched,
with a test beside `temp_paths_cannot_be_confused_with_the_seams_own_files`.

Known issue:
[A crash while Metal saves an archive leaves `<UUID>.metallib` files](../known-issues.md#a-crash-while-metal-saves-an-archive-leaves-uuidmetallib-files).
