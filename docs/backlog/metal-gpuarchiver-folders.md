# Metal's pipeline archive saves leave folders in the GPU archiver cache

2026-12-26.

Seen on an Apple M3 Pro, macOS 26.7.1. Each save of a pipeline archive
(`serializeToURL:` in `crates/infr-metal/src/pcache.rs`) leaves a folder
`gpuarchiver-<6 hex digits>` under
`$(getconf DARWIN_USER_CACHE_DIR)/com.apple.gpuarchiver/`. Metal writes it, not
infr.

- **One per save:** a test with 7,680 saves was followed by 7,716 folders dated
  in the same two minutes. A random sample of 60 averaged 764 KiB on disk, about
  35 files each. One run of the parity suite leaves about 260. Which test made
  the saves was not recorded.
  `archives_serialized_from_several_threads_are_all_written` in
  `crates/infr-metal/src/pcache.rs` makes 80 saves a run, and 7,680 is 96 times
  that, so it may have been that test; nothing shows it.
- **For a user:** one folder for each launch that compiles a new kernel, plus
  the debounced saves during a run; a warm launch saves nothing.
- **They stay:** none went away by itself within about an hour of counting.
- **Unknown:** whether macOS clears them later, for example at a restart; other
  macOS versions; whether another way of saving avoids them.

What it would take: find out whether a second save of the same archive adds a
folder, whether saving once at the end instead of several times would lower the
number, and whether the folder can be named or removed safely. infr should not
delete files in Apple's directory by a guess.

Known issue:
[Each Metal archive save leaves a folder in Apple's GPU archiver cache](../known-issues.md#each-metal-archive-save-leaves-a-folder-in-apples-gpu-archiver-cache).
