# `strftime_local` reads `TZ` while safe code could write it

2026-11-23.

`infr_plat::localtime::strftime_local` reads `TZ` through the C library, outside
`std`'s environment lock. It is safe today only because the one production
`set_var`, `publish_thread_count` in `infr-cli`, runs before any other thread
exists. The function's doc comment has the details. Whether a loaded C library
calls `tzset` or `localtime` was not checked.

Options:

1. Move the workspace to edition 2024, where `set_var` is `unsafe` and the duty
   sits on the writer. `publish_thread_count` marks the spot.
2. Give rayon its thread count through `ThreadPoolBuilder` instead of the
   environment, and guard that with a source test.
3. Stop calling the C library: format from an offset read at startup, or read
   the zone data. That is a new dependency (the owner's call) or a sizeable
   module.
