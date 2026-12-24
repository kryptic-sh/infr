# Open design: tie the buffers a recording names to its submission

2026-12-24.

The `Recorder`'s methods (`crates/infr-vulkan/src/recorder/`) take their buffers
as `&dyn Buffer`, borrowed for the call. What they guarantee today: a recording
keeps its own command buffer, descriptor sets and scratch until its work has
been waited for (`lease.rs`, `RecordedCmd`, `PendingSegment`); the buffers it
names are the caller's to hold until then.

A tied form would give `Recorder<'a>` a lifetime its buffers have to outlive,
carried on by `RecordedCmd` and `PendingSegment`, or have the recording take a
handle of each buffer it names. The first costs nothing at run time and changes
every caller that keeps a recording beside the buffers it owns, the decode
replay first. The second changes few callers and costs a reference count per
buffer and dispatch. Neither is chosen: decide it together with
[`recorder-arg-structs`](recorder-arg-structs.md), which changes the same call
sites.
