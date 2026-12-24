# A lost GPU hangs the tensor-parallel all-reduce

2026-11-12.

`tp_queue_wait_idle` has no timeout. **Decided 2026-11-13** (delegated by the
owner): wait for each rank's publish fence on the host, in slices, then submit
the gathers, so no cross-device wait is ever pending; a `poisoned` flag; an
error that names the lost rank. It costs one host round trip per all-reduce:
measure it afterwards. Test: a hook that skips one rank's publish and fakes
`DEVICE_LOST`, asserting an error within a bound and that dropping the world
ends.
