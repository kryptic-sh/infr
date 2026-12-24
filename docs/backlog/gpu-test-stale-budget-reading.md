# A GPU pool test can derive its VRAM limit from a lagging budget reading

2026-12-16.

`pool::gpu_tests`' `limited_with` can derive its `INFR_MAX_VRAM` from a budget
reading that still lags an earlier test's frees on RADV. It happened once, in a
full `infr-vulkan --lib` run on the RX 9060 XT (linux-9060xt, on the S4c branch,
landed as `fe3667cf`): the guard read 5703282688 B of room under a limit meant
for about 1 GiB, and `a_guard_refusal_drains_the_cache_and_then_succeeds` failed
at its first filler, on `maxStorageBufferRange`. That line predates S4c. It did
not reproduce in five later runs. Fix idea: settle the reading before deriving
the limit.
