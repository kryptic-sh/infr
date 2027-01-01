# The multi-GPU run banner and `infr bench` record list a dropped EP rank

2027-01-02.

**Tag:** expert-parallel · reporting

`expert_parallel_split = "auto"` now drops a rank it gives 0 experts from the EP
world, so that rank takes no part in the run. The reported device lists still
come from the configured `BenchMulti`, not from the built
`ExpertParallelBackend`: `BenchMulti::summary()` is what
`crates/infr-cli/src/chat_model.rs` logs in the `[vulkan multi-gpu — …]` banner,
and `BenchMulti::bench_tag()` / `device.multi.devices` carry the same configured
`devices` list into `infr bench` output, naming the dropped `Vulkan<idx>` while
only the survivors ran.

What it would take: report the surviving device list the EP backend actually
built over (`ep.world()`/`ep.rank(r)` already expose the backends, whose
`capabilities().name` and original indices are known in `open_ep_backend`),
threaded back to the chat/bench reporting path instead of echoing the config.
`MultiGpuVulkanChat` holds its own `BenchMulti`, so the clean shape is to let
the session report the devices it opened rather than mutating the config
`BenchMulti`.

Related: #245.
