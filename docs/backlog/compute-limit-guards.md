# Compute limits: what the workgroup-size guard does not cover

2026-08-11.

**Tag:** vulkan · detection · **Blocked on:** a perf measurement, and hardware
with limits below desktop drivers'

Read from the device and enforced now: `maxPushConstantsSize` and the compute
workgroup limits (`caps::KernelLimits`, checked per kernel by
`caps::check_kernel_workgroup` in `ops::try_make_compute_kernel` and in
`matmul_f32`, against the workgroup size the module runs as specialized and, for
a pinned width, `maxComputeWorkgroupSubgroups`), and `maxStorageBufferRange`
(`Recorder::vkb`'s release assert). A kernel the device cannot hold is refused
by name, the forward that asked for it fails with that error, and the refusal is
not cached. `Recorder::rmsnorm` asks the same predicate (`KernelLimits::admits`)
before choosing the 1024-wide `rmsnorm_wide`, so a smaller device decodes on the
256-thread `rmsnorm`. What is left:

- **No device with such limits has run it.** The refusals are tested by playing
  such a device on one test thread: `TEST_KERNEL_LIMITS`, `VKB_RANGE_MAX_BYTES`
  and `TEST_BIND_MAX_BYTES`
  (`a_workgroup_past_the_device_limit_is_refused_by_name`,
  `rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device`,
  `a_refused_kernel_is_not_cached`,
  `vkb_refuses_a_sub_tensor_past_the_storage_range`). That a real driver reports
  them the same way is not shown, and the subgroup-size limit is not played at
  all.

- **A device under 256 invocations runs no rmsnorm at all.** The fallback is the
  256-thread build, so such a device is refused at the first norm. Vulkan only
  guarantees 128; desktop drivers report 1024 or more. A 128-thread twin would
  close it if such a device ever matters.
- **`maxComputeWorkGroupCount`** is read (`KernelLimits::workgroup_count`): a
  dispatch past it is refused, and the batched-MoE expert GEMMs ask for x
  beforehand ([`expert-gemm-grid-limit`](expert-gemm-grid-limit.md)).
  `Recorder::MAX_GROUP_COUNT_X` stays at the spec minimum for `dispatch_wide`,
  so every dispatch wider than that takes the 2-D split (`dispatch_wide`) even
  on RDNA3, whose limit is far higher. Correct everywhere; whether the split
  costs anything measurable has never been profiled, and that measurement is the
  blocker. The flat grids that do not go through `dispatch_wide` at all are
  [`wide-dispatch-grids`](wide-dispatch-grids.md).
- **`minStorageBufferOffsetAlignment`** is not queried: 256, the spec's maximum
  for it, is used everywhere (`BDA_WEIGHT_ALIGN`, `vkb`'s ranges). Correct on
  every device; the over-alignment's cost is unmeasured.
