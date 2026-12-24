# Device-limit refusals are tested through overrides, not on such a device

2026-11-12.

The Vulkan refusals for a device with smaller limits than this box's are tested
by playing that device on one test thread: `TEST_KERNEL_LIMITS`
(`VulkanBackend::kernel_limits`, read by the kernel build and by
`Recorder::rmsnorm`'s wide-vs-narrow choice) and `VKB_RANGE_MAX_BYTES` (the
`maxStorageBufferRange` `Recorder::vkb` holds a sub-tensor bind to). The tests —
`a_workgroup_past_the_device_limit_is_refused_by_name`,
`rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device`,
`a_refused_kernel_is_not_cached`,
`vkb_refuses_a_sub_tensor_past_the_storage_range` — run on both GPUs here. What
they cannot show:

- That a real driver reporting those limits fills them the way the overrides do.
  No device with limits below desktop drivers' is available.
- Anything the overrides do not reach: the process-global
  `max_storage_buffer_range` used by `check_bindable_size` has its own
  `TEST_BIND_MAX_BYTES`, and the subgroup-size rule in
  [`compute-limit-guards`](compute-limit-guards.md) is not modelled at all.
