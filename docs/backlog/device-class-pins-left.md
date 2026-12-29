# What moving the device class into the pins left

2026-11-25.

The closed caps/refusals plan (S4) made the default prefill chunk a field of
`seam::PlacementPins`, set by `PlacementPins::for_caps` from the backend's
`Capabilities`, and deleted `infr_vulkan::device_class()`. Each Vulkan entry
point enters a scope made for its backend (`seam::enter_backend_scope`, or a
session's own pins). Left:

- **The guards are debug-only, and the runner's is a class match, not a scope
  check.** `seam::debug_assert_pins_for` (the runner, every one-shot) only
  compares the pins' default chunk with the backend's class, so a Vulkan
  one-shot that forgot its scope passes on a discrete GPU, whose chunk is the
  fallback's; it then writes its placement pins into the process-wide
  `FALLBACK_PINS`, where the next unscoped call inherits them.
  `seam::debug_assert_scope_for` (placement, `generate_dense_vulkan_session`,
  the `SeamModel` fit helpers) requires a scope, but only on Vulkan-only
  functions. A release build checks neither. Requiring a scope on the CPU and
  Metal paths too would let the fallback go, at the cost of a scope at every
  CPU/Metal entry point and test.
- **One-shots no longer share pins across calls.** An unscoped Vulkan one-shot
  (`SeamModel::generate_dense_vulkan`, `generate_vulkan_ids`, the verify and
  forced runs, `greedy_tail_vulkan`, `bench_vulkan`, the MTP driver) used to
  read and write the process fallback, so a chunk pinned by one call stuck for
  every later one in the process; each now gets fresh pins for its own backend.
  Traced in code, not measured on a model that pins.
- **Not run on the integrated GPU:** the MTP driver
  (`generate_mtp_spec_vulkan_timed_on`), `bench_vulkan`, the DiffusionGemma
  Vulkan session, `forced_run_vulkan` and `greedy_tail_vulkan` were changed but
  not exercised on Vulkan1 by the runs that verified the slice; the multi-device
  wrappers (`backend_chunk_scope`) were not changed beyond building their pins
  with `for_caps`.
