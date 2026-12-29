# Does the heapr migration count as done?

2026-12-22.

Waiting on the owner. The closed `heapr` plan had S1 to S5 on `main`, and its
tests passed where they ran (including
`a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` on `Vulkan0`,
`a_guard_refusal_drains_the_cache_and_then_succeeds` on `Vulkan1`, forced UMA
spill test `a_uma_buffer_spills_to_host_when_device_local_room_is_below_margin`
on `Vulkan1`, and before/after room diagnostics in `spilled_run`). The one check
left needs a Windows boot of mxaddict-pc, on a Raphael with the separate 256 MiB
heap, and the bug it is about
([`igpu-staged-upload-corrupt`](igpu-staged-upload-corrupt.md)) predates heapr.

Recommendation (not an answer): yes, with the check kept in that item.
