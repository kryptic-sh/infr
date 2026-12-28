# The recorder tests are not clean under synchronization validation

2026-12-28.

**Tag:** Vulkan · recorder tests · **Blocked on:** nothing

The synchronization-validation run in `docs/perf/benchmarking.md` ("Validating
Vulkan work") reports nothing about a read that is not ordered after its write
on the model paths: zero messages in 12 runs across `52bd3d295` and its parent
`64c810e43` (commits on the contributor's fork, not in this repo), on an Intel
Arc A750 with Mesa ANV 26.3.3, and a planted missing storage-read barrier
reports `SYNC-HAZARD-READ-AFTER-WRITE` (MessageID `0xe4d96472`). The recorder
tests under the layer are not silent. On both, over `recorder::` and
`moe_paged_handoff`, the tests report the same 336 messages in the same tests:
330 write-after-write and 6 leaked objects
(`VUID-vkDestroyDevice-device-05137`); no read-after-write or write-after-read.
Per test: `attention_nc_fa::a_failed_recording_is_not_submitted_by_a_work_cut`
223; `lease::a_recording_after_warm_up_creates_no_command_pool` 102;
`lease::every_way_a_recording_ends_gives_its_buffer_back` 2; and one each for
`exl3_default_wrappers_read_their_own_tuning`,
`barriers::each_command_is_held_against_the_ranges_it_touches`,
`embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
`lease::a_recorder_dropped_without_finishing_gives_its_buffer_back`,
`lease::a_segment_dropped_under_a_queue_hold_is_leaked`,
`lease::several_segments_in_flight_have_buffers_of_their_own`,
`lease::two_threads_record_and_submit_on_one_backend`,
`moe_topk_refuses_above_the_expert_ceiling`,
`moe_topk_refuses_groups_it_cannot_route`. The same one test fails under the
layer in both arms:
`recorder::tests::lease::two_threads_record_and_submit_on_one_backend` (base 134
passed, 1 failed; change 140 passed, 1 failed).

To do: give the fill tests a `seed_barrier` in the continuing recording, or a
buffer each; have the refusal tests discard their recorder; then the run can be
held to an empty log, which is what would make it usable as a check.
