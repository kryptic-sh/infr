# The segment-abort error paths are wired but never fired

2026-08-10.

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** a way to make these calls fail

Every error of an op in `execute_static`'s walk (`StaticLowering::record_op`)
leaves through one `abort_segment` call: `lower_op`, the `resolve`s of the
paged-MoE gate and the streamed `Linear` weight, `execute_paged_moe` and
`stage_dense_linear` among them. `Recorder::finish_nowait` was checked and needs
nothing: it frees its own command buffer and pools on each of its error exits.

Only the `lower_op` route has been observed. The guard test
(`mla_oversized_dims_are_refused`) is clean under
`VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation` (re-run on the iGPU
2026-10-27), and printed `VUID-vkDestroyDevice-device-05137 … 2 leaked objects`
before its fix. The other routes named above fail only on a broken binding or a
paging I/O error, and no test produces either, so their cleanup is unverified.
