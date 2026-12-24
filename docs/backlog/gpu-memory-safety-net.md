# Catch out-of-bounds and freed-buffer bugs in the shaders

2026-12-06.

Three parts, none built:

1. The ignored GPU suite under the Khronos layer's GPU-assisted mode as a `gatr`
   job. `tests/gpuav_support/` turns it on for one test
   (`device_address_blocks.rs`), and one more runs under the layer; set the
   environment outside, since `gpuav_support::enable` allows one test a binary.
2. A build define that routes data-dependent indexes (expert ids, top-k, KV
   ring, MLA arrays) through checks reporting dispatch, binding and index.
3. A buffer that cannot be freed before its submission's fence, and serials
   instead of raw `vk::Buffer` handles as keys (`BoundId::Vk`), as CPU and Metal
   have with `next_buffer_uid`. Whether a recycled handle can match a recorded
   decode tape was read, not tested.

Verify by planting each past bug: an out-of-range expert id (`2f2e84ee`,
`63672023`), a freed in-flight buffer (`76c613b2`), a recycled handle
(`c91315e3`).
