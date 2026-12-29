# What the first memory-path slice leaves

2026-12-01.

**Kind:** coverage gaps and follow-ups of the host-barrier, staging-ring,
coherence and `Readback` changes (the Readback move, "S1, as built",
`docs/internals/vulkan-memory.md`).

- **The host-read dependency is not observable here.** The AMD Windows driver
  gives the right bytes without it on both GPUs here, so no test can go red on a
  missing `end_for_host`; the unit test
  `submitted_command_buffers_end_with_the_host_read_dependency` holds the rule
  in the source instead (a raw `end_command_buffer` only in the functions it
  lists). Drivers that need it are untested; RADV, NVIDIA and Intel were not
  run.
- **The tensor-parallel peer copies (`tp_sem.rs`, `tp_record_copies`) end
  without it**, allow-listed because the host reads nothing they write. If a
  peer path ever lands in a host-read buffer, move it to `end_for_host`.
- **The non-coherent paths never ran on hardware.** Every host-visible type on
  the RX 7900 XTX and the Raphael iGPU is coherent, so the refusal
  (`check_host_mappable`) and the staging fallback for a mapped device-local
  buffer (`VkBuffer::mapped_ptr`) are covered by unit tests on the flag rule
  only. Flush and invalidate were not built: refusing is the rule until a device
  that needs them is reported.
- **The CPU/Metal denoise `logits_buf` move to `Readback` (`runner/denoise.rs`,
  `DenoiseCache`) has no test.** `buffers_only_the_host_reads_are_readback`
  covers the verify, decode-tap and prefill moves, not the diffusion denoise
  path.
- **Kept `Staging` on purpose:** recorded in `docs/perf/vulkan-uma-memory.md`,
  "Paging and budgets, per arm". Moving the router ids would put GPU reads on
  the pager's hot path into host memory; that needs a measurement first.
- **Every recorder opened while ring copies are in flight waits for them.** A
  load that records compute between staged uploads pays a fence wait at each
  such recorder, not once per load. How often that happens, and what it costs
  the load, was not measured.
- **Unmeasured:** RADV on either card, NVIDIA and Intel; decode on the
  host-tier, KV-overflow and dense-streaming paths was covered by the paging
  gate's tests, not by a timed run.
