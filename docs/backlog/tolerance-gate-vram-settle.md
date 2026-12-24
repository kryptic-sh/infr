# The tolerance gate does not wait for freed VRAM between runs

2026-11-29.

Every forced run opens a new Vulkan backend, and the driver goes on counting the
dropped one's memory for a while. On a 16 GB card a run of `ernie-21b-moe`
opened in that time may page experts that would have fitted: the row then scores
paged kernels where it means resident ones, and passes. It has also failed runs
with a VRAM refusal
(`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` on the RX 9060
XT, 2 of 3 runs in a row). `qwen3-30b-moe` never fits on such a card.

`forced::test_device` opens and drops a backend just before the first run, so
with a warm reference cache that run can be affected too.

- **To confirm:** the gate on `ernie-21b-moe` on the RX 9060 XT with
  `paging.stats`; does a later run report a pager?
- **To fix:** wait before each forced run until the memory in use settles
  (`infr_testkit::settle`, as the paged-MoE tests do), or hold one backend per
  configuration (plan 18 T1).
