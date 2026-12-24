# No int8 order is declared under AMD's Windows driver

2026-12-23.

**Tag:** tolerance · plan 41 S6 (windows-9060xt-infr). S6 covers this driver;
what is open is extending it with the per-build and per-column work below.

The int8 GEMVs were measured under AMD Windows 26.11.2 on the RX 9060 XT (RDNA4)
and a Raphael iGPU (RDNA2); the figures are in `docs/testing/gpu-tolerance.md`,
"Measured, not declared: AMD's Windows driver on RDNA2 and RDNA4". Open:

- Declare Raphael's readings: every build matched one candidate.
  `measures_subgroup_tree` admits RADV alone and `int8_reading` picks a reading
  by architecture alone, so both need the driver beside the generation. The
  reading's `block_sum` is the adjacent tree.
- Declare RDNA4's. `Int8Reading` holds one symmetric, one with-minimum and one
  halves form per device, and here the form depends on the build: over Q2_0,
  PQ2_0, Q4_0, Q5_0 and Q8_0 the `_m16` and `_o4*` builds are fma-contracted
  while plain, `_m4` and `_m4_res` are split, and `q4k_m16` differs from the
  other Q4_K builds. So the reading has to be chosen per build, for the 29
  builds that match one candidate too, and per output column for the 15 split
  ones, which `ReduceOrder::Int8Lanes` and `Int8Arm` cannot express. Its
  `block_sum` is the adjacent tree too.
- Find the forms still unknown on RDNA4: the even outputs of `q4k_m16` and of
  the Q6_K two-output builds, and every output of the Q6_K four-output builds.
  Untried: Q6_K forms that distribute `dA` over the two halves.

Until then no order is declared under this driver, so the emulated reference
computes an Int8 Linear there as an f32 dot over the decoded activations, and
for Q4_K corrects the minimum term to the stored block sums, taken in element
order: the Int8 shadow verdicts on AMD Windows test neither the GPU's lane order
nor its block-sum order.
