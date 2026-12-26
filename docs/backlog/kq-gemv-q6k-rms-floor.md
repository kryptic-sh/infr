# The RMS check of the Q6_K GEMV cases is looser than its multiple

2026-12-27.

- The fp32 Q6_K builds of the `kq_gemv` cases
  (`crates/infr-vulkan/src/kernel_precision/kq_gemv.rs`) take a code's dot and
  32 times the activations' sum apart, so their leaves are far larger than the
  output and the RMS floor, counted in units of them, is small. On most shapes
  it lies under `RMS_FLOOR_EPSILON`, which then stands in for it.
- The lowest floor measured on the Intel Xe1 and the NVIDIA MX550 is 0.0508, so
  the check allows up to 3.9 times the real floor there, not `RMS_MULTIPLE`. A
  fault that only doubles or triples the ordinary rounding would pass. A dropped
  superblock does not: it is far past both the bound and the RMS limit.
- Open: judge the RMS of these builds in units that do not count the rebias, or
  score them with a smaller epsilon of their own, and see a small planted
  rounding fault fail. No limit gets wider by either.
