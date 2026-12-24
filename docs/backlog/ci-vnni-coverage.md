# It is unknown whether CI runs the VNNI kernels

2026-08-01.

The SIMD tier tests cover the tiers the CPU reports. The Ryzen 9 9950X3D has
`avx512_vnni`, so its runs cover the `*_vnni` kernels and their
`debug_assert!`s. Whether GitHub's runners have it is unknown: `tier_tests`
prints the tiers it could not run, but nextest hides the output of a passing
test (CI run 51340005173 shows no such line).

To close it: show that output for
`every_kernel_family_gives_the_scalar_bits_at_every_tier` (a nextest override
with `success-output = "immediate"`) and read one log. If the runners lack VNNI,
run `cargo test -p infr-cpu` under an emulator such as Intel SDE.

The GitHub runners' CPU is not pinned, so whether a run exercises the packed
K-quant GEMM (`linear_packed_ok`, `expert_gemm_range`'s VNNI arm) is unknown.
The packed-only tests print `SKIP` and pass without VNNI. The other direction is
covered: `INFR_CPU_MAX_TIER` and the tier tests run the narrow paths on a VNNI
machine.
