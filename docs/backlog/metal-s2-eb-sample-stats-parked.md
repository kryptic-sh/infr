# Metal S2 `dg_eb_sample` stats port: parked experiment on `hrdr/metal-s2-eb-sample-stats`

2027-01-01.

**Tag:** Metal · DiffusionGemma · performance

The Metal port of DiffusionGemma S2's sampler statistics was mid-flight when the
session was paused for a restart. The work in progress is pushed on
`hrdr/metal-s2-eb-sample-stats` (`382261482`, based on `46a0bd7c0`, so rebase
onto `main` first): `dst_max`/`dst_z` writes added to the `dg_eb_sample` shader
in `crates/infr-metal/shaders/elementwise_norms.metal`, the executor binding
them in `crates/infr-metal/src/exec/sample.rs`,
`MetalBackend::eb_sample_stats()` switched to true in
`crates/infr-metal/src/lib.rs`, an `infr-core` backend hook touch, and updated
`tests/parity/resident_decode.rs` / `exec_tests.rs`. Nothing on that branch was
built, gated, measured or reviewed (the MSL compiles and runs only on macOS).

Open: finish the port — check the stats math against
`infr_core::sampling::eb_sample_row_stats` and the Vulkan `dg_eb_sample.comp`,
make sure the seam does not select `Op::SoftmaxLinear` (Metal refuses it) when
`eb_sample_stats()` is true, verify on macOS CI (`kernel_names`, device facts,
`eb_sample_parity`), update `docs/plan/metal-diffusion-gemma-perf.md` and the
Metal notes in the DiffusionGemma docs.
