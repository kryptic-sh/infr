# The Intel ANV rows match every integrated Xe1 GPU

2026-12-07.

Every `intel-xe-lp-anv-integrated-*` row in
`crates/infr-vulkan/src/tuning/table.toml` matches
`{ vendor = "intel", arch = "IntelXe1", driver = "INTEL_OPEN_SOURCE_MESA", integrated = true }`,
while each cites evidence from one device, the RPL-U iGPU at PCI `0xa721` (this
laptop's i7-1355U; its EU count is not recorded in the repo). `caps/arch.rs`
`device_architecture` returns `IntelXe1` for any Intel device with
`subgroup_min == 8` and an accelerated packed dot, so by that rule (inferred,
not checked against real probes) Tiger Lake, Alder Lake (including Alder Lake-N)
and Raptor Lake iGPUs with fewer EUs, and Meteor Lake and Arrow Lake Xe-LPG
iGPUs, take the same rows. The MX550 rows, by contrast, are pinned by
`device_id`.

- **`intel-xe-lp-anv-integrated-submit-ubatch-rows`** sets
  `submit.ubatch_rows = 256`, over the integrated default of 128
  (`integrated_ubatch_rows(0)`, since `intel_shader_core_count` has no iGPU
  ids). On a smaller part each prefill dispatch does twice the rows on fewer
  EUs. Weighed against its calibration, the risk is small: the 128-row figure
  (`BASE_ROWS` in `infr-core`'s `backend/submit.rs`) was set on a 2-CU RDNA2
  iGPU at about 15 ms per dispatch, "two orders of magnitude inside the
  watchdog", and a small Xe-LP part is not obviously slower than that, so 256
  rows likely keeps a wide margin. Not measured on any part but `0xa721`.
- **Every other row** can only misfire on speed: their accuracy is held by
  bit-identity and tolerance checks.
- **Verified by reading:** the row matches, the `IntelXe1` rule and the ubatch
  default path.
- **What it would take:** pin the rows by `device_id` until other parts are
  measured, or give `intel_shader_core_count` iGPU ids and scale by EU count.
  The latter moves that function away from llama.cpp, which it copies word for
  word today. The first Intel Xe1 gate runs
  (`docs/testing/gpu-tolerance/shadow-sweeps.md`) record the same Xe-LP-only
  evidence for one row, not for the others.
