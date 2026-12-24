# The MX550 rows also apply under the Windows NVIDIA driver

2026-12-07.

All `nvidia-mx550-*` rows match `driver = "NVIDIA_PROPRIETARY"` with
`device_id = "0x1f9f"`. The driver id is the same on Windows and Linux and the
tuning `Match` has no OS field, so an MX550 on Windows takes rows measured only
on Linux drivers 620.x. Speed risk only: accuracy does not depend on these rows.
The same structural gap is recorded for the AMD `queue.family` row. `Match`
already has `driver_version_min` / `driver_version_max` (raw `driverVersion`,
`tuning/table.rs`); whether those ranges can tell Windows from Linux NVIDIA
builds is not verified, since the version numbers may overlap, and that decides
whether an OS field is needed. Verified by reading the rows and `Match`.
