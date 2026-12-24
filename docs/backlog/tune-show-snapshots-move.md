# Move the RDNA4 AMD Windows `tune show` snapshots to the device pages

2026-12-13.

The two JSON files in `docs/perf/rdna4-amdwin/` belong under
`docs/perf/devices/`, labelled as dated snapshots or regenerated: they hold
`device.i8_dot` and `mmv_mw.warps`, both deleted since. Fix the links in
`igpu.md`, `perf/README.md` and two device pages. For the machine that owns them
(windows-9060xt).
