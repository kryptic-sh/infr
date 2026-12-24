# Known-defect scopes are wider than the tuning rows they describe

2026-12-20.

**Tag:** tolerance · known defects · shared code

The gemma3 `-xe1` and `-mx550` known-defect entries, the qwen35 `kq_warp` decode
entries and the Qwen `gpu-ub32` prefill-tail entries
([`qwen35-mixed-decode`](qwen35-mixed-decode.md)) describe tuning rows that
match only the MX550's device id and an integrated Xe1. Their `DeviceScope` can
name only an architecture bucket and a driver (`NvidiaPreTuring`, Xe1 under
ANV), which is wider. A device in the same bucket without the row (a GTX 1650,
say) does not mix, so those entries would report STALE there and fail
`forced::settle`. No machine we run is in that gap. The ERNIE prefill-tail
entries ([`mrow-tail-mixed-phase`](mrow-tail-mixed-phase.md)) are not in it:
their cause is the shared `mmv_mrow.max_out_f` ceiling, not a row, so the whole
bucket mixes.

The work: give `DeviceScope::Targeted` a device-id and an integrated/discrete
field, matched from `RunEnv`, and narrow these entries with them. This is shared
code, so the orchestrator sequences it.
