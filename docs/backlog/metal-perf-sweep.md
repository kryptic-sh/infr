# Metal's only numbers are from July, with no device page

2026-12-12.

**Tag:** metal · perf · **Blocked on:** a Mac

The only Metal figures are in `docs/backends/metal.md` ("Numbers (M3 Pro
18-core, `infr compare --sweep --dev MTL0`)", state as of 2026-07-05): decode
about 0.89–1.00× of llama.cpp's Metal backend, prefill 0.80–0.92×. They carry no
per-row date, there is no Mac page under `docs/perf/devices/` and no Metal row
in `docs/perf/results.md`, and five months of changes have landed since. Owed:
an `infr compare --sweep` on a Mac against llama.cpp Metal, with the 16k and 32k
depth cells and both tools' raw t/s, recorded on a new device page and in
`results.md`. The goal (beat llama.cpp on every supported model) cannot be
judged on Metal without it. When fresh numbers land, drop the provenance note
above the table in `docs/backends/metal.md` along with the old table.

Include Q2_K and Q3_K with `kernels.metal.kquant_native` on and off: both read
natively by default, though pull request 45 measured native 2% and 8% slower.
