# Split gpu-tolerance.md into several docs

2026-12-13.

`docs/testing/gpu-tolerance.md` is over 8,000 lines. Cut it along its headings
into the core, precision report and op tap, shadow sweeps by device, reference
cache, mutations, YaRN and depth, and findings; int8-activation internals go to
`docs/internals/`. Moves first, with no wording changes. Then delete the history
of what was done with the old exact tests, and move "Not measured" to the
backlog.
