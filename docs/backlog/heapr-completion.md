# Does the heapr migration count as done?

2026-12-22.

Waiting on the owner. Plan 36 (`docs/plan/36-heapr.md`) has S1 to S5 on `main`,
and its tests passed where they ran;
[`heapr-spill-checks`](heapr-spill-checks.md) lists two device tests with no
recorded run. The one check left needs a Windows boot of mxaddict-pc, on a
Raphael with the separate 256 MiB heap, and the bug it is about
([`igpu-staged-upload-corrupt`](igpu-staged-upload-corrupt.md)) predates heapr.

Recommendation (not an answer): yes, with the check kept in that item.
