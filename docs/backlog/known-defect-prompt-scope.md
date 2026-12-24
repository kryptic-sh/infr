# A numeric known defect excuses every prompt of its config

2026-12-13.

`DefectMatch::Numeric` (`tolerance::known_defects`) matches on phase, metric and
a ceiling. An entry written for one prompt excuses the same phase and metric on
every other prompt of that model and config, up to the same ceiling. A former
ERNIE entry written for prompt 0 (ceiling `2.80e-2`) also covered prompt 2,
whose bound was `1.0213e-2`: it could have got about 2.7 times worse than its
bound unseen. Every `Numeric` entry has this gap.

Fix: a prompt list on `Numeric`, or a ceiling relative to each row's own limit.
The stale check must then fire per prompt. It touches every entry, so it waits
until `intel/tolerance-stack`, which edits the same module, has landed.
