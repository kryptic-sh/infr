# Denoise may self-condition on stale logits after a failed step

2026-12-24.

A library caller that passes `sc_logits` right after a FAILED denoise step on
Vulkan can read zeros (a new ping pair), an older step's logits (the step failed
before the flip) or the old seed: `prepare_sc_ping` seeds only a new pair. No
caller in the tree does this: a block returns on any error and starts without
self-conditioning.

**Fix:** a flag on the slot saying the read half holds the last step's output,
cleared when a pair is made or a step without self-conditioning starts, and set
at the flip. A self-conditioned step that finds it clear seeds from full-length
logits or returns an error.
