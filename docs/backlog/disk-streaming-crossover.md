# Unattributed crossover figure in `docs/internals/disk-streaming.md` §1.3

2026-12-13.

**Kind:** perf measurement · **Found by:** the S10 review of `docs/config.md`
(the closed docs reorganization plan).

`docs/internals/disk-streaming.md` §1.3's "measured crossover" (about a quarter
of Qwen3-14B Q8_0 overflowing, where streaming starts to beat the CPU backend)
comes from the README section added in `9bfd76df` (2026-07-11), which does not
name the device. A re-measurement on a named device, recorded on its page under
`docs/perf/devices/`, would replace it.

[cpu-gpu-layer-split](../plan/cpu-gpu-layer-split.md) measures two overflow
shares per card in its first slice, which narrows the crossover without
replacing this item.
