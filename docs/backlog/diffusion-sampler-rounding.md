# The entropy-bound sampler can fall through to the last token

2026-12-23.

**Tag:** accuracy · vulkan · DiffusionGemma

Pass 3 of `dg_eb_sample.comp` picks a chunk by `running + sum >= target`, then
rescans it for `cum >= target - running`. The two can round apart, and the scan
then ends at the vocabulary's last token instead of one in the chunk, which
`Op::EbSample`'s definition does not allow. Read, not observed; expected to be
rare. **Fix:** make the rescan end at the chunk's last token with a nonzero
probability, or test both with the same expression, and add a row to
`eb_sample_parity` that hits it (red before the fix).
