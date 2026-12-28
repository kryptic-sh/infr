# `MinSum` moves nothing on the plain quantizer

2026-12-28.

**Kind:** cleanup

`infr_core::precision::MinSum` declares whether an int8 kernel takes a weight
minimum's factor from the quantizer's stored block sum or from the decoded
activations. The stored sum is now the integer sum of the codes on the block's
scale, which for the plain quantizer is the decoded activations' own sum, so the
two declarations give the same bits there
(`a_min_term_from_the_stored_block_sum_is_the_decoded_one`,
`the_emulated_min_term_is_the_decoded_sum`). Beside an outlier's remainder or
the second codes' sum they can differ by f32 rounding.

Left: remove `MinSum`, `LinearEmu::min_corrections` and `add_min_term`
(`infr-cpu`), `Quantized::min_sum` where only they use it, and the tests that
pin the two to one output. That can change emulated bits for outlier and
two-code runs. A public API change, so a `Breaking` entry.
