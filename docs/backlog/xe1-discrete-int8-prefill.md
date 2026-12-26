# Discrete Xe1's default int8 prefill misses the deep tolerance bound

2026-12-26. GitHub issue 191.

On an Arc A750 (Mesa ANV), `gpu_deep_tolerance_qwen3` at depth 8192 fails with
the default settings: int8 prefill's largest logit deviation is 6.27e-2 against
a limit of 2.9e-2. With `gemm.dp4a_kq=false`, `gemm.mmq_wide=128x64` and
`gemm.mmq_lo=true` it passes (1.23e-3); which of the three does it was not
separated. Reported by the contributor, not reproduced by us (pull request 194).
`table.toml` has these only for integrated Xe1.

Decided on the issue: the rows match all discrete Xe1 cards under Mesa ANV.

What is left: the contributor's pull request with the rows and its tolerance
runs.
