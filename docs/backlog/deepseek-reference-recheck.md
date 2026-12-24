# The DeepSeek docs are pinned to an old llama.cpp

2026-08-11.

docs/models/deepseek.md was checked against llama.cpp `030ebb5`; the V4 oracle
was generated at `5676dfbe0`. The checkout has moved on: on 2026-12-24
mxaddict-pc's was at `89a6a470` (2026-12-02), and against `030ebb5`
`deepseek.cpp`, `deepseek2.cpp`, `deepseek32.cpp`, `deepseek4.cpp` and the DSA
and DSV4 caches have all changed, `deepseek32.cpp` and `deepseek4.cpp` heavily.
Nobody has read those changes against infr.

To do: read the diff of those files for changes of maths (YaRN pre-scale, router
bias, lightning indexer, hyper-connections, compressor plan), re-pin the doc,
and regenerate the V4 oracle if the graph changed. At `57291f2` only V4's tensor
shapes and stream seed were re-read.
