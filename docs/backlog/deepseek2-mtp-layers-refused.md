# `deepseek2` files with MTP layers are refused (GLM 4.7 Lite)

2026-11-13.

llama.cpp's converter writes `nextn_predict_layers` into GLM 4.7 Lite files
unless run with `--no-mtp`, and counts those layers in `block_count`. infr
refuses the key on `deepseek2` (`config/parse.rs`), so only files converted
without MTP load. llama.cpp runs the trunk and skips the extra layers. infr
already does that for `deepseek32`, so this looks like a small slice. Read in
the code; no such file was run, and the loader rules for GLM 4.7 Lite have only
synthetic tests.

Whether to read a `deepseek2` file's YaRN betas is open in
[`rope-scaling-left`](rope-scaling-left.md).
