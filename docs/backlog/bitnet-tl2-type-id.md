# BitNet's `TL2` shares type id 42 with `Q2_0`

2026-12-06.

**Kind:** considered, not fixed. BitNet's ggml (the llama.cpp microsoft/BitNet
pins as `3rdparty/llama.cpp`, isHuangXin/llama.cpp `390c3077`,
`ggml/include/ggml.h`) defines `GGML_TYPE_TL2 = 42`, the id infr's
`ggml_type_to_dtype` maps to `DType::Q2_0` (and `TL1 = 38`, which infr does not
map, so a `TL1` file is refused as an unsupported type).

- **What happens:** a BitNet `TL2` file parses as `Q2_0`. Since S1 of
  `docs/models/bonsai.md`, `check_tensor_layout` sizes it as `Q2_0`, and `TL2`'s
  size (BitNet's `ggml_nbytes` special case) differs, so in practice the file is
  refused on a tensor offset or on running past the end of the file instead of
  decoding garbage. Not guaranteed: a file whose `TL2` tensors happened to size
  the same as `Q2_0` would still load. No `TL2` file was tried.
- **Why not fixed:** nothing in a tensor's type id tells the two apart, and
  supporting `TL2` (a lookup-table kernel format) is not planned.
- **What a fix needs:** a signal to tell them apart before mapping id 42 — a
  metadata key or value the BitNet converter writes (to be found in its
  converter, not assumed), or the tensor sizes themselves — then a clear "BitNet
  `TL2` is not supported" error, with a test on a synthetic file.
