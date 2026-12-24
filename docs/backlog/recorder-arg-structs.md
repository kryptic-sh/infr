# Two buffers of a `Recorder` call can be swapped unnoticed

2026-12-24.

The `Recorder`'s dispatch methods (`crates/infr-vulkan/src/recorder/`) take
their bindings and push constants as one positional list each, and expect
`clippy::too_many_arguments` for it; nearly all of them take two or more
`&dyn Buffer`, and the longest, `attn_kv_split_at`, takes 26 parameters. The
compiler accepts two buffers, or two `usize` dimensions, in the wrong order, and
only a GPU run can show it. Argument structs with named fields, per family
(attention split-K, GEMV, GEMM, rope), would close that. It touches the
adapter's call sites and the recorder tests too, moves how the host code is
compiled, and so needs the GPU suites on the changed routes and a speed check of
the recording cost. Declined for the shared-rules slice (plan 47), which changes
nothing a GPU runs.
