# Eight Metal attention kernels that no test launches

2026-12-26.

CI's runner is SHORT on 20 attention kernels and runs their fallbacks
(`docs/backends/metal.md`, "CI runner device facts"). On an Apple M3 Pro, where
none is SHORT, no test launches these eight:

- `attention_canvas32_f32`
- `attnvec_dyn_f16kv_hd64`
- `attnvec_dyn_q8kv_hd64`, `attnvec_dyn_q8kv_hd128`
- `attnvec_dyn_q4_0kv_hd64`, `attnvec_dyn_q4_0kv_hd128`
- `attnvec_dyn_iq4nlkv_hd64`, `attnvec_dyn_iq4nlkv_hd128`

**Evidence:** at `25e1b4a2`, every launch logged in
`MetalBackend::note_dispatch` while the `--lib`, `parity`,
`shared_decode_parity` and `backend` tests of `infr-metal` and the `metal::`
tests of `cpu_backend` ran.

**What it would take:** a parity test for each against the CPU reference that
asserts the kernel's name in `dispatched_kernel_names`. The seven
`attnvec_dyn_*` run only on a decode tape, so their tests need a replayed
decode. It needs a Mac: on the runner such a test can only report
`not exercised`.
