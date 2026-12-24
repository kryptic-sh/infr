# The run decode is not fully checked off AMD Windows

2026-12-22.

Owed on ANV and NVIDIA: the old-against-new kernel output comparison
(`crates/infr-vulkan/tests/decode_output_dump.rs`, its doc gives the commands)
and `run_decode_of_every_byte_matches_host_exactly`.

Owed on ANV, NVIDIA, the RX 7900 XTX and Raphael (RADV):
`gpu_seam_tolerance_bonsai_q1_0` and `gpu_seam_tolerance_bonsai2_ptq1_0`. On the
RX 7900 XTX the `PTQ1_0` run was stopped in its last greedy prompt, with every
distance and top-1 check before it within its bound; `Q1_0` did not run.

Owed on the RX 7900 XTX: old against new t/s for both models, at depth too,
beside the Bonsai fork.

`PQ1_0`, `TQ1_0`, `TQ2_0` and `MXFP4` have no tolerance gate, so the comparison
is their only check of kernel outputs on other drivers.
